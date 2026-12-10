"""Self-contained O(N) 2-pass CUDA Canonical Radix-Select Top-K for QSA Indexer."""

from __future__ import annotations

import torch
from torch import Tensor

_RADIX_TOPK_CUDA_SRC = r"""
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>
#include <climits>
#include <cstdint>

namespace {

constexpr int kBlockSize = 512;
constexpr int kRadix = 256;
constexpr int kMaxSmemCand = 4096;

__device__ __forceinline__ float normalize_zero(float x) {
  return (__float_as_uint(x) == 0x80000000u) ? 0.0f : x;
}

__device__ __forceinline__ uint8_t score_to_u8(float x, bool canonical) {
  if (canonical) x = normalize_zero(x);
  const uint32_t raw = __float_as_uint(x);
  // Rank all NaN signs/payloads strictly below all non-NaN scores (including -inf -> u8=3).
  if ((raw & 0x7fffffffu) > 0x7f800000u) return 0u;
  const __half h = __float2half_rn(x);
  const uint16_t bits = __half_as_ushort(h);
  const uint16_t key = (bits & 0x8000u) ? static_cast<uint16_t>(~bits) : static_cast<uint16_t>(bits | 0x8000u);
  return static_cast<uint8_t>(key >> 8);
}

__device__ __forceinline__ uint32_t score_to_u32(float x, bool canonical) {
  if (canonical) x = normalize_zero(x);
  const uint32_t raw = __float_as_uint(x);
  // Rank all NaN signs/payloads as 0u (strictly below -inf -> 0x007fffffu).
  if ((raw & 0x7fffffffu) > 0x7f800000u) return 0u;
  return (raw & 0x80000000u) ? ~raw : (raw | 0x80000000u);
}

__device__ void bitonic_sort_asc_pow2(int32_t* __restrict__ arr, int n) {
  const int tx = threadIdx.x;
  const int half_n = n >> 1;
  for (int size = 2; size <= n; size <<= 1) {
    for (int stride = size >> 1; stride > 0; stride >>= 1) {
      for (int pair = tx; pair < half_n; pair += kBlockSize) {
        const int block_id = pair / stride;
        const int pos_in_block = pair - block_id * stride;
        const int i = block_id * (stride << 1) + pos_in_block;
        const int j = i + stride;
        const bool ascending = ((i & size) == 0);
        const int32_t a = arr[i];
        const int32_t b = arr[j];
        if (ascending ? (a > b) : (a < b)) {
          arr[i] = b;
          arr[j] = a;
        }
      }
      __syncthreads();
    }
  }
}

__device__ void suffix_sum_256(int* __restrict__ hist) {
  const int tx = threadIdx.x;
  if (tx == 0) {
    int acc = 0;
    hist[kRadix] = 0;
    for (int b = kRadix - 1; b >= 0; --b) {
      acc += hist[b];
      hist[b] = acc;
    }
  }
  __syncthreads();
}

__device__ void prefix_sum_256(int* __restrict__ hist) {
  // Exclusive prefix sum: hist[0] = 0, hist[b + 1] = sum_{j <= b} orig[j].
  const int tx = threadIdx.x;
  if (tx == 0) {
    int acc = 0;
    for (int b = 0; b < kRadix; ++b) {
      const int v = hist[b];
      hist[b] = acc;
      acc += v;
    }
    hist[kRadix] = acc;
  }
  __syncthreads();
}

__global__ void canonical_radix_ragged_topk_idx_kernel(
    const float* __restrict__ scores,
    const int32_t* __restrict__ lo_blk,
    const int32_t* __restrict__ hi_blk,
    int32_t* __restrict__ out_idx,
    int64_t stride_s,
    int32_t M,
    int32_t N,
    int32_t K,
    int32_t K_pad,
    bool canonical) {
  const int row = blockIdx.x;
  if (row >= M) return;
  const int tx = threadIdx.x;

  int32_t lo = lo_blk[row];
  int32_t hi = hi_blk[row];
  if (lo < 0) lo = 0;
  if (lo > N) lo = N;
  if (hi < 0) hi = 0;
  if (hi > N) hi = N;
  const int32_t length = (hi > lo) ? (hi - lo) : 0;

  int32_t* __restrict__ row_idx = out_idx + static_cast<int64_t>(row) * K;

  // Fast path: short row (length <= K) emits [0..length-1, -1..] without touching scores.
  if (length <= K) {
    for (int32_t i = tx; i < K; i += kBlockSize) {
      row_idx[i] = (i < length) ? i : -1;
    }
    return;
  }

  const float* __restrict__ row_in = scores + static_cast<int64_t>(row) * stride_s + lo;

  __shared__ int s_hist[kRadix + 1];
  __shared__ int32_t s_cand[2][kMaxSmemCand];
  __shared__ int s_warp[kBlockSize / 32];
  __shared__ int s_out_cnt;
  __shared__ int s_cand_cnt;
  __shared__ int s_tbin;

  const int64_t len64 = static_cast<int64_t>(length);

  // Stage 1: 8-bit coarse histogram over [0, length).
  if (tx <= kRadix) s_hist[tx] = 0;
  if (tx == 0) {
    s_out_cnt = 0;
    s_cand_cnt = 0;
    s_tbin = 0;
  }
  __syncthreads();

  for (int64_t idx = tx; idx < len64; idx += kBlockSize) {
    const uint8_t b8 = score_to_u8(row_in[idx], canonical);
    atomicAdd(&s_hist[b8], 1);
  }
  __syncthreads();

  suffix_sum_256(s_hist);
  int32_t rem = K;
  if (tx < kRadix && s_hist[tx] > rem && s_hist[tx + 1] <= rem) {
    s_tbin = tx;
  }
  __syncthreads();

  const int stage1_tbin = s_tbin;
  rem -= s_hist[stage1_tbin + 1];
  __syncthreads();

  for (int64_t idx = tx; idx < len64; idx += kBlockSize) {
    const uint8_t b8 = score_to_u8(row_in[idx], canonical);
    if (static_cast<int>(b8) > stage1_tbin) {
      const int pos = atomicAdd(&s_out_cnt, 1);
      row_idx[pos] = static_cast<int32_t>(idx);
    } else if (rem > 0 && static_cast<int>(b8) == stage1_tbin) {
      const int cpos = atomicAdd(&s_cand_cnt, 1);
      if (cpos < kMaxSmemCand) {
        s_cand[0][cpos] = static_cast<int32_t>(idx);
      }
    }
  }
  __syncthreads();

  // Stage 2: exact 32-bit radix refinement for threshold bucket when rem > 0.
  if (rem > 0) {
    const int stage1_cand_cnt = s_cand_cnt;
    __syncthreads();  // Snapshot stage1_cand_cnt on all warps before thread 0 resets s_cand_cnt.
    if (stage1_cand_cnt <= kMaxSmemCand) {
      // Subcase 2a: ping-pong inside SMEM s_cand[2][4096].
      int src = 0;
      int cur_n = stage1_cand_cnt;
      for (int round = 0; round < 4 && rem > 0; ++round) {
        const int shift = 24 - round * 8;
        if (tx <= kRadix) s_hist[tx] = 0;
        if (tx == 0) {
          s_cand_cnt = 0;
          s_tbin = 0;
        }
        __syncthreads();

        for (int i = tx; i < cur_n; i += kBlockSize) {
          const uint32_t u32 = score_to_u32(row_in[s_cand[src][i]], canonical);
          atomicAdd(&s_hist[(u32 >> shift) & 0xFFu], 1);
        }
        __syncthreads();

        suffix_sum_256(s_hist);
        if (tx < kRadix && s_hist[tx] > rem && s_hist[tx + 1] <= rem) {
          s_tbin = tx;
        }
        __syncthreads();

        const int tbin = s_tbin;
        rem -= s_hist[tbin + 1];
        const int dst = 1 - src;
        __syncthreads();

        for (int i = tx; i < cur_n; i += kBlockSize) {
          const int32_t cidx = s_cand[src][i];
          const int sub = static_cast<int>((score_to_u32(row_in[cidx], canonical) >> shift) & 0xFFu);
          if (sub > tbin) {
            const int pos = atomicAdd(&s_out_cnt, 1);
            row_idx[pos] = cidx;
          } else if (rem > 0 && sub == tbin) {
            const int cpos = atomicAdd(&s_cand_cnt, 1);
            s_cand[dst][cpos] = cidx;
          }
        }
        __syncthreads();
        src = dst;
        cur_n = s_cand_cnt;
        __syncthreads();  // Snapshot cur_n on all warps before next round or tie-break zeroes s_cand_cnt.
      }

      // Exact tie-break when remaining candidates share identical 32-bit canonical score.
      if (rem > 0) {
        if (!canonical) {
          const int base_out = s_out_cnt;
          for (int i = tx; i < rem; i += kBlockSize) {
            row_idx[base_out + i] = s_cand[src][i];
          }
          __syncthreads();
        } else {
          // Ascending 4-round radix-select on distinct uint32_t cidx in s_cand[src][0..cur_n).
          for (int round = 0; round < 4 && rem > 0; ++round) {
            const int shift = 24 - round * 8;
            if (tx <= kRadix) s_hist[tx] = 0;
            if (tx == 0) {
              s_cand_cnt = 0;
              s_tbin = 0;
            }
            __syncthreads();

            for (int i = tx; i < cur_n; i += kBlockSize) {
              const uint32_t key = static_cast<uint32_t>(s_cand[src][i]);
              atomicAdd(&s_hist[(key >> shift) & 0xFFu], 1);
            }
            __syncthreads();

            prefix_sum_256(s_hist);
            if (tx < kRadix && s_hist[tx] < rem && s_hist[tx + 1] >= rem) {
              s_tbin = tx;
            }
            __syncthreads();

            const int tbin = s_tbin;
            const bool emit_eq = (s_hist[tbin + 1] == rem) || (round == 3);
            rem = emit_eq ? 0 : (rem - s_hist[tbin]);
            const int dst = 1 - src;
            __syncthreads();

            for (int i = tx; i < cur_n; i += kBlockSize) {
              const int32_t cidx = s_cand[src][i];
              const int sub = static_cast<int>((static_cast<uint32_t>(cidx) >> shift) & 0xFFu);
              if (sub < tbin || (emit_eq && sub == tbin)) {
                const int pos = atomicAdd(&s_out_cnt, 1);
                row_idx[pos] = cidx;
              } else if (!emit_eq && sub == tbin) {
                const int cpos = atomicAdd(&s_cand_cnt, 1);
                s_cand[dst][cpos] = cidx;
              }
            }
            __syncthreads();
            src = dst;
            cur_n = s_cand_cnt;
            __syncthreads();  // Snapshot cur_n on all warps before next round zeroes s_cand_cnt.
          }
        }
      }
    } else {
      // Subcase 2b: Stage-1 >4096 candidate overflow fallback (streaming over [0, length)).
      uint32_t prefix_val = 0u;
      uint32_t prefix_mask = 0u;
      for (int round = 0; round < 4 && rem > 0; ++round) {
        const int shift = 24 - round * 8;
        if (tx <= kRadix) s_hist[tx] = 0;
        if (tx == 0) s_tbin = 0;
        __syncthreads();

        for (int64_t idx = tx; idx < len64; idx += kBlockSize) {
          const float v = row_in[idx];
          if (static_cast<int>(score_to_u8(v, canonical)) == stage1_tbin) {
            const uint32_t u32 = score_to_u32(v, canonical);
            if ((u32 & prefix_mask) == prefix_val) {
              atomicAdd(&s_hist[(u32 >> shift) & 0xFFu], 1);
            }
          }
        }
        __syncthreads();

        suffix_sum_256(s_hist);
        if (tx < kRadix && s_hist[tx] > rem && s_hist[tx + 1] <= rem) {
          s_tbin = tx;
        }
        __syncthreads();

        const int tbin = s_tbin;
        rem -= s_hist[tbin + 1];
        __syncthreads();

        for (int64_t idx = tx; idx < len64; idx += kBlockSize) {
          const float v = row_in[idx];
          if (static_cast<int>(score_to_u8(v, canonical)) == stage1_tbin) {
            const uint32_t u32 = score_to_u32(v, canonical);
            if ((u32 & prefix_mask) == prefix_val) {
              if (static_cast<int>((u32 >> shift) & 0xFFu) > tbin) {
                const int pos = atomicAdd(&s_out_cnt, 1);
                row_idx[pos] = static_cast<int32_t>(idx);
              }
            }
          }
        }
        __syncthreads();

        prefix_val |= (static_cast<uint32_t>(tbin) << shift);
        prefix_mask |= (0xFFu << shift);
      }

      if (rem > 0) {
        // Pick the `rem` smallest logical indices matching exact 32-bit score prefix_val.
        int base_out = s_out_cnt;
        const int lane = tx & 31;
        const int wid = tx >> 5;
        const unsigned lane_lt = (1u << lane) - 1u;
        for (int64_t chunk_start = 0; chunk_start < len64 && rem > 0; chunk_start += kBlockSize) {
          const int64_t idx = chunk_start + tx;
          bool match = false;
          if (idx < len64) {
            const float v = row_in[idx];
            if (static_cast<int>(score_to_u8(v, canonical)) == stage1_tbin &&
                score_to_u32(v, canonical) == prefix_val) {
              match = true;
            }
          }
          const unsigned ballot = __ballot_sync(0xffffffffu, match);
          const int lane_off = __popc(ballot & lane_lt);
          if (lane == 0) s_warp[wid] = __popc(ballot);
          __syncthreads();

          int warp_base = 0;
          int chunk_total = 0;
          #pragma unroll
          for (int w = 0; w < kBlockSize / 32; ++w) {
            const int wt = s_warp[w];
            if (w < wid) warp_base += wt;
            chunk_total += wt;
          }
          const int rank = warp_base + lane_off;
          if (match && rank < rem) {
            row_idx[base_out + rank] = static_cast<int32_t>(idx);
          }
          const int taken = (rem < chunk_total) ? rem : chunk_total;
          base_out += taken;
          rem -= taken;
          __syncthreads();
        }
      }
    }
  }

  // Finalize: canonical ascending sort (via SMEM bitonic for K <= 4096).
  if (canonical && K > 1) {
    for (int i = tx; i < K_pad; i += kBlockSize) {
      s_cand[0][i] = (i < K) ? row_idx[i] : INT_MAX;
    }
    __syncthreads();
    bitonic_sort_asc_pow2(s_cand[0], K_pad);
    for (int i = tx; i < K; i += kBlockSize) {
      row_idx[i] = s_cand[0][i];
    }
  }
}

}  // namespace

torch::Tensor launch_canonical_radix_topk_idx(
    torch::Tensor scores,
    torch::Tensor lo_blk,
    torch::Tensor hi_blk,
    int64_t K,
    bool canonical) {
  TORCH_CHECK(scores.is_cuda(), "scores must be a CUDA tensor");
  TORCH_CHECK(scores.dtype() == torch::kFloat32, "scores must be float32");
  TORCH_CHECK(scores.dim() == 2, "scores must be 2D");
  TORCH_CHECK(scores.stride(1) == 1, "scores last dimension must be contiguous (stride(1) == 1)");
  const int64_t M = scores.size(0);
  const int64_t N = scores.size(1);
  TORCH_CHECK(M >= 0 && M <= INT_MAX, "M out of int32 range");
  TORCH_CHECK(N >= 0 && N <= INT_MAX, "N out of int32 range");
  TORCH_CHECK(K >= 0 && K <= kMaxSmemCand, "K must be in [0, 4096]");
  TORCH_CHECK(
      lo_blk.is_cuda() && lo_blk.device() == scores.device() && lo_blk.dtype() == torch::kInt32 &&
          lo_blk.dim() == 1 && lo_blk.is_contiguous() && lo_blk.size(0) == M,
      "lo_blk must be contiguous 1D int32 CUDA tensor of length M on scores.device()");
  TORCH_CHECK(
      hi_blk.is_cuda() && hi_blk.device() == scores.device() && hi_blk.dtype() == torch::kInt32 &&
          hi_blk.dim() == 1 && hi_blk.is_contiguous() && hi_blk.size(0) == M,
      "hi_blk must be contiguous 1D int32 CUDA tensor of length M on scores.device()");

  c10::cuda::CUDAGuard device_guard(scores.device());
  auto out_idx = torch::empty({M, K}, scores.options().dtype(torch::kInt32));
  if (M == 0 || K == 0) {
    return out_idx;
  }
  int32_t k_pad = 2;
  while (k_pad < K) k_pad <<= 1;
  auto stream = at::cuda::getCurrentCUDAStream(scores.device().index());
  canonical_radix_ragged_topk_idx_kernel<<<static_cast<unsigned int>(M), kBlockSize, 0, stream>>>(
      scores.data_ptr<float>(),
      lo_blk.data_ptr<int32_t>(),
      hi_blk.data_ptr<int32_t>(),
      out_idx.data_ptr<int32_t>(),
      scores.stride(0),
      static_cast<int32_t>(M),
      static_cast<int32_t>(N),
      static_cast<int32_t>(K),
      k_pad,
      canonical);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out_idx;
}
"""

_CUDA_RADIX_EXT = None
_CUDA_RADIX_TRIED = False
_CUDA_RADIX_LAST_ERROR: Exception | None = None


def _get_cuda_radix_ext(*, raise_on_error: bool = False):
    global _CUDA_RADIX_EXT, _CUDA_RADIX_TRIED, _CUDA_RADIX_LAST_ERROR
    if not _CUDA_RADIX_TRIED:
        _CUDA_RADIX_TRIED = True
        try:
            from torch.utils.cpp_extension import load_inline

            _CUDA_RADIX_EXT = load_inline(
                name="qsa_canonical_radix_topk_v2_idx",
                cpp_sources="torch::Tensor launch_canonical_radix_topk_idx(torch::Tensor, torch::Tensor, torch::Tensor, int64_t, bool);",
                cuda_sources=_RADIX_TOPK_CUDA_SRC,
                functions=["launch_canonical_radix_topk_idx"],
                extra_cuda_cflags=["-O3"],
                with_cuda=True,
                verbose=False,
            )
            _CUDA_RADIX_LAST_ERROR = None
        except Exception as exc:
            _CUDA_RADIX_EXT = None
            _CUDA_RADIX_LAST_ERROR = exc
    if raise_on_error and _CUDA_RADIX_EXT is None:
        raise RuntimeError(
            f"CUDA canonical radix Top-K extension failed to build: {_CUDA_RADIX_LAST_ERROR}"
        ) from _CUDA_RADIX_LAST_ERROR
    return _CUDA_RADIX_EXT


def cuda_radix_ragged_topk(
    logits: Tensor,
    lo_blk: Tensor,
    hi_blk: Tensor,
    k: int,
    *,
    canonical: bool,
    raise_on_error: bool = False,
) -> Tensor | None:
    """Launch O(N) 2-pass CUDA Canonical Radix-Select Top-K returning ``[M, k]`` int32 IDs (or None if unavailable)."""
    ext = _get_cuda_radix_ext(raise_on_error=raise_on_error)
    if ext is None:
        return None
    return ext.launch_canonical_radix_topk_idx(logits, lo_blk, hi_blk, k, canonical)
