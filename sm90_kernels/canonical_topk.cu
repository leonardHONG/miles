#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <cub/block/block_radix_sort.cuh>
#include <torch/extension.h>
#include <cstdint>
#include <limits>
#include <optional>
namespace {
constexpr int threads = 128;
constexpr int shortlist_size = 1024;
constexpr int items = shortlist_size / threads;
constexpr int warps = threads / 32;
constexpr int coarse_bins = 2048;
constexpr int low_bits = 18;
constexpr uint32_t octave_offset = 96u << 5;
using Sort = cub::BlockRadixSort<uint64_t, threads, items>;

__device__ __forceinline__ uint32_t order_key(float x) {
    uint32_t bits = __float_as_uint(x);
    const uint32_t magnitude = bits & 0x7fffffffu;
    if (magnitude == 0) bits = 0;
    if (magnitude > 0x7f800000u) return 0;
    return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

__device__ __forceinline__ uint64_t ranked(uint32_t bits, int index) {
    return uint64_t(bits) << 32 | ~uint32_t(index);
}

__device__ __forceinline__ void add_bin(int* histogram, int bin, unsigned active, int lane) {
    const unsigned peers = __match_any_sync(active, bin);
    if (lane == __ffs(peers) - 1) atomicAdd(histogram + bin, __popc(peers));
}

// Peel up to three scores at each end; visit is warp-uniform for ballots.
template <typename Visit>
__device__ __forceinline__ void scan(const float* src, int begin, int end, Visit visit) {
    const int tid = threadIdx.x;
    const int misalignment = (reinterpret_cast<uintptr_t>(src + begin) / sizeof(float)) & 3;
    const int64_t first = min(int64_t(end), int64_t(begin) + ((4 - misalignment) & 3));
    const int nvec = (end - first) / 4;
    const auto* vec = reinterpret_cast<const float4*>(src + first);
    const int64_t prefix = int64_t(begin) + tid;
    if (first > begin) {
        const bool ok = prefix < first && prefix < end;
        visit(ok ? src[prefix] : 0.f, prefix, ok);
    }
    for (int base = 0; base < nvec; base += threads) {
        const int i = base + tid;
        const int64_t j = first + 4LL * i;
        const bool active = i < nvec;
        const float4 x = active ? vec[i] : float4{};
        visit(x.x, j, active);
        visit(x.y, j + 1, active);
        visit(x.z, j + 2, active);
        visit(x.w, j + 3, active);
    }
    const int64_t tail = first + 4LL * nvec + tid;
    if (first + 4LL * nvec < end) visit(tail < end ? src[tail] : 0.f, tail, tail < end);
}

__device__ __forceinline__ void emit(int* blocks, int* tokens, int rank, int index,
                                     int token_base, int block_base, int limit, int ratio) {
    blocks[rank] = index;
    if (!tokens) return;
    const int64_t start = int64_t(token_base) + (int64_t(index) - block_base) * ratio;
    for (int i = 0; i < ratio; ++i) {
        const int64_t token = start + i;
        // The causal query position is an inclusive token limit.
        tokens[rank * ratio + i] =
            index >= 0 && token >= token_base && token <= limit ? int(token) : -1;
    }
}

__global__ void select(const float* __restrict__ scores, const int* lo, const int* hi,
                       const int* token_base, const int* block_base, const int* limit,
                       int* blocks, int* tokens, int nb, int64_t row_stride, int k, int ratio, bool include_tail_block) {
    const int row = blockIdx.x, tid = threadIdx.x;
    const int lane = tid % 32, warp = tid / 32;
    const int begin = max(0, min(lo[row], nb));
    const int end = max(begin, min(hi[row], nb));
    const int size = end - begin;
    const int take = min(k, size);
    const float* src = nb ? scores + int64_t(row) * row_stride : scores;
    blocks += int64_t(row) * (k + int(include_tail_block));
    if (tokens) tokens += int64_t(row) * k * ratio;
    if (include_tail_block && tid == 0) {
        const int64_t length = int64_t(limit[row]) - token_base[row] + 1;
        const int64_t tail = int64_t(block_base[row]) + length / ratio;
        blocks[k] = length > 0 && (length % ratio) && tail >= begin && tail < nb ? int(tail) : -1;
    }

    __shared__ union {
        int histogram[coarse_bins];
        Sort::TempStorage sort;
    } scratch;
    int* histogram = scratch.histogram;
    __shared__ int highest_bin, survivors, emitted, remaining, refine_bits;
    __shared__ int n_greater[warps], n_equal[warps];
    __shared__ uint32_t threshold;
    __shared__ uint64_t picked[shortlist_size];
    uint64_t keys[items] = {};
    if (size <= k) {
        if (size > 0) {
            #pragma unroll
            for (int i = 0; i < items; ++i) {
                const int j = tid * items + i;
                const int idx = begin + (j < size ? j : 0);
                const uint64_t entry = ranked(order_key(src[idx]), idx);
                keys[i] = j < size ? entry : 0ull;
            }
        }
    } else {
        for (int b = tid; b < coarse_bins; b += threads) histogram[b] = 0;
        if (tid == 0) {
            highest_bin = 0;
            survivors = size;
            emitted = 0;
            remaining = k;
            refine_bits = 32;
            threshold = 0;
        }
        __syncthreads();
        // Thirty-two bins per octave; accumulate bin zero before touching shared memory.
        const uint32_t initial = order_key(src[begin]);
        int local_max = 0, zeros = 0;
        bool different = false;
        scan(src, begin, end, [&](float x, int64_t, bool active) {
            if (active) {
                const uint32_t shifted = __float_as_uint(x) >> low_bits;
                const int bin = x > 0.f && shifted > octave_offset
                    ? min(coarse_bins - 1, int(shifted - octave_offset)) : 0;
                if (bin) atomicAdd(histogram + bin, 1);
                else ++zeros;
                local_max = max(local_max, bin);
                different |= order_key(x) != initial;
            }
        });
        const int warp_max = __reduce_max_sync(0xffffffffu, local_max);
        const int warp_zeros = __reduce_add_sync(0xffffffffu, zeros);
        if (lane == 0) {
            atomicMax(&highest_bin, warp_max);
            if (warp_zeros) atomicAdd(histogram, warp_zeros);
        }
        if (!__syncthreads_or(different)) {
            for (int j = tid; j < k; j += threads)
                emit(blocks, tokens, j, begin + j, token_base[row], block_base[row], limit[row], ratio);
            return;
        }
        if (tid == 0) {
            int sum = 0;
            for (int b = highest_bin; b >= 0; --b) {
                const int count = histogram[b];
                if (sum + count >= k) {
                    survivors = sum + count;
                    const bool full = survivors > shortlist_size && (b == 0 || b == coarse_bins - 1);
                    remaining = full ? k : k - sum;
                    refine_bits = full ? 32 : low_bits;
                    threshold = !full && b ? (0x80000000u | ((octave_offset + b) << low_bits)) : 0;
                    break;
                }
                sum += count;
            }
            emitted = 0;
        }
        __syncthreads();
        // Refine only the ambiguous prefix until the full keys fit in the sorter.
        for (int left = refine_bits; left > 0 && survivors > shortlist_size; left -= 8) {
            const int shift = max(0, left - 8);
            const int bins = 1 << (left - shift);
            for (int b = tid; b < bins; b += threads) histogram[b] = 0;
            __syncthreads();
            const uint32_t prefix = threshold;
            const uint32_t prefix_mask = left == 32 ? 0u : 0xffffffffu << left;
            for (int64_t j = int64_t(begin) + tid; j - tid < end; j += threads) {
                const uint32_t key = j < end ? order_key(src[j]) : 0;
                const bool active = j < end && (key & prefix_mask) == prefix;
                const unsigned lanes = __ballot_sync(0xffffffffu, active);
                if (active) add_bin(histogram, (key >> shift) & (bins - 1), lanes, lane);
            }
            __syncthreads();
            if (tid == 0) {
                for (int b = bins - 1; b >= 0; --b) {
                    if (remaining <= histogram[b]) {
                        threshold |= uint32_t(b) << shift;
                        survivors = k - remaining + histogram[b];
                        break;
                    }
                    remaining -= histogram[b];
                }
            }
            __syncthreads();
        }
        if (survivors <= shortlist_size) {
            scan(src, begin, end, [&](float x, int64_t j, bool active) {
                const uint32_t key = order_key(x);
                const bool keep = active && key >= threshold;
                const unsigned mask = __ballot_sync(0xffffffffu, keep);
                if (keep) {
                    const int leader = __ffs(mask) - 1;
                    int start = lane == leader ? atomicAdd(&emitted, __popc(mask)) : 0;
                    start = __shfl_sync(mask, start, leader);
                    picked[start + __popc(mask & ((1u << lane) - 1))] = ranked(key, j);
                }
            });
        } else {
            // Contiguous warp partitions give equal keys a stable global prefix.
            const uint32_t cut = threshold;
            const int64_t warp_size = ((int64_t(size) + threads - 1) / threads) * 32;
            const int64_t warp_begin = begin + warp * warp_size;
            const int64_t warp_end = min(int64_t(end), warp_begin + warp_size);
            int greater = 0, equal = 0;
            for (int64_t j = warp_begin + lane; j - lane < warp_end; j += 32) {
                const uint32_t key = j < warp_end ? order_key(src[j]) : 0;
                greater += __popc(__ballot_sync(0xffffffffu, j < warp_end && key > cut));
                equal += __popc(__ballot_sync(0xffffffffu, j < warp_end && key == cut));
            }
            if (lane == 0) { n_greater[warp] = greater; n_equal[warp] = equal; }
            __syncthreads();
            int g = 0, e = 0, total_g = 0;
            #pragma unroll
            for (int w = 0; w < warps; ++w) {
                total_g += n_greater[w];
                if (w < warp) { g += n_greater[w]; e += n_equal[w]; }
            }
            e += total_g;
            const unsigned lower_lanes = (1u << lane) - 1;
            for (int64_t j = warp_begin + lane; j - lane < warp_end; j += 32) {
                const uint32_t key = j < warp_end ? order_key(src[j]) : 0;
                const unsigned gmask = __ballot_sync(0xffffffffu, j < warp_end && key > cut);
                const unsigned emask = __ballot_sync(0xffffffffu, j < warp_end && key == cut);
                const int index = e + __popc(emask & lower_lanes);
                if (j < warp_end && key > cut) {
                    const int dst = g + __popc(gmask & lower_lanes);
                    if (dst < shortlist_size) picked[dst] = ranked(key, j);
                }
                if (j < warp_end && key == cut && index < k)
                    picked[index] = ranked(key, j);
                g += __popc(gmask);
                e += __popc(emask);
            }
        }
        __syncthreads();
        const int count = survivors <= shortlist_size ? survivors : k;
        #pragma unroll
        for (int i = 0; i < items; ++i) {
            const int j = tid * items + i;
            const uint64_t entry = picked[j < count ? j : 0];
            keys[i] = j < count ? entry : 0ull;
        }
    }
    __syncwarp();
    Sort(scratch.sort).SortDescending(keys);
    #pragma unroll
    for (int i = 0; i < items; ++i) {
        const int rank = tid * items + i;
        if (rank < k) {
            const int index = rank < take ? int(~uint32_t(keys[i])) : -1;
            emit(blocks, tokens, rank, index, token_base[row], block_base[row], limit[row], ratio);
        }
    }
}

}  // namespace

void topk(torch::Tensor scores, torch::Tensor lo, torch::Tensor hi,
          torch::Tensor token_start, torch::Tensor block_start, torch::Tensor limit,
          torch::Tensor blocks, std::optional<torch::Tensor> tokens, int k, int ratio,
          bool include_tail_block) {
    TORCH_CHECK(scores.is_cuda() && scores.scalar_type() == at::kFloat && scores.dim() == 2,
                "scores must be CUDA FP32 [tokens, blocks]");
    const int64_t t = scores.size(0), nb = scores.size(1);
    constexpr int max_int = std::numeric_limits<int>::max();
    TORCH_CHECK(t <= max_int && nb <= max_int && scores.stride(1) == 1 && scores.stride(0) >= nb,
                "unsupported score shape or stride");
    for (const auto& v : {lo, hi, token_start, block_start, limit})
        TORCH_CHECK(v.device() == scores.device() && v.scalar_type() == at::kInt &&
                    v.is_contiguous() && v.dim() == 1 && v.size(0) == t, "invalid int32 QSA row metadata");
    TORCH_CHECK(k > 0 && k <= 512 && ratio > 0 && ratio <= max_int / k, "unsupported top-k or ratio");
    const auto valid_output = [&](const torch::Tensor& tensor, int width) {
        return tensor.device() == scores.device() && tensor.scalar_type() == at::kInt &&
            tensor.is_contiguous() && tensor.dim() == 2 && tensor.size(0) == t &&
            tensor.size(1) == width;
    };
    TORCH_CHECK(valid_output(blocks, k + int(include_tail_block)), "invalid block output");
    TORCH_CHECK(!include_tail_block || !tokens, "include_tail_block=true requires tokens=None");
    TORCH_CHECK(!tokens || valid_output(*tokens, k * ratio), "invalid token output");
    if (!t) return;

    c10::cuda::CUDAGuard guard(scores.device());
    select<<<t, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        scores.data_ptr<float>(), lo.data_ptr<int>(), hi.data_ptr<int>(), token_start.data_ptr<int>(),
        block_start.data_ptr<int>(), limit.data_ptr<int>(), blocks.data_ptr<int>(), tokens ? tokens->data_ptr<int>() : nullptr,
        nb, scores.stride(0), k, ratio, include_tail_block);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
