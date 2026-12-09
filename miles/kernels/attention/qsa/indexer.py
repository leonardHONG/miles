"""Fused Triton kernels for QSA indexer operations.

Provides CUDA Triton implementations with exact PyTorch fallbacks for:
  * ``qsa_indexer_rmsnorm``: Gemma-style ``(1 + weight)`` RMSNorm over the last dim.
  * ``qsa_indexer_compress_keys_packed``: atomic-free variable-length block mean pooling.
  * ``qsa_indexer_score``: Tensor-Core ``sum_h(relu(Q @ K^T)) / sqrt(D)`` with causal tile skip.
  * ``qsa_indexer_rope``: single-pass Neox RoPE matching eager per-op rounding bit-for-bit.

All entry points automatically fall back to differentiable PyTorch ops when autograd
recording is enabled and any tensor operand requires gradients.
"""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl
from torch import Tensor


def _needs_grad(*tensors: Tensor) -> bool:
    return torch.is_grad_enabled() and any(t.requires_grad for t in tensors)


def _require_same_device(ref: Tensor, *others: tuple[str, Tensor]) -> None:
    for name, tensor in others:
        if tensor.device != ref.device:
            raise ValueError(f"Expected {name} on {ref.device}, got {tensor.device}")


@triton.jit
def _gemma_rmsnorm_last_dim_kernel(
    X,
    W,
    OUT,
    stride_x,
    stride_o,
    eps,
    D: tl.constexpr,
    D_PAD: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    offs_d = tl.arange(0, D_PAD).to(tl.int64)
    d_mask = offs_d < D
    x = tl.load(X + row * stride_x + offs_d, mask=d_mask, other=0.0).to(tl.float32)
    w = tl.load(W + offs_d, mask=d_mask, other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=0) / D
    y = (x * tl.rsqrt(var + eps)) * (1.0 + w)
    tl.store(OUT + row * stride_o + offs_d, y.to(OUT.dtype.element_ty), mask=d_mask)


def qsa_indexer_rmsnorm(x: Tensor, weight: Tensor, eps: float) -> Tensor:
    """Single-pass Triton Gemma RMSNorm ``(1 + weight)`` on CUDA, with exact PyTorch fallback."""
    _require_same_device(x, ("weight", weight))
    if (
        _needs_grad(x, weight)
        or not x.is_cuda
        or x.dtype == torch.float64
        or x.numel() == 0
        or x.shape[-1] > 4096
        or weight.ndim != 1
        or weight.shape[0] != x.shape[-1]
    ):
        acc = x.dtype if x.dtype in (torch.float32, torch.float64) else torch.float32
        xa = x.to(acc)
        var = xa.pow(2).mean(dim=-1, keepdim=True)
        return ((xa * torch.rsqrt(var + eps)) * (1.0 + weight.to(acc))).to(x.dtype)

    orig_shape = x.shape
    dim = orig_shape[-1]
    x2 = x.reshape(-1, dim).contiguous()
    w = weight.contiguous()
    out = torch.empty_like(x2)
    d_pad = max(triton.next_power_of_2(dim), 16)
    num_warps = 4 if d_pad <= 512 else 8
    with torch.cuda.device(x2.device):
        _gemma_rmsnorm_last_dim_kernel[(x2.shape[0],)](
            x2,
            w,
            out,
            x2.stride(0),
            out.stride(0),
            eps,
            D=dim,
            D_PAD=d_pad,
            num_warps=num_warps,
        )
    return out.reshape(orig_shape)


@triton.jit
def _compress_keys_mean_packed_kernel(
    TOKEN_K,
    BLK_FIRST,
    BLK_LAST,
    OUT,
    stride_kt,
    stride_ot,
    num_tokens,
    D: tl.constexpr,
    D_PAD: tl.constexpr,
):
    pid_b = tl.program_id(0).to(tl.int64)
    first = tl.load(BLK_FIRST + pid_b).to(tl.int64)
    last = tl.load(BLK_LAST + pid_b).to(tl.int64)
    first = tl.maximum(first, 0)
    last = tl.minimum(last, num_tokens - 1)
    offs_d = tl.arange(0, D_PAD).to(tl.int64)
    d_mask = offs_d < D
    acc = tl.zeros((D_PAD,), tl.float32)
    for t in range(first, last + 1):
        val = tl.load(TOKEN_K + t * stride_kt + offs_d, mask=d_mask, other=0.0).to(tl.float32)
        acc += val
    cnt = tl.maximum(last - first + 1, 1).to(tl.float32)
    tl.store(OUT + pid_b * stride_ot + offs_d, (acc / cnt).to(OUT.dtype.element_ty), mask=d_mask)


def qsa_indexer_compress_keys_packed(
    token_k: Tensor,
    block_first_token: Tensor,
    block_last_token: Tensor,
    num_blocks: int,
) -> Tensor:
    """Atomic-free single-pass Triton mean pooling over packed variable-length blocks."""
    _require_same_device(
        token_k,
        ("block_first_token", block_first_token),
        ("block_last_token", block_last_token),
    )
    dim = token_k.shape[-1]
    if num_blocks == 0:
        out_empty = token_k.new_empty((0, dim))
        if _needs_grad(token_k):
            return out_empty + token_k[:0].sum().to(token_k.dtype)
        return out_empty
    if block_first_token.numel() < num_blocks or block_last_token.numel() < num_blocks:
        raise ValueError(
            f"Expected at least {num_blocks} block bounds, got "
            f"{block_first_token.numel()} and {block_last_token.numel()}"
        )
    if _needs_grad(token_k) or not token_k.is_cuda or token_k.dtype == torch.float64 or dim > 4096:
        acc = token_k.dtype if token_k.dtype in (torch.float32, torch.float64) else torch.float32
        num_tokens = token_k.shape[0]
        first = block_first_token[:num_blocks].to(torch.long).clamp_min(0)
        last = block_last_token[:num_blocks].to(torch.long).clamp_max(num_tokens - 1)
        lengths = (last - first + 1).clamp_min(0)
        if num_tokens == 0 or int(lengths.sum()) == 0:
            zeros = torch.zeros((num_blocks, dim), dtype=token_k.dtype, device=token_k.device)
            if _needs_grad(token_k):
                return zeros + token_k[:0].sum().to(token_k.dtype)
            return zeros
        blk_ids = torch.repeat_interleave(torch.arange(num_blocks, device=token_k.device), lengths)
        starts = torch.repeat_interleave(first, lengths)
        offsets = torch.arange(blk_ids.numel(), device=token_k.device) - torch.repeat_interleave(
            torch.cat([lengths.new_zeros(1), lengths.cumsum(0)[:-1]]), lengths
        )
        tok_ids = starts + offsets
        summed = torch.zeros((num_blocks, dim), dtype=acc, device=token_k.device)
        summed.index_add_(0, blk_ids, token_k[tok_ids].to(acc))
        return (summed / lengths.clamp_min(1).unsqueeze(-1).to(acc)).to(token_k.dtype)

    tk = token_k.contiguous()
    bf = block_first_token.contiguous()
    bl = block_last_token.contiguous()
    out = torch.empty((num_blocks, dim), dtype=tk.dtype, device=tk.device)
    d_pad = max(triton.next_power_of_2(dim), 16)
    num_warps = 4 if d_pad <= 512 else 8
    with torch.cuda.device(tk.device):
        _compress_keys_mean_packed_kernel[(num_blocks,)](
            tk,
            bf,
            bl,
            out,
            tk.stride(0),
            out.stride(0),
            tk.shape[0],
            D=dim,
            D_PAD=d_pad,
            num_warps=num_warps,
        )
    return out


@triton.jit
def _qsa_indexer_score_kernel(
    Q,
    K,
    LO_BLK,
    HI_BLK,
    OUT,
    stride_qm,
    stride_qh,
    stride_kn,
    stride_om,
    M,
    N,
    inv_sqrt_d,
    H: tl.constexpr,
    H_PAD: tl.constexpr,
    BM: tl.constexpr,
    MH: tl.constexpr,
    D: tl.constexpr,
    D_PAD: tl.constexpr,
    BN: tl.constexpr,
    IS_FP32: tl.constexpr,
):
    """Multi-query packed Tensor-Core ``sum_h(relu(Q[m, h] @ K[n]^T)) / sqrt(D)`` with causal tile skip."""
    pid_m = tl.program_id(0).to(tl.int64)
    pid_n = tl.program_id(1).to(tl.int64)

    offs_m = pid_m * BM + tl.arange(0, BM).to(tl.int64)
    m_mask = offs_m < M
    n_start = pid_n * BN
    n_end = n_start + BN
    offs_n = n_start + tl.arange(0, BN).to(tl.int64)
    n_mask = offs_n < N

    lo_b = tl.load(LO_BLK + offs_m, mask=m_mask, other=N).to(tl.int64)
    hi_b = tl.load(HI_BLK + offs_m, mask=m_mask, other=0).to(tl.int64)

    lo_min = tl.min(lo_b, axis=0)
    hi_max = tl.max(hi_b, axis=0)
    out_ptrs = OUT + offs_m[:, None] * stride_om + offs_n[None, :]
    out_mask = m_mask[:, None] & n_mask[None, :]

    if (n_end <= lo_min) | (n_start >= hi_max):
        tl.store(out_ptrs, tl.full((BM, BN), float("-inf"), tl.float32), mask=out_mask)
    else:
        offs_d = tl.arange(0, D_PAD).to(tl.int64)
        d_mask = offs_d < D
        offs_mh = tl.arange(0, MH).to(tl.int64)
        q_idx = pid_m * BM + (offs_mh // H_PAD)
        h_idx = offs_mh % H_PAD
        qh_mask = (q_idx < M) & (h_idx < H)

        q_tile = tl.load(
            Q + q_idx[:, None] * stride_qm + h_idx[:, None] * stride_qh + offs_d[None, :],
            mask=qh_mask[:, None] & d_mask[None, :],
            other=0.0,
        )
        k_tile = tl.load(
            K + offs_n[:, None] * stride_kn + offs_d[None, :],
            mask=n_mask[:, None] & d_mask[None, :],
            other=0.0,
        )
        if IS_FP32:
            s = tl.dot(q_tile, tl.trans(k_tile), input_precision="ieee")
        else:
            s = tl.dot(q_tile, tl.trans(k_tile))
        # Use `s < 0.0` so NaN propagates identically to torch.relu.
        s = tl.where(s < 0.0, 0.0, s)
        s3 = tl.reshape(s, (BM, H_PAD, BN))
        if H < H_PAD:
            h_valid = (tl.arange(0, H_PAD) < H)[None, :, None]
            s3 = tl.where(h_valid, s3, 0.0)
        logits = tl.sum(s3, axis=1) * inv_sqrt_d
        valid = out_mask & (offs_n[None, :] >= lo_b[:, None]) & (offs_n[None, :] < hi_b[:, None])
        logits = tl.where(valid, logits, float("-inf"))
        tl.store(out_ptrs, logits, mask=out_mask)


def can_use_qsa_indexer_score(q: Tensor, block_k: Tensor) -> bool:
    """Single source of truth for whether ``qsa_indexer_score`` runs its fused Triton kernel."""
    if q.ndim != 3 or block_k.ndim != 2 or q.shape[-1] != block_k.shape[-1]:
        return False
    m, h, dim = q.shape
    n = block_k.shape[0]
    # Keep 2-stage (BM*H_PAD <= 64, BN=128) SMEM tiles within the 227 KiB Hopper/Blackwell budget.
    max_dim = 128 if q.dtype == torch.float32 else 256
    return (
        not _needs_grad(q, block_k)
        and q.is_cuda
        and q.device == block_k.device
        and q.dtype == block_k.dtype
        and q.dtype != torch.float64
        and m > 0
        and n > 0
        and h <= 64
        and dim <= max_dim
    )


def qsa_indexer_score(
    q: Tensor,
    block_k: Tensor,
    lo_blk: Tensor,
    hi_blk: Tensor,
) -> Tensor:
    """Compute fused QSA indexer logits ``[M, N]`` fp32 without materializing ``[M, N, H]``."""
    _require_same_device(q, ("block_k", block_k), ("lo_blk", lo_blk), ("hi_blk", hi_blk))
    if q.ndim != 3 or block_k.ndim != 2 or q.shape[-1] != block_k.shape[-1]:
        raise ValueError(f"Expected q [M, H, D] and block_k [N, D], got {tuple(q.shape)} and {tuple(block_k.shape)}")
    m, h, dim = q.shape
    n = block_k.shape[0]
    if lo_blk.shape != (m,) or hi_blk.shape != (m,):
        raise ValueError(f"Expected lo_blk/hi_blk shape ({m},), got {tuple(lo_blk.shape)} and {tuple(hi_blk.shape)}")
    inv_sqrt_d = 1.0 / math.sqrt(dim)

    if not can_use_qsa_indexer_score(q, block_k):
        scores = torch.einsum("mhd,nd->mnh", q.float(), block_k.float())
        logits = torch.relu(scores).sum(dim=-1) * inv_sqrt_d
        blocks = torch.arange(n, device=q.device).unsqueeze(0)
        valid = (blocks >= lo_blk.unsqueeze(1)) & (blocks < hi_blk.unsqueeze(1))
        return logits.masked_fill(~valid, float("-inf"))

    qc = q.contiguous()
    kc = block_k.contiguous()
    lo_c = lo_blk.contiguous()
    hi_c = hi_blk.contiguous()
    out = torch.empty((m, n), dtype=torch.float32, device=qc.device)

    h_pad = triton.next_power_of_2(h)
    bm = max(1, min(64 // h_pad, 16))
    if bm * h_pad < 16:
        bm = 16 // h_pad
    mh = bm * h_pad
    d_pad = max(triton.next_power_of_2(dim), 16)
    bn = 128 if n >= 128 else max(triton.next_power_of_2(n), 16)
    grid = (triton.cdiv(m, bm), triton.cdiv(n, bn))
    with torch.cuda.device(qc.device):
        _qsa_indexer_score_kernel[grid](
            qc,
            kc,
            lo_c,
            hi_c,
            out,
            qc.stride(0),
            qc.stride(1),
            kc.stride(0),
            out.stride(0),
            m,
            n,
            inv_sqrt_d,
            H=h,
            H_PAD=h_pad,
            BM=bm,
            MH=mh,
            D=dim,
            D_PAD=d_pad,
            BN=bn,
            IS_FP32=(qc.dtype == torch.float32),
            num_warps=4,
            num_stages=2,
        )
    return out


@triton.jit
def _fused_indexer_rope_kernel(
    X,
    COS,
    SIN,
    POS,
    OUT,
    stride_xt,
    stride_xh,
    stride_ct,
    stride_ot,
    stride_oh,
    table_len,
    HALF: tl.constexpr,
    HALF_PAD: tl.constexpr,
    TAIL: tl.constexpr,
    TAIL_PAD: tl.constexpr,
    IS_BF16: tl.constexpr,
):
    """Single-pass Neox RoPE matching eager PyTorch/SGLang bit-for-bit (including per-op rounding)."""
    pid_t = tl.program_id(0).to(tl.int64)
    pid_h = tl.program_id(1).to(tl.int64)

    pos = tl.load(POS + pid_t).to(tl.int64)
    pos = tl.where(pos < 0, pos + table_len, pos)
    in_bounds = (pos >= 0) & (pos < table_len)
    tl.device_assert(in_bounds, "qsa_indexer_rope: position index out of bounds")
    safe_pos = tl.where(in_bounds, pos, 0)

    offs_h = tl.arange(0, HALF_PAD).to(tl.int64)
    h_mask = offs_h < HALF
    tbl_mask = h_mask & in_bounds

    x_base = X + pid_t * stride_xt + pid_h * stride_xh
    o_base = OUT + pid_t * stride_ot + pid_h * stride_oh

    c = tl.load(COS + safe_pos * stride_ct + offs_h, mask=tbl_mask, other=0.0)
    s = tl.load(SIN + safe_pos * stride_ct + offs_h, mask=tbl_mask, other=0.0)
    x1 = tl.load(x_base + offs_h, mask=h_mask, other=0.0)
    x2 = tl.load(x_base + HALF + offs_h, mask=h_mask, other=0.0)

    x1f, x2f = x1.to(tl.float32), x2.to(tl.float32)
    cf, sf = c.to(tl.float32), s.to(tl.float32)
    p1 = tl.extra.cuda.libdevice.mul_rn(x1f, cf)
    p2 = tl.extra.cuda.libdevice.mul_rn(x2f, sf)
    q1 = tl.extra.cuda.libdevice.mul_rn(x2f, cf)
    q2 = tl.extra.cuda.libdevice.mul_rn(x1f, sf)
    if IS_BF16:
        # Match eager bf16 RTNE rounding per op (Triton default `.to(bf16)` uses RTZ).
        p1 = tl.cast(p1, tl.bfloat16, fp_downcast_rounding="rtne").to(tl.float32)
        p2 = tl.cast(p2, tl.bfloat16, fp_downcast_rounding="rtne").to(tl.float32)
        q1 = tl.cast(q1, tl.bfloat16, fp_downcast_rounding="rtne").to(tl.float32)
        q2 = tl.cast(q2, tl.bfloat16, fp_downcast_rounding="rtne").to(tl.float32)
        o1 = tl.cast(tl.extra.cuda.libdevice.sub_rn(p1, p2), tl.bfloat16, fp_downcast_rounding="rtne")
        o2 = tl.cast(tl.extra.cuda.libdevice.add_rn(q1, q2), tl.bfloat16, fp_downcast_rounding="rtne")
    else:
        # Disable FMA fusion via IEEE libdevice ops so FP32 is bit-identical to eager mul + sub/add.
        o1 = tl.extra.cuda.libdevice.sub_rn(p1, p2).to(OUT.dtype.element_ty)
        o2 = tl.extra.cuda.libdevice.add_rn(q1, q2).to(OUT.dtype.element_ty)

    tl.store(o_base + offs_h, o1, mask=h_mask)
    tl.store(o_base + HALF + offs_h, o2, mask=h_mask)

    if TAIL > 0:
        offs_tail = tl.arange(0, TAIL_PAD).to(tl.int64)
        t_mask = offs_tail < TAIL
        tail_v = tl.load(x_base + 2 * HALF + offs_tail, mask=t_mask, other=0.0)
        tl.store(o_base + 2 * HALF + offs_tail, tail_v, mask=t_mask)


def qsa_indexer_rope(
    x: Tensor,
    cos_table: Tensor,
    sin_table: Tensor,
    positions: Tensor,
) -> Tensor:
    """Single-pass CUDA Triton Neox RoPE on ``x [T, H, D]`` matching eager SGLang bit-for-bit.

    Negative positions wrap via ``pos + table_len`` to match Python indexing. To avoid
    per-layer D2H host syncs, out-of-range positions outside ``[-table_len, table_len)``
    are masked safely to zero on GPU (and trapped by ``tl.device_assert`` under
    ``TRITON_DEBUG=1``). Non-CUDA and ROCm/HIP tensors fall back to eager PyTorch.
    """
    _require_same_device(x, ("cos_table", cos_table), ("sin_table", sin_table), ("positions", positions))
    if x.ndim != 3:
        raise ValueError(f"Expected 3D x [T, H, D], got {tuple(x.shape)}")
    if cos_table.ndim != 2 or sin_table.shape != cos_table.shape:
        raise ValueError(
            f"Expected matching 2D cos_table/sin_table [max_pos, half], got "
            f"{tuple(cos_table.shape)} and {tuple(sin_table.shape)}"
        )
    t_len, h_len, dim = x.shape
    if positions.ndim != 1 or positions.shape[0] != t_len:
        raise ValueError(f"Expected 1D positions of length {t_len}, got {tuple(positions.shape)}")
    table_len, half = cos_table.shape
    if t_len > 0 and table_len == 0:
        raise IndexError("Cannot gather RoPE from an empty cos/sin table")

    if (
        _needs_grad(x, cos_table, sin_table)
        or not x.is_cuda
        or getattr(torch.version, "hip", None) is not None
        or x.dtype not in (torch.bfloat16, torch.float32)
        or cos_table.dtype != x.dtype
        or sin_table.dtype != x.dtype
        or t_len == 0
        or h_len == 0
        or half <= 0
        or 2 * half > dim
        or dim > 4096
    ):
        pos_idx = positions.long()
        cos = cos_table[pos_idx].unsqueeze(-2).to(x.dtype)
        sin = sin_table[pos_idx].unsqueeze(-2).to(x.dtype)
        x1 = x[..., :half]
        x2 = x[..., half : 2 * half]
        return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin, x[..., 2 * half :]], dim=-1)

    xc = x.contiguous()
    cc = cos_table.contiguous()
    sc = sin_table.contiguous()
    pos_c = positions.contiguous()
    out = torch.empty_like(xc)
    tail = dim - 2 * half
    half_pad = max(triton.next_power_of_2(half), 16)
    tail_pad = max(triton.next_power_of_2(tail), 16) if tail > 0 else 16
    num_warps = 2 if (half_pad <= 64 and tail_pad <= 256) else 4
    with torch.cuda.device(xc.device):
        _fused_indexer_rope_kernel[(t_len, h_len)](
            xc,
            cc,
            sc,
            pos_c,
            out,
            xc.stride(0),
            xc.stride(1),
            cc.stride(0),
            out.stride(0),
            out.stride(1),
            table_len,
            HALF=half,
            HALF_PAD=half_pad,
            TAIL=tail,
            TAIL_PAD=tail_pad,
            IS_BF16=(xc.dtype == torch.bfloat16),
            num_warps=num_warps,
        )
    return out


@triton.jit
def _fused_block_ids_to_indexed_kernel(
    BLK_IDS,
    POS,
    ROWS,
    TOK_BLK_START,
    TOK_START,
    OUT_BLK,
    OUT_LO,
    OUT_HI,
    stride_in,
    stride_out,
    T,
    K,
    num_rows,
    RATIO: tl.constexpr,
    BK: tl.constexpr,
):
    """Single-pass conversion of sequence-local block IDs [T, K] -> global_blocks [T, K+1], lo [T], hi [T]."""
    pid_t = tl.program_id(0).to(tl.int64)
    pid_c = tl.program_id(1).to(tl.int64)
    if pid_t >= T:
        return
    row = tl.load(ROWS + pid_t).to(tl.int64)
    i32_max = 2147483647
    row_ok = (row >= 0) & (row < num_rows) & (row <= i32_max)
    safe_row = tl.where(row_ok, row, 0)
    pos = tl.load(POS + pid_t).to(tl.int64)
    blk_base = tl.load(TOK_BLK_START + safe_row, mask=row_ok, other=0).to(tl.int64)
    tok_base = tl.load(TOK_START + safe_row, mask=row_ok, other=0).to(tl.int64)
    bounds_ok = row_ok & (tok_base >= 0) & (tok_base <= i32_max)
    if pid_c == 0:
        lo_val = tl.where(bounds_ok, tok_base, 0).to(tl.int32)
        hi_val = tl.where(bounds_ok, row, -1).to(tl.int32)
        tl.store(OUT_LO + pid_t, lo_val)
        tl.store(OUT_HI + pid_t, hi_val)
    pos_ok = bounds_ok & (pos >= 0)
    complete = tl.where(pos_ok, (pos + 1) // RATIO, 0)
    offs_c = pid_c * BK + tl.arange(0, BK).to(tl.int64)
    in_k = offs_c < K
    is_tail = offs_c == K
    in_out = offs_c <= K
    b = tl.load(BLK_IDS + pid_t * stride_in + offs_c, mask=in_k, other=-1).to(tl.int64)
    gb_k = blk_base + b
    gb_t = blk_base + complete
    valid_k = pos_ok & in_k & (b >= 0) & (b < complete) & (gb_k >= 0) & (gb_k <= i32_max)
    valid_tail = pos_ok & is_tail & (((pos + 1) % RATIO) != 0) & (gb_t >= 0) & (gb_t <= i32_max)
    val = tl.where(valid_k, gb_k, tl.where(valid_tail, gb_t, -1))
    tl.store(OUT_BLK + pid_t * stride_out + offs_c, val.to(tl.int32), mask=in_out)


def qsa_block_ids_to_indexed_form(
    block_ids: Tensor,
    positions: Tensor,
    rows: Tensor,
    token_block_start: Tensor,
    token_start: Tensor,
    ratio: int,
) -> tuple[Tensor, Tensor, Tensor]:
    """Convert sequence-local ``block_ids [T, K]`` into ``(global_blocks [T, K+1], lo [T], hi [T])`` int32."""
    if ratio <= 0:
        raise ValueError(f"ratio must be positive, got {ratio}")
    _require_same_device(
        block_ids,
        ("positions", positions),
        ("rows", rows),
        ("token_block_start", token_block_start),
        ("token_start", token_start),
    )
    if block_ids.ndim != 2:
        raise ValueError(f"Expected 2D block_ids [T, K], got {tuple(block_ids.shape)}")
    t_len, k_len = block_ids.shape
    if positions.shape != (t_len,) or rows.shape != (t_len,):
        raise ValueError(
            f"Expected positions/rows shape ({t_len},), got {tuple(positions.shape)} and {tuple(rows.shape)}"
        )
    if token_block_start.ndim != 1 or token_start.shape != token_block_start.shape:
        raise ValueError(
            f"Expected matching 1D token_block_start/token_start, got "
            f"{tuple(token_block_start.shape)} and {tuple(token_start.shape)}"
        )
    device = block_ids.device
    if t_len == 0:
        return (
            torch.empty((0, k_len + 1), dtype=torch.int32, device=device),
            torch.empty((0,), dtype=torch.int32, device=device),
            torch.empty((0,), dtype=torch.int32, device=device),
        )
    if not block_ids.is_cuda:
        i32_max = 0x7FFFFFFF
        num_rows = token_block_start.shape[0]
        row_l = rows.to(torch.int64)
        row_ok = (row_l >= 0) & (row_l < num_rows) & (row_l <= i32_max)
        safe_row = row_l.clamp(0, max(num_rows - 1, 0))
        pos_l = positions.to(torch.int64)
        if num_rows > 0:
            blk_base = torch.where(row_ok, token_block_start[safe_row].to(torch.int64), 0)
            tok_base = torch.where(row_ok, token_start[safe_row].to(torch.int64), 0)
        else:
            blk_base = torch.zeros(t_len, dtype=torch.int64, device=device)
            tok_base = torch.zeros(t_len, dtype=torch.int64, device=device)
        bounds_ok = row_ok & (tok_base >= 0) & (tok_base <= i32_max)
        pos_ok = bounds_ok & (pos_l >= 0)
        complete = torch.where(pos_ok, (pos_l + 1) // ratio, 0)
        b_l = block_ids.to(torch.int64)
        gb_k = blk_base.unsqueeze(1) + b_l
        valid_k = pos_ok.unsqueeze(1) & (b_l >= 0) & (b_l < complete.unsqueeze(1)) & (gb_k >= 0) & (gb_k <= i32_max)
        global_k = torch.where(valid_k, gb_k, -1)
        gb_t = blk_base + complete
        has_tail = pos_ok & (((pos_l + 1) % ratio) != 0) & (gb_t >= 0) & (gb_t <= i32_max)
        tail_blk = torch.where(has_tail, gb_t, -1).unsqueeze(1)
        out_blk = torch.cat([global_k, tail_blk], dim=1).to(torch.int32)
        out_lo = torch.where(bounds_ok, tok_base, 0).to(torch.int32)
        out_hi = torch.where(bounds_ok, row_l, -1).to(torch.int32)
        return out_blk, out_lo, out_hi

    out_blk = torch.empty((t_len, k_len + 1), dtype=torch.int32, device=device)
    out_lo = torch.empty((t_len,), dtype=torch.int32, device=device)
    out_hi = torch.empty((t_len,), dtype=torch.int32, device=device)
    bc = block_ids.contiguous()
    pc = positions.contiguous()
    rc = rows.contiguous()
    tbs = token_block_start.contiguous()
    ts = token_start.contiguous()
    bk = 256 if k_len + 1 >= 256 else max(triton.next_power_of_2(k_len + 1), 32)
    grid = (t_len, triton.cdiv(k_len + 1, bk))
    with torch.cuda.device(device):
        _fused_block_ids_to_indexed_kernel[grid](
            bc,
            pc,
            rc,
            tbs,
            ts,
            out_blk,
            out_lo,
            out_hi,
            bc.stride(0),
            out_blk.stride(0),
            t_len,
            k_len,
            tbs.shape[0],
            RATIO=ratio,
            BK=bk,
            num_warps=4,
        )
    return out_blk, out_lo, out_hi
