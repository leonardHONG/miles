"""Triton-independent QSA ragged Top-K bounded exact Torch fallback."""

from __future__ import annotations

import torch
from torch import Tensor

VALID_RAGGED_TOPK_BACKENDS = ("auto", "cuda_radix", "torch")


def canonical_ragged_topk_torch(
    logits: Tensor,
    lo_blk: Tensor,
    hi_blk: Tensor,
    k: int,
    *,
    canonical: bool = True,
) -> Tensor:
    """Bounded-load exact reference ragged Top-K (CPU/CUDA, FP64-exact, int64-safe, arbitrary ``k``).

    Never reads outside ``[lo_blk[m], hi_blk[m])``. Short rows (``length <= k``) emit
    ``[0, ..., length - 1, -1, ...]`` without reading ``logits``. Preserves FP64 precision,
    valid ``+inf``/``-inf``, ``-0.0 == +0.0``, and canonical NaN-below-``-inf`` ordering.
    """
    M, N = logits.shape
    if M == 0 or k == 0:
        return torch.empty((M, k), dtype=torch.int32, device=logits.device)
    if N == 0:
        return torch.full((M, k), -1, dtype=torch.int32, device=logits.device)

    lo = lo_blk.to(device=logits.device, dtype=torch.int64).clamp(0, N)
    hi = hi_blk.to(device=logits.device, dtype=torch.int64).clamp(0, N)
    lengths = (hi - lo).clamp_min(0)

    ranks = torch.arange(k, device=logits.device, dtype=torch.int32).unsqueeze(0)
    out = torch.where(ranks < lengths.unsqueeze(1), ranks, torch.full_like(ranks, -1))

    active_rows = torch.nonzero(lengths > k, as_tuple=False).squeeze(-1)
    if active_rows.numel() == 0:
        return out

    act_lo = lo[active_rows]
    act_hi = hi[active_rows]
    act_len = lengths[active_rows]
    max_len = int(act_len.max().item())
    rel = torch.arange(max_len, device=logits.device, dtype=torch.int64).unsqueeze(0)
    valid = rel < act_len.unsqueeze(1)
    safe_col = torch.minimum(act_lo.unsqueeze(1) + rel, act_hi.unsqueeze(1) - 1)
    sub = logits[active_rows.unsqueeze(1), safe_col]

    if sub.dtype == torch.float64:
        s64 = torch.where(sub == 0.0, torch.zeros_like(sub), sub).contiguous()
        bits = s64.view(torch.int64)
        # Rank all NaN signs/payloads strictly below all non-NaN scores (including -inf) and above SENTINEL.
        key64 = torch.where(
            torch.isnan(s64),
            torch.full_like(bits, 0x7FFFFFFFFFFFFFFE),
            torch.where(bits >= 0, bits ^ -1, bits ^ (-1 << 63)),
        )
        key64 = torch.where(valid, key64, torch.full_like(key64, 0x7FFFFFFFFFFFFFFF))
        _, sorted_rel = torch.sort(key64, dim=-1, descending=False, stable=True)
        sel = sorted_rel[:, :k].to(torch.int32)
    else:
        s32 = sub.float()
        s32 = torch.where(s32 == 0.0, torch.zeros_like(s32), s32).contiguous()
        bits = s32.view(torch.int32)
        # Rank all NaN signs/payloads as 0x7FFFFFFE (strictly below -inf 0x7F800000, strictly above SENTINEL).
        key32 = torch.where(
            torch.isnan(s32),
            torch.full_like(bits, 0x7FFFFFFE),
            torch.where(bits >= 0, bits ^ -1, bits ^ (-2147483648)),
        )
        packed = ((key32.to(torch.int64) & 0x00000000FFFFFFFF) << 32) | (rel & 0x00000000FFFFFFFF)
        packed = torch.where(valid, packed, torch.full_like(packed, 0x7FFFFFFFFFFFFFFF))
        top_packed, _ = torch.topk(packed, k, dim=-1, largest=False)
        sel = (top_packed & 0x00000000FFFFFFFF).to(torch.int32)

    if canonical:
        sel, _ = torch.sort(sel, dim=-1)
    out[active_rows] = sel
    return out
