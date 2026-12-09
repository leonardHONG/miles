"""Block-indexed GQA sparse attention autograd entry point.

Consumes compact per-query global block IDs ``global_block_ids [T, M_blk]`` (int32, ``-1`` pad)
directly via the Hopper (SM90) / Blackwell (SM100/SM103) CuTeDSL backend, with ``O(T * M_blk)``
routing memory and zero D2H host syncs. Callers on unsupported hardware or dtypes/shapes check
``can_use_qsa_indexed_block_attention`` / ``can_use_qsa_indexed_block_attention_spec`` and
fall back to ``qsa_block_sparse_attention``.
"""

from __future__ import annotations

import torch
from torch import Tensor

from miles.kernels.attention.qsa.cute import (
    QSAIndexedAttentionConfig,
    can_use_cutedsl_qsa,
    can_use_cutedsl_qsa_spec,
    cutedsl_qsa_backward,
    cutedsl_qsa_forward,
)

can_use_qsa_indexed_block_attention = can_use_cutedsl_qsa
can_use_qsa_indexed_block_attention_spec = can_use_cutedsl_qsa_spec


class _QSAIndexedBlockAttn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        q: Tensor,
        k: Tensor,
        v: Tensor,
        global_block_ids: Tensor,
        lo: Tensor,
        hi: Tensor,
        block_first: Tensor,
        block_last: Tensor,
        num_blocks: int,
        scale: float,
        block_size: int,
        config: QSAIndexedAttentionConfig | None,
    ):
        if global_block_ids.ndim != 2:
            raise ValueError(f"Expected 2D global_block_ids [T, M_blk], got {tuple(global_block_ids.shape)}")
        if block_first.numel() != num_blocks or block_last.numel() != num_blocks:
            raise ValueError(
                f"Expected block_first/block_last length num_blocks={num_blocks}, "
                f"got {block_first.numel()} and {block_last.numel()}"
            )
        if not can_use_cutedsl_qsa(
            q,
            k,
            v,
            block_size,
            max_blocks_per_query=global_block_ids.shape[1],
            num_blocks=num_blocks,
        ):
            raise RuntimeError(
                "qsa_indexed_block_attention requires the Hopper SM90 or Blackwell SM100/SM103 CuTeDSL backend "
                f"(CUDA BF16 D=256 BLK=4 GQA on one device with K/V shapes matching); "
                f"got q={tuple(q.shape)} {q.dtype} on {q.device}, "
                f"k={tuple(k.shape)} {k.dtype} on {k.device}, "
                f"v={tuple(v.shape)} {v.dtype} on {v.device}, block_size={block_size}. "
                "Use qsa_block_sparse_attention on unsupported hardware or configurations."
            )

        cfg = config if config is not None else QSAIndexedAttentionConfig()
        need_bwd = any(ctx.needs_input_grad[:3])
        is_sm90 = q.is_cuda and torch.cuda.get_device_capability(q.device)[0] == 9
        use_fp32_o = is_sm90 and need_bwd and (cfg.fp32_output_for_bwd is not False)
        out_fp32 = torch.empty(q.shape, device=q.device, dtype=torch.float32) if use_fp32_o else None

        out, row_max, inv_denom, union_entries, group_counts = cutedsl_qsa_forward(
            q,
            k,
            v,
            global_block_ids,
            block_first,
            block_last,
            lo,
            hi,
            scale,
            config=cfg,
            out_fp32=out_fp32,
        )
        # Save only tensors required by backward through save_for_backward so PyTorch
        # saved-tensor offload hooks and post-backward release work normally.
        if need_bwd:
            ctx.save_for_backward(
                q,
                k,
                v,
                out_fp32 if use_fp32_o else out,
                row_max,
                inv_denom,
                union_entries,
                group_counts,
                lo,
                hi,
                block_first,
                block_last,
            )
            ctx.scale = scale
        return out

    @staticmethod
    def backward(ctx, grad_out: Tensor):
        (
            q,
            k,
            v,
            out,
            row_max,
            inv_denom,
            union_entries,
            group_counts,
            lo,
            hi,
            block_first,
            block_last,
        ) = ctx.saved_tensors
        dq, dk, dv = cutedsl_qsa_backward(
            q,
            k,
            v,
            out,
            grad_out,
            union_entries,
            group_counts,
            block_first,
            block_last,
            lo,
            hi,
            row_max,
            inv_denom,
            ctx.scale,
        )
        return dq, dk, dv, None, None, None, None, None, None, None, None, None


def qsa_indexed_block_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    global_block_ids: Tensor,
    lo: Tensor,
    hi: Tensor,
    block_first: Tensor,
    block_last: Tensor,
    num_blocks: int,
    scale: float,
    block_size: int = 4,
    *,
    config: QSAIndexedAttentionConfig | None = None,
) -> Tensor:
    """Block-indexed GQA sparse attention over ``q [T, Hq, D]`` and ``k/v [S, Hkv, D]``.

    ``global_block_ids [T, M_blk]`` (int32, ``-1`` pad) lists global compressed block IDs per
    query (duplicates are deduplicated identically in forward and backward). ``lo``/``hi``
    clamp tokens per query to ``[max(0, lo), min(S - 1, hi)]``. Forward is bitwise deterministic
    across runs. Complexity is strictly ``O(T * M_blk * block_size)``.

    Numerical notes:
      * On Hopper SM90, ``QSAIndexedAttentionConfig.fp32_output_for_bwd`` defaults to ``True``
        (``None``) when gradients are enabled, writing unrounded FP32 ``O`` in the forward
        epilogue for FP32 ``delta = sum(O_fp32 * dO)`` backward accuracy; on Blackwell SM100,
        backward computes ``delta`` from the saved BF16 output ``O`` (consistent with FA-2/3/4).
      * Under ``pack4_mode`` ``"auto"`` or ``"on"``, queries in the same 4-query group share
        a KV tile in Tensor Core MMAs (so a ``NaN`` value selected by one query can propagate
        via ``0 * NaN`` to a sibling query in the same 4-query group); ``pack4_mode="off"``
        isolates **forward** per query, while backward always uses the 4-query union kernel.
    """
    return _QSAIndexedBlockAttn.apply(
        q,
        k,
        v,
        global_block_ids,
        lo,
        hi,
        block_first,
        block_last,
        num_blocks,
        scale,
        block_size,
        config,
    )
