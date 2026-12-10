"""Qwen3.8-Next QSA (Qwen Sparse Attention) indexer.

Runs on the full-attention layers and picks, per query token, which
``indexer_budget`` key tokens the sparse attention will look at.
"""

from __future__ import annotations

import math

import torch
from megatron.core.extensions.transformer_engine import TELinear
from megatron.core.transformer.module import MegatronModule
from megatron.core.transformer.transformer_config import TransformerConfig
from torch import Tensor

from miles.kernels.attention.qsa._ragged_topk import canonical_ragged_topk_torch

try:
    from miles.kernels.attention.qsa import (
        can_use_qsa_indexer_score,
        qsa_indexer_compress_keys_packed,
        qsa_indexer_compress_norm_rope_k,
        qsa_indexer_ragged_topk,
        qsa_indexer_rmsnorm,
        qsa_indexer_rmsnorm_rope,
        qsa_indexer_rope,
        qsa_indexer_score,
    )
except Exception:  # pragma: no cover - CPU-only environments without triton
    can_use_qsa_indexer_score = None
    qsa_indexer_compress_keys_packed = None
    qsa_indexer_compress_norm_rope_k = None
    qsa_indexer_ragged_topk = None
    qsa_indexer_rmsnorm = None
    qsa_indexer_rmsnorm_rope = None
    qsa_indexer_rope = None
    qsa_indexer_score = None

# Cap fused reusable score buffer at 256 MiB fp32 (and eager 3D einsum at 128 MiB).
_MAX_FUSED_SCORE_BYTES = 256 * 1024**2
_MAX_EAGER_SCORE_BYTES = 128 * 1024**2


def _indexer_acc_dtype(x: Tensor) -> torch.dtype:
    return x.dtype if x.dtype in (torch.float32, torch.float64) else torch.float32


def _needs_grad(*tensors: Tensor) -> bool:
    return torch.is_grad_enabled() and any(t.requires_grad for t in tensors)


def gemma_rmsnorm_last_dim(x: Tensor, weight: Tensor, eps: float) -> Tensor:
    """RMSNorm over the last dim with a Gemma-style ``1 + weight`` scale."""
    if (
        qsa_indexer_rmsnorm is not None
        and x.is_cuda
        and x.dtype != torch.float64
        and weight.ndim == 1
        and weight.shape[0] == x.shape[-1]
        and not _needs_grad(x, weight)
    ):
        return qsa_indexer_rmsnorm(x, weight, eps)
    acc = _indexer_acc_dtype(x)
    xa = x.to(acc)
    var = xa.pow(2).mean(dim=-1, keepdim=True)
    return ((xa * torch.rsqrt(var + eps)) * (1.0 + weight.to(acc))).to(x.dtype)


def compress_keys_by_mean(token_k: Tensor, compress_ratio: int) -> Tensor:
    """``[T, head_dim] -> [ceil(T / r), head_dim]`` by averaging each run of ``r``."""
    tokens, dim = token_k.shape
    blocks = -(-tokens // compress_ratio)
    padded = blocks * compress_ratio
    if padded != tokens:
        pad = token_k.new_zeros(padded - tokens, dim)
        counts = token_k.new_ones(padded, 1)
        counts[tokens:] = 0
        summed = torch.cat([token_k, pad], dim=0).view(blocks, compress_ratio, dim).sum(1)
        denom = counts.view(blocks, compress_ratio, 1).sum(1).clamp_min(1)
        return summed / denom
    return token_k.view(blocks, compress_ratio, dim).mean(dim=1)


def _cached_cos_sin_tables(rotary_pos_emb: Tensor, half: int, dtype: torch.dtype) -> tuple[Tensor, Tensor]:
    """Compute and cache full-table ``(cos, sin)`` on ``rotary_pos_emb`` to avoid repeated recomputation.

    Preserves bit-for-bit parity with sglang's contiguous table ``cos()/sin()`` followed by
    dtype cast and gather. Bypasses caching for inference tensors (which lack ``_version``)
    and differentiable frequency tables (so backward never reuses a freed graph).
    """
    can_cache = (
        not torch.is_inference_mode_enabled()
        and not rotary_pos_emb.is_inference()
        and not _needs_grad(rotary_pos_emb)
    )
    if can_cache:
        version = rotary_pos_emb._version
        cache = getattr(
            rotary_pos_emb, "_qsa_indexer_rope_cache", None
        )  # config-access-exempt: per-tensor trigonometric table cache
        if cache is not None and cache.get("version") == version and cache.get("half") == half:
            tables = cache["by_dtype"]
            pair = tables.get(dtype)
            if pair is not None:
                return pair
            cos_f, sin_f = cache["fp"]
            pair = (cos_f.to(dtype), sin_f.to(dtype))
            tables[dtype] = pair
            return pair

    freqs = rotary_pos_emb.flatten(1)[:, :half].contiguous()
    cos_f = freqs.cos()
    sin_f = freqs.sin()
    pair = (cos_f.to(dtype), sin_f.to(dtype))
    if can_cache:
        try:
            rotary_pos_emb._qsa_indexer_rope_cache = {
                "version": version,
                "half": half,
                "fp": (cos_f, sin_f),
                "by_dtype": {dtype: pair},
            }
        except (AttributeError, RuntimeError):
            pass
    return pair


def apply_indexer_rope(x: Tensor, rotary_pos_emb: Tensor, positions: Tensor) -> Tensor:
    """Neox RoPE on the leading ``rotary_dim`` dims of ``x`` ``[T, heads, head_dim]``.

    ``rotary_pos_emb`` is Megatron's non-interleaved ``[max_pos, 1, 1, rotary_dim]`` fp32
    table, ``cat(freqs, freqs)``. Mirrors sglang's eager ``apply_rotary_emb``: cos/sin
    computed over the contiguous table and rounded to ``x.dtype`` first, then per-op rounding.
    """
    half = rotary_pos_emb.flatten(1).shape[-1] // 2
    cos_table, sin_table = _cached_cos_sin_tables(rotary_pos_emb, half, x.dtype)
    if (
        qsa_indexer_rope is not None
        and x.is_cuda
        and getattr(torch.version, "hip", None) is None  # config-access-exempt: detect ROCm HIP vs NVIDIA CUDA
        and positions.device == x.device
        and rotary_pos_emb.device == x.device
        and x.ndim == 3
        and x.dtype in (torch.bfloat16, torch.float32)
        and positions.ndim == 1
        and positions.shape[0] == x.shape[0]
        and not _needs_grad(x, rotary_pos_emb)
    ):
        return qsa_indexer_rope(x, cos_table, sin_table, positions)
    pos_idx = positions.to(device=cos_table.device, dtype=torch.long)
    cos = cos_table[pos_idx].to(device=x.device).unsqueeze(-2)
    sin = sin_table[pos_idx].to(device=x.device).unsqueeze(-2)
    x1 = x[..., :half]
    x2 = x[..., half : 2 * half]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin, x[..., 2 * half :]], dim=-1)


def block_causal_mask(query_positions: Tensor, num_blocks: int, compress_ratio: int) -> Tensor:
    """``[T, num_blocks]`` bool: which compressed blocks a query may attend to."""
    blocks = torch.arange(num_blocks, device=query_positions.device, dtype=torch.int64)
    first_invalid = (query_positions.to(dtype=torch.int64) + 1) // compress_ratio
    return blocks.unsqueeze(0) < first_invalid.unsqueeze(1)


def _token_seq_ids(cu: Tensor, total: int) -> Tensor:
    """Map each token index ``[0, total)`` to its owning sequence index without D2H sync.

    Uses ``searchsorted(cu[1:], idx, right=True)`` so leading, interior, and trailing empty
    documents (repeated entries in ``cu``) are skipped cleanly without out-of-bounds writes.
    """
    if total == 0:
        return torch.empty(0, dtype=torch.long, device=cu.device)
    num_seqs = max(cu.numel() - 1, 0)
    if num_seqs == 0:
        raise ValueError(f"Non-empty total={total} requires at least two cu_seqlens entries, got {cu.numel()}")
    idx = torch.arange(total, dtype=cu.dtype, device=cu.device)
    return torch.searchsorted(cu[1:], idx, right=True).clamp_(0, num_seqs - 1).to(torch.long)


def packed_positions(cu_seqlens: Tensor, total: int) -> Tensor:
    """Positions restarting at 0 for each sequence in a packed batch."""
    if total == 0:
        return torch.empty(0, dtype=torch.long, device=cu_seqlens.device)
    cu = cu_seqlens.to(dtype=torch.long)
    seg = _token_seq_ids(cu, total)
    idx = torch.arange(total, dtype=torch.long, device=cu.device)
    return idx - cu[:-1][seg]


class PackedBlockLayout:
    """Per-sequence compressed-block grid for a packed (thd) batch.

    The rollout engine scores one request at a time, so each sequence's block grid
    must start at its own first token.
    """

    def __init__(self, cu_seqlens: Tensor, positions: Tensor, compress_ratio: int, *, cu_seqlens_host=None):
        if compress_ratio <= 0:
            raise ValueError("QSA compress_ratio must be positive")
        device = positions.device
        cu = cu_seqlens.to(device=device, dtype=torch.long)
        if cu.numel() < 1:
            raise ValueError("cu_seqlens must have at least one entry")
        lengths = cu[1:] - cu[:-1]
        blocks_per_seq = -(-lengths // compress_ratio)
        if cu_seqlens_host is not None:
            self.num_blocks = sum(
                (int(b) - int(a) + compress_ratio - 1) // compress_ratio
                for a, b in zip(cu_seqlens_host[:-1], cu_seqlens_host[1:], strict=True)
            )
        else:
            self.num_blocks = int(blocks_per_seq.sum()) if blocks_per_seq.numel() > 0 else 0
        self.positions = positions

        if blocks_per_seq.numel() > 0:
            seq_block_start = torch.cat([blocks_per_seq.new_zeros(1), blocks_per_seq.cumsum(0)[:-1]])
        else:
            seq_block_start = blocks_per_seq.new_empty(0)
        seq_token_start = cu[:-1]

        total = positions.numel()
        seg = _token_seq_ids(cu, total)

        # per token
        self.token_seq = seg
        if total > 0:
            self.token_block = seq_block_start[seg] + positions // compress_ratio
            self.token_block_start = seq_block_start[seg]
            self.token_start = seq_token_start[seg]
        else:
            empty_l = torch.empty(0, dtype=torch.long, device=device)
            self.token_block = empty_l
            self.token_block_start = empty_l
            self.token_start = empty_l

        # per block (explicit output_size avoids hidden D2H sync inside repeat_interleave)
        if self.num_blocks > 0:
            self.block_seq = torch.repeat_interleave(
                torch.arange(blocks_per_seq.numel(), device=device),
                blocks_per_seq,
                output_size=self.num_blocks,
            )
            self.block_local = torch.arange(self.num_blocks, device=device) - seq_block_start[self.block_seq]
            self.block_first_token = seq_token_start[self.block_seq] + self.block_local * compress_ratio
            self.block_last_token = torch.minimum(self.block_first_token + compress_ratio, cu[1:][self.block_seq]) - 1
        else:
            empty_b = torch.empty(0, dtype=torch.long, device=device)
            self.block_seq = empty_b
            self.block_local = empty_b
            self.block_first_token = empty_b
            self.block_last_token = empty_b
        self.block_first_token_i32 = self.block_first_token.to(torch.int32)
        self.block_last_token_i32 = self.block_last_token.to(torch.int32)


def get_packed_block_layout(
    cu_seqlens: Tensor,
    total: int,
    compress_ratio: int,
    *,
    cu_seqlens_host=None,
    positions: Tensor | None = None,
    cache_owner=None,
) -> PackedBlockLayout:
    """Return a cached ``PackedBlockLayout`` on ``cache_owner`` without redundant GPU-CPU sync."""
    bounds = tuple(int(v) for v in cu_seqlens_host) if cu_seqlens_host is not None else None
    cacheable = (
        cache_owner is not None
        and not torch.is_inference_mode_enabled()
        and not cu_seqlens.is_inference()
        and (positions is None or not positions.is_inference())
    )
    cache = (
        getattr(cache_owner, "_qwen38_qsa_layouts", None)  # config-access-exempt: layout cache attached to packed_seq_params
        if cacheable
        else None
    )
    if cache is None:
        cache = {}
    entry = cache.get(compress_ratio)
    if entry is not None:
        saved_cu, cu_version, saved_total, saved_bounds, saved_positions, pos_version, layout = entry
        if (
            saved_cu is cu_seqlens
            and cu_version == cu_seqlens._version
            and saved_total == total
            and saved_bounds == bounds
            and saved_positions._version == pos_version
            and (positions is None or positions is saved_positions)
        ):
            return layout
        cache.clear()
    resolved_positions = positions if positions is not None else packed_positions(cu_seqlens, total)
    layout = PackedBlockLayout(cu_seqlens, resolved_positions, compress_ratio, cu_seqlens_host=bounds)
    if cacheable and not resolved_positions.is_inference():
        cache[compress_ratio] = (
            cu_seqlens,
            cu_seqlens._version,
            total,
            bounds,
            resolved_positions,
            resolved_positions._version,
            layout,
        )
        cache_owner._qwen38_qsa_layouts = cache
    return layout


def compress_keys_by_mean_packed(token_k: Tensor, layout: PackedBlockLayout) -> Tensor:
    """``[T, head_dim] -> [layout.num_blocks, head_dim]``, averaging inside each sequence."""
    if (
        qsa_indexer_compress_keys_packed is not None
        and token_k.is_cuda
        and token_k.dtype != torch.float64
        and layout.block_first_token_i32.device == token_k.device
        and not _needs_grad(token_k)
    ):
        return qsa_indexer_compress_keys_packed(
            token_k, layout.block_first_token_i32, layout.block_last_token_i32, layout.num_blocks
        )
    acc = _indexer_acc_dtype(token_k)
    dim = token_k.shape[-1]
    tok_blk = layout.token_block.to(device=token_k.device)
    summed = torch.zeros(layout.num_blocks, dim, dtype=acc, device=token_k.device)
    counts = torch.zeros(layout.num_blocks, 1, dtype=acc, device=token_k.device)
    if layout.num_blocks > 0 or token_k.shape[0] == 0:
        summed.index_add_(0, tok_blk, token_k.to(acc))
        counts.index_add_(0, tok_blk, torch.ones(token_k.shape[0], 1, dtype=acc, device=token_k.device))
    elif _needs_grad(token_k):
        summed = summed + token_k[:0].sum().to(acc)
    return (summed / counts.clamp_min(1)).to(token_k.dtype)


def _select_ragged_topk(logits: Tensor, lo_blk: Tensor, hi_blk: Tensor, k: int, *, canonical: bool = True) -> Tensor:
    """Ragged per-row Top-K decoupled from scoring (works with or without Triton)."""
    if qsa_indexer_ragged_topk is not None:
        return qsa_indexer_ragged_topk(logits, lo_blk, hi_blk, k, canonical=canonical)
    return canonical_ragged_topk_torch(logits, lo_blk, hi_blk, k, canonical=canonical)


def packed_block_causal_mask(query_positions: Tensor, layout: PackedBlockLayout, compress_ratio: int) -> Tensor:
    """``[T, num_blocks]`` bool, restricted to each query's own sequence."""
    device = layout.token_block_start.device
    q_pos = query_positions.to(device=device, dtype=torch.int64)
    blocks = torch.arange(layout.num_blocks, device=device, dtype=torch.int64).unsqueeze(0)
    lo = layout.token_block_start.to(dtype=torch.int64).unsqueeze(1)
    first_invalid = lo + ((q_pos + 1) // compress_ratio).unsqueeze(1)
    return (blocks >= lo) & (blocks < first_invalid)


class Qwen38NextQSAIndexer(MegatronModule):
    """Selects the sparse-attention budget for one full-attention layer."""

    def __init__(self, config: TransformerConfig, layer_number: int):
        super().__init__(config)
        self.layer_number = layer_number
        self.n_heads = config.qwen3_8_next_indexer_n_heads
        self.kv_heads = config.qwen3_8_next_indexer_kv_heads
        self.head_dim = config.qwen3_8_next_indexer_head_dim
        self.token_topk = config.qwen3_8_next_indexer_budget
        self.compress_ratio = config.qwen3_8_next_indexer_compress_ratio
        self.block_topk = self.token_topk // self.compress_ratio
        self.norm_eps = config.layernorm_epsilon

        self.index_qk_proj = TELinear(
            config.hidden_size,
            (self.n_heads + self.kv_heads) * self.head_dim,
            config=config,
            init_method=config.init_method,
            bias=False,
            skip_bias_add=False,
            skip_weight_param_allocation=False,
            parallel_mode="duplicated",
        )
        dtype = config.params_dtype
        self.q_layernorm = torch.nn.Parameter(torch.zeros(self.head_dim, dtype=dtype))
        self.k_layernorm = torch.nn.Parameter(torch.zeros(self.head_dim, dtype=dtype))
        for p in (self.q_layernorm, self.k_layernorm):
            p.sequence_parallel = config.sequence_parallel

    def project_qk(
        self,
        hidden_states: Tensor,
        positions: Tensor,
        rotary_pos_emb: Tensor,
        layout: PackedBlockLayout | None = None,
    ):
        """``[T, hidden] -> (q [T, n_heads, head_dim], block_k [B, head_dim])``."""
        qk, _ = self.index_qk_proj(hidden_states)
        split = self.n_heads * self.head_dim
        q_raw, token_k = qk[..., :split], qk[..., split:]
        q_raw_3d = q_raw.reshape(-1, self.n_heads, self.head_dim)
        token_k = token_k.reshape(-1, self.head_dim)

        num_blocks = layout.num_blocks if layout is not None else -(-token_k.shape[0] // self.compress_ratio)
        if layout is None:
            block_local = torch.arange(num_blocks, device=positions.device)
        else:
            block_local = layout.block_local
        # sglang rotates a compressed key at the position of its block's first token
        block_positions = block_local * self.compress_ratio

        use_fused_qk = (
            qsa_indexer_rmsnorm_rope is not None
            and q_raw_3d.is_cuda
            and getattr(torch.version, "hip", None) is None  # config-access-exempt: detect ROCm HIP vs NVIDIA CUDA
            and q_raw_3d.dtype in (torch.bfloat16, torch.float32)
            and positions.device == q_raw_3d.device
            and block_positions.device == q_raw_3d.device
            and rotary_pos_emb.device == q_raw_3d.device
            and self.q_layernorm.device == q_raw_3d.device
            and self.k_layernorm.device == q_raw_3d.device
            and not _needs_grad(q_raw_3d, token_k, self.q_layernorm, self.k_layernorm, rotary_pos_emb)
        )
        if use_fused_qk:
            half = rotary_pos_emb.flatten(1).shape[-1] // 2
            cos_table, sin_table = _cached_cos_sin_tables(rotary_pos_emb, half, q_raw_3d.dtype)
            q = qsa_indexer_rmsnorm_rope(q_raw_3d, self.q_layernorm, self.norm_eps, cos_table, sin_table, positions)
            if (
                layout is not None
                and qsa_indexer_compress_norm_rope_k is not None
                and layout.block_first_token_i32.device == token_k.device
            ):
                block_k = qsa_indexer_compress_norm_rope_k(
                    token_k,
                    layout.block_first_token_i32,
                    layout.block_last_token_i32,
                    layout.num_blocks,
                    self.k_layernorm,
                    self.norm_eps,
                    cos_table,
                    sin_table,
                    block_positions,
                )
            else:
                block_k = (
                    compress_keys_by_mean(token_k, self.compress_ratio)
                    if layout is None
                    else compress_keys_by_mean_packed(token_k, layout)
                )
                block_k = qsa_indexer_rmsnorm_rope(
                    block_k.unsqueeze(1), self.k_layernorm, self.norm_eps, cos_table, sin_table, block_positions
                ).squeeze(1)
            return q, block_k

        q = gemma_rmsnorm_last_dim(q_raw.reshape(-1, self.head_dim), self.q_layernorm, self.norm_eps).reshape(
            -1, self.n_heads, self.head_dim
        )
        if layout is None:
            block_k = compress_keys_by_mean(token_k, self.compress_ratio)
        else:
            block_k = compress_keys_by_mean_packed(token_k, layout)
        block_k = gemma_rmsnorm_last_dim(block_k, self.k_layernorm, self.norm_eps)
        q = apply_indexer_rope(q, rotary_pos_emb, positions)
        block_k = apply_indexer_rope(block_k.unsqueeze(1), rotary_pos_emb, block_positions).squeeze(1)
        return q, block_k

    def score_blocks(
        self,
        q: Tensor,
        block_k: Tensor,
        query_positions: Tensor,
        layout: PackedBlockLayout | None = None,
    ) -> Tensor:
        """``[T, num_blocks]`` fp32 (or fp64 for fp64 inputs) logits, invalid blocks at ``-inf``."""
        if (
            qsa_indexer_score is not None
            and can_use_qsa_indexer_score is not None
            and can_use_qsa_indexer_score(q, block_k)
        ):
            if layout is None:
                lo_blk = torch.zeros(q.shape[0], dtype=torch.int64, device=q.device)
            else:
                lo_blk = layout.token_block_start.to(device=q.device, dtype=torch.int64)
            pos_dev = query_positions.to(device=q.device, dtype=torch.int64)
            hi_blk = lo_blk + ((pos_dev + 1) // self.compress_ratio)
            return qsa_indexer_score(q, block_k, lo_blk, hi_blk)
        acc = _indexer_acc_dtype(q)
        scores = torch.einsum("mhd,nd->mnh", q.to(acc), block_k.to(acc))
        logits = torch.relu(scores).sum(dim=-1) / math.sqrt(self.head_dim)
        if layout is None:
            valid = block_causal_mask(query_positions, block_k.shape[0], self.compress_ratio).to(device=logits.device)
        else:
            valid = packed_block_causal_mask(query_positions, layout, self.compress_ratio).to(device=logits.device)
        return logits.masked_fill(~valid, float("-inf"))

    def select_blocks(
        self,
        hidden_states: Tensor,
        positions: Tensor,
        rotary_pos_emb: Tensor,
        layout: PackedBlockLayout | None = None,
    ) -> Tensor:
        """Return complete, sequence-local block IDs ``[T, K]`` int32 (canonical ascending), ``-1`` padded."""
        # Integer block selection is non-differentiable; keep project_qk/score_blocks differentiable
        # for direct callers while ensuring chunked top-k never retains multi-GB score activations.
        with torch.no_grad():
            q, block_k = self.project_qk(hidden_states, positions, rotary_pos_emb, layout=layout)
            num_q, num_b = q.shape[0], block_k.shape[0]
            k = min(self.block_topk, num_b)
            if num_q == 0 or k == 0:
                return torch.empty((num_q, k), dtype=torch.int32, device=q.device)

            if layout is None:
                lo_all = torch.zeros(num_q, dtype=torch.int64, device=q.device)
            else:
                lo_all = layout.token_block_start.to(device=q.device, dtype=torch.int64)
            pos_dev = positions.to(device=q.device, dtype=torch.int64)
            hi_all = (lo_all + (pos_dev + 1) // self.compress_ratio).clamp(0, num_b)
            lo_all = lo_all.clamp(0, num_b)

            use_fused = (
                qsa_indexer_score is not None
                and can_use_qsa_indexer_score is not None
                and can_use_qsa_indexer_score(q, block_k)
            )
            if use_fused:
                chunk_m = max(1, min(num_q, _MAX_FUSED_SCORE_BYTES // max(num_b * 4, 1)))
                if chunk_m >= num_q:
                    logits = qsa_indexer_score(q, block_k, lo_all, hi_all, fill_invalid=False)
                    return _select_ragged_topk(logits, lo_all, hi_all, k, canonical=True)
                score_buf = torch.empty((chunk_m, num_b), dtype=torch.float32, device=q.device)
                out = torch.empty((num_q, k), dtype=torch.int32, device=q.device)
                for start in range(0, num_q, chunk_m):
                    end = min(start + chunk_m, num_q)
                    logits = qsa_indexer_score(
                        q[start:end],
                        block_k,
                        lo_all[start:end],
                        hi_all[start:end],
                        fill_invalid=False,
                        out=score_buf[: end - start],
                    )
                    out[start:end] = _select_ragged_topk(logits, lo_all[start:end], hi_all[start:end], k, canonical=True)
                return out

            acc = _indexer_acc_dtype(q)
            elem_bytes = 8 if acc == torch.float64 else 4
            chunk_m = max(1, min(num_q, _MAX_EAGER_SCORE_BYTES // max(num_b * max(q.shape[1], 1) * elem_bytes, 1)))
            parts = []
            for start in range(0, num_q, chunk_m):
                end = min(start + chunk_m, num_q)
                raw = torch.einsum("mhd,nd->mnh", q[start:end].to(acc), block_k.to(acc))
                logits = torch.relu(raw).sum(dim=-1) / math.sqrt(self.head_dim)
                parts.append(_select_ragged_topk(logits, lo_all[start:end], hi_all[start:end], k, canonical=True))
                del raw, logits
            return parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)

    def forward(
        self,
        hidden_states: Tensor,
        positions: Tensor,
        rotary_pos_emb: Tensor,
        cu_seqlens: Tensor | None = None,
        *,
        packed_layout: PackedBlockLayout | None = None,
        cu_seqlens_host=None,
        return_block_ids: bool = False,
    ) -> Tensor:
        """``[T, hidden] -> [T, token_topk]`` int32 token indices (or ``[T, K]`` block IDs when ``return_block_ids=True``).

        ``positions`` restart at 0 per sequence; the returned indices are absolute in
        the packed buffer, so a packed batch must pass ``cu_seqlens``. ``rotary_pos_emb``
        is the attention's RoPE table, see ``apply_indexer_rope``.
        """
        layout = packed_layout
        if layout is None and cu_seqlens is not None and cu_seqlens.numel() > 2:
            layout = PackedBlockLayout(cu_seqlens, positions, self.compress_ratio, cu_seqlens_host=cu_seqlens_host)

        block_idx = self.select_blocks(hidden_states, positions, rotary_pos_emb, layout=layout)
        if return_block_ids:
            return block_idx
        offsets = torch.arange(self.compress_ratio, device=block_idx.device)
        tokens = block_idx.unsqueeze(-1) * self.compress_ratio + offsets
        pos_dev = positions.to(device=block_idx.device)
        if layout is not None:
            tok_start = layout.token_start.to(device=block_idx.device)
            tokens = tok_start[:, None, None] + tokens
        tokens = tokens.masked_fill(block_idx.unsqueeze(-1) < 0, -1).flatten(-2)
        limit = pos_dev if layout is None else tok_start + pos_dev
        tokens = tokens.masked_fill(tokens > limit.unsqueeze(-1), -1)
        if layout is not None:
            tokens = tokens.masked_fill(tokens < tok_start.unsqueeze(-1), -1)
        return tokens[..., : self.token_topk].to(torch.int32)
