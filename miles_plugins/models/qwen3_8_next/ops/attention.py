"""Qwen3.8-Next full-attention layer: QSA indexer + sparse attention.

Each full-attention layer keeps ``indexer_budget`` key tokens per query and attends
only those. On Blackwell (SM100/SM103), packed THD attention routes compact block IDs
directly into the CuTeDSL block-indexed kernel without constructing a dense bitmap.
"""

from __future__ import annotations

import os

import torch
from megatron.core.parallel_state import get_tensor_model_parallel_group, get_tensor_model_parallel_world_size
from megatron.core.tensor_parallel.mappings import gather_from_sequence_parallel_region
from megatron.core.transformer.attention import SelfAttention
from megatron.core.transformer.module import MegatronModule
from torch import Tensor

from miles.kernels.attention.qsa import (
    QSAIndexedAttentionConfig,
    can_use_qsa_indexed_block_attention,
    qsa_block_ids_to_indexed_form,
    qsa_block_sparse_attention,
    qsa_indexed_block_attention,
    qsa_sparse_attention,
)
from miles_plugins.models.qwen3_8_next.ops.qsa_indexer import (
    PackedBlockLayout,
    Qwen38NextQSAIndexer,
    get_packed_block_layout,
)


def _qsa_backend_policy() -> str:
    mode = os.environ.get("MILES_QSA_BACKEND", "auto").strip().lower()
    if mode in ("auto", "cutedsl"):
        return mode
    if mode in ("bitmap", "block_sparse", "triton"):
        return "bitmap"
    raise ValueError(
        f"Unsupported MILES_QSA_BACKEND: {mode!r}; expected 'auto', 'cutedsl', or 'bitmap'"
    )


def _qsa_indexed_config() -> QSAIndexedAttentionConfig:
    raw_mode = os.environ.get("MILES_QSA_PACK4", "auto").strip().lower()
    if raw_mode in ("0", "false", "no", "off"):
        pack4_mode = "off"
    elif raw_mode in ("1", "true", "yes", "on", "force"):
        pack4_mode = "on"
    elif raw_mode in ("", "auto"):
        pack4_mode = "auto"
    else:
        raise ValueError(f"Unsupported MILES_QSA_PACK4: {raw_mode!r}; expected 'auto', 'on', or 'off'")

    raw_ratio = os.environ.get("MILES_QSA_PACK4_RATIO", "").strip()
    if raw_ratio:
        ratio = float(raw_ratio)
        return QSAIndexedAttentionConfig(pack4_mode=pack4_mode, pack4_ratio=ratio)
    return QSAIndexedAttentionConfig(pack4_mode=pack4_mode)


def _ensure_block_layout(
    layout: PackedBlockLayout | None,
    cu: Tensor | None,
    positions: Tensor,
    seq: int,
    ratio: int,
) -> PackedBlockLayout:
    if layout is not None:
        return layout
    if cu is None or cu.numel() <= 2:
        cu_single = torch.tensor([0, seq], dtype=torch.long, device=positions.device)
        return PackedBlockLayout(cu_single, positions, ratio, cu_seqlens_host=(0, seq))
    return PackedBlockLayout(cu, positions, ratio)


def _expand_block_ids_to_token_selection(
    block_ids: Tensor,
    positions: Tensor,
    layout: PackedBlockLayout | None,
    seq: int,
    ratio: int,
    token_topk: int,
) -> Tensor:
    """Lazily materialize token-level selection ``[T, token_topk + ratio]`` only when 4D SBHD runs."""
    device = block_ids.device
    offsets = torch.arange(ratio, device=device)
    tokens = block_ids.unsqueeze(-1) * ratio + offsets
    if layout is not None:
        seq_start = layout.token_start
        tokens = seq_start[:, None, None] + tokens
    else:
        seq_start = torch.arange(seq, device=device) - positions
    tokens = tokens.masked_fill(block_ids.unsqueeze(-1) < 0, -1).flatten(-2)
    limit = positions if layout is None else seq_start + positions
    tokens = tokens.masked_fill(tokens > limit.unsqueeze(-1), -1)
    if layout is not None:
        tokens = tokens.masked_fill(tokens < seq_start.unsqueeze(-1), -1)
    selection = tokens[..., :token_topk].to(torch.int32)

    tail_in_seq = (positions + 1) // ratio * ratio
    tail_pos = tail_in_seq.unsqueeze(1) + offsets.unsqueeze(0)
    tail_idx = seq_start.unsqueeze(1) + tail_pos
    tail_idx = torch.where(tail_pos <= positions.unsqueeze(1), tail_idx, torch.full_like(tail_idx, -1))
    merged = torch.cat([selection, tail_idx.to(selection.dtype)], dim=1)
    pack_pos = torch.arange(seq, device=device).unsqueeze(1)
    seg_lo = seq_start.unsqueeze(1)
    ok = (merged >= seg_lo) & (merged <= pack_pos) & (merged >= 0)
    return torch.where(ok, merged, torch.full_like(merged, -1))


def _empty_attention_output(query: Tensor, key: Tensor, value: Tensor, shape: tuple[int, ...]) -> Tensor:
    """Return an empty output with ``shape`` that preserves Q/K/V autograd dependencies."""
    out = query.reshape(shape)
    if torch.is_grad_enabled() and (query.requires_grad or key.requires_grad or value.requires_grad):
        # Sum 0-element slices so unselected inf/NaN values never taint the zero dependency.
        zero_dep = (query[:0].sum() + key[:0].sum() + value[:0].sum()).to(query.dtype)
        return out + zero_dep
    return out


def _materialize_bitmap_from_indexed(
    global_blocks: Tensor,
    lo: Tensor,
    hi: Tensor,
    layout: PackedBlockLayout,
    ratio: int,
):
    """Build dense ``uint8`` bitmap from compact global block IDs in a single flat allocation without D2H sync."""
    seq = global_blocks.shape[0]
    num_blocks = layout.num_blocks
    if seq == 0 or num_blocks == 0:
        sel_bitmap = torch.zeros(seq, num_blocks, dtype=torch.uint8, device=global_blocks.device)
    else:
        # Single flat [seq * num_blocks + 1] buffer: invalid entries scatter to the final dummy byte,
        # leaving buf[:-1].view(seq, num_blocks) contiguous with zero second allocation.
        total_slots = seq * num_blocks
        valid = (global_blocks >= 0) & (global_blocks < num_blocks)
        row_base = torch.arange(seq, dtype=torch.int64, device=global_blocks.device).unsqueeze(1) * num_blocks
        flat_idx = torch.where(valid, row_base + global_blocks.to(torch.int64), total_slots).reshape(-1)
        buf = torch.zeros(total_slots + 1, dtype=torch.uint8, device=global_blocks.device)
        buf.scatter_(0, flat_idx, 1)
        sel_bitmap = buf[:-1].view(seq, num_blocks)
    blk_base = layout.token_block_start.to(torch.int32)
    tok_base = layout.token_start.to(torch.int32)
    return (
        sel_bitmap,
        lo,
        hi,
        blk_base,
        tok_base,
        layout.block_first_token_i32,
        layout.block_last_token_i32,
        ratio,
    )


class Qwen38NextQSACoreAttention(MegatronModule):
    """Core attention restricted to the indexer's selection."""

    def __init__(self, config, layer_number: int, owner):
        super().__init__(config)
        self.layer_number = layer_number
        object.__setattr__(self, "_owner", owner)
        self.softmax_scale = config.kv_channels**-0.5

    def forward(self, query: Tensor, key: Tensor, value: Tensor, attention_mask=None, **kwargs):
        routing = getattr(
            self._owner, "_qsa_routing", None
        )  # config-access-exempt: the owner attaches sparse-attention state only during its forward
        selection = getattr(
            self._owner, "_qsa_selection", None
        )  # config-access-exempt: legacy selection state published by external callers/tests
        block_form = getattr(
            self._owner, "_qsa_block_form", None
        )  # config-access-exempt: legacy block-form state published by external callers/tests
        if routing is None and selection is None and block_form is None:
            raise RuntimeError(
                "QSA core attention ran with no selection published. "
                "Qwen38NextAttention.forward sets it before delegating; reaching here "
                "means core_attention was called out of band."
            )

        if query.dim() == 3:
            t_len, hq, d = query.shape
            if t_len == 0:
                return _empty_attention_output(query, key, value, (0, hq * d))
            if routing is not None:
                block_ids, positions, layout, cu, seq, ratio, _token_topk = routing
                block_layout = _ensure_block_layout(layout, cu, positions, seq, ratio)
                rows = torch.arange(seq, dtype=torch.int32, device=block_ids.device)
                global_blocks, lo, hi = qsa_block_ids_to_indexed_form(
                    block_ids,
                    positions,
                    rows,
                    block_layout.token_block_start,
                    block_layout.token_start,
                    ratio,
                )
                backend = _qsa_backend_policy()
                eligible = can_use_qsa_indexed_block_attention(
                    query,
                    key,
                    value,
                    ratio,
                    max_blocks_per_query=global_blocks.shape[1],
                    num_blocks=block_layout.num_blocks,
                )
                if backend == "cutedsl" and not eligible:
                    raise RuntimeError(
                        "MILES_QSA_BACKEND=cutedsl requested, but inputs or device are ineligible for "
                        f"Blackwell SM100/SM103 CuTeDSL (BF16 D=256 BLK=4 GQA); got "
                        f"q={tuple(query.shape)} {query.dtype} on {query.device}, "
                        f"k={tuple(key.shape)} {key.dtype}, blk={ratio}, "
                        f"M_blk={global_blocks.shape[1]}, num_blocks={block_layout.num_blocks}"
                    )
                if backend != "bitmap" and eligible:
                    return qsa_indexed_block_attention(
                        query,
                        key,
                        value,
                        global_blocks,
                        lo,
                        hi,
                        block_layout.block_first_token_i32,
                        block_layout.block_last_token_i32,
                        block_layout.num_blocks,
                        self.softmax_scale,
                        ratio,
                        config=_qsa_indexed_config(),
                    ).reshape(t_len, hq * d)
                block_form = _materialize_bitmap_from_indexed(global_blocks, lo, hi, block_layout, ratio)

            if block_form is not None:
                sel_bitmap, lo, hi, blk_base, tok_base, block_first, block_last, blk = block_form
                return qsa_block_sparse_attention(
                    query,
                    key,
                    value,
                    sel_bitmap,
                    lo,
                    hi,
                    blk_base,
                    tok_base,
                    block_first,
                    block_last,
                    self.softmax_scale,
                    blk,
                ).reshape(t_len, hq * d)
            return qsa_sparse_attention(query, key, value, selection, self.softmax_scale).reshape(t_len, hq * d)

        if query.dim() != 4:
            raise RuntimeError(f"QSA core attention expected a 3D (thd) or 4D (sbhd) query, got {tuple(query.shape)}")

        s, b, hq, d = query.shape
        if s == 0 or b == 0:
            return _empty_attention_output(query, key, value, (s, b, hq * d))
        if selection is None and routing is not None:
            block_ids, positions, layout, _cu, seq, ratio, token_topk = routing
            selection = _expand_block_ids_to_token_selection(block_ids, positions, layout, seq, ratio, token_topk)
        if selection is None:
            raise RuntimeError("QSA 4D core attention requires token-level selection or compact block routing")
        out = [
            qsa_sparse_attention(query[:, i], key[:, i], value[:, i], selection, self.softmax_scale) for i in range(b)
        ]
        return torch.stack(out, dim=1).reshape(s, b, hq * d)


class Qwen38NextAttention(SelfAttention):
    """Megatron self-attention whose key set is chosen by a QSA indexer."""

    def __init__(self, config, submodules, layer_number=1, *args, **kwargs):
        super().__init__(config, submodules, layer_number, *args, **kwargs)
        if self.checkpoint_core_attention:
            # the selection is cleared after forward, so a backward-time core_attn recompute would find none
            raise NotImplementedError(
                "Qwen3.8-Next QSA does not support selective core_attn recompute; "
                "use full recompute or drop core_attn from --recompute-modules"
            )
        if config.rotary_interleaved:
            raise NotImplementedError("the QSA indexer mirrors sglang's neox RoPE; rotary_interleaved is unsupported")
        self.indexer = Qwen38NextQSAIndexer(config, layer_number=layer_number)
        self.compress_ratio = config.qwen3_8_next_indexer_compress_ratio
        self.core_attention = Qwen38NextQSACoreAttention(config, layer_number, owner=self)
        self._qsa_routing = None
        self._qsa_selection = None
        self._qsa_block_form = None
        self._qsa_cu_seqlens = None

    def forward(self, hidden_states: Tensor, *args, **kwargs):
        packed = kwargs.get("packed_seq_params")

        indexer_states = hidden_states
        if getattr(
            self.config, "sequence_parallel", False
        ):  # config-access-exempt: model configs may omit sequence_parallel
            if get_tensor_model_parallel_world_size() > 1:
                with torch.no_grad():
                    indexer_states = gather_from_sequence_parallel_region(
                        hidden_states,
                        tensor_parallel_output_grad=False,
                        group=get_tensor_model_parallel_group(),
                    )
        seq = indexer_states.shape[0]
        layout = None
        if packed is not None:
            cu = getattr(
                packed, "cu_seqlens_q", None
            )  # config-access-exempt: packed-sequence implementations may omit cumulative lengths
            if cu is None:
                raise NotImplementedError(
                    "packed_seq_params without cu_seqlens_q: QSA needs the sequence "
                    "boundaries to place positions and to keep attention inside a "
                    "document."
                )
            cu_host = getattr(
                packed, "cu_seqlens_host", None
            )  # config-access-exempt: PackedSeqParamsWithHostCuSeqlens carries host boundaries
            if cu_host is None:
                cu_host = getattr(
                    packed, "cu_seqlens_q_host", None
                )  # config-access-exempt: alternate host-boundary attribute if provided by caller
            self._qsa_cu_seqlens = cu
            layout = get_packed_block_layout(
                cu,
                seq,
                self.compress_ratio,
                cu_seqlens_host=cu_host,
                cache_owner=packed,
            )
            positions = layout.positions
        else:
            self._qsa_cu_seqlens = None
            positions = torch.arange(seq, device=hidden_states.device)
        rotary_pos_emb = kwargs.get("rotary_pos_emb")
        if rotary_pos_emb is None:
            raise RuntimeError("the QSA indexer reuses the attention RoPE, but no rotary_pos_emb was passed")
        with torch.no_grad():
            # Invoke via nn.Module.__call__ so Megatron/FSDP forward pre-hooks (e.g. overlap_param_gather) run.
            block_ids = self.indexer(
                indexer_states[:, 0],
                positions,
                rotary_pos_emb,
                packed_layout=layout,
                return_block_ids=True,
            )
            self._qsa_routing = (
                block_ids,
                positions,
                layout,
                self._qsa_cu_seqlens,
                seq,
                self.compress_ratio,
                self.indexer.token_topk,
            )
            self._qsa_selection = None
            self._qsa_block_form = None
        try:
            return super().forward(hidden_states, *args, **kwargs)
        finally:
            self._qsa_routing = None
            self._qsa_selection = None
            self._qsa_cu_seqlens = None
            self._qsa_block_form = None
