"""Blackwell (SM100/SM103) CuTeDSL host launcher for QSA block-indexed attention.

Compiles once per ``(sm_arch, Hq, Hkv)`` via ``cute.sym_int`` and TVM-FFI for dynamic
packed THD batches. All policy decisions (such as ``pack4_mode`` and ``pack4_ratio``)
are passed explicitly via ``QSAIndexedAttentionConfig`` rather than read from the process
environment.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import torch
from torch import Tensor

_CUTEDSL_READY: bool | None = None
_UNION_CACHE: dict[tuple[int, int], Any] = {}
_FWD_CACHE: dict[tuple[tuple[int, int], int, int], Any] = {}
_FWD_P4_CACHE: dict[tuple[tuple[int, int], int, int], Any] = {}
_BWD_P4_CACHE: dict[tuple[tuple[int, int], int, int], Any] = {}
_SM_COUNT_CACHE: dict[int, int] = {}

_DEFAULT_PACK4_RATIO = 2.85
_MAX_PACK4_M_BLK = 768
# Reserve 0xFFFFFFFF as bitonic-sort sentinel: valid packed values are (blk_id << 4) | qmask4,
# so blk_id <= 0x0FFFFFFD (num_blocks <= 0x0FFFFFFE) keeps all valid entries < 0xFFFFFFFF.
_MAX_PACK4_NUM_BLOCKS = 0x0FFFFFFE


@dataclass(frozen=True)
class QSAIndexedAttentionConfig:
    """Explicit runtime configuration for Blackwell CuTeDSL block-indexed attention."""

    pack4_mode: Literal["auto", "on", "off"] = "auto"
    pack4_ratio: float = _DEFAULT_PACK4_RATIO

    def __post_init__(self) -> None:
        if self.pack4_mode not in ("auto", "on", "off"):
            raise ValueError(f"Unsupported pack4_mode: {self.pack4_mode!r}; expected 'auto', 'on', or 'off'")
        if not math.isfinite(self.pack4_ratio) or self.pack4_ratio < 1.0:
            raise ValueError(f"pack4_ratio must be finite and >= 1.0, got {self.pack4_ratio!r}")


def _device_index(device: torch.device) -> int:
    return device.index if device.index is not None else torch.cuda.current_device()


def _device_arch(device: torch.device) -> tuple[int, int]:
    return tuple(torch.cuda.get_device_capability(_device_index(device)))


def _get_sm_count(device: torch.device) -> int:
    idx = _device_index(device)
    sm = _SM_COUNT_CACHE.get(idx)
    if sm is None:
        sm = int(torch.cuda.get_device_properties(idx).multi_processor_count)
        _SM_COUNT_CACHE[idx] = sm
    return sm


def _ensure_aligned_contiguous(t: Tensor, align_bytes: int) -> Tensor:
    """Return a contiguous tensor whose storage pointer satisfies ``align_bytes``."""
    tc = t.contiguous()
    if tc.numel() > 0 and (tc.data_ptr() % align_bytes) != 0:
        tc = tc.clone()
    return tc


def cutedsl_sm100_available() -> bool:
    """Return True if CuTeDSL + Quack are importable in the current environment."""
    global _CUTEDSL_READY
    if _CUTEDSL_READY is not None:
        return _CUTEDSL_READY
    try:
        import cutlass  # noqa: F401
        import cutlass.cute  # noqa: F401
        from cuda.bindings import driver  # noqa: F401
        from quack import layout_utils, sm90_utils  # noqa: F401

        _CUTEDSL_READY = True
    except Exception:
        _CUTEDSL_READY = False
    return _CUTEDSL_READY


def can_use_cutedsl_sm100_spec(
    device: torch.device,
    dtype: torch.dtype,
    head_dim: int,
    block_size: int,
    hq: int,
    hkv: int,
    *,
    max_blocks_per_query: int | None = None,
    num_blocks: int | None = None,
) -> bool:
    """Check whether the Blackwell CuTeDSL backend applies before building routing tensors."""
    if not (
        device.type == "cuda"
        and dtype == torch.bfloat16
        and head_dim == 256
        and block_size == 4
        and hq > 0
        and hkv > 0
        and hq % hkv == 0
        and (max_blocks_per_query is None or 0 <= max_blocks_per_query <= _MAX_PACK4_M_BLK)
        and (num_blocks is None or 0 <= num_blocks <= _MAX_PACK4_NUM_BLOCKS)
    ):
        return False
    arch = _device_arch(device)
    if arch[0] != 10:
        return False
    return cutedsl_sm100_available()


def can_use_cutedsl_sm100(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    block_size: int,
    *,
    max_blocks_per_query: int | None = None,
    num_blocks: int | None = None,
) -> bool:
    """Check whether the Blackwell CuTeDSL backend applies to ``(q, k, v)``."""
    if not (
        q.is_cuda
        and k.is_cuda
        and v.is_cuda
        and q.device == k.device == v.device
        and q.dtype == k.dtype == v.dtype
        and q.ndim == k.ndim == v.ndim == 3
        and k.shape == v.shape
        and q.shape[-1] == k.shape[-1]
    ):
        return False
    return can_use_cutedsl_sm100_spec(
        q.device,
        q.dtype,
        q.shape[-1],
        block_size,
        q.shape[1],
        k.shape[1],
        max_blocks_per_query=max_blocks_per_query,
        num_blocks=num_blocks,
    )


def _validate_routing_tensors(
    q: Tensor,
    blk_ids: Tensor,
    blk_first: Tensor,
    blk_last: Tensor,
    lo: Tensor,
    hi: Tensor,
) -> None:
    t_len = q.shape[0]
    dev = q.device
    for name, tensor in (
        ("global_block_ids", blk_ids),
        ("block_first", blk_first),
        ("block_last", blk_last),
        ("lo", lo),
        ("hi", hi),
    ):
        if tensor.device != dev:
            raise ValueError(f"Expected {name} on {dev}, got {tensor.device}")
        if tensor.dtype != torch.int32:
            raise ValueError(f"Expected {name} dtype int32, got {tensor.dtype}")
    if blk_ids.ndim != 2 or blk_ids.shape[0] != t_len:
        raise ValueError(f"Expected global_block_ids [{t_len}, M_blk], got {tuple(blk_ids.shape)}")
    if blk_ids.shape[1] > _MAX_PACK4_M_BLK:
        raise ValueError(f"M_blk={blk_ids.shape[1]} exceeds maximum supported {_MAX_PACK4_M_BLK}")
    if lo.shape != (t_len,) or hi.shape != (t_len,):
        raise ValueError(f"Expected lo/hi shape ({t_len},), got {tuple(lo.shape)} and {tuple(hi.shape)}")
    if blk_first.ndim != 1 or blk_last.shape != blk_first.shape:
        raise ValueError(
            f"Expected matching 1D block_first/block_last, got {tuple(blk_first.shape)} and {tuple(blk_last.shape)}"
        )
    if blk_first.shape[0] > _MAX_PACK4_NUM_BLOCKS:
        raise ValueError(f"num_blocks={blk_first.shape[0]} exceeds maximum supported {_MAX_PACK4_NUM_BLOCKS}")


def _fake_tensors(cute):
    from cutlass import BFloat16, Float32, Int32

    def f3d(dtype, s, h):
        return cute.runtime.make_fake_tensor(dtype, (s, h, 256), (h * 256, 256, 1), assumed_align=16)

    def f2d(dtype, r, c):
        return cute.runtime.make_fake_tensor(dtype, (r, c), (c, 1), assumed_align=4)

    def f1d(dtype, n):
        return cute.runtime.make_fake_tensor(dtype, (n,), (1,), assumed_align=4)

    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    return BFloat16, Float32, Int32, f3d, f2d, f1d, stream


def _get_compiled_union(arch: tuple[int, int]):
    fn = _UNION_CACHE.get(arch)
    if fn is not None:
        return fn
    from miles.kernels.attention.qsa.cute._sm100_kernels import Pack4BlockUnionSM100, cute

    _, _, Int32, _, f2d, f1d, stream = _fake_tensors(cute)
    sym_t, sym_m, sym_nb, sym_g, sym_mcap = (cute.sym_int(symbol=s) for s in ("T", "M", "NB", "G", "MCAP"))
    fn = cute.compile(
        Pack4BlockUnionSM100().build,
        f2d(Int32, sym_t, sym_m),
        f1d(Int32, sym_nb),
        f1d(Int32, sym_nb),
        f1d(Int32, sym_t),
        f1d(Int32, sym_t),
        f2d(Int32, sym_g, sym_mcap),
        f1d(Int32, sym_g),
        f1d(Int32, sym_g),
        f1d(Int32, 1),
        Int32(0),
        Int32(-1),
        stream,
        options="--enable-tvm-ffi",
    )
    _UNION_CACHE[arch] = fn
    return fn


def _get_compiled_forward(arch: tuple[int, int], hq: int, hkv: int):
    key = (arch, hq, hkv)
    fn = _FWD_CACHE.get(key)
    if fn is not None:
        return fn
    from miles.kernels.attention.qsa.cute._sm100_kernels import MilesBlockForwardSM100, cute

    BF16, F32, I32, f3d, f2d, f1d, stream = _fake_tensors(cute)
    sym_t, sym_s, sym_g, sym_mcap, sym_nb = (cute.sym_int(symbol=s) for s in ("T", "S", "G", "MCAP", "NB"))
    fn = cute.compile(
        MilesBlockForwardSM100(hq, hkv).forward,
        f3d(BF16, sym_t, hq),
        f3d(BF16, sym_s, hkv),
        f3d(BF16, sym_s, hkv),
        f2d(I32, sym_g, sym_mcap),
        f1d(I32, sym_g),
        f1d(I32, sym_nb),
        f1d(I32, sym_nb),
        f1d(I32, sym_t),
        f1d(I32, sym_t),
        f3d(BF16, sym_t, hq),
        f2d(F32, sym_t, hq),
        f2d(F32, sym_t, hq),
        f1d(I32, sym_g),
        f1d(I32, 1),
        F32(0.0625 * math.log2(math.e)),
        I32(0),
        stream,
        options="--enable-tvm-ffi",
    )
    _FWD_CACHE[key] = fn
    return fn


def _get_compiled_forward_pack4(arch: tuple[int, int], hq: int, hkv: int):
    key = (arch, hq, hkv)
    fn = _FWD_P4_CACHE.get(key)
    if fn is not None:
        return fn
    from miles.kernels.attention.qsa.cute._sm100_kernels import MilesBlockForwardPack4SM100, cute

    BF16, F32, I32, f3d, f2d, f1d, stream = _fake_tensors(cute)
    sym_t, sym_s, sym_g, sym_mcap, sym_nb = (cute.sym_int(symbol=s) for s in ("T", "S", "G", "MCAP", "NB"))
    fn = cute.compile(
        MilesBlockForwardPack4SM100(hq, hkv).forward,
        f3d(BF16, sym_t, hq),
        f3d(BF16, sym_s, hkv),
        f3d(BF16, sym_s, hkv),
        f2d(I32, sym_g, sym_mcap),
        f1d(I32, sym_g),
        f1d(I32, sym_nb),
        f1d(I32, sym_nb),
        f1d(I32, sym_t),
        f1d(I32, sym_t),
        f3d(BF16, sym_t, hq),
        f2d(F32, sym_t, hq),
        f2d(F32, sym_t, hq),
        F32(0.0625 * math.log2(math.e)),
        I32(-1),
        stream,
        options="--enable-tvm-ffi",
    )
    _FWD_P4_CACHE[key] = fn
    return fn


def _get_compiled_backward_pack4(arch: tuple[int, int], hq: int, hkv: int):
    key = (arch, hq, hkv)
    fn = _BWD_P4_CACHE.get(key)
    if fn is not None:
        return fn
    from miles.kernels.attention.qsa.cute._sm100_kernels import MilesBlockBackwardPack4SM100, cute

    BF16, F32, I32, f3d, f2d, f1d, stream = _fake_tensors(cute)
    sym_t, sym_s, sym_g, sym_mcap, sym_nb = (cute.sym_int(symbol=s) for s in ("T", "S", "G", "MCAP", "NB"))
    fn = cute.compile(
        MilesBlockBackwardPack4SM100(hq, hkv).backward,
        f3d(BF16, sym_t, hq),
        f3d(BF16, sym_s, hkv),
        f3d(BF16, sym_s, hkv),
        f3d(BF16, sym_t, hq),
        f3d(BF16, sym_t, hq),
        f2d(I32, sym_g, sym_mcap),
        f1d(I32, sym_g),
        f1d(I32, sym_nb),
        f1d(I32, sym_nb),
        f1d(I32, sym_t),
        f1d(I32, sym_t),
        f2d(F32, sym_t, hq),
        f2d(F32, sym_t, hq),
        f3d(BF16, sym_t, hq),
        f3d(F32, sym_s, hkv),
        f3d(F32, sym_s, hkv),
        F32(0.0625),
        F32(0.0625 * math.log2(math.e)),
        stream,
        options="--enable-tvm-ffi",
    )
    _BWD_P4_CACHE[key] = fn
    return fn


def build_pack4_union(
    blk_ids: Tensor,
    blk_first: Tensor,
    blk_last: Tensor,
    lo: Tensor,
    hi: Tensor,
    skv: int,
    *,
    arch: tuple[int, int],
    config: QSAIndexedAttentionConfig,
) -> tuple[Tensor, Tensor, Tensor, Tensor, int]:
    """Build sorted, deduplicated 4-query union tables and compact fallback queue on GPU."""
    t_len, m_blk = blk_ids.shape
    num_groups = (t_len + 3) // 4
    pack_thresh = max(int(m_blk * config.pack4_ratio), 16) if config.pack4_mode == "auto" else -1
    dev = blk_ids.device
    union_entries = torch.empty((num_groups, 4 * m_blk), device=dev, dtype=torch.int32)
    group_counts = torch.empty((num_groups,), device=dev, dtype=torch.int32)
    fallback_groups = torch.empty((num_groups,), device=dev, dtype=torch.int32)
    fallback_count = torch.zeros((1,), device=dev, dtype=torch.int32)
    _get_compiled_union(arch)(
        blk_ids,
        blk_first,
        blk_last,
        lo,
        hi,
        union_entries,
        group_counts,
        fallback_groups,
        fallback_count,
        int(skv),
        int(pack_thresh),
    )
    return union_entries, group_counts, fallback_groups, fallback_count, pack_thresh


def cutedsl_sm100_forward(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    blk_ids: Tensor,
    blk_first: Tensor,
    blk_last: Tensor,
    lo: Tensor,
    hi: Tensor,
    scale: float,
    *,
    config: QSAIndexedAttentionConfig | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Run Blackwell CuTeDSL forward.

    Returns ``(out [T, Hq, 256] bf16, row_max [T, Hq] fp32, inv_denom [T, Hq] fp32,
    union_entries [G, 4*M_blk] int32, group_counts [G] int32)``.
    """
    cfg = config if config is not None else QSAIndexedAttentionConfig()
    _validate_routing_tensors(q, blk_ids, blk_first, blk_last, lo, hi)
    t_len, hq, dim = q.shape
    skv, hkv, _ = k.shape
    if dim != 256:
        raise ValueError(f"Expected head_dim=256, got {dim}")

    qc = _ensure_aligned_contiguous(q, 16)
    kc = _ensure_aligned_contiguous(k, 16)
    vc = _ensure_aligned_contiguous(v, 16)
    blk_c = _ensure_aligned_contiguous(blk_ids, 4)
    bf_c = _ensure_aligned_contiguous(blk_first, 4)
    bl_c = _ensure_aligned_contiguous(blk_last, 4)
    lo_c = _ensure_aligned_contiguous(lo, 4)
    hi_c = _ensure_aligned_contiguous(hi, 4)

    out = torch.empty(t_len, hq, dim, device=qc.device, dtype=qc.dtype)
    row_max = torch.empty(t_len, hq, device=qc.device, dtype=torch.float32)
    inv_denom = torch.empty(t_len, hq, device=qc.device, dtype=torch.float32)
    m_blk, nb = blk_c.shape[1], bf_c.numel()
    if t_len == 0 or skv == 0 or nb == 0 or m_blk == 0:
        out.zero_()
        row_max.fill_(float("-inf"))
        inv_denom.zero_()
        empty_u = torch.empty((0, 0), device=qc.device, dtype=torch.int32)
        empty_c = torch.empty((0,), device=qc.device, dtype=torch.int32)
        return out, row_max, inv_denom, empty_u, empty_c

    scale_log2 = float(scale * math.log2(math.e))
    arch = _device_arch(qc.device)
    with torch.cuda.device(qc.device):
        union_entries, group_counts, fallback_groups, fallback_count, pack_thresh = build_pack4_union(
            blk_c, bf_c, bl_c, lo_c, hi_c, skv, arch=arch, config=cfg
        )
        if cfg.pack4_mode != "off":
            _get_compiled_forward_pack4(arch, hq, hkv)(
                qc,
                kc,
                vc,
                union_entries,
                group_counts,
                bf_c,
                bl_c,
                lo_c,
                hi_c,
                out,
                row_max,
                inv_denom,
                scale_log2,
                int(pack_thresh),
            )
            if cfg.pack4_mode == "auto":
                _get_compiled_forward(arch, hq, hkv)(
                    qc,
                    kc,
                    vc,
                    union_entries,
                    group_counts,
                    bf_c,
                    bl_c,
                    lo_c,
                    hi_c,
                    out,
                    row_max,
                    inv_denom,
                    fallback_groups,
                    fallback_count,
                    scale_log2,
                    _get_sm_count(qc.device) * 3,
                )
        else:
            _get_compiled_forward(arch, hq, hkv)(
                qc,
                kc,
                vc,
                union_entries,
                group_counts,
                bf_c,
                bl_c,
                lo_c,
                hi_c,
                out,
                row_max,
                inv_denom,
                fallback_groups,
                fallback_count,
                scale_log2,
                0,
            )
    return out, row_max, inv_denom, union_entries, group_counts


def cutedsl_sm100_backward(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    o: Tensor,
    do: Tensor,
    union_entries: Tensor,
    group_counts: Tensor,
    blk_first: Tensor,
    blk_last: Tensor,
    lo: Tensor,
    hi: Tensor,
    row_max: Tensor,
    inv_denom: Tensor,
    scale: float,
) -> tuple[Tensor, Tensor, Tensor]:
    """Run Blackwell 256-thread FA-4 warp-specialized packingQ=4 backward (all groups)."""
    t_len, hq, dim = q.shape
    skv, hkv, _ = k.shape
    if dim != 256:
        raise ValueError(f"Expected head_dim=256, got {dim}")
    dq = torch.empty(t_len, hq, dim, device=q.device, dtype=q.dtype)
    dk_fp32 = torch.zeros(skv, hkv, dim, device=q.device, dtype=torch.float32)
    dv_fp32 = torch.zeros(skv, hkv, dim, device=q.device, dtype=torch.float32)

    if t_len == 0 or skv == 0 or blk_first.numel() == 0 or union_entries.numel() == 0:
        dq.zero_()
        return dq, dk_fp32.to(k.dtype), dv_fp32.to(v.dtype)

    qc = _ensure_aligned_contiguous(q, 16)
    kc = _ensure_aligned_contiguous(k, 16)
    vc = _ensure_aligned_contiguous(v, 16)
    oc = _ensure_aligned_contiguous(o, 16)
    doc = _ensure_aligned_contiguous(do.to(qc.dtype), 16)
    ue_c = _ensure_aligned_contiguous(union_entries, 4)
    gc_c = _ensure_aligned_contiguous(group_counts, 4)
    bf_c = _ensure_aligned_contiguous(blk_first, 4)
    bl_c = _ensure_aligned_contiguous(blk_last, 4)
    lo_c = _ensure_aligned_contiguous(lo, 4)
    hi_c = _ensure_aligned_contiguous(hi, 4)
    rm_c = _ensure_aligned_contiguous(row_max, 4)
    id_c = _ensure_aligned_contiguous(inv_denom, 4)

    scale_f = float(scale)
    scale_log2 = float(scale * math.log2(math.e))
    arch = _device_arch(qc.device)
    with torch.cuda.device(qc.device):
        _get_compiled_backward_pack4(arch, hq, hkv)(
            qc,
            kc,
            vc,
            oc,
            doc,
            ue_c,
            gc_c,
            bf_c,
            bl_c,
            lo_c,
            hi_c,
            rm_c,
            id_c,
            dq,
            dk_fp32,
            dv_fp32,
            scale_f,
            scale_log2,
        )
    return dq, dk_fp32.to(k.dtype), dv_fp32.to(v.dtype)
