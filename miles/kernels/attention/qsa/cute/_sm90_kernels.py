# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Portions of this file (PTX 128-bit vector global reduction ``atomic_add4``, Hopper
# register butterfly ``contiguous_four``, and SW128 swizzle/address helpers) derive
# from NVIDIA's Hopper CuTeDSL attention helpers.

"""Hopper (SM90) CuTeDSL WGMMA kernels for QSA block-indexed attention.

Combines three Hopper ``warpgroup`` WGMMA kernels in one module (sharing
``Pack4BlockUnionSM100`` for canonical sorted 4-query block union with zero D2H sync):
  * ``MilesBlockForwardPack4SM90``: ``packingQ=4`` M64 WGMMA forward (2 CTAs/SM) with
    native register softmax, ``RS`` register-A ``P @ V`` WGMMA (zero ``P`` SMEM round-trip),
    hybrid TMA 2D + 128-bit ``cp.async`` gather, and optional fused FP32 output write
    (``save_fp32_out=True``) for FP32 ``delta = sum(O_fp32 * dO)`` backward alignment.
  * ``MilesBlockForwardSM90``: 1 Q/CTA M64 WGMMA forward streaming compacted blocks from
    the sorted union table (identical deduplicated set semantics and strict per-query NaN
    isolation for ``pack4_mode="off"`` and low-overlap ``pack4_mode="auto"`` fallback).
  * ``MilesBlockBackwardPack4SM90``: ``packingQ=4`` M64 WGMMA backward (2 CTAs/SM, ~113 KB
    SMEM) with fused FP32/BF16 ``delta = sum(O * dO)``, half-streamed ``V`` (64x128)
    aliased by ``P``/``dS``, register-A ``RS`` ``dQ`` WGMMA, pure ascending L2-friendly
    tile traversal, overlapped ``dK`` ``red.relaxed.gpu.global.add.v4.f32`` + ``dV`` WGMMA,
    and head-contiguous ``[Hkv, S, 256]`` FP32 gradient accumulation.
"""

import cutlass
import cutlass.cute as cute
from cuda.bindings import driver as cuda
from cutlass import Float32, Int32, Int64, Uint32, utils
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import cpasync, warpgroup
from cutlass.cutlass_dsl import dsl_user_op
from cutlass.utils import LayoutEnum
from quack import copy_utils, layout_utils, sm90_utils

from miles.kernels.attention.qsa.cute._sm100_kernels import (
    Pack4BlockUnionSM100,
    _alloc_sw128,
    _off2d_i64,
    _off3d_i64,
    atomic_add4,
    read_union_metadata_pack4,
    swizzle_view,
    vector_target,
)


@cute.jit
def contiguous_four(a0, a1, b0, b1, tid):
    """Redistribute four FP32 WGMMA accumulator values per lane into contiguous 4-wide vectors."""
    for bit in cutlass.range_constexpr(2):
        mask = 2 if bit == 0 else 1
        high = (tid & mask) != 0
        t0 = a0 if high else b0
        t1 = a1 if high else b1
        t0 = cute.arch.shuffle_sync_bfly(t0, mask)
        t1 = cute.arch.shuffle_sync_bfly(t1, mask)
        if high:
            a0, a1 = t0, t1
        else:
            b0, b1 = t0, t1
    return a0, a1, b0, b1


@cute.jit
def store_pair(raw, row, col, x0, x1):
    """Store two BF16 values together (32-bit STS) into an SW128 shared tile."""
    byte = cute.crd2idx((row, col), raw.layout.outer) * 2
    offset = (byte ^ ((byte >> 3) & 0x70)) // 2
    target = cute.make_tensor((raw.iterator + offset).align(4), cute.make_layout((2,)))
    values = cute.make_rmem_tensor((2,), raw.element_type)
    values[0] = x0.to(raw.element_type)
    values[1] = x1.to(raw.element_type)
    atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), raw.element_type, num_bits_per_copy=32)
    cute.copy(atom, values, target)


@cute.jit
def load_query_pack4_sm90(
    q,
    sq_raw,
    q_base,
    t_len,
    kv_head,
    hbase,
    tid,
    group: cutlass.Constexpr,
    hq: cutlass.Constexpr,
    g_tile: cutlass.Constexpr,
):
    """Stage up to ``4 * g_tile <= 64`` query rows from ``[T, Hq, 256]`` into ``(64, 256)`` SW128 SMEM."""
    atom = cute.make_copy_atom(cpasync.CopyG2SOp(), q.element_type, num_bits_per_copy=128)
    zero_atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), q.element_type, num_bits_per_copy=128)
    zeros = cute.make_rmem_tensor((8,), q.element_type)
    zeros.fill(0)
    active_h = 4 * g_tile
    for item in cutlass.range_constexpr(16):
        index = (tid + item * 128) * 8
        row, d = index // 256, index % 256
        dst = vector_target(sq_raw, row, d)
        p, lh = row // g_tile, row % g_tile
        qi = q_base + p
        if row < active_h and qi < t_len and hbase + lh < group:
            off = _off3d_i64(qi, kv_head * group + hbase + lh, d, hq)
            cute.copy(atom, cute.make_tensor((q.iterator + off).align(16), cute.make_layout((8,))), dst)
        else:
            cute.copy(zero_atom, zeros, dst)


@cute.jit
def load_query_1q_sm90(
    q,
    sq_raw,
    qi,
    kv_head,
    hbase,
    tid,
    group: cutlass.Constexpr,
    hq: cutlass.Constexpr,
    g_tile: cutlass.Constexpr,
):
    """Stage up to ``g_tile <= 16`` query heads for one query into ``(64, 256)`` SW128 SMEM."""
    atom = cute.make_copy_atom(cpasync.CopyG2SOp(), q.element_type, num_bits_per_copy=128)
    zero_atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), q.element_type, num_bits_per_copy=128)
    zeros = cute.make_rmem_tensor((8,), q.element_type)
    zeros.fill(0)
    for item in cutlass.range_constexpr(16):
        index = (tid + item * 128) * 8
        row, d = index // 256, index % 256
        dst = vector_target(sq_raw, row, d)
        if row < g_tile and hbase + row < group:
            off = _off3d_i64(qi, kv_head * group + hbase + row, d, hq)
            cute.copy(atom, cute.make_tensor((q.iterator + off).align(16), cute.make_layout((8,))), dst)
        else:
            cute.copy(zero_atom, zeros, dst)


@cute.jit
def publish_metadata_sm90(tok, mask, si, sm, fast, any_flag, tid, use_tma: cutlass.Constexpr):
    """Publish decoded token IDs/masks to SMEM and detect 32-token TMA-aligned halves."""
    if tid < 64:
        si[tid] = tok
        sm[tid] = mask
        lane = tid & 31
        any_valid = cute.arch.vote_ballot_sync(mask != 0) != 0
        first = cute.arch.shuffle_sync(tok, 0)
        full = cute.arch.vote_all_sync(
            (mask != 0) & (tok == first + lane) & ((first & Int32(31)) == Int32(0))
        )
        if lane == 0:
            any_flag[tid >> 5] = Int32(any_valid)
            fast[tid >> 5] = Int32(full) if cutlass.const_expr(use_tma) else Int32(0)
    cute.arch.sync_threads()
    return (any_flag[0] | any_flag[1]) != 0


@cute.jit
def load_kv_pair_sm90(
    k,
    v,
    tk,
    tv,
    sk_raw,
    sv_raw,
    sk,
    sv,
    si,
    sm,
    fast,
    kv_head,
    tid,
    barrier,
    phase,
    atom_k: cute.CopyAtom,
    atom_v: cute.CopyAtom,
    hkv: cutlass.Constexpr,
    use_tma: cutlass.Constexpr,
):
    """Stage 64 K and V tokens using TMA for 32-aligned contiguous halves or 128-bit cp.async gather."""
    num_fast = (fast[0] & 1) + (fast[1] & 1)
    if cutlass.const_expr(use_tma):
        if tid < 32 and num_fast > 0:
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(barrier.iterator, num_fast * 32768)
            for piece in cutlass.range_constexpr(2):
                if (fast[piece] & 1) != 0:
                    token = si[piece * 32]
                    for col in cutlass.range_constexpr(4):
                        gk = cute.local_tile(tk[None, None, kv_head], (32, 64), (token >> 5, col))
                        gv = cute.local_tile(tv[None, None, kv_head], (32, 64), (token >> 5, col))
                        dk = cute.local_tile(sk, (32, 64), (piece, col))
                        dv = cute.local_tile(sv, (32, 64), (piece, col))
                        lk, _, _ = copy_utils.tma_get_copy_fn(
                            atom_k, 0, cute.make_layout(1), gk, dk, single_stage=True
                        )
                        lv, _, _ = copy_utils.tma_get_copy_fn(
                            atom_v, 0, cute.make_layout(1), gv, dv, single_stage=True
                        )
                        lk(tma_bar_ptr=barrier.iterator)
                        lv(tma_bar_ptr=barrier.iterator)
    atom = cute.make_copy_atom(cpasync.CopyG2SOp(), k.element_type, num_bits_per_copy=128)
    zero_atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), k.element_type, num_bits_per_copy=128)
    zeros = cute.make_rmem_tensor((8,), k.element_type)
    zeros.fill(0)
    for piece in cutlass.range_constexpr(2):
        if (fast[piece] & 1) == 0:
            for item in cutlass.range_constexpr(8):
                index = (tid + item * 128) * 8
                row, d = piece * 32 + index // 256, index % 256
                dstk, dstv = vector_target(sk_raw, row, d), vector_target(sv_raw, row, d)
                if sm[row] != 0:
                    off = _off3d_i64(si[row], kv_head, d, hkv)
                    cute.copy(atom, cute.make_tensor((k.iterator + off).align(16), cute.make_layout((8,))), dstk)
                    cute.copy(atom, cute.make_tensor((v.iterator + off).align(16), cute.make_layout((8,))), dstv)
                else:
                    cute.copy(zero_atom, zeros, dstk)
                    cute.copy(zero_atom, zeros, dstv)
    cute.arch.cp_async_commit_group()
    cute.arch.cp_async_wait_group(0)
    if cutlass.const_expr(use_tma):
        if num_fast > 0:
            cute.arch.mbarrier_wait(barrier.iterator, phase)
            phase ^= 1
    cute.arch.sync_threads()
    cute.arch.fence_view_async_shared()
    return phase


@cute.jit
def start_matrix_sm90(
    data,
    tma,
    raw,
    shared,
    si,
    sm,
    fast,
    kv_head,
    tid,
    barrier,
    atom_tma: cute.CopyAtom,
    hkv: cutlass.Constexpr,
    width: cutlass.Constexpr,
    offset: cutlass.Constexpr,
    use_tma: cutlass.Constexpr,
):
    """Issue async TMA / 128-bit cp.async staging of one ``(64, width)`` slice without waiting."""
    num_fast = (fast[0] & 1) + (fast[1] & 1)
    if cutlass.const_expr(use_tma):
        if tid < 32 and num_fast > 0:
            with cute.arch.elect_one():
                cute.arch.mbarrier_arrive_and_expect_tx(barrier.iterator, num_fast * 32 * width * 2)
            for piece in cutlass.range_constexpr(2):
                if (fast[piece] & 1) != 0:
                    token = si[piece * 32]
                    for col in cutlass.range_constexpr(width // 64):
                        src = cute.local_tile(
                            tma[None, None, kv_head], (32, 64), (token >> 5, offset // 64 + col)
                        )
                        dst = cute.local_tile(shared, (32, 64), (piece, col))
                        copy, _, _ = copy_utils.tma_get_copy_fn(
                            atom_tma, 0, cute.make_layout(1), src, dst, single_stage=True
                        )
                        copy(tma_bar_ptr=barrier.iterator)
    atom = cute.make_copy_atom(cpasync.CopyG2SOp(), data.element_type, num_bits_per_copy=128)
    zero_atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), data.element_type, num_bits_per_copy=128)
    zeros = cute.make_rmem_tensor((8,), data.element_type)
    zeros.fill(0)
    for piece in cutlass.range_constexpr(2):
        if (fast[piece] & 1) == 0:
            for item in cutlass.range_constexpr(width // 32):
                index = (tid + item * 128) * 8
                row, d = piece * 32 + index // width, index % width
                dst = vector_target(raw, row, d)
                if sm[row] != 0:
                    off = _off3d_i64(si[row], kv_head, offset + d, hkv)
                    cute.copy(atom, cute.make_tensor((data.iterator + off).align(16), cute.make_layout((8,))), dst)
                else:
                    cute.copy(zero_atom, zeros, dst)
    cute.arch.cp_async_commit_group()
    return num_fast


@cute.jit
def finish_matrix_sm90(barrier, phase, num_fast, use_tma: cutlass.Constexpr):
    """Wait for an in-flight async ``start_matrix_sm90`` transfer and fence SMEM for WGMMA."""
    cute.arch.cp_async_wait_group(0)
    if cutlass.const_expr(use_tma):
        if num_fast > 0:
            cute.arch.mbarrier_wait(barrier.iterator, phase)
            phase ^= 1
    cute.arch.sync_threads()
    cute.arch.fence_view_async_shared()
    return phase


@cute.jit
def load_matrix_sm90(
    data,
    tma,
    raw,
    shared,
    si,
    sm,
    fast,
    kv_head,
    tid,
    barrier,
    phase,
    atom_tma: cute.CopyAtom,
    hkv: cutlass.Constexpr,
    width: cutlass.Constexpr,
    offset: cutlass.Constexpr,
    use_tma: cutlass.Constexpr,
):
    """Stage one K/V matrix slice ``(64, width)`` with TMA or 128-bit predicated cp.async gather."""
    num_fast = start_matrix_sm90(
        data, tma, raw, shared, si, sm, fast, kv_head, tid, barrier, atom_tma, hkv, width, offset, use_tma
    )
    return finish_matrix_sm90(barrier, phase, num_fast, use_tma)


@cute.jit
def _compute_delta_pack4_fp32_sm90(
    o_fp32,
    do,
    delta_smem,
    q_base,
    t_len,
    kv_head,
    hbase,
    tid,
    group: cutlass.Constexpr,
    hq: cutlass.Constexpr,
    g_tile: cutlass.Constexpr,
):
    """Cooperatively compute FP32 ``delta[row] = sum_d(O_fp32 * dO_bf16)`` for up to ``4 * g_tile`` rows."""
    warp_id, lane = tid >> 5, tid & 31
    active_h = 4 * g_tile
    o_atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), Float32, num_bits_per_copy=128)
    do_atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), do.element_type, num_bits_per_copy=128)
    o_lo = cute.make_rmem_tensor((4,), Float32)
    o_hi = cute.make_rmem_tensor((4,), Float32)
    do_vec = cute.make_rmem_tensor((8,), do.element_type)
    rows_per_warp = (active_h + 3) // 4
    for r_iter in cutlass.range_constexpr(rows_per_warp):
        row = warp_id * rows_per_warp + r_iter
        if row < active_h:
            p_r, lh_r = row // g_tile, row % g_tile
            qi_r = q_base + p_r
            acc_d = Float32(0.0)
            if qi_r < t_len and hbase + lh_r < group:
                off = _off3d_i64(qi_r, kv_head * group + hbase + lh_r, lane * 8, hq)
                cute.copy(do_atom, cute.make_tensor((do.iterator + off).align(16), cute.make_layout((8,))), do_vec)
                cute.copy(o_atom, cute.make_tensor((o_fp32.iterator + off).align(16), cute.make_layout((4,))), o_lo)
                cute.copy(
                    o_atom,
                    cute.make_tensor((o_fp32.iterator + off + Int64(4)).align(16), cute.make_layout((4,))),
                    o_hi,
                )
                for k_e in cutlass.range_constexpr(4):
                    acc_d += o_lo[k_e] * do_vec[k_e].to(Float32) + o_hi[k_e] * do_vec[k_e + 4].to(Float32)
            for sh in cutlass.range_constexpr(5):
                acc_d += cute.arch.shuffle_sync_bfly(acc_d, 1 << sh)
            if lane == 0:
                delta_smem[row] = acc_d


@cute.jit
def _compute_delta_pack4_sm90(
    o,
    do,
    delta_smem,
    q_base,
    t_len,
    kv_head,
    hbase,
    tid,
    group: cutlass.Constexpr,
    hq: cutlass.Constexpr,
    g_tile: cutlass.Constexpr,
):
    """Cooperatively compute FP32 ``delta[row] = sum_d(O_bf16 * dO_bf16)`` for up to ``4 * g_tile`` rows."""
    warp_id, lane = tid >> 5, tid & 31
    active_h = 4 * g_tile
    vec_atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), o.element_type, num_bits_per_copy=128)
    o_vec = cute.make_rmem_tensor((8,), o.element_type)
    do_vec = cute.make_rmem_tensor((8,), o.element_type)
    rows_per_warp = (active_h + 3) // 4
    for r_iter in cutlass.range_constexpr(rows_per_warp):
        row = warp_id * rows_per_warp + r_iter
        if row < active_h:
            p_r, lh_r = row // g_tile, row % g_tile
            qi_r = q_base + p_r
            acc_d = Float32(0.0)
            if qi_r < t_len and hbase + lh_r < group:
                off = _off3d_i64(qi_r, kv_head * group + hbase + lh_r, lane * 8, hq)
                cute.copy(vec_atom, cute.make_tensor((o.iterator + off).align(16), cute.make_layout((8,))), o_vec)
                cute.copy(vec_atom, cute.make_tensor((do.iterator + off).align(16), cute.make_layout((8,))), do_vec)
                for k_e in cutlass.range_constexpr(8):
                    acc_d += o_vec[k_e].to(Float32) * do_vec[k_e].to(Float32)
            for sh in cutlass.range_constexpr(5):
                acc_d += cute.arch.shuffle_sync_bfly(acc_d, 1 << sh)
            if lane == 0:
                delta_smem[row] = acc_d


class MilesBlockForwardPack4SM90:
    """Hopper packingQ=4 M64 WGMMA forward with RS register-A PV and optional FP32 output."""

    def __init__(self, hq: int, hkv: int, save_fp32_out: bool = False, use_tma: bool = True):
        self.hq = hq
        self.hkv = hkv
        self.group = hq // hkv
        self.g_tile = min(16, self.group)
        self.active_h = 4 * self.g_tile
        self.save_fp32_out = save_fp32_out
        self.use_tma = use_tma

    @cute.jit
    def forward(
        self,
        q: cute.Tensor,
        k: cute.Tensor,
        v: cute.Tensor,
        union_entries: cute.Tensor,
        group_counts: cute.Tensor,
        blk_first: cute.Tensor,
        blk_last: cute.Tensor,
        lo: cute.Tensor,
        hi: cute.Tensor,
        out: cute.Tensor,
        out_fp32: cute.Tensor,
        row_max_out: cute.Tensor,
        inv_denom_out: cute.Tensor,
        scale_log2: Float32,
        pack_thresh: Int32,
        stream: cuda.CUstream,
    ):
        mma_qk = sm90_utils.make_tiled_mma(q.element_type, "K", "K", 64, source="SS")
        mma_pv = sm90_utils.make_tiled_mma(q.element_type, "K", "MN", 256, source="RS")
        tma_layout = sm90_utils.make_smem_layout(q.element_type, LayoutEnum.ROW_MAJOR, (32, 64))
        ak, tk = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), layout_utils.select(k, [0, 2, 1]), tma_layout, (32, 64)
        )
        av, tv = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), layout_utils.select(v, [0, 2, 1]), tma_layout, (32, 64)
        )
        n_hb = cute.ceil_div(self.group, self.g_tile)
        self.kernel(
            q,
            k,
            v,
            union_entries,
            group_counts,
            blk_first,
            blk_last,
            lo,
            hi,
            out,
            out_fp32,
            row_max_out,
            inv_denom_out,
            scale_log2,
            pack_thresh,
            tk,
            tv,
            mma_qk,
            mma_pv,
            ak,
            av,
        ).launch(grid=(union_entries.shape[0], self.hkv, n_hb), block=(128, 1, 1), min_blocks_per_mp=2, stream=stream)

    @cute.kernel
    def kernel(
        self,
        q: cute.Tensor,
        k: cute.Tensor,
        v: cute.Tensor,
        union_entries: cute.Tensor,
        group_counts: cute.Tensor,
        blk_first: cute.Tensor,
        blk_last: cute.Tensor,
        lo: cute.Tensor,
        hi: cute.Tensor,
        out: cute.Tensor,
        out_fp32: cute.Tensor,
        row_max_out: cute.Tensor,
        inv_denom_out: cute.Tensor,
        scale_log2: Float32,
        pack_thresh: Int32,
        tk,
        tv,
        mma_qk: cute.TiledMma,
        mma_pv: cute.TiledMma,
        atom_k: cute.CopyAtom,
        atom_v: cute.CopyAtom,
    ):
        tid, _, _ = cute.arch.thread_idx()
        g, kv_head, hb = cute.arch.block_idx()

        m_union = group_counts[g]
        if pack_thresh < 0 or m_union <= pack_thresh:
            hbase, q_base, t_len, skv = hb * self.g_tile, g * 4, q.shape[0], k.shape[0]

            alloc = utils.SmemAllocator()
            barrier = alloc.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
            if tid < 32:
                with cute.arch.elect_one():
                    cute.arch.mbarrier_init(barrier.iterator, 1)
            cute.arch.mbarrier_init_fence()
            cute.arch.sync_threads()
            phase = Int32(0)

            sq_raw = _alloc_sw128(alloc, q.element_type, (64, 256))
            sk_raw = _alloc_sw128(alloc, q.element_type, (64, 256))
            sv_raw = _alloc_sw128(alloc, q.element_type, (64, 256))
            sq, sk, sv = swizzle_view(sq_raw), swizzle_view(sk_raw), swizzle_view(sv_raw)
            si = alloc.allocate_tensor(Int32, cute.make_layout((64,)), byte_alignment=128)
            sm = alloc.allocate_tensor(Int32, cute.make_layout((64,)), byte_alignment=128)
            fast = alloc.allocate_tensor(Int32, cute.make_layout((2,)), byte_alignment=8)
            any_flag = alloc.allocate_tensor(Int32, cute.make_layout((2,)), byte_alignment=8)
            lohi_smem = alloc.allocate_tensor(Int32, cute.make_layout((8,)), byte_alignment=32)

            cs = mma_qk.get_slice(tid).partition_C(cute.make_identity_tensor((64, 64)))
            co = mma_pv.get_slice(tid).partition_C(cute.make_identity_tensor((64, 256)))
            acc_s, fq, fk = sm90_utils.partition_fragment_ABC(mma_qk.get_slice(0), (64, 64, 256), sq, sk)
            acc_o, fp_rs, fv = sm90_utils.partition_fragment_ABC(
                mma_pv.get_slice(0), (64, 256, 64), None, layout_utils.transpose_view(sv)
            )
            rp_view = cute.make_tensor(fp_rs.iterator, acc_s.layout)
            acc_o.fill(0.0)

            running_max = cute.make_rmem_tensor((2,), Float32)
            denominator = cute.make_rmem_tensor((2,), Float32)
            alpha = cute.make_rmem_tensor((2,), Float32)
            running_max.fill(-float("inf"))
            denominator.fill(0.0)

            load_query_pack4_sm90(q, sq_raw, q_base, t_len, kv_head, hbase, tid, self.group, self.hq, self.g_tile)
            cute.arch.cp_async_commit_group()
            if tid < 4:
                qi_lh = q_base + tid
                if qi_lh < t_len:
                    lohi_smem[tid * 2] = lo[qi_lh]
                    lohi_smem[tid * 2 + 1] = hi[qi_lh]
                else:
                    lohi_smem[tid * 2] = Int32(1)
                    lohi_smem[tid * 2 + 1] = Int32(0)
            cute.arch.sync_threads()

            next_tok, next_mbits = read_union_metadata_pack4(
                union_entries, blk_first, blk_last, lohi_smem, g, Int32(0), tid, skv, m_union
            )
            n_tiles = cute.ceil_div(m_union, 16)
            for tile in cutlass.range(n_tiles, unroll=1):
                has_work = publish_metadata_sm90(next_tok, next_mbits, si, sm, fast, any_flag, tid, self.use_tma)
                next_tok, next_mbits = read_union_metadata_pack4(
                    union_entries, blk_first, blk_last, lohi_smem, g, tile + 1, tid, skv, m_union
                )
                if has_work:
                    phase = load_kv_pair_sm90(
                        k,
                        v,
                        tk,
                        tv,
                        sk_raw,
                        sv_raw,
                        sk,
                        sv,
                        si,
                        sm,
                        fast,
                        kv_head,
                        tid,
                        barrier,
                        phase,
                        atom_k,
                        atom_v,
                        self.hkv,
                        self.use_tma,
                    )
                    sm90_utils.gemm(mma_qk, acc_s, fq, fk, zero_init=True, wg_wait=0)

                    for rr in cutlass.range_constexpr(2):
                        row, _ = cs[rr * 2]
                        p_r, lh_r = row // self.g_tile, row % self.g_tile
                        qi_r = q_base + p_r
                        member_bit = Int32(1) << p_r
                        row_valid = (row < self.active_h) & (qi_r < t_len) & (hbase + lh_r < self.group)
                        tile_max = Float32(-float("inf"))
                        for cc in cutlass.range_constexpr(16):
                            i = cc % 2 + rr * 2 + (cc // 2) * 4
                            _, col = cs[i]
                            value = Float32(-float("inf"))
                            if row_valid and (sm[col] & member_bit) != 0:
                                value = acc_s[i] * scale_log2
                            acc_s[i] = value
                            tile_max = cute.arch.fmax(tile_max, value)
                        for delta_b in cutlass.range_constexpr(2):
                            tile_max = cute.arch.fmax(
                                tile_max, cute.arch.shuffle_sync_bfly(tile_max, 1 << delta_b)
                            )
                        rm_cur = running_max[rr]
                        next_max = cute.arch.fmax(rm_cur, tile_max)
                        sc = cute.math.exp2(rm_cur - next_max) if next_max != -float("inf") else Float32(1.0)
                        total = Float32(0.0)
                        for pair in cutlass.range_constexpr(8):
                            i = rr * 2 + pair * 4
                            p0 = cute.math.exp2(acc_s[i] - next_max) if acc_s[i] != -float("inf") else Float32(0.0)
                            p1 = (
                                cute.math.exp2(acc_s[i + 1] - next_max)
                                if acc_s[i + 1] != -float("inf")
                                else Float32(0.0)
                            )
                            rp_view[i] = p0.to(q.element_type)
                            rp_view[i + 1] = p1.to(q.element_type)
                            total += p0 + p1
                        for delta_b in cutlass.range_constexpr(2):
                            total += cute.arch.shuffle_sync_bfly(total, 1 << delta_b)
                        denominator[rr] = denominator[rr] * sc + total
                        running_max[rr] = next_max
                        alpha[rr] = sc

                    for i in cutlass.range_constexpr(cute.size(acc_o)):
                        acc_o[i] *= alpha[(i % 4) // 2]
                    sm90_utils.gemm(mma_pv, acc_o, fp_rs, fv, zero_init=False, wg_wait=0)
                    cute.arch.sync_threads()

            cute.arch.cp_async_wait_group(0)
            if (tid & 3) == 0:
                for rr in cutlass.range_constexpr(2):
                    row, _ = cs[rr * 2]
                    p_r, lh_r = row // self.g_tile, row % self.g_tile
                    qi_r = q_base + p_r
                    if row < self.active_h and qi_r < t_len and hbase + lh_r < self.group:
                        denom_v = denominator[rr]
                        stat_off = _off2d_i64(qi_r, kv_head * self.group + hbase + lh_r, self.hq)
                        rm_store = Float32(-float("inf")) if denom_v == Float32(0.0) else running_max[rr]
                        id_store = Float32(0.0) if denom_v == Float32(0.0) else Float32(1.0) / denom_v
                        cute.make_tensor(row_max_out.iterator + stat_off, cute.make_layout((1,)))[0] = rm_store
                        cute.make_tensor(inv_denom_out.iterator + stat_off, cute.make_layout((1,)))[0] = id_store
            for i in cutlass.range_constexpr(cute.size(acc_o)):
                r, d = co[i]
                p_r, lh_r = r // self.g_tile, r % self.g_tile
                qi_r = q_base + p_r
                if r < self.active_h and qi_r < t_len and hbase + lh_r < self.group:
                    denom_v = denominator[(i % 4) // 2]
                    result = Float32(0.0) if denom_v == Float32(0.0) else acc_o[i] / denom_v
                    out_off = _off3d_i64(qi_r, kv_head * self.group + hbase + lh_r, d, self.hq)
                    cute.make_tensor(out.iterator + out_off, cute.make_layout((1,)))[0] = result.to(out.element_type)
                    if cutlass.const_expr(self.save_fp32_out):
                        cute.make_tensor(out_fp32.iterator + out_off, cute.make_layout((1,)))[0] = result


class MilesBlockForwardSM90:
    """Hopper 1 Q/CTA M64 WGMMA forward streaming compacted blocks from the sorted union table."""

    def __init__(self, hq: int, hkv: int, save_fp32_out: bool = False, use_tma: bool = True):
        self.hq = hq
        self.hkv = hkv
        self.group = hq // hkv
        self.g_tile = min(16, self.group)
        self.save_fp32_out = save_fp32_out
        self.use_tma = use_tma

    @cute.jit
    def forward(
        self,
        q: cute.Tensor,
        k: cute.Tensor,
        v: cute.Tensor,
        union_entries: cute.Tensor,
        group_counts: cute.Tensor,
        blk_first: cute.Tensor,
        blk_last: cute.Tensor,
        lo: cute.Tensor,
        hi: cute.Tensor,
        out: cute.Tensor,
        out_fp32: cute.Tensor,
        row_max_out: cute.Tensor,
        inv_denom_out: cute.Tensor,
        fallback_groups: cute.Tensor,
        fallback_count: cute.Tensor,
        scale_log2: Float32,
        use_fb_queue: Int32,
        stream: cuda.CUstream,
    ):
        mma_qk = sm90_utils.make_tiled_mma(q.element_type, "K", "K", 64, source="SS")
        mma_pv = sm90_utils.make_tiled_mma(q.element_type, "K", "MN", 256, source="RS")
        tma_layout = sm90_utils.make_smem_layout(q.element_type, LayoutEnum.ROW_MAJOR, (32, 64))
        ak, tk = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), layout_utils.select(k, [0, 2, 1]), tma_layout, (32, 64)
        )
        av, tv = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), layout_utils.select(v, [0, 2, 1]), tma_layout, (32, 64)
        )
        n_hb = cute.ceil_div(self.group, self.g_tile)
        gx, gy, gz = Int32(q.shape[0]), Int32(self.hkv), Int32(n_hb)
        if use_fb_queue > Int32(0):
            tot = Int64(q.shape[0]) * Int64(self.hkv * n_hb)
            fb_cap = Int64(use_fb_queue)
            gx, gy, gz = Int32(tot if tot < fb_cap else fb_cap), Int32(1), Int32(1)
        self.kernel(
            q,
            k,
            v,
            union_entries,
            group_counts,
            blk_first,
            blk_last,
            lo,
            hi,
            out,
            out_fp32,
            row_max_out,
            inv_denom_out,
            fallback_groups,
            fallback_count,
            scale_log2,
            use_fb_queue,
            tk,
            tv,
            mma_qk,
            mma_pv,
            ak,
            av,
        ).launch(grid=(gx, gy, gz), block=(128, 1, 1), min_blocks_per_mp=2, stream=stream)

    @cute.kernel
    def kernel(
        self,
        q: cute.Tensor,
        k: cute.Tensor,
        v: cute.Tensor,
        union_entries: cute.Tensor,
        group_counts: cute.Tensor,
        blk_first: cute.Tensor,
        blk_last: cute.Tensor,
        lo: cute.Tensor,
        hi: cute.Tensor,
        out: cute.Tensor,
        out_fp32: cute.Tensor,
        row_max_out: cute.Tensor,
        inv_denom_out: cute.Tensor,
        fallback_groups: cute.Tensor,
        fallback_count: cute.Tensor,
        scale_log2: Float32,
        use_fb_queue: Int32,
        tk,
        tv,
        mma_qk: cute.TiledMma,
        mma_pv: cute.TiledMma,
        atom_k: cute.CopyAtom,
        atom_v: cute.CopyAtom,
    ):
        tid, _, _ = cute.arch.thread_idx()
        bx, by, bz = cute.arch.block_idx()
        grid_x, _, _ = cute.arch.grid_dim()
        n_hb = cute.ceil_div(self.group, self.g_tile)
        t_len, skv, m_cap = q.shape[0], k.shape[0], union_entries.shape[1]

        alloc = utils.SmemAllocator()
        barrier = alloc.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
        sq_raw = _alloc_sw128(alloc, q.element_type, (64, 256))
        sk_raw = _alloc_sw128(alloc, q.element_type, (64, 256))
        sv_raw = _alloc_sw128(alloc, q.element_type, (64, 256))
        sq, sk, sv = swizzle_view(sq_raw), swizzle_view(sk_raw), swizzle_view(sv_raw)
        si = alloc.allocate_tensor(Int32, cute.make_layout((64,)), byte_alignment=128)
        sm = alloc.allocate_tensor(Int32, cute.make_layout((64,)), byte_alignment=128)
        fast = alloc.allocate_tensor(Int32, cute.make_layout((2,)), byte_alignment=8)
        any_flag = alloc.allocate_tensor(Int32, cute.make_layout((2,)), byte_alignment=8)
        tile_blks = alloc.allocate_tensor(Int32, cute.make_layout((16,)), byte_alignment=64)
        tile_state = alloc.allocate_tensor(Int32, cute.make_layout((2,)), byte_alignment=8)

        n_fb = fallback_count[0] if use_fb_queue > Int32(0) else Int32(1)
        if use_fb_queue == Int32(0) or n_fb > Int32(0):
            if tid < 32:
                with cute.arch.elect_one():
                    cute.arch.mbarrier_init(barrier.iterator, 1)
            cute.arch.mbarrier_init_fence()
            cute.arch.sync_threads()
            phase = Int32(0)

            cs = mma_qk.get_slice(tid).partition_C(cute.make_identity_tensor((64, 64)))
            co = mma_pv.get_slice(tid).partition_C(cute.make_identity_tensor((64, 256)))
            acc_s, fq, fk = sm90_utils.partition_fragment_ABC(mma_qk.get_slice(0), (64, 64, 256), sq, sk)
            acc_o, fp_rs, fv = sm90_utils.partition_fragment_ABC(
                mma_pv.get_slice(0), (64, 256, 64), None, layout_utils.transpose_view(sv)
            )
            rp_view = cute.make_tensor(fp_rs.iterator, acc_s.layout)

            running_max = cute.make_rmem_tensor((2,), Float32)
            denominator = cute.make_rmem_tensor((2,), Float32)
            alpha = cute.make_rmem_tensor((2,), Float32)
            lane32_mask_lt = (Uint32(1) << Uint32(tid & 31)) - Uint32(1)

            n_work = n_fb * Int32(4 * self.hkv * n_hb) if use_fb_queue > Int32(0) else Int32(1)
            work_idx = bx if use_fb_queue > Int32(0) else Int32(0)
            while work_idx < n_work:
                qi, kv_head, hb, g_idx, p = Int32(0), Int32(0), Int32(0), Int32(0), Int32(0)
                if use_fb_queue > Int32(0):
                    rem = work_idx
                    hb = rem % Int32(n_hb)
                    rem = rem // Int32(n_hb)
                    kv_head = rem % Int32(self.hkv)
                    rem = rem // Int32(self.hkv)
                    p = rem & Int32(3)
                    g_idx = fallback_groups[rem >> Int32(2)]
                    qi = g_idx * Int32(4) + p
                else:
                    qi, kv_head, hb = bx, by, bz
                    g_idx, p = qi >> Int32(2), qi & Int32(3)

                if qi < t_len:
                    hbase = hb * self.g_tile
                    m_union = group_counts[g_idx]
                    p_bit = Int32(1) << p
                    lo_q, hi_q = lo[qi], hi[qi]

                    acc_o.fill(0.0)
                    running_max.fill(-float("inf"))
                    denominator.fill(0.0)
                    load_query_1q_sm90(q, sq_raw, qi, kv_head, hbase, tid, self.group, self.hq, self.g_tile)
                    cute.arch.cp_async_commit_group()
                    cute.arch.sync_threads()

                    u_pos = Int32(0)
                    while u_pos < m_union:
                        if tid < 32:
                            staged = Int32(0)
                            scan = u_pos
                            while staged < Int32(16) and scan < m_union:
                                need = Int32(16) - staged
                                idx_u = scan + tid
                                is_match = Int32(0)
                                b_val = Int32(0)
                                if tid < need and idx_u < m_union:
                                    entry = cute.make_tensor(
                                        union_entries.iterator + _off2d_i64(g_idx, idx_u, m_cap),
                                        cute.make_layout((1,)),
                                    )[0]
                                    if ((entry >> Int32(28)) & p_bit) != Int32(0):
                                        b_val = entry & Int32(0x0FFFFFFF)
                                        is_match = Int32(1)
                                ballot = Uint32(cute.arch.vote_ballot_sync(is_match != Int32(0)))
                                if is_match != Int32(0):
                                    l_off = Int32(cute.arch.popc(ballot & lane32_mask_lt))
                                    tile_blks[staged + l_off] = b_val
                                staged += Int32(cute.arch.popc(ballot))
                                scan += need
                            if tid == 0:
                                tile_state[0] = staged
                                tile_state[1] = scan
                        cute.arch.sync_threads()
                        cur_cnt = tile_state[0]
                        u_pos = tile_state[1]

                        if cur_cnt > Int32(0):
                            tok_v, mask_v = Int32(0), Int32(0)
                            if tid < 64:
                                b_slot = tid >> 2
                                if b_slot < cur_cnt:
                                    b = tile_blks[b_slot]
                                    cand = blk_first[b] + (tid & 3)
                                    if (
                                        cand >= Int32(0)
                                        and cand <= blk_last[b]
                                        and cand >= lo_q
                                        and cand <= hi_q
                                        and cand < skv
                                    ):
                                        tok_v, mask_v = cand, Int32(1)
                            has_work = publish_metadata_sm90(
                                tok_v, mask_v, si, sm, fast, any_flag, tid, self.use_tma
                            )
                            if has_work:
                                phase = load_kv_pair_sm90(
                                    k,
                                    v,
                                    tk,
                                    tv,
                                    sk_raw,
                                    sv_raw,
                                    sk,
                                    sv,
                                    si,
                                    sm,
                                    fast,
                                    kv_head,
                                    tid,
                                    barrier,
                                    phase,
                                    atom_k,
                                    atom_v,
                                    self.hkv,
                                    self.use_tma,
                                )
                                sm90_utils.gemm(mma_qk, acc_s, fq, fk, zero_init=True, wg_wait=0)

                                for rr in cutlass.range_constexpr(2):
                                    row, _ = cs[rr * 2]
                                    row_valid = (row < self.g_tile) & (hbase + row < self.group)
                                    tile_max = Float32(-float("inf"))
                                    for cc in cutlass.range_constexpr(16):
                                        i = cc % 2 + rr * 2 + (cc // 2) * 4
                                        _, col = cs[i]
                                        value = Float32(-float("inf"))
                                        if row_valid and sm[col] != 0:
                                            value = acc_s[i] * scale_log2
                                        acc_s[i] = value
                                        tile_max = cute.arch.fmax(tile_max, value)
                                    for delta_b in cutlass.range_constexpr(2):
                                        tile_max = cute.arch.fmax(
                                            tile_max, cute.arch.shuffle_sync_bfly(tile_max, 1 << delta_b)
                                        )
                                    rm_cur = running_max[rr]
                                    next_max = cute.arch.fmax(rm_cur, tile_max)
                                    sc = (
                                        cute.math.exp2(rm_cur - next_max)
                                        if next_max != -float("inf")
                                        else Float32(1.0)
                                    )
                                    total = Float32(0.0)
                                    for pair in cutlass.range_constexpr(8):
                                        i = rr * 2 + pair * 4
                                        p0 = (
                                            cute.math.exp2(acc_s[i] - next_max)
                                            if acc_s[i] != -float("inf")
                                            else Float32(0.0)
                                        )
                                        p1 = (
                                            cute.math.exp2(acc_s[i + 1] - next_max)
                                            if acc_s[i + 1] != -float("inf")
                                            else Float32(0.0)
                                        )
                                        rp_view[i] = p0.to(q.element_type)
                                        rp_view[i + 1] = p1.to(q.element_type)
                                        total += p0 + p1
                                    for delta_b in cutlass.range_constexpr(2):
                                        total += cute.arch.shuffle_sync_bfly(total, 1 << delta_b)
                                    denominator[rr] = denominator[rr] * sc + total
                                    running_max[rr] = next_max
                                    alpha[rr] = sc

                                for i in cutlass.range_constexpr(cute.size(acc_o)):
                                    acc_o[i] *= alpha[(i % 4) // 2]
                                sm90_utils.gemm(mma_pv, acc_o, fp_rs, fv, zero_init=False, wg_wait=0)
                                cute.arch.sync_threads()

                    cute.arch.cp_async_wait_group(0)
                    if (tid & 3) == 0:
                        for rr in cutlass.range_constexpr(2):
                            row, _ = cs[rr * 2]
                            if row < self.g_tile and hbase + row < self.group:
                                denom_v = denominator[rr]
                                stat_off = _off2d_i64(qi, kv_head * self.group + hbase + row, self.hq)
                                rm_store = Float32(-float("inf")) if denom_v == Float32(0.0) else running_max[rr]
                                id_store = Float32(0.0) if denom_v == Float32(0.0) else Float32(1.0) / denom_v
                                cute.make_tensor(row_max_out.iterator + stat_off, cute.make_layout((1,)))[0] = rm_store
                                cute.make_tensor(inv_denom_out.iterator + stat_off, cute.make_layout((1,)))[
                                    0
                                ] = id_store
                    for i in cutlass.range_constexpr(cute.size(acc_o)):
                        r, d = co[i]
                        if r < self.g_tile and hbase + r < self.group:
                            denom_v = denominator[(i % 4) // 2]
                            result = Float32(0.0) if denom_v == Float32(0.0) else acc_o[i] / denom_v
                            out_off = _off3d_i64(qi, kv_head * self.group + hbase + r, d, self.hq)
                            cute.make_tensor(out.iterator + out_off, cute.make_layout((1,)))[0] = result.to(
                                out.element_type
                            )
                            if cutlass.const_expr(self.save_fp32_out):
                                cute.make_tensor(out_fp32.iterator + out_off, cute.make_layout((1,)))[0] = result
                    cute.arch.sync_threads()
                work_idx = work_idx + grid_x if use_fb_queue > Int32(0) else n_work


class MilesBlockBackwardPack4SM90:
    """Hopper packingQ=4 M64 WGMMA backward (2 CTAs/SM) with zero dK/dV SMEM exchange.

    Streams ``V`` in two 64x128 halves so ``sqr(32) + sdr(32) + skr(32) + svr(16) + meta(<1)``
    stays under 113 KB/CTA (2 CTAs/SM = 226 KB <= 228 KB, full 255 regs/thread). After ``dP``
    completes, ``P`` and ``dS`` alias ``svr``, ``dQ`` runs directly via ``RS`` register-A WGMMA,
    and ``dK``/``dV`` emit 128-bit ``red.relaxed.gpu.global.add.v4.f32`` via ``contiguous_four``
    register butterfly shuffles directly into head-contiguous ``[Hkv, S, 256]`` FP32 buffers.
    """

    def __init__(self, hq: int, hkv: int, o_is_fp32: bool = False, use_tma: bool = True):
        self.hq = hq
        self.hkv = hkv
        self.group = hq // hkv
        self.g_tile = min(16, self.group)
        self.active_h = 4 * self.g_tile
        self.o_is_fp32 = o_is_fp32
        self.use_tma = use_tma

    @cute.jit
    def backward(
        self,
        q: cute.Tensor,
        k: cute.Tensor,
        v: cute.Tensor,
        o: cute.Tensor,
        do: cute.Tensor,
        union_entries: cute.Tensor,
        group_counts: cute.Tensor,
        blk_first: cute.Tensor,
        blk_last: cute.Tensor,
        lo: cute.Tensor,
        hi: cute.Tensor,
        row_max_in: cute.Tensor,
        inv_denom_in: cute.Tensor,
        dq: cute.Tensor,
        dk: cute.Tensor,
        dv: cute.Tensor,
        scale: Float32,
        scale_log2: Float32,
        stream: cuda.CUstream,
    ):
        mma_qk = sm90_utils.make_tiled_mma(q.element_type, "K", "K", 64, source="SS")
        mma_dq = sm90_utils.make_tiled_mma(q.element_type, "K", "MN", 256, source="RS")
        mma_dkv = sm90_utils.make_tiled_mma(q.element_type, "MN", "MN", 64, source="SS")
        tma_layout = sm90_utils.make_smem_layout(q.element_type, LayoutEnum.ROW_MAJOR, (32, 64))
        ak, tk = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), layout_utils.select(k, [0, 2, 1]), tma_layout, (32, 64)
        )
        av, tv = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), layout_utils.select(v, [0, 2, 1]), tma_layout, (32, 64)
        )
        n_hb = cute.ceil_div(self.group, self.g_tile)
        self.kernel(
            q,
            k,
            v,
            o,
            do,
            union_entries,
            group_counts,
            blk_first,
            blk_last,
            lo,
            hi,
            row_max_in,
            inv_denom_in,
            dq,
            dk,
            dv,
            scale,
            scale_log2,
            tk,
            tv,
            mma_qk,
            mma_dq,
            mma_dkv,
            ak,
            av,
        ).launch(grid=(union_entries.shape[0], self.hkv, n_hb), block=(128, 1, 1), min_blocks_per_mp=2, stream=stream)

    @cute.kernel
    def kernel(
        self,
        q: cute.Tensor,
        k: cute.Tensor,
        v: cute.Tensor,
        o: cute.Tensor,
        do: cute.Tensor,
        union_entries: cute.Tensor,
        group_counts: cute.Tensor,
        blk_first: cute.Tensor,
        blk_last: cute.Tensor,
        lo: cute.Tensor,
        hi: cute.Tensor,
        row_max_in: cute.Tensor,
        inv_denom_in: cute.Tensor,
        dq: cute.Tensor,
        dk: cute.Tensor,
        dv: cute.Tensor,
        scale: Float32,
        scale_log2: Float32,
        tk,
        tv,
        mma_qk: cute.TiledMma,
        mma_dq: cute.TiledMma,
        mma_dkv: cute.TiledMma,
        atom_k: cute.CopyAtom,
        atom_v: cute.CopyAtom,
    ):
        tid, _, _ = cute.arch.thread_idx()
        g, kv_head, hb = cute.arch.block_idx()

        hbase, q_base, t_len, skv = hb * self.g_tile, g * 4, q.shape[0], k.shape[0]
        m_union = group_counts[g]

        alloc = utils.SmemAllocator()
        sqr = _alloc_sw128(alloc, q.element_type, (64, 256))
        sdr = _alloc_sw128(alloc, q.element_type, (64, 256))
        skr = _alloc_sw128(alloc, q.element_type, (64, 256))
        svr = _alloc_sw128(alloc, q.element_type, (64, 128))
        spr = cute.make_tensor(
            svr.iterator,
            sm90_utils.make_smem_layout(q.element_type, LayoutEnum.ROW_MAJOR, (64, 64)),
        )
        ssr = cute.make_tensor(
            svr.iterator + 4096,
            sm90_utils.make_smem_layout(q.element_type, LayoutEnum.ROW_MAJOR, (64, 64)),
        )
        sq, sd, sk, sv, sp, ss = (
            swizzle_view(sqr),
            swizzle_view(sdr),
            swizzle_view(skr),
            swizzle_view(svr),
            swizzle_view(spr),
            swizzle_view(ssr),
        )
        si = alloc.allocate_tensor(Int32, cute.make_layout((64,)), byte_alignment=128)
        sm = alloc.allocate_tensor(Int32, cute.make_layout((64,)), byte_alignment=128)
        fast = alloc.allocate_tensor(Int32, cute.make_layout((2,)), byte_alignment=8)
        any_flag = alloc.allocate_tensor(Int32, cute.make_layout((2,)), byte_alignment=8)
        lohi_smem = alloc.allocate_tensor(Int32, cute.make_layout((8,)), byte_alignment=32)
        delta_smem = alloc.allocate_tensor(Float32, cute.make_layout((64,)), byte_alignment=128)
        barrier = alloc.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)

        if tid < 32:
            with cute.arch.elect_one():
                cute.arch.mbarrier_init(barrier.iterator, 1)
        cute.arch.mbarrier_init_fence()
        if tid < 4:
            qi_lh = q_base + tid
            if qi_lh < t_len:
                lohi_smem[tid * 2] = lo[qi_lh]
                lohi_smem[tid * 2 + 1] = hi[qi_lh]
            else:
                lohi_smem[tid * 2] = Int32(1)
                lohi_smem[tid * 2 + 1] = Int32(0)
        load_query_pack4_sm90(q, sqr, q_base, t_len, kv_head, hbase, tid, self.group, self.hq, self.g_tile)
        load_query_pack4_sm90(do, sdr, q_base, t_len, kv_head, hbase, tid, self.group, self.hq, self.g_tile)
        cute.arch.cp_async_commit_group()
        if cutlass.const_expr(self.o_is_fp32):
            _compute_delta_pack4_fp32_sm90(
                o, do, delta_smem, q_base, t_len, kv_head, hbase, tid, self.group, self.hq, self.g_tile
            )
        else:
            _compute_delta_pack4_sm90(
                o, do, delta_smem, q_base, t_len, kv_head, hbase, tid, self.group, self.hq, self.g_tile
            )
        cute.arch.sync_threads()

        phase = Int32(0)
        cs = mma_qk.get_slice(tid).partition_C(cute.make_identity_tensor((64, 64)))
        cq = mma_dq.get_slice(tid).partition_C(cute.make_identity_tensor((64, 256)))
        cg = mma_dkv.get_slice(tid).partition_C(cute.make_identity_tensor((64, 64)))

        ap, fq, fk = sm90_utils.partition_fragment_ABC(mma_qk.get_slice(0), (64, 64, 256), sq, sk)
        adp = cute.make_rmem_tensor(cs.shape, Float32)
        aq, fds_rs, fkt = sm90_utils.partition_fragment_ABC(
            mma_dq.get_slice(0), (64, 256, 64), None, layout_utils.transpose_view(sk)
        )
        rds_view = cute.make_tensor(fds_rs.iterator, ap.layout)
        aq.fill(0.0)

        # Each thread owns exactly 2 distinct rows (rr=0, 1) across the 32 elements of cs.
        smax = cute.make_rmem_tensor((2,), Float32)
        sinv_denom = cute.make_rmem_tensor((2,), Float32)
        sdelta = cute.make_rmem_tensor((2,), Float32)
        for rr in cutlass.range_constexpr(2):
            row, _ = cs[rr * 2]
            p_r, lh_r = row // self.g_tile, row % self.g_tile
            qi_r = q_base + p_r
            if row < self.active_h and qi_r < t_len and hbase + lh_r < self.group:
                stat_off = _off2d_i64(qi_r, kv_head * self.group + hbase + lh_r, self.hq)
                smax[rr] = cute.make_tensor(row_max_in.iterator + stat_off, cute.make_layout((1,)))[0]
                sinv_denom[rr] = cute.make_tensor(inv_denom_in.iterator + stat_off, cute.make_layout((1,)))[0]
                sdelta[rr] = delta_smem[row]
            else:
                smax[rr], sinv_denom[rr], sdelta[rr] = Float32(0.0), Float32(0.0), Float32(0.0)

        # Pure ascending traversal preserves L2 cache locality for shared K/V and dK/dV
        # windows across concurrent CTAs; dk/dv are laid out head-contiguously [Hkv, S, 256].
        kv_head_base = Int64(kv_head) * Int64(skv) * Int64(256)
        n_tiles = cute.ceil_div(m_union, 16)
        if n_tiles > Int32(0):
            next_tok, next_mbits = read_union_metadata_pack4(
                union_entries, blk_first, blk_last, lohi_smem, g, Int32(0), tid, skv, m_union
            )
            for step in cutlass.range(n_tiles, unroll=1):
                has_work = publish_metadata_sm90(next_tok, next_mbits, si, sm, fast, any_flag, tid, self.use_tma)
                if step + Int32(1) < n_tiles:
                    next_tok, next_mbits = read_union_metadata_pack4(
                        union_entries, blk_first, blk_last, lohi_smem, g, step + Int32(1), tid, skv, m_union
                    )
                if has_work:
                    phase = load_matrix_sm90(
                        k,
                        tk,
                        skr,
                        sk,
                        si,
                        sm,
                        fast,
                        kv_head,
                        tid,
                        barrier,
                        phase,
                        atom_k,
                        self.hkv,
                        256,
                        0,
                        self.use_tma,
                    )
                    # Overlap Q @ K^T WGMMA with loading V half 0.
                    sm90_utils.gemm(mma_qk, ap, fq, fk, zero_init=True, wg_wait=1)
                    for half in cutlass.range_constexpr(2):
                        phase = load_matrix_sm90(
                            v,
                            tv,
                            svr,
                            sv,
                            si,
                            sm,
                            fast,
                            kv_head,
                            tid,
                            barrier,
                            phase,
                            atom_v,
                            self.hkv,
                            128,
                            half * 128,
                            self.use_tma,
                        )
                        do_half = cute.local_tile(sd, (64, 128), (0, half))
                        fo = mma_qk.make_fragment_A(mma_qk.get_slice(0).partition_A(do_half))
                        fv = mma_qk.make_fragment_B(mma_qk.get_slice(0).partition_B(sv))
                        sm90_utils.gemm(mma_qk, adp, fo, fv, zero_init=(half == 0), wg_wait=0)

                    # Recompute P and dS in registers, stage dS into RS fragment for dQ, and
                    # write 32-bit pairs into sp/ss (aliasing svr) for dK/dV.
                    for rr in cutlass.range_constexpr(2):
                        row, _ = cs[rr * 2]
                        p_r, lh_r = row // self.g_tile, row % self.g_tile
                        qi_r = q_base + p_r
                        member = Int32(1) << p_r
                        row_ok = (row < self.active_h) & (qi_r < t_len) & (hbase + lh_r < self.group)
                        rm_v, id_v, dl_v = smax[rr], sinv_denom[rr], sdelta[rr]
                        for pair in cutlass.range_constexpr(8):
                            i = rr * 2 + pair * 4
                            _, col0 = cs[i]
                            col1 = col0 + Int32(1)
                            p0, ds0 = Float32(0.0), Float32(0.0)
                            if row_ok and (sm[col0] & member) != 0:
                                p0 = cute.math.exp2(ap[i] * scale_log2 - rm_v) * id_v
                                ds0 = p0 * (adp[i] - dl_v) * scale
                            p1, ds1 = Float32(0.0), Float32(0.0)
                            if row_ok and (sm[col1] & member) != 0:
                                p1 = cute.math.exp2(ap[i + 1] * scale_log2 - rm_v) * id_v
                                ds1 = p1 * (adp[i + 1] - dl_v) * scale
                            rds_view[i] = ds0.to(q.element_type)
                            rds_view[i + 1] = ds1.to(q.element_type)
                            store_pair(spr, row, col0, p0, p1)
                            store_pair(ssr, row, col0, ds0, ds1)

                    cute.arch.sync_threads()
                    cute.arch.fence_view_async_shared()
                    # Launch RS dQ WGMMA asynchronously so it overlaps with chunk-0 dK WGMMA.
                    sm90_utils.gemm(mma_dq, aq, fds_rs, fkt, zero_init=False, wg_wait=-1)

                    for chunk in cutlass.range_constexpr(4):
                        qt = cute.local_tile(layout_utils.transpose_view(sq), (64, 64), (chunk, 0))
                        dot = cute.local_tile(layout_utils.transpose_view(sd), (64, 64), (chunk, 0))
                        ak, ads, aqs = sm90_utils.partition_fragment_ABC(
                            mma_dkv.get_slice(0), (64, 64, 64), layout_utils.transpose_view(ss), qt
                        )
                        av, aps, ados = sm90_utils.partition_fragment_ABC(
                            mma_dkv.get_slice(0), (64, 64, 64), layout_utils.transpose_view(sp), dot
                        )
                        sm90_utils.gemm(mma_dkv, ak, ads, aqs, zero_init=True, wg_wait=-1)
                        sm90_utils.gemm(mma_dkv, av, aps, ados, zero_init=True, wg_wait=1)
                        # Overlap dK butterfly + red.v4.f32 emission with in-flight dV WGMMA.
                        for rowpart in cutlass.range_constexpr(2):
                            for band in cutlass.range_constexpr(4):
                                ia = rowpart * 2 + band * 8
                                ib = ia + 4
                                row_k, d_k = cg[ia]
                                d_k += 2 * (tid & 3)
                                k0, k1, k2, k3 = contiguous_four(ak[ia], ak[ia + 1], ak[ib], ak[ib + 1], tid)
                                if sm[row_k] != 0:
                                    off_kv = kv_head_base + Int64(si[row_k]) * Int64(256) + Int64(chunk * 64 + d_k)
                                    atomic_add4(dk.iterator + off_kv, k0, k1, k2, k3)
                        warpgroup.wait_group(0)
                        for rowpart in cutlass.range_constexpr(2):
                            for band in cutlass.range_constexpr(4):
                                ia = rowpart * 2 + band * 8
                                ib = ia + 4
                                row_k, d_k = cg[ia]
                                d_k += 2 * (tid & 3)
                                v0, v1, v2, v3 = contiguous_four(av[ia], av[ia + 1], av[ib], av[ib + 1], tid)
                                if sm[row_k] != 0:
                                    off_kv = kv_head_base + Int64(si[row_k]) * Int64(256) + Int64(chunk * 64 + d_k)
                                    atomic_add4(dv.iterator + off_kv, v0, v1, v2, v3)
                    cute.arch.sync_threads()

        cute.arch.cp_async_wait_group(0)
        for i in cutlass.range_constexpr(cute.size(cq)):
            r, d = cq[i]
            p_r, lh_r = r // self.g_tile, r % self.g_tile
            qi_r = q_base + p_r
            if r < self.active_h and qi_r < t_len and hbase + lh_r < self.group:
                out_off = _off3d_i64(qi_r, kv_head * self.group + hbase + lh_r, d, self.hq)
                cute.make_tensor(dq.iterator + out_off, cute.make_layout((1,)))[0] = aq[i].to(dq.element_type)
