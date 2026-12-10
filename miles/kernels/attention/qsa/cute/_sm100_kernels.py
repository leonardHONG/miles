# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# Portions of this file (PTX 128-bit vector global reduction ``atomic_add4`` and SMEM SW128
# swizzle/address helpers ``swizzle_view`` / ``vector_target``) derive from NVIDIA's
# Blackwell CuTeDSL attention helpers.

"""Blackwell (SM100/SM103) CuTeDSL kernels for QSA block-indexed attention.

Combines four Blackwell ``tcgen05`` kernels in one module:
  * ``Pack4BlockUnionSM100``: single-pass GPU SMEM hash-union + in-SMEM bitonic sort
    (canonical ascending block-ID order for bitwise-deterministic forward) + compact
    fallback queue (0 D2H sync).
  * ``MilesBlockForwardPack4SM100``: ``packingQ=4`` native ``N=4*G_tile`` swapAB forward.
  * ``MilesBlockForwardSM100``: 1 Q/CTA swapAB forward streaming compacted blocks from the
    sorted union table (identical deduplicated set semantics across auto/on/off modes).
  * ``MilesBlockBackwardPack4SM100``: 256-thread FA-4 warp-specialized 2-stage K/V +
    2-buffer TMEM ``packingQ=4`` backward, handling all groups and ``T >= 1``.
"""

import cutlass
import cutlass.cute as cute
from cuda.bindings import driver as cuda
from cutlass import Float32, Int32, Int64, Uint32, utils
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import cpasync, tcgen05
from cutlass.cute.nvgpu.common import OperandMajorMode
from cutlass.cutlass_dsl import dsl_user_op
from cutlass.utils import LayoutEnum
from quack import layout_utils, sm90_utils


@dsl_user_op
def atomic_add4(ptr, x0, x1, x2, x3, *, loc=None, ip=None):
    """Fire-and-forget 128-bit FP32 vector reduction directly into global/L2 memory."""
    llvm.inline_asm(
        None,
        [ptr.llvm_ptr, x0.ir_value(), x1.ir_value(), x2.ir_value(), x3.ir_value()],
        "red.relaxed.gpu.global.add.v4.f32 [$0], {$1, $2, $3, $4};",
        "l,f,f,f,f",
        has_side_effects=True,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def tmem_before_sync(*, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [],
        "tcgen05.fence::before_thread_sync;",
        "",
        has_side_effects=True,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def tmem_after_sync(*, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [],
        "tcgen05.fence::after_thread_sync;",
        "",
        has_side_effects=True,
        is_align_stack=False,
        loc=loc,
        ip=ip,
    )


@cute.jit
def tmem_sync():
    tmem_before_sync()
    cute.arch.sync_threads()
    tmem_after_sync()


@cute.jit
def swizzle_view(t):
    return cute.make_tensor(
        cute.recast_ptr(t.iterator, t.layout.inner, t.element_type), t.layout.outer
    )


@cute.jit
def vector_target(t, row, dim):
    # BF16 SW128 shared layout; dim starts an aligned group of eight BF16 values (16 bytes).
    byte = cute.crd2idx((row, dim), t.layout.outer) * 2
    offset = (byte ^ ((byte >> 3) & 0x70)) // 2
    return cute.make_tensor((t.iterator + offset).align(16), cute.make_layout((8,)))


@cute.jit
def _off3d_i64(row, head, d, n_heads: cutlass.Constexpr):
    """64-bit element offset into contiguous ``[T, n_heads, 256]`` global tensor."""
    return Int64(row) * Int64(n_heads * 256) + Int64(head) * Int64(256) + Int64(d)


@cute.jit
def _off2d_i64(row, col, n_cols):
    """64-bit element offset into contiguous ``[R, n_cols]`` global tensor."""
    return Int64(row) * Int64(n_cols) + Int64(col)


def _alloc_sw128(alloc, dtype, shape):
    return alloc.allocate_tensor(
        dtype, sm90_utils.make_smem_layout(dtype, LayoutEnum.ROW_MAJOR, shape), byte_alignment=1024
    )


def _make_mma(dtype, shape, major_a, major_b):
    return cute.make_tiled_mma(
        tcgen05.MmaF16BF16Op(
            dtype,
            Float32,
            shape,
            tcgen05.CtaGroup.ONE,
            tcgen05.OperandSource.SMEM,
            major_a,
            major_b,
        )
    )


def _tmem_copy(op_cls, rep, mat):
    return tcgen05.make_tmem_copy(cute.make_copy_atom(op_cls(rep), Float32), mat)


@cute.jit
def load_query_native(q, sq_raw, qi, kv_head, hbase, tid, group: cutlass.Constexpr, hq: cutlass.Constexpr):
    """Stage up to 16 query heads from ``[T, Hq, 256]`` into SW128 SMEM, zero-padding tails."""
    atom = cute.make_copy_atom(cpasync.CopyG2SOp(), q.element_type, num_bits_per_copy=128)
    zero_atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), q.element_type, num_bits_per_copy=128)
    zeros = cute.make_rmem_tensor((8,), q.element_type)
    zeros.fill(0)
    for item in cutlass.range_constexpr(4):
        index = (tid + item * 128) * 8
        h, d = index // 256, index % 256
        dst = vector_target(sq_raw, h, d)
        if hbase + h < group:
            off = _off3d_i64(qi, kv_head * group + hbase + h, d, hq)
            cute.copy(atom, cute.make_tensor((q.iterator + off).align(16), cute.make_layout((8,))), dst)
        else:
            cute.copy(zero_atom, zeros, dst)


@cute.jit
def load_query_pack4(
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
    n_q_groups: cutlass.Constexpr,
):
    """Stage up to ``4 * g_tile`` query heads from ``[T, Hq, 256]`` directly into SW128 SMEM."""
    atom = cute.make_copy_atom(cpasync.CopyG2SOp(), q.element_type, num_bits_per_copy=128)
    zero_atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), q.element_type, num_bits_per_copy=128)
    zeros = cute.make_rmem_tensor((8,), q.element_type)
    zeros.fill(0)
    active_h = 4 * g_tile
    for item in cutlass.range_constexpr(4 * n_q_groups):
        index = (tid + item * 128) * 8
        nh, d = index // 256, index % 256
        dst = vector_target(sq_raw, nh, d)
        p, lh = nh // g_tile, nh % g_tile
        qi = q_base + p
        if nh < active_h and qi < t_len and hbase + lh < group:
            off = _off3d_i64(qi, kv_head * group + hbase + lh, d, hq)
            cute.copy(atom, cute.make_tensor((q.iterator + off).align(16), cute.make_layout((8,))), dst)
        else:
            cute.copy(zero_atom, zeros, dst)


@cute.jit
def load_kv_async(k, v, sk_raw, sv_raw, si, sm, kv_head, tid, hkv: cutlass.Constexpr):
    """Batch-4 warp-uniform 128-bit cp.async gather of 64 K/V tokens into SW128 SMEM."""
    atom = cute.make_copy_atom(cpasync.CopyG2SOp(), k.element_type, num_bits_per_copy=128)
    zero_atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), k.element_type, num_bits_per_copy=128)
    zeros = cute.make_rmem_tensor((8,), k.element_type)
    zeros.fill(0)
    w, d = tid >> 5, (tid & 31) * 8
    for grp in cutlass.range_constexpr(4):
        r0, r1, r2, r3 = (
            (grp * 4 + 0) * 4 + w,
            (grp * 4 + 1) * 4 + w,
            (grp * 4 + 2) * 4 + w,
            (grp * 4 + 3) * 4 + w,
        )
        m0, i0 = sm[r0], si[r0]
        m1, i1 = sm[r1], si[r1]
        m2, i2 = sm[r2], si[r2]
        m3, i3 = sm[r3], si[r3]
        for r, m, idx in ((r0, m0, i0), (r1, m1, i1), (r2, m2, i2), (r3, m3, i3)):
            dstk, dstv = vector_target(sk_raw, r, d), vector_target(sv_raw, r, d)
            if m != 0:
                off = _off3d_i64(idx, kv_head, d, hkv)
                cute.copy(atom, cute.make_tensor((k.iterator + off).align(16), cute.make_layout((8,))), dstk)
                cute.copy(atom, cute.make_tensor((v.iterator + off).align(16), cute.make_layout((8,))), dstv)
            else:
                cute.copy(zero_atom, zeros, dstk)
                cute.copy(zero_atom, zeros, dstv)
    cute.arch.cp_async_commit_group()


@cute.jit
def read_union_metadata_pack4(union_entries, blk_first, blk_last, lohi_smem, g, tile, tid, skv, m_union):
    """Decode 16 packed union entries using SMEM lo/hi bounds (keeps STACK:0)."""
    tok, mbits = Int32(0), Int32(0)
    m_cap = union_entries.shape[1]
    if tid < 64:
        b_slot = tile * 16 + (tid >> 2)
        if b_slot < m_union:
            entry = cute.make_tensor(
                union_entries.iterator + _off2d_i64(g, b_slot, m_cap), cute.make_layout((1,))
            )[0]
            b = entry & Int32(0x0FFFFFFF)
            qm = (entry >> Int32(28)) & Int32(0xF)
            cand = blk_first[b] + (tid & 3)
            if cand >= Int32(0) and cand <= blk_last[b] and cand < skv:
                m = Int32(0)
                if ((qm & Int32(1)) != 0) and cand >= lohi_smem[0] and cand <= lohi_smem[1]:
                    m = m | Int32(1)
                if ((qm & Int32(2)) != 0) and cand >= lohi_smem[2] and cand <= lohi_smem[3]:
                    m = m | Int32(2)
                if ((qm & Int32(4)) != 0) and cand >= lohi_smem[4] and cand <= lohi_smem[5]:
                    m = m | Int32(4)
                if ((qm & Int32(8)) != 0) and cand >= lohi_smem[6] and cand <= lohi_smem[7]:
                    m = m | Int32(8)
                if m != 0:
                    tok, mbits = cand, m
    return tok, mbits


@cute.jit
def publish_metadata(tok, mask, si, sm, any_flag, tid):
    """Publish decoded token IDs/masks to SMEM and return whether any slot in the tile is valid."""
    if tid < 64:
        si[tid] = tok
        sm[tid] = mask
        any_valid = cute.arch.vote_ballot_sync(mask != 0) != 0
        if (tid & 31) == 0:
            any_flag[tid >> 5] = Int32(any_valid)
    cute.arch.sync_threads()
    return (any_flag[0] | any_flag[1]) != 0


@cute.jit
def _rescale_tmem_o(t_o, o_load, o_store, o_coords, o_reg, row_scale, tid):
    for chunk in cutlass.range_constexpr(2):
        t_o_m = cute.make_tensor(t_o[None, chunk, 0].iterator, t_o.layout[0])
        cute.copy(o_load, o_load.get_slice(tid).partition_S(t_o_m), o_reg)
        cute.arch.fence_view_async_tmem_op("load")
        for i in cutlass.range_constexpr(cute.size(o_coords)):
            _, h = o_coords[i]
            o_reg[i] *= row_scale[h]
        cute.copy(o_store, o_reg, o_store.get_slice(tid).partition_D(t_o_m))
    cute.arch.fence_view_async_tmem_op("store")
    tmem_sync()


@cute.jit
def _issue_qk_dp_mma(qk, sk, sv, fq, fo, ts, tdp, mbar_ptr, tid):
    fk = qk.make_fragment_A(qk.get_slice(0).partition_A(sk))
    fv = qk.make_fragment_A(qk.get_slice(0).partition_A(sv))
    if tid < 32:
        qk.set(tcgen05.Field.ACCUMULATE, False)
        for kk in cutlass.range_constexpr(cute.size(fk, mode=[2])):
            cute.gemm(qk, ts, fk[None, None, kk], fq[None, None, kk], ts)
            qk.set(tcgen05.Field.ACCUMULATE, True)
        qk.set(tcgen05.Field.ACCUMULATE, False)
        for kk in cutlass.range_constexpr(cute.size(fv, mode=[2])):
            cute.gemm(qk, tdp, fv[None, None, kk], fo[None, None, kk], tdp)
            qk.set(tcgen05.Field.ACCUMULATE, True)
        with cute.arch.elect_one():
            tcgen05.commit(mbar_ptr)


@cute.jit
def _issue_dq_mma(dqm, sk, fds_dq, tdq0, tdq1, mbar_ptr, tid):
    sk_t = layout_utils.transpose_view(sk)
    fkt0 = dqm.make_fragment_A(dqm.get_slice(0).partition_A(cute.local_tile(sk_t, (128, 64), (0, 0))))
    fkt1 = dqm.make_fragment_A(dqm.get_slice(0).partition_A(cute.local_tile(sk_t, (128, 64), (1, 0))))
    if tid < 32:
        dqm.set(tcgen05.Field.ACCUMULATE, True)
        for kk in cutlass.range_constexpr(cute.size(fkt0, mode=[2])):
            cute.gemm(dqm, tdq0, fkt0[None, None, kk], fds_dq[None, None, kk], tdq0)
        for kk in cutlass.range_constexpr(cute.size(fkt1, mode=[2])):
            cute.gemm(dqm, tdq1, fkt1[None, None, kk], fds_dq[None, None, kk], tdq1)
        with cute.arch.elect_one():
            tcgen05.commit(mbar_ptr)


@cute.jit
def _prefetch_kv_stage(
    union_entries,
    blk_first,
    blk_last,
    lohi_smem,
    g,
    tile_idx,
    ltid,
    skv,
    m_union,
    si,
    sm,
    k,
    v,
    skr,
    svr,
    kv_head,
    hkv: cutlass.Constexpr,
):
    tok, mb = read_union_metadata_pack4(
        union_entries, blk_first, blk_last, lohi_smem, g, tile_idx, ltid, skv, m_union
    )
    if ltid < 64:
        si[ltid] = tok
        sm[ltid] = mb
    cute.arch.barrier(barrier_id=2, number_of_threads=128)
    load_kv_async(k, v, skr, svr, si, sm, kv_head, ltid, hkv)


@cute.jit
def _load_dkv_tmem(mgk, mgv, cg, ltid, free_mbar_ptr):
    lk = _tmem_copy(tcgen05.Ld16x128bOp, tcgen05.Repetition.x4, mgk)
    lv = _tmem_copy(tcgen05.Ld16x128bOp, tcgen05.Repetition.x4, mgv)
    ak = cute.make_rmem_tensor(cg.shape, Float32)
    av = cute.make_rmem_tensor(cg.shape, Float32)
    cute.copy(lk, lk.get_slice(ltid).partition_S(mgk), ak)
    cute.copy(lv, lv.get_slice(ltid).partition_S(mgv), av)
    cute.arch.fence_view_async_tmem_op("load")
    tmem_before_sync()
    cute.arch.mbarrier_arrive(free_mbar_ptr)
    return ak, av


class Pack4BlockUnionSM100:
    """Single-pass GPU SMEM hash-union + bitonic sort for 4-query groups (zero D2H sync).

    Deduplicates valid block IDs across queries ``[4g, 4g+3]`` using 16-block chunk Knuth
    hashing in SMEM (load factor <= 0.75 for ``M_blk <= 768``), sorts compacted entries by
    ascending block ID via in-SMEM bitonic sort so traversal order is strictly canonical and
    independent of warp schedule or hash collisions, and emits packed ``(qmask4 << 28) | blk_id``
    plus an optional fallback queue for low-overlap groups.
    """

    @cute.jit
    def build(
        self,
        blk_ids: cute.Tensor,
        blk_first: cute.Tensor,
        blk_last: cute.Tensor,
        lo: cute.Tensor,
        hi: cute.Tensor,
        union_entries: cute.Tensor,
        group_counts: cute.Tensor,
        fallback_groups: cute.Tensor,
        fallback_count: cute.Tensor,
        skv: Int32,
        pack_thresh: Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            blk_ids,
            blk_first,
            blk_last,
            lo,
            hi,
            union_entries,
            group_counts,
            fallback_groups,
            fallback_count,
            skv,
            pack_thresh,
        ).launch(grid=(union_entries.shape[0], 1, 1), block=(256, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        blk_ids: cute.Tensor,
        blk_first: cute.Tensor,
        blk_last: cute.Tensor,
        lo: cute.Tensor,
        hi: cute.Tensor,
        union_entries: cute.Tensor,
        group_counts: cute.Tensor,
        fallback_groups: cute.Tensor,
        fallback_count: cute.Tensor,
        skv: Int32,
        pack_thresh: Int32,
    ):
        tid, _, _ = cute.arch.thread_idx()
        g, _, _ = cute.arch.block_idx()

        alloc = utils.SmemAllocator()
        ht_key = alloc.allocate_tensor(Int32, cute.make_layout((4096,)), byte_alignment=128)
        ht_mask = alloc.allocate_tensor(Int32, cute.make_layout((4096,)), byte_alignment=128)
        sort_buf = alloc.allocate_tensor(Uint32, cute.make_layout((4096,)), byte_alignment=128)
        warp_totals = alloc.allocate_tensor(Int32, cute.make_layout((8,)), byte_alignment=32)

        for s in cutlass.range_constexpr(16):
            idx = s * 256 + tid
            ht_key[idx] = Int32(-1)
            ht_mask[idx] = Int32(0)
        cute.arch.sync_threads()

        t_len, m_blk, nb, m_cap = blk_ids.shape[0], blk_ids.shape[1], blk_first.shape[0], union_entries.shape[1]
        q_base = g * 4

        for p in cutlass.range_constexpr(4):
            qi = q_base + p
            if qi < t_len:
                lo_p, hi_p, bit_p = lo[qi], hi[qi], Int32(1 << p)
                eff_lo = lo_p if lo_p > Int32(0) else Int32(0)
                eff_hi = hi_p if hi_p < skv - Int32(1) else skv - Int32(1)
                slot = tid
                while slot < m_blk:
                    b = cute.make_tensor(
                        blk_ids.iterator + _off2d_i64(qi, slot, m_blk), cute.make_layout((1,))
                    )[0]
                    if b >= Int32(0) and b < nb:
                        bf = blk_first[b]
                        bl = blk_last[b]
                        eff_bf = bf if bf > eff_lo else eff_lo
                        eff_bl = bl if bl < eff_hi else eff_hi
                        if eff_bf <= eff_bl:
                            chunk_id = b >> Int32(4)
                            chunk_h = (
                                ((chunk_id & Int32(255)) * Int32(157))
                                ^ ((chunk_id >> Int32(8)) * Int32(37))
                            ) & Int32(255)
                            pos = (chunk_h << Int32(4)) | (b & Int32(15))
                            done, probes = Int32(0), Int32(0)
                            while done == 0 and probes < 4096:
                                old = cute.arch.atomic_cas(
                                    ht_key.iterator + pos,
                                    cmp=Int32(-1),
                                    val=b,
                                    sem="relaxed",
                                    scope="cta",
                                )
                                if old == Int32(-1) or old == b:
                                    _ = cute.arch.atomic_or(
                                        ht_mask.iterator + pos, bit_p, sem="relaxed", scope="cta"
                                    )
                                    done = Int32(1)
                                else:
                                    pos = (pos + Int32(1)) & Int32(4095)
                                    probes += Int32(1)
                    slot += Int32(256)

        cute.arch.sync_threads()

        # Compact unique entries into sort_buf as Uint32((blk_id << 4) | qmask4).
        # Because num_blocks <= 0x0FFFFFFE, blk_id <= 0x0FFFFFFD and packed <= 0xFFFFFFDF < 0xFFFFFFFF.
        warp_id, lane = tid >> 5, tid & 31
        lane_mask_lt = (Uint32(1) << Uint32(lane)) - Uint32(1)
        base = Int32(0)
        for s in cutlass.range_constexpr(16):
            idx = s * 256 + tid
            key_v = ht_key[idx]
            has = key_v != Int32(-1)
            ballot = Uint32(cute.arch.vote_ballot_sync(has))
            w_cnt = Int32(cute.arch.popc(ballot))
            l_off = Int32(cute.arch.popc(ballot & lane_mask_lt))
            if lane == 0:
                warp_totals[warp_id] = w_cnt
            cute.arch.sync_threads()
            w_off, stripe_total = Int32(0), Int32(0)
            for w in cutlass.range_constexpr(8):
                wt = warp_totals[w]
                if w < warp_id:
                    w_off += wt
                stripe_total += wt
            if has:
                out_pos = base + w_off + l_off
                if out_pos < Int32(4096):
                    sort_buf[out_pos] = (Uint32(key_v) << Uint32(4)) | Uint32(ht_mask[idx] & Int32(0xF))
            base += stripe_total
            cute.arch.sync_threads()

        # Canonical in-SMEM bitonic sort by ascending block ID eliminates hash-collision races.
        if base > Int32(1):
            n_pad = Int32(2)
            while n_pad < base:
                n_pad = n_pad << Int32(1)
            pad_i = base + tid
            while pad_i < n_pad:
                sort_buf[pad_i] = Uint32(0xFFFFFFFF)
                pad_i += Int32(256)
            cute.arch.sync_threads()

            half_n = n_pad >> Int32(1)
            k_sz = Int32(2)
            while k_sz <= n_pad:
                j_sz = k_sz >> Int32(1)
                while j_sz > Int32(0):
                    low_mask = j_sz - Int32(1)
                    high_mask = low_mask ^ Int32(-1)
                    p_idx = tid
                    while p_idx < half_n:
                        idx0 = ((p_idx & high_mask) << Int32(1)) | (p_idx & low_mask)
                        idx1 = idx0 | j_sz
                        v0 = sort_buf[idx0]
                        v1 = sort_buf[idx1]
                        asc = (idx0 & k_sz) == Int32(0)
                        if (asc and v0 > v1) or ((not asc) and v0 < v1):
                            sort_buf[idx0] = v1
                            sort_buf[idx1] = v0
                        p_idx += Int32(256)
                    cute.arch.sync_threads()
                    j_sz = j_sz >> Int32(1)
                k_sz = k_sz << Int32(1)

        out_i = tid
        while out_i < base:
            if out_i < m_cap:
                packed = sort_buf[out_i]
                key_out = Int32(packed >> Uint32(4))
                mask_out = Int32(packed & Uint32(0xF))
                cute.make_tensor(
                    union_entries.iterator + _off2d_i64(g, out_i, m_cap), cute.make_layout((1,))
                )[0] = (mask_out << Int32(28)) | key_out
            out_i += Int32(256)

        if tid == 0:
            capped = base if base < m_cap else m_cap
            group_counts[g] = capped
            if pack_thresh >= Int32(0) and capped > pack_thresh:
                fb_idx = cute.arch.atomic_add(
                    fallback_count.iterator, Int32(1), sem="relaxed", scope="gpu"
                )
                fallback_groups[fb_idx] = g


class MilesBlockForwardSM100:
    """Blackwell 1 Q/CTA swapAB forward streaming compacted blocks from the sorted union table."""

    def __init__(self, hq: int, hkv: int):
        self.hq = hq
        self.hkv = hkv
        self.group = hq // hkv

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
        row_max_out: cute.Tensor,
        inv_denom_out: cute.Tensor,
        fallback_groups: cute.Tensor,
        fallback_count: cute.Tensor,
        scale_log2: Float32,
        use_fb_queue: Int32,
        stream: cuda.CUstream,
    ):
        mma_qk = _make_mma(q.element_type, (64, 16, 16), OperandMajorMode.K, OperandMajorMode.K)
        mma_vp = _make_mma(q.element_type, (128, 16, 16), OperandMajorMode.MN, OperandMajorMode.K)
        n_hb = cute.ceil_div(self.group, 16)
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
            row_max_out,
            inv_denom_out,
            fallback_groups,
            fallback_count,
            scale_log2,
            use_fb_queue,
            mma_qk,
            mma_vp,
        ).launch(grid=(gx, gy, gz), block=(128, 1, 1), min_blocks_per_mp=3, stream=stream)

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
        row_max_out: cute.Tensor,
        inv_denom_out: cute.Tensor,
        fallback_groups: cute.Tensor,
        fallback_count: cute.Tensor,
        scale_log2: Float32,
        use_fb_queue: Int32,
        mma_qk: cute.TiledMma,
        mma_vp: cute.TiledMma,
    ):
        tid, _, _ = cute.arch.thread_idx()
        bid, kv_head_b, hb_b = cute.arch.block_idx()
        grid_x, _, _ = cute.arch.grid_dim()
        t_len = q.shape[0]
        n_hb = cute.ceil_div(self.group, 16)

        alloc = utils.SmemAllocator()
        mma_barrier = alloc.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
        tmem_address = alloc.allocate_tensor(Int32, cute.make_layout((1,)), byte_alignment=4)
        sq_raw = _alloc_sw128(alloc, q.element_type, (16, 256))
        sk_raw = _alloc_sw128(alloc, q.element_type, (64, 256))
        sv_raw = _alloc_sw128(alloc, q.element_type, (64, 256))
        sp_raw = cute.make_tensor(
            sk_raw.iterator + 4096,
            sm90_utils.make_smem_layout(q.element_type, LayoutEnum.ROW_MAJOR, (16, 64)),
        )
        sq, sk, sv, sp = swizzle_view(sq_raw), swizzle_view(sk_raw), swizzle_view(sv_raw), swizzle_view(sp_raw)
        scores = cute.make_tensor(
            cute.recast_ptr(sk_raw.iterator, dtype=Float32), cute.make_layout((16, 64), stride=(72, 1))
        )
        row_scale = alloc.allocate_tensor(Float32, cute.make_layout((16,)), byte_alignment=128)
        row_sum = alloc.allocate_tensor(Float32, cute.make_layout((16,)), byte_alignment=128)
        si = alloc.allocate_tensor(Int32, cute.make_layout((64,)), byte_alignment=128)
        sm = alloc.allocate_tensor(Int32, cute.make_layout((64,)), byte_alignment=128)
        tile_blks = alloc.allocate_tensor(Int32, cute.make_layout((16,)), byte_alignment=64)
        tile_state = alloc.allocate_tensor(Int32, cute.make_layout((2,)), byte_alignment=8)
        rescale_flag = alloc.allocate_tensor(Int32, cute.make_layout((1,)), byte_alignment=4)

        n_work_q = fallback_count[0] * Int32(4) if use_fb_queue > Int32(0) else t_len
        n_work = n_work_q * Int32(self.hkv * n_hb) if use_fb_queue > Int32(0) else t_len
        if bid < n_work:
            if tid < 32:
                with cute.arch.elect_one():
                    cute.arch.mbarrier_init(mma_barrier.iterator, 1)
                cute.arch.alloc_tmem(64, tmem_address.iterator, is_two_cta=False)
            cute.arch.mbarrier_init_fence()
            tmem_sync()
            tptr = cute.arch.retrieve_tmem_ptr(Float32, alignment=16, ptr_to_buffer_holding_addr=tmem_address.iterator)
            if tid < 32:
                cute.arch.relinquish_tmem_alloc_permit(is_two_cta=False)
            mma_phase = Int32(0)

            frag_k = mma_qk.make_fragment_A(mma_qk.get_slice(0).partition_A(sk))
            frag_q = mma_qk.make_fragment_B(mma_qk.get_slice(0).partition_B(sq))
            frag_v = mma_vp.make_fragment_A(mma_vp.get_slice(0).partition_A(layout_utils.transpose_view(sv)))
            frag_p = mma_vp.make_fragment_B(mma_vp.get_slice(0).partition_B(sp))
            t_s = cute.make_tensor(tptr, mma_qk.make_fragment_C(mma_qk.partition_shape_C((64, 16))).layout)
            t_o = cute.make_tensor(tptr + 32, mma_vp.make_fragment_C(mma_vp.partition_shape_C((256, 16))).layout)
            t_s_matrix = cute.make_tensor(t_s.iterator, t_s.layout[0])
            t_o_matrix0 = cute.make_tensor(t_o.iterator, t_o.layout[0])

            load_slice = _tmem_copy(tcgen05.Ld16x128bOp, tcgen05.Repetition.x4, t_s_matrix).get_slice(tid)
            t_s_src = load_slice.partition_S(t_s_matrix)
            coords = load_slice.partition_D(cute.make_identity_tensor((64, 16)))
            acc_s = cute.make_rmem_tensor(coords.shape, Float32)

            o_load_copy = _tmem_copy(tcgen05.Ld32x32bOp, tcgen05.Repetition.x16, t_o_matrix0)
            o_store_copy = _tmem_copy(tcgen05.St32x32bOp, tcgen05.Repetition.x16, t_o_matrix0)
            o_coords = o_load_copy.get_slice(tid).partition_D(cute.make_identity_tensor((128, 16)))
            o_reg = cute.make_rmem_tensor(o_coords.shape, Float32)
            head, lane = tid // 8, tid % 8
            lane32 = tid & 31
            lane32_mask_lt = (Uint32(1) << Uint32(lane32)) - Uint32(1)
            probability = cute.make_rmem_tensor((8,), Float32)
            skv, m_cap = k.shape[0], union_entries.shape[1]

            work_idx = bid
            while work_idx < n_work:
                q_pos = work_idx % n_work_q if use_fb_queue > Int32(0) else work_idx
                rem = work_idx // n_work_q if use_fb_queue > Int32(0) else Int32(0)
                kv_head = rem % Int32(self.hkv) if use_fb_queue > Int32(0) else kv_head_b
                hb = rem // Int32(self.hkv) if use_fb_queue > Int32(0) else hb_b
                hbase = hb * 16
                qi = (
                    (fallback_groups[q_pos >> Int32(2)] << Int32(2)) + (q_pos & Int32(3))
                    if use_fb_queue > Int32(0)
                    else work_idx
                )
                if qi < t_len:
                    o_reg.fill(0.0)
                    for chunk in cutlass.range_constexpr(2):
                        t_o_m = cute.make_tensor(t_o[None, chunk, 0].iterator, t_o.layout[0])
                        cute.copy(o_store_copy, o_reg, o_store_copy.get_slice(tid).partition_D(t_o_m))
                    cute.arch.fence_view_async_tmem_op("store")
                    tmem_sync()

                    running_max, denominator = Float32(-float("inf")), Float32(0.0)
                    lo_q, hi_q = lo[qi], hi[qi]
                    load_query_native(q, sq_raw, qi, kv_head, hbase, tid, self.group, self.hq)
                    cute.arch.cp_async_commit_group()

                    g_idx = qi >> Int32(2)
                    p_bit = Int32(1) << (qi & Int32(3))
                    m_union = group_counts[g_idx]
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
                            if tid < 64:
                                b_slot = tid >> 2
                                tok_v, mask_v = Int32(0), Int32(0)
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
                                si[tid] = tok_v
                                sm[tid] = mask_v
                            cute.arch.sync_threads()

                            qk_step = _make_mma(q.element_type, (64, 16, 16), OperandMajorMode.K, OperandMajorMode.K)
                            vp_step = _make_mma(q.element_type, (128, 16, 16), OperandMajorMode.MN, OperandMajorMode.K)
                            load_step = _tmem_copy(tcgen05.Ld16x128bOp, tcgen05.Repetition.x4, t_s_matrix)
                            o_load_step = _tmem_copy(tcgen05.Ld32x32bOp, tcgen05.Repetition.x16, t_o_matrix0)
                            o_store_step = _tmem_copy(tcgen05.St32x32bOp, tcgen05.Repetition.x16, t_o_matrix0)
                            load_kv_async(k, v, sk_raw, sv_raw, si, sm, kv_head, tid, self.hkv)
                            cute.arch.cp_async_wait_group(0)
                            cute.arch.sync_threads()
                            cute.arch.fence_view_async_shared()
                            if tid < 32:
                                qk_step.set(tcgen05.Field.ACCUMULATE, False)
                                for kk in cutlass.range_constexpr(cute.size(frag_k, mode=[2])):
                                    cute.gemm(qk_step, t_s, frag_k[None, None, kk], frag_q[None, None, kk], t_s)
                                    qk_step.set(tcgen05.Field.ACCUMULATE, True)
                                with cute.arch.elect_one():
                                    tcgen05.commit(mma_barrier.iterator)
                            cute.arch.mbarrier_wait(mma_barrier.iterator, mma_phase)
                            tmem_after_sync()
                            mma_phase ^= 1
                            cute.copy(load_step, t_s_src, acc_s)
                            cute.arch.fence_view_async_tmem_op("load")
                            for i in cutlass.range_constexpr(cute.size(acc_s)):
                                row, h = coords[i]
                                scores[h, row] = acc_s[i]
                            if tid == 0:
                                rescale_flag[0] = Int32(0)
                            tmem_sync()

                            tile_max = Float32(-float("inf"))
                            for item in cutlass.range_constexpr(8):
                                row = lane + item * 8
                                val = Float32(-float("inf"))
                                if sm[row] != 0 and hbase + head < self.group:
                                    val = scores[head, row] * scale_log2
                                probability[item] = val
                                tile_max = cute.arch.fmax(tile_max, val)
                            for delta_b in cutlass.range_constexpr(3):
                                tile_max = cute.arch.fmax(tile_max, cute.arch.shuffle_sync_bfly(tile_max, 1 << delta_b))
                            next_max = cute.arch.fmax(running_max, tile_max)
                            alpha = (
                                cute.math.exp2(running_max - next_max) if next_max != -float("inf") else Float32(1.0)
                            )
                            total = Float32(0.0)
                            for item in cutlass.range_constexpr(8):
                                prob = (
                                    cute.math.exp2(probability[item] - next_max)
                                    if probability[item] != -float("inf")
                                    else Float32(0.0)
                                )
                                sp[head, lane + item * 8] = prob.to(q.element_type)
                                total += prob
                            for delta_b in cutlass.range_constexpr(3):
                                total += cute.arch.shuffle_sync_bfly(total, 1 << delta_b)
                            denominator = denominator * alpha + total
                            running_max = next_max
                            if lane == 0:
                                row_scale[head] = alpha
                                if alpha != Float32(1.0):
                                    rescale_flag[0] = Int32(1)
                            tmem_sync()
                            if rescale_flag[0] != 0:
                                _rescale_tmem_o(t_o, o_load_step, o_store_step, o_coords, o_reg, row_scale, tid)

                            cute.arch.fence_view_async_shared()
                            if tid < 32:
                                vp_step.set(tcgen05.Field.ACCUMULATE, True)
                                for kk in cutlass.range_constexpr(cute.size(frag_v, mode=[2])):
                                    cute.gemm(vp_step, t_o, frag_v[None, None, kk], frag_p[None, None, kk], t_o)
                                with cute.arch.elect_one():
                                    tcgen05.commit(mma_barrier.iterator)
                            cute.arch.mbarrier_wait(mma_barrier.iterator, mma_phase)
                            tmem_after_sync()
                            mma_phase ^= 1
                        cute.arch.sync_threads()

                    cute.arch.cp_async_wait_group(0)
                    if lane == 0:
                        row_sum[head] = denominator
                        if hbase + head < self.group:
                            stat_off = _off2d_i64(qi, kv_head * self.group + hbase + head, self.hq)
                            rm_store = Float32(-float("inf")) if denominator == Float32(0.0) else running_max
                            id_store = Float32(0.0) if denominator == Float32(0.0) else Float32(1.0) / denominator
                            cute.make_tensor(row_max_out.iterator + stat_off, cute.make_layout((1,)))[0] = rm_store
                            cute.make_tensor(inv_denom_out.iterator + stat_off, cute.make_layout((1,)))[0] = id_store
                    tmem_sync()

                    o_load_final = _tmem_copy(tcgen05.Ld32x32bOp, tcgen05.Repetition.x16, t_o_matrix0)
                    for chunk in cutlass.range_constexpr(2):
                        t_o_m = cute.make_tensor(t_o[None, chunk, 0].iterator, t_o.layout[0])
                        cute.copy(o_load_final, o_load_final.get_slice(tid).partition_S(t_o_m), o_reg)
                        cute.arch.fence_view_async_tmem_op("load")
                        for i in cutlass.range_constexpr(cute.size(o_coords)):
                            d, h = o_coords[i]
                            if hbase + h < self.group:
                                rs_v = row_sum[h]
                                result = Float32(0.0) if rs_v == Float32(0.0) else o_reg[i] / rs_v
                                out_off = _off3d_i64(qi, kv_head * self.group + hbase + h, chunk * 128 + d, self.hq)
                                cute.make_tensor(out.iterator + out_off, cute.make_layout((1,)))[0] = result.to(
                                    out.element_type
                                )
                    tmem_sync()
                work_idx = work_idx + grid_x if use_fb_queue > Int32(0) else n_work
            if tid < 32:
                cute.arch.dealloc_tmem(tptr, 64, is_two_cta=False)


class MilesBlockForwardPack4SM100:
    """Blackwell packingQ=4 swapAB forward using native N=4*G_tile tcgen05 MMA (N=48 for GROUP=12)."""

    def __init__(self, hq: int, hkv: int):
        self.hq = hq
        self.hkv = hkv
        self.group = hq // hkv
        self.g_tile = min(12, self.group)
        self.n_q_groups = (4 * self.g_tile + 15) // 16
        self.n_q = self.n_q_groups * 16
        self.active_h = 4 * self.g_tile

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
        row_max_out: cute.Tensor,
        inv_denom_out: cute.Tensor,
        scale_log2: Float32,
        pack_thresh: Int32,
        stream: cuda.CUstream,
    ):
        mma_qk = _make_mma(q.element_type, (64, self.n_q, 16), OperandMajorMode.K, OperandMajorMode.K)
        mma_vp = _make_mma(q.element_type, (128, self.n_q, 16), OperandMajorMode.MN, OperandMajorMode.K)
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
            row_max_out,
            inv_denom_out,
            scale_log2,
            pack_thresh,
            mma_qk,
            mma_vp,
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
        row_max_out: cute.Tensor,
        inv_denom_out: cute.Tensor,
        scale_log2: Float32,
        pack_thresh: Int32,
        mma_qk: cute.TiledMma,
        mma_vp: cute.TiledMma,
    ):
        tid, _, _ = cute.arch.thread_idx()
        g, kv_head, hb = cute.arch.block_idx()

        m_union = group_counts[g]
        hbase, q_base, t_len, skv = hb * self.g_tile, g * 4, q.shape[0], k.shape[0]

        alloc = utils.SmemAllocator()
        mma_barrier = alloc.allocate_tensor(cutlass.Int64, cute.make_layout((1,)), byte_alignment=8)
        tmem_address = alloc.allocate_tensor(Int32, cute.make_layout((1,)), byte_alignment=4)
        sq_raw = _alloc_sw128(alloc, q.element_type, (self.n_q, 256))
        sk_raw = _alloc_sw128(alloc, q.element_type, (64, 256))
        sv_raw = _alloc_sw128(alloc, q.element_type, (64, 256))
        sp_off = 10240 if cutlass.const_expr(self.n_q > 48) else 8192
        sp_raw = cute.make_tensor(
            sk_raw.iterator + sp_off,
            sm90_utils.make_smem_layout(q.element_type, LayoutEnum.ROW_MAJOR, (self.n_q, 64)),
        )
        sq, sk, sv, sp = swizzle_view(sq_raw), swizzle_view(sk_raw), swizzle_view(sv_raw), swizzle_view(sp_raw)
        scores = cute.make_tensor(
            cute.recast_ptr(sk_raw.iterator, dtype=Float32), cute.make_layout((self.n_q, 64), stride=(72, 1))
        )
        row_scale = alloc.allocate_tensor(Float32, cute.make_layout((self.n_q,)), byte_alignment=128)
        row_sum = alloc.allocate_tensor(Float32, cute.make_layout((self.n_q,)), byte_alignment=128)
        si = alloc.allocate_tensor(Int32, cute.make_layout((64,)), byte_alignment=128)
        sm_bits = alloc.allocate_tensor(Int32, cute.make_layout((64,)), byte_alignment=128)
        any_flag = alloc.allocate_tensor(Int32, cute.make_layout((2,)), byte_alignment=8)
        lohi_smem = alloc.allocate_tensor(Int32, cute.make_layout((8,)), byte_alignment=32)
        rescale_flag = alloc.allocate_tensor(Int32, cute.make_layout((1,)), byte_alignment=4)

        if pack_thresh < 0 or m_union <= pack_thresh:
            if tid < 32:
                with cute.arch.elect_one():
                    cute.arch.mbarrier_init(mma_barrier.iterator, 1)
                cute.arch.alloc_tmem(256, tmem_address.iterator, is_two_cta=False)
            cute.arch.mbarrier_init_fence()
            tmem_sync()
            tptr = cute.arch.retrieve_tmem_ptr(Float32, alignment=16, ptr_to_buffer_holding_addr=tmem_address.iterator)
            if tid < 32:
                cute.arch.relinquish_tmem_alloc_permit(is_two_cta=False)
            mma_phase = Int32(0)

            frag_k = mma_qk.make_fragment_A(mma_qk.get_slice(0).partition_A(sk))
            frag_q = mma_qk.make_fragment_B(mma_qk.get_slice(0).partition_B(sq))
            frag_v = mma_vp.make_fragment_A(mma_vp.get_slice(0).partition_A(layout_utils.transpose_view(sv)))
            frag_p = mma_vp.make_fragment_B(mma_vp.get_slice(0).partition_B(sp))
            t_s = cute.make_tensor(tptr, mma_qk.make_fragment_C(mma_qk.partition_shape_C((64, self.n_q))).layout)
            t_o = cute.make_tensor(tptr + 64, mma_vp.make_fragment_C(mma_vp.partition_shape_C((256, self.n_q))).layout)
            t_s_matrix = cute.make_tensor(t_s.iterator, t_s.layout[0])
            t_o_matrix0 = cute.make_tensor(t_o.iterator, t_o.layout[0])

            load_slice = _tmem_copy(tcgen05.Ld16x128bOp, tcgen05.Repetition.x4, t_s_matrix).get_slice(tid)
            t_s_src = load_slice.partition_S(t_s_matrix)
            coords = load_slice.partition_D(cute.make_identity_tensor((64, self.n_q)))
            acc_s = cute.make_rmem_tensor(coords.shape, Float32)

            o_load_copy = _tmem_copy(tcgen05.Ld32x32bOp, tcgen05.Repetition.x16, t_o_matrix0)
            o_store_copy = _tmem_copy(tcgen05.St32x32bOp, tcgen05.Repetition.x16, t_o_matrix0)
            o_coords = o_load_copy.get_slice(tid).partition_D(cute.make_identity_tensor((128, self.n_q)))
            o_reg = cute.make_rmem_tensor(o_coords.shape, Float32)
            o_reg.fill(0.0)
            for chunk in cutlass.range_constexpr(2):
                t_o_m = cute.make_tensor(t_o[None, chunk, 0].iterator, t_o.layout[0])
                cute.copy(o_store_copy, o_reg, o_store_copy.get_slice(tid).partition_D(t_o_m))
            cute.arch.fence_view_async_tmem_op("store")
            tmem_sync()

            load_query_pack4(
                q, sq_raw, q_base, t_len, kv_head, hbase, tid, self.group, self.hq, self.g_tile, self.n_q_groups
            )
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

            head16, lane = tid // 8, tid % 8
            running_max = cute.make_rmem_tensor((self.n_q_groups,), Float32)
            denominator = cute.make_rmem_tensor((self.n_q_groups,), Float32)
            running_max.fill(-float("inf"))
            denominator.fill(0.0)
            vbits_f = Int32(0)
            for qg in cutlass.range_constexpr(self.n_q_groups):
                nh_i = qg * 16 + head16
                p_i, lh_i = nh_i // self.g_tile, nh_i % self.g_tile
                if nh_i < self.active_h and q_base + p_i < t_len and hbase + lh_i < self.group:
                    vbits_f = vbits_f | ((Int32(1) << p_i) << Int32(qg * 4))
            probability = cute.make_rmem_tensor((8,), Float32)

            next_tok, next_mbits = read_union_metadata_pack4(
                union_entries, blk_first, blk_last, lohi_smem, g, Int32(0), tid, skv, m_union
            )
            for tile in cutlass.range(cute.ceil_div(m_union, 16), unroll=1):
                has_work = publish_metadata(next_tok, next_mbits, si, sm_bits, any_flag, tid)
                next_tok, next_mbits = read_union_metadata_pack4(
                    union_entries, blk_first, blk_last, lohi_smem, g, tile + 1, tid, skv, m_union
                )
                if has_work:
                    qk_step = _make_mma(q.element_type, (64, self.n_q, 16), OperandMajorMode.K, OperandMajorMode.K)
                    vp_step = _make_mma(q.element_type, (128, self.n_q, 16), OperandMajorMode.MN, OperandMajorMode.K)
                    load_step = _tmem_copy(tcgen05.Ld16x128bOp, tcgen05.Repetition.x4, t_s_matrix)
                    o_load_step = _tmem_copy(tcgen05.Ld32x32bOp, tcgen05.Repetition.x16, t_o_matrix0)
                    o_store_step = _tmem_copy(tcgen05.St32x32bOp, tcgen05.Repetition.x16, t_o_matrix0)
                    load_kv_async(k, v, sk_raw, sv_raw, si, sm_bits, kv_head, tid, self.hkv)
                    cute.arch.cp_async_wait_group(0)
                    cute.arch.sync_threads()
                    cute.arch.fence_view_async_shared()

                    if tid < 32:
                        qk_step.set(tcgen05.Field.ACCUMULATE, False)
                        for kk in cutlass.range_constexpr(cute.size(frag_k, mode=[2])):
                            cute.gemm(qk_step, t_s, frag_k[None, None, kk], frag_q[None, None, kk], t_s)
                            qk_step.set(tcgen05.Field.ACCUMULATE, True)
                        with cute.arch.elect_one():
                            tcgen05.commit(mma_barrier.iterator)
                    cute.arch.mbarrier_wait(mma_barrier.iterator, mma_phase)
                    tmem_after_sync()
                    mma_phase ^= 1
                    cute.copy(load_step, t_s_src, acc_s)
                    cute.arch.fence_view_async_tmem_op("load")
                    for i in cutlass.range_constexpr(cute.size(acc_s)):
                        row_s, nh_s = coords[i]
                        scores[nh_s, row_s] = acc_s[i]
                    if tid == 0:
                        rescale_flag[0] = Int32(0)
                    tmem_sync()

                    mb_reg = cute.make_rmem_tensor((8,), Int32)
                    for item in cutlass.range_constexpr(8):
                        mb_reg[item] = sm_bits[lane + item * 8]

                    for qg in cutlass.range_constexpr(self.n_q_groups):
                        nh = qg * 16 + head16
                        vbit = (vbits_f >> Int32(qg * 4)) & Int32(0xF)
                        tile_max = Float32(-float("inf"))
                        for item in cutlass.range_constexpr(8):
                            row = lane + item * 8
                            val = (
                                scores[nh, row] * scale_log2
                                if (mb_reg[item] & vbit) != 0
                                else Float32(-float("inf"))
                            )
                            probability[item] = val
                            tile_max = cute.arch.fmax(tile_max, val)
                        for delta_b in cutlass.range_constexpr(3):
                            tile_max = cute.arch.fmax(tile_max, cute.arch.shuffle_sync_bfly(tile_max, 1 << delta_b))
                        rm_cur = running_max[qg]
                        next_max = cute.arch.fmax(rm_cur, tile_max)
                        alpha = cute.math.exp2(rm_cur - next_max) if next_max != -float("inf") else Float32(1.0)
                        total = Float32(0.0)
                        for item in cutlass.range_constexpr(8):
                            prob = (
                                cute.math.exp2(probability[item] - next_max)
                                if probability[item] != -float("inf")
                                else Float32(0.0)
                            )
                            sp[nh, lane + item * 8] = prob.to(q.element_type)
                            total += prob
                        for delta_b in cutlass.range_constexpr(3):
                            total += cute.arch.shuffle_sync_bfly(total, 1 << delta_b)
                        denominator[qg] = denominator[qg] * alpha + total
                        running_max[qg] = next_max
                        if lane == 0:
                            row_scale[nh] = alpha
                            if alpha != Float32(1.0):
                                rescale_flag[0] = Int32(1)

                    tmem_sync()
                    if rescale_flag[0] != 0:
                        _rescale_tmem_o(t_o, o_load_step, o_store_step, o_coords, o_reg, row_scale, tid)

                    cute.arch.fence_view_async_shared()
                    if tid < 32:
                        vp_step.set(tcgen05.Field.ACCUMULATE, True)
                        for kk in cutlass.range_constexpr(cute.size(frag_v, mode=[2])):
                            cute.gemm(vp_step, t_o, frag_v[None, None, kk], frag_p[None, None, kk], t_o)
                        with cute.arch.elect_one():
                            tcgen05.commit(mma_barrier.iterator)
                    cute.arch.mbarrier_wait(mma_barrier.iterator, mma_phase)
                    tmem_after_sync()
                    mma_phase ^= 1
                else:
                    tmem_sync()

            cute.arch.cp_async_wait_group(0)
            if lane == 0:
                for qg in cutlass.range_constexpr(self.n_q_groups):
                    nh = qg * 16 + head16
                    denom_v = denominator[qg]
                    row_sum[nh] = denom_v
                    p, lh = nh // self.g_tile, nh % self.g_tile
                    qi_out = q_base + p
                    if nh < self.active_h and qi_out < t_len and hbase + lh < self.group:
                        stat_off = _off2d_i64(qi_out, kv_head * self.group + hbase + lh, self.hq)
                        rm_store = Float32(-float("inf")) if denom_v == Float32(0.0) else running_max[qg]
                        id_store = Float32(0.0) if denom_v == Float32(0.0) else Float32(1.0) / denom_v
                        cute.make_tensor(row_max_out.iterator + stat_off, cute.make_layout((1,)))[0] = rm_store
                        cute.make_tensor(inv_denom_out.iterator + stat_off, cute.make_layout((1,)))[0] = id_store
            tmem_sync()

            o_load_final = _tmem_copy(tcgen05.Ld32x32bOp, tcgen05.Repetition.x16, t_o_matrix0)
            for chunk in cutlass.range_constexpr(2):
                t_o_m = cute.make_tensor(t_o[None, chunk, 0].iterator, t_o.layout[0])
                cute.copy(o_load_final, o_load_final.get_slice(tid).partition_S(t_o_m), o_reg)
                cute.arch.fence_view_async_tmem_op("load")
                for i in cutlass.range_constexpr(cute.size(o_coords)):
                    d_o, nh_o = o_coords[i]
                    p_o, lh_o = nh_o // self.g_tile, nh_o % self.g_tile
                    qi_o = q_base + p_o
                    if nh_o < self.active_h and qi_o < t_len and hbase + lh_o < self.group:
                        rs_v = row_sum[nh_o]
                        result = Float32(0.0) if rs_v == Float32(0.0) else o_reg[i] / rs_v
                        out_off = _off3d_i64(qi_o, kv_head * self.group + hbase + lh_o, chunk * 128 + d_o, self.hq)
                        cute.make_tensor(out.iterator + out_off, cute.make_layout((1,)))[0] = result.to(
                            out.element_type
                        )
            tmem_sync()
            if tid < 32:
                cute.arch.dealloc_tmem(tptr, 256, is_two_cta=False)


class MilesBlockBackwardPack4SM100:
    """Blackwell 256-thread FA-4 warp-specialized packingQ=4 single-pass 5-GEMM backward."""

    def __init__(self, hq: int, hkv: int):
        self.hq = hq
        self.hkv = hkv
        self.group = hq // hkv
        self.g_tile = min(12, self.group)
        self.n_q_groups = (4 * self.g_tile + 15) // 16
        self.n_q = self.n_q_groups * 16
        self.active_h = 4 * self.g_tile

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
        qk = _make_mma(q.element_type, (64, self.n_q, 16), OperandMajorMode.K, OperandMajorMode.K)
        dqm = _make_mma(q.element_type, (128, self.n_q, 16), OperandMajorMode.MN, OperandMajorMode.K)
        dkm = _make_mma(q.element_type, (64, 64, 16), OperandMajorMode.MN, OperandMajorMode.MN)
        n_hb = cute.ceil_div(self.group, self.g_tile)
        self.kernel_ws256(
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
            qk,
            dqm,
            dkm,
        ).launch(grid=(union_entries.shape[0], self.hkv, n_hb), block=(256, 1, 1), min_blocks_per_mp=1, stream=stream)

    @cute.kernel
    def kernel_ws256(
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
        mma_qk: cute.TiledMma,
        mma_dq: cute.TiledMma,
        mma_dkv: cute.TiledMma,
    ):
        """256-thread (8-warp) FA-4 warp-specialized 2-stage K/V + 2-buffer TMEM dK/dV backward.

        WG0 (tid 0..127): QK + dP MMA, P/dS recompute, dQ MMA, and dK/dV chunk MMA into [256..512).
        WG1 (tid 128..255): 2-stage K/V cp.async prefetch overlapped behind chunks 0..3 REDG.F32x4.
        """
        tid, _, _ = cute.arch.thread_idx()
        g, kv_head, hb = cute.arch.block_idx()

        m_union = group_counts[g]
        hbase, q_base, t_len, skv = hb * self.g_tile, g * 4, q.shape[0], k.shape[0]

        alloc = utils.SmemAllocator()
        sqr = _alloc_sw128(alloc, q.element_type, (self.n_q, 256))
        sdr = _alloc_sw128(alloc, q.element_type, (self.n_q, 256))
        spr = _alloc_sw128(alloc, q.element_type, (self.n_q, 64))
        ssr = _alloc_sw128(alloc, q.element_type, (self.n_q, 64))
        skr0 = _alloc_sw128(alloc, q.element_type, (64, 256))
        svr0 = _alloc_sw128(alloc, q.element_type, (64, 256))
        skr1 = _alloc_sw128(alloc, q.element_type, (64, 256))
        svr1 = _alloc_sw128(alloc, q.element_type, (64, 256))
        gradk = alloc.allocate_tensor(Float32, cute.make_layout((64, 64), stride=(68, 1)), byte_alignment=128)
        gradv = alloc.allocate_tensor(Float32, cute.make_layout((64, 64), stride=(68, 1)), byte_alignment=128)
        sq, sd, sp, ss = swizzle_view(sqr), swizzle_view(sdr), swizzle_view(spr), swizzle_view(ssr)
        sk0, sv0, sk1, sv1 = swizzle_view(skr0), swizzle_view(svr0), swizzle_view(skr1), swizzle_view(svr1)
        si0 = alloc.allocate_tensor(Int32, cute.make_layout((64,)), byte_alignment=128)
        sm0 = alloc.allocate_tensor(Int32, cute.make_layout((64,)), byte_alignment=128)
        si1 = alloc.allocate_tensor(Int32, cute.make_layout((64,)), byte_alignment=128)
        sm1 = alloc.allocate_tensor(Int32, cute.make_layout((64,)), byte_alignment=128)
        delta_smem = alloc.allocate_tensor(Float32, cute.make_layout((self.n_q,)), byte_alignment=128)
        lohi_smem = alloc.allocate_tensor(Int32, cute.make_layout((8,)), byte_alignment=32)
        # mbarriers: 0=mma_qk(1), 1..2=kv_ready(128), 3..4=kv_free(1),
        #            5..6=dkv_ready(1), 7..8=dkv_free(128), 9=sp_free(1)
        mbars = alloc.allocate_tensor(cutlass.Int64, cute.make_layout((10,)), byte_alignment=8)
        address = alloc.allocate_tensor(Int32, cute.make_layout((1,)), byte_alignment=4)

        if tid < 32:
            with cute.arch.elect_one():
                for idx_m, cnt_m in (
                    (0, 1),
                    (1, 128),
                    (2, 128),
                    (3, 1),
                    (4, 1),
                    (5, 1),
                    (6, 1),
                    (7, 128),
                    (8, 128),
                    (9, 1),
                ):
                    cute.arch.mbarrier_init(mbars.iterator + idx_m, cnt_m)
            cute.arch.alloc_tmem(512, address.iterator, is_two_cta=False)
        if tid < 4:
            qi_lh = q_base + tid
            if qi_lh < t_len:
                lohi_smem[tid * 2] = lo[qi_lh]
                lohi_smem[tid * 2 + 1] = hi[qi_lh]
            else:
                lohi_smem[tid * 2] = Int32(1)
                lohi_smem[tid * 2 + 1] = Int32(0)
        cute.arch.mbarrier_init_fence()
        tmem_sync()
        tptr = cute.arch.retrieve_tmem_ptr(Float32, alignment=16, ptr_to_buffer_holding_addr=address.iterator)
        if tid < 32:
            cute.arch.relinquish_tmem_alloc_permit(is_two_cta=False)

        fs_l = mma_qk.make_fragment_C(mma_qk.partition_shape_C((64, self.n_q))).layout
        fdq_l = mma_dq.make_fragment_C(mma_dq.partition_shape_C((128, self.n_q))).layout
        fg_l = mma_dkv.make_fragment_C(mma_dkv.partition_shape_C((64, 64))).layout
        ts, tdp = cute.make_tensor(tptr, fs_l), cute.make_tensor(tptr + self.n_q, fs_l)
        tdq0, tdq1 = cute.make_tensor(tptr + 128, fdq_l), cute.make_tensor(tptr + 128 + self.n_q, fdq_l)
        tgk0, tgv0 = cute.make_tensor(tptr + 256, fg_l), cute.make_tensor(tptr + 320, fg_l)
        tgk1, tgv1 = cute.make_tensor(tptr + 384, fg_l), cute.make_tensor(tptr + 448, fg_l)

        ms, mdp = cute.make_tensor(ts.iterator, ts.layout[0]), cute.make_tensor(tdp.iterator, tdp.layout[0])
        mdq0, mdq1 = cute.make_tensor(tdq0.iterator, tdq0.layout[0]), cute.make_tensor(tdq1.iterator, tdq1.layout[0])
        mgk0, mgv0 = cute.make_tensor(tgk0.iterator, tgk0.layout[0]), cute.make_tensor(tgv0.iterator, tgv0.layout[0])
        mgk1, mgv1 = cute.make_tensor(tgk1.iterator, tgk1.layout[0]), cute.make_tensor(tgv1.iterator, tgv1.layout[0])

        n_tiles = cute.ceil_div(m_union, 16)

        # Parallel prologue: WG0 loads Q/dO & zeroes tdq, while WG1 computes fused delta.
        if tid < 128:
            load_query_pack4(
                q, sqr, q_base, t_len, kv_head, hbase, tid, self.group, self.hq, self.g_tile, self.n_q_groups
            )
            load_query_pack4(
                do, sdr, q_base, t_len, kv_head, hbase, tid, self.group, self.hq, self.g_tile, self.n_q_groups
            )
            cute.arch.cp_async_commit_group()
            cdq_i = _tmem_copy(tcgen05.Ld32x32bOp, tcgen05.Repetition.x16, mdq0).get_slice(tid).partition_D(
                cute.make_identity_tensor((128, self.n_q))
            )
            z_dq = cute.make_rmem_tensor(cdq_i.shape, Float32)
            z_dq.fill(0.0)
            for mdq in (mdq0, mdq1):
                sdq_i = _tmem_copy(tcgen05.St32x32bOp, tcgen05.Repetition.x16, mdq)
                cute.copy(sdq_i, z_dq, sdq_i.get_slice(tid).partition_D(mdq))
            cute.arch.fence_view_async_tmem_op("store")
            cute.arch.cp_async_wait_group(0)
        else:
            ltid = tid - 128
            head16, lane = ltid // 8, ltid % 8
            vec_ld = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), o.element_type, num_bits_per_copy=128)
            o_vec = cute.make_rmem_tensor((8,), o.element_type)
            do_vec = cute.make_rmem_tensor((8,), do.element_type)
            for qg in cutlass.range_constexpr(self.n_q_groups):
                nh = qg * 16 + head16
                p_d, lh_d = nh // self.g_tile, nh % self.g_tile
                qi_d = q_base + p_d
                d_acc = Float32(0.0)
                if nh < self.active_h and qi_d < t_len and hbase + lh_d < self.group:
                    hq_d = kv_head * self.group + hbase + lh_d
                    for item in cutlass.range_constexpr(4):
                        off_od = _off3d_i64(qi_d, hq_d, (item * 8 + lane) * 8, self.hq)
                        cute.copy(vec_ld, cute.make_tensor((o.iterator + off_od).align(16), cute.make_layout((8,))), o_vec)
                        cute.copy(
                            vec_ld, cute.make_tensor((do.iterator + off_od).align(16), cute.make_layout((8,))), do_vec
                        )
                        for j in cutlass.range_constexpr(8):
                            d_acc += o_vec[j].to(Float32) * do_vec[j].to(Float32)
                for bit in cutlass.range_constexpr(3):
                    d_acc += cute.arch.shuffle_sync_bfly(d_acc, 1 << bit)
                if lane == 0:
                    delta_smem[nh] = d_acc

        tmem_sync()
        cute.arch.fence_view_async_shared()

        if n_tiles > 0:
            if tid < 128:
                # ==================== WARPGROUP 0: COMPUTE + MMA ====================
                cs = _tmem_copy(tcgen05.Ld16x128bOp, tcgen05.Repetition.x4, ms).get_slice(tid).partition_D(
                    cute.make_identity_tensor((64, self.n_q))
                )
                row_lo = (tid >> 5) * 16 + ((tid & 31) >> 2)
                row_hi = row_lo + 8
                n_uh = self.n_q // 4
                saved_max = cute.make_rmem_tensor((n_uh,), Float32)
                saved_inv_denom = cute.make_rmem_tensor((n_uh,), Float32)
                saved_delta = cute.make_rmem_tensor((n_uh,), Float32)
                h_lane = tid & 3
                for ku in cutlass.range_constexpr(n_uh):
                    nh_u = ku * 4 + h_lane
                    p_u, lh_u = nh_u // self.g_tile, nh_u % self.g_tile
                    qi_u = q_base + p_u
                    if nh_u < self.active_h and qi_u < t_len and hbase + lh_u < self.group:
                        stat_off = _off2d_i64(qi_u, kv_head * self.group + hbase + lh_u, self.hq)
                        saved_max[ku] = cute.make_tensor(row_max_in.iterator + stat_off, cute.make_layout((1,)))[0]
                        saved_inv_denom[ku] = cute.make_tensor(
                            inv_denom_in.iterator + stat_off, cute.make_layout((1,))
                        )[0]
                        saved_delta[ku] = delta_smem[nh_u]
                    else:
                        saved_max[ku], saved_inv_denom[ku], saved_delta[ku] = Float32(0.0), Float32(0.0), Float32(0.0)

                ph_qk, ph_kv0, ph_kv1 = Int32(0), Int32(0), Int32(0)
                ph_df0, ph_df1, ph_sp, dkv_step = Int32(0), Int32(0), Int32(0), Int32(0)

                for tile in cutlass.range(n_tiles, unroll=1):
                    is_s0 = (tile & Int32(1)) == Int32(0)
                    if is_s0:
                        cute.arch.mbarrier_wait(mbars.iterator + 1, ph_kv0)
                        ph_kv0 ^= 1
                    else:
                        cute.arch.mbarrier_wait(mbars.iterator + 2, ph_kv1)
                        ph_kv1 ^= 1
                    cute.arch.fence_view_async_shared()

                    qk = _make_mma(q.element_type, (64, self.n_q, 16), OperandMajorMode.K, OperandMajorMode.K)
                    fq = qk.make_fragment_B(qk.get_slice(0).partition_B(sq))
                    fo = qk.make_fragment_B(qk.get_slice(0).partition_B(sd))
                    if is_s0:
                        _issue_qk_dp_mma(qk, sk0, sv0, fq, fo, ts, tdp, mbars.iterator + 0, tid)
                    else:
                        _issue_qk_dp_mma(qk, sk1, sv1, fq, fo, ts, tdp, mbars.iterator + 0, tid)

                    if tile > 0:
                        cute.arch.mbarrier_wait(mbars.iterator + 9, ph_sp)
                        ph_sp ^= 1
                    cute.arch.mbarrier_wait(mbars.iterator + 0, ph_qk)
                    tmem_after_sync()
                    ph_qk ^= 1

                    ls = _tmem_copy(tcgen05.Ld16x128bOp, tcgen05.Repetition.x4, ms)
                    lp = _tmem_copy(tcgen05.Ld16x128bOp, tcgen05.Repetition.x4, mdp)
                    ap = cute.make_rmem_tensor(cs.shape, Float32)
                    adp = cute.make_rmem_tensor(cs.shape, Float32)
                    cute.copy(ls, ls.get_slice(tid).partition_S(ms), ap)
                    cute.copy(lp, lp.get_slice(tid).partition_S(mdp), adp)
                    cute.arch.fence_view_async_tmem_op("load")
                    mb_lo = sm0[row_lo] if is_s0 else sm1[row_lo]
                    mb_hi = sm0[row_hi] if is_s0 else sm1[row_hi]
                    for i in cutlass.range_constexpr(cute.size(cs)):
                        row_ps, nh_ps = cs[i]
                        mb_cur = mb_lo if row_ps == row_lo else mb_hi
                        ku, p_ps, lh_ps = nh_ps >> 2, nh_ps // self.g_tile, nh_ps % self.g_tile
                        prob, ds = Float32(0.0), Float32(0.0)
                        if (
                            ((mb_cur & (Int32(1) << p_ps)) != 0)
                            and nh_ps < self.active_h
                            and q_base + p_ps < t_len
                            and hbase + lh_ps < self.group
                        ):
                            prob = cute.math.exp2(ap[i] * scale_log2 - saved_max[ku]) * saved_inv_denom[ku]
                            ds = prob * (adp[i] - saved_delta[ku]) * scale
                        sp[nh_ps, row_ps] = prob.to(q.element_type)
                        ss[nh_ps, row_ps] = ds.to(q.element_type)
                    tmem_before_sync()
                    cute.arch.barrier(barrier_id=1, number_of_threads=128)
                    tmem_after_sync()
                    cute.arch.fence_view_async_shared()

                    dqm = _make_mma(q.element_type, (128, self.n_q, 16), OperandMajorMode.MN, OperandMajorMode.K)
                    fds_dq = dqm.make_fragment_B(dqm.get_slice(0).partition_B(ss))
                    if is_s0:
                        _issue_dq_mma(dqm, sk0, fds_dq, tdq0, tdq1, mbars.iterator + 3, tid)
                    else:
                        _issue_dq_mma(dqm, sk1, fds_dq, tdq0, tdq1, mbars.iterator + 4, tid)

                    dkm = _make_mma(q.element_type, (64, 64, 16), OperandMajorMode.MN, OperandMajorMode.MN)
                    sq_t, sd_t = layout_utils.transpose_view(sq), layout_utils.transpose_view(sd)
                    fds_k = dkm.make_fragment_A(dkm.get_slice(0).partition_A(layout_utils.transpose_view(ss)))
                    fp_v = dkm.make_fragment_A(dkm.get_slice(0).partition_A(layout_utils.transpose_view(sp)))
                    for chunk in cutlass.range_constexpr(4):
                        is_b0 = (chunk & 1) == 0
                        if dkv_step >= 2:
                            if cutlass.const_expr(is_b0):
                                cute.arch.mbarrier_wait(mbars.iterator + 7, ph_df0)
                                ph_df0 ^= 1
                            else:
                                cute.arch.mbarrier_wait(mbars.iterator + 8, ph_df1)
                                ph_df1 ^= 1
                            tmem_after_sync()
                        if tid < 32:
                            fqn = dkm.make_fragment_B(
                                dkm.get_slice(0).partition_B(cute.local_tile(sq_t, (64, self.n_q), (chunk, 0)))
                            )
                            fdon = dkm.make_fragment_B(
                                dkm.get_slice(0).partition_B(cute.local_tile(sd_t, (64, self.n_q), (chunk, 0)))
                            )
                            tgk_c = tgk0 if cutlass.const_expr(is_b0) else tgk1
                            tgv_c = tgv0 if cutlass.const_expr(is_b0) else tgv1
                            dkm.set(tcgen05.Field.ACCUMULATE, False)
                            for kk in cutlass.range_constexpr(cute.size(fds_k, mode=[2])):
                                cute.gemm(dkm, tgk_c, fds_k[None, None, kk], fqn[None, None, kk], tgk_c)
                                cute.gemm(dkm, tgv_c, fp_v[None, None, kk], fdon[None, None, kk], tgv_c)
                                dkm.set(tcgen05.Field.ACCUMULATE, True)
                            with cute.arch.elect_one():
                                tcgen05.commit(mbars.iterator + (5 if cutlass.const_expr(is_b0) else 6))
                                if cutlass.const_expr(chunk == 3):
                                    tcgen05.commit(mbars.iterator + 9)
                        dkv_step += Int32(1)
            else:
                # ==================== WARPGROUP 1: DMA K/V + DRAIN dK/dV ====================
                ltid = tid - 128
                d_atom, r_atom_base = (ltid & 15) * 4, ltid >> 4
                cg = _tmem_copy(tcgen05.Ld16x128bOp, tcgen05.Repetition.x4, mgk0).get_slice(ltid).partition_D(
                    cute.make_identity_tensor((64, 64))
                )

                _prefetch_kv_stage(
                    union_entries,
                    blk_first,
                    blk_last,
                    lohi_smem,
                    g,
                    Int32(0),
                    ltid,
                    skv,
                    m_union,
                    si0,
                    sm0,
                    k,
                    v,
                    skr0,
                    svr0,
                    kv_head,
                    self.hkv,
                )
                cute.arch.cp_async_wait_group(0)
                cute.arch.mbarrier_arrive(mbars.iterator + 1)

                if n_tiles > 1:
                    _prefetch_kv_stage(
                        union_entries,
                        blk_first,
                        blk_last,
                        lohi_smem,
                        g,
                        Int32(1),
                        ltid,
                        skv,
                        m_union,
                        si1,
                        sm1,
                        k,
                        v,
                        skr1,
                        svr1,
                        kv_head,
                        self.hkv,
                    )
                    cute.arch.cp_async_wait_group(0)
                    cute.arch.mbarrier_arrive(mbars.iterator + 2)

                ph_kf0, ph_kf1, ph_dr0, ph_dr1 = Int32(0), Int32(0), Int32(0), Int32(0)

                for tile in cutlass.range(n_tiles, unroll=1):
                    is_s0 = (tile & Int32(1)) == Int32(0)
                    ok_arr = cute.make_rmem_tensor((8,), Int32)
                    tok_arr = cute.make_rmem_tensor((8,), Int32)
                    for item in cutlass.range_constexpr(8):
                        rr = item * 8 + r_atom_base
                        ok_arr[item] = sm0[rr] if is_s0 else sm1[rr]
                        tok_arr[item] = si0[rr] if is_s0 else si1[rr]
                    cute.arch.barrier(barrier_id=2, number_of_threads=128)

                    # Wait for WG0 dQ MMA to free `tile`'s K/V stage, then overlap tile+2 cp.async behind REDG.
                    if is_s0:
                        cute.arch.mbarrier_wait(mbars.iterator + 3, ph_kf0)
                        ph_kf0 ^= 1
                    else:
                        cute.arch.mbarrier_wait(mbars.iterator + 4, ph_kf1)
                        ph_kf1 ^= 1

                    if tile + 2 < n_tiles:
                        if is_s0:
                            _prefetch_kv_stage(
                                union_entries,
                                blk_first,
                                blk_last,
                                lohi_smem,
                                g,
                                tile + 2,
                                ltid,
                                skv,
                                m_union,
                                si0,
                                sm0,
                                k,
                                v,
                                skr0,
                                svr0,
                                kv_head,
                                self.hkv,
                            )
                        else:
                            _prefetch_kv_stage(
                                union_entries,
                                blk_first,
                                blk_last,
                                lohi_smem,
                                g,
                                tile + 2,
                                ltid,
                                skv,
                                m_union,
                                si1,
                                sm1,
                                k,
                                v,
                                skr1,
                                svr1,
                                kv_head,
                                self.hkv,
                            )

                    for chunk in cutlass.range_constexpr(4):
                        is_b0 = (chunk & 1) == 0
                        if cutlass.const_expr(is_b0):
                            cute.arch.mbarrier_wait(mbars.iterator + 5, ph_dr0)
                            tmem_after_sync()
                            ph_dr0 ^= 1
                            ak, av = _load_dkv_tmem(mgk0, mgv0, cg, ltid, mbars.iterator + 7)
                        else:
                            cute.arch.mbarrier_wait(mbars.iterator + 6, ph_dr1)
                            tmem_after_sync()
                            ph_dr1 ^= 1
                            ak, av = _load_dkv_tmem(mgk1, mgv1, cg, ltid, mbars.iterator + 8)

                        for i in cutlass.range_constexpr(cute.size(cg)):
                            row_g, d_g = cg[i]
                            gradk[row_g, d_g] = ak[i]
                            gradv[row_g, d_g] = av[i]
                        cute.arch.barrier(barrier_id=2, number_of_threads=128)
                        for item in cutlass.range_constexpr(8):
                            row_a = item * 8 + r_atom_base
                            if ok_arr[item] != 0:
                                off = _off3d_i64(tok_arr[item], kv_head, chunk * 64 + d_atom, self.hkv)
                                atomic_add4(
                                    dk.iterator + off,
                                    gradk[row_a, d_atom],
                                    gradk[row_a, d_atom + 1],
                                    gradk[row_a, d_atom + 2],
                                    gradk[row_a, d_atom + 3],
                                )
                                atomic_add4(
                                    dv.iterator + off,
                                    gradv[row_a, d_atom],
                                    gradv[row_a, d_atom + 1],
                                    gradv[row_a, d_atom + 2],
                                    gradv[row_a, d_atom + 3],
                                )
                        cute.arch.barrier(barrier_id=2, number_of_threads=128)

                    if tile + 2 < n_tiles:
                        cute.arch.cp_async_wait_group(0)
                        if is_s0:
                            cute.arch.mbarrier_arrive(mbars.iterator + 1)
                        else:
                            cute.arch.mbarrier_arrive(mbars.iterator + 2)

        tmem_sync()

        if tid < 128:
            cdq = _tmem_copy(tcgen05.Ld32x32bOp, tcgen05.Repetition.x16, mdq0).get_slice(tid).partition_D(
                cute.make_identity_tensor((128, self.n_q))
            )
            rq_out = cute.make_rmem_tensor(cdq.shape, Float32)
            for half, mdq in ((0, mdq0), (1, mdq1)):
                ldq_f = _tmem_copy(tcgen05.Ld32x32bOp, tcgen05.Repetition.x16, mdq)
                cute.copy(ldq_f, ldq_f.get_slice(tid).partition_S(mdq), rq_out)
                cute.arch.fence_view_async_tmem_op("load")
                for i in cutlass.range_constexpr(cute.size(cdq)):
                    d_q, nh_q = cdq[i]
                    p_q, lh_q = nh_q // self.g_tile, nh_q % self.g_tile
                    qi_q = q_base + p_q
                    if nh_q < self.active_h and qi_q < t_len and hbase + lh_q < self.group:
                        dq_off = _off3d_i64(qi_q, kv_head * self.group + hbase + lh_q, half * 128 + d_q, self.hq)
                        cute.make_tensor(dq.iterator + dq_off, cute.make_layout((1,)))[0] = rq_out[i].to(
                            dq.element_type
                        )

        tmem_sync()
        if tid < 32:
            cute.arch.dealloc_tmem(tptr, 512, is_two_cta=False)
