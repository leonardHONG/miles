"""SM90 Pack4 attention over globally indexed, disjoint four-token blocks.

Ascending union order makes forward bitwise deterministic. Backward uses
unordered red.v4.f32 across CTAs and is non-deterministic. Valid NaNs propagate.
A selected NaN V can also reach sibling rows via zero times NaN in P @ V.
"""
from importlib import import_module
from math import e, isfinite, log2
from threading import Lock

import torch

from .config import QSAAttentionConfig


def _check_cutedsl() -> tuple[bool, str | None]:
    for module in ("cutlass.cute", "quack.sm90_utils", "quack.layout_utils",
                   "tvm_ffi", "cuda.bindings.driver"):
        try:
            import_module(module)
        except (ImportError, OSError, RuntimeError) as exc:
            return False, f"{module}: {type(exc).__name__}: {exc}"
    return True, None


_CUTEDSL_READY = _check_cutedsl()


def cutedsl_sm90_ready() -> tuple[bool, str | None]:
    """Report loadability of the CPU-side compiler dependencies."""
    return _CUTEDSL_READY


if _CUTEDSL_READY[0]:
    import cutlass
    import cutlass.cute as cute
    from cuda.bindings import driver
    from cutlass import BFloat16, Float32, Int32, Int64, Uint32, utils
    from cutlass._mlir.dialects import llvm
    from cutlass.cute.nvgpu import cpasync, warpgroup
    from cutlass.cutlass_dsl import dsl_user_op
    from cutlass.utils import LayoutEnum
    from quack import layout_utils, sm90_utils

    class _Smem:
        def __init__(self, limit=228 * 1024 // 2 - 1024):
            self.alloc, self.limit, self.bytes = utils.SmemAllocator(), limit, 0

        def allocate_tensor(self, dtype, layout, *, byte_alignment):
            align = max(byte_alignment, dtype.width // 8)
            self.bytes = (self.bytes + align - 1) // align * align + cute.cosize(layout) * dtype.width // 8
            if self.bytes > self.limit:
                raise RuntimeError(f"Pack4 shared memory uses {self.bytes} bytes, budget {self.limit}")
            return self.alloc.allocate_tensor(dtype, layout, byte_alignment=align)

    @cute.jit
    def _linear(t, row, col):
        offset = Int64(row) * Int64(t.shape[1]) + Int64(col)
        return cute.make_tensor(t.iterator + offset, cute.make_layout((1,)))

    class Pack4UnionSM90:
        @cute.jit
        def launch(self, ids: cute.Tensor, first: cute.Tensor, last: cute.Tensor, lo: cute.Tensor,
                   hi: cute.Tensor, entries: cute.Tensor, counts: cute.Tensor, s: Int32,
                   stream: driver.CUstream):
            self.kernel(ids, first, last, lo, hi, entries, counts, s).launch(
                grid=(counts.shape[0], 1, 1), block=(256, 1, 1), stream=stream)

        @cute.kernel
        def kernel(self, ids: cute.Tensor, first: cute.Tensor, last: cute.Tensor, lo: cute.Tensor,
                   hi: cute.Tensor, entries: cute.Tensor, counts: cute.Tensor, s: Int32):
            tid, _, _ = cute.arch.thread_idx()
            g, _, _ = cute.arch.block_idx()
            alloc = _Smem(48 * 1024)
            keys = alloc.allocate_tensor(Int32, cute.make_layout(4096), byte_alignment=128)
            masks = alloc.allocate_tensor(Int32, cute.make_layout(4096), byte_alignment=128)
            warp_totals = alloc.allocate_tensor(Int32, cute.make_layout(8), byte_alignment=32)
            for i in cutlass.range_constexpr(16):
                keys[tid + 256 * i], masks[tid + 256 * i] = Int32(-1), Int32(0)
            cute.arch.sync_threads()
            for p in cutlass.range_constexpr(4):
                row = 4 * g + p
                if row < ids.shape[0]:
                    lower, upper = lo[row], hi[row]
                    left = lower if lower > 0 else Int32(0)
                    right = upper + 1 if upper < s else s
                    for j in range(tid, ids.shape[1], 256):
                        b = _linear(ids, row, j)[0]
                        if 0 <= b and b < first.shape[0]:
                            bf, bl = first[b], last[b]
                            start = bf if bf > left else left
                            stop = bl if bl < right else right
                            if start < stop:
                                slot = Int32((Uint32(b) * Uint32(2654435761)) & Uint32(4095))
                                old, probes = Int32(-2), Int32(0)
                                while old != -1 and old != b and probes < 4096:
                                    old = cute.arch.atomic_cas(keys.iterator + slot, cmp=Int32(-1), val=b,
                                                               sem="relaxed", scope="cta")
                                    if old != -1 and old != b:
                                        slot = (slot + 1) & 4095
                                    probes += 1
                                if old == -1 or old == b:
                                    cute.arch.atomic_or(masks.iterator + slot, Int32(1 << p),
                                                        sem="relaxed", scope="cta")
            cute.arch.sync_threads()
            vals = cute.make_rmem_tensor((16,), Uint32)
            cnt, sentinel = Int32(0), Uint32(0xFFFFFFFF)
            for i in cutlass.range_constexpr(16):
                slot = tid * 16 + i
                vals[i] = sentinel
                if keys[slot] >= 0:
                    vals[i] = (Uint32(keys[slot]) << 4) | Uint32(masks[slot])
                    cnt += 1
            lane, warp = tid & 31, tid >> 5
            scan = cnt
            for step in cutlass.range_constexpr(5):
                prev = cute.arch.shuffle_sync_up(scan, 1 << step, mask_and_clamp=0)
                if lane >= (1 << step):
                    scan += prev
            if lane == 31:
                warp_totals[warp] = scan
            cute.arch.sync_threads()
            # All threads read keys and masks before sorting reuses keys.
            sort = cute.make_tensor(cute.recast_ptr(keys.iterator, dtype=Uint32), cute.make_layout(4096))
            offset, total = scan - cnt, Int32(0)
            for w in cutlass.range_constexpr(8):
                total += warp_totals[w]
                if w < warp:
                    offset += warp_totals[w]
            for i in cutlass.range_constexpr(16):
                if vals[i] != sentinel:
                    sort[offset] = vals[i]
                    offset += 1
            padded = Int32(1)
            while padded < total:
                padded *= 2
            for i in range(total + tid, padded, 256):
                sort[i] = sentinel
            cute.arch.sync_threads()
            width = Int32(2)
            while width <= padded:
                stride = width >> 1
                while stride > 0:
                    for pair in range(tid, padded >> 1, 256):
                        a = ((pair & -stride) << 1) | (pair & (stride - 1))
                        b = a | stride
                        x, y = Uint32(sort[a]), Uint32(sort[b])
                        if ((a & width) == 0 and x > y) or ((a & width) != 0 and x < y):
                            sort[a], sort[b] = y, x
                    cute.arch.sync_threads()
                    stride >>= 1
                width <<= 1
            for i in range(tid, total, 256):
                entry = Uint32(sort[i])
                _linear(entries, g, i)[0] = Int32((entry >> 4) | ((entry & Uint32(15)) << 28))
            if tid == 0:
                counts[g] = total

    @cute.jit
    def _tile(alloc, width: cutlass.Constexpr):
        layout = sm90_utils.make_smem_layout(BFloat16, LayoutEnum.ROW_MAJOR, (64, width))
        return alloc.allocate_tensor(BFloat16, layout, byte_alignment=1024)

    @cute.jit
    def _view(raw):
        return cute.make_tensor(cute.recast_ptr(raw.iterator, raw.layout.inner, BFloat16),
                                raw.layout.outer)

    @cute.jit
    def _vec(ptr, n: cutlass.Constexpr, alignment: cutlass.Constexpr):
        return cute.make_tensor(ptr.align(alignment), cute.make_layout(n))

    @cute.jit
    def _shared_ptr(raw, row, col):
        byte = 2 * cute.crd2idx((row, col), raw.layout.outer)
        return raw.iterator + (byte ^ ((byte >> 3) & 0x70)) // 2

    @cute.jit
    def _query_row(row, base, kv, head_base, group: cutlass.Constexpr, tile: cutlass.Constexpr):
        return base + row // tile, kv * group + head_base + row % tile

    @cute.jit
    def _live(row, qi, head_base, t, group: cutlass.Constexpr, tile: cutlass.Constexpr):
        return (row < 4 * tile) & (qi < t) & (head_base + row % tile < group)

    @cute.jit
    def _offset(row, head, col, heads: cutlass.Constexpr):
        return (Int64(row) * heads + Int64(head)) * 256 + Int64(col)

    @cute.jit
    def _gather(x, raw, tid, base, kv, head_base, tokens, masks, group: cutlass.Constexpr,
                tile: cutlass.Constexpr, heads: cutlass.Constexpr, width: cutlass.Constexpr,
                start: cutlass.Constexpr, query: cutlass.Constexpr):
        async_copy = cute.make_copy_atom(cpasync.CopyG2SOp(), BFloat16, num_bits_per_copy=128)
        zero_copy = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), BFloat16, num_bits_per_copy=128)
        zero = cute.make_rmem_tensor((8,), BFloat16)
        zero.fill(0)
        for i in cutlass.range_constexpr(width // 16):
            j = (tid + 128 * i) * 8
            row, col = j // width, j % width
            if cutlass.const_expr(query):
                src, head = _query_row(row, base, kv, head_base, group, tile)
                valid = _live(row, src, head_base, x.shape[0], group, tile)
            else:
                src, head = tokens[row], kv
                valid = masks[row] != 0
            dst = _vec(_shared_ptr(raw, row, col), 8, 16)
            if valid:
                off = _offset(src, head, col + start, heads)
                cute.copy(async_copy, _vec(x.iterator + off, 8, 16), dst)
            else:
                cute.copy(zero_copy, zero, dst)

    @cute.jit
    def _wait(groups: cutlass.Constexpr):
        cute.arch.cp_async_wait_group(groups)
        cute.arch.fence_view_async_shared()
        cute.arch.sync_threads()

    @cute.jit
    def _metadata(tid, g, tile, entries, counts, first, last, lo, hi, s, tokens, masks):
        if tid < 64:
            slot = tile * 16 + tid // 4
            token, mask = Int32(0), Int32(0)
            if slot < counts[g]:
                entry = Uint32(_linear(entries, g, slot)[0])
                b, membership = Int32(entry & Uint32(0x0FFFFFFF)), entry >> 28
                cand = Int64(first[b]) + Int64(tid & 3)
                if cand >= 0 and cand < last[b] and cand < s:
                    token = Int32(cand)
                    for p in cutlass.range_constexpr(4):
                        if (membership & Uint32(1 << p)) != 0:
                            row = 4 * g + p
                            if token >= lo[row] and token <= hi[row]:
                                mask |= Int32(1 << p)
            tokens[tid], masks[tid] = token, mask
        cute.arch.sync_threads()

    @cute.jit
    def _contiguous_four(a, b, c, d, tid):
        for bit in cutlass.range_constexpr(2):
            step = 2 >> bit
            high = (tid & step) != 0
            x = cute.arch.shuffle_sync_bfly(a if high else c, step)
            y = cute.arch.shuffle_sync_bfly(b if high else d, step)
            if high:
                a, b = x, y
            else:
                c, d = x, y
        return a, b, c, d

    @cute.jit
    def _store_epilogue_pack4(acc, coord, out, fp32_out, norm, tid, base, kv, head_base,
                              hq: cutlass.Constexpr, group: cutlass.Constexpr,
                              tile: cutlass.Constexpr, save_fp32: cutlass.Constexpr):
        narrow = cute.make_rmem_tensor((4,), BFloat16)
        wide = cute.make_rmem_tensor((4,), Float32)
        for part in cutlass.range_constexpr(2):
            factor = norm[part]
            for band in cutlass.range_constexpr(16):
                i = part * 2 + band * 8
                row, col = coord[i]
                qi, head = _query_row(row, base, kv, head_base, group, tile)
                # In M64xN256, four adjacent lanes own pairs at columns 0,2,4,6
                # within each 8-column band; the second band starts at column 8.
                a, b, c, d = _contiguous_four(acc[i], acc[i + 1], acc[i + 4], acc[i + 5], tid)
                if _live(row, qi, head_base, out.shape[0], group, tile):
                    off = _offset(qi, head, col + 2 * (tid & 3), hq)
                    for j in cutlass.range_constexpr(4):
                        value = (a, b, c, d)[j]
                        result = value * factor if factor != Float32(0) else Float32(0)
                        narrow[j] = result.to(BFloat16)
                        if cutlass.const_expr(save_fp32):
                            wide[j] = result
                    atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), BFloat16, num_bits_per_copy=64)
                    cute.copy(atom, narrow, _vec(out.iterator + off, 4, 8))
                    if cutlass.const_expr(save_fp32):
                        atom32 = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), Float32, num_bits_per_copy=128)
                        cute.copy(atom32, wide, _vec(fp32_out.iterator + off, 4, 16))

    class _Pack4:
        def __init__(self, hq, hkv, fp32):
            self.hq, self.hkv, self.fp32 = hq, hkv, fp32
            self.group = hq // hkv
            self.tile = min(16, self.group)
            self.head_tiles = (self.group + self.tile - 1) // self.tile

    class QSAForwardPack4SM90(_Pack4):
        @cute.jit
        def launch(self, q: cute.Tensor, k: cute.Tensor, v: cute.Tensor, entries: cute.Tensor,
                   counts: cute.Tensor, first: cute.Tensor, last: cute.Tensor, lo: cute.Tensor,
                   hi: cute.Tensor, out: cute.Tensor, fp32_out: cute.Tensor,
                   maxima: cute.Tensor, inverse: cute.Tensor, scale_log2: Float32,
                   stream: driver.CUstream):
            qk = sm90_utils.make_tiled_mma(BFloat16, "K", "K", 64, source="SS")
            pv = sm90_utils.make_tiled_mma(BFloat16, "K", "MN", 256, source="RS")
            self.kernel(q, k, v, entries, counts, first, last, lo, hi, out, fp32_out,
                        maxima, inverse, scale_log2, qk, pv).launch(
                grid=(counts.shape[0], self.hkv, self.head_tiles), block=(128, 1, 1),
                min_blocks_per_mp=2, preferred_smem_carveout=100, stream=stream)

        @cute.kernel
        def kernel(self, q: cute.Tensor, k: cute.Tensor, v: cute.Tensor, entries: cute.Tensor,
                   counts: cute.Tensor, first: cute.Tensor, last: cute.Tensor, lo: cute.Tensor,
                   hi: cute.Tensor, out: cute.Tensor, fp32_out: cute.Tensor, maxima: cute.Tensor,
                   inverse: cute.Tensor, scale_log2: Float32, qk: cute.TiledMma, pv: cute.TiledMma):
            tid, _, _ = cute.arch.thread_idx()
            g, kv, hb = cute.arch.block_idx()
            base, head_base = 4 * g, hb * self.tile
            alloc = _Smem()
            qr, kr, vr = _tile(alloc, 256), _tile(alloc, 256), _tile(alloc, 256)
            tok = alloc.allocate_tensor(Int32, cute.make_layout(64), byte_alignment=128)
            masks = alloc.allocate_tensor(Int32, cute.make_layout(64), byte_alignment=128)
            cs = qk.get_slice(tid).partition_C(cute.make_identity_tensor((64, 64)))
            co = pv.get_slice(tid).partition_C(cute.make_identity_tensor((64, 256)))
            scores, fq, fk = sm90_utils.partition_fragment_ABC(qk.get_slice(0), (64, 64, 256),
                                                               _view(qr), _view(kr))
            acc, fp_rs, fv = sm90_utils.partition_fragment_ABC(
                pv.get_slice(0), (64, 256, 64), None, layout_utils.transpose_view(_view(vr)))
            prob = cute.make_tensor(fp_rs.iterator, scores.layout)
            acc.fill(0)
            row_max = cute.make_rmem_tensor((2,), Float32)
            denom = cute.make_rmem_tensor((2,), Float32)
            alpha = cute.make_rmem_tensor((2,), Float32)
            row_max.fill(-float("inf"))
            denom.fill(0)
            _gather(q, qr, tid, base, kv, head_base, tok, masks, self.group, self.tile, self.hq, 256, 0, True)
            cute.arch.cp_async_commit_group()
            _wait(0)
            for tok_tile in cutlass.range(cute.ceil_div(counts[g], 16), unroll=1):
                _metadata(tid, g, tok_tile, entries, counts, first, last, lo, hi, k.shape[0], tok, masks)
                _gather(k, kr, tid, base, kv, head_base, tok, masks, self.group, self.tile, self.hkv, 256, 0, False)
                cute.arch.cp_async_commit_group()
                _gather(v, vr, tid, base, kv, head_base, tok, masks, self.group, self.tile, self.hkv, 256, 0, False)
                cute.arch.cp_async_commit_group()
                _wait(1)
                sm90_utils.gemm(qk, scores, fq, fk, zero_init=True, wg_wait=0)
                for part in cutlass.range_constexpr(2):
                    row, _ = cs[2 * part]
                    qi, _ = _query_row(row, base, kv, head_base, self.group, self.tile)
                    live = _live(row, qi, head_base, q.shape[0], self.group, self.tile)
                    q_slot = row // self.tile
                    member = (Int32(1) << q_slot) if q_slot < 4 else Int32(0)
                    peak = row_max[part]
                    for j in cutlass.range_constexpr(16):
                        i = 2 * part + (j % 2) + 4 * (j // 2)
                        _, col = cs[i]
                        x = scores[i] * scale_log2 if live and (masks[col] & member) != 0 else Float32(-float("inf"))
                        scores[i] = x
                        peak = cute.arch.fmax(peak, x)
                    for step in cutlass.range_constexpr(2):
                        peak = cute.arch.fmax(peak, cute.arch.shuffle_sync_bfly(peak, 1 << step))
                    factor = cute.math.exp2(row_max[part] - peak) if peak != -float("inf") else Float32(1)
                    total = Float32(0)
                    for j in cutlass.range_constexpr(16):
                        i = 2 * part + (j % 2) + 4 * (j // 2)
                        x = scores[i]
                        p = cute.math.exp2(x - peak) if x != -float("inf") else Float32(0)
                        prob[i] = p.to(BFloat16)
                        total += p
                    for step in cutlass.range_constexpr(2):
                        total += cute.arch.shuffle_sync_bfly(total, 1 << step)
                    denom[part] = denom[part] * factor + total
                    row_max[part], alpha[part] = peak, factor
                _wait(0)
                for i in cutlass.range(cute.size(acc), unroll_full=True):
                    acc[i] *= alpha[(i % 4) // 2]
                sm90_utils.gemm(pv, acc, fp_rs, fv, wg_wait=0)
                cute.arch.sync_threads()
            for part in cutlass.range_constexpr(2):
                row, _ = cs[2 * part]
                qi, h = _query_row(row, base, kv, head_base, self.group, self.tile)
                alpha[part] = Float32(0) if denom[part] == Float32(0) else Float32(1) / denom[part]
                if (tid & 3) == 0 and _live(row, qi, head_base, q.shape[0], self.group, self.tile):
                    _linear(maxima, qi, h)[0] = row_max[part]  # Log2 domain, matching scale_log2.
                    _linear(inverse, qi, h)[0] = alpha[part]
            _store_epilogue_pack4(acc, co, out, fp32_out, alpha, tid, base, kv, head_base,
                                  self.hq, self.group, self.tile, self.fp32)

    @cute.jit
    def _compute_delta_pack4(o, do, delta, tid, base, kv, head_base, hq: cutlass.Constexpr,
                             group: cutlass.Constexpr, tile: cutlass.Constexpr,
                             o_is_fp32: cutlass.Constexpr):
        lane, warp = tid & 31, tid >> 5
        width = 4 if o_is_fp32 else 8
        for j in cutlass.range_constexpr(tile):
            row = warp * tile + j
            qi, head = _query_row(row, base, kv, head_base, group, tile)
            acc = Float32(0)
            if _live(row, qi, head_base, do.shape[0], group, tile):
                offset = _offset(qi, head, lane * 8, hq)
                grad = _vec(do.iterator + offset, 8, 16).load().to(Float32)
                for half in cutlass.range_constexpr(8 // width):
                    result = _vec(o.iterator + offset + half * width, width, 16).load().to(Float32)
                    for d in cutlass.range_constexpr(width):
                        acc += result[d] * grad[half * width + d]
            for step in cutlass.range_constexpr(5):
                acc += cute.arch.shuffle_sync_bfly(acc, 1 << step)
            if lane == 0:
                delta[row] = acc

    @cute.jit
    def _store_pair(raw, row, col, a, b):
        pair = cute.make_rmem_tensor((2,), BFloat16)
        pair[0], pair[1] = a, b
        atom = cute.make_copy_atom(cute.nvgpu.CopyUniversalOp(), BFloat16, num_bits_per_copy=32)
        cute.copy(atom, pair, _vec(_shared_ptr(raw, row, col), 2, 4))

    @dsl_user_op
    def _red4(ptr, a, b, c, d, *, loc=None, ip=None):
        llvm.inline_asm(None, [ptr.llvm_ptr, *(x.ir_value() for x in (a, b, c, d))],
                        "red.relaxed.gpu.global.add.v4.f32 [$0], {$1,$2,$3,$4};", "l,f,f,f,f",
                        has_side_effects=True, loc=loc, ip=ip)

    @cute.jit
    def _reduce_chunk(acc, coord, dest, tokens, masks, tid, kv, s, chunk: cutlass.Constexpr):
        for part in cutlass.range_constexpr(2):
            for band in cutlass.range_constexpr(4):
                i = 2 * part + 8 * band
                row, col = coord[i]
                a, b, c, d = _contiguous_four(acc[i], acc[i + 1], acc[i + 4], acc[i + 5], tid)
                if masks[row] != 0:
                    offset = (Int64(kv) * Int64(s) + Int64(tokens[row])) * 256
                    offset += Int64(64 * chunk + col + 2 * (tid & 3))
                    _red4(dest.iterator + offset, a, b, c, d)

    class QSABackwardPack4SM90(_Pack4):
        @cute.jit
        def launch(self, q: cute.Tensor, k: cute.Tensor, v: cute.Tensor, out: cute.Tensor,
                   do: cute.Tensor, entries: cute.Tensor, counts: cute.Tensor, first: cute.Tensor,
                   last: cute.Tensor, lo: cute.Tensor, hi: cute.Tensor, maxima: cute.Tensor,
                   inverse: cute.Tensor, dq: cute.Tensor, dk: cute.Tensor, dv: cute.Tensor,
                   scale: Float32, scale_log2: Float32, stream: driver.CUstream):
            qk = sm90_utils.make_tiled_mma(BFloat16, "K", "K", 64, source="SS")
            mq = sm90_utils.make_tiled_mma(BFloat16, "K", "MN", 256, source="RS")
            mkv = sm90_utils.make_tiled_mma(BFloat16, "MN", "MN", 64, source="SS")
            self.kernel(q, k, v, out, do, entries, counts, first, last, lo, hi, maxima, inverse,
                        dq, dk, dv, scale, scale_log2, qk, mq, mkv).launch(
                grid=(counts.shape[0], self.hkv, self.head_tiles), block=(128, 1, 1),
                min_blocks_per_mp=2, preferred_smem_carveout=100, stream=stream)

        @cute.kernel
        def kernel(self, q: cute.Tensor, k: cute.Tensor, v: cute.Tensor, out: cute.Tensor,
                   do: cute.Tensor, entries: cute.Tensor, counts: cute.Tensor, first: cute.Tensor,
                   last: cute.Tensor, lo: cute.Tensor, hi: cute.Tensor, maxima: cute.Tensor,
                   inverse: cute.Tensor, dq: cute.Tensor, dk: cute.Tensor, dv: cute.Tensor,
                   scale: Float32, scale_log2: Float32, qk: cute.TiledMma, mq: cute.TiledMma,
                   mkv: cute.TiledMma):
            tid, _, _ = cute.arch.thread_idx()
            g, kv, hb = cute.arch.block_idx()
            base, head_base = 4 * g, hb * self.tile
            alloc = _Smem()
            qr, dr, kr, vr = _tile(alloc, 256), _tile(alloc, 256), _tile(alloc, 256), _tile(alloc, 128)
            # pr/sr reuse all 16 KiB of vr as two 8 KiB (64, 64) SW128 tiles
            # at offsets 0 and 4096 BF16 elements.
            half_layout = sm90_utils.make_smem_layout(BFloat16, LayoutEnum.ROW_MAJOR, (64, 64))
            pr = cute.make_tensor(vr.iterator, half_layout)
            sr = cute.make_tensor(vr.iterator + 4096, half_layout)
            tok = alloc.allocate_tensor(Int32, cute.make_layout(64), byte_alignment=128)
            masks = alloc.allocate_tensor(Int32, cute.make_layout(64), byte_alignment=128)
            delta = cute.make_tensor(cute.recast_ptr(tok.iterator, dtype=Float32), cute.make_layout(64))
            sq, sd, sk, sv = _view(qr), _view(dr), _view(kr), _view(vr)
            cs = qk.get_slice(tid).partition_C(cute.make_identity_tensor((64, 64)))
            cq = mq.get_slice(tid).partition_C(cute.make_identity_tensor((64, 256)))
            cg = mkv.get_slice(tid).partition_C(cute.make_identity_tensor((64, 64)))
            logits, fq, fk = sm90_utils.partition_fragment_ABC(qk.get_slice(0), (64, 64, 256), sq, sk)
            dp = cute.make_rmem_tensor(cs.shape, Float32)
            aq, fds, fkt = sm90_utils.partition_fragment_ABC(
                mq.get_slice(0), (64, 256, 64), None, layout_utils.transpose_view(sk))
            if cutlass.const_expr(dk.element_type != Float32 or dv.element_type != Float32):
                raise RuntimeError("dK/dV vector reductions require FP32 buffers")
            if cutlass.const_expr(cute.size(fds) != cute.size(logits)):
                raise RuntimeError("dS RS fragment must match the logits fragment size")
            ds = cute.make_tensor(fds.iterator, logits.layout)
            aq.fill(0)
            _gather(q, qr, tid, base, kv, head_base, tok, masks, self.group, self.tile, self.hq, 256, 0, True)
            _gather(do, dr, tid, base, kv, head_base, tok, masks, self.group, self.tile, self.hq, 256, 0, True)
            cute.arch.cp_async_commit_group()
            _compute_delta_pack4(out, do, delta, tid, base, kv, head_base, self.hq, self.group, self.tile, self.fp32)
            _wait(0)
            stats = cute.make_rmem_tensor((2, 3), Float32)
            stats.fill(0)
            for part in cutlass.range_constexpr(2):
                row, _ = cs[2 * part]
                qi, h = _query_row(row, base, kv, head_base, self.group, self.tile)
                if _live(row, qi, head_base, q.shape[0], self.group, self.tile):
                    stats[part, 0] = _linear(maxima, qi, h)[0]
                    stats[part, 1] = _linear(inverse, qi, h)[0]
                    stats[part, 2] = delta[row]
            cute.arch.sync_threads()  # All warps read delta before _metadata reuses tok.
            for tok_tile in cutlass.range(cute.ceil_div(counts[g], 16), unroll=1):
                _metadata(tid, g, tok_tile, entries, counts, first, last, lo, hi, k.shape[0], tok, masks)
                _gather(k, kr, tid, base, kv, head_base, tok, masks, self.group, self.tile, self.hkv, 256, 0, False)
                cute.arch.cp_async_commit_group()
                _wait(0)
                # Half 0's wait_group(0) retires logits and protects vr before half 1 overwrites it.
                sm90_utils.gemm(qk, logits, fq, fk, zero_init=True, wg_wait=1)
                for half in cutlass.range_constexpr(2):
                    _gather(v, vr, tid, base, kv, head_base, tok, masks, self.group, self.tile,
                            self.hkv, 128, half * 128, False)
                    cute.arch.cp_async_commit_group()
                    _wait(0)
                    do_half = cute.local_tile(sd, (64, 128), (0, half))
                    fo = qk.make_fragment_A(qk.get_slice(0).partition_A(do_half))
                    fv = qk.make_fragment_B(qk.get_slice(0).partition_B(sv))
                    sm90_utils.gemm(qk, dp, fo, fv, zero_init=(half == 0), wg_wait=0)
                for part in cutlass.range_constexpr(2):
                    row, _ = cs[2 * part]
                    q_slot = row // self.tile
                    member = (Int32(1) << q_slot) if q_slot < 4 else Int32(0)
                    rm, id_v, dl = stats[part, 0], stats[part, 1], stats[part, 2]
                    for pair in cutlass.range_constexpr(8):
                        i = part * 2 + pair * 4
                        _, col = cs[i]
                        ps = cute.make_rmem_tensor((2,), BFloat16)
                        ss = cute.make_rmem_tensor((2,), BFloat16)
                        for j in cutlass.range_constexpr(2):
                            p, dscore = Float32(0), Float32(0)
                            if (masks[col + j] & member) != 0 and id_v > Float32(0.0):
                                p = cute.math.exp2(logits[i + j] * scale_log2 - rm) * id_v
                                dscore = p * (dp[i + j] - dl) * scale
                            elif (masks[col + j] & member) != 0 and id_v != id_v:
                                # NaN K/Q propagates for selected tokens. Empty rows have id_v == 0.
                                p, dscore = id_v, id_v
                            ps[j], ss[j] = p.to(BFloat16), dscore.to(BFloat16)
                            ds[i + j] = ss[j]
                        _store_pair(pr, row, col, ps[0], ps[1])
                        _store_pair(sr, row, col, ss[0], ss[1])
                cute.arch.fence_view_async_shared()
                cute.arch.sync_threads()
                sm90_utils.gemm(mq, aq, fds, fkt, wg_wait=-1)
                for chunk in cutlass.range_constexpr(4):
                    qt = cute.local_tile(layout_utils.transpose_view(sq), (64, 64), (chunk, 0))
                    dot = cute.local_tile(layout_utils.transpose_view(sd), (64, 64), (chunk, 0))
                    ak, ads, aqs = sm90_utils.partition_fragment_ABC(
                        mkv.get_slice(0), (64, 64, 64), layout_utils.transpose_view(_view(sr)), qt)
                    av, aps, ados = sm90_utils.partition_fragment_ABC(
                        mkv.get_slice(0), (64, 64, 64), layout_utils.transpose_view(_view(pr)), dot)
                    sm90_utils.gemm(mkv, ak, ads, aqs, zero_init=True, wg_wait=-1)
                    sm90_utils.gemm(mkv, av, aps, ados, zero_init=True, wg_wait=1)
                    _reduce_chunk(ak, cg, dk, tok, masks, tid, kv, k.shape[0], chunk)
                    warpgroup.wait_group(0)
                    _reduce_chunk(av, cg, dv, tok, masks, tid, kv, k.shape[0], chunk)
                cute.arch.sync_threads()
            norm = cute.make_rmem_tensor((2,), Float32)
            for part in cutlass.range_constexpr(2):
                norm[part] = Float32(0) if stats[part, 1] == Float32(0) else Float32(1)
            _store_epilogue_pack4(aq, cq, dq, dq, norm, tid, base, kv, head_base,
                                  self.hq, self.group, self.tile, False)


_CACHE = {}
_COMPILE_LOCK = Lock()


def _compile(kind, hq, hkv, fp32):
    key = (kind, hq, hkv, fp32) if kind != "union" else ("union",)
    with _COMPILE_LOCK:
        if key in _CACHE:
            return _CACHE[key]
        t, s, m, nb, g, cap = (cute.sym_int64(symbol=x) for x in ("T", "S", "M", "NB", "G", "CAP"))

        def tensor(dtype, shape, stride, align=4):
            return cute.runtime.make_fake_tensor(dtype, shape, stride, assumed_align=align)

        def rows(dtype, shape, heads):
            return tensor(dtype, (shape, heads, 256), (heads * 256, 256, 1), 16)

        first = tensor(Int32, (nb,), (1,))
        bound = tensor(Int32, (t,), (1,))
        entries = tensor(Int32, (g, cap), (cap, 1))
        counts = tensor(Int32, (g,), (1,))
        meta = (entries, counts, first, first, bound, bound)
        if kind == "union":
            fn = Pack4UnionSM90().launch
            args = (tensor(Int32, (t, m), (m, 1)), first, first, bound, bound, entries, counts, Int32(0))
        else:
            q, kv = rows(BFloat16, t, hq), rows(BFloat16, s, hkv)
            stats = tensor(Float32, (t, hq), (hq, 1))
            if kind == "forward":
                fn = QSAForwardPack4SM90(hq, hkv, fp32).launch
                aux = rows(Float32, t if fp32 else cute.sym_int64(symbol="AUX_ROWS"), hq)
                args = (q, kv, kv, *meta, q, aux, stats, stats, Float32(0))
            else:
                fn = QSABackwardPack4SM90(hq, hkv, fp32).launch
                o = rows(Float32, t, hq) if fp32 else q
                dkv = tensor(Float32, (hkv, s, 256), (s * 256, 256, 1), 16)
                args = (q, kv, kv, o, q, *meta, stats, stats, q, dkv, dkv, Float32(0), Float32(0))
        stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
        _CACHE[key] = cute.compile(fn, *args, stream, options="--enable-tvm-ffi --gpu-arch sm_90a")
        return _CACHE[key]


class _QSAPackedAttn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, ids, lo, hi, first, last, scale, save_fp32):
        t, hq, _ = q.shape
        s, hkv, _ = k.shape
        groups = (t + 3) // 4
        entries = ids.new_empty((groups, ids.shape[1] * 4))
        counts = ids.new_empty((groups,))
        out = torch.empty_like(q)
        aux = q.new_empty((t if save_fp32 else 0, hq, 256), dtype=torch.float32)
        maxima = q.new_empty((t, hq), dtype=torch.float32)
        inverse = torch.empty_like(maxima)
        meta = (entries, counts, first, last, lo, hi)
        with torch.cuda.device(q.device):
            _compile("union", hq, hkv, False)(ids, first, last, lo, hi, entries, counts, s)
            _compile("forward", hq, hkv, save_fp32)(q, k, v, *meta, out, aux, maxima, inverse, scale * log2(e))
        ctx.save_for_backward(q, k, v, aux if save_fp32 else out, *meta, maxima, inverse)
        ctx.scale, ctx.fp32 = scale, save_fp32
        return out

    @staticmethod
    def backward(ctx, grad):
        q, k, v, out, *meta, maxima, inverse = ctx.saved_tensors
        hq = q.shape[1]
        s, hkv, _ = k.shape
        if not grad.is_contiguous() or grad.data_ptr() % 16:
            # Upstream autograd can supply expanded views (e.g. output.sum()).
            grad = torch.empty_like(q).copy_(grad)
        dq = torch.empty_like(q)
        dk = q.new_zeros((hkv, s, 256), dtype=torch.float32)
        dv = torch.zeros_like(dk)
        with torch.cuda.device(q.device):
            _compile("backward", hq, hkv, ctx.fp32)(
                q, k, v, out, grad, *meta, maxima, inverse, dq, dk, dv, ctx.scale, ctx.scale * log2(e))
        return dq, _cast_dkv(dk), _cast_dkv(dv), None, None, None, None, None, None, None


def _cast_dkv(grad):
    return grad.transpose(0, 1).to(torch.bfloat16, memory_format=torch.contiguous_format)


def qsa_packed_attention(q, k, v, block_ids, lo, hi, block_first, block_last, scale, cfg=None):
    """Apply SM90 sparse attention with inclusive lo/hi and half-open block spans."""
    cfg = QSAAttentionConfig() if cfg is None else cfg
    if cfg.block_size != 4 or cfg.head_dim != 256 or not isfinite(scale):
        raise ValueError("expected four-token blocks, head dimension 256 and finite scale")
    if q.ndim != 3 or k.ndim != 3 or v.shape != k.shape or q.shape[-1] != 256 or k.shape[-1] != 256:
        raise ValueError("expected q [T,Hq,256] and k/v [S,Hkv,256]")
    t, hq, _ = q.shape
    s, hkv, _ = k.shape
    if not hq or not hkv or hq % hkv or hkv > 65535 or max(s, t) > 0x7FFFFFFF:
        raise ValueError("invalid grouped-query heads or token count")
    if any(x.dtype != torch.bfloat16 or not x.is_contiguous() or x.data_ptr() % 16 for x in (q, k, v)):
        raise ValueError("q, k and v must be contiguous, 16-byte-aligned BF16 tensors")
    if block_ids.ndim != 2 or block_ids.shape[0] != t or block_ids.shape[1] > 768:
        raise ValueError("block_ids must be [T,M_blk] with M_blk <= 768")
    if lo.shape != (t,) or hi.shape != (t,) or block_first.ndim != 1 or block_last.shape != block_first.shape:
        raise ValueError("lo/hi must have shape [T] and block_first/block_last must have shape [NB]")
    nb = block_first.numel()
    if nb > 0x0FFFFFFE:
        raise ValueError("NB exceeds the packed block ID limit")
    metadata = (block_ids, lo, hi, block_first, block_last)
    if any(x.dtype != torch.int32 or not x.is_contiguous() for x in metadata):
        raise ValueError("routing metadata must be contiguous int32")
    if any(x.device != q.device for x in (k, v, *metadata)):
        raise ValueError("all inputs must be on the same device")
    if not (t and s and nb and block_ids.shape[1]):
        zero = sum(x.reshape(-1)[:0].sum(dtype=torch.float32) for x in (q, k, v))
        return q.new_zeros(q.shape) + zero.to(q.dtype)
    if not q.is_cuda or torch.cuda.get_device_capability(q.device) != (9, 0):
        raise ValueError("nonempty QSA attention requires a CUDA SM90 device")
    ready, reason = cutedsl_sm90_ready()
    if not ready:
        raise RuntimeError(reason)
    grad_enabled = torch.is_grad_enabled()
    save_fp32 = grad_enabled and cfg.fp32_output_for_bwd and any(x.requires_grad for x in (q, k, v))
    return _QSAPackedAttn.apply(q, k, v, *metadata, float(scale), save_fp32)
