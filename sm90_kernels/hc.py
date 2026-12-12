"""Chunked cuBLAS projections with fused stream normalization and gates."""
import os

import torch
import triton
import triton.language as tl

from .config import HCConfig


@triton.jit
def _sigmoid(x):
    return 1.0 / (1.0 + tl.exp(-x))


@triton.jit
def _store_parts(HI, LO, offset, value, mask):
    if LO is None:
        tl.store(HI + offset, value, mask)
    else:
        hi = value.to(tl.bfloat16, fp_downcast_rounding="rtne")
        hi_f = hi.to(tl.float32)
        residual = tl.where(tl.abs(hi_f) < float("inf"), value - hi_f, 0.0)
        tl.store(HI + offset, hi, mask)
        tl.store(LO + offset, residual.to(tl.bfloat16, fp_downcast_rounding="rtne"), mask)


@triton.jit
def _load_parts(HI, LO, offset, mask):
    value = tl.load(HI + offset, mask, 0).to(tl.float32)
    if LO is not None:
        value += tl.load(LO + offset, mask, 0).to(tl.float32)
    return value


@triton.jit(do_not_specialize=["T"])
def _grouped_rmsnorm_fwd_kernel(X, WEIGHT, RSTD, U, U_LO, T, C: tl.constexpr,
                               N: tl.constexpr, EPS: tl.constexpr,
                               BM: tl.constexpr, BC: tl.constexpr):
    stream = tl.program_id(1)
    row = tl.program_id(0).to(tl.int64) * BM + tl.arange(0, BM)
    j = tl.arange(0, BC)
    col = stream * C + j
    offset = row[:, None] * (N * C) + col[None, :]
    mask = (row[:, None] < T) & (j[None, :] < C)
    x = tl.load(X + offset, mask, 0).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(x * x, 1) / C + EPS)
    scale = 1.0 + tl.load(WEIGHT + col, j < C, 0).to(tl.float32)
    tl.store(RSTD + row * N + stream, rstd, row < T)
    _store_parts(U, U_LO, offset, x * rstd[:, None] * scale[None, :], mask)


@triton.jit(do_not_specialize=["T"])
def _hc_silu_inject_fwd_kernel(ZU, Z, S, S_LO, POST, T, R: tl.constexpr,
                               P: tl.constexpr, PAD: tl.constexpr, N: tl.constexpr, BLOCK: tl.constexpr):
    pos = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    row, col = pos // P, pos % P
    z = tl.load(ZU + row * PAD + col, row < T, 0) / N
    sig = _sigmoid(z)
    is_down = (row < T) & (col < R)
    tl.store(Z + row * R + col, z, is_down)
    _store_parts(S, S_LO, row * R + col, z * sig, is_down)
    if P > R:
        tl.store(POST + row * N + col - R, 2.0 * sig, (row < T) & (col >= R))


@triton.jit(do_not_specialize=["T"])
def _hc_gate_mix_from_z2_fwd_kernel(Z2, U, U_LO, Y, T, C: tl.constexpr,
                                    N: tl.constexpr, BLOCK: tl.constexpr):
    pos = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    row, j = pos // C, pos % C
    mask = row < T
    total = tl.full((BLOCK,), 0, tl.float32)
    for stream in tl.static_range(N):
        offset = row * (N * C) + stream * C + j
        z = tl.load(Z2 + offset, mask, 0)
        normed = _load_parts(U, U_LO, offset, mask)
        total += _sigmoid(z) * normed
    tl.store(Y + pos, (total / N).to(tl.bfloat16, fp_downcast_rounding="rtne"), mask)


@triton.jit(do_not_specialize=["T"])
def _normed(X, W, RSTD, O, O_LO, T, C: tl.constexpr, N: tl.constexpr, BLOCK: tl.constexpr):
    pos = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    j = pos % (C * N)
    mask = pos < T * C * N
    x = tl.load(X + pos, mask=mask, other=0).to(tl.float32)
    scale = 1.0 + tl.load(W + j, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.load(RSTD + pos // C, mask=mask, other=0)
    _store_parts(O, O_LO, pos, x * rstd * scale, mask)


@triton.jit(do_not_specialize=["T"])
def _hc_gate_mul_mean_bwd_kernel(DY, Z2, DZ, DZ_LO, U, U_LO, DU, T, C: tl.constexpr,
                                 N: tl.constexpr, STRIDE_M: tl.constexpr,
                                 STRIDE_C: tl.constexpr, BLOCK: tl.constexpr):
    pos = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    row, j = pos // (C * N), (pos % (C * N)) % C
    mask = row < T
    dy = tl.load(DY + row * STRIDE_M + j * STRIDE_C, mask, 0).to(tl.float32) / N
    gate = _sigmoid(tl.load(Z2 + pos, mask, 0))
    normed = _load_parts(U, U_LO, pos, mask)
    du = dy * gate
    _store_parts(DZ, DZ_LO, pos, du * normed * (1.0 - gate), mask)
    tl.store(DU + pos, du, mask)


@triton.jit(do_not_specialize=["T"])
def _hc_silu_inject_bwd_kernel(Z, DS, POST, DPOST, DCOMB, DCOMB_LO, T, R: tl.constexpr,
                              P: tl.constexpr, PAD: tl.constexpr, N: tl.constexpr, SH: tl.constexpr,
                              SC: tl.constexpr, HAS_MIXED: tl.constexpr,
                              HAS_POST: tl.constexpr, BLOCK: tl.constexpr):
    pos = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    row, col = pos // PAD, pos % PAD
    d = tl.full((BLOCK,), 0, tl.float32)
    if HAS_MIXED:
        down = (row < T) & (col < R)
        z = tl.load(Z + row * R + col, down, 0)
        ds = tl.load(DS + row * R + col, down, 0)
        sig = _sigmoid(z)
        d = ds * sig * (1.0 + z * (1.0 - sig)) / N
    if HAS_POST:
        inject = (row < T) & (col >= R) & (col < P)
        gate = 0.5 * tl.load(POST + row * N + col - R, inject, 0)
        dp = tl.load(DPOST + row * SH + (col - R) * SC, inject, 0)
        d = tl.where(inject, 2.0 * dp * gate * (1.0 - gate) / N, d)
    _store_parts(DCOMB, DCOMB_LO, pos, d, row < T)


@triton.jit
def _rmsnorm_bwd_tile(X, WEIGHT, DU, row, j, rstd, stream, T, C: tl.constexpr,
                      N: tl.constexpr):
    col = stream * C + j
    pos = row[:, None] * (N * C) + col[None, :]
    mask = (row[:, None] < T) & (j[None, :] < C)
    xhat = tl.load(X + pos, mask, 0).to(tl.float32) * rstd[:, None]
    du = tl.load(DU + pos, mask, 0)
    scale = 1.0 + tl.load(WEIGHT + col, j < C, 0).to(tl.float32)
    return pos, mask, xhat, du, du * scale[None, :]


@triton.jit(do_not_specialize=["T"])
def _grouped_rmsnorm_bwd_dx_dw_kernel(X, WEIGHT, RSTD, DU, DX, PARTIAL, T,
                                     C: tl.constexpr, N: tl.constexpr,
                                     BM: tl.constexpr, BC: tl.constexpr):
    tile = tl.program_id(0).to(tl.int64)
    stream = tl.program_id(1)
    row = tile * BM + tl.arange(0, BM)
    lane = tl.arange(0, BC)
    rstd = tl.load(RSTD + row * N + stream, row < T, 0)
    dot = tl.full((BM, BC), 0, tl.float32)
    for start in range(0, C, BC):
        j = start + lane
        _, _, xhat, _, grad = _rmsnorm_bwd_tile(X, WEIGHT, DU, row, j, rstd, stream, T, C, N)
        dot += grad * xhat
    correction = tl.sum(dot, 1) / C
    for start in range(0, C, BC):
        j = start + lane
        pos, mask, xhat, du, grad = _rmsnorm_bwd_tile(X, WEIGHT, DU, row, j, rstd, stream, T, C, N)
        dx = (grad - xhat * correction[:, None]) * rstd[:, None]
        tl.store(DX + pos, dx.to(tl.bfloat16, fp_downcast_rounding="rtne"), mask)
        tl.store(PARTIAL + tile * (N * C) + stream * C + j, tl.sum(du * xhat, 0), j < C)


def _mm(a, b, precision, out=None, *, accumulate=False):
    matmul = torch.backends.cuda.matmul
    cudnn = torch.backends.cudnn
    requested = precision == "tf32"
    previous = matmul.allow_tf32, cudnn.allow_tf32
    change = previous[0] != requested
    if change:
        matmul.allow_tf32 = requested
    try:
        if accumulate:
            return out.addmm_(a, b)
        return torch.mm(a, b, out=out)
    finally:
        if change:
            matmul.allow_tf32, cudnn.allow_tf32 = previous


# Restart the wide BF16 reduction between slices and sum through FP32 beta=1.
_WIDE_K_SLICES = 4


def _empty_parts(like, shape, split):
    dtype = torch.bfloat16 if split else torch.float32
    hi = like.new_empty(shape, dtype=dtype)
    return hi, torch.empty_like(hi) if split else None


def _weight_parts(weight, split):
    if not split:
        return weight.float(), None
    if weight.dtype == torch.bfloat16:
        return weight, None
    weight = weight.float()
    hi = weight.bfloat16()
    residual = torch.where(hi.isfinite(), weight - hi.float(), 0.0)
    return hi, residual.bfloat16()


def _combined_parts(weight, split):
    if split:
        padding = -weight.shape[0] % 8
        if padding:
            weight = torch.nn.functional.pad(weight, (0, 0, 0, padding))
    return _weight_parts(weight, split)


def _rows(parts, rows):
    return tuple(a[rows] if a is not None else None for a in parts)


def _transpose(parts):
    return tuple(a.T if a is not None else None for a in parts)


def _project(a, b, precision, out=None, *, accumulate=False, k_slices=1):
    assert not accumulate or out is not None
    ahi, alo = a
    bhi, blo = b
    if precision != "bf16_split":
        return _mm(ahi, bhi, precision, out, accumulate=accumulate)

    terms = [(ahi, bhi)]
    if alo is not None:
        terms.append((alo, bhi))
    if blo is not None:
        terms.append((ahi, blo))
    if k_slices == 1:
        step = ahi.shape[1]
    else:
        # Preserve 16-byte BF16 alignment when splitting the reduction.
        step = triton.cdiv(ahi.shape[1], 8 * k_slices) * 8
    for start in range(0, ahi.shape[1], step):
        k = slice(start, start + step)
        for left, right in terms:
            left, right = left[:, k], right[k, :]
            if accumulate:
                torch.addmm(out, left, right, out_dtype=torch.float32, out=out)
            else:
                out = torch.mm(left, right, out_dtype=torch.float32, out=out)
                accumulate = True
    return out


class _HC(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, down, up, inject, cfg):
        t, width = x.shape
        n, c, r, precision = cfg.groups, cfg.channels, cfg.lowrank, cfg.dot_precision
        fwd_split = precision == "bf16_split"
        bwd_split = precision in ("bf16_split", "bf16_split_bwd")
        fwd_precision = "ieee" if precision == "bf16_split_bwd" else precision
        combined_weight = down if inject is None else torch.cat((down, inject))
        p = combined_weight.shape[0]
        combined = _combined_parts(combined_weight, fwd_split)
        pad = combined[0].shape[0]
        assert pad == p or fwd_split
        up_parts = _weight_parts(up, fwd_split)
        z = x.new_empty((t, r), dtype=torch.float32)
        s = _empty_parts(x, (t, r), fwd_split)
        rstd = z.new_empty((t, n))
        post = z.new_empty((t, n) if inject is not None else (0,))
        mixed = x.new_empty((t, c))
        scratch = (min(t, cfg.fwd_chunk_size), width)
        normed_buf = _empty_parts(x, scratch, fwd_split)
        z2_buf = z.new_empty(scratch)
        for start in range(0, t, cfg.fwd_chunk_size):
            rows = slice(start, min(t, start + cfg.fwd_chunk_size))
            tc = rows.stop - start
            normed, z2 = _rows(normed_buf, slice(tc)), z2_buf[:tc]
            _grouped_rmsnorm_fwd_kernel[(triton.cdiv(tc, 4), n)](
                x[rows], weight, rstd[rows], *normed, tc, c, n, cfg.eps, 4, triton.next_power_of_2(c),
            )
            zu = _project(normed, _transpose(combined), fwd_precision, k_slices=_WIDE_K_SLICES)
            _hc_silu_inject_fwd_kernel[(triton.cdiv(tc * p, 256),)](
                zu, z[rows], *_rows(s, rows), post[rows], tc, r, p, pad, n, 256,
            )
            _project(_rows(s, rows), _transpose(up_parts), fwd_precision, z2)
            _hc_gate_mix_from_z2_fwd_kernel[(triton.cdiv(tc * c, 256),)](
                z2, *normed, mixed[rows], tc, c, n, 256,
            )
        if bwd_split and not fwd_split:
            up_parts = _weight_parts(up, True)
            combined = _combined_parts(combined_weight, True)
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(x, weight, *up_parts, *combined, z, *s, rstd, post)
        ctx.cfg, ctx.p = cfg, p
        ctx.dtypes = (down.dtype, up.dtype, inject.dtype if inject is not None else None)
        return mixed, post

    @staticmethod
    def backward(ctx, dmixed, dpost):
        x, weight, up_hi, up_lo, comb_hi, comb_lo, z, s_hi, s_lo, rstd, post = ctx.saved_tensors
        cfg, p = ctx.cfg, ctx.p
        n, c, r, precision = cfg.groups, cfg.channels, cfg.lowrank, cfg.dot_precision
        split_s = precision == "bf16_split_bwd"
        if split_s:
            precision = "bf16_split"
        split = precision == "bf16_split"
        pad, width = comb_hi.shape
        up, combined = (up_hi, up_lo), (comb_hi, comb_lo)
        dx = torch.empty_like(x)
        dweight = torch.zeros(width, device=weight.device, dtype=torch.float32)
        dw_up = torch.zeros_like(up_hi, dtype=torch.float32)
        dw_comb = torch.zeros_like(comb_hi, dtype=torch.float32)
        for start in range(0, x.shape[0], cfg.bwd_chunk_size):
            rows = slice(start, min(x.shape[0], start + cfg.bwd_chunk_size))
            xc, sc, rc = x[rows], _rows((s_hi, s_lo), rows), rstd[rows]
            t = xc.shape[0]
            normed = _empty_parts(x, (t, width), split)
            grid = (triton.cdiv(t * width, 256),)
            _normed[grid](xc, weight, rc, *normed, t, c, n, 256)
            ds = z[rows]
            du = z.new_empty((t, width))
            if dmixed is not None:
                yc = dmixed[rows]
                if split_s:
                    sc = _weight_parts(sc[0], True)
                # The t * width grid loads z2 and overwrites du at the same index per lane.
                z2 = _project(sc, _transpose(up), precision, du if split else None)
                dz = _empty_parts(x, (t, width), True) if split else (z2, None)
                _hc_gate_mul_mean_bwd_kernel[grid](yc, z2, *dz, *normed, du,
                                                  t, c, n, *yc.stride(), 256)
                _project(_transpose(dz), sc, precision, dw_up, accumulate=True)
                ds = _project(dz, up, precision, k_slices=_WIDE_K_SLICES)
                del dz, z2
            dcomb = _empty_parts(x, (t, pad), split)
            has_post = p > r and dpost is not None
            dp = dpost[rows] if has_post else post[rows]
            strides = dp.stride() if has_post else (0, 0)
            _hc_silu_inject_bwd_kernel[(triton.cdiv(t * pad, 256),)](
                z[rows], ds, post[rows], dp, *dcomb, t, r, p, pad, n, *strides,
                dmixed is not None, has_post, 256,
            )
            _project(_transpose(dcomb), normed, precision, dw_comb, accumulate=True)
            _project(dcomb, combined, precision, du, accumulate=dmixed is not None)
            partial = z.new_empty((triton.cdiv(t, 32), width))
            _grouped_rmsnorm_bwd_dx_dw_kernel[(partial.shape[0], n)](
                xc, weight, rc, du, dx[rows], partial, t, c, n, 32, 256, num_warps=4,
            )
            dweight.add_(partial.sum(dim=0))
        down_dtype, up_dtype, inject_dtype = ctx.dtypes
        dinject = dw_comb[r:p].to(inject_dtype) if inject_dtype is not None else None
        return (dx, dweight.reshape_as(weight).to(weight.dtype), dw_comb[:r].to(down_dtype),
                dw_up.to(up_dtype), dinject, None)


def hc_mix_inject(x, weight, w_down, w_up, w_inject, cfg: HCConfig):
    """Mix normalized streams and optionally return FP32 residual injection gates."""
    inputs = (x, weight, w_down, w_up, w_inject)
    if any(not v.is_contiguous() for v in inputs if v is not None):
        raise ValueError("4-HC requires contiguous inputs")
    if cfg.groups != 4:
        raise ValueError("4-HC requires four groups")
    if x.ndim != 2 or x.shape[1] != cfg.width or x.dtype != torch.bfloat16:
        raise ValueError("x must be BF16 [tokens, groups * channels]")
    if weight.numel() != cfg.width:
        raise ValueError("weight must have groups * channels elements")
    if w_down.shape != (cfg.lowrank, cfg.width):
        raise ValueError("w_down must have shape [lowrank, groups * channels]")
    if w_up.shape != (cfg.width, cfg.lowrank):
        raise ValueError("w_up must have shape [groups * channels, lowrank]")
    if w_inject is not None and w_inject.shape != (cfg.groups, cfg.width):
        raise ValueError("w_inject must have shape [groups, groups * channels]")
    precision = cfg.dot_precision
    if precision not in ("tf32", "ieee", "bf16_split", "bf16_split_bwd") or min(cfg.fwd_chunk_size, cfg.bwd_chunk_size) <= 0:
        raise ValueError("invalid dot precision or chunk size")
    if precision in ("ieee", "bf16_split_bwd") and os.environ.get("NVIDIA_TF32_OVERRIDE") not in (None, "", "0"):
        raise RuntimeError("4-HC IEEE precision requires NVIDIA_TF32_OVERRIDE to be unset or 0")
    if x.shape[0] == 0:
        # Connect the empty outputs to every input so parameter gradients are zero tensors.
        zero = sum(v.reshape(-1)[:0].float().sum() for v in inputs if v is not None)
        mixed = x[:, :cfg.channels] + zero.to(x.dtype)
        return mixed, zero.expand(0, cfg.groups) if w_inject is not None else None
    mixed, post = _HC.apply(*inputs, cfg)
    return mixed, post if w_inject is not None else None


def hc_combine(residual, block_output, h_post, n):
    """Inject the block output into each residual stream using its post gate."""
    if not isinstance(n, int) or isinstance(n, bool) or n <= 0 or residual.ndim != 2:
        raise ValueError("expected a positive stream count and residual [T, W]")
    t, width = residual.shape
    if width % n:
        raise ValueError("residual width must be divisible by the stream count")
    channels = width // n
    if block_output.shape != (t, channels) or h_post.shape != (t, n):
        raise ValueError("expected block_output [T, W/n] and h_post [T, n]")
    if block_output.device != residual.device or h_post.device != residual.device:
        raise ValueError("residual, block_output and h_post must share a device")
    # PyTorch handles 64-bit indexing and reduces broadcast gradients for both inputs.
    acc_dtype = torch.float64 if residual.dtype == torch.float64 else torch.float32
    streams = residual.reshape(t, n, channels).to(acc_dtype)
    update = block_output.to(acc_dtype)[:, None, :] * h_post.to(acc_dtype)[:, :, None]
    return (streams + update).reshape(t, width).to(residual.dtype)
