"""Chunked cuBLAS projections with fused stream normalization and gates."""
import os

import torch
import triton
import triton.language as tl

from .config import HCConfig


@triton.jit
def _sigmoid(x):
    return 1.0 / (1.0 + tl.exp(-x))


@triton.jit(do_not_specialize=["T"])
def _grouped_rmsnorm_fwd_kernel(X, WEIGHT, RSTD, U, T, C: tl.constexpr,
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
    tl.store(U + offset, x * rstd[:, None] * scale[None, :], mask)


@triton.jit(do_not_specialize=["T"])
def _hc_silu_inject_fwd_kernel(ZU, Z, S, POST, T, R: tl.constexpr,
                               P: tl.constexpr, N: tl.constexpr, BLOCK: tl.constexpr):
    pos = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    row, col = pos // P, pos % P
    z = tl.load(ZU + pos, row < T, 0) / N
    sig = _sigmoid(z)
    is_down = (row < T) & (col < R)
    tl.store(Z + row * R + col, z, is_down)
    tl.store(S + row * R + col, z * sig, is_down)
    if P > R:
        tl.store(POST + row * N + col - R, 2.0 * sig, (row < T) & (col >= R))


@triton.jit(do_not_specialize=["T"])
def _hc_gate_mix_from_z2_fwd_kernel(Z2, U, Y, T, C: tl.constexpr,
                                    N: tl.constexpr, BLOCK: tl.constexpr):
    pos = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    row, j = pos // C, pos % C
    mask = row < T
    total = tl.full((BLOCK,), 0, tl.float32)
    for stream in tl.static_range(N):
        offset = row * (N * C) + stream * C + j
        z = tl.load(Z2 + offset, mask, 0)
        normed = tl.load(U + offset, mask, 0)
        total += _sigmoid(z) * normed
    tl.store(Y + pos, (total / N).to(tl.bfloat16, fp_downcast_rounding="rtne"), mask)


@triton.jit(do_not_specialize=["T"])
def _normed(X, W, RSTD, O, T, C: tl.constexpr, N: tl.constexpr, BLOCK: tl.constexpr):
    pos = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    j = pos % (C * N)
    mask = pos < T * C * N
    x = tl.load(X + pos, mask=mask, other=0).to(tl.float32)
    scale = 1.0 + tl.load(W + j, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.load(RSTD + pos // C, mask=mask, other=0)
    tl.store(O + pos, x * rstd * scale, mask)


@triton.jit(do_not_specialize=["T"])
def _hc_gate_mul_mean_bwd_kernel(DY, Z2_DZ, U, DU, T, C: tl.constexpr,
                                 N: tl.constexpr, STRIDE_M: tl.constexpr,
                                 STRIDE_C: tl.constexpr, BLOCK: tl.constexpr):
    pos = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    row, j = pos // (C * N), (pos % (C * N)) % C
    mask = row < T
    dy = tl.load(DY + row * STRIDE_M + j * STRIDE_C, mask, 0).to(tl.float32) / N
    gate = _sigmoid(tl.load(Z2_DZ + pos, mask, 0))
    normed = tl.load(U + pos, mask, 0)
    du = dy * gate
    tl.store(Z2_DZ + pos, du * normed * (1.0 - gate), mask)
    tl.store(DU + pos, du, mask)


@triton.jit(do_not_specialize=["T"])
def _hc_silu_inject_bwd_kernel(Z, DS, POST, DPOST, DCOMB, T, R: tl.constexpr,
                              P: tl.constexpr, N: tl.constexpr, SH: tl.constexpr,
                              SC: tl.constexpr, HAS_MIXED: tl.constexpr,
                              HAS_POST: tl.constexpr, BLOCK: tl.constexpr):
    pos = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    row, col = pos // P, pos % P
    d = tl.full((BLOCK,), 0, tl.float32)
    if HAS_MIXED:
        down = (row < T) & (col < R)
        z = tl.load(Z + row * R + col, down, 0)
        ds = tl.load(DS + row * R + col, down, 0)
        sig = _sigmoid(z)
        d = ds * sig * (1.0 + z * (1.0 - sig)) / N
    if HAS_POST:
        inject = (row < T) & (col >= R)
        gate = 0.5 * tl.load(POST + row * N + col - R, inject, 0)
        dp = tl.load(DPOST + row * SH + (col - R) * SC, inject, 0)
        d = tl.where(col < R, d, 2.0 * dp * gate * (1.0 - gate) / N)
    tl.store(DCOMB + pos, d, row < T)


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
    previous = matmul.allow_tf32
    requested = precision == "tf32"
    if previous != requested:
        matmul.allow_tf32 = requested
    try:
        if accumulate:
            return out.addmm_(a, b)
        return torch.mm(a, b, out=out)
    finally:
        if previous != requested:
            matmul.allow_tf32 = previous


class _HC(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, down, up, inject, cfg):
        t, width = x.shape
        n, c, r = cfg.groups, cfg.channels, cfg.lowrank
        combined = down.float() if inject is None else torch.cat((down, inject)).float()
        up_f = up.float()
        p = combined.shape[0]
        z = combined.new_empty((t, r))
        s = torch.empty_like(z)
        rstd = combined.new_empty((t, n))
        post = combined.new_empty((t, n) if inject is not None else (0,))
        mixed = x.new_empty((t, c))
        scratch = (min(t, cfg.fwd_chunk_size), width)
        normed_buf = combined.new_empty(scratch)
        z2_buf = combined.new_empty(scratch)
        for start in range(0, t, cfg.fwd_chunk_size):
            rows = slice(start, min(t, start + cfg.fwd_chunk_size))
            tc = rows.stop - start
            normed, z2 = normed_buf[:tc], z2_buf[:tc]
            _grouped_rmsnorm_fwd_kernel[(triton.cdiv(tc, 4), n)](
                x[rows], weight, rstd[rows], normed, tc, c, n, cfg.eps, 4, triton.next_power_of_2(c),
            )
            zu = _mm(normed, combined.T, cfg.dot_precision)
            _hc_silu_inject_fwd_kernel[(triton.cdiv(tc * p, 256),)](
                zu, z[rows], s[rows], post[rows], tc, r, p, n, 256,
            )
            _mm(s[rows], up_f.T, cfg.dot_precision, z2)
            _hc_gate_mix_from_z2_fwd_kernel[(triton.cdiv(tc * c, 256),)](
                z2, normed, mixed[rows], tc, c, n, 256,
            )
        ctx.set_materialize_grads(False)
        ctx.save_for_backward(x, weight, up_f, combined, z, s, rstd, post)
        ctx.cfg = cfg
        ctx.dtypes = (down.dtype, up.dtype, inject.dtype if inject is not None else None)
        return mixed, post

    @staticmethod
    def backward(ctx, dmixed, dpost):
        x, weight, up, combined, z, s, rstd, post = ctx.saved_tensors
        cfg = ctx.cfg
        n, c, r, precision = cfg.groups, cfg.channels, cfg.lowrank, cfg.dot_precision
        p, width = combined.shape
        dx = torch.empty_like(x)
        dweight = torch.zeros(width, device=weight.device, dtype=torch.float32)
        dw_up = torch.zeros_like(up)
        dw_comb = torch.zeros_like(combined)
        for start in range(0, x.shape[0], cfg.bwd_chunk_size):
            rows = slice(start, min(x.shape[0], start + cfg.bwd_chunk_size))
            xc, sc, rc = x[rows], s[rows], rstd[rows]
            t = xc.shape[0]
            normed = up.new_empty((t, width))
            grid = (triton.cdiv(t * width, 256),)
            _normed[grid](xc, weight, rc, normed, t, c, n, 256)
            ds = z[rows]
            du = up.new_empty((t, width))
            if dmixed is not None:
                yc = dmixed[rows]
                z2_dz = _mm(sc, up.T, precision)
                _hc_gate_mul_mean_bwd_kernel[grid](yc, z2_dz, normed, du, t, c, n, *yc.stride(), 256)
                _mm(z2_dz.T, sc, precision, dw_up, accumulate=True)
                ds = _mm(z2_dz, up, precision)
                del z2_dz
            dcomb = up.new_empty((t, p))
            has_post = p > r and dpost is not None
            dp = dpost[rows] if has_post else post[rows]
            strides = dp.stride() if has_post else (0, 0)
            _hc_silu_inject_bwd_kernel[(triton.cdiv(t * p, 256),)](
                z[rows], ds, post[rows], dp, dcomb, t, r, p, n, *strides, dmixed is not None, has_post, 256,
            )
            _mm(dcomb.T, normed, precision, dw_comb, accumulate=True)
            _mm(dcomb, combined, precision, du, accumulate=dmixed is not None)
            partial = up.new_empty((triton.cdiv(t, 32), width))
            _grouped_rmsnorm_bwd_dx_dw_kernel[(partial.shape[0], n)](
                xc, weight, rc, du, dx[rows], partial, t, c, n, 32, 256, num_warps=4,
            )
            dweight.add_(partial.sum(dim=0))
        down_dtype, up_dtype, inject_dtype = ctx.dtypes
        dinject = dw_comb[r:].to(inject_dtype) if inject_dtype is not None else None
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
    if cfg.dot_precision not in ("tf32", "ieee") or min(cfg.fwd_chunk_size, cfg.bwd_chunk_size) <= 0:
        raise ValueError("invalid dot precision or chunk size")
    if cfg.dot_precision == "ieee" and os.environ.get("NVIDIA_TF32_OVERRIDE") not in (None, "", "0"):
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
