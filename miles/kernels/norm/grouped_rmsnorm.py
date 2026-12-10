"""Grouped RMSNorm over n groups of C channels per token (Triton). grouped_rmsnorm_fwd launches the
forward; the backward kernel is launched inside the callers' autograd functions, fused with their grids."""

import torch
import triton
import triton.language as tl


def block_c(C: int) -> int:
    return triton.next_power_of_2(C)


@triton.jit(do_not_specialize=["T"])
def grouped_rmsnorm_fwd_kernel(
    x_ptr,
    w_ptr,
    normed_ptr,  # fp32 out [T, n*C]
    rstd_ptr,  # fp32 out [T, n]
    T,
    N: tl.constexpr,  # streams
    C: tl.constexpr,  # per-stream hidden
    EPS: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    t = pid // N
    c = pid % N
    if t >= T:
        return
    offs = tl.arange(0, BLOCK_C)
    mask = offs < C
    base = t * (N * C) + c * C
    x = tl.load(x_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=0) / C
    rstd = 1.0 / tl.sqrt(var + EPS)
    w = tl.load(w_ptr + c * C + offs, mask=mask, other=0.0).to(tl.float32)
    tl.store(normed_ptr + base + offs, x * rstd * (1.0 + w), mask=mask)
    tl.store(rstd_ptr + t * N + c, rstd)


@triton.jit(do_not_specialize=["T"])
def grouped_rmsnorm_bwd_kernel(
    x_ptr,
    w_ptr,
    rstd_ptr,
    dnormed_ptr,  # fp32 in [T, n*C]
    dx_ptr,  # out, x dtype
    T,
    N: tl.constexpr,
    C: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    t = pid // N
    c = pid % N
    if t >= T:
        return
    offs = tl.arange(0, BLOCK_C)
    mask = offs < C
    base = t * (N * C) + c * C
    x = tl.load(x_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + c * C + offs, mask=mask, other=0.0).to(tl.float32)
    dy = tl.load(dnormed_ptr + base + offs, mask=mask, other=0.0)
    rstd = tl.load(rstd_ptr + t * N + c)
    g = dy * (1.0 + w)
    dot = tl.sum(g * x, axis=0)
    dx = rstd * g - x * (rstd * rstd * rstd) * (dot / C)
    tl.store(dx_ptr + base + offs, dx.to(dx_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["T"])
def grouped_rmsnorm_recompute_kernel(
    x_ptr,
    w_ptr,
    rstd_ptr,  # fp32 [T, n]
    normed_ptr,  # fp32 out [T, n*C]
    T,
    N: tl.constexpr,
    C: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Recompute fp32 grouped Gemma RMSNorm from saved ``rstd`` without re-reducing variance."""
    pid = tl.program_id(0).to(tl.int64)
    t = pid // N
    c = pid % N
    if t >= T:
        return
    offs = tl.arange(0, BLOCK_C)
    mask = offs < C
    base = t * (N * C) + c * C
    x = tl.load(x_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(w_ptr + c * C + offs, mask=mask, other=0.0).to(tl.float32)
    rstd = tl.load(rstd_ptr + t * N + c).to(tl.float32)
    tl.store(normed_ptr + base + offs, x * rstd * (1.0 + w), mask=mask)


@triton.jit(do_not_specialize=["T", "chunk_size"])
def grouped_rmsnorm_bwd_dx_dw_kernel(
    x_ptr,
    w_ptr,
    rstd_ptr,
    dnormed_ptr,  # fp32/bf16 [T, n*C]
    dx_ptr,  # out, x dtype [T, n*C]
    partial_dw_ptr,  # fp32 out [num_chunks, n*C]
    T,
    chunk_size,
    N: tl.constexpr,
    C: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Single-pass grouped RMSNorm backward producing ``dx`` and deterministic partial ``dweight``."""
    pid_chunk = tl.program_id(0).to(tl.int64)
    c = tl.program_id(1).to(tl.int64)
    chunk64 = chunk_size + tl.zeros((), dtype=tl.int64)
    t_total = T + tl.zeros((), dtype=tl.int64)
    t_start = pid_chunk * chunk64
    t_end = tl.minimum(t_start + chunk64, t_total)
    offs = tl.arange(0, BLOCK_C)
    mask = offs < C
    w_offs = c * C + offs
    w = tl.load(w_ptr + w_offs, mask=mask, other=0.0).to(tl.float32)
    one_plus_w = 1.0 + w
    dw_acc = tl.zeros([BLOCK_C], dtype=tl.float32)
    for t in range(t_start, t_end):
        base = t * (N * C) + c * C
        x = tl.load(x_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(dnormed_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
        r = tl.load(rstd_ptr + t * N + c).to(tl.float32)
        dw_acc += dy * (x * r)
        g = dy * one_plus_w
        dot = tl.sum(g * x, axis=0)
        dx = r * g - x * (r * r * r) * (dot / C)
        tl.store(dx_ptr + base + offs, dx.to(dx_ptr.dtype.element_ty), mask=mask)
    tl.store(partial_dw_ptr + pid_chunk * (N * C) + w_offs, dw_acc, mask=mask)


@triton.jit(do_not_specialize=["num_chunks"])
def _reduce_partial_dw_kernel(
    partial_dw_ptr,  # fp32 [num_chunks, W]
    dw_ptr,  # weight dtype or fp32 acc [W]
    num_chunks,
    W: tl.constexpr,
    BLOCK_W: tl.constexpr,
    ADD: tl.constexpr = False,
):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * BLOCK_W + tl.arange(0, BLOCK_W)
    mask = offs < W
    if ADD:
        acc = tl.load(dw_ptr + offs, mask=mask, other=0.0).to(tl.float32)
    else:
        acc = tl.zeros([BLOCK_W], dtype=tl.float32)
    k_start = tl.zeros((), dtype=tl.int64)
    k_end = num_chunks + tl.zeros((), dtype=tl.int64)
    for k in range(k_start, k_end):
        acc += tl.load(partial_dw_ptr + k * W + offs, mask=mask, other=0.0)
    tl.store(dw_ptr + offs, acc.to(dw_ptr.dtype.element_ty), mask=mask)


def _validate_grouped_rmsnorm(x2d: torch.Tensor, weight: torch.Tensor, n: int) -> tuple[int, int, int]:
    if n <= 0:
        raise ValueError(f"Expected positive group count n, got {n}")
    if x2d.ndim != 2:
        raise ValueError(f"Expected 2D input x2d, got shape {tuple(x2d.shape)}")
    T, W = x2d.shape
    if W % n != 0:
        raise ValueError(f"Input width {W} must be divisible by n={n}")
    if weight.ndim != 1 or weight.shape[0] != W:
        raise ValueError(f"Expected 1D weight of shape ({W},), got {tuple(weight.shape)}")
    return T, W, W // n


def grouped_rmsnorm_fwd(
    x2d: torch.Tensor,
    weight: torch.Tensor,
    n: int,
    eps: float,
    *,
    normed_out: torch.Tensor | None = None,
    rstd_out: torch.Tensor | None = None,
):
    T, W, C = _validate_grouped_rmsnorm(x2d, weight, n)
    x2d = x2d.contiguous()
    weight = weight.contiguous()
    normed = torch.empty(T, W, dtype=torch.float32, device=x2d.device) if normed_out is None else normed_out
    rstd = torch.empty(T, n, dtype=torch.float32, device=x2d.device) if rstd_out is None else rstd_out
    if T > 0:
        grouped_rmsnorm_fwd_kernel[(T * n,)](x2d, weight, normed, rstd, T, N=n, C=C, EPS=eps, BLOCK_C=block_c(C))
    return normed, rstd


def grouped_rmsnorm_recompute(
    x2d: torch.Tensor,
    weight: torch.Tensor,
    rstd: torch.Tensor,
    n: int,
    *,
    out: torch.Tensor | None = None,
):
    """Recompute fp32 ``normed`` from saved ``rstd`` (skips variance reduction and rsqrt)."""
    T, W, C = _validate_grouped_rmsnorm(x2d, weight, n)
    if rstd.shape != (T, n):
        raise ValueError(f"Expected rstd of shape ({T}, {n}), got {tuple(rstd.shape)}")
    x2d = x2d.contiguous()
    weight = weight.contiguous()
    rstd = rstd.contiguous()
    normed = torch.empty(T, W, dtype=torch.float32, device=x2d.device) if out is None else out
    if T > 0:
        grouped_rmsnorm_recompute_kernel[(T * n,)](x2d, weight, rstd, normed, T, N=n, C=C, BLOCK_C=block_c(C))
    return normed


def grouped_rmsnorm_bwd_dx_dw(
    x2d: torch.Tensor,
    weight: torch.Tensor,
    rstd: torch.Tensor,
    dnormed: torch.Tensor,
    n: int,
    *,
    dx_out: torch.Tensor | None = None,
    partial_dw_buf: torch.Tensor | None = None,
    dweight_acc: torch.Tensor | None = None,
):
    """Fused grouped RMSNorm backward computing ``(dx, dweight)`` in one pass over ``x2d`` and ``dnormed``."""
    T, W, C = _validate_grouped_rmsnorm(x2d, weight, n)
    if rstd.shape != (T, n):
        raise ValueError(f"Expected rstd of shape ({T}, {n}), got {tuple(rstd.shape)}")
    if dnormed.shape != (T, W):
        raise ValueError(f"Expected dnormed of shape ({T}, {W}), got {tuple(dnormed.shape)}")
    x2d = x2d.contiguous()
    weight = weight.contiguous()
    rstd = rstd.contiguous()
    dnormed = dnormed.contiguous()
    dx = torch.empty_like(x2d) if dx_out is None else dx_out
    if T == 0:
        return dx, (dweight_acc if dweight_acc is not None else torch.zeros_like(weight))
    max_chunks = max(1, 1024 // max(n, 1))
    chunk_size = max(32, triton.cdiv(T, max_chunks))
    num_chunks = triton.cdiv(T, chunk_size)
    partial_dw = (
        torch.empty(num_chunks, W, dtype=torch.float32, device=x2d.device)
        if partial_dw_buf is None
        else partial_dw_buf[:num_chunks]
    )
    grouped_rmsnorm_bwd_dx_dw_kernel[(num_chunks, n)](
        x2d, weight, rstd, dnormed, dx, partial_dw, T, chunk_size, N=n, C=C, BLOCK_C=block_c(C)
    )
    if dweight_acc is not None:
        block_w = min(1024, max(64, triton.next_power_of_2(W)))
        _reduce_partial_dw_kernel[(triton.cdiv(W, block_w),)](
            partial_dw, dweight_acc, num_chunks, W=W, BLOCK_W=block_w, ADD=True, num_warps=4
        )
        return dx, dweight_acc
    if num_chunks == 1:
        dweight = partial_dw.squeeze(0).to(weight.dtype, copy=(weight.dtype == torch.float32))
    else:
        dweight = torch.empty_like(weight)
        block_w = min(1024, max(64, triton.next_power_of_2(W)))
        _reduce_partial_dw_kernel[(triton.cdiv(W, block_w),)](
            partial_dw, dweight, num_chunks, W=W, BLOCK_W=block_w, ADD=False, num_warps=4
        )
    return dx, dweight
