"""Triton hyper-connection kernels for Qwen3.8-Next (Qwen4Exp).

Every reduction and elementwise step runs in fp32, with one cast onto the output dtype
at the end. Token indices are promoted before multiplying by the stream width:
long sequences can exceed 2**31 elements even when the token count fits in int32.
"""

import ctypes
from contextlib import nullcontext
from functools import cache

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

from miles.kernels.norm.grouped_rmsnorm import (
    block_c,
    grouped_rmsnorm_bwd_dx_dw,
    grouped_rmsnorm_bwd_kernel,
    grouped_rmsnorm_fwd,
    grouped_rmsnorm_recompute,
)


@triton.jit(do_not_specialize=["T"])
def _gate_mul_mean_fwd_kernel(
    gate_ptr,  # fp32 [T, n*C]
    normed_ptr,  # fp32 [T, n*C]
    out_ptr,  # out dtype [T, C]
    T,
    N: tl.constexpr,
    C: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    if t >= T:
        return
    offs = tl.arange(0, BLOCK_C)
    mask = offs < C
    acc = tl.zeros([BLOCK_C], dtype=tl.float32)
    for c in tl.static_range(N):
        base = t * (N * C) + c * C
        g = tl.load(gate_ptr + base + offs, mask=mask, other=0.0)
        nrm = tl.load(normed_ptr + base + offs, mask=mask, other=0.0)
        acc += g * nrm
    acc = acc / N
    tl.store(out_ptr + t * C + offs, acc.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["T"])
def _gate_mul_mean_bwd_kernel(
    dmixed_ptr,  # fp32 [T, C]
    gate_ptr,
    normed_ptr,
    dgate_ptr,  # fp32 out [T, n*C]
    dnormed_ptr,  # fp32 out [T, n*C] (mix contribution only)
    T,
    N: tl.constexpr,
    C: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    if t >= T:
        return
    offs = tl.arange(0, BLOCK_C)
    mask = offs < C
    dm = tl.load(dmixed_ptr + t * C + offs, mask=mask, other=0.0) / N
    for c in tl.static_range(N):
        base = t * (N * C) + c * C
        g = tl.load(gate_ptr + base + offs, mask=mask, other=0.0)
        nrm = tl.load(normed_ptr + base + offs, mask=mask, other=0.0)
        tl.store(dgate_ptr + base + offs, dm * nrm, mask=mask)
        tl.store(dnormed_ptr + base + offs, dm * g, mask=mask)


@triton.jit(do_not_specialize=["T"])
def _sigmoid_gate_mul_mean_fwd_kernel(
    z2_ptr,  # fp32/bf16 [T, n*C] (pre-sigmoid up-projection logits)
    normed_ptr,  # fp32 [T, n*C]
    out_ptr,  # out dtype [T, C]
    T,
    N: tl.constexpr,
    C: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Fused ``mean_c(sigmoid(z2_c) * normed_c)`` without materializing fp32 ``gate``."""
    t = tl.program_id(0).to(tl.int64)
    if t >= T:
        return
    offs = tl.arange(0, BLOCK_C)
    mask = offs < C
    acc = tl.zeros([BLOCK_C], dtype=tl.float32)
    for c in tl.static_range(N):
        base = t * (N * C) + c * C
        z2 = tl.load(z2_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
        nrm = tl.load(normed_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
        g = tl.sigmoid(z2)
        acc += g * nrm
    acc = acc / N
    tl.store(out_ptr + t * C + offs, acc.to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["T"])
def _sigmoid_gate_mul_mean_bwd_kernel(
    dmixed_ptr,  # any dtype [T, C] (cast on load)
    z2_ptr,  # fp32/bf16 [T, n*C] (pre-sigmoid)
    normed_ptr,  # fp32 [T, n*C]
    dz2_ptr,  # fp32 out [T, n*C] (may safely alias z2_ptr when fp32)
    dnormed_ptr,  # fp32 out [T, n*C]
    T,
    N: tl.constexpr,
    C: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Fused ``sigmoid + gate_mul_mean_bwd + dsigmoid`` eliminating 5x [T, n*C] HBM passes."""
    t = tl.program_id(0).to(tl.int64)
    if t >= T:
        return
    offs = tl.arange(0, BLOCK_C)
    mask = offs < C
    dm = tl.load(dmixed_ptr + t * C + offs, mask=mask, other=0.0).to(tl.float32) / N
    for c in tl.static_range(N):
        base = t * (N * C) + c * C
        z2 = tl.load(z2_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
        nrm = tl.load(normed_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
        g = tl.sigmoid(z2)
        dz2 = (dm * nrm) * g * (1.0 - g)
        tl.store(dz2_ptr + base + offs, dz2, mask=mask)
        tl.store(dnormed_ptr + base + offs, dm * g, mask=mask)


@triton.jit
def _pack_down_inject_w_fp32_kernel(
    w_down_ptr,  # [R, W]
    w_inject_ptr,  # [N, W] (unused when HAS_INJECT=False)
    out_ptr,  # fp32 [R_PAD, W]
    R: tl.constexpr,
    N: tl.constexpr,
    W: tl.constexpr,
    R_PAD: tl.constexpr,
    HAS_INJECT: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    """Pack and cast ``[w_down; w_inject; zero_pad]`` into a 16-aligned fp32 matrix."""
    row = tl.program_id(0).to(tl.int64)
    col_blk = tl.program_id(1).to(tl.int64)
    if row >= R_PAD:
        return
    offs = col_blk * BLOCK_W + tl.arange(0, BLOCK_W)
    mask = offs < W
    out_row = out_ptr + row * W + offs
    if row < R:
        val = tl.load(w_down_ptr + row * W + offs, mask=mask, other=0.0).to(tl.float32)
    else:
        if HAS_INJECT:
            if row < R + N:
                val = tl.load(w_inject_ptr + (row - R) * W + offs, mask=mask, other=0.0).to(tl.float32)
            else:
                val = tl.zeros([BLOCK_W], dtype=tl.float32)
        else:
            val = tl.zeros([BLOCK_W], dtype=tl.float32)
    tl.store(out_row, val, mask=mask)


@triton.jit(do_not_specialize=["T"])
def _hc_down_act_inject_fwd_kernel(
    raw_ptr,  # fp32/bf16 [T, R_PAD]
    z1_ptr,  # fp32 [T, R]
    s1_ptr,  # fp32 [T, R]
    sig_u_ptr,  # fp32 [T, N] (unused when HAS_INJECT=False)
    h_post_ptr,  # fp32 [T, N] (unused when HAS_INJECT=False)
    T,
    R: tl.constexpr,
    R_PAD: tl.constexpr,
    N: tl.constexpr,
    HAS_INJECT: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Fused ``z1 = raw[:, :R] / N``, ``s1 = silu(z1)``, and optional ``h_post = 2*sigmoid(raw[:, R:R+N] / N)``."""
    t = tl.program_id(0).to(tl.int64)
    if t >= T:
        return
    raw_base = t * R_PAD
    z_base = t * R
    for r_start in tl.static_range(0, R, BLOCK_R):
        offs_r = r_start + tl.arange(0, BLOCK_R)
        r_mask = offs_r < R
        z1 = tl.load(raw_ptr + raw_base + offs_r, mask=r_mask, other=0.0).to(tl.float32) / N
        s1 = z1 * tl.sigmoid(z1)
        tl.store(z1_ptr + z_base + offs_r, z1, mask=r_mask)
        tl.store(s1_ptr + z_base + offs_r, s1, mask=r_mask)
    if HAS_INJECT:
        offs_n = tl.arange(0, BLOCK_N)
        n_mask = offs_n < N
        u = tl.load(raw_ptr + raw_base + R + offs_n, mask=n_mask, other=0.0).to(tl.float32) / N
        sig_u = tl.sigmoid(u)
        tl.store(sig_u_ptr + t * N + offs_n, sig_u, mask=n_mask)
        tl.store(h_post_ptr + t * N + offs_n, 2.0 * sig_u, mask=n_mask)


@triton.jit(do_not_specialize=["T"])
def _hc_silu_inject_bwd_kernel(
    ds1_ptr,  # fp32 [T, R]
    z1_ptr,  # fp32 [T, R]
    dh_post_ptr,  # any dtype [T, N] (unused when HAS_INJECT=False)
    sig_u_ptr,  # fp32 [T, N] (unused when HAS_INJECT=False)
    out_ptr,  # fp32 [T, R_PAD] = [dz1, du, zero_pad]
    T,
    R: tl.constexpr,
    R_VALID: tl.constexpr,
    R_PAD: tl.constexpr,
    N: tl.constexpr,
    HAS_INJECT: tl.constexpr,
    BLOCK_R: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Fused SiLU backward (/ N) + inject-gate sigmoid backward (/ N) + 16-aligned zero-pad."""
    t = tl.program_id(0).to(tl.int64)
    if t >= T:
        return
    z_base = t * R
    out_base = t * R_PAD
    for r_start in tl.static_range(0, R, BLOCK_R):
        offs_r = r_start + tl.arange(0, BLOCK_R)
        r_mask = offs_r < R
        ds1 = tl.load(ds1_ptr + z_base + offs_r, mask=r_mask, other=0.0).to(tl.float32)
        z1 = tl.load(z1_ptr + z_base + offs_r, mask=r_mask, other=0.0).to(tl.float32)
        sig_z1 = tl.sigmoid(z1)
        dz1 = (ds1 * sig_z1 * (1.0 + z1 * (1.0 - sig_z1))) / N
        tl.store(out_ptr + out_base + offs_r, dz1, mask=r_mask)
    if HAS_INJECT:
        offs_n = tl.arange(0, BLOCK_N)
        n_mask = offs_n < N
        dhp = tl.load(dh_post_ptr + t * N + offs_n, mask=n_mask, other=0.0).to(tl.float32)
        sig_u = tl.load(sig_u_ptr + t * N + offs_n, mask=n_mask, other=0.0).to(tl.float32)
        du = (dhp * 2.0 * sig_u * (1.0 - sig_u)) / N
        tl.store(out_ptr + out_base + R + offs_n, du, mask=n_mask)
    if R_PAD > R_VALID:
        offs_p = tl.arange(0, 16)
        p_mask = offs_p < (R_PAD - R_VALID)
        tl.store(out_ptr + out_base + R_VALID + offs_p, tl.zeros([16], dtype=tl.float32), mask=p_mask)


@triton.jit(do_not_specialize=["T"])
def _combine_fwd_kernel(
    res_ptr,  # bf16 [T, n*C]
    y_ptr,  # bf16 [T, C]
    hpost_ptr,  # fp32/bf16 [T, n]
    out_ptr,  # res dtype [T, n*C]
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
    r = tl.load(res_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
    y = tl.load(y_ptr + t * C + offs, mask=mask, other=0.0).to(tl.float32)
    a = tl.load(hpost_ptr + t * N + c).to(tl.float32)
    tl.store(out_ptr + base + offs, (r + a * y).to(out_ptr.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["T"])
def _combine_bwd_kernel(
    dout_ptr,  # bf16 [T, n*C] (incoming grad, cast on load)
    y_ptr,  # bf16 [T, C]
    hpost_ptr,  # fp32/bf16 [T, n]
    dy_ptr,  # out y dtype [T, C]
    dhpost_ptr,  # fp32 out [T, n]
    T,
    N: tl.constexpr,
    C: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    if t >= T:
        return
    offs = tl.arange(0, BLOCK_C)
    mask = offs < C
    y = tl.load(y_ptr + t * C + offs, mask=mask, other=0.0).to(tl.float32)
    dy = tl.zeros([BLOCK_C], dtype=tl.float32)
    for c in tl.static_range(N):
        base = t * (N * C) + c * C
        do = tl.load(dout_ptr + base + offs, mask=mask, other=0.0).to(tl.float32)
        a = tl.load(hpost_ptr + t * N + c).to(tl.float32)
        dy += a * do
        tl.store(dhpost_ptr + t * N + c, tl.sum(do * y, axis=0))
    tl.store(dy_ptr + t * C + offs, dy.to(dy_ptr.dtype.element_ty), mask=mask)


# PyTorch's allow_tf32 / fp32_precision setting is process-wide. Passing explicit
# CUBLAS_COMPUTE_32F_PEDANTIC keeps HC FP32 GEMMs strict IEEE regardless of ambient TF32.
_CUBLAS_COMPUTE_32F_PEDANTIC = 69
_CUDA_R_32F = 0


@cache
def _cublas_gemm():
    cuda_ver = getattr(torch.version, "cuda", None)
    if not cuda_ver or getattr(torch.version, "hip", None) is not None:
        return None
    try:
        library = ctypes.CDLL(f"libcublas.so.{cuda_ver.split('.')[0]}")
        pointer = ctypes.c_void_p
        integer = ctypes.c_int
        gemm = library.cublasGemmEx
        gemm.restype = integer
        gemm.argtypes = [
            pointer, integer, integer, integer, integer, integer,
            pointer, pointer, integer, integer, pointer, integer, integer,
            pointer, pointer, integer, integer, integer, integer,
        ]
        pointer_mode = library.cublasGetPointerMode_v2
        pointer_mode.argtypes = [pointer, ctypes.POINTER(integer)]
        pointer_mode.restype = integer
        return gemm, pointer_mode
    except OSError:
        return None


def _blas_operand(matrix):
    if matrix.stride(1) == 1 and matrix.stride(0) >= matrix.size(1):
        return matrix, 0, matrix.stride(0)
    if matrix.stride(0) == 1 and matrix.stride(1) >= matrix.size(0):
        return matrix, 1, matrix.stride(1)
    return matrix.contiguous(), 0, matrix.size(1)


def _ieee_fp32_mm(left, right, *, out=None, beta: float = 0.0):
    def _fallback():
        if out is None:
            return torch.matmul(left, right)
        if beta == 0.0:
            if torch.is_autocast_enabled("cuda"):
                return out.copy_(torch.matmul(left, right))
            return torch.matmul(left, right, out=out)
        if torch.is_autocast_enabled("cuda"):
            prod = torch.matmul(left, right)
            return out.add_(prod) if beta == 1.0 else out.mul_(beta).add_(prod)
        if out.is_contiguous() and out.dtype == left.dtype == right.dtype:
            return out.addmm_(left, right, beta=beta, alpha=1.0)
        prod = torch.matmul(left, right)
        return out.add_(prod) if beta == 1.0 else out.mul_(beta).add_(prod)

    loaded = _cublas_gemm()
    if loaded is None or not (
        left.is_cuda
        and right.device == left.device
        and left.dtype == right.dtype == torch.float32
        and left.ndim == right.ndim == 2
        and left.numel()
        and right.numel()
        and left.size(1) == right.size(0)
        and not torch.is_autocast_enabled("cuda")
        and not (torch.is_grad_enabled() and (left.requires_grad or right.requires_grad))
    ):
        return _fallback()
    m, k = left.shape
    n = right.size(1)
    if out is not None:
        if not (
            out.is_cuda
            and out.device == left.device
            and out.dtype == torch.float32
            and out.ndim == 2
            and out.shape == (m, n)
            and out.is_contiguous()
            and out.data_ptr() != left.data_ptr()
            and out.data_ptr() != right.data_ptr()
            and not (torch.is_grad_enabled() and out.requires_grad)
        ):
            return _fallback()
        result = out
    else:
        result = left.new_empty((m, n))
    left, trans_left, ld_left = _blas_operand(left)
    right, trans_right, ld_right = _blas_operand(right)
    if max(m, n, k, ld_left, ld_right) > 2**31 - 1:
        return _fallback()
    gemm, get_pointer_mode = loaded
    with torch.cuda.device_of(left):
        handle = torch.cuda.current_blas_handle()
        mode = ctypes.c_int()
        if get_pointer_mode(handle, ctypes.byref(mode)) or mode.value != 0:
            return _fallback()
        alpha_c, beta_c = ctypes.c_float(1.0), ctypes.c_float(float(beta))
        # cuBLAS is column-major: C.T = B.T @ A.T + beta * C.T.
        status = gemm(
            handle,
            trans_right,
            trans_left,
            n,
            m,
            k,
            ctypes.byref(alpha_c),
            right.data_ptr(),
            _CUDA_R_32F,
            ld_right,
            left.data_ptr(),
            _CUDA_R_32F,
            ld_left,
            ctypes.byref(beta_c),
            result.data_ptr(),
            _CUDA_R_32F,
            n,
            _CUBLAS_COMPUTE_32F_PEDANTIC,
            -1,
        )
        if status:
            raise RuntimeError(f"HC cublasGemmEx failed with status {status}")
    return result


@triton.jit(do_not_specialize=["M"])
def _hc_mm_tf32x3_kernel(
    a_ptr,
    b_ptr,
    out_ptr,
    M,
    N,
    K,
    AM,
    AK,
    BK,
    BN,
    OM,
    ON,
    USE_INT64_IDX: tl.constexpr,
    EVEN_K: tl.constexpr,
    A_ROW_MAJOR: tl.constexpr,
    A_COL_MAJOR: tl.constexpr,
    B_ROW_MAJOR: tl.constexpr,
    B_COL_MAJOR: tl.constexpr,
    O_ROW_MAJOR: tl.constexpr,
    TM: tl.constexpr,
    TN: tl.constexpr,
    TK: tl.constexpr,
):
    """Dynamic-M TF32x3 FP32 GEMM (compile-time unit-stride + EVEN_K cp.async, int64 fallback >2^31)."""
    if USE_INT64_IDX:
        rows = tl.program_id(0).to(tl.int64) * TM + tl.arange(0, TM).to(tl.int64)
        cols = tl.program_id(1).to(tl.int64) * TN + tl.arange(0, TN).to(tl.int64)
        ks = tl.arange(0, TK).to(tl.int64)
    else:
        rows = tl.program_id(0) * TM + tl.arange(0, TM)
        cols = tl.program_id(1) * TN + tl.arange(0, TN)
        ks = tl.arange(0, TK)
    row_mask = rows < M
    col_mask = cols < N
    acc = tl.zeros((TM, TN), dtype=tl.float32)
    n_k = tl.cdiv(K, TK)
    for base in range(0, n_k):
        if USE_INT64_IDX:
            kk = ks + (tl.zeros((), dtype=tl.int64) + base) * TK
        else:
            kk = base * TK + ks
        if A_ROW_MAJOR:
            a_ptrs = a_ptr + rows[:, None] * AM + kk[None, :]
        elif A_COL_MAJOR:
            a_ptrs = a_ptr + rows[:, None] + kk[None, :] * AK
        else:
            a_ptrs = a_ptr + rows[:, None] * AM + kk[None, :] * AK
        if B_ROW_MAJOR:
            b_ptrs = b_ptr + kk[:, None] * BK + cols[None, :]
        elif B_COL_MAJOR:
            b_ptrs = b_ptr + kk[:, None] + cols[None, :] * BN
        else:
            b_ptrs = b_ptr + kk[:, None] * BK + cols[None, :] * BN
        if EVEN_K:
            aa = tl.load(a_ptrs, mask=row_mask[:, None], other=0.0)
            bb = tl.load(b_ptrs, mask=col_mask[None, :], other=0.0)
        else:
            k_mask = kk < K
            aa = tl.load(a_ptrs, mask=row_mask[:, None] & k_mask[None, :], other=0.0)
            bb = tl.load(b_ptrs, mask=k_mask[:, None] & col_mask[None, :], other=0.0)
        acc = tl.dot(aa, bb, acc, input_precision="tf32x3")
    if O_ROW_MAJOR:
        ptrs = out_ptr + rows[:, None] * OM + cols[None, :]
    else:
        ptrs = out_ptr + rows[:, None] * OM + cols[None, :] * ON
    tl.store(ptrs, acc, mask=row_mask[:, None] & col_mask[None, :])


def _resolve_hc_gemm_precision(gemm_precision: str, device: torch.device) -> str:
    prec = gemm_precision.strip().lower()
    if prec == "auto":
        is_sm90 = (
            device.type == "cuda"
            and bool(getattr(torch.version, "cuda", None))
            and getattr(torch.version, "hip", None) is None
            and torch.cuda.get_device_capability(device) == (9, 0)
        )
        return "tf32x3" if is_sm90 else "fp32"
    if prec not in ("fp32", "tf32x3"):
        raise ValueError(f"Unsupported gemm_precision={gemm_precision!r}; expected 'auto', 'fp32', or 'tf32x3'")
    return prec


def _hc_gemm(
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
    add: bool = False,
    precision: str = "fp32",
) -> torch.Tensor:
    """Unified FP32 HC GEMM: strict per-op cuBLAS IEEE FP32 or SM90 hybrid TF32x3."""
    m, k = a.shape
    n = b.shape[1]
    if out is None:
        out = torch.empty((m, n), device=a.device, dtype=torch.float32)
    if m == 0 or n == 0:
        return out
    if k == 0:
        if not add:
            out.zero_()
        return out
    if not a.is_cuda or a.dtype != torch.float32 or b.dtype != torch.float32:
        return out.add_(torch.matmul(a, b)) if add else torch.matmul(a, b, out=out)

    # Route fp32 mode, rank-4, and all beta=1 accum GEMMs (dw_up, dw_down_inj, dnormed) to strict IEEE cuBLAS.
    if precision == "fp32" or k <= 4 or add:
        return _ieee_fp32_mm(a, b, out=out, beta=1.0 if add else 0.0)

    if m < 64 or n <= 16:
        tm, tn, tk = (32 if m < 64 else 64), (16 if n <= 16 else 64), 32
    elif n > k:
        tm, tn, tk = 128, 64, 32
    elif a.stride(1) == 1 and b.stride(1) == 1 and k > n:
        tm, tn, tk = 128, 32, 64
    else:
        tm, tn, tk = 64, (32 if m <= 4096 else 64), 64

    a_rm = a.stride(1) == 1
    a_cm = (not a_rm) and (a.stride(0) == 1)
    b_rm = b.stride(1) == 1
    b_cm = (not b_rm) and (b.stride(0) == 1)
    o_rm = out.stride(1) == 1
    max_idx = max(
        (m - 1) * a.stride(0) + (k - 1) * a.stride(1),
        (k - 1) * b.stride(0) + (n - 1) * b.stride(1),
        (m - 1) * out.stride(0) + (n - 1) * out.stride(1),
        m + tm,
        n + tn,
        k + tk,
    )
    with torch.cuda.device(a.device):
        _hc_mm_tf32x3_kernel[(triton.cdiv(m, tm), triton.cdiv(n, tn))](
            a,
            b,
            out,
            m,
            n,
            k,
            a.stride(0),
            a.stride(1),
            b.stride(0),
            b.stride(1),
            out.stride(0),
            out.stride(1),
            USE_INT64_IDX=(max_idx >= (1 << 31) - 1),
            EVEN_K=((k % tk) == 0),
            A_ROW_MAJOR=a_rm,
            A_COL_MAJOR=a_cm,
            B_ROW_MAJOR=b_rm,
            B_COL_MAJOR=b_cm,
            O_ROW_MAJOR=o_rm,
            TM=tm,
            TN=tn,
            TK=tk,
            num_warps=4,
            num_stages=3,
        )
    return out


def _pack_down_inject_w_fp32(w_down: torch.Tensor, w_inject: torch.Tensor | None) -> tuple[torch.Tensor, int]:
    """Pack ``[w_down; w_inject; zero_pad]`` into a 16-aligned contiguous fp32 weight matrix."""
    if w_down.ndim != 2:
        raise ValueError(f"Expected 2D w_down, got shape {tuple(w_down.shape)}")
    R, W = w_down.shape
    if w_inject is not None and (w_inject.ndim != 2 or w_inject.shape[1] != W):
        raise ValueError(f"Expected 2D w_inject with width {W}, got shape {tuple(w_inject.shape)}")
    if w_inject is None and R % 16 == 0:
        w_fp32 = w_down if (w_down.dtype == torch.float32 and w_down.is_contiguous()) else w_down.float().contiguous()
        return w_fp32, R
    has_inject = w_inject is not None
    n_inj = w_inject.shape[0] if has_inject else 0
    r_total = R + n_inj
    r_pad = ((r_total + 15) // 16) * 16
    w_down_c = w_down.contiguous()
    w_inj_c = w_inject.contiguous() if has_inject else w_down_c
    if not w_down_c.is_cuda:
        out = torch.zeros((r_pad, W), dtype=torch.float32, device=w_down_c.device)
        out[:R] = w_down_c.float()
        if has_inject:
            out[R : R + n_inj] = w_inj_c.float()
        return out, r_pad
    out = torch.empty((r_pad, W), dtype=torch.float32, device=w_down_c.device)
    block_w = min(1024, max(64, triton.next_power_of_2(W)))
    with torch.cuda.device(w_down_c.device):
        _pack_down_inject_w_fp32_kernel[(r_pad, triton.cdiv(W, block_w))](
            w_down_c,
            w_inj_c,
            out,
            R=R,
            N=n_inj,
            W=W,
            R_PAD=r_pad,
            HAS_INJECT=has_inject,
            BLOCK_W=block_w,
            num_warps=4,
        )
    return out, r_pad


def _hc_down_act_inject_fwd(
    raw: torch.Tensor,
    R: int,
    n: int,
    has_inject: bool,
    *,
    z1_out: torch.Tensor | None = None,
    s1_out: torch.Tensor | None = None,
    sig_u_out: torch.Tensor | None = None,
    h_post_out: torch.Tensor | None = None,
):
    """Fused ``z1 = raw[:, :R] / n``, ``s1 = silu(z1)``, and optional ``(sig_u, h_post)``."""
    T, r_pad = raw.shape
    raw_c = raw.contiguous()
    z1 = torch.empty((T, R), dtype=torch.float32, device=raw.device) if z1_out is None else z1_out
    s1 = torch.empty((T, R), dtype=torch.float32, device=raw.device) if s1_out is None else s1_out
    if has_inject:
        sig_u = torch.empty((T, n), dtype=torch.float32, device=raw.device) if sig_u_out is None else sig_u_out
        h_post = torch.empty((T, n), dtype=torch.float32, device=raw.device) if h_post_out is None else h_post_out
    else:
        sig_u = None
        h_post = raw.new_empty(0, dtype=torch.float32) if h_post_out is None else h_post_out
    if T == 0:
        return z1, s1, sig_u, h_post
    block_r = min(1024, max(16, triton.next_power_of_2(R)))
    block_n = max(16, triton.next_power_of_2(n))
    num_warps = 2 if block_r <= 512 else 4
    with torch.cuda.device(raw.device):
        _hc_down_act_inject_fwd_kernel[(T,)](
            raw_c,
            z1,
            s1,
            sig_u if has_inject else z1,
            h_post if has_inject else z1,
            T,
            R=R,
            R_PAD=r_pad,
            N=n,
            HAS_INJECT=has_inject,
            BLOCK_R=block_r,
            BLOCK_N=block_n,
            num_warps=num_warps,
        )
    return z1, s1, sig_u, h_post


def _hc_silu_inject_bwd(
    ds1: torch.Tensor,
    z1: torch.Tensor,
    dh_post: torch.Tensor | None,
    sig_u: torch.Tensor | None,
    n: int,
    r_pad: int,
    *,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused ``[dz1, du, zero_pad]`` into a single 16-aligned fp32 ``[T, r_pad]`` buffer."""
    T, R = z1.shape
    has_inject = dh_post is not None and sig_u is not None
    r_valid = R + n if has_inject else R
    if out is None:
        out = torch.empty((T, r_pad), dtype=torch.float32, device=z1.device)
    if T == 0:
        return out
    ds1_c = ds1.contiguous()
    z1_c = z1.contiguous()
    dhp_c = dh_post.contiguous() if has_inject else ds1_c
    su_c = sig_u.contiguous() if has_inject else z1_c
    block_r = min(1024, max(16, triton.next_power_of_2(R)))
    block_n = max(16, triton.next_power_of_2(n))
    num_warps = 2 if block_r <= 512 else 4
    with torch.cuda.device(z1.device):
        _hc_silu_inject_bwd_kernel[(T,)](
            ds1_c,
            z1_c,
            dhp_c,
            su_c,
            out,
            T,
            R=R,
            R_VALID=r_valid,
            R_PAD=r_pad,
            N=n,
            HAS_INJECT=has_inject,
            BLOCK_R=block_r,
            BLOCK_N=block_n,
            num_warps=num_warps,
        )
    return out


def _gate_chain_fwd(normed, w_down, w_up, n):
    """fp32 gate = sigmoid(Wup silu(Wdown N / n)). Returns (gate, z1) fp32."""
    z1 = F.linear(normed, w_down.float()) / n
    gate = torch.sigmoid(F.linear(F.silu(z1), w_up.float()))
    return gate, z1


class _HCMixInject(torch.autograd.Function):
    """Unified chunked fused mix + inject gate (bounded HBM, SM90 hybrid TF32x3/IEEE, single-pass norm bwd)."""

    @staticmethod
    def forward(ctx, x2d, weight, w_down, w_up, w_inject, n, eps, chunk_size, gemm_precision):
        ctx.set_materialize_grads(False)
        if n <= 0:
            raise ValueError(f"Expected positive stream count n, got {n}")
        if chunk_size <= 0:
            raise ValueError(f"Expected positive chunk_size, got {chunk_size}")
        precision = _resolve_hc_gemm_precision(gemm_precision, x2d.device)
        T, W = x2d.shape
        if W % n != 0:
            raise ValueError(f"Input width {W} must be divisible by n={n}")
        C = W // n
        has_inject = w_inject is not None
        if w_down.ndim != 2 or w_down.shape[1] != W:
            raise ValueError(f"w_down must have shape (R, {W}), got {tuple(w_down.shape)}")
        R = w_down.shape[0]
        if w_up.ndim != 2 or w_up.shape != (W, R):
            raise ValueError(f"w_up must have shape ({W}, {R}), got {tuple(w_up.shape)}")
        if has_inject and (w_inject.ndim != 2 or w_inject.shape != (n, W)):
            raise ValueError(f"w_inject must have shape ({n}, {W}), got {tuple(w_inject.shape)}")
        mixed = torch.empty(T, C, dtype=x2d.dtype, device=x2d.device)

        ac_enabled = torch.is_autocast_enabled("cuda")
        ctx.autocast_enabled = ac_enabled
        ctx.autocast_dtype = torch.get_autocast_dtype("cuda") if ac_enabled else None
        ctx.n, ctx.eps, ctx.chunk_size, ctx.precision = n, eps, chunk_size, precision

        if ac_enabled:
            normed, rstd = grouped_rmsnorm_fwd(x2d, weight, n, eps)
            gate, _ = _gate_chain_fwd(normed, w_down, w_up, n)
            if T > 0:
                with torch.cuda.device(x2d.device):
                    _gate_mul_mean_fwd_kernel[(T,)](gate.contiguous(), normed, mixed, T, N=n, C=C, BLOCK_C=block_c(C))
            h_post = (
                2.0 * torch.sigmoid(F.linear(normed, w_inject.float()) / n)
                if has_inject
                else x2d.new_empty(0, dtype=torch.float32)
            )
            ctx.save_for_backward(x2d, weight, w_down, w_up, w_inject, rstd, None, None)
            return mixed, h_post

        rstd = torch.empty(T, n, dtype=torch.float32, device=x2d.device)
        h_post = (
            torch.empty(T, n, dtype=torch.float32, device=x2d.device)
            if has_inject
            else x2d.new_empty(0, dtype=torch.float32)
        )
        if T == 0:
            saved_z1 = torch.empty(0, R, dtype=torch.float32, device=x2d.device)
            saved_sig_u = torch.empty(0, n, dtype=torch.float32, device=x2d.device) if has_inject else None
            ctx.save_for_backward(x2d, weight, w_down, w_up, w_inject, rstd, saved_z1, saved_sig_u)
            return mixed, h_post

        w_c = weight.contiguous()
        w_down_inj_fp32, r_pad = _pack_down_inject_w_fp32(w_down, w_inject)
        w_up_fp32 = w_up if (w_up.dtype == torch.float32 and w_up.is_contiguous()) else w_up.float().contiguous()
        chunk = min(T, chunk_size)
        need_save = any(t is not None and t.requires_grad for t in (x2d, weight, w_down, w_up, w_inject))
        saved_z1 = torch.empty(T, R, dtype=torch.float32, device=x2d.device) if need_save else None
        saved_sig_u = torch.empty(T, n, dtype=torch.float32, device=x2d.device) if (need_save and has_inject) else None

        normed_buf = torch.empty(chunk, W, dtype=torch.float32, device=x2d.device)
        raw_buf = torch.empty(chunk, r_pad, dtype=torch.float32, device=x2d.device)
        z1_tmp = None if need_save else torch.empty(chunk, R, dtype=torch.float32, device=x2d.device)
        s1_buf = torch.empty(chunk, R, dtype=torch.float32, device=x2d.device)
        sig_u_tmp = None if (need_save or not has_inject) else torch.empty(chunk, n, dtype=torch.float32, device=x2d.device)
        z2_buf = torch.empty(chunk, W, dtype=torch.float32, device=x2d.device)
        bc = block_c(C)

        for s in range(0, T, chunk):
            e = min(s + chunk, T)
            rows = e - s
            nrm = normed_buf[:rows]
            raw = raw_buf[:rows]
            z2 = z2_buf[:rows]
            grouped_rmsnorm_fwd(x2d[s:e], w_c, n, eps, normed_out=nrm, rstd_out=rstd[s:e])
            _hc_gemm(nrm, w_down_inj_fp32.t(), out=raw, add=False, precision=precision)
            z1_dst = saved_z1[s:e] if saved_z1 is not None else z1_tmp[:rows]
            su_dst = saved_sig_u[s:e] if saved_sig_u is not None else (sig_u_tmp[:rows] if sig_u_tmp is not None else None)
            _, s1, _, _ = _hc_down_act_inject_fwd(
                raw, R, n, has_inject, z1_out=z1_dst, s1_out=s1_buf[:rows], sig_u_out=su_dst, h_post_out=(h_post[s:e] if has_inject else None)
            )
            _hc_gemm(s1, w_up_fp32.t(), out=z2, add=False, precision=precision)
            with torch.cuda.device(x2d.device):
                _sigmoid_gate_mul_mean_fwd_kernel[(rows,)](z2, nrm, mixed[s:e], rows, N=n, C=C, BLOCK_C=bc)

        ctx.save_for_backward(x2d, weight, w_down, w_up, w_inject, rstd, saved_z1, saved_sig_u)
        return mixed, h_post

    @staticmethod
    def backward(ctx, dmixed, dh_post):
        x2d, weight, w_down, w_up, w_inject, rstd, z1_saved, sig_u_saved = ctx.saved_tensors
        n = ctx.n
        precision = ctx.precision
        T, W = x2d.shape
        C = W // n
        R = w_down.shape[0]
        has_mix_grad = dmixed is not None
        has_inject_grad = w_inject is not None and dh_post is not None
        if not has_mix_grad and not has_inject_grad:
            return None, None, None, None, None, None, None, None, None
        if T == 0:
            return (
                torch.empty_like(x2d),
                torch.zeros_like(weight),
                torch.zeros_like(w_down) if has_mix_grad else None,
                torch.zeros_like(w_up) if has_mix_grad else None,
                torch.zeros_like(w_inject) if has_inject_grad else None,
                None,
                None,
                None,
                None,
            )

        if ctx.autocast_enabled or torch.is_autocast_enabled("cuda") or torch.is_grad_enabled():
            ac_ctx = (
                torch.amp.autocast("cuda", dtype=ctx.autocast_dtype, enabled=True)
                if ctx.autocast_enabled
                else nullcontext()
            )
            with ac_ctx:
                normed = grouped_rmsnorm_recompute(x2d, weight, rstd, n)
                dnormed = torch.zeros((T, W), dtype=torch.float32, device=x2d.device)
                dw_down = dw_up = dw_inject = None
                if has_mix_grad:
                    z1_g = F.linear(normed, w_down.float()) / n
                    s1_g = F.silu(z1_g)
                    z2_g = F.linear(s1_g, w_up.float())
                    gate = torch.sigmoid(z2_g)
                    if torch.is_grad_enabled():
                        dm = (dmixed.float() / n).unsqueeze(1)
                        dgate = (dm * normed.view(T, n, C)).view(T, W)
                        dnormed = dnormed + (dm * gate.view(T, n, C)).view(T, W)
                    else:
                        dgate = torch.empty((T, W), dtype=torch.float32, device=x2d.device)
                        with torch.cuda.device(x2d.device):
                            _gate_mul_mean_bwd_kernel[(T,)](
                                dmixed.float().contiguous(),
                                gate.contiguous(),
                                normed,
                                dgate,
                                dnormed,
                                T,
                                N=n,
                                C=C,
                                BLOCK_C=block_c(C),
                            )
                    dz2 = dgate * gate * (1.0 - gate)
                    dw_up = torch.matmul(dz2.t(), s1_g).to(w_up.dtype)
                    ds1 = torch.matmul(dz2, w_up.float())
                    sig_z1 = torch.sigmoid(z1_g)
                    dz1 = (ds1 * sig_z1 * (1.0 + z1_g * (1.0 - sig_z1))) / n
                    dw_down = torch.matmul(dz1.t(), normed).to(w_down.dtype)
                    dnormed = dnormed + torch.matmul(dz1, w_down.float())
                if has_inject_grad:
                    sig_u_g = torch.sigmoid(F.linear(normed, w_inject.float()) / n)
                    du = (dh_post.float() * 2.0 * sig_u_g * (1.0 - sig_u_g)) / n
                    dw_inject = torch.matmul(du.t(), normed).to(w_inject.dtype)
                    dnormed = dnormed + torch.matmul(du, w_inject.float())
                dx, dweight = grouped_rmsnorm_bwd_dx_dw(x2d, weight, rstd, dnormed, n)
                return dx, dweight, dw_down, dw_up, dw_inject, None, None, None, None

        w_c = weight.contiguous()
        chunk = min(T, ctx.chunk_size)
        bc = block_c(C)
        max_bwd_chunks = max(1, 1024 // max(n, 1))
        dx = torch.empty_like(x2d)
        dweight_acc = torch.zeros(W, dtype=torch.float32, device=x2d.device)
        partial_dw_buf = torch.empty(min(chunk, max_bwd_chunks), W, dtype=torch.float32, device=x2d.device)
        normed_buf = torch.empty(chunk, W, dtype=torch.float32, device=x2d.device)
        dnormed_buf = torch.empty(chunk, W, dtype=torch.float32, device=x2d.device)

        if not has_mix_grad:
            w_inj_fp32 = (
                w_inject if (w_inject.dtype == torch.float32 and w_inject.is_contiguous()) else w_inject.float().contiguous()
            )
            dw_inj_acc = torch.zeros(n, W, dtype=torch.float32, device=x2d.device)
            u_buf = None if sig_u_saved is not None else torch.empty(chunk, n, dtype=torch.float32, device=x2d.device)
            dhp_c = dh_post.contiguous()
            for s in range(0, T, chunk):
                e = min(s + chunk, T)
                rows = e - s
                nrm = normed_buf[:rows]
                dnrm = dnormed_buf[:rows]
                grouped_rmsnorm_recompute(x2d[s:e], w_c, rstd[s:e], n, out=nrm)
                if sig_u_saved is not None:
                    sig_u = sig_u_saved[s:e]
                else:
                    u = _hc_gemm(nrm, w_inj_fp32.t(), out=u_buf[:rows], add=False, precision=precision)
                    sig_u = torch.sigmoid(u / n)
                du = (dhp_c[s:e].float() * 2.0 * sig_u * (1.0 - sig_u)) / n
                _hc_gemm(du.t(), nrm, out=dw_inj_acc, add=True, precision=precision)
                _hc_gemm(du, w_inj_fp32, out=dnrm, add=False, precision=precision)
                grouped_rmsnorm_bwd_dx_dw(
                    x2d[s:e], w_c, rstd[s:e], dnrm, n, dx_out=dx[s:e], partial_dw_buf=partial_dw_buf, dweight_acc=dweight_acc
                )
            return dx, dweight_acc.to(weight.dtype), None, None, dw_inj_acc.to(w_inject.dtype), None, None, None, None

        w_down_inj_fp32, r_pad = _pack_down_inject_w_fp32(w_down, w_inject if has_inject_grad else None)
        w_up_fp32 = w_up if (w_up.dtype == torch.float32 and w_up.is_contiguous()) else w_up.float().contiguous()
        dw_up_acc = torch.zeros(W, R, dtype=torch.float32, device=x2d.device)
        dw_down_inj_acc = torch.zeros(r_pad, W, dtype=torch.float32, device=x2d.device)
        dmixed_c = dmixed.contiguous()
        dhp_c = dh_post.contiguous() if has_inject_grad else None

        use_saved_act = z1_saved is not None and (not has_inject_grad or sig_u_saved is not None)
        raw_buf = torch.empty(chunk, r_pad, dtype=torch.float32, device=x2d.device)
        ds1_buf = torch.empty(chunk, R, dtype=torch.float32, device=x2d.device)
        z2_buf = torch.empty(chunk, W, dtype=torch.float32, device=x2d.device)

        for s in range(0, T, chunk):
            e = min(s + chunk, T)
            rows = e - s
            nrm = normed_buf[:rows]
            dnrm = dnormed_buf[:rows]
            raw = raw_buf[:rows]
            ds1 = ds1_buf[:rows]
            z2 = z2_buf[:rows]

            grouped_rmsnorm_recompute(x2d[s:e], w_c, rstd[s:e], n, out=nrm)
            if use_saved_act:
                z1 = z1_saved[s:e]
                s1 = F.silu(z1)
                su = sig_u_saved[s:e] if has_inject_grad else None
            else:
                _hc_gemm(nrm, w_down_inj_fp32.t(), out=raw, add=False, precision=precision)
                z1, s1, su, _ = _hc_down_act_inject_fwd(raw, R, n, has_inject_grad)

            _hc_gemm(s1, w_up_fp32.t(), out=z2, add=False, precision=precision)
            # Safe in-place overwrite: each thread reads z2[t, c, d] once before storing dz2[t, c, d].
            with torch.cuda.device(x2d.device):
                _sigmoid_gate_mul_mean_bwd_kernel[(rows,)](dmixed_c[s:e], z2, nrm, z2, dnrm, rows, N=n, C=C, BLOCK_C=bc)

            _hc_gemm(z2.t(), s1, out=dw_up_acc, add=True, precision=precision)
            _hc_gemm(z2, w_up_fp32, out=ds1, add=False, precision=precision)

            dz1_du = _hc_silu_inject_bwd(
                ds1, z1, dhp_c[s:e] if has_inject_grad else None, su if has_inject_grad else None, n, r_pad, out=raw
            )
            _hc_gemm(dz1_du.t(), nrm, out=dw_down_inj_acc, add=True, precision=precision)
            _hc_gemm(dz1_du, w_down_inj_fp32, out=dnrm, add=True, precision=precision)
            grouped_rmsnorm_bwd_dx_dw(
                x2d[s:e], w_c, rstd[s:e], dnrm, n, dx_out=dx[s:e], partial_dw_buf=partial_dw_buf, dweight_acc=dweight_acc
            )

        dw_down = dw_down_inj_acc[:R].to(w_down.dtype, copy=(w_down.dtype == torch.float32 and r_pad != R))
        dw_inject = (
            dw_down_inj_acc[R : R + n].to(w_inject.dtype, copy=(w_inject.dtype == torch.float32))
            if has_inject_grad
            else None
        )
        return (
            dx,
            dweight_acc.to(weight.dtype),
            dw_down,
            dw_up_acc.to(w_up.dtype),
            dw_inject,
            None,
            None,
            None,
            None,
        )


class _HCCombine(torch.autograd.Function):
    """out = residual + h_post[:, c, None] * y  (flattened [T, n*C])."""

    @staticmethod
    def forward(ctx, residual2d, y2d, h_post, n):
        T, W = residual2d.shape
        C = W // n
        ctx.h_post_dtype = h_post.dtype
        h_post = h_post.contiguous()
        out = torch.empty_like(residual2d)
        if T > 0:
            with torch.cuda.device(residual2d.device):
                _combine_fwd_kernel[(T * n,)](residual2d, y2d, h_post, out, T, N=n, C=C, BLOCK_C=block_c(C))
        ctx.save_for_backward(y2d, h_post)
        ctx.n = n
        return out

    @staticmethod
    def backward(ctx, dout):
        y2d, h_post = ctx.saved_tensors
        n = ctx.n
        T, W = dout.shape
        C = W // n
        dout = dout.contiguous()
        dy = torch.empty_like(y2d)
        dh_post = torch.empty(T, n, dtype=torch.float32, device=dout.device)
        if T > 0:
            with torch.cuda.device(dout.device):
                _combine_bwd_kernel[(T,)](dout, y2d, h_post, dy, dh_post, T, N=n, C=C, BLOCK_C=block_c(C))
        return dout, dy, dh_post.to(ctx.h_post_dtype), None


def hc_mix_inject(
    x,
    weight,
    w_down,
    w_up,
    w_inject,
    n: int,
    eps: float,
    *,
    chunk_size: int = 4096,
    gemm_precision: str = "auto",
):
    """Fused (grouped_gemma_rmsnorm -> hc_mix, hc_inject_gate)."""
    if n <= 0:
        raise ValueError(f"Expected positive stream count n, got {n}")
    lead = x.shape[:-1]
    if x.shape[-1] % n != 0:
        raise ValueError(f"Input width {x.shape[-1]} must be divisible by n={n}")
    C = x.shape[-1] // n
    x2d = x.reshape(-1, x.shape[-1]).contiguous()
    mixed, h_post = _HCMixInject.apply(x2d, weight, w_down, w_up, w_inject, n, eps, chunk_size, gemm_precision)
    mixed = mixed.reshape(*lead, C)
    if w_inject is not None:
        h_post = h_post.reshape(*lead, n)
    return mixed, h_post


def hc_combine(residual, block_output, h_post, n: int):
    """``X'_c = X_c + a_c * y`` -- fused elementwise."""
    r2d = residual.reshape(-1, residual.shape[-1]).contiguous()
    y2d = block_output.reshape(-1, block_output.shape[-1]).contiguous()
    hp2d = h_post.reshape(-1, n)
    out = _HCCombine.apply(r2d, y2d, hp2d, n)
    return out.reshape(residual.shape)
