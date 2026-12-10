"""Correctness, memory, and precision regression tests for fused 4-HC forward/backward."""

from tests.ci.ci_register import register_cuda_ci

register_cuda_ci(
    est_time=90, suite="stage-b-2-gpu-h200", labels=["precision"], hardware=["hopper", "blackwell"], num_gpus=1
)

import pytest
import torch
import torch.nn.functional as F

pytest.importorskip("triton")

from miles.kernels.hyper_connection import hc  # noqa: E402
from miles.kernels.norm import grouped_rmsnorm  # noqa: E402


def _rel_l2(actual: torch.Tensor, expected: torch.Tensor) -> float:
    a, e = actual.detach().float(), expected.detach().float()
    denom = float(e.norm().item())
    return float(a.norm().item()) if denom == 0.0 else float((a - e).norm().item() / denom)


def _rel_err(actual: torch.Tensor, expected: torch.Tensor) -> float:
    a, e = actual.float(), expected.float()
    return ((a - e).abs().max() / e.abs().max().clamp_min(1e-6)).item()


def _hc_ref(x, weight, w_down, w_up, w_inject, n, eps):
    T, W = x.shape
    C = W // n
    xf = x.float().view(T, n, C)
    rstd = torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    normed = (xf * rstd).reshape(T, W) * (1.0 + weight.float())
    z1 = F.linear(normed, w_down.float()) / n
    gate = torch.sigmoid(F.linear(F.silu(z1), w_up.float()))
    mixed = (gate * normed).view(T, n, C).mean(dim=1).to(x.dtype)
    h_post = 2.0 * torch.sigmoid(F.linear(normed, w_inject.float()) / n) if w_inject is not None else None
    return mixed, h_post


@pytest.mark.parametrize("T,C,n,R", [(0, 64, 4, 16), (1, 64, 4, 16), (33, 128, 4, 20), (1024, 2560, 4, 320)])
@pytest.mark.parametrize("dtype,tol", [(torch.float32, 1e-4), (torch.bfloat16, 2e-2)])
@pytest.mark.parametrize("with_inject", [True, False])
def test_hc_fused_fwd_bwd_parity(T, C, n, R, dtype, tol, with_inject):
    W, eps = n * C, 1e-6
    g = torch.Generator(device="cuda").manual_seed(1000 + T + R)
    x = torch.randn(T, W, device="cuda", dtype=dtype, generator=g).requires_grad_()
    weight = (0.05 * torch.randn(W, device="cuda", dtype=dtype, generator=g)).requires_grad_()
    w_down = (torch.randn(R, W, device="cuda", dtype=dtype, generator=g) / W**0.5).requires_grad_()
    w_up = (torch.randn(W, R, device="cuda", dtype=dtype, generator=g) / R**0.5).requires_grad_()
    w_inj = (
        (torch.randn(n, W, device="cuda", dtype=dtype, generator=g) / W**0.5).requires_grad_() if with_inject else None
    )
    dmix = torch.randn(T, C, device="cuda", dtype=dtype, generator=g)
    dhp = torch.randn(T, n, device="cuda", dtype=torch.float32, generator=g)

    params = (x, weight, w_down, w_up) + ((w_inj,) if with_inject else ())
    mix_ref, hp_ref = _hc_ref(x, weight, w_down, w_up, w_inj, n, eps)
    if with_inject:
        torch.autograd.backward([mix_ref, hp_ref], [dmix, dhp])
    else:
        mix_ref.backward(dmix)
    ref_grads = [p.grad.clone() if p.grad is not None else None for p in params]
    for p in params:
        p.grad = None

    mix_tri, hp_tri = hc.hc_mix_inject(x, weight, w_down, w_up, w_inj, n, eps)
    if with_inject:
        torch.autograd.backward([mix_tri, hp_tri], [dmix, dhp])
        if T > 0:
            assert _rel_err(hp_tri, hp_ref) < tol
        else:
            assert hp_tri.shape == (0, n)
    else:
        mix_tri.backward(dmix)
    if T > 0:
        assert _rel_err(mix_tri, mix_ref) < tol
        for name, rg, p in zip(["dx", "dweight", "dw_down", "dw_up", "dw_inj"], ref_grads, params, strict=False):
            assert _rel_err(p.grad, rg) < tol, f"{name} mismatch for T={T}, R={R}, dtype={dtype}"
    else:
        assert mix_tri.shape == (0, C)
        assert x.grad.shape == (0, W)
        assert torch.equal(weight.grad, torch.zeros_like(weight))
        assert torch.equal(w_down.grad, torch.zeros_like(w_down))
        assert torch.equal(w_up.grad, torch.zeros_like(w_up))
        if with_inject:
            assert w_inj.grad is not None and torch.equal(w_inj.grad, torch.zeros_like(w_inj))


def test_hc_fused_empty_and_partial_output_grads():
    """Differentiating only one output must leave unused weights with None grad for both T=0 and T>0."""
    C, n, R = 64, 4, 16
    W = n * C
    for branch in ("mix", "hpost"):
        x = torch.empty(0, W, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        weight = torch.zeros(W, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        w_down = torch.randn(R, W, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        w_up = torch.randn(W, R, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        w_inj = torch.randn(n, W, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        mix, hp = hc.hc_mix_inject(x, weight, w_down, w_up, w_inj, n, 1e-6)
        if branch == "mix":
            mix.backward(torch.empty_like(mix))
            assert w_down.grad is not None and torch.equal(w_down.grad, torch.zeros_like(w_down))
            assert w_up.grad is not None and torch.equal(w_up.grad, torch.zeros_like(w_up))
            assert w_inj.grad is None
        else:
            hp.backward(torch.empty_like(hp))
            assert w_down.grad is None and w_up.grad is None
            assert w_inj.grad is not None and torch.equal(w_inj.grad, torch.zeros_like(w_inj))
        assert x.grad.shape == (0, W) and torch.equal(weight.grad, torch.zeros_like(weight))

    T = 64
    g = torch.Generator(device="cuda").manual_seed(42)
    x = torch.randn(T, W, device="cuda", dtype=torch.bfloat16, generator=g).requires_grad_()
    weight = (0.05 * torch.randn(W, device="cuda", dtype=torch.bfloat16, generator=g)).requires_grad_()
    w_down = (torch.randn(R, W, device="cuda", dtype=torch.bfloat16, generator=g) / W**0.5).requires_grad_()
    w_up = (torch.randn(W, R, device="cuda", dtype=torch.bfloat16, generator=g) / R**0.5).requires_grad_()
    w_inj = (torch.randn(n, W, device="cuda", dtype=torch.bfloat16, generator=g) / W**0.5).requires_grad_()
    dmix = torch.randn(T, C, device="cuda", dtype=torch.bfloat16, generator=g)
    dhp = torch.randn(T, n, device="cuda", dtype=torch.float32, generator=g)

    # mix-only backward
    mix_ref, _ = _hc_ref(x, weight, w_down, w_up, w_inj, n, 1e-6)
    mix_ref.backward(dmix)
    ref_mix = [p.grad.clone() if p.grad is not None else None for p in (x, weight, w_down, w_up, w_inj)]
    for p in (x, weight, w_down, w_up, w_inj):
        p.grad = None
    mix, _ = hc.hc_mix_inject(x, weight, w_down, w_up, w_inj, n, 1e-6)
    mix.backward(dmix)
    assert w_inj.grad is None and ref_mix[4] is None
    for rg, p in zip(ref_mix[:4], (x, weight, w_down, w_up), strict=True):
        assert _rel_err(p.grad, rg) < 2e-2

    # h_post-only backward
    for p in (x, weight, w_down, w_up, w_inj):
        p.grad = None
    _, hp_ref = _hc_ref(x, weight, w_down, w_up, w_inj, n, 1e-6)
    hp_ref.backward(dhp)
    ref_hp = [p.grad.clone() if p.grad is not None else None for p in (x, weight, w_down, w_up, w_inj)]
    for p in (x, weight, w_down, w_up, w_inj):
        p.grad = None
    _, hp = hc.hc_mix_inject(x, weight, w_down, w_up, w_inj, n, 1e-6)
    hp.backward(dhp)
    assert w_down.grad is None and w_up.grad is None and ref_hp[2] is None and ref_hp[3] is None
    for rg, p in zip((ref_hp[0], ref_hp[1], ref_hp[4]), (x, weight, w_inj), strict=True):
        assert _rel_err(p.grad, rg) < 2e-2


def test_hc_fused_autocast_rounding_and_noncontiguous_grads():
    T, C, n, R = 96, 128, 4, 32
    W = n * C
    g = torch.Generator(device="cuda").manual_seed(99)
    x = torch.randn(T, W, device="cuda", dtype=torch.bfloat16, generator=g).requires_grad_()
    weight = (0.05 * torch.randn(W, device="cuda", dtype=torch.bfloat16, generator=g)).requires_grad_()
    w_down = (torch.randn(R, W, device="cuda", dtype=torch.bfloat16, generator=g) / W**0.5).requires_grad_()
    w_up = (torch.randn(W, R, device="cuda", dtype=torch.bfloat16, generator=g) / R**0.5).requires_grad_()
    w_inj = (torch.randn(n, W, device="cuda", dtype=torch.bfloat16, generator=g) / W**0.5).requires_grad_()
    dmix_strided = torch.randn(C, T, device="cuda", dtype=torch.bfloat16, generator=g).t()
    dhp_strided = torch.randn(n, T, device="cuda", dtype=torch.float32, generator=g).t()
    assert not dmix_strided.is_contiguous() and not dhp_strided.is_contiguous()
    dmix_contig, dhp_contig = dmix_strided.contiguous(), dhp_strided.contiguous()
    params = (x, weight, w_down, w_up, w_inj)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        mix_ref, hp_ref = _hc_ref(x, weight, w_down, w_up, w_inj, n, 1e-6)
        mix_ac, hp_ac = hc.hc_mix_inject(x, weight, w_down, w_up, w_inj, n, 1e-6)
    assert mix_ac.dtype == mix_ref.dtype and hp_ac.dtype == hp_ref.dtype
    assert _rel_err(mix_ac, mix_ref) < 2e-2 and _rel_err(hp_ac, hp_ref) < 2e-2

    torch.autograd.backward([mix_ac, hp_ac], [dmix_strided, dhp_strided])
    grads_strided = [p.grad.clone() for p in params]
    for p in params:
        p.grad = None
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        mix_ac2, hp_ac2 = hc.hc_mix_inject(x, weight, w_down, w_up, w_inj, n, 1e-6)
    torch.autograd.backward([mix_ac2, hp_ac2], [dmix_contig, dhp_contig])
    for gs, p in zip(grads_strided, params, strict=True):
        assert torch.isfinite(gs).all() and torch.equal(gs, p.grad)

    # Exact BF16 rounding-boundary check: logit=7.0 -> BF16 sigmoid rounds to 1.0 -> exact 0 grad even when
    # backward executes OUTSIDE the autocast context.
    xs = torch.ones(4, W, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    ws = torch.zeros(W, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    wd = torch.zeros(R, W, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    wu = torch.zeros(W, R, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    wi = torch.full((n, W), 7.0 * n / W, device="cuda", dtype=torch.float32, requires_grad=True)
    dhp_fixed = torch.ones(4, n, device="cuda", dtype=torch.float32)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        mix_s, hp_s = hc.hc_mix_inject(xs, ws, wd, wu, wi, n, 0.0)
        assert hp_s.dtype == torch.bfloat16 and (hp_s == 2.0).all()
    torch.autograd.backward([mix_s, hp_s], [torch.zeros_like(mix_s), dhp_fixed])
    assert torch.equal(wi.grad, torch.zeros_like(wi))


@pytest.mark.parametrize("zero_upstream", [True, False])
def test_hc_fused_create_graph_second_derivative_matches_reference(zero_upstream):
    T, C, n, R = 8, 64, 4, 16
    W = n * C
    g = torch.Generator(device="cuda").manual_seed(123)
    x = torch.randn(T, W, device="cuda", dtype=torch.float32, generator=g).requires_grad_()
    weight = torch.zeros(W, device="cuda", dtype=torch.float32, requires_grad=True)
    w_down = (torch.randn(R, W, device="cuda", dtype=torch.float32, generator=g) / W**0.5).requires_grad_()
    w_up = (torch.randn(W, R, device="cuda", dtype=torch.float32, generator=g) / R**0.5).requires_grad_()
    dmix = torch.zeros(T, C, device="cuda", dtype=torch.float32) if zero_upstream else torch.randn(T, C, device="cuda", dtype=torch.float32, generator=g)

    mix_ref, _ = _hc_ref(x, weight, w_down, w_up, None, n, 1e-6)
    (gw_ref,) = torch.autograd.grad(mix_ref, (w_up,), grad_outputs=dmix, create_graph=True)
    (g2_ref,) = torch.autograd.grad(gw_ref.sum(), (w_up,))

    mix, _ = hc.hc_mix_inject(x, weight, w_down, w_up, None, n, 1e-6)
    (gw_up,) = torch.autograd.grad(mix, (w_up,), grad_outputs=dmix, create_graph=True)
    (g2_got,) = torch.autograd.grad(gw_up.sum(), (w_up,))
    if zero_upstream:
        assert torch.equal(gw_up, torch.zeros_like(w_up)) and torch.equal(g2_got, torch.zeros_like(w_up))
    else:
        torch.testing.assert_close(g2_got, g2_ref, rtol=1e-3, atol=1e-4)


def test_hc_fused_production_kernel_dispatch(monkeypatch):
    calls = []
    orig_fwd = hc._hc_down_act_inject_fwd
    orig_bwd = hc._hc_silu_inject_bwd
    orig_recomp = hc.grouped_rmsnorm_recompute
    orig_norm_bwd = hc.grouped_rmsnorm_bwd_dx_dw

    monkeypatch.setattr(hc, "_hc_down_act_inject_fwd", lambda *a, **k: (calls.append("down_act_fwd"), orig_fwd(*a, **k))[1])
    monkeypatch.setattr(hc, "_hc_silu_inject_bwd", lambda *a, **k: (calls.append("silu_inj_bwd"), orig_bwd(*a, **k))[1])
    monkeypatch.setattr(hc, "grouped_rmsnorm_recompute", lambda *a, **k: (calls.append("norm_recomp"), orig_recomp(*a, **k))[1])
    monkeypatch.setattr(hc, "grouped_rmsnorm_bwd_dx_dw", lambda *a, **k: (calls.append("norm_bwd_dx_dw"), orig_norm_bwd(*a, **k))[1])

    T, C, n, R = 16, 64, 4, 16
    W = n * C
    x = torch.randn(T, W, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    weight = torch.zeros(W, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w_down = torch.randn(R, W, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w_up = torch.randn(W, R, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w_inj = torch.randn(n, W, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    mix, hp = hc.hc_mix_inject(x, weight, w_down, w_up, w_inj, n, 1e-6)
    torch.autograd.backward([mix, hp], [torch.randn_like(mix), torch.randn_like(hp)])
    assert calls == ["down_act_fwd", "norm_recomp", "silu_inj_bwd", "norm_bwd_dx_dw"]


def test_hc_fused_invalid_shapes_and_rmsnorm_validation():
    T, C, n, R = 8, 64, 4, 16
    W = n * C
    x = torch.randn(T, W, device="cuda", dtype=torch.bfloat16)
    weight = torch.zeros(W, device="cuda", dtype=torch.bfloat16)
    w_down_ok = torch.randn(R, W, device="cuda", dtype=torch.bfloat16)
    w_up_ok = torch.randn(W, R, device="cuda", dtype=torch.bfloat16)

    with pytest.raises(ValueError, match="positive"):
        hc.hc_mix_inject(x, weight, w_down_ok, w_up_ok, None, 0, 1e-6)
    with pytest.raises(ValueError, match="chunk_size"):
        hc.hc_mix_inject(x, weight, w_down_ok, w_up_ok, None, n, 1e-6, chunk_size=0)
    with pytest.raises(ValueError, match="gemm_precision"):
        hc.hc_mix_inject(x, weight, w_down_ok, w_up_ok, None, n, 1e-6, gemm_precision="invalid")
    with pytest.raises(ValueError, match="w_down"):
        hc.hc_mix_inject(x, weight, torch.randn(R, W // 2, device="cuda", dtype=torch.bfloat16), w_up_ok, None, n, 1e-6)
    with pytest.raises(ValueError, match="w_up"):
        hc.hc_mix_inject(x, weight, w_down_ok, torch.randn(W - 1, R, device="cuda", dtype=torch.bfloat16), None, n, 1e-6)
    with pytest.raises(ValueError, match="w_inject"):
        hc.hc_mix_inject(
            x, weight, w_down_ok, w_up_ok, torch.randn(n + 1, W, device="cuda", dtype=torch.bfloat16), n, 1e-6
        )

    with pytest.raises(ValueError, match="positive"):
        grouped_rmsnorm.grouped_rmsnorm_fwd(x, weight, 0, 1e-6)
    with pytest.raises(ValueError, match="divisible"):
        grouped_rmsnorm.grouped_rmsnorm_fwd(torch.randn(4, W + 1, device="cuda"), torch.zeros(W + 1, device="cuda"), n, 1e-6)
    with pytest.raises(ValueError, match="weight"):
        grouped_rmsnorm.grouped_rmsnorm_fwd(x, torch.zeros(W - 1, device="cuda", dtype=torch.bfloat16), n, 1e-6)


@pytest.mark.parametrize("T", [1, 31, 32, 33, 1024, 4096])
def test_grouped_rmsnorm_bwd_dx_dw_deterministic(T):
    n, C, eps = 4, 256, 1e-6
    W = n * C
    x = torch.randn(T, W, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = (0.05 * torch.randn(W * 2, device="cuda", dtype=torch.bfloat16))[::2].detach().requires_grad_()
    assert not w.is_contiguous()
    dy = torch.randn(T, W, device="cuda", dtype=torch.float32)

    xf = x.float().view(T, n, C)
    rstd_ref = torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)
    y_ref = (xf * rstd_ref).reshape(T, W) * (1.0 + w.float())
    y_ref.backward(dy)
    dx_ref, dw_ref = x.grad.clone(), w.grad.clone()

    normed, rstd = grouped_rmsnorm.grouped_rmsnorm_fwd(x.detach(), w.detach(), n, eps)
    normed2 = grouped_rmsnorm.grouped_rmsnorm_recompute(x.detach(), w.detach(), rstd, n)
    torch.testing.assert_close(normed2, normed, rtol=0, atol=0)
    assert _rel_err(normed, y_ref.detach()) < 2e-2

    dx1, dw1 = grouped_rmsnorm.grouped_rmsnorm_bwd_dx_dw(x.detach(), w.detach(), rstd, dy, n)
    dx2, dw2 = grouped_rmsnorm.grouped_rmsnorm_bwd_dx_dw(x.detach(), w.detach(), rstd, dy, n)
    assert torch.equal(dx1, dx2) and torch.equal(dw1, dw2)
    assert _rel_err(dx1, dx_ref) < 2e-2 and _rel_err(dw1, dw_ref) < 2e-2


def test_hc_combine_bf16_hpost_and_empty():
    T, C, n = 64, 128, 4
    res = torch.randn(T, n * C, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    y = torch.randn(T, C, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    hp = torch.rand(T, n, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    out = hc.hc_combine(res, y, hp, n)
    out.backward(torch.randn_like(out))
    assert hp.grad.dtype == torch.bfloat16 and torch.isfinite(hp.grad).all()

    r0 = torch.empty(0, n * C, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    y0 = torch.empty(0, C, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    h0 = torch.empty(0, n, device="cuda", dtype=torch.float32, requires_grad=True)
    empty_out = hc.hc_combine(r0, y0, h0, n)
    assert empty_out.shape == (0, n * C)
    empty_out.backward(torch.empty_like(empty_out))
    assert r0.grad.shape == (0, n * C) and y0.grad.shape == (0, C) and h0.grad.shape == (0, n)


def test_hc_fused_long_offsets():
    """Exercise fused sigmoid (with aliased dz2) and RMSNorm recompute/dx/dw beyond 2**31 elements."""
    N, C, EPS = 4, 2560, 1e-6
    W, tokens = N * C, 262144
    boundary = 2**31 // W
    rows = torch.tensor(
        sorted({0, 1, boundary - 1, boundary, boundary + 1, tokens - 1}), device="cuda", dtype=torch.long
    )

    def _pattern(n_rows, width=W, phase=0, dtype=torch.bfloat16):
        r = (torch.arange(n_rows, device="cuda", dtype=torch.float32) + phase).remainder(17).sub_(8).div_(8)
        c = (torch.arange(width, device="cuda", dtype=torch.float32) + 3 * phase).remainder(13).sub_(6).div_(7)
        return (r[:, None] + c[None, :]).to(dtype)

    x = _pattern(tokens)
    weight = (_pattern(1, phase=1, dtype=torch.float32).flatten() * 0.05).contiguous()
    normed, rstd = grouped_rmsnorm.grouped_rmsnorm_fwd(x, weight, N, EPS)
    normed_re = grouped_rmsnorm.grouped_rmsnorm_recompute(x, weight, rstd, N)
    torch.testing.assert_close(normed_re[rows], normed[rows], rtol=0, atol=0)
    del normed, normed_re

    sample_x = x[rows].float().requires_grad_()
    sample_w = weight.detach().clone().requires_grad_()
    streams = sample_x.reshape(-1, N, C)
    ref_norm = (streams * torch.rsqrt(streams.square().mean(-1, keepdim=True) + EPS)).flatten(1) * (1.0 + sample_w)
    dout_sparse = torch.zeros(tokens, W, device="cuda", dtype=torch.float32)
    dout_sparse[rows] = _pattern(len(rows), phase=2, dtype=torch.float32)
    ref_norm.backward(dout_sparse[rows])

    dx, dw = grouped_rmsnorm.grouped_rmsnorm_bwd_dx_dw(x, weight, rstd, dout_sparse, N)
    torch.testing.assert_close(dx[rows], sample_x.grad.to(dx.dtype), rtol=2e-2, atol=2e-3)
    torch.testing.assert_close(dw, sample_w.grad, rtol=2e-2, atol=2e-3)
    del x, rstd, dout_sparse, dx, dw

    z2 = _pattern(tokens, phase=3, dtype=torch.float32)
    normed_in = _pattern(tokens, phase=4, dtype=torch.float32)
    z2_ref = z2[rows].detach().clone().requires_grad_()
    norm_ref = normed_in[rows].detach().clone().requires_grad_()
    out_ref = (torch.sigmoid(z2_ref) * norm_ref).reshape(-1, N, C).mean(1)

    out = torch.empty(tokens, C, device="cuda", dtype=torch.bfloat16)
    hc._sigmoid_gate_mul_mean_fwd_kernel[(tokens,)](z2, normed_in, out, tokens, N=N, C=C, BLOCK_C=4096)
    torch.testing.assert_close(out[rows], out_ref.to(torch.bfloat16), rtol=2e-2, atol=2e-3)
    del out

    dmixed = _pattern(tokens, C, phase=5, dtype=torch.bfloat16)
    out_ref.backward(dmixed[rows].float())
    dnormed = torch.empty(tokens, W, device="cuda", dtype=torch.float32)
    hc._sigmoid_gate_mul_mean_bwd_kernel[(tokens,)](dmixed, z2, normed_in, z2, dnormed, tokens, N=N, C=C, BLOCK_C=4096)
    torch.testing.assert_close(z2[rows], z2_ref.grad, rtol=2e-2, atol=2e-3)
    torch.testing.assert_close(dnormed[rows], norm_ref.grad, rtol=2e-2, atol=2e-3)


def test_hc_chunked_precision_ambient_tf32_and_strided_grad():
    """Chunked hc_mix_inject handles strided grads, fp32/tf32x3 precision, and stays immune to ambient allow_tf32."""
    T, C, n, R = 4608, 128, 4, 32
    W, eps = n * C, 1e-6
    g = torch.Generator(device="cuda").manual_seed(901)
    x = torch.randn(T, W, device="cuda", dtype=torch.float32, generator=g).requires_grad_()
    w = (0.05 * torch.randn(W, device="cuda", dtype=torch.float32, generator=g)).requires_grad_()
    wd = (torch.randn(R, W, device="cuda", dtype=torch.float32, generator=g) / W**0.5).requires_grad_()
    wu = (torch.randn(W, R, device="cuda", dtype=torch.float32, generator=g) / R**0.5).requires_grad_()
    wi = (torch.randn(n, W, device="cuda", dtype=torch.float32, generator=g) / W**0.5).requires_grad_()
    dmix_strided = torch.randn(T, C * 2, device="cuda", dtype=torch.float32, generator=g)[:, ::2]
    dhp_strided = torch.randn(T, n * 2, device="cuda", dtype=torch.float32, generator=g)[:, ::2]
    assert not dmix_strided.is_contiguous() and not dhp_strided.is_contiguous()

    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        mix_ref, hp_ref = _hc_ref(x, w, wd, wu, wi, n, eps)
        torch.autograd.backward([mix_ref, hp_ref], [dmix_strided, dhp_strided])
        ref_grads = [p.grad.clone() for p in (x, w, wd, wu, wi)]

        torch.backends.cuda.matmul.allow_tf32 = True
        for prec, tol in (("fp32", 1e-5), ("tf32x3", 5e-5)):
            for p in (x, w, wd, wu, wi):
                p.grad = None
            mix_got, hp_got = hc.hc_mix_inject(x, w, wd, wu, wi, n, eps, gemm_precision=prec)
            torch.autograd.backward([mix_got, hp_got], [dmix_strided, dhp_strided])
            assert _rel_l2(mix_got, mix_ref) <= tol, f"{prec} mixed"
            assert _rel_l2(hp_got, hp_ref) <= tol, f"{prec} h_post"
            for name, rg, p in zip(["dx", "dw", "dwd", "dwu", "dwi"], ref_grads, (x, w, wd, wu, wi), strict=True):
                assert _rel_l2(p.grad, rg) <= tol, f"{prec} {name} mismatch"
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32


@pytest.mark.parametrize(
    "shape_id,C,R,hbm_cap_mb",
    [
        ("w8192_r256", 2048, 256, 1350.0),
        ("w10240_r320", 2560, 320, 1650.0),
    ],
)
def test_hc_large_widths_all_dynamic_lengths(shape_id, C, R, hbm_cap_mb):
    """Cover W=8192/R=256 and W=10240/R=320 across T in {0, 17, 2049, 4097, 8192, 32768}."""
    n = 4
    W = n * C
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        for T in (0, 17, 2049, 4097, 8192):
            torch.manual_seed(2026 + T + C)
            x = torch.randn(T, W, device="cuda", dtype=torch.bfloat16, requires_grad=True)
            nw = (torch.randn(W, device="cuda", dtype=torch.bfloat16) * 0.05).requires_grad_()
            wd = (torch.randn(R, W, device="cuda", dtype=torch.bfloat16) * 0.01).requires_grad_()
            wu = (torch.randn(W, R, device="cuda", dtype=torch.bfloat16) * 0.01).requires_grad_()
            wi = (torch.randn(n, W, device="cuda", dtype=torch.bfloat16) * 0.01).requires_grad_()
            gm = torch.randn(T, C, device="cuda", dtype=torch.bfloat16)
            gh = torch.randn(T, n, device="cuda", dtype=torch.float32)

            if T > 0:
                xr, nwr, wdr, wur, wir = [t.detach().clone().requires_grad_() for t in (x, nw, wd, wu, wi)]
                mr, hr = _hc_ref(xr, nwr, wdr, wur, wir, n, 1e-6)
                torch.autograd.backward((mr, hr), (gm, gh))
                ref_out = (mr.detach(), hr.detach())
                ref_grads = [t.grad.detach() for t in (xr, nwr, wdr, wur, wir)]

            for prec in ("fp32", "tf32x3"):
                for t in (x, nw, wd, wu, wi):
                    t.grad = None
                m, h = hc.hc_mix_inject(x, nw, wd, wu, wi, n, 1e-6, gemm_precision=prec)
                torch.autograd.backward((m, h), (gm, gh))
                assert m.shape == (T, C) and h.shape == (T, n)
                if T == 0:
                    assert x.grad.shape == (0, W)
                    for g in (nw.grad, wd.grad, wu.grad, wi.grad):
                        assert torch.equal(g, torch.zeros_like(g))
                else:
                    assert _rel_l2(m, ref_out[0]) <= 1e-3, f"{shape_id} T={T} {prec} mixed"
                    assert _rel_l2(h, ref_out[1]) <= 1e-4, f"{shape_id} T={T} {prec} h_post"
                    for gname, got_g, ref_g in zip(
                        ("dx", "dweight", "dw_down", "dw_up", "dw_inject"),
                        (x.grad, nw.grad, wd.grad, wu.grad, wi.grad),
                        ref_grads,
                        strict=True,
                    ):
                        assert _rel_l2(got_g, ref_g) <= 1e-3, f"{shape_id} T={T} {prec} {gname}"
                del m, h
            del x, nw, wd, wu, wi, gm, gh
            if T > 0:
                del xr, nwr, wdr, wur, wir, mr, hr, ref_out, ref_grads
            torch.cuda.empty_cache()

        T = 32768
        torch.manual_seed(32768 + C)
        x = torch.randn(T, W, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        nw = (torch.randn(W, device="cuda", dtype=torch.bfloat16) * 0.05).requires_grad_()
        wd = (torch.randn(R, W, device="cuda", dtype=torch.bfloat16) * 0.01).requires_grad_()
        wu = (torch.randn(W, R, device="cuda", dtype=torch.bfloat16) * 0.01).requires_grad_()
        wi = (torch.randn(n, W, device="cuda", dtype=torch.bfloat16) * 0.01).requires_grad_()
        gm = torch.randn(T, C, device="cuda", dtype=torch.bfloat16)
        gh = torch.randn(T, n, device="cuda", dtype=torch.float32)

        sample_idx = torch.tensor([0, 1, 4095, 4096, 8191, 8192, 16383, 16384, 32767], device="cuda", dtype=torch.long)
        xs = x.detach()[sample_idx].clone().requires_grad_()
        nws, wds, wus, wis = [t.detach().clone().requires_grad_() for t in (nw, wd, wu, wi)]
        ms_ref, hs_ref = _hc_ref(xs, nws, wds, wus, wis, n, 1e-6)
        torch.autograd.backward((ms_ref, hs_ref), (gm[sample_idx], gh[sample_idx]))
        dx_sample_ref = xs.grad.detach()

        for prec in ("fp32", "tf32x3"):
            for t in (x, nw, wd, wu, wi):
                t.grad = None
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            base_mem = torch.cuda.memory_allocated()
            m, h = hc.hc_mix_inject(x, nw, wd, wu, wi, n, 1e-6, gemm_precision=prec)
            torch.autograd.backward((m, h), (gm, gh))
            torch.cuda.synchronize()
            delta_mb = (torch.cuda.max_memory_allocated() - base_mem) / (1024**2)
            assert delta_mb < hbm_cap_mb, f"{shape_id} T=32768 {prec} peak delta {delta_mb:.1f} MiB >= {hbm_cap_mb}"
            assert _rel_l2(m[sample_idx], ms_ref.detach()) <= 1e-3
            assert _rel_l2(h[sample_idx], hs_ref.detach()) <= 1e-4
            assert _rel_l2(x.grad[sample_idx], dx_sample_ref) <= 1e-3
            for g in (nw.grad, wd.grad, wu.grad, wi.grad):
                assert torch.isfinite(g).all()
            del m, h
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
