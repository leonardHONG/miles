"""Focused four-stream HC precision tests. Run with pytest --noconftest."""
from dataclasses import replace
import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

from sm90_kernels import hc
from sm90_kernels.config import HCConfig

TENSORS = ("mixed", "post", "dx", "dweight", "dw_down", "dw_up", "dw_inject")
SHAPES = {"c2560_r320": (2560, 320), "c2048_r256": (2048, 256)}
GATE = 1e-5
COSINE = 0.9999999


def inputs(channels, rank, n, *, inject=True, dtype=torch.bfloat16, device="cuda", tiny=False, groups=4):
    gen = torch.Generator(device=device).manual_seed(3208 + 4 * channels + n)
    width = channels * groups

    def normal(shape, std, storage=dtype):
        return torch.empty(shape, device=device, dtype=storage).normal_(0, std, generator=gen)

    x = normal((n, width), 1, torch.bfloat16)
    if tiny and n:
        x.zero_()
        x[0, ::2] = 1e-38
        x[0, 1::2] = -1e-38
        # Include ordinary values in the same reduction to test the tiny and zero lanes.
        x[-1, ::7] = 1
    params = (x, normal((width,), .025), normal((rank, width), width**-.5),
              normal((width, rank), rank**-.5), normal((groups, width), width**-.5) if inject else None)
    return (tuple(x.requires_grad_(True) if x is not None else None for x in params),
            normal((n, channels), 1, torch.bfloat16), normal((n, groups), 1, torch.float32))


def public_step(module, args, dm, dp, cfg):
    outputs = module.hc_mix_inject(*args, cfg)
    requested = [(y, d) for y, d in zip(outputs, (dm, dp), strict=True) if y is not None and d is not None]
    grads = iter(torch.autograd.grad([y for y, _ in requested],
                                    [v for v in args if v is not None],
                                    [d for _, d in requested]))
    return (*outputs, *(next(grads) if v is not None else None for v in args))


def raw_step(module, args, dm, dp, cfg):
    ctx = SimpleNamespace(set_materialize_grads=lambda _: None)
    def save(*values):
        ctx.saved_tensors = values
    ctx.save_for_backward = save
    with torch.no_grad():
        outputs = module._HC.forward(ctx, *args, cfg)
        grads = module._HC.backward(ctx, dm, dp)[:-1]
    return (*outputs, *grads)


def module_from(path, name):
    qualified = f"sm90_kernels.{name}"
    spec = importlib.util.spec_from_file_location(qualified, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[qualified] = module
    spec.loader.exec_module(module)
    return module


def raw_module(source, dest):
    """Expose values before the production final casts without changing the math."""
    text = Path(source.__file__).read_text()
    replacements = (
        ('(total / N).to(tl.bfloat16, fp_downcast_rounding="rtne")', 'total / N'),
        ('dx.to(tl.bfloat16, fp_downcast_rounding="rtne")', 'dx'),
        ('mixed = x.new_empty((t, c))', 'mixed = x.new_empty((t, c), dtype=torch.float32)'),
        ('dx = torch.empty_like(x)', 'dx = torch.empty_like(x, dtype=torch.float32)'),
        ('dweight.reshape_as(weight).to(weight.dtype)', 'dweight.reshape_as(weight)'),
        ('dw_comb[:r].to(down_dtype)', 'dw_comb[:r]'),
        ('dw_up.to(up_dtype)', 'dw_up'),
    )
    inject = 'dw_comb[r:p]' if 'dw_comb[r:p].to(inject_dtype)' in text else 'dw_comb[r:]'
    for before, after in (*replacements, (inject + '.to(inject_dtype)', inject)):
        assert text.count(before) == 1, before
        text = text.replace(before, after)
    dest.write_text(text)
    return module_from(dest, dest.stem)


def metrics(got, ref, *, cosine=False):
    rows = {}
    for name, value, oracle in zip(TENSORS, got, ref, strict=True):
        if oracle is None:
            assert value is None
            continue
        assert value.shape == oracle.shape
        if not value.numel():
            rows[name] = {"rel_l2": 0., "finite": True, "cosine": 1.}
            continue
        total = value.new_zeros(5, dtype=torch.float64)
        for a, b in zip(value.split(2048), oracle.split(2048), strict=True):
            a, b = a.float(), b.float()
            diff = a - b
            # FP64 reduction preserves the relative error at the tiny test magnitudes.
            aa, bb, dd = a.double(), b.double(), diff.double()
            total.add_(torch.stack((dd.square().sum(), bb.square().sum(),
                                     aa.square().sum(), (aa * bb).sum() if cosine else total.new_zeros(()),
                                     (~torch.isfinite(a) | ~torch.isfinite(b)).sum())))
        err, b2, a2, ab, invalid = total.tolist()
        row = {"rel_l2": (err / max(b2, 1e-300))**.5 if not invalid else None, "finite": not invalid}
        if cosine:
            row["cosine"] = max(-1., min(1., ab / (a2 * b2)**.5)) if a2 and b2 else float(a2 == b2)
        rows[name] = row
    return rows


@pytest.mark.parametrize("n", [0, 1])
def test_cpu_contract(n):
    args, dm, dp = inputs(8, 16, n, device="cpu")
    cfg = HCConfig(channels=8, lowrank=16, dot_precision="bf16_split")
    if n == 0:
        got = public_step(hc, args, dm, dp, cfg)
        assert [v.numel() for v in got[:2]] == [0, 0]
        assert all(v.count_nonzero() == 0 for v in got[2:])
    else:
        bad = args[0].repeat_interleave(2, dim=1)[:, ::2]
        with pytest.raises(ValueError, match="contiguous"):
            hc.hc_mix_inject(bad, *args[1:], cfg)


def test_weight_split_cpu():
    x = torch.tensor([0, 1e-38, .12345678, float("inf"), float("nan")])
    hi, lo = hc._weight_parts(x, True)
    assert lo[0] == 0 and lo[-2:].count_nonzero() == 0
    assert torch.isinf(hi[-2]) and torch.isnan(hi[-1])
    assert hi[1] != 0 and abs(float(hi[2]) + float(lo[2]) - float(x[2])) < 1e-6
    exact = x.bfloat16()
    assert hc._weight_parts(exact, True) == (exact, None)


@pytest.mark.parametrize("mode", ("ieee", "bf16_split_bwd"))
def test_ieee_forward_rejects_tf32_override_cpu(mode, monkeypatch):
    args, _, _ = inputs(8, 16, 0, device="cpu")
    monkeypatch.setenv("NVIDIA_TF32_OVERRIDE", "1")
    with pytest.raises(RuntimeError, match="NVIDIA_TF32_OVERRIDE"):
        hc.hc_mix_inject(*args, HCConfig(channels=8, lowrank=16, dot_precision=mode))


CASES = [(shape, n, "both", torch.bfloat16, False) for shape in SHAPES
         for n in (0, 1, 17, 4095, 4096, 4097, 16384, 32768)]
CASES += [(shape, n, route, dtype, tiny) for shape in SHAPES for n, route, dtype, tiny in (
    (17, "no_inject", torch.bfloat16, False),
    (17, "post_only", torch.float32, False),
    (4097, "mixed_only", torch.float32, False),
    (17, "both", torch.float32, True),
    (17, "both", torch.bfloat16, True),
)]


def eval_case(shape, n, route, dtype, tiny, reference, oracle_raw, candidate_raw, *, mode="bf16_split"):
    channels, rank = SHAPES[shape]
    cfg = HCConfig(channels=channels, lowrank=rank, dot_precision="ieee")
    bf = replace(cfg, dot_precision=mode)
    args, dm, dp = inputs(channels, rank, n, inject=route != "no_inject", dtype=dtype, tiny=tiny)
    dm = None if route == "post_only" else dm
    dp = None if route in ("mixed_only", "no_inject") else dp
    base = public_step(reference, args, dm, dp, cfg)
    got = public_step(hc, args, dm, dp, bf)
    raw = raw_step(candidate_raw, args, dm, dp, bf)
    oracle = raw_step(oracle_raw, args, dm, dp, cfg)
    if route == "no_inject":
        raw = (raw[0], None, *raw[2:])
        oracle = (oracle[0], None, *oracle[2:])
    before, after = metrics(raw, oracle), metrics(got, base, cosine=True)
    cast_match = all(a is None or torch.equal(a.to(b.dtype), b) for a, b in zip(raw, got, strict=True))
    forward_exact = all(a is None or (torch.equal(a, b) and torch.equal(c, d))
                        for a, b, c, d in zip(got[:2], base[:2], raw[:2], oracle[:2], strict=True))
    return {"pre": before, "final": after, "raw_cast_matches": cast_match,
            "forward_bitwise": forward_exact,
            "pass": cast_match and all(m["finite"] and m["rel_l2"] <= GATE for m in before.values())
            and all(m["finite"] and m["cosine"] >= COSINE for m in after.values())}


@pytest.fixture(scope="session")
def modules(tmp_path_factory):
    # The new IEEE path is also checked against the sealed source in the lease harness.
    tmp = tmp_path_factory.mktemp("hc_raw")
    raw = raw_module(hc, tmp / "hc_raw.py")
    return hc, raw, raw


@pytest.mark.parametrize("model,n,route,dtype,tiny", CASES)
def test_split_against_ieee(shape, n, route, dtype, tiny, modules):
    assert torch.cuda.is_available(), "Run this test under the authorized GPU 0 lease"
    checked = eval_case(shape, n, route, dtype, tiny, *modules)
    assert checked["pass"], checked


@pytest.mark.parametrize("model,n,route,dtype,tiny", CASES)
def test_backward_only_split_against_ieee(shape, n, route, dtype, tiny, modules):
    checked = eval_case(shape, n, route, dtype, tiny, *modules, mode="bf16_split_bwd")
    assert checked["forward_bitwise"] and checked["pass"], checked


@pytest.mark.parametrize("mode", ("bf16_split", "bf16_split_bwd"))
def test_allocator_poison(mode):
    channels, rank = SHAPES["c2560_r320"]
    n = 4096
    args, dm, dp = inputs(channels, rank, n)
    cfg = HCConfig(channels=channels, lowrank=rank, dot_precision=mode)
    expected = public_step(hc, args, dm, dp, cfg)
    junk = torch.full((1 << 22,), float("nan"), device="cuda")
    z2_junk = torch.full((n, cfg.width), float("nan"), device="cuda")
    split_junk = torch.full((n, cfg.width), float("nan"), dtype=torch.bfloat16, device="cuda")
    del junk, z2_junk, split_junk
    actual = public_step(hc, args, dm, dp, cfg)
    assert all(torch.isfinite(a).all() and torch.equal(a, b) for a, b in zip(actual, expected, strict=True))


@pytest.mark.parametrize("mode", ("ieee", "tf32", "bf16_split", "bf16_split_bwd"))
def test_matmul_policy_restored(mode):
    args, dm, dp = inputs(2048, 256, 17)
    cfg = HCConfig(dot_precision=mode)
    matmul, cudnn = torch.backends.cuda.matmul, torch.backends.cudnn
    original = torch.get_float32_matmul_precision()
    original_cudnn_tf32 = cudnn.allow_tf32
    try:
        for setting in ("highest", "high", "medium"):
            torch.set_float32_matmul_precision(setting)
            flags = matmul.allow_tf32, cudnn.allow_tf32
            public_step(hc, args, dm, dp, cfg)
            assert (matmul.allow_tf32, cudnn.allow_tf32) == flags
            # PyTorch cannot round-trip "medium" through a CUDA boolean toggle.
            if setting != "medium" or mode in ("tf32", "bf16_split"):
                assert torch.get_float32_matmul_precision() == setting
    finally:
        torch.set_float32_matmul_precision(original)
        cudnn.allow_tf32 = original_cudnn_tf32


def test_backward_only_saves_exact_forward_state():
    args, _, _ = inputs(2560, 320, 4097)
    ieee = HCConfig(channels=2560, lowrank=320, dot_precision="ieee")
    hybrid = replace(ieee, dot_precision="bf16_split_bwd")
    states = []
    for cfg in (ieee, hybrid):
        ctx = SimpleNamespace(set_materialize_grads=lambda _: None)
        def save(*args):
            ctx.saved_tensors = args
        ctx.save_for_backward = save
        with torch.no_grad():
            hc._HC.forward(ctx, *args, cfg)
        states.append(ctx.saved_tensors)
    # z, s, rstd, and post remain exact IEEE FP32. Only saved weights are padded.
    for i in (6, 7, 9, 10):
        assert torch.equal(states[0][i], states[1][i])
    assert states[1][8] is None
    assert states[1][4].shape == (328, 10240)
    assert states[1][4][324:].count_nonzero() == 0


def test_padded_injection_gradient():
    args, dm, dp = inputs(32, 6, 17, groups=3, dtype=torch.float32)
    ieee = HCConfig(channels=32, lowrank=6, groups=3, dot_precision="ieee")
    split = replace(ieee, dot_precision="bf16_split")

    def injection_grad(cfg):
        # Exercise P=9/PAD=16 in the core. The public API remains four-stream only.
        mixed, post = hc._HC.apply(*args, cfg)
        return torch.autograd.grad((mixed, post), args[-1], (dm, dp))[0]

    actual = injection_grad(split)
    assert actual.shape == args[-1].shape
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, injection_grad(ieee), atol=1e-4, rtol=0)


def test_mixed_tf32_flags_restored():
    args, _, _ = inputs(32, 16, 17)
    matmul, cudnn = torch.backends.cuda.matmul, torch.backends.cudnn
    original = matmul.allow_tf32, cudnn.allow_tf32
    try:
        matmul.allow_tf32, cudnn.allow_tf32 = True, False
        for mode in ("ieee", "bf16_split_bwd"):
            hc.hc_mix_inject(*args, HCConfig(channels=32, lowrank=16, dot_precision=mode))
            assert (matmul.allow_tf32, cudnn.allow_tf32) == (True, False)
    finally:
        matmul.allow_tf32, cudnn.allow_tf32 = original


def test_backward_only_bitwise_forward_at_1000_tokens():
    args, _, _ = inputs(2048, 256, 1000)
    ieee = HCConfig(dot_precision="ieee")
    split = replace(ieee, dot_precision="bf16_split_bwd")
    expected = hc.hc_mix_inject(*args, ieee)
    actual = hc.hc_mix_inject(*args, split)
    assert all(torch.equal(a, b) for a, b in zip(expected, actual, strict=True))


def test_zero_mixed_gradient_does_not_leak_gate_buffer():
    args, _, _ = inputs(24, 16, 257)
    cfg = HCConfig(channels=24, lowrank=16, dot_precision="bf16_split")
    mixed, _ = hc.hc_mix_inject(*args, cfg)
    mixed.backward(torch.zeros_like(mixed))
    assert args[2].grad.count_nonzero() == 0
    assert args[3].grad.count_nonzero() == 0
