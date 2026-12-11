import math

import pytest
import torch

from sm90_kernels import QSAAttentionConfig, cutedsl_sm90_ready
from sm90_kernels.qsa_attention import _compile, qsa_packed_attention
from sm90_kernels.reference import qsa_block_attention

SCALE = 1 / math.sqrt(256)


@pytest.fixture
def hopper():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("requires SM90")
    assert cutedsl_sm90_ready() == (True, None)
    return torch.device("cuda")


def metadata(values, device):
    return tuple(torch.tensor(x, dtype=torch.int32, device=device) for x in values)


def projections(t, s, g, device, hkv=2):
    rng = torch.Generator(device=device).manual_seed(7641)
    return tuple((torch.randn(shape, generator=rng, device=device) * 0.25)
                 .to(torch.bfloat16).requires_grad_()
                 for shape in ((t, g * hkv, 256), (s, hkv, 256), (s, hkv, 256)))


@pytest.mark.parametrize("t,s,nb,m", [(0, 4, 1, 1), (3, 0, 1, 1), (3, 4, 0, 1), (3, 4, 1, 0)])
def test_cpu_empty_shapes(t, s, nb, m):
    qkv = projections(t, s, 1, "cpu")
    ids = torch.full((t, m), -1, dtype=torch.int32)
    lo, hi, first, last = [torch.zeros(n, dtype=torch.int32) for n in (t, t, nb, nb)]
    out = qsa_packed_attention(*qkv, ids, lo, hi, first, last, SCALE)
    assert out.shape == qkv[0].shape and out.count_nonzero() == 0
    out.float().sum().backward()
    assert all(x.grad is not None and x.grad.count_nonzero() == 0 for x in qkv)


def test_cpu_contract_guards():
    q, k, v = projections(2, 4, 2, "cpu")
    ids, lo, hi, first, last = metadata(([[0], [0]], [0, 0], [2, 3], [0], [4]), "cpu")
    with pytest.raises(ValueError, match="aligned"):
        qsa_packed_attention(q.transpose(0, 1), k, v, ids, lo, hi, first, last, SCALE)
    offset = torch.zeros(q.numel() + 1, dtype=q.dtype)[1:].reshape_as(q)
    with pytest.raises(ValueError, match="aligned"):
        qsa_packed_attention(offset, k, v, ids, lo, hi, first, last, SCALE)
    with pytest.raises(ValueError, match="int32"):
        qsa_packed_attention(q, k, v, ids.long(), lo, hi, first, last, SCALE)
    with pytest.raises(ValueError, match="M_blk"):
        qsa_packed_attention(q, k, v, ids.expand(2, 769), lo, hi, first, last, SCALE)
    with pytest.raises(ValueError, match="dimension"):
        qsa_packed_attention(q, k, v, ids, lo, hi, first, last, SCALE, QSAAttentionConfig(head_dim=128))
    with pytest.raises(ValueError, match="SM90"):
        qsa_packed_attention(q, k, v, ids, lo, hi, first, last, SCALE)


def test_cpu_reference_bounds_and_nan():
    q = torch.zeros(3, 1, 256)
    k = torch.zeros(7, 1, 256)
    v = torch.arange(7.0).reshape(-1, 1, 1).expand_as(k).clone()
    v[4] = torch.nan
    args = metadata(([[0, 0], [1, -1], [0, 1]], [-10, 4, 6], [6, 4, 5], [0, 4], [4, 7]), "cpu")
    for dtype in (torch.float32, torch.float64):
        out = qsa_block_attention(q, k, v, *args, SCALE, dtype=dtype)
        assert out[0].eq(1.5).all() and out[1].isnan().all() and out[2].eq(0).all()
        assert out.dtype == dtype


def test_cpu_benchmark_routing():
    from sm90_kernels.benchmark import routing_ids

    hi = torch.arange(8192, 8201, dtype=torch.int32)
    window = routing_ids(hi, 512, "window")
    diverse = routing_ids(hi, 512, "diverse")
    assert window[:4].unique().numel() == 512
    assert diverse[:4].unique().numel() == 1538
    for ids in (window, diverse):
        assert ids.dtype == torch.int32 and ids.shape == (9, 512)
        assert ((ids >= 0) & (ids <= hi[:, None] // 4)).all()
        assert all(row.unique().numel() == 512 for row in ids)
    assert routing_ids(torch.tensor([0], dtype=torch.int32), 4, "diverse").tolist() == [[0, -1, -1, -1]]


def compare(actual, expected, rel_limit=1.5e-3, label=None):
    a, b = actual.double().flatten(), expected.double().flatten()
    assert torch.isfinite(a).all()
    if not b.count_nonzero():
        assert not a.count_nonzero()
        return
    rel = (a - b).norm() / b.norm()
    cosine = torch.nn.functional.cosine_similarity(a, b, dim=0)
    assert rel <= rel_limit and cosine >= 0.99999, (label, rel.item(), cosine.item())


@pytest.mark.parametrize("g", [1, 2, 3, 4, 6, 8, 12, 16, 24])
@pytest.mark.parametrize("t", [1, 5])
def test_gpu_packed_parity(hopper, g, t):
    qkv = projections(t, 19, g, hopper)
    ids, lo, hi, first, last = metadata((
        [[1, 0, 0], [2, 2, -1], [3, -1, -1], [4, 2, -1], [5, -1, -1]][:t],
        [0, 0, 9, 6, 18][:t], [5, 5, 8, 17, 18][:t],
        [0, 4, 6, 10, 14, 18], [4, 6, 10, 14, 18, 19]), hopper)
    args = ids, lo, hi, first, last
    for fp32 in (True, False):
        out = qsa_packed_attention(*qkv, *args, SCALE, QSAAttentionConfig(fp32_output_for_bwd=fp32))
        inputs = tuple(x.detach().double().requires_grad_() for x in qkv)
        expected = qsa_block_attention(*inputs, *args, SCALE)
        compare(out, expected.to(out.dtype), rel_limit=2.5e-3, label="out")
        upstream = torch.linspace(-1, 1, 256, device=hopper, dtype=torch.bfloat16).expand_as(out).contiguous()
        actual_grads = torch.autograd.grad(out, qkv, upstream)
        ref_grads = torch.autograd.grad(expected, inputs, upstream.double())
        for label, actual, ref in zip(("dQ", "dK", "dV"), actual_grads, ref_grads):
            compare(actual, ref.to(actual.dtype), rel_limit=3.5e-3, label=label)


def test_gpu_packed_parity_medium(hopper):
    t, s, g, hkv, width = 64, 256, 8, 2, 13
    qkv = projections(t, s, g, hopper, hkv=hkv)
    rows = torch.arange(t, dtype=torch.int32, device=hopper)
    cols = torch.arange(width, dtype=torch.int32, device=hopper)
    hi = s - t + rows
    # Each four-query group sees 22 distinct blocks inside its shared causal prefix.
    available = (hi - rows % 4) // 4 + 1
    ids = ((7 * (rows // 4) + 3 * (rows % 4))[:, None] + cols) % available[:, None]
    first = torch.arange(0, s, 4, dtype=torch.int32, device=hopper)
    args = ids, torch.zeros_like(hi), hi, first, first + 4
    out = qsa_packed_attention(*qkv, *args, SCALE)
    inputs = tuple(x.detach().double().requires_grad_() for x in qkv)
    expected = qsa_block_attention(*inputs, *args, SCALE)
    rng = torch.Generator(device=hopper).manual_seed(7642)
    upstream = torch.randn(out.shape, dtype=out.dtype, device=hopper, generator=rng)
    actual_grads = torch.autograd.grad(out, qkv, upstream)
    ref_grads = torch.autograd.grad(expected, inputs, upstream.double())
    compare(out, expected.to(out.dtype), rel_limit=2.5e-3, label="out")
    for label, actual, ref in zip(("dQ", "dK", "dV"), actual_grads, ref_grads):
        compare(actual, ref.to(actual.dtype), rel_limit=3.5e-3, label=label)


def test_gpu_union_max_and_collisions(hopper):
    n = 8192
    first = torch.arange(n, device=hopper, dtype=torch.int32) * 4
    last = first + 4
    q, k, v = projections(4, n * 4, 1, hopper, hkv=1)
    lo = first[:4] * 0
    hi = lo + k.shape[0] - 1
    # Multiplicative hash modulo 4096 maps b and b+4096 to the same slot.
    base = torch.arange(1536, device=hopper, dtype=torch.int32)
    ids = torch.cat((base, base + 4096)).reshape(4, 768)
    entries = torch.empty((1, 3072), dtype=torch.int32, device=hopper)
    counts = torch.empty(1, dtype=torch.int32, device=hopper)
    _compile("union", 1, 1, False)(ids, first, last, lo, hi, entries, counts, k.shape[0])
    membership = torch.tensor([1, 2, 4, 8], dtype=torch.int64, device=hopper)
    expected = ids.flatten().long() | (membership.repeat_interleave(768) << 28)
    assert counts.item() == 3072
    assert torch.equal(entries[0], expected.int())
    padded = torch.nn.functional.pad(ids[:, :512], (0, 1), value=-1)
    with torch.no_grad():
        one = qsa_packed_attention(q, k, v, padded, lo, hi, first, last, SCALE)
        two = qsa_packed_attention(q, k, v, padded.flip(1).contiguous(), lo, hi, first, last, SCALE)
    assert torch.equal(one.view(torch.int16), two.view(torch.int16))


@pytest.mark.parametrize("operand", ["k", "v"])
def test_gpu_empty_rows_and_nan(hopper, operand):
    q, k, v = projections(4, 5, 1, hopper, hkv=1)
    with torch.no_grad():
        (k if operand == "k" else v)[4, 0, 0] = torch.nan
    args = metadata(([[1], [-1], [1], [0]], [4, 0, 3, 1], [4, 4, 2, 1], [0, 4], [4, 5]), hopper)
    out = qsa_packed_attention(q, k, v, *args, SCALE)
    assert out[0].isnan().any() and out[1:3].eq(0).all()
    if operand == "k":
        assert torch.equal(out[3], v[1])


def test_gpu_single_padded_row(hopper):
    qkv = projections(1, 1, 1, hopper, hkv=1)
    args = metadata(([[-1]], [0], [0], [0], [1]), hopper)
    out = qsa_packed_attention(*qkv, *args, SCALE)
    assert out.eq(0).all() and out.grad_fn.saved_tensors[-1].eq(0).all()
    assert all(grad.eq(0).all() for grad in torch.autograd.grad(out.sum(), qkv))


def test_gpu_no_grad_aux_and_graph(hopper, monkeypatch):
    import sm90_kernels.qsa_attention as attention

    qkv = projections(5, 21, 8, hopper)
    args = metadata(([[0, 1]] * 5, [0] * 5, [7] * 5, [0, 4], [4, 8]), hopper)
    observed = []

    def compile_with_trace(kind, hq, hkv, fp32):
        fn = _compile(kind, hq, hkv, fp32)
        if kind != "forward":
            return fn

        def forward(*data):
            observed.append((fp32, data[10].shape))
            return fn(*data)
        return forward

    monkeypatch.setattr(attention, "_compile", compile_with_trace)
    with torch.no_grad():
        expected = qsa_packed_attention(*qkv, *args, SCALE)
        assert observed == [(False, (0, 16, 256))]
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = qsa_packed_attention(*qkv, *args, SCALE)
        graph.replay()
    assert torch.equal(out, expected)

    grad = torch.ones_like(expected)
    with torch.cuda.stream(torch.cuda.Stream()):
        out = qsa_packed_attention(*qkv, *args, SCALE)
        torch.autograd.grad(out, qkv, grad)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        train = qsa_packed_attention(*qkv, *args, SCALE)
        grads = torch.autograd.grad(train, qkv, grad)
    graph.replay()
    assert torch.equal(train, expected)
    assert all(x.isfinite().all() for x in grads)


def test_gpu_int64_offsets(hopper):
    t, s, hkv, g = 131073, 262145, 2, 32
    q = torch.zeros((t, hkv * g, 256), device=hopper, dtype=torch.bfloat16, requires_grad=True)
    k = torch.zeros((s, hkv, 256), device=hopper, dtype=q.dtype, requires_grad=True)
    v = torch.zeros_like(k, requires_grad=True)
    with torch.no_grad():
        v[-1] = 2
    ids = torch.full((t, 1), -1, device=hopper, dtype=torch.int32)
    ids[-1] = 0
    lo = torch.zeros(t, device=hopper, dtype=torch.int32)
    hi = lo + s - 1
    first, last = metadata(([s - 1], [s]), hopper)
    out = qsa_packed_attention(q, k, v, ids, lo, hi, first, last, SCALE)
    assert out[:-1].count_nonzero() == 0 and out[-1].eq(2).all()
    dq, dk, dv = torch.autograd.grad(out, (q, k, v), torch.ones_like(out))
    assert dq.count_nonzero() == 0 and dk.count_nonzero() == 0
    assert dv[:-1].count_nonzero() == 0 and dv[-1].eq(g).all()
