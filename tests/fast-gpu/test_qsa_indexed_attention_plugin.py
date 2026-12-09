"""Blackwell GPU plugin integration tests for Qwen3.8 / Qwen4 QSA compact-indexed attention."""

from tests.ci.ci_register import register_cuda_ci

register_cuda_ci(
    est_time=180,
    suite="stage-c-4-gpu-b200",
    labels=["miles-plugin"],
    hardware=["hopper", "blackwell"],
    num_gpus=1,
)

from types import SimpleNamespace  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required"),
    pytest.mark.skipif(
        not (torch.cuda.is_available() and torch.cuda.get_device_capability()[0] in (9, 10)),
        reason="Hopper SM90 or Blackwell SM100/SM103 GPU required",
    ),
]

from miles.kernels.attention.qsa import (  # noqa: E402
    can_use_qsa_indexed_block_attention_spec,
    qsa_block_ids_to_indexed_form,
)
from miles.kernels.quant.fake_quant import fake_quant_compressed_kv  # noqa: E402
from miles_plugins.models.qwen3_8_next.ops import attention as attn_mod  # noqa: E402
from miles_plugins.models.qwen3_8_next.ops.qsa_indexer import (  # noqa: E402
    PackedBlockLayout,
    packed_positions,
)

BLK = 4
DIM = 256


def _make_core(owner):
    core = attn_mod.Qwen38NextQSACoreAttention.__new__(attn_mod.Qwen38NextQSACoreAttention)
    torch.nn.Module.__init__(core)
    object.__setattr__(core, "_owner", owner)
    core.softmax_scale = DIM**-0.5
    return core


def _make_packed_routing(dev: torch.device, seed: int):
    torch.manual_seed(seed)
    cu_host = [0, 19, 55, 64]
    cu = torch.tensor(cu_host, dtype=torch.int32, device=dev)
    seq = cu_host[-1]
    positions = packed_positions(cu, seq)
    layout = PackedBlockLayout(cu, positions, BLK, cu_seqlens_host=cu_host)

    k_sel = 6
    block_ids = torch.full((seq, k_sel), -1, dtype=torch.int32, device=dev)
    for t in range(seq):
        complete = (int(positions[t]) + 1) // BLK
        if complete > 0:
            chosen = torch.randperm(complete, device=dev)[: min(complete, k_sel)]
            block_ids[t, : chosen.numel()] = chosen.to(torch.int32)
    return (block_ids, positions, layout, cu, seq, BLK, k_sel * BLK), seq


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.float() - b.float()).norm() / (b.float().norm() + 1e-8))


@pytest.mark.parametrize(
    "hq,hkv,fake_quant_kv",
    [
        (24, 2, False),  # Qwen3.8-Flash-Next
        (16, 2, True),   # Qwen4-35B-A3B with real per-16-element compressed-KV fake-quant + STE
    ],
)
def test_core_attention_blackwell_indexed_matches_bitmap_and_skips_bitmap_alloc(monkeypatch, hq, hkv, fake_quant_kv):
    dev = torch.device("cuda")
    if not can_use_qsa_indexed_block_attention_spec(dev, torch.bfloat16, DIM, BLK, hq, hkv):
        pytest.skip("Blackwell CuTeDSL backend unavailable")

    routing, seq = _make_packed_routing(dev, seed=42 + hq)
    owner = SimpleNamespace(_qsa_routing=routing, _qsa_selection=None, _qsa_block_form=None)
    core = _make_core(owner)

    q_base = torch.randn(seq, hq, DIM, device=dev, dtype=torch.bfloat16)
    k_base = torch.randn(seq, hkv, DIM, device=dev, dtype=torch.bfloat16)
    v_base = torch.randn(seq, hkv, DIM, device=dev, dtype=torch.bfloat16)
    grad_out = torch.randn(seq, hq * DIM, device=dev, dtype=torch.bfloat16)

    # 1) Indexed CuTeDSL route: assert dense bitmap builder is never called.
    q_idx = q_base.clone().requires_grad_(True)
    k_idx = k_base.clone().requires_grad_(True)
    v_idx = v_base.clone().requires_grad_(True)
    k_in = fake_quant_compressed_kv(k_idx) if fake_quant_kv else k_idx
    v_in = fake_quant_compressed_kv(v_idx) if fake_quant_kv else v_idx

    monkeypatch.setenv("MILES_QSA_BACKEND", "cutedsl")
    monkeypatch.setattr(
        attn_mod,
        "_materialize_bitmap_from_indexed",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("Blackwell indexed route must not build dense bitmap")),
    )
    out_idx = core.forward(q_idx, k_in, v_in)
    out_idx.backward(grad_out)

    # 2) Bitmap fallback route (restore helper and force MILES_QSA_BACKEND=bitmap).
    monkeypatch.undo()
    monkeypatch.setenv("MILES_QSA_BACKEND", "bitmap")
    q_bmp = q_base.clone().requires_grad_(True)
    k_bmp = k_base.clone().requires_grad_(True)
    v_bmp = v_base.clone().requires_grad_(True)
    k_bmp_in = fake_quant_compressed_kv(k_bmp) if fake_quant_kv else k_bmp
    v_bmp_in = fake_quant_compressed_kv(v_bmp) if fake_quant_kv else v_bmp

    out_bmp = core.forward(q_bmp, k_bmp_in, v_bmp_in)
    out_bmp.backward(grad_out)

    assert _rel(out_idx, out_bmp) < 1e-2
    assert _rel(q_idx.grad, q_bmp.grad) < 2e-2
    assert _rel(k_idx.grad, k_bmp.grad) < 2e-2
    assert _rel(v_idx.grad, v_bmp.grad) < 2e-2


def test_core_attention_fp32_fallback_matches_torch_reference(monkeypatch):
    """Independent of CuTeDSL availability, FP32 Q/K/V falls back to bitmap kernel with exact parity."""
    dev = torch.device("cuda")
    hq, hkv = 16, 2
    routing, seq = _make_packed_routing(dev, seed=99)
    block_ids, positions, layout, _cu, _seq, ratio, _topk = routing
    owner = SimpleNamespace(_qsa_routing=routing, _qsa_selection=None, _qsa_block_form=None)
    core = _make_core(owner)

    monkeypatch.setenv("MILES_QSA_BACKEND", "auto")
    q = torch.randn(seq, hq, DIM, device=dev, dtype=torch.float32, requires_grad=True)
    k = torch.randn(seq, hkv, DIM, device=dev, dtype=torch.float32, requires_grad=True)
    v = torch.randn(seq, hkv, DIM, device=dev, dtype=torch.float32, requires_grad=True)
    grad_out = torch.randn(seq, hq * DIM, device=dev, dtype=torch.float32)

    out = core.forward(q, k, v)
    out.backward(grad_out)

    # Independent PyTorch reference using the same block mask.
    rows = torch.arange(seq, dtype=torch.int32, device=dev)
    global_blocks, lo, hi = qsa_block_ids_to_indexed_form(
        block_ids, positions, rows, layout.token_block_start, layout.token_start, ratio
    )
    bitmap, *_ = attn_mod._materialize_bitmap_from_indexed(global_blocks, lo, hi, layout, ratio)
    key_blk = layout.token_block  # [seq]
    tok_idx = torch.arange(seq, device=dev).unsqueeze(0)
    mask = bitmap[:, key_blk].bool() & (tok_idx >= lo.unsqueeze(1)) & (tok_idx <= hi.unsqueeze(1))

    rq, rk, rv = (t.detach().clone().requires_grad_(True) for t in (q, k, v))
    kf = rk.repeat_interleave(hq // hkv, dim=1)
    vf = rv.repeat_interleave(hq // hkv, dim=1)
    scores = torch.einsum("thd,shd->hts", rq, kf) * (DIM**-0.5)
    probs = torch.softmax(scores.masked_fill(~mask.unsqueeze(0), float("-inf")), dim=-1)
    ref = torch.einsum("hts,shd->thd", probs, vf).reshape(seq, hq * DIM)
    ref.backward(grad_out)

    assert out.dtype == torch.float32
    assert _rel(out, ref) < 1e-2
    assert _rel(q.grad, rq.grad) < 2e-2
    assert _rel(k.grad, rk.grad) < 2e-2
    assert _rel(v.grad, rv.grad) < 2e-2

    # Verify CUDA Triton qsa_block_ids_to_indexed_form INT32_MAX representability boundary (selected + tail).
    i32_max = 0x7FFFFFFF
    blk_in = torch.tensor([[0], [0]], dtype=torch.int64, device=dev)
    pos_in = torch.tensor([4, 4], dtype=torch.int64, device=dev)  # complete=1, tail=(4+1)%4!=0 -> blk_base+1
    rows_in = torch.tensor([0, 1], dtype=torch.int64, device=dev)
    blk_starts = torch.tensor([i32_max - 1, i32_max], dtype=torch.int64, device=dev)
    tok_starts = torch.tensor([0, 0], dtype=torch.int64, device=dev)
    gb_cuda, lo_cuda, hi_cuda = qsa_block_ids_to_indexed_form(blk_in, pos_in, rows_in, blk_starts, tok_starts, BLK)
    assert gb_cuda.cpu().tolist() == [[i32_max - 1, i32_max], [i32_max, -1]]
    assert lo_cuda.cpu().tolist() == [0, 0] and hi_cuda.cpu().tolist() == [0, 1]
