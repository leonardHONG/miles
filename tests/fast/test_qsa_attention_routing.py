"""CPU unit tests for QSA compact block-indexed routing and lazy fallback materialization."""

from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")

from miles.kernels.attention.qsa import qsa_block_ids_to_indexed_form  # noqa: E402
from miles_plugins.models.qwen3_8_next.ops import attention as attn_mod  # noqa: E402
from miles_plugins.models.qwen3_8_next.ops.qsa_indexer import (  # noqa: E402
    PackedBlockLayout,
    packed_positions,
)


def _legacy_bitmap_from_selection(selection, positions, cu, ratio):
    seq = positions.numel()
    layout = PackedBlockLayout(cu, positions, ratio)
    blk_base = layout.token_block_start.to(torch.int32)
    tok_base = layout.token_start.to(torch.int32)
    sel_bitmap = torch.zeros(seq, layout.num_blocks, dtype=torch.uint8)
    valid = selection >= 0
    if bool(valid.any()):
        rows = torch.arange(seq).unsqueeze(1).expand_as(selection)
        blk = blk_base.unsqueeze(1).long() + (selection - tok_base.unsqueeze(1)).div(ratio, rounding_mode="floor")
        sel_bitmap[rows[valid], blk[valid].long().clamp_(0, layout.num_blocks - 1)] = 1
    return sel_bitmap


def test_indexed_and_bitmap_materialization_match_legacy_selection():
    ratio = 4
    cu = torch.tensor([0, 7, 7, 16, 21], dtype=torch.int32)
    seq = int(cu[-1])
    positions = packed_positions(cu, seq)
    layout = PackedBlockLayout(cu, positions, ratio, cu_seqlens_host=[0, 7, 7, 16, 21])

    # Sequence-local complete block IDs (including -1 padding and duplicates).
    block_ids = torch.full((seq, 3), -1, dtype=torch.int32)
    for t in range(seq):
        complete = (int(positions[t]) + 1) // ratio
        if complete > 0:
            block_ids[t, 0] = 0
            block_ids[t, 1] = complete - 1
            if complete > 1:
                block_ids[t, 2] = 0  # duplicate block

    rows = torch.arange(seq, dtype=torch.int32)
    global_blocks, lo, hi = qsa_block_ids_to_indexed_form(
        block_ids, positions, rows, layout.token_block_start, layout.token_start, ratio
    )
    bitmap, lo_b, hi_b, *_ = attn_mod._materialize_bitmap_from_indexed(global_blocks, lo, hi, layout, ratio)

    expanded = attn_mod._expand_block_ids_to_token_selection(block_ids, positions, layout, seq, ratio, token_topk=12)
    legacy_bitmap = _legacy_bitmap_from_selection(expanded, positions, cu, ratio)

    assert torch.equal(bitmap, legacy_bitmap)
    assert bitmap.is_contiguous()
    assert bitmap.untyped_storage().nbytes() == seq * layout.num_blocks + 1
    assert torch.equal(lo_b, layout.token_start.to(torch.int32))
    assert torch.equal(hi_b, rows)

    # Large int64 out-of-range block IDs and negative positions must NOT wrap mod 2^32.
    bad_blk = torch.tensor([[1 << 32]], dtype=torch.int64)
    pos_ok = torch.tensor([3], dtype=torch.int64)
    row_ok = torch.tensor([0], dtype=torch.int64)
    zero_b = torch.zeros(1, dtype=torch.int64)
    gb_bad, _, _ = qsa_block_ids_to_indexed_form(bad_blk, pos_ok, row_ok, zero_b, zero_b, ratio)
    assert gb_bad.tolist() == [[-1, -1]]

    bad_pos = torch.tensor([-(1 << 32)], dtype=torch.int64)
    gb_bad_p, _, _ = qsa_block_ids_to_indexed_form(torch.tensor([[0]], dtype=torch.int64), bad_pos, row_ok, zero_b, zero_b, ratio)
    assert gb_bad_p.tolist() == [[-1, -1]]

    # Unrepresentable int64 output offsets (>= 2^31) must be invalidated rather than wrapped to 0.
    big_base = torch.tensor([1 << 32], dtype=torch.int64)
    gb_big, lo_big, hi_big = qsa_block_ids_to_indexed_form(
        torch.tensor([[0]], dtype=torch.int64), pos_ok, row_ok, big_base, zero_b, ratio
    )
    assert gb_big.tolist() == [[-1, -1]]
    gb_big_tok, lo_big_tok, hi_big_tok = qsa_block_ids_to_indexed_form(
        torch.tensor([[0]], dtype=torch.int64), pos_ok, row_ok, zero_b, big_base, ratio
    )
    assert gb_big_tok.tolist() == [[-1, -1]] and lo_big_tok.tolist() == [0] and hi_big_tok.tolist() == [-1]


def test_core_attention_empty_query_fp32_fallback_and_sbhd_no_bitmap(monkeypatch):
    cfg = SimpleNamespace(kv_channels=16)
    owner = SimpleNamespace(_qsa_routing=None, _qsa_selection=None, _qsa_block_form=None)
    core = attn_mod.Qwen38NextQSACoreAttention.__new__(attn_mod.Qwen38NextQSACoreAttention)
    torch.nn.Module.__init__(core)
    object.__setattr__(core, "_owner", owner)
    core.softmax_scale = cfg.kv_channels**-0.5

    # 1) Empty 3D THD & 4D SBHD queries must return exact shape AND preserve Q/K/V autograd graph.
    owner._qsa_routing = (
        torch.empty((0, 2), dtype=torch.int32),
        torch.empty((0,), dtype=torch.long),
        None,
        None,
        0,
        4,
        8,
    )
    q_empty = torch.empty((0, 4, 16), dtype=torch.bfloat16, requires_grad=True)
    k_empty = torch.empty((0, 2, 16), dtype=torch.bfloat16, requires_grad=True)
    v_empty = torch.empty((0, 2, 16), dtype=torch.bfloat16, requires_grad=True)
    out_empty = core.forward(q_empty, k_empty, v_empty)
    assert out_empty.shape == (0, 64) and out_empty.requires_grad
    out_empty.sum().backward()
    assert q_empty.grad is not None and k_empty.grad is not None and v_empty.grad is not None

    q_empty_4d = torch.empty((0, 2, 4, 16), dtype=torch.bfloat16, requires_grad=True)
    k_empty_4d = torch.empty((0, 2, 2, 16), dtype=torch.bfloat16, requires_grad=True)
    v_empty_4d = torch.empty((0, 2, 2, 16), dtype=torch.bfloat16, requires_grad=True)
    out_empty_4d = core.forward(q_empty_4d, k_empty_4d, v_empty_4d)
    assert out_empty_4d.shape == (0, 2, 64) and out_empty_4d.requires_grad
    out_empty_4d.sum().backward()
    assert q_empty_4d.grad is not None and k_empty_4d.grad is not None and v_empty_4d.grad is not None

    # Empty batch dimension (b == 0) in 4D SBHD must also preserve shape and gradients without torch.stack([]).
    q_empty_b = torch.empty((3, 0, 4, 16), dtype=torch.bfloat16, requires_grad=True)
    k_empty_b = torch.empty((3, 0, 2, 16), dtype=torch.bfloat16, requires_grad=True)
    v_empty_b = torch.empty((3, 0, 2, 16), dtype=torch.bfloat16, requires_grad=True)
    out_empty_b = core.forward(q_empty_b, k_empty_b, v_empty_b)
    assert out_empty_b.shape == (3, 0, 64) and out_empty_b.requires_grad
    out_empty_b.sum().backward()
    assert q_empty_b.grad is not None and k_empty_b.grad is not None and v_empty_b.grad is not None

    # 2) Non-Blackwell / FP32 Q/K/V falls back to bitmap route without crashing even when routing is compact.
    cu = torch.tensor([0, 8], dtype=torch.int32)
    pos = packed_positions(cu, 8)
    layout = PackedBlockLayout(cu, pos, 4, cu_seqlens_host=[0, 8])
    block_ids = torch.zeros((8, 2), dtype=torch.int32)
    owner._qsa_routing = (block_ids, pos, layout, cu, 8, 4, 8)

    captured = {}

    def _fake_block_sparse(q, k, v, sel_bitmap, lo, hi, blk_base, tok_base, bf, bl, scale, blk):
        captured["bitmap_shape"] = tuple(sel_bitmap.shape)
        return torch.zeros_like(q)

    monkeypatch.setattr(attn_mod, "qsa_block_sparse_attention", _fake_block_sparse)
    q_fp32 = torch.randn(8, 4, 16, dtype=torch.float32)
    k_fp32 = torch.randn(8, 2, 16, dtype=torch.float32)
    out_thd = core.forward(q_fp32, k_fp32, k_fp32)
    assert out_thd.shape == (8, 64)
    assert captured["bitmap_shape"] == (8, 2)

    # 3) 4D SBHD must NOT materialize any dense bitmap.
    def _forbid_bitmap(*args, **kwargs):
        raise AssertionError("4D SBHD path must not materialize dense bitmap")

    monkeypatch.setattr(attn_mod, "_materialize_bitmap_from_indexed", _forbid_bitmap)
    monkeypatch.setattr(attn_mod, "qsa_sparse_attention", lambda q, k, v, sel, scale: torch.zeros_like(q))
    q_sbhd = torch.randn(8, 1, 4, 16, dtype=torch.float32)
    k_sbhd = torch.randn(8, 1, 2, 16, dtype=torch.float32)
    out_sbhd = core.forward(q_sbhd, k_sbhd, k_sbhd)
    assert out_sbhd.shape == (8, 1, 64)


def test_backend_policy_env_validation(monkeypatch):
    monkeypatch.setenv("MILES_QSA_BACKEND", "auto")
    assert attn_mod._qsa_backend_policy() == "auto"
    monkeypatch.setenv("MILES_QSA_BACKEND", "triton")
    assert attn_mod._qsa_backend_policy() == "bitmap"
    monkeypatch.setenv("MILES_QSA_BACKEND", "cutedsl")
    assert attn_mod._qsa_backend_policy() == "cutedsl"
    monkeypatch.setenv("MILES_QSA_BACKEND", "bogus")
    with pytest.raises(ValueError):
        attn_mod._qsa_backend_policy()


def test_attention_forward_threads_upstream_cu_seqlens_host_and_runs_indexer_pre_hooks(monkeypatch):
    captured = {"pre_hooks": 0}
    orig_get_layout = attn_mod.get_packed_block_layout

    def _spy_get_layout(cu, seq, ratio, *, cu_seqlens_host=None, cache_owner=None):
        captured["cu_seqlens_host"] = cu_seqlens_host
        return orig_get_layout(cu, seq, ratio, cu_seqlens_host=cu_seqlens_host, cache_owner=cache_owner)

    monkeypatch.setattr(attn_mod, "get_packed_block_layout", _spy_get_layout)
    monkeypatch.setattr(attn_mod.SelfAttention, "forward", lambda self, hs, *a, **kw: (hs, None))

    class _StubIndexer(torch.nn.Module):
        token_topk = 8

        def forward(self, hs, pos, rope, *, packed_layout=None, return_block_ids=False):
            captured["return_block_ids"] = return_block_ids
            return torch.zeros((hs.shape[0], 2), dtype=torch.int32)

    attn = attn_mod.Qwen38NextAttention.__new__(attn_mod.Qwen38NextAttention)
    torch.nn.Module.__init__(attn)
    attn.config = SimpleNamespace(sequence_parallel=False)
    attn.compress_ratio = 4
    attn.indexer = _StubIndexer()
    attn.indexer.register_forward_pre_hook(lambda _mod, _inp: captured.__setitem__("pre_hooks", captured["pre_hooks"] + 1))
    attn._qsa_routing = None
    attn._qsa_selection = None
    attn._qsa_block_form = None
    attn._qsa_cu_seqlens = None

    packed = SimpleNamespace(cu_seqlens_q=torch.tensor([0, 4, 8], dtype=torch.int32), cu_seqlens_host=(0, 4, 8))
    hs = torch.randn(8, 1, 16)
    rope = torch.zeros(16, 1, 1, 8)
    attn.forward(hs, packed_seq_params=packed, rotary_pos_emb=rope)
    assert captured["cu_seqlens_host"] == (0, 4, 8)
    assert captured["return_block_ids"] is True
    assert captured["pre_hooks"] == 1
