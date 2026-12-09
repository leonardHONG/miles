"""Blackwell GPU torch-reference parity tests for CuTeDSL QSA block-indexed attention."""

from tests.ci.ci_register import register_cuda_ci

register_cuda_ci(
    est_time=180,
    suite="stage-c-4-gpu-b200",
    labels=["precision"],
    hardware=["hopper", "blackwell"],
    num_gpus=1,
)

import gc  # noqa: E402
import weakref  # noqa: E402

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
    QSAIndexedAttentionConfig,
    can_use_qsa_indexed_block_attention,
    can_use_qsa_indexed_block_attention_spec,
    qsa_indexed_block_attention,
)

BLK = 4
DIM = 256


def _require_cutedsl():
    if not can_use_qsa_indexed_block_attention_spec(torch.device("cuda"), torch.bfloat16, DIM, BLK, 24, 2):
        pytest.skip("Blackwell CuTeDSL backend (cutlass.cute / quack) not available")


def _build_block_grid(doc_lens: list[int], device: torch.device) -> tuple[torch.Tensor, torch.Tensor, list[tuple[int, int, int, int]]]:
    """Self-contained packed document block-grid fixture (no miles_plugins dependency)."""
    firsts, lasts, docs = [], [], []
    tok_off = 0
    blk_off = 0
    for length in doc_lens:
        n_blk = (length + BLK - 1) // BLK
        for lb in range(n_blk):
            f = tok_off + lb * BLK
            l = min(f + BLK, tok_off + length) - 1
            firsts.append(f)
            lasts.append(l)
        docs.append((tok_off, length, blk_off, n_blk))
        tok_off += length
        blk_off += n_blk
    return (
        torch.tensor(firsts, dtype=torch.int32, device=device),
        torch.tensor(lasts, dtype=torch.int32, device=device),
        docs,
    )


def _reference_block_indexed_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    global_block_ids: torch.Tensor,
    lo: torch.Tensor,
    hi: torch.Tensor,
    block_first: torch.Tensor,
    block_last: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    """Independent FP32 PyTorch oracle with deduplicated block set semantics."""
    t_len, hq, dim = q.shape
    skv, hkv, _ = k.shape
    group = hq // hkv
    nb = block_first.numel()

    mask = torch.zeros((t_len, skv), dtype=torch.bool, device=q.device)
    blk_cpu = global_block_ids.cpu().tolist()
    lo_cpu = lo.cpu().tolist()
    hi_cpu = hi.cpu().tolist()
    bf_cpu = block_first.cpu().tolist()
    bl_cpu = block_last.cpu().tolist()
    for qi in range(t_len):
        lo_q = max(0, lo_cpu[qi])
        hi_q = min(skv - 1, hi_cpu[qi])
        if lo_q > hi_q:
            continue
        seen = set()
        for b in blk_cpu[qi]:
            if 0 <= b < nb and b not in seen:
                seen.add(b)
                f = max(bf_cpu[b], lo_q)
                l = min(bl_cpu[b], hi_q)
                if f <= l:
                    mask[qi, f : l + 1] = True

    qf = q.float()
    kf = k.float().repeat_interleave(group, dim=1)
    vf = v.float().repeat_interleave(group, dim=1)
    # [Hq, T, S]
    scores = torch.einsum("thd,shd->hts", qf, kf) * scale
    scores = scores.masked_fill(~mask.unsqueeze(0), float("-inf"))
    has_any = mask.any(dim=-1)  # [T]
    probs = torch.softmax(scores, dim=-1)
    probs = torch.where(has_any[None, :, None], probs, torch.zeros_like(probs))
    out = torch.einsum("hts,shd->thd", probs, vf)
    return out.to(q.dtype)


def _rel_err(got: torch.Tensor, ref: torch.Tensor) -> float:
    return float((got.float() - ref.float()).norm() / (ref.float().norm() + 1e-8))


def _assert_close_rel_or_zero(got: torch.Tensor, ref: torch.Tensor, rtol: float, atol: float = 1e-3) -> None:
    if float(ref.float().norm()) < 1e-6:
        assert float((got.float() - ref.float()).abs().max()) < atol
    else:
        assert _rel_err(got, ref) < rtol


@pytest.mark.parametrize("pack4_mode", ["auto", "on", "off"])
@pytest.mark.parametrize(
    "hq,hkv,doc_lens",
    [
        (24, 2, [19, 37, 5]),  # Qwen3.8-Flash-Next (G=12)
        (16, 2, [23, 41, 3]),  # Qwen4-35B-A3B (G=8)
        (2, 2, [13, 7]),       # G=1
        (8, 2, [17]),          # G=4
        (12, 2, [15, 9]),      # G=6
        (32, 2, [11, 13]),     # G=16 (> g_tile=12, multi-hb)
        (24, 1, [9, 12]),      # G=24 (> g_tile=12, multi-hb)
        (24, 2, [1]),          # single token T=1
    ],
)
def test_forward_backward_matches_torch_reference(hq, hkv, doc_lens, pack4_mode):
    _require_cutedsl()
    torch.manual_seed(100 + hq * 7 + hkv)
    dev = torch.device("cuda")
    bf, bl, docs = _build_block_grid(doc_lens, dev)
    t_len = sum(doc_lens)
    m_blk = 12
    blk_ids = torch.full((t_len, m_blk), -1, dtype=torch.int32, device=dev)
    lo = torch.zeros(t_len, dtype=torch.int32, device=dev)
    hi = torch.zeros(t_len, dtype=torch.int32, device=dev)
    for tok_off, length, blk_off, n_blk in docs:
        for p in range(length):
            qi = tok_off + p
            lo[qi] = tok_off
            hi[qi] = qi
            avail = min(n_blk, (p // BLK) + 1)
            chosen = torch.randperm(avail, device=dev)[: min(avail, m_blk)] + blk_off
            blk_ids[qi, : chosen.numel()] = chosen.to(torch.int32)

    q = torch.randn(t_len, hq, DIM, device=dev, dtype=torch.bfloat16)
    k = torch.randn(t_len, hkv, DIM, device=dev, dtype=torch.bfloat16)
    v = torch.randn(t_len, hkv, DIM, device=dev, dtype=torch.bfloat16)
    # Give each head a distinct scale to catch cross-head indexing bugs.
    q = (q * torch.linspace(0.5, 1.5, hq, device=dev, dtype=torch.bfloat16)[None, :, None]).detach().requires_grad_(True)
    k = (k * torch.linspace(0.7, 1.3, hkv, device=dev, dtype=torch.bfloat16)[None, :, None]).detach().requires_grad_(True)
    v = (v * torch.linspace(0.6, 1.4, hkv, device=dev, dtype=torch.bfloat16)[None, :, None]).detach().requires_grad_(True)
    grad_out = torch.randn_like(q)
    scale = DIM**-0.5

    cfg = QSAIndexedAttentionConfig(pack4_mode=pack4_mode)
    out = qsa_indexed_block_attention(q, k, v, blk_ids, lo, hi, bf, bl, bf.numel(), scale, BLK, config=cfg)
    out.backward(grad_out)

    rq = q.detach().clone().requires_grad_(True)
    rk = k.detach().clone().requires_grad_(True)
    rv = v.detach().clone().requires_grad_(True)
    ref_out = _reference_block_indexed_attention(rq, rk, rv, blk_ids, lo, hi, bf, bl, scale)
    ref_out.backward(grad_out)

    _assert_close_rel_or_zero(out, ref_out, rtol=1e-2)
    _assert_close_rel_or_zero(q.grad, rq.grad, rtol=2e-2)
    _assert_close_rel_or_zero(k.grad, rk.grad, rtol=2e-2)
    _assert_close_rel_or_zero(v.grad, rv.grad, rtol=2e-2)


@pytest.mark.parametrize(
    "cfg,expect_fallback",
    [
        (QSAIndexedAttentionConfig(pack4_mode="on"), False),
        (QSAIndexedAttentionConfig(pack4_mode="off"), False),
        (QSAIndexedAttentionConfig(pack4_mode="auto", pack4_ratio=1.0), True),
    ],
)
def test_duplicate_block_ids_consistent_between_forward_and_backward(cfg, expect_fallback):
    _require_cutedsl()
    from miles.kernels.attention.qsa.cute.attention import _device_arch, build_pack4_union

    torch.manual_seed(7)
    dev = torch.device("cuda")
    # 32 blocks (128 tokens) with 4 mostly disjoint rows so union size (28) exceeds the 16-block fallback floor.
    skv = 128
    bf, bl, _ = _build_block_grid([skv], dev)
    blk_ids = torch.tensor(
        [
            [0, 0, 1, 2, 3, 4, 5, 6, 1, -1],
            [7, 7, 8, 9, 10, 11, 12, 13, 8, -1],
            [14, 15, 14, 16, 17, 18, 19, 20, -1, -1],
            [21, 22, 23, 24, 25, 26, 27, 21, -1, -1],
            [0, 0, 1, -1, -1, -1, -1, -1, -1, -1],  # T=5 also exercises G=2 TVM-FFI off-mode shape binding
        ],
        dtype=torch.int32,
        device=dev,
    )
    lo = torch.zeros(5, dtype=torch.int32, device=dev)
    hi = torch.full((5,), skv - 1, dtype=torch.int32, device=dev)

    if expect_fallback:
        _, g_cnts, _, fb_cnt, _ = build_pack4_union(
            blk_ids, bf, bl, lo, hi, skv, arch=_device_arch(dev), config=cfg
        )
        assert int(g_cnts[0].item()) == 28
        assert int(fb_cnt.item()) >= 1

    q = torch.randn(5, 16, DIM, device=dev, dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(skv, 2, DIM, device=dev, dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn(skv, 2, DIM, device=dev, dtype=torch.bfloat16, requires_grad=True)
    grad_out = torch.randn_like(q)
    scale = DIM**-0.5

    out = qsa_indexed_block_attention(q, k, v, blk_ids, lo, hi, bf, bl, bf.numel(), scale, BLK, config=cfg)
    out.backward(grad_out)

    rq, rk, rv = (t.detach().clone().requires_grad_(True) for t in (q, k, v))
    ref = _reference_block_indexed_attention(rq, rk, rv, blk_ids, lo, hi, bf, bl, scale)
    ref.backward(grad_out)

    assert _rel_err(out, ref) < 1e-2
    assert _rel_err(q.grad, rq.grad) < 2e-2
    assert _rel_err(k.grad, rk.grad) < 2e-2
    assert _rel_err(v.grad, rv.grad) < 2e-2


@pytest.mark.parametrize("pack4_mode", ["on", "auto", "off"])
def test_forward_bitwise_deterministic_under_hash_collisions(pack4_mode):
    """Blocks 656 and 4096 collide to hash slot 592 across concurrent warps (slots 0 and 32)."""
    _require_cutedsl()
    from miles.kernels.attention.qsa.cute.attention import _device_arch, build_pack4_union

    torch.manual_seed(11)
    dev = torch.device("cuda")
    num_blocks = 4100
    skv = num_blocks * BLK
    bf = torch.arange(num_blocks, dtype=torch.int32, device=dev) * BLK
    bl = bf + (BLK - 1)

    # Put colliding 656 at slot 0 (warp 0 lane 0) and 4096 at slot 32 (warp 1 lane 0) so warps race concurrently.
    m_blk = 64
    blk_ids = torch.full((4, m_blk), -1, dtype=torch.int32, device=dev)
    for row in range(4):
        blk_ids[row, 0] = 656
        blk_ids[row, 32] = 4096
        for i in range(15):
            blk_ids[row, 1 + i] = i
    lo = torch.zeros(4, dtype=torch.int32, device=dev)
    hi = torch.full((4,), skv - 1, dtype=torch.int32, device=dev)

    # Verify canonical strictly sorted union prefix and exact query mask directly.
    cfg = QSAIndexedAttentionConfig(pack4_mode=pack4_mode)
    ue, gc_t, _, _, _ = build_pack4_union(blk_ids, bf, bl, lo, hi, skv, arch=_device_arch(dev), config=cfg)
    cnt = int(gc_t[0].item())
    assert cnt == 17
    prefix = ue[0, :cnt].cpu().tolist()
    assert [e & 0x0FFFFFFF for e in prefix] == [*range(15), 656, 4096]
    assert all(((e >> 28) & 0xF) == 0xF for e in prefix)

    q = torch.randn(4, 24, DIM, device=dev, dtype=torch.bfloat16)
    k = torch.randn(skv, 2, DIM, device=dev, dtype=torch.bfloat16)
    v = torch.randn(skv, 2, DIM, device=dev, dtype=torch.bfloat16)
    scale = DIM**-0.5

    ref_out = qsa_indexed_block_attention(q, k, v, blk_ids, lo, hi, bf, bl, num_blocks, scale, BLK, config=cfg)
    for _ in range(10):
        got = qsa_indexed_block_attention(q, k, v, blk_ids, lo, hi, bf, bl, num_blocks, scale, BLK, config=cfg)
        assert torch.equal(got, ref_out)


def test_pack4_union_empty_group_and_max_3072_disjoint_blocks():
    """Verify bitonic sort prefix for both empty groups and max 4*768=3072 disjoint blocks (pads to 4096)."""
    _require_cutedsl()
    from miles.kernels.attention.qsa.cute.attention import _device_arch, build_pack4_union

    dev = torch.device("cuda")
    num_blocks = 3072
    skv = num_blocks * BLK
    bf = torch.arange(num_blocks, dtype=torch.int32, device=dev) * BLK
    bl = bf + (BLK - 1)
    # Group 0: all empty (-1). Group 1: 4 completely disjoint rows of 768 blocks each (total 3072).
    blk_ids = torch.full((8, 768), -1, dtype=torch.int32, device=dev)
    for p in range(4):
        blk_ids[4 + p] = torch.arange(p * 768, (p + 1) * 768, dtype=torch.int32, device=dev).flip(0)
    lo = torch.zeros(8, dtype=torch.int32, device=dev)
    hi = torch.full((8,), skv - 1, dtype=torch.int32, device=dev)
    cfg = QSAIndexedAttentionConfig(pack4_mode="on")

    ue, gc_t, _, _, _ = build_pack4_union(blk_ids, bf, bl, lo, hi, skv, arch=_device_arch(dev), config=cfg)
    assert int(gc_t[0].item()) == 0
    assert int(gc_t[1].item()) == 3072
    entries = ue[1, :3072].cpu().tolist()
    assert [e & 0x0FFFFFFF for e in entries] == list(range(3072))
    assert [((e >> 28) & 0xF) for e in entries] == [1 << (i // 768) for i in range(3072)]


def test_backward_pipeline_reuse_over_three_tiles():
    """Exercise >= 33 unique union blocks (>= 3 x 16-block tiles) to cover tile+2 2-stage SMEM reuse."""
    _require_cutedsl()
    torch.manual_seed(19)
    dev = torch.device("cuda")
    skv = 160  # 40 blocks -> 3 tiles (16 + 16 + 8)
    bf, bl, _ = _build_block_grid([skv], dev)
    blk_ids = torch.arange(40, dtype=torch.int32, device=dev).unsqueeze(0).expand(4, 40).contiguous()
    lo = torch.zeros(4, dtype=torch.int32, device=dev)
    hi = torch.full((4,), skv - 1, dtype=torch.int32, device=dev)

    q = torch.randn(4, 24, DIM, device=dev, dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(skv, 2, DIM, device=dev, dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn(skv, 2, DIM, device=dev, dtype=torch.bfloat16, requires_grad=True)
    grad_out = torch.randn_like(q)
    scale = DIM**-0.5

    out = qsa_indexed_block_attention(q, k, v, blk_ids, lo, hi, bf, bl, 40, scale, BLK)
    out.backward(grad_out)

    rq, rk, rv = (t.detach().clone().requires_grad_(True) for t in (q, k, v))
    ref = _reference_block_indexed_attention(rq, rk, rv, blk_ids, lo, hi, bf, bl, scale)
    ref.backward(grad_out)

    _assert_close_rel_or_zero(out, ref, rtol=1e-2)
    _assert_close_rel_or_zero(q.grad, rq.grad, rtol=2e-2)
    _assert_close_rel_or_zero(k.grad, rk.grad, rtol=2e-2)
    _assert_close_rel_or_zero(v.grad, rv.grad, rtol=2e-2)


def test_large_equal_logits_exact_dv_and_nan_vs_empty_and_singleton():
    _require_cutedsl()
    dev = torch.device("cuda")
    bf, bl, _ = _build_block_grid([8], dev)
    scale = 1.0 / 16.0

    # 1) Large equal logits: Q=K=[32768, 0, ...] on 4 tokens -> scaled log2 logit ~9.68e7.
    #    Row max + inv_denom must keep exact 1/4 probabilities in backward (no log2(4) rounding loss).
    q = torch.zeros(4, 16, DIM, device=dev, dtype=torch.bfloat16, requires_grad=True)
    k = torch.zeros(8, 2, DIM, device=dev, dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn(8, 2, DIM, device=dev, dtype=torch.bfloat16, requires_grad=True)
    with torch.no_grad():
        q[:, :, 0] = 32768.0
        k[:4, :, 0] = 32768.0
    blk_ids = torch.tensor([[0], [0], [-1], [0]], dtype=torch.int32, device=dev)
    # Row 0: 4 keys (0..3), Row 1: singleton lo==hi==2, Row 2: empty (-1), Row 3: empty (lo > hi).
    lo = torch.tensor([0, 2, 0, 5], dtype=torch.int32, device=dev)
    hi = torch.tensor([3, 2, 3, 2], dtype=torch.int32, device=dev)
    grad_out = torch.zeros_like(q)
    grad_out[0] = 1.0
    grad_out[1] = 2.0

    out = qsa_indexed_block_attention(q, k, v, blk_ids, lo, hi, bf, bl, bf.numel(), scale, BLK)
    out.backward(grad_out)

    # Row 0 averages v[0..3]; row 1 equals v[2]; rows 2 & 3 are genuinely empty -> 0.
    expected_r0 = v[:4].float().mean(dim=0).repeat_interleave(8, dim=0)
    torch.testing.assert_close(out[0].float(), expected_r0, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(out[1].float(), v[2].float().repeat_interleave(8, dim=0), rtol=2e-2, atol=2e-2)
    assert torch.equal(out[2], torch.zeros_like(out[2]))
    assert torch.equal(out[3], torch.zeros_like(out[3]))
    # Exact analytical dV: each of tokens 0..3 receives (1/4) * 8 heads * 1.0 = 2.0 from row 0;
    # token 2 additionally receives 1.0 * 8 heads * 2.0 = 16.0 from row 1.
    torch.testing.assert_close(v.grad[0].float(), torch.full_like(v.grad[0].float(), 2.0), rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(v.grad[2].float(), torch.full_like(v.grad[2].float(), 18.0), rtol=2e-2, atol=2e-2)
    # Untouched tokens 4..7 must have exact zero gradients.
    assert torch.equal(v.grad[4:], torch.zeros_like(v.grad[4:]))

    # 2) NaN in selected key must propagate NaN to output (never masked as empty row).
    k_nan = k.detach().clone()
    k_nan[0, 0, 0] = float("nan")
    out_nan = qsa_indexed_block_attention(q.detach(), k_nan, v.detach(), blk_ids, lo, hi, bf, bl, bf.numel(), scale, BLK)
    assert torch.isnan(out_nan[0, :8]).all()
    assert not torch.isnan(out_nan[2]).any()


def test_validation_misaligned_views_negative_bounds_and_saved_tensor_hooks():
    _require_cutedsl()
    dev = torch.device("cuda")
    bf, bl, _ = _build_block_grid([8], dev)
    scale = DIM**-0.5

    # Reject mismatched K/V shapes.
    q0 = torch.randn(4, 16, DIM, device=dev, dtype=torch.bfloat16)
    k0 = torch.randn(8, 2, DIM, device=dev, dtype=torch.bfloat16)
    v_bad = torch.randn(7, 2, DIM, device=dev, dtype=torch.bfloat16)
    assert not can_use_qsa_indexed_block_attention(q0, k0, v_bad, BLK)

    # Misaligned contiguous BF16 view (starts 2 bytes into backing storage) must repack cleanly.
    raw = torch.randn(4 * 16 * DIM + 1, device=dev, dtype=torch.bfloat16)
    q_misaligned = raw[1:].view(4, 16, DIM)
    assert q_misaligned.is_contiguous() and (q_misaligned.data_ptr() % 16) != 0
    v0 = torch.randn(8, 2, DIM, device=dev, dtype=torch.bfloat16)
    # Include negative block_first / lo to verify lower-bound token clamping.
    bf_neg = torch.tensor([-1, 4], dtype=torch.int32, device=dev)
    bl_neg = torch.tensor([2, 7], dtype=torch.int32, device=dev)
    blk_ids = torch.tensor([[0, 1], [0, -1], [1, -1], [0, 1]], dtype=torch.int32, device=dev)
    lo_neg = torch.tensor([-2, 0, 4, -1], dtype=torch.int32, device=dev)
    hi_pos = torch.tensor([7, 7, 7, 7], dtype=torch.int32, device=dev)

    out = qsa_indexed_block_attention(q_misaligned, k0, v0, blk_ids, lo_neg, hi_pos, bf_neg, bl_neg, 2, scale, BLK)
    ref = _reference_block_indexed_attention(q_misaligned, k0, v0, blk_ids, lo_neg, hi_pos, bf_neg, bl_neg, scale)
    assert _rel_err(out, ref) < 1e-2

    # Saved-tensor hooks must see all backward-retained tensors (including union table) and release them after backward.
    packed_refs = []

    def _pack(t):
        packed_refs.append(weakref.ref(t))
        return t

    def _unpack(t):
        return t

    q_g = q0.clone().requires_grad_(True)
    k_g = k0.clone().requires_grad_(True)
    v_g = v0.clone().requires_grad_(True)
    with torch.autograd.graph.saved_tensors_hooks(_pack, _unpack):
        out_g = qsa_indexed_block_attention(q_g, k_g, v_g, blk_ids, lo_neg, hi_pos, bf_neg, bl_neg, 2, scale, BLK)
    assert len(packed_refs) >= 12
    out_g.sum().backward()
    gc.collect()
    # Retaining out_g after backward must NOT keep internal forward-saved buffers alive (row_max, inv_denom, union, counts).
    assert sum(r() is None for r in packed_refs) >= 4
    assert out_g.shape == q0.shape


def test_long_sequence_int64_global_offsets():
    """Verify row 131072 * 64 * 256 = 2,147,483,648 does not wrap 32-bit addresses."""
    _require_cutedsl()
    dev = torch.device("cuda")
    t_len, hq, hkv, skv = 131073, 64, 4, 16
    q = torch.zeros(t_len, hq, DIM, device=dev, dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn(skv, hkv, DIM, device=dev, dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn(skv, hkv, DIM, device=dev, dtype=torch.bfloat16, requires_grad=True)
    with torch.no_grad():
        q[0] = 0.25
        q[-1] = 0.5
    bf, bl, _ = _build_block_grid([skv], dev)
    blk_ids = torch.full((t_len, 4), -1, dtype=torch.int32, device=dev)
    blk_ids[0, 0] = 0
    blk_ids[-1, :2] = torch.tensor([0, 1], dtype=torch.int32, device=dev)
    lo = torch.zeros(t_len, dtype=torch.int32, device=dev)
    hi = torch.full((t_len,), skv - 1, dtype=torch.int32, device=dev)
    scale = DIM**-0.5

    out = qsa_indexed_block_attention(q, k, v, blk_ids, lo, hi, bf, bl, bf.numel(), scale, BLK)
    grad_out = torch.zeros_like(out)
    grad_out[-1] = 1.0
    out.backward(grad_out)

    rq = q[-1:].detach().clone().requires_grad_(True)
    rk = k.detach().clone().requires_grad_(True)
    rv = v.detach().clone().requires_grad_(True)
    ref_last = _reference_block_indexed_attention(rq, rk, rv, blk_ids[-1:], lo[-1:], hi[-1:], bf, bl, scale)
    ref_last.backward(grad_out[-1:])

    assert _rel_err(out[-1:], ref_last) < 1e-2
    assert _rel_err(q.grad[-1:], rq.grad) < 2e-2
    assert _rel_err(k.grad, rk.grad) < 2e-2
    assert _rel_err(v.grad, rv.grad) < 2e-2
    del q, k, v, out, grad_out

    # Also verify long K/V and dK/dV atomic offsets: key row 262144 * 32 * 256 = 2,147,483,648.
    skv_long, hkv_long = 262145, 32
    q2 = torch.randn(4, hkv_long, DIM, device=dev, dtype=torch.bfloat16, requires_grad=True)
    k2 = torch.zeros(skv_long, hkv_long, DIM, device=dev, dtype=torch.bfloat16, requires_grad=True)
    v2 = torch.zeros(skv_long, hkv_long, DIM, device=dev, dtype=torch.bfloat16, requires_grad=True)
    with torch.no_grad():
        k2[0:4] = 0.25
        v2[0:4] = 0.5
        k2[-1:] = 0.75
        v2[-1:] = -0.5
    nb_long = (skv_long + BLK - 1) // BLK
    bf2 = torch.arange(nb_long, dtype=torch.int32, device=dev) * BLK
    bl2 = (bf2 + (BLK - 1)).clamp_max(skv_long - 1)
    blk_ids2 = torch.tensor([[0, nb_long - 1]] * 4, dtype=torch.int32, device=dev)
    lo2 = torch.zeros(4, dtype=torch.int32, device=dev)
    hi2 = torch.full((4,), skv_long - 1, dtype=torch.int32, device=dev)

    out2 = qsa_indexed_block_attention(q2, k2, v2, blk_ids2, lo2, hi2, bf2, bl2, nb_long, scale, BLK)
    grad_out2 = torch.randn_like(out2)
    out2.backward(grad_out2)

    # Compact 5-token reference (tokens 0..3 and token 262144).
    k_small = torch.cat([k2[:4].detach(), k2[-1:].detach()], dim=0).clone().requires_grad_(True)
    v_small = torch.cat([v2[:4].detach(), v2[-1:].detach()], dim=0).clone().requires_grad_(True)
    q_small = q2.detach().clone().requires_grad_(True)
    bf_s = torch.tensor([0, 4], dtype=torch.int32, device=dev)
    bl_s = torch.tensor([3, 4], dtype=torch.int32, device=dev)
    blk_s = torch.tensor([[0, 1]] * 4, dtype=torch.int32, device=dev)
    lo_s = torch.zeros(4, dtype=torch.int32, device=dev)
    hi_s = torch.full((4,), 4, dtype=torch.int32, device=dev)
    ref2 = _reference_block_indexed_attention(q_small, k_small, v_small, blk_s, lo_s, hi_s, bf_s, bl_s, scale)
    ref2.backward(grad_out2)

    assert _rel_err(out2, ref2) < 1e-2
    assert _rel_err(q2.grad, q_small.grad) < 2e-2
    assert _rel_err(k2.grad[-1:], k_small.grad[-1:]) < 2e-2
    assert _rel_err(v2.grad[-1:], v_small.grad[-1:]) < 2e-2
