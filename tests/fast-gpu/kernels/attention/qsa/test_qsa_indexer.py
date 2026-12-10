"""GPU torch-reference parity tests for fused Triton/CUDA QSA indexer kernels."""

from tests.ci.ci_register import register_cuda_ci

register_cuda_ci(
    est_time=150,
    suite="stage-b-2-gpu-h200",
    labels=["precision"],
    hardware=["hopper", "blackwell"],
    num_gpus=1,
)

import math  # noqa: E402
from types import SimpleNamespace  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

from miles.kernels.attention.qsa import (  # noqa: E402
    qsa_indexer_compress_keys_packed,
    qsa_indexer_compress_norm_rope_k,
    qsa_indexer_ragged_topk,
    qsa_indexer_rmsnorm,
    qsa_indexer_rmsnorm_rope,
    qsa_indexer_rope,
    qsa_indexer_score,
)
from miles.kernels.attention.qsa._radix_topk_cuda import _get_cuda_radix_ext  # noqa: E402
from miles.kernels.attention.qsa._ragged_topk import canonical_ragged_topk_torch  # noqa: E402
from miles_plugins.models.qwen3_8_next.ops.qsa_indexer import (  # noqa: E402
    PackedBlockLayout,
    Qwen38NextQSAIndexer,
    _cached_cos_sin_tables,
    apply_indexer_rope,
    compress_keys_by_mean_packed,
    gemma_rmsnorm_last_dim,
    packed_positions,
)


def _eager_rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    xa = x.float()
    var = xa.pow(2).mean(dim=-1, keepdim=True)
    return ((xa * torch.rsqrt(var + eps)) * (1.0 + w.float())).to(x.dtype)


def _eager_score(q: torch.Tensor, block_k: torch.Tensor, lo_blk: torch.Tensor, hi_blk: torch.Tensor) -> torch.Tensor:
    scores = torch.einsum("mhd,nd->mnh", q.float(), block_k.float())
    logits = torch.relu(scores).sum(dim=-1) / math.sqrt(q.shape[-1])
    blocks = torch.arange(block_k.shape[0], device=q.device).unsqueeze(0)
    valid = (blocks >= lo_blk.unsqueeze(1)) & (blocks < hi_blk.unsqueeze(1))
    return logits.masked_fill(~valid, float("-inf"))


def _eager_rope(x: torch.Tensor, cos_table: torch.Tensor, sin_table: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    half = cos_table.shape[-1]
    cos = cos_table[positions.long()].unsqueeze(-2).to(x.dtype)
    sin = sin_table[positions.long()].unsqueeze(-2).to(x.dtype)
    x1 = x[..., :half]
    x2 = x[..., half : 2 * half]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin, x[..., 2 * half :]], dim=-1)


def _independent_canonical_oracle(scores: torch.Tensor, lo: torch.Tensor, hi: torch.Tensor, k: int) -> torch.Tensor:
    """Pure-Python independent oracle (score descending with NaN strictly below -inf and -0.0 == +0.0, ID ascending)."""
    m, n = scores.shape
    sc = (scores.detach().double() if scores.dtype == torch.float64 else scores.detach().float()).cpu().tolist()
    lo_l = [max(0, min(n, int(v))) for v in lo.detach().cpu().tolist()]
    hi_l = [max(0, min(n, int(v))) for v in hi.detach().cpu().tolist()]
    rows = []
    for b in range(m):
        l_i, h_i = lo_l[b], hi_l[b]
        length = max(0, h_i - l_i)
        if length <= k:
            rows.append(list(range(length)) + [-1] * (k - length))
        else:

            def _rank_key(rel_idx: int):
                v = sc[b][l_i + rel_idx]
                if math.isnan(v):
                    return (1, 0.0, rel_idx)
                if v == 0.0:
                    v = 0.0
                return (0, -v, rel_idx)

            winners = sorted(range(length), key=_rank_key)[:k]
            winners.sort()
            rows.append(winners)
    return torch.tensor(rows, dtype=torch.int32, device=scores.device)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("dim", [64, 128, 256])
def test_qsa_indexer_rmsnorm_matches_reference(dtype, dim):
    torch.manual_seed(0)
    x = torch.randn(97, 4, dim, device="cuda", dtype=dtype)
    w = torch.randn(dim, device="cuda", dtype=dtype)
    got = qsa_indexer_rmsnorm(x, w, 1e-6)
    ref = _eager_rmsnorm(x, w, 1e-6)
    tol = 1e-2 if dtype == torch.bfloat16 else (2e-3 if dtype == torch.float16 else 1e-5)
    torch.testing.assert_close(got, ref, rtol=tol, atol=tol)

    w_scalar = torch.randn(1, device="cuda", dtype=dtype)
    torch.testing.assert_close(qsa_indexer_rmsnorm(x, w_scalar, 1e-6), _eager_rmsnorm(x, w_scalar, 1e-6), rtol=tol, atol=tol)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_qsa_indexer_compress_keys_packed_matches_reference(dtype):
    torch.manual_seed(1)
    cu = torch.tensor([0, 37, 50, 50, 73], dtype=torch.int32, device="cuda")
    total = int(cu[-1])
    pos = packed_positions(cu, total)
    layout = PackedBlockLayout(cu, pos, compress_ratio=4, cu_seqlens_host=[0, 37, 50, 50, 73])
    token_k = torch.randn(total, 128, device="cuda", dtype=dtype)

    got = qsa_indexer_compress_keys_packed(token_k, layout.block_first_token_i32, layout.block_last_token_i32, layout.num_blocks)
    with torch.enable_grad():
        ref = compress_keys_by_mean_packed(token_k.detach().requires_grad_(True), layout).detach()
    tol = 1e-2 if dtype == torch.bfloat16 else 1e-5
    torch.testing.assert_close(got, ref, rtol=tol, atol=tol)


@pytest.mark.parametrize("dim,rotary_dim", [(128, 128), (128, 64), (32, 8)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_qsa_indexer_fused_norm_and_compress_rope_match_two_stage(dim, rotary_dim, dtype):
    lens = [37, 13, 64, 5]
    cu = torch.tensor([0, *lens], device="cuda", dtype=torch.int32).cumsum(0)
    total = int(cu[-1])
    pos = packed_positions(cu, total)
    layout = PackedBlockLayout(cu, pos, 4)

    torch.manual_seed(11)
    qk = torch.randn(total, 5 * dim, device="cuda", dtype=dtype)
    q_strided = qk[:, : 4 * dim].view(total, 4, dim)
    token_k = qk[:, 4 * dim :]
    assert not q_strided.is_contiguous() and not token_k.is_contiguous()
    w = 0.05 * torch.randn(dim, device="cuda", dtype=dtype)
    freqs = torch.randn(total, 1, 1, rotary_dim, device="cuda", dtype=torch.float32)
    cos_t, sin_t = _cached_cos_sin_tables(freqs, rotary_dim // 2, dtype)
    # Include negative position wrapping in fused RMSNorm+RoPE.
    pos_neg = pos.clone()
    pos_neg[0] = -1

    tol = 1e-2 if dtype == torch.bfloat16 else 1e-5
    ref_q = qsa_indexer_rope(qsa_indexer_rmsnorm(q_strided, w, 1e-6), cos_t, sin_t, pos_neg)
    got_q = qsa_indexer_rmsnorm_rope(q_strided, w, 1e-6, cos_t, sin_t, pos_neg)
    torch.testing.assert_close(got_q, ref_q, rtol=tol, atol=tol if dtype == torch.bfloat16 else 1e-6)

    blk_pos = layout.block_local * 4
    ref_k = qsa_indexer_compress_keys_packed(token_k, layout.block_first_token_i32, layout.block_last_token_i32, layout.num_blocks)
    ref_k = qsa_indexer_rope(qsa_indexer_rmsnorm(ref_k, w, 1e-6).unsqueeze(1), cos_t, sin_t, blk_pos).squeeze(1)
    got_k = qsa_indexer_compress_norm_rope_k(
        token_k, layout.block_first_token_i32, layout.block_last_token_i32, layout.num_blocks, w, 1e-6, cos_t, sin_t, blk_pos
    )
    torch.testing.assert_close(got_k, ref_k, rtol=tol, atol=tol if dtype == torch.bfloat16 else 1e-6)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("heads", [3, 4, 32])
def test_qsa_indexer_score_matches_reference_and_propagates_nan(dtype, heads):
    torch.manual_seed(2)
    m, n, dim = 65, 137, 128
    q = torch.randn(m, heads, dim, device="cuda", dtype=dtype)
    block_k = torch.randn(n, dim, device="cuda", dtype=dtype)
    lo_blk = torch.randint(0, 20, (m,), dtype=torch.int32, device="cuda")
    hi_blk = (lo_blk + torch.randint(1, 80, (m,), dtype=torch.int32, device="cuda")).clamp_max(n)

    got = qsa_indexer_score(q, block_k, lo_blk, hi_blk)
    ref = _eager_score(q, block_k, lo_blk, hi_blk)
    valid = torch.isfinite(ref)
    assert torch.equal(torch.isfinite(got), valid)
    tol = 2e-2 if dtype == torch.bfloat16 else (1e-2 if dtype == torch.float16 else 1e-4)
    torch.testing.assert_close(got[valid], ref[valid], rtol=tol, atol=tol)

    # NaN propagation must match torch.relu (and padded heads H < H_PAD must not poison valid scores).
    q_nan = q.clone()
    q_nan[0, 0, 0] = float("nan")
    got_nan = qsa_indexer_score(q_nan, block_k, lo_blk, hi_blk)
    ref_nan = _eager_score(q_nan, block_k, lo_blk, hi_blk)
    row0_valid = (torch.arange(n, device="cuda") >= lo_blk[0]) & (torch.arange(n, device="cuda") < hi_blk[0])
    assert torch.equal(torch.isnan(got_nan[0, row0_valid]), torch.isnan(ref_nan[0, row0_valid]))

    # Mixed-dtype Q (bf16) + K (fp32) must not silently downcast K to bf16.
    if dtype == torch.bfloat16:
        q_mix = torch.tensor([[[1.0, -1.0] + [0.0] * 14]], device="cuda", dtype=torch.bfloat16)
        k_mix = torch.tensor([[1.003, 1.0] + [0.0] * 14], device="cuda", dtype=torch.float32)
        lo_m = torch.zeros(1, dtype=torch.int32, device="cuda")
        hi_m = torch.ones(1, dtype=torch.int32, device="cuda")
        torch.testing.assert_close(qsa_indexer_score(q_mix, k_mix, lo_m, hi_m), _eager_score(q_mix, k_mix, lo_m, hi_m))

        for d_test in (256, 512):
            q_d = torch.randn(2, 64, d_test, device="cuda", dtype=torch.bfloat16)
            k_d = torch.randn(128, d_test, device="cuda", dtype=torch.bfloat16)
            lo_d = torch.zeros(2, dtype=torch.int32, device="cuda")
            hi_d = torch.full((2,), 128, dtype=torch.int32, device="cuda")
            torch.testing.assert_close(qsa_indexer_score(q_d, k_d, lo_d, hi_d), _eager_score(q_d, k_d, lo_d, hi_d), rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_qsa_indexer_rope_bit_exact_and_negative_positions(dtype):
    torch.manual_seed(3)
    max_pos, half, dim = 64, 32, 128
    inv_freq = 1.0 / (1e7 ** (torch.arange(0, 2 * half, 2, dtype=torch.float32, device="cuda") / (2 * half)))
    freqs = torch.outer(torch.arange(max_pos, dtype=torch.float32, device="cuda"), inv_freq)
    cos_t = freqs.cos().to(dtype)
    sin_t = freqs.sin().to(dtype)

    x = torch.randn(19, 4, dim, device="cuda", dtype=dtype)
    positions = torch.tensor([0, 1, -1, -max_pos, 17, 63, 5, 8, 9, 10, 11, 12, 13, 14, 15, 16, 2, 3, 4], device="cuda")
    got = qsa_indexer_rope(x, cos_t, sin_t, positions)
    ref = _eager_rope(x, cos_t, sin_t, positions)
    torch.testing.assert_close(got, ref, rtol=0, atol=0)

    with pytest.raises(ValueError):
        qsa_indexer_rope(x, cos_t, sin_t, positions[:-1])


@pytest.mark.parametrize("k", [1, 16, 30, 64, 512])
def test_qsa_indexer_ragged_topk_against_oracle(k):
    """Verify CUDA Radix-Select and Torch ragged Top-K against an independent Python oracle."""
    m, n = 15, max(2048, k * 4)
    torch.manual_seed(42 + k)
    scores = torch.full((m, n), float("nan"), device="cuda", dtype=torch.float32)
    scores[:, ::2] = float("inf")
    lo = torch.tensor([0, 0, 100, 300, 50, 0, 128, 256, 0, 10, 600, 0, 32, 64, 16], device="cuda", dtype=torch.int32)
    lens = torch.tensor(
        [0, 1, max(0, k - 1), k, k + 1, k * 3, k * 2 + 17, k * 3 + 3, n, 900, 700, n, k + 1, k + 5, k + 3],
        device="cuda",
        dtype=torch.int32,
    )
    hi = (lo + lens).clamp_max(n)

    for b in range(m):
        l_i, h_i = int(lo[b]), int(hi[b])
        if h_i <= l_i:
            continue
        if b == 5:
            vals = torch.zeros(h_i - l_i, device="cuda", dtype=torch.float32)
            vals[::2] = -0.0
            scores[b, l_i:h_i] = vals
        elif b == 6:
            vals = torch.full((h_i - l_i,), 1.5, device="cuda", dtype=torch.float32)
            if h_i - l_i > 33:
                vals[7], vals[33], vals[-1] = 5.0, 3.0, 2.0
            scores[b, l_i:h_i] = vals
        elif b == 12:
            nan_bits = torch.full((h_i - l_i,), 0x7FC00000, device="cuda", dtype=torch.int32)
            nan_bits[-1] = 0x7FC00007
            if h_i - l_i > 2:
                nan_bits[1] = -0x00400000
            scores[b, l_i:h_i] = nan_bits.view(torch.float32)
        elif b == 13:
            vals = torch.randn(h_i - l_i, device="cuda", dtype=torch.float32)
            vals[0] = float("-inf")
            if h_i - l_i > 2:
                vals[1], vals[2] = float("inf"), float("nan")
            scores[b, l_i:h_i] = vals
        elif b == 14:
            scores[b, l_i:h_i] = float("-inf")
        else:
            scores[b, l_i:h_i] = torch.randn(h_i - l_i, device="cuda", dtype=torch.float32)

    oracle = _independent_canonical_oracle(scores, lo, hi, k)
    got_cuda = qsa_indexer_ragged_topk(scores, lo, hi, k, canonical=True, backend="cuda_radix")
    got_torch = qsa_indexer_ragged_topk(scores, lo, hi, k, canonical=True, backend="torch")
    assert torch.equal(got_cuda, oracle)
    assert torch.equal(got_torch, oracle)


def test_qsa_indexer_cuda_radix_adversarial_65536_and_fp32_tf32_immunity():
    """Verify CUDA Radix-Select on Stage 2a/2b/NaN NB=65536 rows + FP32 cuBLAS PEDANTIC immunity to allow_tf32."""
    assert _get_cuda_radix_ext(raise_on_error=True) is not None
    nb = 65536
    scores = torch.zeros((4, nb), device="cuda", dtype=torch.float32)
    scores[0] = -10.0
    scores[0, 100:1100] = 0.0
    scores[0, 100:1100:2] = -0.0
    scores[0, [50, 20000]] = 5.0
    scores[1, ::2] = -0.0
    scores[1, 1::2] = 0.0
    scores[1, [100, 30000, 65535]] = 2.0
    base_u32 = torch.tensor(1.0, dtype=torch.float32).view(torch.int32).item()
    scores[2] = (base_u32 + (torch.arange(nb, device="cuda", dtype=torch.int32) % 1024)).view(torch.float32)
    scores[3] = float("nan")
    scores[3, :10] = float("-inf")
    scores[3, 100:120] = -1.0
    scores[3, 50000] = float("inf")

    lo = torch.zeros((4,), device="cuda", dtype=torch.int32)
    hi = torch.full((4,), nb, device="cuda", dtype=torch.int32)
    for k in (37, 512):
        got = qsa_indexer_ragged_topk(scores, lo, hi, k, canonical=True, backend="cuda_radix")
        ref = canonical_ragged_topk_torch(scores, lo, hi, k, canonical=True)
        assert torch.equal(got, ref)
        assert (set(range(10)) | set(range(100, 120)) | {50000}).issubset(set(got[3].tolist()))

    with pytest.raises(ValueError, match="Unsupported backend"):
        qsa_indexer_ragged_topk(scores[:1, :16], lo[:1], hi[:1], 4, backend="invalid")

    # FP32 scorer must stay exact IEEE FP32 even when global allow_tf32=True and honor out= buffer reuse.
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    try:
        q_f32 = torch.randn(16, 4, 128, device="cuda", dtype=torch.float32)
        k_f32 = torch.randn(512, 128, device="cuda", dtype=torch.float32)
        lo_s = torch.zeros(16, device="cuda", dtype=torch.int32)
        hi_s = torch.linspace(10, 512, 16, device="cuda").to(torch.int32)
        torch.backends.cuda.matmul.allow_tf32 = False
        ref_f32 = _eager_score(q_f32, k_f32, lo_s, hi_s)

        torch.backends.cuda.matmul.allow_tf32 = True
        out_buf = torch.empty((16, 512), device="cuda", dtype=torch.float32)
        got_f32 = qsa_indexer_score(q_f32, k_f32, lo_s, hi_s, fill_invalid=True, out=out_buf)
        assert got_f32.data_ptr() == out_buf.data_ptr()
        torch.testing.assert_close(got_f32, ref_f32, rtol=1e-6, atol=1e-6)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32


def test_qsa_indexer_autograd_fallback_preserves_gradients():
    torch.manual_seed(4)
    x = torch.randn(16, 4, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w = torch.randn(64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    y = gemma_rmsnorm_last_dim(x, w, 1e-6)
    y.sum().backward()
    assert x.grad is not None and w.grad is not None

    x_ref = x.detach().clone().requires_grad_(True)
    w_ref = w.detach().clone().requires_grad_(True)
    _eager_rmsnorm(x_ref, w_ref, 1e-6).sum().backward()
    torch.testing.assert_close(x.grad, x_ref.grad, rtol=0, atol=0)
    torch.testing.assert_close(w.grad, w_ref.grad, rtol=0, atol=0)

    inv_freq = 1.0 / (1e7 ** (torch.arange(0, 32, 2, dtype=torch.float32, device="cuda") / 32))
    freqs = torch.outer(torch.arange(32, dtype=torch.float32, device="cuda"), inv_freq)
    rope_tbl = torch.cat((freqs, freqs), dim=-1)[:, None, None, :].clone().requires_grad_(True)
    xq = torch.randn(8, 4, 64, device="cuda", dtype=torch.float32, requires_grad=True)
    pos = torch.arange(8, device="cuda")
    apply_indexer_rope(xq, rope_tbl, pos).sum().backward()
    assert xq.grad is not None and rope_tbl.grad is not None

    bk = torch.randn(6, 64, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    lo = torch.zeros(8, dtype=torch.int32, device="cuda")
    hi = torch.full((8,), 6, dtype=torch.int32, device="cuda")
    qsa_indexer_score(xq.detach().to(torch.bfloat16).requires_grad_(True), bk, lo, hi).sum().backward()
    assert bk.grad is not None

    tk0 = torch.empty((0, 64), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    empty_i = torch.empty((0,), device="cuda", dtype=torch.int32)
    out0 = qsa_indexer_compress_keys_packed(tk0, empty_i, empty_i, 0)
    assert out0.requires_grad
    out0.sum().backward()
    assert tk0.grad is not None and tk0.grad.shape == (0, 64)

    tk_nonempty = torch.full((2, 64), 40000.0, device="cuda", dtype=torch.float16, requires_grad=True)
    bf_empty = torch.tensor([5, 6], device="cuda", dtype=torch.int32)
    bl_empty = torch.tensor([4, 5], device="cuda", dtype=torch.int32)
    out_ne = qsa_indexer_compress_keys_packed(tk_nonempty, bf_empty, bl_empty, 2)
    assert out_ne.requires_grad and torch.equal(out_ne, torch.zeros_like(out_ne))
    out_ne.sum().backward()
    assert tk_nonempty.grad is not None and torch.equal(tk_nonempty.grad, torch.zeros_like(tk_nonempty))

    got_cpu_pos = apply_indexer_rope(xq.detach(), rope_tbl.detach(), pos.cpu())
    got_gpu_pos = apply_indexer_rope(xq.detach(), rope_tbl.detach(), pos)
    torch.testing.assert_close(got_cpu_pos, got_gpu_pos, rtol=0, atol=0)


def test_qsa_indexer_nondefault_stream_and_long_offsets():
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        x = torch.randn(32, 4, 128, device="cuda", dtype=torch.bfloat16)
        w = torch.randn(128, device="cuda", dtype=torch.bfloat16)
        got = qsa_indexer_rmsnorm(x, w, 1e-6)
        ref = _eager_rmsnorm(x, w, 1e-6)
        torch.testing.assert_close(got, ref, rtol=1e-2, atol=1e-2)
    stream.synchronize()

    t_long = 131073
    q_long = torch.zeros((t_long, 64, 256), device="cuda", dtype=torch.bfloat16)
    q_long[0] = 0.5
    q_long[-1] = 1.0
    k_small = torch.ones((16, 256), device="cuda", dtype=torch.bfloat16) * 0.25
    lo = torch.zeros(t_long, dtype=torch.int32, device="cuda")
    hi = torch.full((t_long,), 16, dtype=torch.int32, device="cuda")
    got_score = qsa_indexer_score(q_long, k_small, lo, hi)
    ref_last = _eager_score(q_long[-1:], k_small, lo[-1:], hi[-1:])
    torch.testing.assert_close(got_score[-1:], ref_last, rtol=2e-2, atol=2e-2)

    cos_t = torch.ones((4, 32), device="cuda", dtype=torch.bfloat16)
    sin_t = torch.zeros((4, 32), device="cuda", dtype=torch.bfloat16)
    pos_long = torch.zeros(t_long, dtype=torch.int32, device="cuda")
    got_rope = qsa_indexer_rope(q_long, cos_t, sin_t, pos_long)
    torch.testing.assert_close(got_rope[-1], q_long[-1], rtol=0, atol=0)


def test_qsa_indexer_select_blocks_256k_packed_multidoc():
    """Full 256K (T=32768, H=4, D=128, NB=65536, K=512, BF16) multi-doc PackedBlockLayout + select_blocks()."""
    if torch.cuda.get_device_capability()[0] < 9:
        pytest.skip("Hopper+ full-256K packed gate")

    h, dim, nb, k, ratio = 4, 128, 65536, 512, 4
    doc_lens = [13, 511, 1025, 2044, 2048, 2052, 4097, 8192, 12786, 65536, 163828]
    cu = torch.tensor([0] + list(torch.tensor(doc_lens).cumsum(0).tolist()), device="cuda", dtype=torch.int32)
    total_toks = int(cu[-1].item())
    pos_all = packed_positions(cu, total_toks)
    layout_all = PackedBlockLayout(cu, pos_all, ratio)
    assert layout_all.num_blocks == nb
    doc_starts = cu[:-1].tolist()

    torch.manual_seed(25601)
    bk = torch.randn(nb, dim, device="cuda", dtype=torch.bfloat16)
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        for shard_name, sl in (
            ("front_32k_multidoc", slice(0, 32768)),
            ("tail_32k_packed", slice(total_toks - 32768, total_toks)),
        ):
            t_len = 32768
            q = torch.randn(t_len, h, dim, device="cuda", dtype=torch.bfloat16)
            pos_shard = pos_all[sl].contiguous()
            layout_shard = SimpleNamespace(token_block_start=layout_all.token_block_start[sl].contiguous())
            obj = SimpleNamespace(
                head_dim=dim,
                compress_ratio=ratio,
                block_topk=k,
                project_qk=lambda hs, pos, rope, layout=None: (q, bk),
            )
            obj.select_blocks = Qwen38NextQSAIndexer.select_blocks.__get__(obj, SimpleNamespace)

            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            base_mem = torch.cuda.memory_allocated()
            prod_ids = obj.select_blocks(None, pos_shard, None, layout=layout_shard)
            torch.cuda.synchronize()
            delta_mb = (torch.cuda.max_memory_allocated() - base_mem) / (1024**2)
            assert prod_ids.shape == (t_len, k) and prod_ids.dtype == torch.int32
            assert delta_mb < 500.0, f"{shard_name}: peak HBM delta {delta_mb:.1f} MiB >= 500 MiB"

            vis = ((pos_shard.to(torch.int64) + 1) // ratio).clamp_min(0).minimum(
                nb - layout_shard.token_block_start.to(torch.int64)
            )
            ranks = torch.arange(k, device="cuda", dtype=torch.int64).unsqueeze(0)
            assert (prod_ids[ranks >= vis.unsqueeze(1)] == -1).all()
            short_mask = vis <= k
            if bool(short_mask.any().item()):
                assert torch.equal(
                    prod_ids[short_mask],
                    torch.where(ranks < vis[short_mask].unsqueeze(1), ranks.to(torch.int32), -1),
                )
            act_mask = vis > k
            if bool(act_mask.any().item()):
                act_ids = prod_ids[act_mask]
                assert (act_ids >= 0).all() and (act_ids < vis[act_mask].unsqueeze(1)).all()
                assert (act_ids[:, 1:] > act_ids[:, :-1]).all()

            crit = {0, 1, 12, 13, 1023, 1024, 2047, 2048, 32767}
            if shard_name == "front_32k_multidoc":
                for ds in doc_starts[:9]:
                    for off in (-1, 0, 1, 3, 4):
                        if 0 <= ds + off < t_len:
                            crit.add(ds + off)
            while len(crit) < 128:
                crit.add((len(crit) * 251) % t_len)
            audit_idx = torch.tensor(sorted(crit)[:128], device="cuda", dtype=torch.long)
            lo_a = layout_shard.token_block_start[audit_idx].to(torch.int64)
            hi_a = (lo_a + (pos_shard[audit_idx].to(torch.int64) + 1) // ratio).clamp(0, nb)
            ref_logits = torch.relu(torch.einsum("mhd,nd->mnh", q[audit_idx].float(), bk.float())).sum(-1) / math.sqrt(dim)
            ref_ids = canonical_ragged_topk_torch(ref_logits, lo_a, hi_a, k, canonical=True)
            assert torch.equal(prod_ids[audit_idx], ref_ids)
            del q, prod_ids, ref_logits
            torch.cuda.empty_cache()
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32
