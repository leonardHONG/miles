"""GPU torch-reference parity tests for fused Triton QSA indexer kernels."""

from tests.ci.ci_register import register_cuda_ci

register_cuda_ci(
    est_time=120,
    suite="stage-b-2-gpu-h200",
    labels=["precision"],
    hardware=["hopper", "blackwell"],
    num_gpus=1,
)

import math  # noqa: E402

import pytest  # noqa: E402
import torch  # noqa: E402

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

from miles.kernels.attention.qsa import (  # noqa: E402
    qsa_indexer_compress_keys_packed,
    qsa_indexer_rmsnorm,
    qsa_indexer_rope,
    qsa_indexer_score,
)
from miles_plugins.models.qwen3_8_next.ops.qsa_indexer import (  # noqa: E402
    PackedBlockLayout,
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

    # Broadcastable weight shape [1] must fall back to PyTorch instead of reading OOB.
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

        # Exercise max fused D=256 (H=64, N=128) and eager fallback for D > 256 (e.g. D=512).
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

    # Empty token_k and nonzero blocks with empty spans must preserve autograd graph.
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

    # CPU positions with CUDA x/rope must fall back cleanly to PyTorch instead of raising ValueError.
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

    # Exercise > 2^31 element offsets: row 131072 starts at element 131072 * 64 * 256 = 2,147,483,648.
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
