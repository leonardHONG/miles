import pytest
import torch

from sm90_kernels import IndexerConfig
from sm90_kernels.indexer import load_topk, qsa_canonical_topk_expand, qsa_indexer_score_topk


@pytest.fixture
def hopper():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("requires SM90")
    return torch.device("cuda")


def metadata(values, device):
    return tuple(torch.tensor(x, dtype=torch.int32, device=device) for x in values)


def test_cpu_k2_wrapper():
    class Selector:
        def topk(self, scores, lo, hi, start, block_start, limit, blocks, tokens, k, ratio, tail=False):
            assert blocks.shape == (2, k + tail)
            assert (tokens is None) if tail else tokens.shape == (2, k * ratio)
            assert start is lo and limit is hi

    score = torch.zeros(2, 7)
    lo, hi = metadata(([0, 0], [0, 1]), "cpu")
    for kwargs in ({}, {"include_tail_block": True, "tokens": None}):
        qsa_canonical_topk_expand(score, lo, hi, lo, lo, hi, IndexerConfig(block_topk=2),
                                  extension=Selector(), **kwargs)
    with pytest.raises(ValueError, match="requires tokens=None"):
        qsa_canonical_topk_expand(score, lo, hi, lo, lo, hi, IndexerConfig(block_topk=2),
                                  extension=None, include_tail_block=True, tokens=score.int())


def test_cpu_empty_k2(monkeypatch):
    import sm90_kernels.indexer as indexer

    def unexpected(*args):
        pytest.fail("empty selection must return before score-buffer allocation")

    monkeypatch.setattr(indexer, "_score_buffer", unexpected)
    cfg = IndexerConfig()
    q = torch.empty((0, cfg.heads, cfg.dim))
    k = torch.empty((1, cfg.dim))
    bounds = torch.empty(0, dtype=torch.int32)
    inputs = q, k, bounds, bounds, bounds, bounds, bounds, cfg
    blocks, tokens = qsa_indexer_score_topk(*inputs, extension=None, include_tail_block=True, tokens=None)
    assert blocks.shape == (0, cfg.block_topk + 1) and tokens is None
    blocks, tokens = qsa_indexer_score_topk(*inputs, extension=None)
    assert blocks.shape == (0, cfg.block_topk) and tokens.shape == (0, cfg.token_topk)
    with pytest.raises(ValueError, match="requires tokens=None"):
        qsa_indexer_score_topk(*inputs, extension=None, include_tail_block=True, tokens=tokens)


def test_gpu_k2_canonical_topk_and_warp_boundary(hopper, tmp_path):
    ext = load_topk(str(tmp_path))
    cfg = IndexerConfig(block_topk=2)
    lo_blk, hi_blk, start, block_start, limit = metadata(
        ([0, 0, 2, 2], [1, 1, 2, 3], [0, 0, 7, 7], [0, 0, 2, 2], [3, 4, 8, 10]), hopper)
    index_q = torch.zeros((4, cfg.heads, cfg.dim), device=hopper)
    block_k = torch.zeros((4, cfg.dim), device=hopper)
    blocks, tokens = qsa_indexer_score_topk(index_q, block_k, lo_blk, hi_blk, start,
                                             block_start, limit, cfg, extension=ext,
                                             include_tail_block=True, tokens=None)
    assert tokens is None
    legacy, expanded = qsa_indexer_score_topk(index_q, block_k, lo_blk, hi_blk, start,
                                              block_start, limit, cfg, extension=ext)
    assert torch.equal(blocks[:, :2], legacy) and expanded.shape == (4, 8)
    assert blocks[:, -1].tolist() == [-1, 1, 2, -1]
    lo_blk, hi_blk, start, block_start, limit = metadata(
        ([0, 0, 2], [0, 4, 1], [0, 8, 0], [0, 2, 0], [0, 8, 2]), hopper)
    scores = torch.zeros((3, 4), device=hopper)
    blocks, tokens = qsa_canonical_topk_expand(
        scores, lo_blk, hi_blk, start, block_start, limit, cfg,
        extension=ext, include_tail_block=True, tokens=None)
    assert tokens is None and blocks[:, -1].tolist() == [0, 2, -1]
    # Regression ratchet: sub-k warp-boundary sizes must match exact canonical order.
    cfg512 = IndexerConfig(block_topk=512)
    rand_scores = torch.rand((1, 1024), device=hopper, dtype=torch.float32)
    for sz in (0, 1, 7, 8, 9, 13, 200, 255, 256, 264, 511, 512, 513):
        m = metadata(([0], [sz], [0], [0], [max(0, sz * 4 - 1)]), hopper)
        got, tok = qsa_canonical_topk_expand(
            rand_scores, *m, cfg512, extension=ext, include_tail_block=True, tokens=None)
        assert tok is None and got.shape == (1, 513)
        take = min(512, sz)
        if take:
            vals = rand_scores[0, :sz].cpu()
            expected = sorted(range(sz), key=lambda i: (-float(vals[i]), i))[:take]
            assert got[0, :take].cpu().tolist() == expected
        assert (got[0, take:512] == -1).all()
