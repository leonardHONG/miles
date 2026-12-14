"""Packed QSA preparation, range-limited scoring, and canonical selection."""
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
from os import geteuid
from pathlib import Path
import stat
from tempfile import NamedTemporaryFile

import torch
import triton
import triton.language as tl

from .config import IndexerConfig


_EXT_NAME = "sm90_qsa_canonical_topk"
_SCORE_BM, _SCORE_BN = 16, 128
_SCORE_CTAS = 264
_SCORE_STAGES = 3
_SCORE_WARPS = 8


@triton.jit(do_not_specialize=[
    "ROWS", "SOURCE_ROWS", "XS", "XH", "PS", "PT", "CS", "SS", "FS", "LS", "IS",
    "POS_AXES", "TABLE_ROWS",
])
def _prep(X, W, FIRST, LAST, IDS, POS, AXIS, COS, SIN, OUT,
          ROWS, SOURCE_ROWS, XS, XH, PS, PT, CS, SS, FS, LS, IS, POS_AXES, TABLE_ROWS,
          H: tl.constexpr, D: tl.constexpr, R: tl.constexpr, RATIO: tl.constexpr,
          EPS: tl.constexpr, POOL: tl.constexpr, INDEXED: tl.constexpr,
          MROPE: tl.constexpr, ROUND_ROPE: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1)
    d = tl.arange(0, D)
    if POOL:
        first = tl.maximum(tl.load(FIRST + row * FS).to(tl.int64), 0)
        last = tl.minimum(tl.load(LAST + row * LS).to(tl.int64), SOURCE_ROWS)
        x = tl.full((D,), 0, tl.float32)
        for i in tl.static_range(RATIO):
            x += tl.load(X + (first + i) * XS + d, first + i < last, 0).to(tl.float32)
        x = (x / tl.maximum(last - first, 1)).to(tl.bfloat16, fp_downcast_rounding="rtne").to(tl.float32)
        token = tl.minimum(first, tl.maximum(SOURCE_ROWS - 1, 0))
    else:
        token = tl.load(IDS + row * IS).to(tl.int64) if INDEXED else row
        valid_token = (token >= 0) & (token < SOURCE_ROWS)
        x = tl.load(X + token * XS + head * XH + d, valid_token, 0).to(tl.float32)
    weight = tl.load(W + d).to(tl.float32)
    if ROUND_ROPE and D == 128:
        # Match GemmaRMSNorm: each lane sums 8 squared values in order, then
        # lanes combine in descending XOR order so BF16 rounding agrees.
        lane = tl.arange(0, 16)
        partial = tl.full((16,), 0, tl.float32)
        for i in tl.static_range(8):
            value = tl.gather(x, lane * 8 + i, 0)
            partial += value * value
        for i in tl.static_range(3, -1, -1):
            partial += tl.gather(partial, lane ^ (1 << i), 0)
        energy = tl.sum(tl.where(lane == 0, partial, 0.0), 0)
    else:
        energy = tl.sum(x * x, 0)
    rstd = tl.rsqrt(energy / D + EPS)
    normed = (x * rstd * (1. + weight)).to(tl.bfloat16, fp_downcast_rounding="rtne")
    if R > 0:
        j = d % (R // 2)
        if (R & (R - 1)) == 0:
            pair = d ^ (R // 2)
        else:
            pair = tl.where(d < R // 2, d + R // 2, d - R // 2)
        pair = tl.where(d < R, pair, d)
        other = tl.gather(normed, pair, 0).to(tl.float32)
        valid_pos = (token >= 0) & (token < SOURCE_ROWS)
        if MROPE:
            axis = tl.load(AXIS + j)
            valid_pos = valid_pos & (axis >= 0) & (axis < POS_AXES)
            pos = tl.load(POS + axis.to(tl.int64) * PS + token * PT, valid_pos, 0).to(tl.int64)
        else:
            pos = tl.load(POS + token * PT, valid_pos, 0).to(tl.int64)
        rotate = valid_pos & (pos >= 0) & (pos < TABLE_ROWS) & (d < R)
        cos = tl.load(COS + pos * CS + j, rotate, 0).to(tl.float32)
        sin = tl.load(SIN + pos * SS + j, rotate, 0).to(tl.float32)
        if ROUND_ROPE:
            cos = cos.to(tl.bfloat16, fp_downcast_rounding="rtne").to(tl.float32)
            sin = sin.to(tl.bfloat16, fp_downcast_rounding="rtne").to(tl.float32)
        a = normed.to(tl.float32) * cos
        b = other * sin
        if ROUND_ROPE:
            a = a.to(tl.bfloat16, fp_downcast_rounding="rtne").to(tl.float32)
            b = b.to(tl.bfloat16, fp_downcast_rounding="rtne").to(tl.float32)
        rotated = tl.where(d < R // 2, a - b, a + b)
        normed = tl.where(rotate, rotated.to(tl.bfloat16, fp_downcast_rounding="rtne"), normed)
    tl.store(OUT + (row * H + head) * D + d, normed, row < ROWS)


@triton.jit
def _score_tile(q, K, LOGITS, row, lo, hi, base, minimum, maximum, T, NB, STRIDE_N,
                H: tl.constexpr, D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
                INV_SQRT_D: tl.constexpr, BF16: tl.constexpr, BOUNDARY: tl.constexpr):
    block = tl.multiple_of(base.to(tl.int64), BN) + tl.arange(0, BN)
    d = tl.arange(0, D)
    addr = K + block[None, :] * D + d[:, None]
    if BOUNDARY:
        span = (block >= minimum) & (block < maximum) & (block >= 0) & (block < NB)
        k = tl.load(addr, span[None, :], 0)
    else:
        k = tl.load(addr)
    if BF16:
        z = tl.dot(q, k)
    else:
        z = tl.dot(q, k, input_precision="ieee")
    z = tl.where(z < 0., 0., z)
    scores = tl.sum(z.reshape(BM, H, BN), 1) * INV_SQRT_D
    valid = (row[:, None] < T) & (block[None, :] >= lo[:, None]) & (block[None, :] < hi[:, None])
    valid = valid & (block[None, :] < NB) & (block[None, :] >= 0)
    tl.store(LOGITS + row[:, None] * STRIDE_N + block[None, :], scores, valid)


@triton.jit(do_not_specialize=["T", "NB", "STRIDE_N", "SPLITS"])
def _score_1d(Q, K, LO, HI, LOGITS, T, NB, STRIDE_N, SPLITS,
              H: tl.constexpr, D: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr,
              INV_SQRT_D: tl.constexpr, BF16: tl.constexpr, STAGES: tl.constexpr):
    row = tl.program_id(0).to(tl.int64) * BM + tl.arange(0, BM)
    lo = tl.load(LO + row, row < T, NB)
    hi = tl.load(HI + row, row < T, 0)
    lo = tl.maximum(0, tl.minimum(lo, NB))
    hi = tl.maximum(lo, tl.minimum(hi, NB))
    minimum = tl.min(tl.where(lo < hi, lo, NB), 0)
    maximum = tl.max(tl.where(lo < hi, hi, 0), 0)
    first, last = minimum // BN, tl.cdiv(maximum, BN)
    tiles = tl.cdiv(tl.maximum(0, last - first), SPLITS)
    begin = first + tl.program_id(1) * tiles
    end = tl.minimum(last, begin + tiles)
    if begin < end:
        qrow = tl.program_id(0).to(tl.int64) * (BM * H) + tl.arange(0, BM * H)
        d = tl.arange(0, D)
        q = tl.load(Q + qrow[:, None] * D + d[None, :], qrow[:, None] < T * H, 0)
        full_begin = tl.maximum(begin, tl.cdiv(minimum, BN))
        full_end = tl.minimum(end, maximum // BN)
        if begin < full_begin:
            _score_tile(q, K, LOGITS, row, lo, hi, begin * BN, minimum, maximum,
                        T, NB, STRIDE_N, H, D, BM, BN, INV_SQRT_D, BF16, True)
        for tile in tl.range(full_begin, full_end, num_stages=STAGES):
            _score_tile(q, K, LOGITS, row, lo, hi, tile * BN, minimum, maximum,
                        T, NB, STRIDE_N, H, D, BM, BN, INV_SQRT_D, BF16, False)
        if end > full_end and end - 1 >= full_begin:
            _score_tile(q, K, LOGITS, row, lo, hi, (end - 1) * BN, minimum, maximum,
                        T, NB, STRIDE_N, H, D, BM, BN, INV_SQRT_D, BF16, True)


def _require_device(device, *tensors):
    if device.type != "cuda" or any(x.device != device for x in tensors):
        raise ValueError("QSA tensors must share one CUDA device")


def _index_vector(x, name):
    if x.ndim != 1 or x.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"{name} must be a one-dimensional integer tensor")


def _row_bounds(lo, hi, t):
    if any(x.dtype != torch.int32 or x.shape != (t,) or not x.is_contiguous() for x in (lo, hi)):
        raise ValueError("lo_blk and hi_blk must be contiguous int32 row vectors")


def qsa_indexer_prep(q_raw, token_k, q_weight, k_weight, positions, cos, sin,
                     block_first, block_last, cfg: IndexerConfig, *, query_indices=None, axis=None):
    """Normalize/rotate local Q and pool/normalize/rotate the global packed K blocks."""
    if q_raw.ndim != 3 or q_raw.shape[1:] != (cfg.heads, cfg.dim):
        raise ValueError("q_raw must have shape [tokens, heads, dim]")
    if token_k.ndim != 2 or token_k.shape[1] != cfg.dim:
        raise ValueError("token_k must have shape [tokens, dim]")
    if q_raw.dtype != torch.bfloat16 or token_k.dtype != torch.bfloat16:
        raise ValueError("QSA prep expects BF16 projected Q and K")
    if q_raw.stride(-1) != 1 or token_k.stride(-1) != 1:
        raise ValueError("QSA prep expects contiguous head lanes")
    if any(w.numel() != cfg.dim or not w.is_contiguous() for w in (q_weight, k_weight)):
        raise ValueError("Q and K weights must be contiguous with dim elements")
    if positions.ndim not in (1, 2) or positions.dtype not in (torch.int32, torch.int64):
        raise ValueError("positions must be a 1D or 2D integer tensor")
    if positions.shape[-1] < max(q_raw.shape[0], token_k.shape[0]):
        raise ValueError("positions must cover the input tokens")
    if cfg.rope_rounding not in ("sglang", "fp32"):
        raise ValueError("invalid RoPE rounding mode")
    if not 0 <= cfg.rotary_dim <= cfg.dim or cfg.rotary_dim % 2:
        raise ValueError("rotary_dim must be even and between zero and dim")
    mrope = positions.ndim == 2
    _require_device(q_raw.device, token_k, q_weight, k_weight, positions, cos, sin, block_first, block_last)
    if mrope:
        if axis is None or axis.ndim != 1 or axis.numel() != cfg.rotary_dim // 2 or not axis.is_contiguous():
            raise ValueError("mRoPE requires a contiguous axis vector with rotary_dim // 2 elements")
        _index_vector(axis, "axis")
        _require_device(q_raw.device, axis)
    if any(v.ndim != 2 or v.shape[1] < cfg.rotary_dim // 2 or v.stride(-1) != 1 for v in (cos, sin)):
        raise ValueError("cos and sin must be tables with contiguous rotary lanes")
    _index_vector(block_first, "block_first")
    _index_vector(block_last, "block_last")
    if block_first.shape != block_last.shape or cfg.compress_ratio <= 0:
        raise ValueError("block bounds must match and compress_ratio must be positive")
    if query_indices is not None:
        _index_vector(query_indices, "query_indices")
        _require_device(q_raw.device, query_indices)
    dims = cfg.heads, cfg.dim, cfg.rotary_dim
    t = q_raw.shape[0] if query_indices is None else query_indices.numel()
    nb = block_first.numel()
    q = q_raw.new_empty((t, cfg.heads, cfg.dim))
    k = token_k.new_empty((nb, cfg.dim))
    indexed = query_indices is not None
    pos_axes = positions.shape[0] if mrope else 1
    table_rows = min(cos.shape[0], sin.shape[0])
    rounds = cfg.rope_rounding == "sglang"
    if t:
        _prep[(t, cfg.heads)](
            q_raw, q_weight, None, None, query_indices, positions, axis, cos, sin, q,
            t, q_raw.shape[0], q_raw.stride(0), q_raw.stride(1), positions.stride(0), positions.stride(-1),
            cos.stride(0), sin.stride(0), 0, 0, query_indices.stride(0) if indexed else 0,
            pos_axes, table_rows, *dims, cfg.compress_ratio, cfg.eps,
            False, indexed, mrope, rounds, enable_fp_fusion=False,
        )
    if nb:
        _prep[(nb, 1)](
            token_k, k_weight, block_first, block_last, None, positions, axis, cos, sin, k,
            nb, token_k.shape[0], token_k.stride(0), 0, positions.stride(0), positions.stride(-1),
            cos.stride(0), sin.stride(0), block_first.stride(0), block_last.stride(0), 0,
            pos_axes, table_rows, 1, cfg.dim, cfg.rotary_dim, cfg.compress_ratio,
            cfg.eps, True, False, mrope, rounds, enable_fp_fusion=False,
        )
    return q, k


def _score_stride(nb):
    # Skew power-of-two row strides so consecutive queries use different partitions.
    return nb + 8 if nb and nb % 64 == 0 else nb


def _score_rows(q_chunk, nb):
    # Preserve the 256 MiB budget at q_chunk=1024, including physical row padding.
    return min(q_chunk, max(1, q_chunk * 65536 // max(1, _score_stride(nb))))


def _score_buffer(q, t, nb):
    return q.new_empty((t, _score_stride(nb)), dtype=torch.float32)[:, :nb]


def qsa_indexer_score_1d(q, block_k, lo_blk, hi_blk, cfg: IndexerConfig, *, out=None):
    """Write only valid score ranges. Callers must ignore uninitialized columns."""
    if q.ndim != 3 or q.shape[1:] != (cfg.heads, cfg.dim):
        raise ValueError("q must have shape [tokens, heads, dim]")
    if block_k.ndim != 2 or block_k.shape[1] != cfg.dim:
        raise ValueError("block_k must have shape [blocks, dim]")
    if q.dtype != block_k.dtype or q.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError("Q and K must have the same BF16 or FP32 dtype")
    if not q.is_contiguous() or not block_k.is_contiguous():
        raise ValueError("score expects contiguous Q and K")
    _require_device(q.device, block_k, lo_blk, hi_blk)
    t, nb = q.shape[0], block_k.shape[0]
    _row_bounds(lo_blk, hi_blk, t)
    if out is None:
        out = _score_buffer(q, t, nb)
    _require_device(q.device, out)
    if (out.shape != (t, nb) or out.dtype != torch.float32
            or out.stride(1) != 1 or out.stride(0) < nb):
        raise ValueError("out must be FP32 [tokens, blocks] with non-overlapping rows")
    if t and nb:
        q_tiles = triton.cdiv(t, _SCORE_BM)
        splits = min(triton.cdiv(_SCORE_CTAS, q_tiles), triton.cdiv(nb, 4 * _SCORE_BN))
        _score_1d[(q_tiles, splits)](
            q, block_k, lo_blk, hi_blk, out, t, nb, out.stride(0), splits,
            cfg.heads, cfg.dim, _SCORE_BM, _SCORE_BN, cfg.dim**-0.5, q.dtype == torch.bfloat16,
            _SCORE_STAGES, num_warps=_SCORE_WARPS,
        )
    return out


def _require_private(path, *, directory=False):
    info = path.lstat()
    correct_type = stat.S_ISDIR if directory else stat.S_ISREG
    if not correct_type(info.st_mode) or info.st_uid != geteuid() or info.st_mode & 0o022:
        raise RuntimeError(f"unsafe QSA extension cache path: {path}")


def load_topk(build_directory: str, *, prebuilt=False):
    """Build or verify the selector in a caller-owned, non-writable-by-others cache."""
    build = Path(build_directory)
    if not prebuilt:
        build.mkdir(mode=0o700, parents=True, exist_ok=True)
    _require_private(build, directory=True)
    source = Path(__file__).with_name("canonical_topk.cu").read_bytes()
    digest = sha256(source).hexdigest() + "\n"
    sidecar = build / f"{_EXT_NAME}.source.sha256"
    library = build / f"{_EXT_NAME}.so"
    if prebuilt:
        _require_private(sidecar)
        if sidecar.read_bytes() != digest.encode("ascii"):
            raise RuntimeError("prebuilt QSA selector source SHA-256 mismatch")
        _require_private(library)
        spec = spec_from_file_location(_EXT_NAME, library)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"cannot load QSA selector extension: {library}")
        module = module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    from torch.utils.cpp_extension import load_inline

    decl = """
    #include <optional>
    #include <pybind11/stl.h>

    void topk(torch::Tensor scores, torch::Tensor lo, torch::Tensor hi,
              torch::Tensor token_start, torch::Tensor block_start, torch::Tensor limit,
              torch::Tensor blocks, std::optional<torch::Tensor> tokens, int k, int ratio,
              bool include_tail_block);

    PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
        namespace py = pybind11;
        m.def("topk", &topk, py::arg("scores"), py::arg("lo"), py::arg("hi"),
              py::arg("token_start"), py::arg("block_start"), py::arg("limit"),
              py::arg("blocks"), py::arg("tokens"), py::arg("k"), py::arg("ratio"),
              py::arg("include_tail_block") = false);
    }
    """
    module = load_inline(name=_EXT_NAME, cpp_sources=decl, cuda_sources=source.decode("utf-8"),
                         build_directory=str(build),
                         extra_cuda_cflags=["-O3"], verbose=False)
    if Path(module.__file__).name != library.name:
        raise RuntimeError("use a fresh build directory for a new QSA source version")
    _require_private(library)
    with NamedTemporaryFile(mode="w", dir=build, delete=False) as output:
        output.write(digest)
    Path(output.name).replace(sidecar)
    return module


def _validate_selection(cfg):
    if not 1 <= cfg.block_topk <= 512:
        raise ValueError("canonical selector supports 1 to 512 blocks")
    if not 1 <= cfg.compress_ratio <= (2**31 - 1) // cfg.block_topk:
        raise ValueError("invalid token expansion ratio")


_ALLOCATE_TOKENS = object()


def qsa_canonical_topk_expand(scores, lo_blk, hi_blk, token_start, token_block_start, limit,
                              cfg: IndexerConfig, *, extension, block_ids=None, token_ids=None,
                              include_tail_block: bool = False, tokens=_ALLOCATE_TOKENS):
    """Return canonical blocks and optional token IDs. The token limit is inclusive."""
    _validate_selection(cfg)
    if scores.ndim != 2:
        raise ValueError("scores must have shape [tokens, blocks]")
    if include_tail_block and tokens is not None:
        raise ValueError("include_tail_block=True requires tokens=None")
    t = scores.shape[0]
    if block_ids is None:
        block_ids = scores.new_empty((t, cfg.block_topk + int(include_tail_block)), dtype=torch.int32)
    if tokens is _ALLOCATE_TOKENS:
        tokens = token_ids
        if tokens is None:
            tokens = scores.new_empty((t, cfg.token_topk), dtype=torch.int32)
    elif token_ids is not None:
        raise ValueError("pass only one of token_ids and tokens")
    args = (scores, lo_blk, hi_blk, token_start, token_block_start, limit,
            block_ids, tokens, cfg.block_topk, cfg.compress_ratio)
    extension.topk(*args, include_tail_block)
    return block_ids, tokens


def qsa_indexer_score_topk(q, block_k, lo_blk, hi_blk, token_start, token_block_start, limit,
                           cfg: IndexerConfig, *, extension, include_tail_block: bool = False,
                           tokens=_ALLOCATE_TOKENS):
    """Score and select with one reused query-chunk scratch buffer."""
    if cfg.q_chunk <= 0:
        raise ValueError("q_chunk must be positive")
    _validate_selection(cfg)
    if include_tail_block and tokens is not None:
        raise ValueError("include_tail_block=True requires tokens=None")
    if q.ndim != 3 or q.shape[1:] != (cfg.heads, cfg.dim):
        raise ValueError("q must have shape [tokens, heads, dim]")
    if block_k.ndim != 2 or block_k.shape[1] != cfg.dim:
        raise ValueError("block_k must have shape [blocks, dim]")
    t, nb = q.shape[0], block_k.shape[0]
    if tokens is not _ALLOCATE_TOKENS and tokens is not None and (
            tokens.shape != (t, cfg.token_topk) or tokens.dtype != torch.int32
            or tokens.device != q.device or not tokens.is_contiguous()):
        raise ValueError("tokens must be contiguous int32 [T, token_topk] on q.device")
    blocks = q.new_empty((t, cfg.block_topk + int(include_tail_block)), dtype=torch.int32)
    if tokens is _ALLOCATE_TOKENS:
        tokens = q.new_empty((t, cfg.token_topk), dtype=torch.int32)
    if not t:
        if q.dtype != block_k.dtype or q.dtype not in (torch.bfloat16, torch.float32):
            raise ValueError("Q and K must have the same BF16 or FP32 dtype")
        if not q.is_contiguous() or not block_k.is_contiguous():
            raise ValueError("score expects contiguous Q and K")
        _row_bounds(lo_blk, hi_blk, t)
        if any(x.shape != (t,) or x.dtype != torch.int32 or not x.is_contiguous()
               for x in (token_start, token_block_start, limit)):
            raise ValueError("token routing metadata must be contiguous int32 row vectors")
        if any(x.device != q.device for x in (block_k, lo_blk, hi_blk, token_start, token_block_start, limit)):
            raise ValueError("QSA tensors must share one device")
        return blocks, tokens
    chunk = _score_rows(cfg.q_chunk, nb)
    scores = _score_buffer(q, min(t, chunk), nb)
    for start in range(0, t, chunk):
        r = slice(start, min(t, start + chunk))
        current = scores[:r.stop-start]
        qsa_indexer_score_1d(q[r], block_k, lo_blk[r], hi_blk[r], cfg, out=current)
        qsa_canonical_topk_expand(current, lo_blk[r], hi_blk[r], token_start[r], token_block_start[r],
                                  limit[r], cfg, extension=extension, block_ids=blocks[r],
                                  tokens=None if tokens is None else tokens[r],
                                  include_tail_block=include_tail_block)
    return blocks, tokens


def qsa_indexer_select(q_raw, token_k, q_weight, k_weight, positions, cos, sin,
                       block_first, block_last, lo_blk, hi_blk, token_start, token_block_start,
                       limit, cfg: IndexerConfig, *, extension, query_indices=None, axis=None,
                       include_tail_block: bool = False, tokens=_ALLOCATE_TOKENS):
    """Prepare projected tensors and return canonical blocks and optional expanded tokens."""
    q, keys = qsa_indexer_prep(q_raw, token_k, q_weight, k_weight, positions, cos, sin,
                               block_first, block_last, cfg, query_indices=query_indices, axis=axis)
    return qsa_indexer_score_topk(q, keys, lo_blk, hi_blk, token_start, token_block_start,
                                  limit, cfg, extension=extension, include_tail_block=include_tail_block,
                                  tokens=tokens)
