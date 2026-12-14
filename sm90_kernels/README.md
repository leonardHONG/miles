# SM90 training kernels

Standalone PyTorch kernels for 4-stream Hyper-Connections (4-HC), canonical
block selection, and Pack4 block-sparse attention. The kernels run on NVIDIA
Hopper SM90 and can be used from this checkout without importing Miles.

## Setup

Use a CUDA-enabled PyTorch installation and the CUDA toolkit with `nvcc`.
The H800 reference environment used Python 3.12, CUDA 12.9, PyTorch
2.13.0+cu129, Triton 3.7.1, NVIDIA CUTLASS DSL 4.6.2, Quack 0.6.4,
Apache TVM FFI 0.1.11, and CUDA Python 12.9.7. Run the commands below
from the checkout root.

```sh
CUDA_VISIBLE_DEVICES="" python -m pytest sm90_kernels/tests -k test_cpu
TORCH_CUDA_ARCH_LIST=9.0a python -m pytest sm90_kernels/tests
```

The first command exercises CPU references, shape validation and the block-only
selector interface. The full suite also tests GPU parity, zero-copy integration,
CUDA Graph replay and the canonical Top-K warp-boundary regression.

## Usage

```python
from sm90_kernels import IndexerConfig, qsa_packed_attention
from sm90_kernels.indexer import load_topk, qsa_canonical_topk_expand

selector = load_topk(".cache/sm90_selector")
block_ids, _ = qsa_canonical_topk_expand(
    scores, lo_blk, hi_blk, token_start, token_block_start, limit,
    IndexerConfig(), extension=selector, include_tail_block=True, tokens=None,
)
out = qsa_packed_attention(
    q, k, v, block_ids, token_start, limit, block_first, block_last, 256**-0.5,
)
```

Set `prebuilt=True` on later selector loads to verify the cached extension
against the CUDA source. The cache must be owned by the caller and writable
only by the owner. The selector can alternatively prepare and score the
indexer projections through `qsa_indexer_select`. Its `rope_rounding="fp32"`
mode keeps intermediates in FP32 until the final cast. The default
`"sglang"` reproduces the BF16 intermediate rounding order.

Attention takes contiguous, 16-byte-aligned BF16 tensors `q[T,Hq,256]` and
`k/v[S,Hkv,256]`. Routing tensors use contiguous int32. Row bounds are
inclusive and block spans are half-open. A value of `-1` pads the route list. Forward
visits blocks in canonical order and is bitwise deterministic for fixed
inputs. Backward uses floating-point atomic additions and can vary in its
last bits between runs.

Use `hc_mix_inject` from `sm90_kernels.hc` with an `HCConfig` for the
4-HC mix and post-gate. Apply `hc_combine` to the residual and block
output to combine streams.

## H800 microbenchmark

A single H800 ran a synthetic Pack4 attention workload with 32,768 query
rows, 262,144 KV rows, 16 query heads, 2 KV heads, and 512 selected blocks
per query. Sparse routes produced approximately 3.0× union expansion.
With 5 warmups and 15 timed iterations, forward took 29.1 ms and the full
training call took 178.6 ms. This is a kernel microbenchmark on one GPU.

```sh
python -m sm90_kernels.benchmark --routing diverse --warmup 5 --iters 15
```
