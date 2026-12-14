"""Measure Pack4 attention on a synthetic Hopper workload."""

import argparse
import json

import torch

from .qsa_attention import qsa_packed_attention


def routing_ids(hi, width, routing):
    cols = torch.arange(width, device=hi.device)
    if routing == "window":
        return (hi[:, None] // 4 - width + 1 + cols).clamp_min(-1).int()

    rows = torch.arange(hi.numel(), device=hi.device)
    slots = rows % 4
    available = hi[rows - slots].long() // 4 + 1
    shared = width // 3
    private = width - shared
    capacity = available.clamp_max(shared + 4 * private)
    # Distinct ranks span the eligible prefix with a different rotation per group.
    # The common third is shared by the four rows, and each other rank belongs to one row.
    ranks = cols[None, :] + torch.where(cols < shared, 0, slots[:, None] * private)
    rotate = (rows // 4 * 2654435761) % available
    chosen = (ranks * available[:, None] // capacity[:, None] + rotate[:, None]) % available[:, None]
    return torch.where(ranks < capacity[:, None], chosen, -1).int()



def _measure(fn, warmup, repeats):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    samples = []
    for _ in range(repeats):
        begin = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        begin.record()
        fn()
        end.record()
        samples.append((begin, end))
    torch.cuda.synchronize()
    return sum(begin.elapsed_time(end) for begin, end in samples) / repeats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--routing", choices=("diverse", "window"), default="diverse")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iters", type=int, default=15)
    args = parser.parse_args()
    if args.warmup < 1 or args.iters < 1:
        parser.error("warmup and iters must be positive")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        parser.error("run on an SM90 GPU")

    device = torch.device("cuda")
    rng = torch.Generator(device=device).manual_seed(20261210)
    t, s, hq, hkv, width, head_dim = 32768, 262144, 16, 2, 512, 256
    inputs = tuple(
        torch.randn(shape, dtype=torch.bfloat16, device=device, generator=rng).requires_grad_()
        for shape in ((t, hq, head_dim), (s, hkv, head_dim), (s, hkv, head_dim))
    )
    grad = torch.randn(inputs[0].shape, dtype=torch.bfloat16, device=device, generator=rng)
    first = torch.arange(0, s, 4, dtype=torch.int32, device=device)
    last = first + 4
    lo = torch.zeros(t, dtype=torch.int32, device=device)
    hi = torch.arange(s - t, s, dtype=torch.int32, device=device)
    ids = routing_ids(hi, width, args.routing)

    def forward():
        return qsa_packed_attention(*inputs, ids, lo, hi, first, last, head_dim**-0.5)

    def train():
        return torch.autograd.grad(forward(), inputs, grad)

    result = {
        "routing": args.routing,
        "forward_ms": _measure(forward, args.warmup, args.iters),
        "train_ms": _measure(train, args.warmup, args.iters),
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
