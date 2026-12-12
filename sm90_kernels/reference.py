"""FP32 oracles. Double-precision linear products isolate CUDA TF32 settings."""
import math

import torch


def require_contiguous(*tensors):
    if any(not tensor.is_contiguous() for tensor in tensors if tensor is not None):
        raise ValueError("contiguous tensors are required")


def ieee_linear(x, weight):
    return (x.double() @ weight.double().transpose(-1, -2)).float()


def hc_mix(x, weight, down, up, inject, cfg):
    require_contiguous(x, weight, down, up, inject)
    dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
    linear = (lambda a, w: a @ w.T) if dtype == torch.float64 else ieee_linear
    groups = x.to(dtype).reshape(x.shape[0], cfg.groups, cfg.channels)
    normed = groups * torch.rsqrt(groups.square().mean(-1, keepdim=True) + cfg.eps)
    normed = normed * (1 + weight.to(dtype).reshape(cfg.groups, cfg.channels))
    flat = normed.flatten(1)
    hidden = torch.nn.functional.silu(linear(flat, down) / cfg.groups)
    gate = linear(hidden, up).sigmoid().reshape_as(normed)
    mixed = (gate * normed).mean(1)
    post = None if inject is None else 2 * (linear(flat, inject) / cfg.groups).sigmoid()
    return mixed, post


def hc_combine(residual, y, post, cfg):
    require_contiguous(residual, y, post)
    streams = residual.float().reshape(residual.shape[0], cfg.groups, cfg.channels)
    return (streams + y.float().unsqueeze(1) * post.float().unsqueeze(-1)).flatten(1)


def canonical_blocks(scores, valid, k):
    require_contiguous(scores)
    clean = torch.where(scores == 0, 0.0, scores)
    # Stable descending order leaves equally scored block IDs in increasing order.
    # NaN ranks below -Inf, and invalid blocks rank below valid NaN.
    by_value = torch.argsort(torch.nan_to_num(clean, nan=-torch.inf,
                                            posinf=torch.inf, neginf=-torch.inf),
                             dim=-1, descending=True, stable=True)
    priority = torch.where(valid, torch.where(scores.isnan(), 1, 2), 0)
    by_priority = torch.argsort(priority.gather(-1, by_value), dim=-1, descending=True, stable=True)
    order = by_value.gather(-1, by_priority)[..., :k]
    order = order.masked_fill(~valid.gather(-1, order), -1)
    return torch.nn.functional.pad(order, (0, k - order.shape[-1]), value=-1)


def packed_rows(lengths, ratio, device):
    lengths = torch.tensor(lengths, dtype=torch.long, device=device)
    start = torch.cat((lengths.new_zeros(1), lengths.cumsum(0)))
    blocks = (lengths + ratio - 1) // ratio
    block_start = torch.cat((blocks.new_zeros(1), blocks.cumsum(0)))
    local = torch.arange(int(start[-1]), device=device) - torch.repeat_interleave(start[:-1], lengths)
    lower = torch.repeat_interleave(block_start[:-1], lengths)
    return start, local, lower, block_start


def valid_blocks(local, lower, nblocks, ratio):
    ids = torch.arange(nblocks, device=local.device)
    return (ids >= lower[:, None]) & (ids < (lower + (local + 1) // ratio)[:, None])


def index_scores(q, keys):
    require_contiguous(q, keys)
    heads = q.float().transpose(0, 1).contiguous()
    return (heads @ keys.float().T).relu().sum(0) / math.sqrt(q.shape[-1])


def qsa_block_attention(q, k, v, block_ids, lo, hi, block_first, block_last, scale,
                        *, dtype=torch.float64, block_size: int = 4):
    """Block-indexed oracle with inclusive row bounds and half-open block_last."""
    if dtype not in (torch.float32, torch.float64):
        raise ValueError("reference dtype must be FP32 or FP64")
    t, hq, d = q.shape
    s, hkv, _ = k.shape
    zero = sum(x.reshape(-1)[:0].to(dtype).sum() for x in (q, k, v))
    if not t:
        return zero.expand(t, hq, d)
    ids, lows, highs, first, last = (
        x.tolist() for x in (block_ids, lo, hi, block_first, block_last)
    )
    output = []
    for row, selected in enumerate(ids):
        tokens = [
            token for block in sorted(set(selected)) if 0 <= block < len(first)
            for token in range(max(0, lows[row], first[block]),
                               min(s, highs[row] + 1, last[block], first[block] + block_size))
        ]
        if not tokens:
            output.append(zero.expand(hq, d))
            continue
        idx = torch.tensor(tokens, device=q.device, dtype=torch.long)
        query = q[row].to(dtype).reshape(hkv, hq // hkv, d)
        keys, values = (x.index_select(0, idx).to(dtype).transpose(0, 1) for x in (k, v))
        score = (query.unsqueeze(-2) * keys[:, None]).sum(-1) * scale
        weights = torch.softmax(score, dim=-1)
        output.append((weights.unsqueeze(-1) * values[:, None]).sum(-2).reshape(hq, d))
    return torch.stack(output)
