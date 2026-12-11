"""FP32 oracles. Double-precision linear products isolate CUDA TF32 settings."""
import math

import torch


def require_contiguous(*tensors):
    if any(not tensor.is_contiguous() for tensor in tensors if tensor is not None):
        raise ValueError("contiguous tensors are required")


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
