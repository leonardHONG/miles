"""FP32 oracles. Double-precision linear products isolate CUDA TF32 settings."""
import torch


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
