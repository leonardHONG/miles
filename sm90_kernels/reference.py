"""FP32 oracles. Double-precision linear products isolate CUDA TF32 settings."""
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
