import pytest
import torch

from sm90_kernels import hc_combine


@pytest.mark.parametrize("t", [0, 5])
def test_cpu_hc_combine(t):
    x = torch.randn((t, 24), dtype=torch.bfloat16, requires_grad=True)
    y = torch.randn((t, 6), dtype=torch.bfloat16, requires_grad=True)
    gate = torch.randn((t, 4), requires_grad=True)
    out = hc_combine(x, y, gate, 4)
    expected = (x.float().reshape(t, 4, 6) + y.float()[:, None, :] * gate[:, :, None]).flatten(1)
    torch.testing.assert_close(out, expected.bfloat16(), rtol=0, atol=0)
    out.float().sum().backward()
    assert all(v.grad is not None for v in (x, y, gate))
    for args in ((x, y, gate, 0), (x, y, gate, 5), (x, y[:, :1], gate, 4), (x, y, gate[:, :1], 4)):
        with pytest.raises(ValueError):
            hc_combine(*args)


def test_cpu_hc_combine_fp64_and_devices():
    residual = torch.tensor([[1.0, 1.0]], dtype=torch.float64)
    block = torch.tensor([[2.0**-40]], dtype=torch.float64)
    gate = torch.tensor([[1.5, -2.5]], dtype=torch.float64)
    torch.testing.assert_close(hc_combine(residual, block, gate, 2),
                               residual + block * gate, rtol=0, atol=0)
    for args in ((residual, block.to("meta"), gate), (residual, block, gate.to("meta"))):
        with pytest.raises(ValueError, match="share a device"):
            hc_combine(*args, 2)
