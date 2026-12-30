"""The encoder's fused kernels (models/mlp_kernels.py) against the PyTorch ops they replace. CUDA only."""
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from antezero_agent.models import mlp_kernels as MK

pytestmark = pytest.mark.skipif(not (torch.cuda.is_available() and MK.HAS_TRITON), reason="needs CUDA and Triton")


def _rel(a, b):
    return float((a.float() - b.float()).norm() / b.float().norm().clamp(min=1e-12))


@pytest.mark.parametrize("T, d", [(1, 384), (77, 384), (3000, 384), (333, 64)])
def test_add_norm_matches_layer_norm(T, d):
    torch.manual_seed(0)
    ln, c0 = nn.LayerNorm(d).cuda(), torch.randn(d, device="cuda")
    with torch.no_grad():
        ln.weight.uniform_(0.5, 2)
        ln.bias.normal_()
    x0, a0, gy, gn = torch.randn(4, T, d, device="cuda")
    out = []
    for new in (False, True):
        ln.zero_grad()
        x, a, c = (t.clone().requires_grad_() for t in (x0, a0, c0))
        if new:
            y, n = MK.add_norm(x, a, c, ln)
        else:
            y = x + a + c
            n = ln(y)
        torch.autograd.backward([y, n], [gy, gn])
        out.append([y, n, x.grad, a.grad, c.grad, ln.weight.grad.clone(), ln.bias.grad.clone()])
    for old, got in zip(*out):
        assert _rel(got, old) < 2e-6


@pytest.mark.parametrize("T, d", [(1, 384), (77, 384), (3000, 384), (333, 64)])
def test_relu_mlp_is_as_exact_as_autocast(T, d):
    """bf16 relu_mlp and the plain layers under autocast, both against fp32: the same error."""
    torch.manual_seed(0)
    l1, l2 = nn.Linear(d, 4 * d).cuda(), nn.Linear(4 * d, d).cuda()
    params = [*l1.parameters(), l2.weight]
    n0, g = torch.randn(2, T, d, device="cuda", dtype=torch.bfloat16)
    out = {}
    for mode in ("fp32", "autocast", "fused"):
        for p in params:
            p.grad = None
        n = (n0.float() if mode == "fp32" else n0.clone()).requires_grad_()
        if mode == "fused":
            m = MK.relu_mlp(n, l1, l2)
        else:
            with torch.autocast("cuda", torch.bfloat16, enabled=mode == "autocast"):
                m = F.linear(F.relu(l1(n)), l2.weight)
        m.backward(g.to(m.dtype))
        out[mode] = [m, n.grad] + [p.grad for p in params]
    for ref, old, new in zip(*out.values()):
        assert _rel(new, ref) < 1.5 * _rel(old, ref) + 1e-4
