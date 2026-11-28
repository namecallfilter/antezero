"""ppo.update's out-of-memory fallback calls opt.zero_grad(set_to_none=True): the Muon + Adam pair (Optimizers)
must take it like a torch optimizer."""
import torch

from antezero_agent.rl.algorithms.optim import Optimizers


def test_optimizers_zero_grad_takes_set_to_none():
    a, b = torch.nn.Parameter(torch.ones(2)), torch.nn.Parameter(torch.ones(2))
    o = Optimizers(torch.optim.SGD([a], lr=0.1), torch.optim.Adam([b]))
    (a.sum() + b.sum()).backward()
    o.zero_grad(set_to_none=True)
    assert a.grad is None and b.grad is None
    (a.sum() + b.sum()).backward()
    o.zero_grad(set_to_none=False)
    assert torch.equal(a.grad, torch.zeros(2)) and torch.equal(b.grad, torch.zeros(2))
    o.zero_grad()
    assert a.grad is None
