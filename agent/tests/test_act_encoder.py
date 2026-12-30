"""The encoder's no-grad path in act() (FastEncoder.packed_act) against the packed encoder learn runs."""
import pytest
import torch

from antezero_agent.models import act_kernels as AK
from antezero_agent.models.layers import FastEncoder, FastEncoderLayer
from antezero_agent.speed import pack_index

pytestmark = pytest.mark.skipif(not (torch.cuda.is_available() and AK.HAS_TRITON), reason="needs CUDA and Triton")


def _batch(rows=37, seed=0):
    g = torch.Generator().manual_seed(seed)
    n = torch.randint(4, 60, (rows,), generator=g)
    q = torch.minimum(n, torch.randint(4, 30, (rows,), generator=g))
    _, off, qoff, qidx = pack_index(n.cuda(), int(n.sum()), q.cuda(), int(q.sum()), 64)
    return torch.randn(int(n.sum()), 384, generator=g).cuda(), off, qoff, qidx


def _run(enc, f, args):
    with torch.no_grad(), torch.autocast("cuda", torch.bfloat16):
        assert enc.prepare_act()
        return f(*args)


def _exact(enc, args):
    with torch.no_grad():
        return enc.packed(*args)


def test_packed_act_is_as_close_to_float32_as_packed():
    torch.manual_seed(0)
    enc, args = FastEncoder(FastEncoderLayer(384, 12), 3).cuda().eval(), _batch()
    ref = _exact(enc, args)
    err = lambda y: float((y - ref).norm() / ref.norm())   # noqa: E731
    e_old, e_new = err(_run(enc, enc.packed, args)), err(_run(enc, enc.packed_act, args))
    assert e_new < 1.3 * e_old < 0.02, (e_old, e_new)


@pytest.mark.parametrize("change", ["optimizer", "load_state_dict"])
def test_the_weight_copy_follows_the_weights(change):
    torch.manual_seed(0)
    enc, args = FastEncoder(FastEncoderLayer(384, 12), 2).cuda().eval(), _batch()
    before = _run(enc, enc.packed_act, args)
    ptrs = [t.data_ptr() for t in enc.act_w.w]
    if change == "optimizer":
        for p in enc.parameters():
            p.grad = torch.randn_like(p)
        torch.optim.AdamW(enc.parameters(), lr=1e-2).step()
    else:
        enc.load_state_dict({k: v + 0.02 * torch.randn_like(v) for k, v in enc.state_dict().items()})
    after, ref = _run(enc, enc.packed_act, args), _exact(enc, args)
    assert float((after - ref).norm() / ref.norm()) < 0.02
    assert float((after - before).norm() / ref.norm()) > 0.05
    assert ptrs == [t.data_ptr() for t in enc.act_w.w]   # (in place: a compiled graph keeps its inputs)
