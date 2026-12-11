"""Periodic number encoding (num_enc=periodic, ported from small-arch / 125b): default off = unchanged, periodic
builds/trains under fp32 and bf16 autocast alongside ent_enc=rolemat + ent_role_fix=1, and roundtrips checkpoints."""
import pytest
import torch

from antezero_agent import models
from antezero_agent.config import parse
from antezero_agent.models.num_enc import PeriodicNumEncoder

from test_entity_encoder import GROUPS, out_sum, states

CPU = torch.device("cpu")
SMALL = ["d_model=32", "layers=1", "heads=2", "embed_from=", "compile=0", "emb_fix=1"]


def test_default_linear_unchanged():
    cfg = parse(SMALL)
    assert cfg.num_enc == "linear"
    assert "num_enc" not in models.model_config(cfg)
    torch.manual_seed(0)
    m1 = models.build(cfg, GROUPS, CPU).model
    torch.manual_seed(0)
    m2 = models.build(parse(SMALL + ["num_enc=linear"]), GROUPS, CPU).model
    assert isinstance(m1.num, torch.nn.Linear) and m1.glob_num is None
    assert list(m1.state_dict()) == list(m2.state_dict())
    assert all(torch.equal(a, b) for a, b in zip(m1.state_dict().values(), m2.state_dict().values()))


@pytest.mark.parametrize("bf16", [False, True])
def test_periodic_with_rolemat_grads_and_roundtrip(bf16):
    cfg = parse(SMALL + ["num_enc=periodic", "ent_enc=rolemat", "ent_id_dropout=0",
                         "ent_delta_wd=0", "ent_role_fix=1"])
    torch.manual_seed(0)
    m = models.build(cfg, GROUPS, CPU).model
    assert isinstance(m.num, PeriodicNumEncoder) and isinstance(m.glob_num, PeriodicNumEncoder)
    mc = models.model_config(cfg)
    assert mc["num_enc"] == "periodic"
    x = states()
    # Give the jokers non-zero numeric features (e.g. sell value / chips) so d/d(freq) is non-zero
    o, r, c = dict((n, (o, r, c)) for n, o, r, c in GROUPS)["jokers"]
    J = x[:, o:o + r * c].reshape(len(x), r, c)
    J[:, :2, 6] = 5.0
    x[:, o:o + r * c] = J.reshape(len(x), -1)
    m.train()
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
        out_sum(m, x).backward()
    for name, p in [("num.freq", m.num.freq), ("num.w_f", m.num.w_f), ("num.proj", m.num.proj.weight),
                    ("glob_num.freq", m.glob_num.freq), ("glob_num.w_f", m.glob_num.w_f),
                    ("glob_num.proj", m.glob_num.proj.weight)]:
        assert p.grad is not None and p.grad.abs().sum() > 0, name
    m.eval()
    with torch.no_grad():
        o1 = m(x)
    m2 = models._make(mc, GROUPS)
    m2.load_state_dict(m.state_dict())
    m2.eval()
    with torch.no_grad():
        o2 = m2(x)
    assert torch.allclose(o1[0], o2[0], atol=1e-5) and torch.allclose(o1[1], o2[1], atol=1e-5)
