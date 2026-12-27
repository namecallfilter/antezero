"""ent_enc (models/entity_rl.py): linked entity embeddings in the RL trainer -- the four encoders build center rows
from the spec, gradients reach the concept / role tables, the shared trunk tables and delta_id, the optimizer puts
the tables in Adam, post_step shrinks delta_id by usage, and ent_enc=none leaves the model as before."""
import types

import numpy as np
import pytest
import torch

from antezero_agent import models
from antezero_agent.algorithms.optim import build_optimizer, muon_params
from antezero_agent.config import parse
from antezero_agent.env import IDS
from antezero_agent.models.entity_rl import KINDS, EncodedCenter

from test_entity_encoder import GROUPS, ROW, out_sum, states

CPU = torch.device("cpu")
SMALL = ["d_model=32", "layers=1", "heads=2", "embed_from=", "compile=0", "emb_fix=1"]


def net(kind, extra=()):
    torch.manual_seed(0)
    return models.build(parse(SMALL + [f"ent_enc={kind}", *extra]), GROUPS, CPU).model


@pytest.mark.parametrize("kind", KINDS)
def test_encoder_rows_and_grads(kind):
    m = net(kind)
    enc = m.entity_encoder
    assert isinstance(m.center, EncodedCenter)
    T = m.center.weight
    rows = enc.rows
    assert torch.isfinite(T).all()
    # encoded rows come from the spec, at the trunk tables' scale; delta starts at 0
    assert not m.center.base.weight[rows].any()
    rms = float(T[rows].pow(2).mean().sqrt())
    assert 0.01 < rms < 0.04, rms
    # distinct entities get distinct rows
    j = [ROW["j_bloodstone"], ROW["j_lusty_joker"], ROW["j_cloud_9"]]
    assert float(torch.cdist(T[j], T[j]).triu(1).max()) > 0
    m.train()
    out_sum(m, states()).backward()
    for name, p in [("concept", enc.concept_emb.weight), ("role", enc.role_emb.weight), ("suit", m.suit.weight),
                    ("delta", m.center.base.weight)]:
        assert p.grad is not None and p.grad.abs().sum() > 0, name


def test_optimizer_groups_and_shrinkage():
    m = net("sum", ["ent_delta_wd=1.0"])
    cfg = parse(SMALL + ["ent_enc=sum"])
    opt, _ = build_optimizer(m, cfg, CPU)
    emb = [g for g in opt.param_groups if "lr_mult" in g][0]
    ids = {id(p) for p in emb["params"]}
    enc = m.entity_encoder
    assert {id(enc.concept_emb.weight), id(enc.role_emb.weight), id(m.center.base.weight)} <= ids
    assert not ids & {id(p) for p in muon_params(m, cfg)}
    base = m.center.base.weight
    with torch.no_grad():
        base[enc.rows] = 0.01
    base.grad = torch.zeros_like(base)
    base.grad[enc.rows[0]] = 1.0                       # only the first entity was used this step
    enc.post_step(0.01)
    assert float(base[enc.rows[0]].abs().max()) > float(base[enc.rows[1]].abs().max())   # rare rows shrink more
    s = enc.stats()
    assert set(s) >= {"ent_delta_ratio", "ent_usage_min"}


@pytest.mark.parametrize("kind", KINDS)
def test_encoder_interface(kind):
    """encoder(spec arrays, concept table, role table) -> [n_entities, d], for any tables of the right shapes."""
    enc = net(kind).entity_encoder
    C, R = enc.concept_table().detach(), enc.role_emb.weight.detach()
    out = enc.encoder(enc, torch.randn_like(C) * 0.02, torch.randn_like(R))
    assert out.shape == (enc.n_ent, enc.d) and torch.isfinite(out).all()


def test_xfmr_clause_masks():
    enc = net("xfmr").entity_encoder
    h = enc.encoder
    m1 = h.x_m1[:, 0]
    assert (m1.diagonal(dim1=1, dim2=2) == 0).all()
    assert h.G >= 2
    # level 1: two real tokens of different clauses of one entity never attend to each other
    slot = h.x_slot.numpy()
    tc, te = enc.t_clause.numpy(), enc.t_ent.numpy()
    for e in range(enc.n_ent):
        js = np.nonzero(te == e)[0]
        if len(set(tc[js])) > 1:
            a, b = next((a, b) for a in js for b in js if tc[a] != tc[b])
            T = h.T
            assert m1[e, slot[a] % T, slot[b] % T] < -1e8
            assert m1[e, slot[a] % T, slot[a] % T] == 0
            break


def test_none_is_unchanged():
    a = models.build(parse(SMALL), GROUPS, CPU).model
    b = models.build(parse(SMALL + ["ent_enc=none"]), GROUPS, CPU).model
    assert list(a.state_dict()) == list(b.state_dict())
    assert not hasattr(b, "entity_encoder")
    assert "ent_enc" not in models.model_config(parse(SMALL))


@pytest.mark.parametrize("kind", KINDS)
def test_checkpoint_roundtrip_and_single_state_dict(kind):
    cfg = parse(SMALL + [f"ent_enc={kind}", "len_buckets=2"])
    torch.manual_seed(0)
    m = models.build(cfg, GROUPS, CPU).model
    m.len_buckets = 2
    mc = models.model_config(cfg)
    assert mc["ent_enc"] == kind
    assert not any(k.startswith("center.encoder.") for k in m.state_dict())
    x = states()
    m.eval()
    with torch.no_grad():
        out1 = m(x)
    m2 = models._make(mc, GROUPS)
    m2.load_state_dict(m.state_dict())
    m2.len_buckets = 2
    m2.eval()
    with torch.no_grad():
        out2 = m2(x)
    assert torch.allclose(out1[0], out2[0], atol=1e-5)
    assert torch.allclose(out1[1], out2[1], atol=1e-5)


def test_eval_cache_and_drift_stats():
    m = net("sum")
    enc = m.entity_encoder
    m.eval()
    with torch.no_grad():
        t1 = enc.table()
        t2 = enc.table()
    assert t1 is t2
    m.train()
    assert enc._cache is None
    s = enc.stats()
    assert {"ent_delta_ratio", "ent_enc_rms", "ent_delta_rms", "ent_own_drift", "ent_own_cos",
            "ent_role_drift", "ent_role_cos"} <= set(s)
    assert s["ent_own_drift"] < 1e-6 and s["ent_own_cos"] > 0.9999


@pytest.mark.parametrize("kind", ("sum", "rolemat", "xfmr"))
def test_role_fix_preserves_init_and_scales_table(kind):
    m0 = net(kind, ["ent_role_fix=0", "ent_delta_wd=0"])
    m1 = net(kind, ["ent_role_fix=1", "ent_delta_wd=0"])
    e0, e1 = m0.entity_encoder, m1.entity_encoder
    # role_emb stored at +-out_std (0.02), forward pass matches +-1 at step 0
    assert abs(float(e1.role_emb.weight.detach().abs().mean()) - 0.02) < 1e-5
    assert torch.allclose(e0.encode().detach(), e1.encode().detach(), atol=1e-5)
    # ent_delta_wd=0 does not decay delta_id
    with torch.no_grad():
        m1.center.base.weight[e1.rows] = 0.01
    e1.post_step(0.01)
    assert torch.allclose(m1.center.base.weight[e1.rows], torch.full_like(m1.center.base.weight[e1.rows], 0.01))
    # checkpoint roundtrip preserves ent_role_fix
    cfg = parse(SMALL + [f"ent_enc={kind}", "ent_role_fix=1", "ent_delta_wd=0"])
    mc = models.model_config(cfg)
    assert mc["ent_role_fix"] is True
    m2 = models._make(mc, GROUPS)
    m2.load_state_dict(m1.state_dict())
    assert torch.allclose(m1.entity_encoder.encode().detach(), m2.entity_encoder.encode().detach(), atol=1e-5)


@pytest.mark.parametrize("kind", KINDS)
def test_bf16_autocast_forward_backward(kind):
    m = net(kind, ["ent_role_fix=1", "ent_delta_wd=0"])
    m.train()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        out_sum(m, states()).backward()
    assert m.entity_encoder.concept_emb.weight.grad is not None
