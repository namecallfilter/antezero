"""emb_fix: embedding tables at the trunk's scale, in their own Adam group (eps 1e-8, lr multiplier); off = unchanged."""
import types

import antezero_sim as az
import torch
import torch.nn as nn

from antezero_agent import models
from antezero_agent.algorithms.optim import build_optimizer, embedding_tables, muon_params
from antezero_agent.algorithms.ppo import PPO
from antezero_agent.config import parse

GROUPS, _ = az.balatro_obs_layout()
CPU = torch.device("cpu")
SMALL = ["d_model=32", "layers=1", "heads=2", "embed_from=", "compile=0"]


def _model(cfg):
    torch.manual_seed(0)
    return models._make(models.model_config(cfg), GROUPS)


def test_off_is_the_old_optimizer():
    cfg = parse(SMALL)
    assert not cfg.emb_fix
    m = _model(cfg)
    opt, _ = build_optimizer(m, cfg, CPU)
    adam = opt.opts[-1]
    assert len(adam.param_groups) == 1 and adam.param_groups[0]["eps"] == 1e-5
    assert all("lr_mult" not in g for g in opt.param_groups)
    # the old layout: Muon = muon_params, Adam = everything else
    assert {id(p) for p in opt.opts[0].param_groups[0]["params"]} == {id(p) for p in muon_params(m, cfg)}
    # same seed, flag off -> the same tables as an explicit emb_fix=0
    m2 = _model(parse(SMALL + ["emb_fix=0"]))
    assert all(torch.equal(a, b) for a, b in zip(m.state_dict().values(), m2.state_dict().values()))


def test_on_rescales_and_groups():
    cfg = parse(SMALL + ["emb_fix=1", "emb_lr_mult=3"])
    m = _model(cfg)
    zero = [mod.weight for mod in m.modules() if isinstance(mod, nn.Embedding) and not mod.weight.any()]
    n = models.rescale_embeddings(m, cfg.emb_std)
    assert n > 5 and abs(float(m.center.weight.std()) - 0.02) < 1e-4 and abs(float(m.suit.weight.std()) - 0.02) < 1e-4
    assert all(not w.any() for w in zero)                        # zero-init tables stay zero
    opt, _ = build_optimizer(m, cfg, CPU)
    emb = [g for g in opt.param_groups if "lr_mult" in g]
    assert len(emb) == 1 and emb[0]["eps"] == 1e-8 and emb[0]["lr_mult"] == 3
    tables = {id(p) for p in embedding_tables(m)}
    assert {id(p) for p in emb[0]["params"]} == tables
    others = [p for g in opt.param_groups if g is not emb[0] for p in g["params"]]
    assert not tables & {id(p) for p in others}
    # PPO.begin_update scales the embedding group's lr
    ppo = types.SimpleNamespace(cfg=cfg, opt=opt, emb_ids=set(), net=types.SimpleNamespace(emb_params=[]),
                                state={"kl_ctl": {"m": 1.0, "ema": None}})
    lr = PPO.begin_update(ppo, types.SimpleNamespace(update=0, steps=0))
    assert emb[0]["lr"] == lr * 3 and all(g["lr"] == lr for g in opt.param_groups if g is not emb[0])


def test_build_applies_the_rescale():
    net = models.build(parse(SMALL + ["emb_fix=1"]), GROUPS, CPU)
    assert abs(float(net.model.rank.weight.std()) - 0.02) < 1e-4
    net0 = models.build(parse(SMALL), GROUPS, CPU)
    assert float(net0.model.rank.weight.std()) > 0.5
