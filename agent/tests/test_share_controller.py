"""Gradient-share controller: vf_coef / ent_coef set from the trunk gradient norms of pg, the value loss and the
entropy, measured on the first minibatch every share_every updates."""

import copy
import math
from types import SimpleNamespace

import torch

from antezero_agent.algorithms.schedules import update_share_controller
from test_ppo_oom import OBS, Tiny, trainer

SHARE = dict(share_ctl=True, share_vf_target=0.5, share_ent_target=0.018, share_every=4, share_ema=0.1,
             share_max_step=0.05, share_vf_min=0.005, share_vf_max=2.0, ent_coef_min=1e-4, ent_coef_max=0.05, share_start=0, share_ent_ctl=True,
             target_kl=0.0, ent_target=0.0, embed_adam=True)

def ctl0():
    return {"vf": 0.5, "ent": 0.01, "ema_pg": None, "ema_ent": None, "ema_vl": None, "n": 0}

def test_first_measurement_sets_the_coefficients_then_steps_are_limited():
    c = SimpleNamespace(**SHARE)
    ctl = ctl0()
    update_share_controller(c, ctl, 1.71, 6.96, 19.2)   # run 106's u10000 trunk norms
    assert math.isclose(ctl["vf"], 0.5 * 1.71 / 19.2) and math.isclose(ctl["ent"], 0.018 * 1.71 / 6.96)
    assert ctl["n"] == 1
    vf, ent = ctl["vf"], ctl["ent"]
    update_share_controller(c, ctl, 1.71, 6.96, 19.2 / 100)   # value grads 100x smaller: vf wants 100x
    assert math.isclose(ctl["vf"], vf * 1.05) and math.isclose(ctl["ent"], ent)
    update_share_controller(c, ctl, 1.71, float("nan"), 1.0)   # skipped
    assert ctl["n"] == 2
    for _ in range(2000):
        update_share_controller(c, ctl, 1.0, 1e-6, 1e-6)
    assert (ctl["vf"], ctl["ent"]) == (2.0, 0.05)

def test_the_ppo_update_uses_and_moves_the_controller_coefficients_and_resumes():
    from antezero_agent.algorithms.ppo import PPO
    x = torch.randn(4, OBS, generator=torch.Generator().manual_seed(2))
    m0 = Tiny()
    t0 = trainer(m0, 8)
    for key, v in SHARE.items():
        setattr(t0.cfg, key, v)
    net = SimpleNamespace(model=m0, pick_train=None, emb_params=[])
    t = PPO(t0.cfg, net, torch.device("cpu"), opt=t0.opt)
    t.buffer, t.buf_dev, t.amp = t0.buffer, t0.buf_dev, False
    t.lr = 0.1
    assert [id(p) for p in t.trunk] == [id(m0.body.weight), id(m0.pi.weight)]
    torch.manual_seed(0)
    m = t.update(x, SimpleNamespace(update=1))
    ctl = t.state["share_ctl"]
    assert ctl["n"] == 1 and m["vf_coef"] == ctl["vf"] != 0.5 and m["ent_coef"] == ctl["ent"]
    assert math.isclose(m["share_vf_ratio"], 0.5 * m["share_vl"] / m["share_pg"])
    m2 = t.update(x, SimpleNamespace(update=2))
    assert math.isnan(m2["share_pg"]) and ctl["n"] == 1
    t.update(x, SimpleNamespace(update=5))
    assert ctl["n"] == 2
    saved = copy.deepcopy(t.state_dict())
    t2 = PPO(t0.cfg, net, torch.device("cpu"), opt=t0.opt)
    t2.load_state_dict(saved)
    assert t2.state["share_ctl"] == ctl

def test_off_by_default_leaves_the_state_and_metrics_as_before():
    t = trainer(Tiny(), 8)
    assert set(t.state) == {"kl_ctl", "ent_ctl"} and not t.share


def test_share_start_warmup_then_step_limited():
    """Before share_start only the EMAs move; the first active measurement is step-limited, not a jump."""
    from types import SimpleNamespace
    from antezero_agent.algorithms.schedules import update_share_controller
    cfg = SimpleNamespace(share_ema=0.1, share_vf_target=0.5, share_ent_target=0.018, share_max_step=0.05,
                          share_vf_min=0.005, share_vf_max=2.0, ent_coef_min=1e-4, ent_coef_max=0.05, share_start=100)
    ctl = {"vf": 0.05, "ent": 0.01, "ema_pg": None, "ema_ent": None, "ema_vl": None, "n": 0}
    for _ in range(5):
        update_share_controller(cfg, ctl, 1.0, 5.0, 20.0, active=False)
    assert ctl["vf"] == 0.05 and ctl["ent"] == 0.01 and ctl["n"] == 5 and ctl["ema_pg"] == 0.0
    update_share_controller(cfg, ctl, 1.0, 5.0, 20.0, active=True)   # wants vf 0.025, ent 0.0036
    assert abs(ctl["vf"] - 0.05 * 0.95) < 1e-12 and abs(ctl["ent"] - 0.01 * 0.95) < 1e-12


def test_share_ent_ctl_off_keeps_ent_coef():
    from types import SimpleNamespace
    from antezero_agent.algorithms.schedules import update_share_controller
    cfg = SimpleNamespace(share_ema=0.1, share_vf_target=0.5, share_ent_target=0.018, share_max_step=0.05,
                          share_vf_min=0.005, share_vf_max=2.0, ent_coef_min=1e-4, ent_coef_max=0.05, share_start=0,
                          share_ent_ctl=False)
    ctl = {"vf": 0.5, "ent": 0.01, "ema_pg": None, "ema_ent": None, "ema_vl": None, "n": 0}
    for _ in range(3):
        update_share_controller(cfg, ctl, 1.0, 5.0, 20.0)
    assert ctl["ent"] == 0.01 and abs(ctl["vf"] - 0.025) < 1e-12
