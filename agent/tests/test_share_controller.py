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


def _old_controller(cfg, ctl, n_pg, n_ent, n_vl):
    """The controller before share_vf_ema / share_ent_ema (shared EMAs of the log norms only)."""
    import numpy as np
    logs = {"ema_pg": math.log(n_pg), "ema_ent": math.log(n_ent), "ema_vl": math.log(n_vl)}
    first = ctl["n"] == 0
    for k, v in logs.items():
        ctl[k] = v if first else (1 - cfg.share_ema) * ctl[k] + cfg.share_ema * v
    want_vf = cfg.share_vf_target * math.exp(ctl["ema_pg"] - ctl["ema_vl"])
    want_ent = cfg.share_ent_target * math.exp(ctl["ema_pg"] - ctl["ema_ent"])
    if not first:
        lo, hi = 1 - cfg.share_max_step, 1 + cfg.share_max_step
        want_vf = ctl["vf"] * float(np.clip(want_vf / ctl["vf"], lo, hi))
        want_ent = ctl["ent"] * float(np.clip(want_ent / ctl["ent"], lo, hi))
    ctl["vf"] = float(np.clip(want_vf, cfg.share_vf_min, cfg.share_vf_max))
    ctl["ent"] = float(np.clip(want_ent, cfg.ent_coef_min, cfg.ent_coef_max))
    ctl["n"] += 1


def _norms(n, seed=0):
    g = torch.Generator().manual_seed(seed)
    return (torch.exp(torch.randn(n, 3, generator=g) * 0.5) * torch.tensor([1.7, 7.0, 19.0])).double().tolist()


def test_zero_ratio_emas_are_bit_identical_to_the_shared_emas():
    c = SimpleNamespace(**SHARE, share_vf_ema=0.0, share_ent_ema=0.0)
    new, old = ctl0(), ctl0()
    for n_pg, n_ent, n_vl in _norms(300):
        update_share_controller(c, new, n_pg, n_ent, n_vl)
        _old_controller(c, old, n_pg, n_ent, n_vl)
        assert (new["vf"], new["ent"]) == (old["vf"], old["ent"])


def test_slow_ratio_emas_move_the_coefficients_less():
    fast = SimpleNamespace(**{**SHARE, "share_max_step": 0.5})
    slow = SimpleNamespace(**{**SHARE, "share_max_step": 0.5}, share_vf_ema=0.01, share_ent_ema=0.01)
    cf, cs = ctl0(), ctl0()
    vf_f, vf_s, ent_f, ent_s = [], [], [], []
    for n_pg, n_ent, n_vl in _norms(400, seed=1):
        update_share_controller(fast, cf, n_pg, n_ent, n_vl)
        update_share_controller(slow, cs, n_pg, n_ent, n_vl)
        vf_f.append(math.log(cf["vf"])); vf_s.append(math.log(cs["vf"]))
        ent_f.append(math.log(cf["ent"])); ent_s.append(math.log(cs["ent"]))
    sd = lambda v: float(torch.tensor(v[100:]).std())
    assert sd(vf_s) < 0.5 * sd(vf_f) and sd(ent_s) < 0.5 * sd(ent_f)
    # the shared EMAs (logged) are unchanged by the ratio EMAs
    assert cs["ema_pg"] == cf["ema_pg"] and cs["ema_vl"] == cf["ema_vl"]


def test_share_start_holds_the_start_values_with_slow_emas():
    c = SimpleNamespace(**{**SHARE, "share_start": 500}, share_vf_ema=0.01, share_ent_ema=0.01)
    ctl = {"vf": 0.05, "ent": 0.01, "ema_pg": None, "ema_ent": None, "ema_vl": None, "n": 0}
    for n_pg, n_ent, n_vl in _norms(125, seed=2):
        update_share_controller(c, ctl, n_pg, n_ent, 100 * n_vl, active=False)
        assert (ctl["vf"], ctl["ent"]) == (0.05, 0.01)
    update_share_controller(c, ctl, 1.7, 7.0, 1900.0, active=True)   # wants vf far below 0.05
    assert math.isclose(ctl["vf"], 0.05 * 0.95)
    assert 0.01 * 0.95 <= ctl["ent"] <= 0.01 * 1.05


def test_an_old_checkpoint_ctl_without_ratio_emas_continues():
    c = SimpleNamespace(**SHARE, share_vf_ema=0.01, share_ent_ema=0.01)
    ctl = ctl0()
    for n in _norms(10):
        _old_controller(c, ctl, *n)
    assert "ema_vf_r" not in ctl
    update_share_controller(c, ctl, 1.7, 7.0, 19.0)
    assert math.isfinite(ctl["ema_vf_r"]) and math.isfinite(ctl["ema_ent_r"]) and ctl["n"] == 11


def test_slow_ratio_ema_starts_as_a_running_mean():
    """A fresh value head's first measurement is an outlier: it must not keep ~(1 - w)^k of the weight."""
    c = SimpleNamespace(**{**SHARE, "share_start": 500}, share_vf_ema=0.01, share_ent_ema=0.01)
    ctl = ctl0()
    update_share_controller(c, ctl, 1.0, 5.0, 1e-3, active=False)   # outlier: log(n_pg / n_vl) = 6.9
    for _ in range(124):
        update_share_controller(c, ctl, 1.0, 5.0, 10.0, active=False)   # log(n_pg / n_vl) = -2.3
    excess = (ctl["ema_vf_r"] - math.log(0.1)) / (math.log(1e3) - math.log(0.1))   # the outlier's weight
    assert 0 < excess <= 0.01   # (an EMA seeded with it: 0.99^124 = 0.29)
    assert abs(ctl["ema_ent_r"] - math.log(0.2)) < 1e-9
