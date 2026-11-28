"""Entropy controller: from ent_start on, ent_coef moves (in log space) to hold the entropy EMA at ent_target."""

import copy
import math
from types import SimpleNamespace

import torch

from antezero_agent.rl.algorithms.schedules import update_ent_controller
from test_ppo_oom import OBS, Tiny, trainer


def cfg(**k):
    base = dict(ent_coef=0.01, ent_target=0.75, ent_start=1000, ent_gain=0.02, ent_ema=0.1,
                ent_coef_min=1e-4, ent_coef_max=0.05)
    return SimpleNamespace(**{**base, **k})


def fresh(c):
    return {"coef": c.ent_coef, "ema": None}


def test_off_without_a_target_and_before_ent_start():
    c = cfg(ent_target=0.0)
    ctl = fresh(c)
    assert update_ent_controller(c, 5000, 1.2, ctl) == 0.01 and ctl["ema"] is None
    c = cfg()
    ctl = fresh(c)
    for u in range(1, 1000):
        assert update_ent_controller(c, u, 1.2, ctl) == 0.01
    assert math.isclose(ctl["ema"], 1.2)  # the EMA is warm when the controller starts


def test_entropy_above_target_lowers_the_coefficient_and_below_raises_it():
    c = cfg()
    hi, lo = fresh(c), fresh(c)
    for u in range(1000, 1100):
        update_ent_controller(c, u, 0.9, hi)
        update_ent_controller(c, u, 0.6, lo)
    assert hi["coef"] < 0.01 < lo["coef"]
    # one step at the 0.9 EMA: log-coef falls by gain * (0.75 - 0.9) / 0.75 = 0.004
    ctl = {"coef": 0.01, "ema": 0.9}
    update_ent_controller(c, 2000, 0.9, ctl)
    assert math.isclose(ctl["coef"], 0.01 * math.exp(-0.004))
    # on target nothing moves
    ctl = {"coef": 0.01, "ema": 0.75}
    update_ent_controller(c, 2000, 0.75, ctl)
    assert math.isclose(ctl["coef"], 0.01)


def test_the_coefficient_stays_within_its_bounds_and_nan_is_ignored():
    c = cfg()
    ctl = fresh(c)
    for u in range(1000, 20000):
        update_ent_controller(c, u, 3.0, ctl)
    assert ctl["coef"] == c.ent_coef_min
    for u in range(1000, 40000):
        update_ent_controller(c, u, 0.01, ctl)
    assert ctl["coef"] == c.ent_coef_max
    before = dict(ctl)
    update_ent_controller(c, 50000, float("nan"), ctl)
    assert ctl == before


def test_the_ppo_loss_uses_the_controller_coefficient():
    x = torch.randn(4, OBS, generator=torch.Generator().manual_seed(2))
    base = Tiny()
    a, b = copy.deepcopy(base), copy.deepcopy(base)
    ta, tb = trainer(a, 16), trainer(b, 16)
    tb.state["ent_ctl"]["coef"] = 0.5
    for t in (ta, tb):
        t.cfg.target_kl, t.cfg.ent_target = 0.0, 0.0
        t.lr = 0.1
    torch.manual_seed(0)
    ma = ta.update(x, SimpleNamespace(update=1))
    torch.manual_seed(0)
    mb = tb.update(x, SimpleNamespace(update=1))
    assert (ma["ent_coef"], mb["ent_coef"]) == (0.01, 0.5)
    assert not torch.allclose(a.pi.weight, b.pi.weight)  # the entropy term's weight changed the update
