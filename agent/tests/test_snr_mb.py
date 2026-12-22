"""Unit tests for SNR-triggered minibatch doubling and BestGames Ante-9 / vanilla fixes."""
import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

from antezero_agent.algorithms.schedules import (
    estimate_snr_from_moments,
    new_snr_mb_ctl,
    update_snr_mb_controller,
)
from antezero_agent.config import Config, as_dict
from antezero_agent.logging.games import BestGames


def _cfg(**kw):
    base = dict(
        minibatch_size=4096,
        microbatch_size=2048,
        num_envs=1024,
        num_steps=64,
        snr_mb_thresh=0.20,
        snr_mb_window=20,
        snr_mb_start=3000,
        snr_mb_max=16384,
    )
    base.update(kw)
    return SimpleNamespace(**base)


def _moments(g_true2, b_crit, b1, b2):
    sigma2 = g_true2 * b_crit
    return g_true2 + sigma2 / b1, g_true2 + sigma2 / b2


def test_estimate_snr_exact():
    m1, m2 = _moments(g_true2=2.0, b_crit=16384.0, b1=2048, b2=4096)
    sig, bcrit = estimate_snr_from_moments(m1, m2, 2048, 4096)
    assert math.isclose(sig, 4096 / (4096 + 16384), rel_tol=1e-9)
    assert math.isclose(bcrit, 16384.0, rel_tol=1e-9)

    sig0, bc0 = estimate_snr_from_moments(5.0, 5.5, 2048, 4096)
    assert sig0 == 1.0 and bc0 == 0.0

    sig_inf, bc_inf = estimate_snr_from_moments(10.0, 4.0, 2048, 4096)
    assert sig_inf == 0.0 and math.isinf(bc_inf)

    s_nan, b_nan = estimate_snr_from_moments(5.0, 5.0, 2048, 2048)
    assert math.isnan(s_nan) and math.isnan(b_nan)


def test_snr_mb_controller_gate_consistency_cooldown_and_cap():
    cfg = _cfg(snr_mb_window=20, snr_mb_start=3000, snr_mb_max=8192)
    ctl = new_snr_mb_ctl(cfg)
    batch_rows = 65536

    # Low SNR before snr_mb_start must NOT jump
    m1_low, m2_low = _moments(1.0, 25000.0, 2048, 4096)  # sig@4k = 0.141 < 0.20
    for k in range(25):
        mb, jumped, _, _ = update_snr_mb_controller(cfg, 2000 + k * 10, m1_low, m2_low, 2048, 4096, ctl, batch_rows)
        assert not jumped and mb == 4096

    # Recent half high SNR prevents jump even if full window mean is < 0.20
    ctl2 = new_snr_mb_ctl(cfg)
    m1_vlow, m2_vlow = _moments(0.1, 100000.0, 2048, 4096)
    m1_hi, m2_hi = _moments(10.0, 4096.0, 2048, 4096)  # sig@4k = 0.50
    for k in range(10):
        update_snr_mb_controller(cfg, 3000 + k * 10, m1_vlow, m2_vlow, 2048, 4096, ctl2, batch_rows)
    for k in range(10):
        mb, jumped, _, _ = update_snr_mb_controller(cfg, 3100 + k * 10, m1_hi, m2_hi, 2048, 4096, ctl2, batch_rows)
        assert not jumped and mb == 4096

    # Consistent low SNR at u >= 3000 triggers jump 4096 -> 8192 and resets window
    mb, jumped, sig, bcrit = update_snr_mb_controller(cfg, 3000, m1_low, m2_low, 2048, 4096, ctl, batch_rows)
    assert jumped and mb == 8192 and sig < 0.20 and math.isclose(bcrit, 25000.0, rel_tol=1e-6)
    assert ctl["m1"] == [] and ctl["m2"] == [] and len(ctl["jumps"]) == 1

    # Cap at snr_mb_max=8192 prevents further jump even under low SNR
    m1_low8, m2_low8 = _moments(1.0, 50000.0, 2048, 8192)
    for k in range(25):
        mb, jumped, _, _ = update_snr_mb_controller(cfg, 3100 + k * 10, m1_low8, m2_low8, 2048, 8192, ctl, batch_rows)
        assert not jumped and mb == 8192


def test_snr_mb_b1_change_resets_buffer():
    cfg = _cfg(snr_mb_window=20, snr_mb_start=100, snr_mb_max=8192)
    ctl = new_snr_mb_ctl(cfg)
    m1, m2 = _moments(1.0, 25000.0, 2048, 4096)
    for k in range(15):
        update_snr_mb_controller(cfg, 100 + k * 10, m1, m2, 2048, 4096, ctl, 65536)
    assert len(ctl["m1"]) == 15
    m1b, m2b = _moments(1.0, 25000.0, 1024, 4096)
    mb, jumped, _, _ = update_snr_mb_controller(cfg, 300, m1b, m2b, 1024, 4096, ctl, 65536)
    assert not jumped and mb == 4096 and len(ctl["m1"]) == 1 and ctl["b1"] == 1024


def test_config_snr_mb_validation():
    c = Config(embed_from="", start_frac=0.0)
    assert c.snr_mb_thresh == 0.0
    c.snr_mb_thresh = 0.20
    c.snr_mb_max = 8192
    c.check()

    with pytest.raises(SystemExit, match="snr_mb_thresh"):
        Config(snr_mb_thresh=1.0, embed_from="", start_frac=0.0).check()


def test_best_games_saves_ante9_forced_stop(tmp_path, monkeypatch):
    class _FakeEnv:
        def __init__(self, **kw):
            pass

        def reset(self, seed=0):
            pass

        def step(self, act):
            return None, 0.0, False, False, {"won": False, "ante": 9}

        def script(self):
            return "SEED=42\n"

        def close(self):
            pass

    monkeypatch.setattr("antezero_agent.logging.games.BalatroEnv", _FakeEnv)
    cfgd = as_dict(Config(embed_from="", start_frac=0.0))
    bg = BestGames(tmp_path, cfgd, resume=False)
    rec = SimpleNamespace(
        seed=np.array([42]),
        len=np.array([1]),
        acts=np.array([[0]]),
        picks=np.array([[[-1]]]),
    )
    bg.won(0, ("b_red", 8), 12345.0, rec, update=2100)
    assert "b_red" in bg.best and bg.best["b_red"]["stake"] == 8
    assert (tmp_path / "best" / "b_red.bal").read_text() == "SEED=42\n"
    assert json.loads((tmp_path / "best.json").read_text())["b_red"]["seed"] == 42
