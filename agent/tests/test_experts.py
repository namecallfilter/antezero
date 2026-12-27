"""Tests for specialist / expert training config, kwargs separation, and sim wiring."""

import dataclasses
import pytest

from antezero_agent.config import Config
from antezero_agent.env import BalatroEnv, env_kwargs, expert_kwargs


def test_expert_kwargs_excluded_from_env_kwargs():
    cfg = Config(
        ban_jokers="j_supernova,j_green_joker",
        ban_jokers_frac=0.8,
        ban_jokers_keep_prob=0.2,
        ban_jokers_perishable_prob=0.85,
        boost_jokers="j_baron,j_mime",
        boost_jokers_mult=2.0,
        boost_jokers_perishable_prob=0.15,
        other_jokers_perishable_mult=1.5,
        deck_target="low_ranks",
        reward_deck_target=2.0,
    )
    cfgd = dataclasses.asdict(cfg)
    ek = env_kwargs(cfgd)
    for k in ("ban_jokers", "ban_jokers_frac", "ban_jokers_keep_prob", "boost_jokers", "deck_target"):
        assert k not in ek

    xk = expert_kwargs(cfgd)
    assert xk == {
        "ban_jokers": "j_supernova,j_green_joker",
        "ban_jokers_frac": 0.8,
        "ban_jokers_keep_prob": 0.2,
        "ban_jokers_perishable_prob": 0.85,
        "boost_jokers": "j_baron,j_mime",
        "boost_jokers_mult": 2.0,
        "boost_jokers_perishable_prob": 0.15,
        "other_jokers_perishable_mult": 1.5,
        "deck_target": "low_ranks",
        "reward_deck_target": 2.0,
    }


def test_expert_kwargs_empty_when_off():
    cfgd = dataclasses.asdict(Config())
    assert expert_kwargs(cfgd) == {}


def test_config_validation_rejects_bad_expert_options():
    with pytest.raises(SystemExit, match="ban_jokers"):
        Config(ban_jokers="j_not_a_real_joker", embed_from="", start_frac=0.0).check()
    with pytest.raises(SystemExit, match="ban_jokers_frac"):
        Config(ban_jokers_frac=1.5, embed_from="", start_frac=0.0).check()
    with pytest.raises(SystemExit, match="deck_target"):
        Config(deck_target="bogus", embed_from="", start_frac=0.0).check()
    with pytest.raises(SystemExit, match="reward_deck_target"):
        Config(reward_deck_target=-1.0, embed_from="", start_frac=0.0).check()


def test_overlapping_anneal_and_expert_schedule():
    cfg = Config(
        anneal=True,
        anneal_start=0,
        anneal_end=4000,
        target_frac=0.60,
        target_frac_end=0.15,
        ban_jokers="j_supernova",
        ban_jokers_frac=1.0,
        ban_jokers_frac_end=0.80,
        ban_jokers_keep_prob=0.2,
        ban_jokers_perishable_prob=0.85,
        boost_jokers="j_baron",
        boost_jokers_mult=2.0,
        boost_jokers_perishable_prob=0.15,
        other_jokers_perishable_mult=1.5,
        expert_anneal_start=2000,
        expert_anneal_end=10000,
        expert_anneal_shape="linear",
    )
    # At u2000: stake anneal is halfway (0.5), expert shares are still at start.
    assert cfg.alpha_at(2000) == pytest.approx(0.5)
    assert cfg.expert_schedule_at(2000)[:2] == pytest.approx((1.0, 0.60))
    # At u4000: stake anneal is done (1.0), expert anneal is 25% along.
    assert cfg.alpha_at(4000) == pytest.approx(1.0)
    assert cfg.expert_schedule_at(4000)[:2] == pytest.approx((0.95, 0.4875))
    # At u20000: holds >=80% tilted games (<=20% vanilla) and 15% pack gift, with sharp per-game tilt.
    s = cfg.expert_schedule_at(20000)
    assert s[0] == pytest.approx(0.80)   # ban_jokers_frac
    assert s[1] == pytest.approx(0.15)   # target_frac
    assert s[2] == pytest.approx(0.20)   # ban_keep_prob unchanged (sharp)
    assert s[4] == pytest.approx(2.00)   # boost_mult unchanged (sharp)

    # End-to-end setter on BalatroEnv.
    env = BalatroEnv(
        deck="b_red",
        stake=8,
        ban_jokers="j_supernova",
        ban_jokers_keep_prob=0.2,
        boost_jokers="j_baron",
        boost_jokers_mult=2.0,
    )
    env.set_expert_schedule(s)
    obs, _ = env.reset(seed=7)
    assert "hand" in obs


def test_generated_expert_yamls_pass_config_check():
    from pathlib import Path
    from antezero_agent.config import parse

    experts_dir = Path(__file__).resolve().parents[1] / "configs" / "experts"
    yamls = sorted(experts_dir.glob("*.yaml"))
    assert len(yamls) == 9
    for path in yamls:
        cfg = parse([str(path), "embed_from=", "start_frac=0.0"])
        assert cfg.ban_jokers
    # Verify low_ranks has zero face-card leaks and weird_scaling has extra bans.
    lr = parse([str(experts_dir / "low_ranks.yaml"), "embed_from=", "start_frac=0.0"])
    lr_boost = set(lr.boost_jokers.split(","))
    assert not (lr_boost & {"j_photograph", "j_sock_and_buskin", "j_baron", "j_shoot_the_moon"})
    ws = parse([str(experts_dir / "weird_scaling.yaml"), "embed_from=", "start_frac=0.0"])
    assert ws.boost_jokers_mult == pytest.approx(3.0)
    assert "j_constellation" in ws.ban_jokers.split(",")


def test_unweighted_stats_filter_to_eval_combos_only():
    from collections import deque
    from antezero_agent.logging import _combo_mean

    # Simulate combos.recent with stale White-stake (100% win) and live Gold-stake (20% win).
    recent_map = {
        ("b_red", 1): deque([(1, 9)] * 10),
        ("b_blue", 1): deque([(1, 9)] * 10),
        ("b_red", 8): deque([(1, 9), (0, 4), (0, 5), (0, 3), (0, 4)]),
        ("b_blue", 8): deque([(1, 9), (0, 5), (0, 5), (0, 4), (0, 2)]),
    }
    eval_set = {("b_red", 8), ("b_blue", 8)}
    filtered = [q for c, q in recent_map.items() if q and c in eval_set]
    assert _combo_mean(filtered, 0) == pytest.approx(0.20)
    assert _combo_mean(filtered, 1) == pytest.approx(5.0)


def test_expert_joker_wandb_metrics():
    from antezero_agent.logging.run_logger import expert_joker_wandb
    from antezero_agent.logging.trackers import JOKER_COLUMNS

    idx = {c: k for k, c in enumerate(JOKER_COLUMNS)}
    def row(**kw):
        r = [0] * len(JOKER_COLUMNS)
        for k, v in kw.items():
            r[idx[k]] = v
        return r

    js = {
        "wee": row(runs=40, wins=15, losses=5, antes_held=100, antes_trig=80),
        "hack": row(runs=30, wins=10, losses=10, antes_held=60, antes_trig=30),
        "supernova": row(runs=5, wins=1, losses=4, antes_held=10, antes_trig=9),
    }
    cfg = {
        "target_jokers": "j_wee,j_hack",
        "boost_jokers": "j_wee,j_hack",
        "ban_jokers": "j_supernova",
    }
    m = expert_joker_wandb(js, cfg, n_g=100)
    assert m["expert/target_trig_rate"] == pytest.approx(110 / 160)
    assert m["expert/target_trig_per_game"] == pytest.approx(1.10)
    assert m["expert/target_win_rate"] == pytest.approx(25 / 40)
    assert m["expert/ban_trig_per_game"] == pytest.approx(0.09)
    assert m["expert_joker/wee_trig_rate"] == pytest.approx(0.80)
    assert m["expert_joker/hack_trig_rate"] == pytest.approx(0.50)


def test_balatro_env_accepts_expert_options():
    env = BalatroEnv(
        deck="b_abandoned",
        stake=8,
        ban_jokers="j_supernova,j_hanging_chad,j_blue_joker",
        ban_jokers_frac=1.0,
        deck_target="low_ranks",
        reward_deck_target=2.0,
    )
    obs, _ = env.reset(seed=42)
    assert "hand" in obs

    with pytest.raises(ValueError, match="ban_jokers"):
        BalatroEnv(ban_jokers="j_does_not_exist")
    with pytest.raises(ValueError, match="deck_target"):
        BalatroEnv(deck_target="nope")
