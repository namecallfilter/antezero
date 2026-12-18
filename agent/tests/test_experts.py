"""Tests for specialist / expert training config, kwargs separation, and sim wiring."""

import dataclasses
import pytest

from antezero_agent.config import Config
from antezero_agent.env import BalatroEnv, env_kwargs, expert_kwargs


def test_expert_kwargs_excluded_from_env_kwargs():
    cfg = Config(
        ban_jokers="j_supernova,j_hanging_chad",
        ban_jokers_frac=0.8,
        deck_target="low_ranks",
        reward_deck_target=2.0,
    )
    cfgd = dataclasses.asdict(cfg)
    ek = env_kwargs(cfgd)
    assert "ban_jokers" not in ek
    assert "ban_jokers_frac" not in ek
    assert "deck_target" not in ek
    assert "reward_deck_target" not in ek

    xk = expert_kwargs(cfgd)
    assert xk == {
        "ban_jokers": "j_supernova,j_hanging_chad",
        "ban_jokers_frac": 0.8,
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


def test_generated_expert_yamls_pass_config_check():
    from pathlib import Path
    from antezero_agent.config import parse

    experts_dir = Path(__file__).resolve().parents[1] / "configs" / "experts"
    yamls = sorted(experts_dir.glob("*.yaml"))
    assert len(yamls) >= 7
    for path in yamls:
        cfg = parse([str(path), "embed_from=", "start_frac=0.0"])
        assert cfg.ban_jokers
        assert cfg.deck_target != "none"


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
