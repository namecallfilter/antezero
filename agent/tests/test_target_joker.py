"""Tests for the target-joker curriculum across PyO3, env, config, logging, replays, and per-joker eval."""
import csv
import math
from pathlib import Path

import antezero_sim as az
import numpy as np
import pytest
import torch

from antezero_agent.config import Config, as_dict, parse
from antezero_agent.env import (
    DEFAULT_TARGET_JOKERS,
    IDS,
    JOKER_KEYS,
    BalatroEnv,
    BalatroVecEnv,
    env_kwargs,
    target_kwargs,
)
from antezero_agent.eval_jokers import eval_joker, main as eval_main
from antezero_agent.logging.games import GameRecords, GameStats, TargetReplays
from antezero_agent.models import build


def test_obs_layout_contract():
    groups, obs_size = az.balatro_obs_layout()
    assert obs_size == 8283
    assert groups[-1] == ("target", 8282, 1, 1)
    assert groups[-2][0] == "round_ctx"
    assert len(DEFAULT_TARGET_JOKERS) == 145
    assert set(DEFAULT_TARGET_JOKERS).isdisjoint({"j_caino", "j_triboulet", "j_yorick", "j_chicot", "j_perkeo"})


def test_env_target_obs_and_info_keys():
    env0 = BalatroEnv(target_frac=0.0)
    env1 = BalatroEnv(target_frac=1.0, target_jokers="j_baron")
    obs0, _ = env0.reset(seed=7)
    obs1, _ = env1.reset(seed=7)

    assert obs0["target"].shape == (1,)
    assert obs0["target"][0] == 0.0
    assert obs1["target"][0] == float(IDS["center"]["j_baron"] + 1)
    # Every prior obs column is bitwise identical
    assert np.array_equal(env0.obs_buffer[:-1], env1.obs_buffer[:-1])

    # Step both with SelectBlind (action 2) and inspect per-episode info keys
    _, _, _, _, info0 = env0.step(2)
    _, _, _, _, info1 = env1.step(2)
    assert info0["targeted"] is False
    assert info0["target_key"] is None
    assert info0["taken"] is False
    assert info0["sold"] is False
    assert info0["held_at_end"] is False

    assert info1["targeted"] is True
    assert info1["target_key"] == "j_baron"
    assert info1["taken"] is False
    assert info1["sold"] is False
    assert info1["held_at_end"] is False

    with pytest.raises(ValueError):
        BalatroEnv(target_frac=1.5)
    with pytest.raises(ValueError):
        BalatroEnv(target_jokers="j_does_not_exist")


def test_vec_env_target_and_eval_default():
    cfg = parse(["target_frac=0.5", "target_jokers=j_joker,j_baron", "target_sold_penalty=1.5",
                 "target_replays_per_joker=2", "target_replays_from=0.95", "embed_from=", "start_frac=0"])
    cfgd = as_dict(cfg)
    # Natural-seed eval kwargs must NOT enable targeting
    assert "target_frac" not in env_kwargs(cfgd)
    assert target_kwargs(cfgd) == {
        "target_frac": 0.5,
        "target_jokers": "j_joker,j_baron",
        "target_sold_penalty": 1.5,
    }

    vec = BalatroVecEnv(16, threads=4, target_frac=1.0, target_jokers="j_joker,j_baron")
    obs, _ = vec.reset(seeds=np.arange(16, dtype=np.uint64))
    allowed = {float(IDS["center"]["j_joker"] + 1), float(IDS["center"]["j_baron"] + 1)}
    assert set(obs["target"][:, 0].tolist()).issubset(allowed)
    _, _, _, _, infos = vec.step(np.full(16, 2, dtype=np.int32))
    assert (infos["target"] >= 0).all()
    vec.close()


def test_config_validation():
    with pytest.raises(SystemExit):
        parse(["target_frac=1.2", "embed_from=", "start_frac=0"])
    with pytest.raises(SystemExit):
        parse(["target_jokers=j_nonexistent", "embed_from=", "start_frac=0"])
    with pytest.raises(SystemExit):
        parse(["target_sold_penalty=-1", "embed_from=", "start_frac=0"])
    with pytest.raises(SystemExit):
        parse(["target_replays_per_joker=-1", "embed_from=", "start_frac=0"])
    with pytest.raises(SystemExit):
        parse(["target_replays_from=1.5", "embed_from=", "start_frac=0"])


def test_game_stats_targeted_vs_untargeted():
    gs = GameStats(2)

    def mk(won, ante, target, taken, sold, held):
        return {
            "won": np.array([won, 0], dtype=np.uint8),
            "ante": np.array([ante, 1], dtype=np.int32),
            "score": np.array([1000.0, 0.0], dtype=np.float64),
            "steps": np.array([50, 50], dtype=np.int32),
            "target": np.array([target, -1], dtype=np.int32),
            "target_taken": np.array([taken, 0], dtype=np.uint8),
            "target_sold": np.array([sold, 0], dtype=np.uint8),
            "target_held": np.array([held, 0], dtype=np.uint8),
        }

    # Two targeted fresh episodes: 1 taken+won+held, 1 taken+sold+lost; plus 1 not taken+lost
    gs.game_over(0, mk(1, 8, 0, 1, 0, 1), None, 16)
    gs.game_over(0, mk(0, 4, 0, 1, 1, 0), None, 16)
    gs.game_over(0, mk(0, 2, 0, 0, 0, 0), None, 16)
    # One untargeted fresh episode: won ante 8
    gs.game_over(0, mk(1, 8, -1, 0, 0, 0), None, 16)

    row = gs.row()
    assert math.isclose(row["target_take_rate"], 2 / 3)
    assert math.isclose(row["target_sell_rate"], 1 / 2)
    assert math.isclose(row["target_held_rate"], 1 / 2)
    assert math.isclose(row["target_win"], 1 / 3)
    assert math.isclose(row["target_ante"], (8 + 4 + 2) / 3)
    assert math.isclose(row["untargeted_win"], 1.0)
    assert math.isclose(row["untargeted_ante"], 8.0)

    wb = gs.target_wandb()
    assert math.isclose(wb["target/take_rate"], 2 / 3)
    assert math.isclose(wb["target/sell_rate"], 1 / 2)
    assert math.isclose(wb["target/untargeted_win"], 1.0)


def test_target_replays_collection(tmp_path):
    cfg = parse([
        "target_frac=1.0", "target_jokers=j_joker", "target_replays_per_joker=2",
        "target_replays_from=0.5", "total_steps=100", "max_steps=50",
        "embed_from=", "start_frac=0",
    ])
    cfgd = as_dict(cfg)
    tr = TargetReplays(tmp_path, cfgd, resume=False)

    vec = BalatroVecEnv(1, threads=1, seed_start=11, target_frac=1.0, target_jokers="j_joker")
    vec.reset()
    rec = GameRecords(vec, 50)
    a = np.array([2], dtype=np.int32)
    pk = np.full((1, 5), -1, dtype=np.int32)
    rec.step(a, pk)
    vec.step(a, pk)

    # Below threshold (steps=40 < 50): must not save
    assert not tr.maybe_save(0, ("b_red", 1), "j_joker", rec, steps=40)
    # At threshold: saves up to quota=2
    assert tr.maybe_save(0, ("b_red", 1), "j_joker", rec, steps=50)
    assert tr.maybe_save(0, ("b_red", 1), "j_joker", rec, steps=60)
    assert not tr.maybe_save(0, ("b_red", 1), "j_joker", rec, steps=70)

    files = sorted((tmp_path / "target_replays" / "j_joker").glob("*.bal"))
    assert len(files) == 2
    assert "# target j_joker" in files[0].read_text()

    # Resume picks up existing count and stays at quota
    tr2 = TargetReplays(tmp_path, cfgd, resume=True)
    assert tr2.counts["j_joker"] == 2
    assert not tr2.maybe_save(0, ("b_red", 1), "j_joker", rec, steps=80)
    vec.close()


def test_eval_jokers_script_smoke(tmp_path):
    groups, _ = az.balatro_obs_layout()
    cfg = Config(d_model=32, layers=1, heads=2, embed_from="", compile=False)
    dev = torch.device("cpu")
    net = build(cfg, groups, dev)
    ckpt = tmp_path / "model.pt"
    torch.save({"model": net.model.state_dict(), "config": {"d_model": 32, "layers": 1, "heads": 2}}, ckpt)

    out_csv = tmp_path / "joker_eval.csv"
    eval_main([
        str(ckpt), "--out", str(out_csv), "--jokers", "j_joker,j_baron",
        "--games", "2", "--seed-start", "0", "--max-steps", "40", "--threads", "2", "--device", "cpu",
    ])
    rows = list(csv.DictReader(open(out_csv)))
    assert [r["joker"] for r in rows] == ["j_joker", "j_baron"]
    assert list(rows[0].keys()) == ["joker", "games", "take_rate", "win_rate", "mean_ante"]
    for r in rows:
        assert int(r["games"]) == 2
        assert 0.0 <= float(r["take_rate"]) <= 1.0
        assert 0.0 <= float(r["win_rate"]) <= 1.0
        assert float(r["mean_ante"]) >= 1.0
