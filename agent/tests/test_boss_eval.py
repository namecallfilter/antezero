"""The final-boss eval (evaluation.BossForks, eval_boss) and the hidden final boss (hide_final_boss): the main eval
is unchanged by it, the copies replay the game against its own boss, the summary's numbers, eval_boss.csv, and the
hidden boss in the env's observation and mask."""
import csv
import math
from pathlib import Path

import numpy as np
import pytest
import torch
from test_rl_train import TINY

from antezero_agent import models
from antezero_agent.config import as_dict, parse
from antezero_agent.curriculum.start_points import load_pool
from antezero_agent.env import ACTIONS, FINAL_BOSSES, SHOWDOWN_BOSSES, BalatroVecEnv, env_kwargs
from antezero_agent.evaluation import GreedyEval, boss_summary
from antezero_agent.train import main

CPU = torch.device("cpu")
POOL = Path(__file__).resolve().parents[1] / "pools" / "human_wrg_v1"
UNKNOWN_BOSS = 31   # the boss id columns' value for a hidden final boss


@pytest.fixture(scope="module")
def ante8():
    """The pool's ante-8 shop points (before the big blind or the boss): games that reach the boss blind select."""
    pool, pts = load_pool(POOL, ante_min=8, ante_max=8, verbose=False)
    pts = [p for p in pts if p["tags"]["state"] == "SHOP"]
    assert len(pts) >= 8
    return pool, pts


def evaluate(ante8, boss, games=16):
    cfg = parse([*TINY, "embed_from=", f"eval_games={games}", "num_envs=8", f"eval_boss={int(boss)}"])
    ev = GreedyEval(cfg, CPU, boss=boss)
    torch.manual_seed(0)
    net = models.build(cfg, ev.env.groups, CPU)
    pool, pts = ante8
    for i in range(ev.env.n):
        ev.env.set_start(i, pool, pts[i]["sid"], reseed=False)
    return ev.run(net, [("b_red", 8)], False)


def test_the_final_boss_eval_leaves_the_eval_as_it_is(ante8):
    off, on = evaluate(ante8, False), evaluate(ante8, True)
    drop = ("seconds", "boss", "boss_games", "per_game")   # (per_game: arrays, compared below)
    assert {k: v for k, v in off.items() if k not in drop} == {k: v for k, v in on.items() if k not in drop}
    assert off["per_game"].keys() == on["per_game"].keys()
    for k, v in off["per_game"].items():
        np.testing.assert_array_equal(v, on["per_game"][k])
    assert "boss" not in off


def test_each_game_that_reaches_the_boss_is_played_against_every_boss(ante8):
    res = evaluate(ante8, True)
    b, g = res["boss"], res["boss_games"]
    reached = g["first"] >= 0
    assert b["reached"] == reached.sum() > 0
    assert np.isfinite(g["clone_won"][reached]).all() and np.isnan(g["clone_won"][~reached]).all()
    assert (g["faced"][reached] >= 0).all(), "a game at the boss blind select plays a boss"
    assert b["same_boss_agree"] == 1.0, "a copy against the game's own boss ends as the game did"
    assert b["fork_illegal"] == 0 and b["fork_truncated"] == 0
    assert b["orig_win_reached"] == g["won"][reached].mean()
    assert b["build_score"] == pytest.approx(g["build_score"].mean())


def test_boss_summary():
    n = len(SHOWDOWN_BOSSES)
    won = np.array([True, False, True, False])
    first = np.array([0, 1, 4, -1])
    faced = np.array([0, 1, 2, -1])   # (game 2 rerolled its boss)
    cw = np.full((4, len(FINAL_BOSSES)), np.nan)
    cw[0] = [1, 1, 1, 1, 1, 0]
    cw[1] = [0, 0, 0, 0, 0, 0]
    cw[2] = [1, 0, 1, 0, 1, 1]
    s, score = boss_summary(won, first, faced, cw, 1 / n, 0.5)
    assert (s["games"], s["reached"], s["reach_rate"], s["win"]) == (4, 3, 0.75, 0.5)
    assert s["orig_win_reached"] == pytest.approx(2 / 3)
    assert s["acorn_win"] == pytest.approx(2 / 3) and s["bell_win"] == pytest.approx(1 / 3)
    assert s["mean_boss_win"] == pytest.approx(np.mean([2, 1, 2, 1, 2]) / 3)
    assert s["combo_win"] == pytest.approx(1 / 3)
    assert score.tolist() == pytest.approx([1.0, 0.0, 0.6 + 0.5, 0.0])
    assert s["build_score"] == pytest.approx(2.1 / 4) and s["build_score_reached"] == pytest.approx(2.1 / 3)
    assert (s["natural_acorn_games"], s["natural_acorn_wins"], s["natural_acorn_win"]) == (1, 1, 1.0)
    assert (s["natural_heart_games"], s["natural_heart_wins"]) == (1, 1)
    assert math.isnan(s["natural_leaf_win"])
    assert s["rerolled"] == 1 and s["same_boss_agree"] == 1.0


def test_no_game_reaches_the_boss():
    s, score = boss_summary(np.zeros(3, bool), np.full(3, -1), np.full(3, -1), np.full((3, 6), np.nan), 0.2, 0.5)
    assert s["reached"] == 0 and s["build_score"] == 0.0 and math.isnan(s["mean_boss_win"])
    assert score.tolist() == [0, 0, 0]


def test_eval_boss_logs_eval_boss_csv_and_leaves_training(tmp_path):
    args = [f"out_dir={tmp_path}", *TINY, "eval_every=1", "eval_games=2", f"total_steps={2 * 8 * 16}"]
    main([*args, "name=plain"])
    main([*args, "name=b", "eval_boss=1"])
    off, on = (torch.load(tmp_path / n / "ckpt.pt", weights_only=False) for n in ("plain", "b"))
    assert all(torch.equal(off["model"][k], on["model"][k]) for k in off["model"])
    def table(path):
        with open(path) as f:
            return list(csv.DictReader(f))

    rows = table(tmp_path / "b" / "eval_boss.csv")
    assert [r["update"] for r in rows] == ["1", "2"]
    assert {"reach_rate", "mean_boss_win", "combo_win", "build_score", "natural_vessel_win"} <= set(rows[0])
    assert table(tmp_path / "plain" / "eval.csv") == table(tmp_path / "b" / "eval.csv")
    assert not (tmp_path / "plain" / "eval_boss.csv").exists()


def test_a_hidden_final_boss_shows_as_unknown(ante8):
    pool, pts = ante8
    cfg = parse([*TINY, "embed_from=", "hide_final_boss=1"])
    kw = env_kwargs(as_dict(cfg))
    assert kw["hide_final_boss"] is True
    assert "hide_final_boss" not in env_kwargs(as_dict(parse([*TINY, "embed_from="])))
    hidden, shown = (BalatroVecEnv(len(pts), threads=2, **o) for o in (kw, {**kw, "hide_final_boss": False}))
    for env in (hidden, shown):
        for i, p in enumerate(pts):
            env.set_start(i, pool, p["sid"], reseed=False)
    oh, ih = hidden.reset(seeds=np.arange(len(pts)))
    os_, _ = shown.reset(seeds=np.arange(len(pts)))
    assert (oh["scalars"][:, 27] == UNKNOWN_BOSS).all() and (oh["blind_tags"][:, 2] == UNKNOWN_BOSS).all()
    assert (os_["scalars"][:, 27] != UNKNOWN_BOSS).all()
    assert not ih["action_mask"][:, ACTIONS.index("REROLL_BOSS")].any()
    # A model reads the unknown boss.
    net = models.build(cfg, hidden.groups, CPU)
    from antezero_agent.algorithms.collector import policy_inputs
    x = policy_inputs(torch.from_numpy(hidden.obs_buffer), oh, ih, CPU)
    a, *_ = net.model.act(*x, greedy=True)
    assert ih["action_mask"][np.arange(len(pts)), a.numpy()].all()
