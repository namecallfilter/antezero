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
        "target_legendary": False,
        "target_sold_penalty": 1.5,
        "target_sell_reward_mode": "flat",
        "target_sold_penalty_notrigger": 2.0,
        "target_sold_trigger_reward": 1.0,
        "target_trigger_reward": 0.0,
        "target_reset_penalty": 0.0,
        "target_sell_value_one": False,
        "target_eternal": False,
        "target_weights": None,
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


# ---- trigger reward, weighted draw, sell modes ----------------------------------------------------------------------

AGENT = Path(__file__).resolve().parents[1]
WEIGHTS_109D = AGENT / "data" / "target_weights_109d.json"


def _rollout(n_steps=150, **opts):
    """Rewards and target infos of a seeded random-legal-action rollout (no card picks) of 16 envs."""
    vec = BalatroVecEnv(16, threads=4, seed_start=5, max_steps=200, **opts)
    vec.reset()
    rng = np.random.default_rng(0)
    out = []
    for _ in range(n_steps):
        m = vec._masks
        acts = np.array([rng.choice(np.flatnonzero(row)) if row.any() else 0 for row in m], dtype=np.int32)
        _, r, _, _, info = vec.step(acts)
        out.append((r.copy(), info["target"].copy(), info["target_taken"].copy(), info["target_trigger_antes"].copy()))
    vec.close()
    return out


def test_default_new_options_leave_rollouts_unchanged():
    """The new options at their defaults are the same env as leaving them out (the Rust test target_defaults.rs
    checks the defaults against 7cf66ff's digests)."""
    base = _rollout(target_frac=0.5)
    explicit = _rollout(target_frac=0.5, **{k: v for k, v in target_kwargs({}).items() if k != "target_frac"})
    for (r0, t0, k0, a0), (r1, t1, k1, a1) in zip(base, explicit):
        assert np.array_equal(r0.view(np.uint32), r1.view(np.uint32))
        assert np.array_equal(t0, t1) and np.array_equal(k0, k1) and np.array_equal(a0, a1)


def test_new_options_reach_the_env_and_are_validated():
    env = BalatroEnv(target_frac=1.0, target_jokers="j_four_fingers", target_trigger_reward=0.5,
                     target_sell_reward_mode="trigger", target_sold_penalty_notrigger=3.0,
                     target_sold_trigger_reward=1.0, target_weights={"j_four_fingers": 1.0},
                     target_reset_penalty=1.0, target_sell_value_one=True, target_eternal=True)
    env.reset(seed=3)
    _, _, _, _, info = env.step(2)
    assert info["trigger_antes"] == 0
    assert info["reset_antes"] == 0
    with pytest.raises(ValueError):
        BalatroEnv(target_sell_reward_mode="sometimes")
    with pytest.raises(ValueError):
        BalatroEnv(target_weights={"j_not_a_joker": 1.0})
    with pytest.raises(ValueError):
        BalatroEnv(target_weights={"j_joker": -1.0})
    with pytest.raises(ValueError):
        BalatroEnv(target_trigger_reward=float("nan"))
    with pytest.raises(ValueError):
        BalatroEnv(target_reset_penalty=-1.0)

    for bad in (["target_sell_reward_mode=sometimes"], ["target_sold_penalty_notrigger=-1"],
                ["target_trigger_reward=inf"], ["target_reset_penalty=-1"],
                ["target_weights=no/such/file.json"]):
        with pytest.raises(SystemExit):
            parse([*bad, "embed_from=", "start_frac=0"])


def test_weighted_draw_follows_the_weights_file(tmp_path):
    path = tmp_path / "w.json"
    path.write_text('{"j_joker": 1, "j_baron": 3, "j_blackboard": 6}')
    cfg = parse([f"target_weights={path}", "target_frac=1.0", "target_jokers=j_joker,j_baron,j_blackboard",
                 "embed_from=", "start_frac=0"])
    kw = target_kwargs(as_dict(cfg))
    assert kw["target_weights"] == {"j_joker": 1.0, "j_baron": 3.0, "j_blackboard": 6.0}
    n = 3000
    vec = BalatroVecEnv(n, threads=8, **kw)
    obs, _ = vec.reset(seeds=np.arange(n, dtype=np.uint64))
    first = obs["target"][:, 0].copy()
    obs, _ = vec.reset(seeds=np.arange(n, dtype=np.uint64))
    assert np.array_equal(first, obs["target"][:, 0]), "the same seed draws the same target"
    vec.close()
    ids = [IDS["center"][k] + 1 for k in ("j_joker", "j_baron", "j_blackboard")]
    seen = np.array([(first == i).sum() for i in ids], dtype=float)
    want = n * np.array([0.1, 0.3, 0.6])
    assert seen.sum() == n
    assert ((seen - want) ** 2 / want).sum() < 13.8   # chi-square, 2 dof, p = 0.001


def test_game_stats_logs_trigger_antes():
    gs = GameStats(1)

    def mk(target, antes, resets=0):
        return {"won": np.array([0], np.uint8), "ante": np.array([3], np.int32), "score": np.array([0.0]),
                "steps": np.array([10], np.int32), "target": np.array([target], np.int32),
                "target_taken": np.array([1], np.uint8), "target_sold": np.array([0], np.uint8),
                "target_held": np.array([1], np.uint8), "target_trigger_antes": np.array([antes], np.int32),
                "target_reset_antes": np.array([resets], np.int32)}

    assert math.isnan(gs.row()["target_trigger_antes"])
    gs.game_over(0, mk(4, 3, 1), None, 16)
    gs.game_over(0, mk(4, 1, 0), None, 16)
    gs.game_over(0, mk(-1, 0), None, 16)   # untargeted: not in the mean
    assert math.isclose(gs.row()["target_trigger_antes"], 2.0)
    assert math.isclose(gs.target_wandb()["target/trigger_antes"], 2.0)
    assert math.isclose(gs.row()["target_reset_antes"], 0.5)
    assert math.isclose(gs.target_wandb()["target/reset_antes"], 0.5)


def test_target_weights_script(tmp_path):
    import importlib.util
    spec = importlib.util.spec_from_file_location("target_weights", AGENT / "scripts" / "target_weights.py")
    tw = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tw)

    run = tmp_path / "run"
    run.mkdir()
    rows = ["update,steps,games,interval_games,joker,runs,wins,losses,ante_sum,blinds"]
    # Update 100 is before --from-update and ignored. At 200 and 300: 1000 games each; "joker" held in 400 + 400,
    # "baron" in 40 + 40, "glass" in 4 at 200 only (no row at 300), "perkeo" (legendary) left out.
    rows += ["100,1,1,500,joker,500,0,0,0,0", "100,1,1,500,baron,1,0,0,0,0"]
    for u, glass in ((200, True), (300, False)):
        rows += [f"{u},1,1,1000,joker,400,0,0,0,0", f"{u},1,1,1000,baron,40,0,0,0,0", f"{u},1,1,1000,perkeo,1,0,0,0,0"]
        if glass:
            rows.append(f"{u},1,1,1000,glass,4,0,0,0,0")
    (run / "jokers.csv").write_text("\n".join(rows) + "\n")
    out = tw.main([str(run), "--from-update", "200", "--clip", "100", "--out", str(tmp_path / "w.json")])
    assert set(out) == {"j_joker", "j_baron", "j_glass"}
    # shares 0.4, 0.04, 0.002 -> 1/share 2.5, 25, 500 (ratio 200 > clip 100). Kept within [g / 10, g * 10] for g
    # their geometric mean (31250 ** (1/3) = 31.5): joker g / 10, baron 25, glass g * 10, then scaled to mean 1.
    g = 31250 ** (1 / 3)
    assert math.isclose(out["j_baron"] / out["j_joker"], 25 / (g / 10), rel_tol=1e-4)
    assert math.isclose(out["j_glass"] / out["j_joker"], 100, rel_tol=1e-4)
    assert math.isclose(sum(out.values()) / 3, 1.0, rel_tol=1e-5)


def test_109d_weights_file_covers_the_default_targets():
    from antezero_agent.env import load_target_weights
    w = load_target_weights(WEIGHTS_109D)
    assert set(w) == set(DEFAULT_TARGET_JOKERS)
    assert math.isclose(np.mean(list(w.values())), 1.0, rel_tol=1e-4)
    assert max(w.values()) / min(w.values()) <= 10 + 1e-4


LEGENDARIES = {"j_caino", "j_triboulet", "j_yorick", "j_chicot", "j_perkeo"}


def test_target_legendary_pool_and_validation():
    from antezero_agent.env import LEGENDARY_KEYS
    assert set(LEGENDARY_KEYS) == LEGENDARIES
    pool = list(az.balatro_default_target_jokers(legendary=True))
    assert len(pool) == 150 and set(pool) - set(DEFAULT_TARGET_JOKERS) == LEGENDARIES

    # A legendary key needs target_legendary, whatever the keyword order.
    with pytest.raises(ValueError):
        BalatroEnv(target_frac=1.0, target_jokers="j_perkeo")
    env = BalatroEnv(target_jokers="j_perkeo", target_frac=1.0, target_legendary=True)
    env.reset(seed=5)
    _, _, _, _, info = env.step(2)
    assert info["target_key"] == "j_perkeo"

    # With the option, the default pool draws legendaries too.
    vec = BalatroVecEnv(256, threads=4, target_frac=1.0, target_legendary=True)
    obs, _ = vec.reset(seeds=np.arange(256, dtype=np.uint64))
    by_feature = {float(v + 1): k for k, v in IDS["center"].items()}
    drawn = {by_feature[float(x)] for x in obs["target"][:, 0]}
    vec.close()
    assert drawn & LEGENDARIES

    assert parse(["target_jokers=j_caino", "target_legendary=1", "embed_from=", "start_frac=0"]).target_legendary
    with pytest.raises(SystemExit):
        parse(["target_jokers=j_caino", "embed_from=", "start_frac=0"])
