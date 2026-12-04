"""Per-joker activation metrics: the per-target counts (target_held_antes / trigger / reset antes) and, with
joker_activation_stats, every held joker's antes held / triggered, through the env, the JokerTracker and jokers.csv."""
import csv
from types import SimpleNamespace

import numpy as np

from antezero_agent.config import parse
from antezero_agent.env import JOKER_INDEX, JOKER_KEYS, BalatroEnv, BalatroVecEnv
from antezero_agent.logging import RunLogger, new_completion
from antezero_agent.logging.run_logger import joker_activation_wandb
from antezero_agent.logging.trackers import JOKER_COLUMNS, ConsTracker, HandTracker, JokerTracker


def _random_steps(vec, steps, seed=0):
    rng = np.random.default_rng(seed)
    _, info = vec.reset(seeds=np.arange(vec.n, dtype=np.uint64))
    finals = []
    for _ in range(steps):
        mask = info["action_mask"]
        score = (rng.random(mask.shape) + 3.0 * (np.arange(mask.shape[1]) == 0)) * mask
        a = score.argmax(1).astype(np.int32)
        elig = info["sel_spec"][:, 0, 2]
        cards = np.full((vec.n, 5), -1, np.int32)
        for i in range(vec.n):
            if a[i] == 0:
                bits = [b for b in range(24) if (elig[i] >> b) & 1][:5]
                cards[i, :len(bits)] = bits
        _, _, term, trunc, info = vec.step(a, cards)
        for i in np.flatnonzero(term | trunc):
            finals.append({k: info[k][i] for k in ("target", "target_held_antes", "target_trigger_antes",
                                                   "target_reset_antes")})
    return finals


def test_vec_env_activation_counts_and_target_held_antes():
    off = BalatroVecEnv(32, threads=4, max_steps=300)
    _random_steps(off, 400)
    assert off.take_joker_activation().shape == (150, 2)
    assert not off.take_joker_activation().any()
    off.close()

    on = BalatroVecEnv(32, threads=4, max_steps=300, joker_activation_stats=True, target_frac=1.0,
                       target_jokers="j_joker")
    finals = _random_steps(on, 400)
    act = on.take_joker_activation()
    assert act.dtype == np.int64 and act.shape == (150, 2)
    assert (act[:, 0] >= act[:, 1]).all(), "a triggered ante is a held ante"
    assert act[JOKER_INDEX["j_joker"], 0] > 0
    assert not on.take_joker_activation().any(), "taken once"
    assert finals and all(f["target"] == JOKER_INDEX["j_joker"] for f in finals)
    assert all(f["target_held_antes"] >= f["target_trigger_antes"] for f in finals)
    on.close()

    env = BalatroEnv(target_frac=1.0, target_jokers="j_baron")
    env.reset(seed=1)
    _, _, _, _, info = env.step(2)
    assert info["target_held_antes"] == 0


def test_joker_tracker_columns_and_jokers_csv(tmp_path):
    jt = JokerTracker(1)
    jt.target_over("j_baron", 3, 2, 1)
    jt.target_over("j_baron", 1, 0, 0)
    act = np.zeros((150, 2), np.int64)
    act[JOKER_INDEX["j_blackboard"]] = [10, 4]
    act[JOKER_INDEX["j_baron"]] = [5, 5]
    jt.add_activation(act)
    js = jt.flush()
    assert js["baron"] == [0, 0, 0, 0, 0, 2, 4, 2, 1, 5, 5]
    assert js["blackboard"] == [0, 0, 0, 0, 0, 0, 0, 0, 0, 10, 4]
    assert len(JOKER_COLUMNS) == 11
    assert jt.flush() == {}, "flushed"

    # An older jokers.csv (5 counts) gets the new columns.
    (tmp_path / "jokers.csv").write_text("update,steps,games,interval_games,joker,runs,wins,losses,ante_sum,blinds\n"
                                         "1,2,3,4,joker,1,0,1,2,3\n")
    env = BalatroEnv()
    out = RunLogger(tmp_path, {"name": "c"}, SimpleNamespace(opts=[]), resume=False)
    jt.target_over("j_baron", 3, 2, 1)
    jt.add_activation(act)
    combos = SimpleNamespace(games={}, wins={}, unlocked=set(), passed=set(), recent={})
    out.interval_tables(100, 10, 5, 5, new_completion(), ConsTracker(env.actions), jt, HandTracker(1), combos, {})
    rows = list(csv.reader(open(tmp_path / "jokers.csv")))
    assert rows[0][5:] == list(JOKER_COLUMNS)
    assert rows[1] == ["1", "2", "3", "4", "joker", "1", "0", "1", "2", "3", "", "", "", "", "", ""]
    bb = next(r for r in rows if r[4] == "blackboard")
    assert bb[-2:] == ["10", "4"]


def test_wandb_summary_ranks_trigger_rates():
    i = {c: k for k, c in enumerate(JOKER_COLUMNS)}

    def row(held, trig):
        v = [0] * len(JOKER_COLUMNS)
        v[i["antes_held"]], v[i["antes_trig"]] = held, trig
        return v
    js = {"a": row(100, 90), "b": row(100, 10), "c": row(5, 0), "d": row(40, 20)}
    w = joker_activation_wandb(js, top=2)
    assert w["jokers/trig_top1_rate"] == 0.9 and w["jokers/trig_bottom1_rate"] == 0.1
    assert abs(w["jokers/trig_rate_mean"] - 0.5) < 1e-9, "c (5 antes) is left out"
    assert "jokers/tgt_trig_rate_mean" not in w


def test_config_option():
    assert parse(["embed_from=", "start_frac=0"]).joker_activation_stats in (True, False)
    assert not parse(["joker_activation_stats=0", "embed_from=", "start_frac=0"]).joker_activation_stats
    assert len(JOKER_KEYS) == 150
