"""Unit tests for the loss-replay seed queue (curriculum/loss_replay.py)."""
import csv
import json
from types import SimpleNamespace

import numpy as np

from antezero_agent.config import Config
from antezero_agent.curriculum import Curriculum


class _FakeEnv:
    def __init__(self, n=4):
        self.n = n
        self.next_seed = 100
        self.decks = [("b_red", 8)] * n

    def set_deck(self, i, d, s):
        self.decks[i] = (d, s)

    def set_start(self, i, pool, sid, reseed):
        pass


def _make_cfg(**kw):
    base = dict(all_stakes=True, stake_only=8, start_frac=0.0, start_frac_end=-1.0, seed=0)
    base.update(kw)
    return Config(**base)


def test_default_off_is_noop():
    env = _FakeEnv(4)
    plan = Curriculum(_make_cfg(), env, 0, None)
    assert plan.loss_replay is None
    assert plan.init_seeds() is None
    assert plan.next_reset_seeds() is None


def test_anneal_ramp():
    env = _FakeEnv(4)
    cfg = _make_cfg(loss_replay_frac=0.5, loss_replay_start=2000, loss_replay_anneal=2000)
    plan = Curriculum(cfg, env, 0, None)
    lrq = plan.loss_replay
    assert lrq.frac_at(0) == 0.0
    assert lrq.frac_at(1999) == 0.0
    assert lrq.frac_at(2000) == 0.0
    assert abs(lrq.frac_at(3000) - 0.25) < 1e-9
    assert abs(lrq.frac_at(4000) - 0.50) < 1e-9
    assert abs(lrq.frac_at(10000) - 0.50) < 1e-9


def test_requeue_solve_and_hardest(tmp_path):
    env = _FakeEnv(2)
    cfg = _make_cfg(loss_replay_frac=1.0, loss_replay_start=10, loss_replay_anneal=0)
    plan = Curriculum(cfg, env, 10, None)
    plan.start()
    plan.after_reset()
    lrq = plan.loss_replay

    # Env 0 loses its first fresh seed at update 10 -> enqueued (attempts=1)
    s0 = int(lrq.cur_seeds[0])
    c0 = plan.combos.cur[0]
    plan.game_over(0, won=False, ante=3)
    assert len(lrq.queue) == 0   # immediately popped as env 0's nxt (frac=1.0)!
    assert int(lrq.nxt_seeds[0]) == s0
    assert bool(lrq.nxt_replay[0]) is True
    assert env.decks[0] == c0

    # Shift into the replayed game (env 0's previous nxt finishes -> now cur is s0 replay)
    plan.set_update(15)
    plan.game_over(0, won=True, ante=9)   # finishes the fresh game that was nxt before s0
    assert int(lrq.cur_seeds[0]) == s0
    assert bool(lrq.cur_replay[0]) is True

    # Lose s0 a SECOND time at update 20 -> requeued with attempts=2 and added to hardest!
    plan.set_update(20)
    plan.game_over(0, won=False, ante=5)
    assert (s0, c0[0], c0[1]) in lrq.hardest
    assert lrq.hardest[(s0, c0[0], c0[1])][0] == 2
    assert lrq.hardest[(s0, c0[0], c0[1])][3] == 5

    # Write tables while unsolved -> hardest_seeds.json has s0
    lrq.write_tables(tmp_path)
    hard = json.loads((tmp_path / "hardest_seeds.json").read_text())
    assert len(hard) == 1 and hard[0]["seed"] == s0 and hard[0]["attempts"] == 2

    # Advance one game so s0 is cur again, then WIN s0 at update 30 -> solved in 3 attempts!
    plan.game_over(0, won=True, ante=9)
    assert int(lrq.cur_seeds[0]) == s0
    n_before = plan.combos.games.get(c0, 0)
    plan.set_update(30)
    plan.game_over(0, won=True, ante=9)
    assert plan.combos.games.get(c0, 0) == n_before   # replayed seeds excluded from combos/win_unweighted
    assert (s0, c0[0], c0[1]) not in lrq.hardest

    row = lrq.flush()
    assert row["lrq_solved"] == 1
    assert row["lrq_solve_attempts"] == 3.0
    assert row["lrq_solve_wait_u"] == 20.0

    lrq.write_tables(tmp_path)
    with open(tmp_path / "loss_replay_solved.csv") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1
    assert int(rows[0]["seed"]) == s0 and int(rows[0]["attempts"]) == 3
    assert int(rows[0]["first_lost_update"]) == 10 and int(rows[0]["solved_update"]) == 30


def test_checkpoint_roundtrip():
    env = _FakeEnv(2)
    cfg = _make_cfg(loss_replay_frac=0.5, loss_replay_start=0, loss_replay_anneal=0)
    plan = Curriculum(cfg, env, 5, None)
    plan.start()
    plan.after_reset()
    lrq = plan.loss_replay
    lrq.queue.append((999, "b_blue", 8, 2, 1, 4))
    lrq.hardest[(999, "b_blue", 8)] = [2, 1, 5, 4]
    saved = {"combos": plan.combos.state(), "loss_replay": lrq.state()}

    plan2 = Curriculum(cfg, _FakeEnv(2), 5, saved)
    assert list(plan2.loss_replay.queue) == [(999, "b_blue", 8, 2, 1, 4)]
    assert plan2.loss_replay.hardest == {(999, "b_blue", 8): [2, 1, 5, 4]}
    assert plan2.loss_replay.next_seed == lrq.next_seed


def test_target_qlen_converges_to_flow_balance_and_respects_floor():
    # w_new=0.50, w_rep=0.30 -> f* = 0.50 / (0.50 + 0.30) = 0.625 (< 0.80 cap)
    env = _FakeEnv(8)
    cfg = _make_cfg(loss_replay_frac=0.80, loss_replay_start=0, loss_replay_anneal=0, loss_replay_target_qlen=100)
    plan = Curriculum(cfg, env, 0, None)
    plan.start()
    plan.after_reset()
    lrq = plan.loss_replay
    rng = np.random.default_rng(123)
    for step in range(4000):
        i = step % 8
        won = bool(rng.random() < (0.30 if lrq.cur_replay[i] else 0.50))
        plan.game_over(i, won=won, ante=9 if won else 4)
        if step == 1000:
            lrq.flush()   # reset counts after warmup
    row = lrq.flush()
    assert 95 <= row["lrq_qlen"] <= 105
    assert abs(row["lrq_share"] - 0.625) < 0.04

    # When f* > cap (w_new=0.10, w_rep=0.10 -> f*=0.90 > 0.80), original games stay >= 20%!
    env2 = _FakeEnv(8)
    cfg2 = _make_cfg(loss_replay_frac=0.80, loss_replay_start=0, loss_replay_anneal=0, loss_replay_target_qlen=50)
    plan2 = Curriculum(cfg2, env2, 0, None)
    plan2.start()
    plan2.after_reset()
    lrq2 = plan2.loss_replay
    for step in range(3000):
        i = step % 8
        won = bool(rng.random() < 0.10)
        plan2.game_over(i, won=won, ante=9 if won else 3)
        if step == 500:
            lrq2.flush()
    row2 = lrq2.flush()
    assert row2["lrq_share"] <= 0.83   # >= ~17-20% original unseen games preserved


def test_retired_seeds_csv(tmp_path):
    env = _FakeEnv(1)
    cfg = _make_cfg(loss_replay_frac=1.0, loss_replay_start=0, loss_replay_anneal=0, loss_replay_max_attempts=2)
    plan = Curriculum(cfg, env, 0, None)
    plan.start()
    plan.after_reset()
    lrq = plan.loss_replay
    s0 = int(lrq.cur_seeds[0])

    # Attempt 1 loss -> enqueued; next game (fresh) finishes -> staged s0 becomes cur
    plan.set_update(10)
    plan.game_over(0, won=False, ante=3)
    plan.set_update(20)
    plan.game_over(0, won=True, ante=9)
    assert int(lrq.cur_seeds[0]) == s0 and bool(lrq.cur_replay[0])

    # Attempt 2 loss -> hits max_attempts=2 -> retired (not re-enqueued, logged to retired CSV)
    plan.set_update(30)
    plan.game_over(0, won=False, ante=5)
    assert len(lrq.queue) == 0

    lrq.write_tables(tmp_path)
    with open(tmp_path / "loss_replay_retired.csv") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1
    assert int(rows[0]["seed"]) == s0 and int(rows[0]["attempts"]) == 2
    assert int(rows[0]["first_lost_update"]) == 10 and int(rows[0]["retired_update"]) == 30
    assert int(rows[0]["best_ante"]) == 5


