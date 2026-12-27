"""Within-rollout double-buffering (SplitBalatroVecEnv + Collector._collect_split): exact equivalence to
single-buffered rollouts, odd env counts, game overs, non-finite observation dumps, and train/resume."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from antezero_agent import algorithms, env as env_mod, models
from antezero_agent.algorithms.collector import Collector
from antezero_agent.algorithms.rollout import RolloutBuffer
from antezero_agent.checkpoint import RunState
from antezero_agent.config import parse
from antezero_agent.curriculum import Curriculum
from antezero_agent.env import SplitBalatroVecEnv, make_vec_env
from antezero_agent.logging import Trackers
from antezero_agent.train import main

TINY = ["num_envs=8", "num_steps=16", "minibatch_size=64", "microbatch_size=32", "d_model=32", "layers=1", "heads=2",
        "embed_from=", "compile=0", "bf16=0", "env_threads=2", "keep_ckpt_every=0", "save_every=2", "seed=1",
        "start_frac=0"]


class _DeterministicModel:
    """Deterministic policy: picks the first legal action and no cards (verifies exact env/buffer parity)."""

    def eval(self):
        pass

    def act(self, x, mask, spec_t, hctx_t, hctx_np, amp=False, pick_fn=None):
        B, dev = x.shape[0], x.device
        a = mask.int().argmax(dim=1).long()
        lp = torch.zeros(B, device=dev)
        v = x[:, 0].clone()
        pk = torch.full((B, 5), -1, dtype=torch.long, device=dev)
        sp = torch.zeros((B, 4), dtype=torch.long, device=dev)
        pm = torch.zeros((B, 5), dtype=torch.int32, device=dev)
        return a, lp, v, pk, sp, pm


def _run_deterministic(tmp_path, double_buffer, num_envs=8, num_steps=40, extra=()):
    cfg = parse([
        f"out_dir={tmp_path}", "name=det", "start_frac=0", "all_stakes=0", "stake_only=0", "deck=b_red", "stake=1",
        f"num_envs={num_envs}", f"num_steps={num_steps}", "minibatch_size=32", "microbatch_size=32",
        "env_threads=2", "max_steps=15",
        "seed=7", "compile=0", "bf16=0", "embed_from=",
        f"double_buffer={int(double_buffer)}", *extra,
    ])
    dev = torch.device("cpu")
    env = make_vec_env(cfg)
    assert isinstance(env, SplitBalatroVecEnv) == bool(double_buffer)
    net = SimpleNamespace(model=_DeterministicModel(), pick_roll=None)
    state = RunState()
    plan = Curriculum(cfg, env, 0, None)
    plan.start()
    tally = Trackers(cfg, env, tmp_path, None)
    col = Collector(cfg, env, net, dev, plan, tally, tmp_path)
    first = col.reset(state)
    buf = RolloutBuffer(cfg.num_steps, cfg.num_envs, first[0].shape[1], env.n_actions, dev, dev)
    roll = col.collect(buf, state)
    out = {
        "x": buf.x.clone(),
        "m": buf.m.clone(),
        "a": buf.a.clone(),
        "r": buf.r.clone(),
        "d": buf.d.clone(),
        "v": buf.v.clone(),
        "last_x": col.last_x.clone(),
        "roll": roll,
        "prev_round": col.prev_round.copy(),
        "prev_ante": col.prev_ante.copy(),
        "rec_seed": col.records.seed.copy(),
        "rec_len": col.records.len.copy(),
        "rec_acts": col.records.acts[:, :num_steps].copy(),
        "next_seed": env.next_seed,
        "fresh_games": tally.fresh_games,
        "plays": tally.plays.row(),
        "act_counts": tally.acts.counts.copy(),
        "hands_stats": tally.hands.stats.copy(),
        "jok_stats": dict(tally.jok.stats),
        "n_recent": len(tally.games.recent),
        "n_targeted": len(tally.games.targeted),
        "n_untargeted": len(tally.games.untargeted),
    }
    col.close()
    env.close()
    return out


def test_double_buffer_exact_equivalence_with_single_buffer(tmp_path):
    """With a deterministic policy, double_buffer=1 produces bitwise-identical buffer, last_x, records, and stats."""
    d0 = tmp_path / "single"
    d1 = tmp_path / "double"
    d0.mkdir()
    d1.mkdir()
    r0 = _run_deterministic(d0, False, num_envs=8, num_steps=40, extra=("target_frac=0.5",))
    r1 = _run_deterministic(d1, True, num_envs=8, num_steps=40, extra=("target_frac=0.5",))

    assert r0["roll"]["games"] > 0, "expected game overs to exercise game_over bookkeeping"
    assert torch.equal(r0["x"], r1["x"])
    assert torch.equal(r0["m"], r1["m"])
    assert torch.equal(r0["a"], r1["a"])
    assert torch.equal(r0["r"], r1["r"])
    assert torch.equal(r0["d"], r1["d"])
    assert torch.equal(r0["v"], r1["v"])
    assert torch.equal(r0["last_x"], r1["last_x"])
    assert r0["roll"] == r1["roll"]
    assert np.array_equal(r0["prev_round"], r1["prev_round"])
    assert np.array_equal(r0["prev_ante"], r1["prev_ante"])
    assert np.array_equal(r0["rec_seed"], r1["rec_seed"])
    assert np.array_equal(r0["rec_len"], r1["rec_len"])
    assert np.array_equal(r0["rec_acts"], r1["rec_acts"])
    assert r0["next_seed"] == r1["next_seed"]
    assert r0["fresh_games"] == r1["fresh_games"]
    assert np.array_equal(r0["act_counts"], r1["act_counts"])
    assert np.array_equal(r0["hands_stats"], r1["hands_stats"])
    assert r0["jok_stats"] == r1["jok_stats"]
    assert r0["n_recent"] == r1["n_recent"]
    assert r0["n_targeted"] == r1["n_targeted"]
    assert r0["n_untargeted"] == r1["n_untargeted"]


def test_double_buffer_odd_num_envs(tmp_path):
    """Odd num_envs (3 + 4 = 7) matches single-buffered exactly."""
    d0, d1 = tmp_path / "s7", tmp_path / "d7"
    d0.mkdir()
    d1.mkdir()
    r0 = _run_deterministic(d0, False, num_envs=7, num_steps=20)
    r1 = _run_deterministic(d1, True, num_envs=7, num_steps=20)
    assert torch.equal(r0["x"], r1["x"])
    assert torch.equal(r0["r"], r1["r"])
    assert torch.equal(r0["d"], r1["d"])
    assert torch.equal(r0["last_x"], r1["last_x"])
    assert r0["roll"] == r1["roll"]


def test_double_buffer_trains_saves_and_resumes(tmp_path):
    args = [f"out_dir={tmp_path}", "name=db", *TINY, "double_buffer=1",
            "combo_weights={'default': [0,0,0,0,0,0,0,1], 'b_black': [0,0,0,0,0,0,0,2]}"]
    main([*args, f"total_steps={2 * 8 * 16}"])
    main([*args, f"total_steps={3 * 8 * 16}"])
    ck = torch.load(tmp_path / "db" / "ckpt.pt", weights_only=False)
    assert ck["state"]["update"] == 3


def test_double_buffer_nonfinite_dump_uses_global_env_index(tmp_path, monkeypatch):
    """Non-finite obs in the second half (local idx 1 -> global env 5) dumps global index 5."""
    args = [f"out_dir={tmp_path}", "name=nf_db", *TINY, "double_buffer=1", f"total_steps={4 * 8 * 16}"]
    orig_step = env_mod.BalatroVecEnv.step
    calls = {"n": 0}

    def bad_step(self, *a, **k):
        out = orig_step(self, *a, **k)
        calls["n"] += 1
        if calls["n"] == 4:   # 2nd half (envs 4..7) on step 1
            self.obs_buffer[1, 10] = np.nan
        return out

    monkeypatch.setattr(env_mod.BalatroVecEnv, "step", bad_step)
    with pytest.raises(RuntimeError, match=r"env 5 columns \[10\]"):
        main(args)
    rec = json.loads((tmp_path / "nf_db" / "nonfinite_obs.jsonl").read_text().splitlines()[-1])
    assert rec["envs"] == [5]
    assert rec["cols"] == {"5": [10]}
    assert rec["vals"] == {"5": ["nan"]}
    assert "5" in rec["games"] and len(rec["games"]["5"]["acts"]) > 0


def test_double_buffer_rejects_single_env():
    with pytest.raises(SystemExit, match="double_buffer needs num_envs >= 2"):
        parse([*TINY, "num_envs=1", "minibatch_size=16", "microbatch_size=16", "double_buffer=1"])
