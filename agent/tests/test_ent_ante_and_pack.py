"""Tests for ante-weighted entropy bonus (ent_ante_end) and complete-episode packed rollout buffer (pack_episodes)."""
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from antezero_agent import algorithms, models
from antezero_agent.algorithms.collector import Collector
from antezero_agent.algorithms.rollout import PackedRolloutBuffer, RolloutBuffer
from antezero_agent.checkpoint import RunState
from antezero_agent.config import Config
from antezero_agent.curriculum import Curriculum
from antezero_agent.env import make_vec_env
from antezero_agent.logging import Trackers
from antezero_agent.models.value_feats import SC_ANTE


def _small_cfg(**over):
    cfg = Config(
        name="test_pack",
        out_dir="/tmp/az_test_pack",
        num_envs=64,
        num_steps=128,
        env_threads=4,
        d_model=64,
        layers=2,
        heads=4,
        embed_from="",
        start_frac=0.0,
        all_stakes=True,
        stake_only=8,
        minibatch_size=1024,
        microbatch_size=512,
        compile=False,
        bf16=False,
        eval_every=0,
        save_every=1000,
        keep_ckpt_every=0,
        wandb="",
        ent_coef=0.02,
        ent_target=0.0,
    )
    for k, v in over.items():
        setattr(cfg, k, v)
    return cfg.check()


def test_ent_ante_end_weights():
    """Verify exact ante-weighted entropy: Ante 1 = 1.0, mid = linear, >= ent_ante_end = 0.0, 0 = baseline."""
    torch.manual_seed(0)
    dev = torch.device("cpu")
    cfg = _small_cfg(num_envs=8, num_steps=4, minibatch_size=8, microbatch_size=8)
    env = make_vec_env(cfg)
    net = models.build(cfg, env.groups, dev)
    model = net.model
    model.eval()

    o, info = env.reset([100 + i for i in range(env.n)])
    x = torch.from_numpy(np.concatenate([env.obs_buffer, o["selection"]], 1)).float()
    mask = torch.from_numpy(info["action_mask"]).bool()
    spec_t = torch.from_numpy(info["sel_spec"]).long()
    hctx_t = torch.from_numpy(info["hand_ctx"])

    a, lp, v, pk, sp, pm = model.act(x, mask, spec_t, hctx_t, info["hand_ctx"])

    # Baseline (ent_weight=None)
    lp0, v0, ent0 = model.evaluate_actions(x, mask, a, sp, pk, pm)

    # All ones weight must match baseline exactly
    ones = torch.ones(len(x), dtype=torch.float32)
    lp1, v1, ent1 = model.evaluate_actions(x, mask, a, sp, pk, pm, ent_weight=ones)
    assert torch.allclose(lp0, lp1)
    assert torch.allclose(v0, v1)
    assert torch.allclose(ent0, ent1, atol=1e-6)

    # All zeros weight -> entropy is exactly 0
    zeros = torch.zeros(len(x), dtype=torch.float32)
    _, _, ent_z = model.evaluate_actions(x, mask, a, sp, pk, pm, ent_weight=zeros)
    assert float(ent_z) == 0.0

    # Half weight -> entropy is exactly 0.5 * baseline
    half = torch.full((len(x),), 0.5, dtype=torch.float32)
    _, _, ent_h = model.evaluate_actions(x, mask, a, sp, pk, pm, ent_weight=half)
    assert torch.allclose(ent_h, 0.5 * ent0, atol=1e-6)

    # Verify PPO._losses computes the exact linear formula from xb[:, SC_ANTE]
    # Construct identical rows duplicated at Ante 1, 4, 7, 8 with ent_ante_end=7.0
    row0 = x[0:1].clone()
    x4 = row0.repeat(4, 1)
    x4[0, SC_ANTE] = 1.0   # w = 1.0
    x4[1, SC_ANTE] = 4.0   # w = (7 - 4) / (7 - 1) = 0.5
    x4[2, SC_ANTE] = 7.0   # w = 0.0
    x4[3, SC_ANTE] = 9.0   # w = 0.0 (clamped)

    # Verify weights formula directly
    ent_ante_end = 7.0
    ante = x4[:, SC_ANTE].float()
    w = ((ent_ante_end - ante) / (ent_ante_end - 1.0)).clamp(0.0, 1.0)
    assert torch.allclose(w, torch.tensor([1.0, 0.5, 0.0, 0.0]))

    # Verify via PPO._losses on a batch of 4 copies of row 0 with different antes
    # Note: changing SC_ANTE changes the obs slightly, so check each row's individual unweighted entropy
    # vs PPO._losses weighted entropy!
    m4 = mask[0:1].repeat(4, 1)
    a4 = a[0:1].repeat(4)
    sp4 = sp[0:1].repeat(4, 1)
    pk4 = pk[0:1].repeat(4, 1)
    pm4 = pm[0:1].repeat(4, 1)

    per_row_ent = []
    for k in range(4):
        _, _, ek = model.evaluate_actions(x4[k:k + 1], m4[k:k + 1], a4[k:k + 1], sp4[k:k + 1], pk4[k:k + 1], pm4[k:k + 1])
        per_row_ent.append(float(ek))
    expected_weighted = (1.0 * per_row_ent[0] + 0.5 * per_row_ent[1] + 0.0 * per_row_ent[2] + 0.0 * per_row_ent[3]) / 4.0

    cfg_w = _small_cfg(num_envs=4, num_steps=1, minibatch_size=4, microbatch_size=4, ent_ante_end=7.0)
    algo_w = algorithms.make(cfg_w, net, dev)
    algo_w.setup(x.shape[1], env.n_actions, amp=False)
    from antezero_agent.algorithms.rollout import Batch
    b = Batch(x4, m4, a4, lp[0:1].repeat(4), torch.zeros(4), torch.zeros(4), pk4, sp4, pm4)
    j = torch.arange(4)
    _, _, ent_w_out, _ = algo_w._losses(b, j, torch.zeros(4), 4)
    assert math.isclose(float(ent_w_out), expected_weighted, rel_tol=1e-4, abs_tol=1e-5)

    # With ent_ante_end=0.0, matches unweighted mean
    cfg_0 = _small_cfg(num_envs=4, num_steps=1, minibatch_size=4, microbatch_size=4, ent_ante_end=0.0)
    algo_0 = algorithms.make(cfg_0, net, dev)
    algo_0.setup(x.shape[1], env.n_actions, amp=False)
    _, _, ent_0_out, _ = algo_0._losses(b, j, torch.zeros(4), 4)
    assert math.isclose(float(ent_0_out), sum(per_row_ent) / 4.0, rel_tol=1e-4, abs_tol=1e-5)


def test_packed_buffer_gae_exact():
    """Verify PackedRolloutBuffer computes exact same GAE as RolloutBuffer (with and without cut)."""
    dev = torch.device("cpu")
    L = 10
    obs_dim, n_act = 16, 8
    gamma, lam = 0.99, 0.85

    ref = RolloutBuffer(L, 1, obs_dim, n_act, dev, dev)
    packed = PackedRolloutBuffer(L, 1, obs_dim, n_act, dev, dev, gamma=gamma, gae_lambda=lam, slack=0.10)

    torch.manual_seed(42)
    for t in range(L):
        x = torch.randn(1, obs_dim)
        m = torch.ones(1, n_act, dtype=torch.bool)
        a = torch.randint(0, n_act, (1,))
        lp = torch.randn(1)
        v = torch.randn(1)
        pk = torch.full((1, 5), -1, dtype=torch.long)
        sp = torch.zeros(1, 4, dtype=torch.long)
        pm = torch.zeros(1, 5, dtype=torch.int32)
        r = np.array([float(t) * 0.5], dtype=np.float32)
        done = np.array([t == L - 1], dtype=bool)
        cut = np.array([t == 4], dtype=bool)

        ref.store_step(t, x, m, a, lp, v, pk, sp, pm)
        ref.store_outcome(t, r, done)
        ref.store_cut(t, cut)

        packed.store_step(t, x, m, a, lp, v, pk, sp, pm)
        packed.store_outcome(t, r, done)
        packed.store_cut(t, cut)
        packed.commit_step(done)

    b_ref = ref.gae(torch.tensor([999.0]), gamma, lam)
    b_pack = packed.pack()

    assert torch.allclose(b_pack.adv, b_ref.adv, atol=1e-5)
    assert torch.allclose(b_pack.ret, b_ref.ret, atol=1e-5)
    assert torch.allclose(b_pack.x, b_ref.x)
    assert torch.equal(b_pack.actions, b_ref.actions)
    assert packed.ready_rows == 0


def test_ppo_smoke_packed_and_unpacked(tmp_path):
    """Real PPO smoke test with antezero_sim: packed episodes + ent_ante_end=7.0 vs baseline unpacked."""
    for pack_episodes in (True, False):
        torch.manual_seed(0)
        np.random.seed(0)
        dev = torch.device("cpu")
        run_dir = tmp_path / ("packed" if pack_episodes else "unpacked")
        run_dir.mkdir(parents=True, exist_ok=True)
        cfg = _small_cfg(
            out_dir=str(tmp_path),
            name=run_dir.name,
            num_envs=64,
            num_steps=128,
            pack_episodes=pack_episodes,
            pack_slack=0.10,
            ent_coef=0.02,
            ent_ante_end=7.0,
            minibatch_size=1024,
            microbatch_size=512,
            stop_update=4,
        )
        env = make_vec_env(cfg)
        net = models.build(cfg, env.groups, dev)
        algo = algorithms.make(cfg, net, dev)
        state = RunState()
        plan = Curriculum(cfg, env, 0, None)
        plan.start()
        tally = Trackers(cfg, env, run_dir, None)
        collector = Collector(cfg, env, net, dev, plan, tally, run_dir)
        first = collector.reset(state)
        algo.setup(first[0].shape[1], env.n_actions, amp=False)

        target = cfg.num_envs * cfg.num_steps
        lo = int(target * (1.0 - cfg.pack_slack))
        hi = int(target * (1.0 + cfg.pack_slack))
        total_packed_rows = 0

        for u in range(4):
            algo.begin_update(state)
            roll = collector.collect(algo.buffer, state)
            step_delta = roll.get("steps", cfg.num_steps * cfg.num_envs)
            state.advance(step_delta, roll)
            m = algo.update(collector.last_x, state)

            for k in ("pg", "vl", "ent", "kl", "grad_norm"):
                assert math.isfinite(m[k]), f"pack={pack_episodes} u={u+1}: non-finite {k}={m[k]}"

            if pack_episodes:
                br = m["batch_rows"]
                total_packed_rows += br
                assert br >= lo, f"u={u+1}: batch_rows={br} < lo={lo}"
                # Batch can only exceed hi if a single episode was larger than hi
                assert br <= hi or br <= lo + cfg.max_steps, f"u={u+1}: batch_rows={br} > hi={hi}"
                in_prog = sum(e.length for e in algo.buffer.envs)
                assert state.steps == total_packed_rows + algo.buffer.ready_rows + in_prog, (
                    f"Step accounting mismatch: steps={state.steps} vs "
                    f"packed={total_packed_rows} + ready={algo.buffer.ready_rows} + in_prog={in_prog}"
                )
            else:
                assert state.steps == (u + 1) * target
                assert "batch_rows" not in m


def test_anneal_ppo_smoke_packed(tmp_path):
    """Real AnnealPPO smoke test with pack_episodes=True + ent_ante_end=7.0 (142l/149 architecture)."""
    torch.manual_seed(0)
    np.random.seed(0)
    dev = torch.device("cpu")
    run_dir = tmp_path / "anneal_packed"
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg = _small_cfg(
        out_dir=str(tmp_path),
        name="anneal_packed",
        num_envs=32,
        num_steps=128,
        pack_episodes=True,
        pack_slack=0.10,
        ent_coef=0.02,
        ent_ante_end=7.0,
        minibatch_size=1024,
        microbatch_size=512,
        reward_mode="best_score",
        reward_deckfix=2.0,
        anneal=True,
        anneal_start=0,
        anneal_end=2,
        anneal_src_split="deckfix",
        value_bins=32,
        value_min=-1.0,
        value_max=31.0,
        win_bins=31,
        win_min=-0.01,
        win_max=1.01,
        deckfix_bins=31,
        deckfix_min=-0.25,
        deckfix_max=12.25,
        tgt_stakes="8",
        tgt_start_frac=0.0,
        endless_ante=16,
    )
    env = make_vec_env(cfg)
    net = models.build(cfg, env.groups, dev)
    algo = algorithms.make(cfg, net, dev)
    state = RunState()
    plan = Curriculum(cfg, env, 0, None)
    plan.start()
    tally = Trackers(cfg, env, run_dir, None)
    collector = Collector(cfg, env, net, dev, plan, tally, run_dir)
    first = collector.reset(state)
    algo.setup(first[0].shape[1], env.n_actions, amp=False)

    total_packed_rows = 0
    for u in range(2):
        algo.begin_update(state)
        roll = collector.collect(algo.buffer, state)
        state.advance(roll.get("steps", cfg.num_steps * cfg.num_envs), roll)
        m = algo.update(collector.last_x, state)
        for k in ("pg", "vl", "vl_src", "vl_deckfix", "vl_win", "ent", "kl", "grad_norm"):
            assert math.isfinite(m[k]), f"anneal pack u={u+1}: non-finite {k}={m[k]}"
        total_packed_rows += m["batch_rows"]
        in_prog = sum(e.length for e in algo.buffer.envs)
        assert state.steps == total_packed_rows + algo.buffer.ready_rows + in_prog


def test_resume_warmup_updates(tmp_path, capsys):
    """Verify resume_warmup_updates=1 runs unlogged warmup without advancing state.update or writing log.csv."""
    import csv
    from antezero_agent import train as train_mod

    common = [
        f"out_dir={tmp_path}",
        "name=warmtest",
        "num_envs=8",
        "num_steps=8",
        "env_threads=2",
        "d_model=64",
        "layers=1",
        "heads=4",
        "embed_from=",
        "start_frac=0.0",
        "minibatch_size=32",
        "microbatch_size=32",
        "compile=False",
        "bf16=False",
        "eval_every=0",
        "save_every=1",
        "keep_ckpt_every=0",
        "wandb=",
    ]
    # Run 1 update to create ckpt.pt and log.csv with 1 row
    train_mod.main([*common, "stop_update=1", "resume=False"])
    log_path = tmp_path / "warmtest" / "log.csv"
    with open(log_path) as f:
        rows_before = list(csv.DictReader(f))
    assert len(rows_before) == 1
    assert int(rows_before[0]["update"]) == 1

    # Resume with resume_warmup_updates=1 and stop_update=2:
    # should run 1 unlogged warmup update, then 1 logged update (update=2, steps=128)
    capsys.readouterr()
    train_mod.main([*common, "stop_update=2", "resume=True", "resume_warmup_updates=1"])
    out = capsys.readouterr().out
    assert "resume warmup 1/1 (buffers filling...)" in out
    with open(log_path) as f:
        rows_after = list(csv.DictReader(f))
    assert len(rows_after) == 2
    assert [int(r["update"]) for r in rows_after] == [1, 2]
    assert int(rows_after[1]["steps"]) == 128

