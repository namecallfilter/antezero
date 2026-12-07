"""Tests for grouped one-ante PPO, value_token / value_feats / value_mono, dominance twins, human BC,
warm_start / critic_init, and BalatroCoreVecEnv.reset_some / snapshot."""
import csv

import numpy as np
import pytest
import torch

from antezero_agent import models
from antezero_agent.algorithms.dominance import DomBuilder, ProbeEnv, RELATIONS
from antezero_agent.algorithms.grouped import SegmentStore, reward_to_go, rloo_advantages, segment_gae
from antezero_agent.algorithms.imitation import HumanBC, bc_logp
from antezero_agent.config import parse, parse_antes
from antezero_agent.env import BalatroEnv, BalatroVecEnv, StartPool
from antezero_agent.models.policy import Policy
from antezero_agent.train import main

TINY_BASE = ["num_envs=4", "num_steps=8", "minibatch_size=16", "microbatch_size=8", "d_model=32", "layers=1",
             "heads=2", "embed_from=", "compile=0", "bf16=0", "env_threads=2", "keep_ckpt_every=0", "save_every=2",
             "seed=1", "value_bins=11", "value_min=-0.5", "value_max=12.5"]


def _obs(n=8, steps=15):
    env = BalatroVecEnv(n, threads=1)
    o, info = env.reset()
    g = torch.Generator().manual_seed(0)
    for _ in range(steps):
        m = torch.from_numpy(info["action_mask"]).bool()
        a = torch.multinomial(m.float(), 1, generator=g).squeeze(1).numpy()
        o, *_, info = env.step(a)
    x = torch.cat([torch.from_numpy(env.obs_buffer), torch.from_numpy(o["selection"])], 1)
    return env, x, info


def _make_tiny_recording_pool(tmp_path, steps=20):
    """Record one short legal game into tmp_path/pool/recordings/g0.bal for HumanBC tests."""
    rec_dir = tmp_path / "pool" / "recordings"
    rec_dir.mkdir(parents=True)
    env = BalatroEnv(record=True, deck="b_red", stake=1)
    env.reset(seed=42)
    rng = np.random.default_rng(0)
    for _ in range(steps):
        legal = np.flatnonzero(env.action_masks())
        a = int(rng.choice(legal))
        _, _, term, trunc, _ = env.step(a)
        if term or trunc:
            break
    (rec_dir / "g0.bal").write_text(env.script() + "\n")
    return tmp_path / "pool"


# ---- Rust bindings: reset_some & snapshot --------------------------------------------------------------------------
def test_vec_env_reset_some_and_snapshot():
    env = BalatroVecEnv(4, threads=2)
    env.reset(np.array([10, 11, 12, 13], dtype=np.uint64))
    rng = np.random.default_rng(0)
    for _ in range(5):
        a = np.array([int(rng.choice(np.flatnonzero(m))) for m in env._masks], dtype=np.int32)
        env.step(a)
    obs_before = env._obs.copy()
    pool = StartPool()
    sid = int(env._core.snapshot(2, pool._p))

    # reset only envs 0 and 3; envs 1 and 2 must be untouched
    env._core.reset_some(np.array([0, 3], dtype=np.int64), np.array([99, 100], dtype=np.uint64),
                         env._obs, env._sel, env._masks, env._specs, env._hctx)
    assert np.array_equal(env._obs[1], obs_before[1])
    assert np.array_equal(env._obs[2], obs_before[2])
    assert not np.array_equal(env._obs[0], obs_before[0])

    # snapshot reproduces env 2's exact observation when loaded into env 0
    env.set_start(0, pool, sid, False)
    env._core.reset_some(np.array([0], dtype=np.int64), np.array([0], dtype=np.uint64),
                         env._obs, env._sel, env._masks, env._specs, env._hctx)
    assert np.array_equal(env._obs[0], obs_before[2])

    # validation: duplicate or OOB env id raises ValueError without modifying state
    snap_obs = env._obs.copy()
    for bad_ids in (np.array([1, 1], dtype=np.int64), np.array([4], dtype=np.int64), np.array([-1], dtype=np.int64)):
        with pytest.raises(ValueError):
            env._core.reset_some(bad_ids, np.zeros(len(bad_ids), dtype=np.uint64),
                                 env._obs, env._sel, env._masks, env._specs, env._hctx)
    assert np.array_equal(env._obs, snap_obs)


# ---- Pure math & SegmentStore --------------------------------------------------------------------------------------
def test_rloo_gae_rtg_and_parse_antes():
    a = rloo_advantages([1.0, 2.0, 6.0])
    assert np.allclose(a, [-3.0, -1.5, 4.5])
    assert abs(a.sum()) < 1e-12

    r = np.array([0.25, 0.0, 0.5])
    v = np.array([1.0, 1.2, 1.5])
    v_end = 2.0
    adv, ret = segment_gae(r, v, v_end, lam=1.0, gamma=1.0)
    rtg = reward_to_go(r, v_end)
    assert np.allclose(ret, rtg)
    assert np.allclose(adv, rtg - v)

    adv0, ret0 = segment_gae(r, v, v_end, lam=0.0, gamma=1.0)
    assert np.allclose(ret0, [0.25 + 1.2, 0.0 + 1.5, 0.5 + 2.0])
    assert np.allclose(adv0, ret0 - v)

    assert parse_antes("1-3,6,8-8") == [1, 2, 3, 6, 8]
    with pytest.raises(ValueError):
        parse_antes("5-3")


def test_segment_store_alloc_free_refcount():
    st = SegmentStore(10, 4, 3, torch.device("cpu"), torch.device("cpu"))
    r1 = st.alloc(6)
    assert st.used == 6 and st.peak == 6
    with pytest.raises(RuntimeError):
        st.alloc(5)
    st.hold(int(r1[0]))
    st.hold(int(r1[0]))
    st.free(r1[1:])
    assert st.used == 1
    st.drop(int(r1[0]))
    assert st.used == 1
    st.drop(int(r1[0]))
    assert st.used == 0


# ---- Model: value_token, value_feats, value_mono, load_weights, init_critic ----------------------------------------
def test_value_token_and_value_feats_warm_start_invariance():
    env, x, _ = _obs(6, 10)
    torch.manual_seed(0)
    cfg1 = parse([*TINY_BASE, "layers=2"])
    m1 = models.build(cfg1, env.groups, torch.device("cpu")).model.eval()
    with torch.no_grad():
        for p in m1.parameters():
            p.add_(torch.randn_like(p) * 0.05)

    cfg2 = parse([*TINY_BASE, "layers=2", "readout_tokens=2", "readout_mode=value_token", "value_feats=1"])
    net = models.build(cfg2, env.groups, torch.device("cpu"))
    missing = net.load_weights(m1.state_dict())
    assert "readout_x" in missing and "v_feat.weight" in missing
    m2 = net.model.eval()

    # Exact policy match on warm start from a 1-readout model (policy never attends to value token)
    out1 = m1(x, extra=True)
    out2 = m2(x, extra=True)
    present_hand = m1.part(x, "hand")[..., 0] > 0
    assert torch.allclose(out1[0], out2[0], atol=1e-5)
    assert torch.allclose(out1[2][present_hand], out2[2][present_hand], atol=1e-5)
    assert torch.allclose(out1[6], out2[6], atol=1e-5)

    # Perturbing the value token (readout_x) must not change policy logits or policy token states
    with torch.no_grad():
        m2.readout_x.add_(torch.randn_like(m2.readout_x) * 2.0)
    out2b = m2(x, extra=True)
    assert torch.allclose(out2[0], out2b[0], atol=1e-5)
    assert torch.allclose(out2[2], out2b[2], atol=1e-5)   # hand_h
    assert torch.allclose(out2[6], out2b[6], atol=1e-5)   # policy readout
    assert not torch.allclose(out2[1], out2b[1], atol=1e-4)   # value head DOES change


def test_value_mono_tilts_value_upward():
    env, x, _ = _obs(4, 5)
    m = Policy(env.groups, d=32, layers=1, heads=2, value_bins=11, value_range=(-0.5, 12.5),
               readout_tokens=2, readout_mode="value_token", value_feats=1, value_mono=1).eval()
    with torch.no_grad():
        m.mono_w.fill_(2.0)   # strong positive monotone slope
        ro_v = torch.zeros(len(x), 32)
        v_base = m.value(m._value_feats(x, ro_v))
        x_rich = x.clone()
        x_rich[:, 12] += 25.0   # SC_DOLLARS: +$25 raises log1p(money) and min(money, cap)/cap
        v_rich = m.value(m._value_feats(x_rich, ro_v))
    assert (v_rich > v_base).all()


def test_init_critic_a1_and_a2(tmp_path):
    env, x, _ = _obs(4, 3)
    cfg = parse([*TINY_BASE, "readout_tokens=2", "readout_mode=value_token", "value_feats=1", "value_mono=1"])
    net = models.build(cfg, env.groups, torch.device("cpu"))
    m = net.model
    d, fdim = m.d, m.vfeat.dim

    # A1 critic
    a1_path = tmp_path / "a1.pt"
    a1_sd = {f"v.{k}": torch.full_like(v, 0.25) for k, v in m.v.state_dict().items()}
    torch.save({"kind": "A1", "state_dict": a1_sd, "meta": {}}, a1_path)
    net.init_critic(a1_path)
    assert torch.allclose(m.v[0].weight, torch.full_like(m.v[0].weight, 0.25))

    # A2 frozen + mono critic
    a2_path = tmp_path / "a2.pt"
    torch.save({
        "kind": "A2",
        "meta": {"paths": "frozen", "mono": True},
        "state_dict": {
            "token": torch.full((d,), 0.5),
            "h1.weight": torch.cat([torch.full((d, d), 0.1), torch.full((d, fdim), 0.2)], 1),
            "h1.bias": torch.full((d,), 0.3),
            "h2.weight": torch.full_like(m.v[2].weight, 0.4),
            "h2.bias": torch.full_like(m.v[2].bias, 0.6),
            "feat_mu": torch.full((fdim,), 1.0),
            "feat_sd": torch.full((fdim,), 2.0),
            "mono_w": torch.full_like(m.mono_w, -1.5),
        },
    }, a2_path)
    net.init_critic(a2_path)
    assert torch.allclose(m.readout_x[0], torch.full((d,), 0.5))
    assert torch.allclose(m.v[0].weight, torch.full((d, d), 0.1))
    assert torch.allclose(m.v_feat.weight, torch.full((d, fdim), 0.2))
    assert torch.allclose(m.mono_w, torch.full_like(m.mono_w, -1.5))

    # Incompatible A2 (paths=copy) rejected
    bad_path = tmp_path / "bad.pt"
    torch.save({"kind": "A2", "meta": {"paths": "copy", "mono": True}, "state_dict": {}}, bad_path)
    with pytest.raises(SystemExit):
        net.init_critic(bad_path)


# ---- Config validation ---------------------------------------------------------------------------------------------
def test_grouped_config_validation(tmp_path):
    with pytest.raises(SystemExit):
        parse([*TINY_BASE, "dom_weight=0.1"])
    with pytest.raises(SystemExit):
        parse([*TINY_BASE, "grouped=1", "group_size=1"])
    with pytest.raises(SystemExit):
        parse([*TINY_BASE, "grouped=1", "group_size=8", "num_envs=4"])
    with pytest.raises(SystemExit):
        parse([*TINY_BASE, "grouped=1", "double_buffer=1"])
    with pytest.raises(SystemExit):
        parse([*TINY_BASE, "grouped=1", "start_human_frac=0", "start_own_frac=0", "bc_weight=0.1",
               f"start_pool={tmp_path / 'missing'}"])
    # start_own_frac > 0 without human pool does not need start_pool to exist
    cfg = parse([*TINY_BASE, "grouped=1", "group_size=2", "fresh_lane=2",
                 "start_human_frac=0", "start_own_frac=0.5", f"start_pool={tmp_path / 'nope'}"])
    assert cfg.grouped and cfg.start_own_frac == 0.5


# ---- Dominance twins & Human BC ------------------------------------------------------------------------------------
def test_dominance_builder_pairs():
    cfg = parse([*TINY_BASE, "grouped=1", "group_size=2", "fresh_lane=2", "start_human_frac=0", "start_own_frac=0",
                 "dom_weight=0.5", "dom_states=4"])
    env, _, _ = _obs(4, 6)
    pool = StartPool()
    sids = [int(env._core.snapshot(i, pool._p)) for i in range(4)]
    probe = ProbeEnv(cfg, n=4)
    dom = DomBuilder(cfg, env.groups, probe)
    xb, xt, rel = dom.pairs(pool, sids)
    assert len(rel) >= 4
    assert (xb != xt).any(1).all()
    assert RELATIONS.index("money") in rel


def test_human_bc_labels_and_logp(tmp_path):
    pool_dir = _make_tiny_recording_pool(tmp_path, steps=18)
    cfg = parse([*TINY_BASE, "grouped=1", "group_size=2", "fresh_lane=2", "start_human_frac=0", "start_own_frac=0",
                 f"start_pool={pool_dir}", "bc_weight=0.2", "bc_batch=8"])
    probe = ProbeEnv(cfg, n=4)
    bc = HumanBC(cfg, probe, verbose=False)
    assert len(bc.labels) > 0
    net = models.build(cfg, probe.env.groups, torch.device("cpu"))
    batch = bc.sample(8, net.model)
    lp = bc_logp(net.model, batch, amp=False)
    assert lp.shape == (8,) and torch.isfinite(lp).all()
    (-lp.mean()).backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in net.model.parameters())


# ---- End-to-end grouped training, resume, and warm_start + critic_init ---------------------------------------------
def test_grouped_tiny_train_and_resume(tmp_path):
    pool_dir = _make_tiny_recording_pool(tmp_path, steps=15)
    args = [f"out_dir={tmp_path}", "name=g", *TINY_BASE,
            "grouped=1", "group_size=2", "fresh_lane=2", "epochs=1",
            "start_human_frac=0", "start_own_frac=0.5", "own_keep_prob=1.0",
            f"start_pool={pool_dir}",
            "mc_frac=0.5", "mc_conts=2", "mc_horizon=1", "mc_group_weight=0.5", "mc_cont_weight=0.5",
            "dom_weight=0.2", "dom_states=4",
            "bc_weight=0.1", "bc_batch=6", "bc_decay_updates=4",
            "readout_tokens=2", "readout_mode=value_token", "value_feats=1", "value_mono=1"]
    main([*args, "total_steps=32"])
    run = tmp_path / "g"
    log_rows = list(csv.DictReader(open(run / "log.csv")))
    assert len(log_rows) >= 1
    head = set(log_rows[0])
    assert {"grp/groups", "grp/rows", "grp/ret_mean", "adv/rloo_std", "dom/pairs", "bc/coef",
            "seg/env_steps", "start/fresh", "store_peak"} <= head
    u1 = int(log_rows[-1]["update"])
    s1 = int(log_rows[-1]["steps"])
    assert (run / "ckpt.pt").exists()

    # Resume for one more update
    main([*args, f"total_steps={s1 + 32}"])
    log_rows2 = list(csv.DictReader(open(run / "log.csv")))
    assert int(log_rows2[-1]["update"]) > u1


def test_warm_start_with_critic_init(tmp_path):
    # 1) Train a plain 1-readout baseline for 1 update
    main([f"out_dir={tmp_path}", "name=base", *TINY_BASE, "start_frac=0", "save_every=1", "total_steps=32"])
    base_ckpt = tmp_path / "base" / "ckpt.pt"
    assert base_ckpt.exists()

    # 2) Build a synthetic A2 critic matching value_token + value_feats
    env = BalatroVecEnv(2, threads=1)
    cfg_v = parse([*TINY_BASE, "readout_tokens=2", "readout_mode=value_token", "value_feats=1"])
    m = models.build(cfg_v, env.groups, torch.device("cpu")).model
    d, fdim = m.d, m.vfeat.dim
    critic_path = tmp_path / "a2.pt"
    torch.save({
        "kind": "A2",
        "meta": {"paths": "frozen", "mono": False},
        "state_dict": {
            "token": torch.full((d,), 0.75),
            "h1.weight": torch.cat([torch.zeros(d, d), torch.zeros(d, fdim)], 1),
            "h1.bias": torch.zeros(d),
            "h2.weight": torch.zeros_like(m.v[2].weight),
            "h2.bias": torch.zeros_like(m.v[2].bias),
            "feat_mu": torch.zeros(fdim),
            "feat_sd": torch.ones(fdim),
        },
    }, critic_path)

    # 3) Launch a grouped run with warm_start + critic_init; verify critic_init was applied
    g_args = [f"out_dir={tmp_path}", "name=gw", *TINY_BASE, "grouped=1", "group_size=2", "fresh_lane=2", "epochs=1",
              "start_human_frac=0", "start_own_frac=0", "save_every=1", "lr=0",
              "readout_tokens=2", "readout_mode=value_token", "value_feats=1",
              f"warm_start={base_ckpt}", f"critic_init={critic_path}"]
    main([*g_args, "total_steps=64"])
    ck = torch.load(tmp_path / "gw" / "ckpt.pt", weights_only=False)
    assert ck["state"]["update"] >= 2
    assert torch.allclose(ck["model"]["readout_x"][0], torch.full((d,), 0.75))
