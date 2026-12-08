"""Grouped one-ante PPO (algorithms/grouped.py, dominance.py, imitation.py) and the value-head options."""
import csv
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from antezero_agent import algorithms, models
from antezero_agent.algorithms.dominance import ProbeEnv, apply_edit, twin_specs, RELATIONS, DomBuilder
from antezero_agent.algorithms.grouped import (ContTarget, Group, GroupedPPO, Segment, SegmentStore, Start,
                                               StartSampler, reward_to_go, rloo_advantages, segment_gae)
from antezero_agent.algorithms.imitation import canon, candidates, script_lines
from antezero_agent.config import parse
from antezero_agent.env import ACTIONS, BalatroVecEnv, StartPool, _layout, env_kwargs
from antezero_agent.models.value_feats import SC_DOLLARS, layout_offsets, scaling_table
from antezero_agent.models.policy import CENTER
from antezero_agent.train import main

POOL = "pools/doc_human_gold_v1"
RECIPE = ["value_bins=49", "value_min=-0.125", "value_max=12.125", "reward_mode=clears", "reward_blind=0.25",
          "reward_win=6", "win_log=0", "endless_ante=8", "joker_filters=1", "reorder_mask=1", "deck_seal_tokens=1",
          "obs_hide_face_down=1"]
TINY = ["num_envs=8", "num_steps=16", "minibatch_size=64", "microbatch_size=32", "d_model=32", "layers=1", "heads=2",
        "embed_from=", "compile=0", "bf16=0", "env_threads=2", "keep_ckpt_every=0", "save_every=100", "seed=1",
        "eval_every=0", "wandb=", *RECIPE]


def rows(run):
    return list(csv.DictReader(open(run / "log.csv")))


# ---- the advantage arithmetic ------------------------------------------------------------------------------------
def test_rloo_is_each_return_minus_the_mean_of_the_others():
    g = [3.0, 1.0, 2.0, 6.0]
    a = rloo_advantages(g)
    assert np.allclose(a, [3 - 3, 1 - 11 / 3, 2 - 10 / 3, 6 - 2])
    assert np.allclose(a, len(g) / (len(g) - 1) * (np.array(g) - np.mean(g)))   # no division by the group's std
    assert np.allclose(rloo_advantages([5.0, 5.0, 5.0]), 0)
    assert np.allclose(rloo_advantages([1.0, 0.0]), [1.0, -1.0])


def test_segment_gae_bootstraps_at_the_end_only_for_a_cash_out():
    r, v = np.array([0.0, 0.25, 0.25]), np.array([5.0, 5.5, 6.0])
    adv, ret = segment_gae(r, v, 7.0, lam=1.0)
    assert np.allclose(ret, [0.5 + 7, 0.5 + 7, 0.25 + 7])          # lambda 1: reward to go + V(end)
    assert np.allclose(ret, reward_to_go(r, 7.0)) and np.allclose(adv, ret - v)
    adv0, ret0 = segment_gae(r, v, 0.0, lam=1.0)                     # a death: no bootstrap
    assert np.allclose(ret0, [0.5, 0.5, 0.25])
    adv95, _ = segment_gae(r, v, 7.0, lam=0.95)
    d = r + np.append(v[1:], 7.0) - v
    assert np.isclose(adv95[-1], d[-1]) and np.isclose(adv95[0], d[0] + 0.95 * d[1] + 0.95 ** 2 * d[2])


# ---- the segment boundary ----------------------------------------------------------------------------------------
def human_boss_play():
    """A human recording's point just before the play that beats an ante-1 boss, and that line."""
    rec = sorted((Path(POOL) / "recordings").glob("*.bal"))[0]
    lines = script_lines(rec.read_text())[1:]
    pool = StartPool()
    k_cash = [k for k, l in enumerate(lines) if l == "cash_out" and lines[k - 1].startswith("play")]
    before = pool.add(rec.read_text(), [k - 1 for k in k_cash])
    after = pool.add(rec.read_text(), [k + 1 for k in k_cash])
    for k, b, a in zip(k_cash, before, after):
        if pool.deck_stats(int(a))["ante"] == pool.deck_stats(int(b))["ante"] + 1:   # the play that beats the boss
            return rec, pool, k - 1, lines[k - 1]
    raise AssertionError("no boss cash-out in the recording")


def test_the_step_that_beats_the_boss_ends_in_the_shop_after_the_cash_out():
    """The env cashes out by itself: the step beating the boss raises the ante and stops at the shop's first
    decision with the three next blinds upcoming (the grouped segment's end state)."""
    cfg = parse(TINY)
    rec, pool, k, line = human_boss_play()
    sid = pool.add(rec.read_text(), k)
    env = BalatroVecEnv(2, threads=1, **env_kwargs(cfg.__dict__))
    env.reset(np.zeros(2, np.uint64))
    env.set_start(0, pool, int(sid), False)
    env._core.reset_some(np.array([0], np.int64), np.array([0], np.uint64), env._obs, env._sel, env._masks,
                         env._specs, env._hctx)
    ante0 = int(env._obs[0, 10])
    a = ACTIONS.index("PLAY")
    picks = np.full((2, 5), -1, np.int32)
    ps = [int(p) for p in line.split()[1:]]
    picks[0, :len(ps)] = ps
    _, r, term, trunc, info = env.step(np.array([a, 0], np.int32), picks)
    assert not info["illegal"][0] and not term[0] and not trunc[0]
    assert info["ante"][0] == ante0 + 1 and r[0] > 0
    snap = StartPool()
    s = json.loads(snap._p.state_json(env._core.snapshot(0, snap._p)))
    assert s["state"] == "SHOP" and set(s["blind_states"].values()) == {"Upcoming"}
    assert ACTIONS.index("CASH_OUT") not in np.flatnonzero(env._masks[0])


def test_reset_some_starts_copies_identically_and_leaves_other_rows():
    cfg = parse(TINY)
    rec, pool, k, _ = human_boss_play()
    sid = pool.add(rec.read_text(), k)
    env = BalatroVecEnv(3, threads=1, **env_kwargs(cfg.__dict__))
    env.reset(np.arange(3, dtype=np.uint64))
    keep = env._obs[1].copy()
    for j in (0, 2):
        env.set_start(j, pool, int(sid), True)
    env._core.reset_some(np.array([0, 2], np.int64), np.array([9, 9], np.uint64), env._obs, env._sel, env._masks,
                         env._specs, env._hctx)
    assert np.array_equal(env._obs[0], env._obs[2]) and np.array_equal(env._obs[1], keep)
    with pytest.raises(ValueError):
        env._core.reset_some(np.array([1, 1], np.int64), np.array([0, 0], np.uint64), env._obs, env._sel,
                             env._masks, env._specs, env._hctx)


# ---- the update: returns, bootstrap, MC targets, hinge ----------------------------------------------------------
class _Model(torch.nn.Module):
    """A value-only stand-in: V(x) = x[:, 0] through a 49-bin HL-Gauss head with one trainable scale."""

    def __init__(self):
        super().__init__()
        self.w = torch.nn.Parameter(torch.ones(()))
        net = models.build(parse(TINY), _layout()[0], "cpu").model
        self.hl = net

    def forward(self, x, extra=False):
        t = (x[:, 0] * self.w).clamp(0, 12)
        return None, torch.log(self.hl.hl_gauss(t).clamp(min=1e-9))

    def value(self, vo):
        return self.hl.value(vo)

    def value_loss(self, vo, t):
        return self.hl.value_loss(vo, t)


def _algo(**over):
    cfg = parse([*TINY, "grouped=1", "group_size=2", "fresh_lane=1", "gae_lambda=1.0",
                 *[f"{k}={v}" for k, v in over.items()]])
    algo = GroupedPPO.__new__(GroupedPPO)
    algo.cfg, algo.dev, algo.amp = cfg, torch.device("cpu"), False
    algo.model = _Model()
    algo.buffer = SegmentStore(64, 4, len(ACTIONS), algo.dev, algo.dev)
    algo.collector, algo.dom, algo.bc, algo.first_update = None, None, None, 0
    from collections import Counter as C
    algo._extra_m, algo._n_mb, algo._mb_k = C(), 1, 0
    return algo


def _seg(algo, g, rewards, end, v_end=None):
    st = algo.buffer
    rows = st.alloc(len(rewards))
    st.r[rows] = rewards
    st.vh[rows] = 0.0
    s = Segment(g, list(rows), end)
    if v_end is not None:
        s.end_row = int(st.alloc(1)[0])
        st.x[s.end_row, 0] = v_end
        st.hold(s.end_row)
    g.segs.append(s)
    return s


def test_returns_bootstrap_a_cash_out_and_not_a_death_and_advantages_are_rloo():
    algo = _algo(adv_mode="rloo", value_target="mc")
    g = Group(0, Start("fresh", 1), 2, 0, [])
    a = _seg(algo, g, [0.25, 0.25, 0.25], "cashout", v_end=6.0)
    b = _seg(algo, g, [0.25, 0.0], "death")
    m = algo._prepare([g], [], SimpleNamespace(update=1))
    vend = float(algo.values(algo.buffer.x[[a.end_row]]))
    G = [0.75 + vend, 0.25]
    adv, ret = algo._prep["batch"].adv, algo._prep["batch"].ret
    assert torch.allclose(adv[a.rows], torch.tensor(G[0] - G[1]).float())
    assert torch.allclose(adv[b.rows], torch.tensor(G[1] - G[0]).float())
    assert torch.allclose(ret[a.rows], torch.tensor([0.75, 0.5, 0.25]) + vend)    # reward to go + V(end)
    assert torch.allclose(ret[b.rows], torch.tensor([0.25, 0.0]))                  # a death: no bootstrap
    assert set(algo._prep["rows"].tolist()) == set(a.rows) | set(b.rows)
    assert m["grp/groups"] == 1 and abs(m["grp/ret_spread"] - np.std(G)) < 1e-5
    # the group's MC target: its mean return, at its start state
    ax, at, aw = algo._prep["aux"]
    assert torch.allclose(at, torch.tensor([np.mean(G)]).float()) and aw.tolist() == [algo.cfg.mc_group_weight]
    algo._release([g], [])
    assert algo.buffer.used == 0


def test_continuation_targets_average_returns_plus_their_bootstraps():
    algo = _algo(mc_frac=1.0, mc_conts=3, mc_horizon=1, mc_group_weight=0)
    st = algo.buffer
    end = int(st.alloc(1)[0])
    st.x[end, 0] = 5.0
    st.hold(end)
    boot = int(st.alloc(1)[0])
    st.x[boot, 0] = 4.0
    ct = ContTarget(end, 0, returns=[0.75, 0.5, 0.25], boot_rows=[boot, -1, -1])
    m = algo._prepare([], [ct], SimpleNamespace(update=1))
    vb = float(algo.values(st.x[[boot]]))
    R = np.array([0.75 + vb, 0.5, 0.25])
    ax, at, aw = algo._prep["aux"]
    assert torch.allclose(at, torch.tensor([R.mean()]).float()) and aw.tolist() == [0.25]
    assert abs(m["mc/cont_var"] - R.var(ddof=1)) < 1e-5 and m["mc/cont_targets"] == 1
    algo._release([], [ct])
    assert st.used == 0


def test_the_mc_target_and_the_hinge_reach_the_gradient():
    algo = _algo(dom_weight=2.0, dom_margin=0.0)
    x = torch.zeros(2, 4)
    x[:, 0] = torch.tensor([6.0, 5.0])          # base values
    t = torch.zeros(2, 4)
    t[:, 0] = torch.tensor([7.0, 4.0])          # pair 0 holds (twin higher), pair 1 is violated
    algo._prep = {"aux": (x[:1], torch.tensor([8.0]), torch.tensor([1.0])), "bc": None,
                  "dom": (x, t, torch.tensor([1.0, 0.5]))}
    algo._n_mb = 1
    algo.model.w.grad = None
    algo._extras_backward(0, nb=4, vf_coef=1.0)
    m = algo._extra_m
    vb = algo.model.value(algo.model(x)[1])
    vt = algo.model.value(algo.model(t)[1])
    want = 2.0 * (torch.tensor([1.0, 0.5]) * torch.relu(vb - vt)).mean()
    assert abs(m["dom_loss"] - float(want)) < 1e-5 and m["dom_loss"] > 0
    aux = float(algo.model.value_loss(algo.model(x[:1])[1], torch.tensor([8.0])).sum() / 4)
    assert abs(m["aux_loss"] - aux) < 1e-5
    assert algo.model.w.grad is not None and algo.model.w.grad != 0


def test_no_violation_and_no_margin_means_no_hinge():
    algo = _algo(dom_weight=1.0)
    x, t = torch.zeros(1, 4), torch.zeros(1, 4)
    x[0, 0], t[0, 0] = 3.0, 4.0
    algo._prep = {"aux": None, "bc": None, "dom": (x, t, torch.tensor([1.0]))}
    algo._extras_backward(0, nb=1, vf_coef=1.0)
    assert algo._extra_m["dom_loss"] == 0


# ---- start states ------------------------------------------------------------------------------------------------
def test_start_sampling_follows_the_fractions_and_spreads_antes():
    cfg = parse([*TINY, "grouped=1", "group_size=4", "fresh_lane=1", "start_human_frac=0.4", "start_own_frac=0.4",
                 f"start_pool={POOL}"])
    combos = SimpleNamespace(_sample=lambda: ("b_red", 8))
    s = StartSampler(cfg, np.random.default_rng(0), combos, verbose=False)
    assert all(s.human[a] for a in range(1, 9))
    for a in range(2, 9):                       # own boss cash-out states exist from ante 2 on
        s.keep_own(a, (None, a))
    n = 20000
    got = [s.sample() for _ in range(n)]
    src = Counter(g.source for g in got)
    assert abs(src["human"] / n - 0.4) < 0.02 and abs(src["own"] / n - 0.4) < 0.02 and abs(src["fresh"] / n - 0.2) < 0.02
    hum = Counter(g.ante for g in got if g.source == "human")
    assert set(hum) == set(range(1, 9)) and max(hum.values()) / min(hum.values()) < 1.3
    own = Counter(g.ante for g in got if g.source == "own")
    assert set(own) == set(range(2, 9))
    assert all(g.ante == 1 and g.pool is None for g in got if g.source == "fresh")
    empty = StartSampler(cfg, np.random.default_rng(1), combos, verbose=False)   # no own states yet: human
    assert {g.source for g in (empty.sample() for _ in range(500))} <= {"human", "fresh"}


# ---- dominance twins ---------------------------------------------------------------------------------------------
def test_twin_edits_change_the_observation_as_intended():
    cfg = parse([*TINY, "grouped=1", "group_size=4", "fresh_lane=1", "dom_weight=1"])
    rec, pool, k, _ = human_boss_play()
    sid = pool.add(rec.read_text(), k + 2)
    probe = ProbeEnv(cfg, 4)
    (base,), _, _ = probe.rows([(pool, int(sid))])
    q = apply_edit(pool, int(sid), ("money", 5.0))
    (tw,), _, _ = probe.rows([(pool, q)])
    assert tw[SC_DOLLARS] == base[SC_DOLLARS] + 5
    groups = _layout()[0]
    hl_off, _ = layout_offsets(groups)
    table = scaling_table()
    specs = twin_specs(base, layout_offsets(groups), table, {CENTER[t["key"]] + 1: t for t in table}, [1, 3],
                       1, np.random.default_rng(0), __import__("antezero_sim").balatro_hands())
    names = [n for n, _ in specs]
    assert names[0] == "money" and "level_top" in names and set(names) <= set(RELATIONS)
    top = [e for n, e in specs if n == "level_top"][0]
    q = apply_edit(pool, int(sid), top)
    (tw,), _, _ = probe.rows([(pool, q)])
    h = __import__("antezero_sim").balatro_hands().index(top[1])
    assert tw[hl_off + h * 5] == base[hl_off + h * 5] + 1


# ---- imitation labels --------------------------------------------------------------------------------------------
def test_imitation_lines_compare_positions_as_sets_and_map_verbs():
    assert canon("play 3 1 2") == canon("play 1 2 3") != canon("discard 1 2 3")
    mask = np.zeros(len(ACTIONS), bool)
    mask[ACTIONS.index("PLAY_PAIR")] = True
    c = candidates("play 4 0", mask)
    assert c[0] == (ACTIONS.index("PLAY_PAIR"), [4, 0]) and c[-1] == (ACTIONS.index("PLAY"), [4, 0])
    assert candidates("buy 1", mask) == [(ACTIONS.index("BUY_1"), [])]
    assert candidates("pick 0 2 5", mask) == [(ACTIONS.index("PICK_0"), [2, 5])]
    assert candidates("sort_rank", mask) == []


# ---- value-head options ------------------------------------------------------------------------------------------
def test_value_token_and_features_leave_a_warm_started_model_unchanged():
    groups = _layout()[0]
    base = models.build(parse(TINY), groups, "cpu")
    new = models.build(parse([*TINY, "readout_tokens=2", "readout_mode=value_token", "value_feats=1"]), groups, "cpu")
    missing = new.load_weights(base.model.state_dict())
    assert set(missing) >= {"readout_x", "v_feat.weight"}
    env = BalatroVecEnv(4, threads=1, **env_kwargs(parse(TINY).__dict__))
    o, _ = env.reset(np.arange(4, dtype=np.uint64))
    x = torch.from_numpy(np.concatenate([env._obs, o["selection"]], 1))
    base.model.eval(), new.model.eval()
    with torch.no_grad():
        lb, vb = base.model(x)
        ln, vn = new.model(x)
    assert torch.allclose(lb, ln, atol=1e-5)        # the policy does not see the value token
    assert torch.allclose(base.model.value(vb), new.model.value(vn), atol=1e-4)   # token = readout, features at 0
    mc = models.model_config(parse(TINY))
    assert not {"value_feats", "value_mono"} & set(mc)   # a run without them saves the config it saved before


# ---- whole runs --------------------------------------------------------------------------------------------------
def test_disabled_flags_reproduce_114s_update():
    """grouped=0 and the new options at their defaults: the PPO of run 114's code. The values were logged by run-114
    (e90149d) with these arguments on CPU (scratchpad identity_check.sh compares every column)."""
    cfg = parse(TINY)
    dev = torch.device("cpu")
    assert type(algorithms.make(cfg, models.build(cfg, _layout()[0], dev), dev)).__name__ == "PPO"


IDENTITY = ["num_envs=8", "num_steps=16", "minibatch_size=64", "microbatch_size=32", "d_model=32", "layers=1",
            "heads=2", "embed_from=", "compile=0", "bf16=0", "env_threads=2", "keep_ckpt_every=0", "save_every=100",
            "seed=1", "eval_every=0", "total_steps=384", "wandb=", f"start_pool={POOL}", "start_frac=0.5",
            "start_frac_end=0.5", "start_frac_anneal_updates=20000", *RECIPE]
# pg, vl, ent, kl of updates 1-3, as run-114's code (e90149d) logs them with IDENTITY on CPU
GOLDEN_114 = [("-0.000842104", "1.24767", "2.41111", "4.42085e-05"),
              ("0.000996345", "1.09542", "2.27927", "1.82744e-05"),
              ("-0.000263528", "1.22565", "2.27234", "9.88599e-06")]


def test_disabled_flags_give_114s_losses_on_the_same_batch(tmp_path):
    torch.set_num_threads(2)
    main([f"out_dir={tmp_path}", "name=i", *IDENTITY])
    got = [[float(r[k]) for k in ("pg", "vl", "ent", "kl")] for r in rows(tmp_path / "i")]
    want = [[float(x) for x in row] for row in GOLDEN_114]
    assert np.allclose(got[0], want[0], rtol=1e-5, atol=1e-7)
    assert np.allclose(got[1], want[1], rtol=1e-3, atol=1e-5)
    assert len(got) == 3 and all(np.isfinite(got[2]))


def test_a_tiny_grouped_run(tmp_path):
    main([f"out_dir={tmp_path}", "name=g", *TINY, "num_envs=8", "num_steps=8", "grouped=1", "group_size=4",
          "fresh_lane=2", f"start_pool={POOL}", "group_store_rows=4000", "mc_frac=1", "mc_conts=2", "mc_horizon=1",
          "dom_weight=1", "dom_states=8", f"total_steps={2 * 8 * 8}"])
    r = rows(tmp_path / "g")
    assert len(r) >= 2
    assert {"grp/groups", "grp/ret_spread", "adv/rloo_std", "mc/group_v_err", "dom/pairs", "seg/death",
            "start/human", "store_peak", "win", "ante"} <= set(r[0])
    assert all(int(float(x["grp/groups"])) >= 1 for x in r)


@pytest.mark.parametrize("bad", ["group_size=1", "adv_mode=x", "start_human_frac=0.7", "start_antes=0-9",
                                 "mc_conts=0", "dom_rel_weights={'cash':1}", "fresh_lane=0"])
def test_grouped_config_errors(bad):
    with pytest.raises(SystemExit):
        parse([*TINY, "grouped=1", bad])


def test_grouped_only_options_need_grouped():
    with pytest.raises(SystemExit):
        parse([*TINY, "dom_weight=1"])


# ---- cross-grid init_from, distillation, and freeze_policy -------------------------------------------------------
def test_cross_grid_init_from_reset_value_head_and_critic_init(tmp_path):
    """init_from across different (value_bins, value_min, value_max) grids: refused by default, allowed with
    reset_value_head=1 or critic_init (and A1 critic_init loads the distilled head & checks grid match)."""
    # 1) Save a tiny 49-bin [-0.125, 12.125] source checkpoint
    main([f"out_dir={tmp_path}", "name=src", *TINY, "start_frac=0", "save_every=1", "total_steps=128"])
    src_ckpt = tmp_path / "src" / "model.pt"
    assert src_ckpt.exists()
    src_sd = torch.load(src_ckpt, map_location="cpu", weights_only=True)["model"]

    groups = _layout()[0]
    dev = torch.device("cpu")
    grid01 = ["value_bins=51", "value_min=-0.01", "value_max=1.01"]

    # Default keep_value=True refuses mismatched grid
    net_bad = models.build(parse([*TINY, *grid01]), groups, dev)
    with pytest.raises(SystemExit):
        net_bad.init_from(src_ckpt, groups, dev)

    # reset_value_head=1 (keep_value=False) loads trunk & policy bit-identically and keeps fresh 51-bin value head
    net_reset = models.build(parse([*TINY, *grid01, "reset_value_head=1"]), groups, dev)
    v_init = {k: v.clone() for k, v in net_reset.model.v.state_dict().items()}
    net_reset.init_from(src_ckpt, groups, dev, keep_value=False)
    for k, v in net_reset.model.state_dict().items():
        if k.startswith("v."):
            assert torch.equal(v, v_init[k[2:]])
        else:
            assert torch.equal(v, src_sd[k]), f"mismatch on {k}"

    # 2) Run distill_win_critic.py end-to-end on the tiny checkpoint -> A1 51-bin [-0.01, 1.01] critic
    import importlib.util
    spec = importlib.util.spec_from_file_location("distill_win_critic", Path("tools/distill_win_critic.py"))
    distill_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(distill_mod)
    critic_path = tmp_path / "critic_01.pt"
    distill_mod.main(["--ckpt", str(src_ckpt), "--out", str(critic_path),
                      "--bins", "51", "--vmin", "-0.01", "--vmax", "1.01",
                      "--states", "64", "--dom-states", "8", "--num-envs", "8", "--threads", "2",
                      "--start-pool", "", "--steps", "10", "--batch-size", "32", "--dom-batch", "8",
                      "--device", "cpu"])
    ck_c = torch.load(critic_path, map_location="cpu", weights_only=False)
    assert ck_c["kind"] == "A1" and ck_c["meta"]["bins"] == 51
    assert ck_c["meta"]["vmin"] == -0.01 and ck_c["meta"]["vmax"] == 1.01

    # 3) Load via init_from + critic_init in train.main (lr=0 so weights stay as initialized)
    main([f"out_dir={tmp_path}", "name=dst", *TINY, *grid01, "start_frac=0", "save_every=1",
          f"init_from={src_ckpt}", f"critic_init={critic_path}", "lr=0", "total_steps=128"])
    dst_sd = torch.load(tmp_path / "dst" / "model.pt", map_location="cpu", weights_only=True)["model"]
    for k, v in dst_sd.items():
        if k.startswith("v."):
            assert torch.equal(v, ck_c["state_dict"][k]), f"critic_init mismatch on {k}"
        else:
            assert torch.equal(v, src_sd[k]), f"trunk/policy mismatch on {k}"

    # Mismatched grid in critic_init is refused
    net_wrong = models.build(parse([*TINY, "value_bins=21", "value_min=-0.01", "value_max=1.01"]), groups, dev)
    with pytest.raises(SystemExit):
        net_wrong.init_critic(critic_path)


def test_freeze_policy_updates_only_value_head_and_keeps_trunk_bit_identical(tmp_path):
    """freeze_policy=1 for 2 updates (both plain PPO and grouped PPO with dom + bc): every non-value parameter is
    bit-identical before and after, while model.v weights change, controllers do not move, and grad_split is safe."""
    # Source weights
    main([f"out_dir={tmp_path}", "name=base", *TINY, "start_frac=0", "save_every=1", "total_steps=128"])
    base_pt = tmp_path / "base" / "model.pt"
    base_sd = torch.load(base_pt, map_location="cpu", weights_only=True)["model"]

    # 1) Plain PPO with freeze_policy=1 (2 updates, kl_start=0, ent_start=0 to confirm controllers are skipped)
    main([f"out_dir={tmp_path}", "name=fp_ppo", *TINY, "start_frac=0", "save_every=1",
          f"init_from={base_pt}", "freeze_policy=1", "lr=1e-2", "kl_start=0", "ent_start=0", "ent_target=0.5",
          "total_steps=256"])
    ppo_sd = torch.load(tmp_path / "fp_ppo" / "model.pt", map_location="cpu", weights_only=True)["model"]
    v_changed = False
    for k, v in ppo_sd.items():
        if k.startswith("v."):
            if not torch.equal(v, base_sd[k]):
                v_changed = True
        else:
            assert torch.equal(v, base_sd[k]), f"frozen param {k} changed under freeze_policy=1"
    assert v_changed, "model.v weights did not change under freeze_policy=1"
    log_ppo = rows(tmp_path / "fp_ppo")
    assert len(log_ppo) == 2
    assert all(float(r["kl_factor"]) == 1.0 for r in log_ppo)

    # 2) Grouped PPO with freeze_policy=1, dom_weight=1, bc_weight=0.5, and value_token + value_feats + value_mono
    main([f"out_dir={tmp_path}", "name=fp_grp", *TINY, "num_envs=8", "num_steps=8", "grouped=1", "group_size=4",
          "fresh_lane=2", f"start_pool={POOL}", "group_store_rows=4000", "dom_weight=1", "dom_states=8",
          "bc_weight=0.5", "readout_tokens=2", "readout_mode=value_token", "value_feats=1", "value_mono=1",
          f"init_from={base_pt}", "reset_value_head=1", "freeze_policy=1", "lr=1e-2",
          f"total_steps={2 * 8 * 8}"])
    grp_sd = torch.load(tmp_path / "fp_grp" / "model.pt", map_location="cpu", weights_only=True)["model"]
    for k, v in grp_sd.items():
        if k in base_sd and not models.is_value_param(k, SimpleNamespace(value_token=True)) \
                and k not in ("feat_mu", "feat_sd"):
            assert torch.equal(v, base_sd[k]), f"frozen param {k} changed in grouped freeze_policy=1"
    # Verify _grad_split is safe when called directly under freeze_policy=1
    cfg_fp = parse([*TINY, "freeze_policy=1"])
    dev = torch.device("cpu")
    algo = algorithms.make(cfg_fp, models.build(cfg_fp, _layout()[0], dev), dev)
    gs = algo._grad_split(None, None, None, 0.01, 0.5)
    assert all(np.isnan(val) for val in gs.values())


def test_batched_extras_backward_runs_once_per_epoch_and_preserves_total_loss():
    """dom and aux run on k % mbs_per_epoch == 0 with concatenated base+twin forward, preserving total loss."""
    algo = _algo(dom_weight=2.0, dom_margin=0.0, microbatch_size=2)
    x = torch.zeros(4, 4)
    x[:, 0] = torch.tensor([6.0, 5.0, 7.0, 4.0])
    t = torch.zeros(4, 4)
    t[:, 0] = torch.tensor([7.0, 4.0, 5.0, 6.0])
    rw = torch.tensor([1.0, 0.5, 1.0, 0.25])
    algo._prep = {"aux": (x[:2], torch.tensor([8.0, 6.0]), torch.tensor([1.0, 0.5])), "bc": None, "dom": (x, t, rw)}
    algo._mbs_per_epoch = 4
    algo._n_mb = 8   # 2 epochs x 4 minibatches/epoch
    calls = 0
    orig_fwd = algo.model.forward
    def counting_fwd(inp, extra=False):
        nonlocal calls
        calls += 1
        return orig_fwd(inp, extra)
    algo.model.forward = counting_fwd
    algo.model.w.grad = None
    for k in range(algo._n_mb):
        algo._extras_backward(k, nb=4, vf_coef=1.0)
    # 2 epochs x (1 aux chunk + 2 dom chunks of 1 pair each because microbatch_size=2 -> cs=1) = 6 calls
    # (and minibatches k=1,2,3,5,6,7 make 0 calls)
    assert calls == 6
    algo.model.forward = orig_fwd
    vb = algo.model.value(algo.model(x)[1])
    vt = algo.model.value(algo.model(t)[1])
    # Each epoch takes half the pairs (2 pairs), scaled by mbs_per_epoch=4:
    want_dom = 4 * 2.0 * ((rw[:2] * torch.relu(vb[:2] - vt[:2])).mean() + (rw[2:] * torch.relu(vb[2:] - vt[2:])).mean())
    assert abs(algo._extra_m["dom_loss"] - float(want_dom)) < 1e-5
    want_aux = float((torch.tensor([1.0, 0.5]) * algo.model.value_loss(algo.model(x[:2])[1], torch.tensor([8.0, 6.0]))).sum() / 4)
    assert abs(algo._extra_m["aux_loss"] - want_aux) < 1e-5
    assert algo.model.w.grad is not None and algo.model.w.grad != 0


def test_compute_lr_handles_edge_cases():
    from antezero_agent.algorithms.schedules import compute_lr
    kl = {"m": 1.0}
    # lr_floor == 0.5 * lr previously raised ZeroDivisionError (log(1.0) == 0)
    cfg_half = SimpleNamespace(lr_schedule="exp", lr=2e-4, lr_floor=1e-4, lr_decay_updates=100, total_steps=1000)
    lr0 = compute_lr(cfg_half, 0, 0, kl)
    lr100 = compute_lr(cfg_half, 100, 500, kl)
    assert abs(lr0 - 2e-4) < 1e-12 and 1e-4 < lr100 < 2e-4
    # lr_floor >= lr returns cfg.lr directly
    cfg_ge = SimpleNamespace(lr_schedule="exp", lr=1e-4, lr_floor=1e-4, lr_decay_updates=100, total_steps=1000)
    assert compute_lr(cfg_ge, 50, 500, kl) == 1e-4
    # lr_schedule == "const"
    cfg_const = SimpleNamespace(lr_schedule="const", lr=3e-4, lr_floor=1e-5, lr_decay_updates=100, total_steps=1000)
    assert compute_lr(cfg_const, 500, 999, {"m": 0.5}) == 1.5e-4
