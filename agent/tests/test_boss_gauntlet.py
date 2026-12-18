"""The boss gauntlet (config boss_gauntlet; sim/src/balatro/gauntlet.rs): the GAE lambda cut at each trial fight's end
(RolloutBuffer.gae, AnnealBuffer.gae_heads), the env's fight features and step info, the model's fight input (starts as
the model without), the replay of a gauntlet game in a single env, the stats, the config checks, and a tiny run."""
import csv
from pathlib import Path

import numpy as np
import pytest
import torch
from test_anneal import TINY
from test_critic_stream import POLICY_OUTS

from antezero_agent import models
from antezero_agent.algorithms.anneal import AnnealBuffer
from antezero_agent.algorithms.rollout import RolloutBuffer
from antezero_agent.config import as_dict, parse
from antezero_agent.curriculum.start_points import load_pool
from antezero_agent.env import (FIGHT_LEN, FINAL_BOSSES, SEL_FEATURES, BalatroEnv, BalatroVecEnv, env_kwargs,
                                filter_kwargs, gauntlet_kwargs)
from antezero_agent.logging.trackers import GauntletStats
from antezero_agent.train import main

CPU = torch.device("cpu")
POOL = Path(__file__).resolve().parents[1] / "pools" / "human_wrg_v1"
ON = ["hide_final_boss=1", "boss_gauntlet=1"]


# ---- the GAE cut -----------------------------------------------------------------------------------------------------

def _filled(buf, T, E, seed):
    g = torch.Generator().manual_seed(seed)
    buf.r.copy_(torch.randn(T, E, generator=g))
    buf.v.copy_(torch.randn(buf.v.shape, generator=g))
    buf.d.copy_((torch.rand(T, E, generator=g) < 0.1).float())
    return g


def _reference_gae(r, v, d, last_v, gamma, lam):
    """GAE as it was before the cut (the off path must equal it bit for bit)."""
    T = r.shape[0]
    adv = torch.zeros_like(r)
    g = torch.zeros_like(r[0])
    for t in reversed(range(T)):
        nv = last_v if t == T - 1 else v[t + 1]
        nd = 1 - d[t]
        delta = r[t] + gamma * nv * nd - v[t]
        g = delta + gamma * lam * nd * g
        adv[t] = g
    return adv


def test_gae_without_cuts_is_unchanged():
    T, E = 12, 5
    buf = RolloutBuffer(T, E, 3, 4, CPU, CPU)
    _filled(buf, T, E, 0)
    last_v = torch.randn(E)
    ref = _reference_gae(buf.r, buf.v, buf.d, last_v, 0.99, 0.95)
    buf.store_cut(3, np.zeros(E, bool))   # (no fight end: nothing is kept)
    assert buf.cut is None
    b = buf.gae(last_v, 0.99, 0.95)
    assert torch.equal(b.adv, ref.reshape(-1))


@pytest.mark.parametrize("anneal", [False, True])
def test_a_fight_end_stops_the_lambda_trace(anneal):
    """With the flag at step k, the advantages up to k do not depend on the rewards after k (the bootstrap V(s_k+1)
    stays); without it they do."""
    T, E, k = 10, 4, 5
    gamma, lam = 0.99, 0.95

    def adv(cut, bump):
        if anneal:
            buf = AnnealBuffer(T, E, 3, 4, CPU, CPU)
            g = _filled(buf, T, E, 1)
            buf.r01.copy_(torch.rand(T, E, generator=g))
            buf.r01[k + 1:] += bump
            last_v = torch.randn(E, 2, generator=g)
        else:
            buf = RolloutBuffer(T, E, 3, 4, CPU, CPU)
            g = _filled(buf, T, E, 1)
            last_v = torch.randn(E, generator=g)
        buf.d.zero_()
        buf.r[k + 1:] += bump
        if cut:
            buf.store_cut(k, np.array([True, True, False, False]))
        b = buf.gae_heads(last_v, torch.zeros(0, 1), (gamma, gamma), lam) if anneal else buf.gae(last_v, gamma, lam)
        assert buf.cut is None, "the flags are used once"
        return b.adv.reshape(T, E, -1)

    a0, a1 = adv(True, 0.0), adv(True, 3.0)
    assert torch.equal(a0[:k + 1, :2], a1[:k + 1, :2]), "cut: fight k's advantages ignore fight k+1's rewards"
    assert not torch.equal(a0[:k + 1, 2:], a1[:k + 1, 2:]), "uncut envs still carry the trace"
    b0, b1 = adv(False, 0.0), adv(False, 3.0)
    assert not torch.equal(b0[:k + 1, :2], b1[:k + 1, :2])
    # at the cut step the advantage is the one-step TD error, bootstrapped from V(s_k+1)
    assert torch.equal(a0[k + 1:], b0[k + 1:])


# ---- the env ---------------------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def ante8():
    pool, pts = load_pool(POOL, ante_min=8, ante_max=8, verbose=False)
    pts = [p for p in pts if p["tags"]["state"] == "SHOP"]
    assert len(pts) >= 8
    return pool, pts


def _vec(ante8, n, **opts):
    env = BalatroVecEnv(n, threads=1, hide_final_boss=True, endless_ante=16, **opts)
    pool, pts = ante8
    for i in range(n):
        env.set_start(i, pool, pts[i % len(pts)]["sid"], reseed=False)
    return env


def _play(env, steps, seed=0):
    """Random legal play; the step infos and the selection features before each step."""
    o, info = env.reset(np.arange(env.n, dtype=np.uint64) + 7)
    g = np.random.default_rng(seed)
    out = []
    for _ in range(steps):
        m = info["action_mask"]
        a = np.array([g.choice(np.flatnonzero(row)) for row in m], np.int32)
        sel = o["selection"].copy()
        o, r, term, trunc, info = env.step(a, reset_seeds=np.full(env.n, 999, np.uint64))
        out.append((sel, a, r, term | trunc, {k: np.array(v) for k, v in info.items()}))
    return out


def test_the_gauntlet_in_the_env(ante8):
    n = 8
    env = _vec(ante8, n, fight_obs=True, boss_gauntlet=True, gauntlet_each=0.2, gauntlet_combo=0.5)
    assert env.sel_size == len(SEL_FEATURES) + FIGHT_LEN
    steps = _play(env, 400)
    ends = sum(int(s[4]["fight_end"].sum()) for s in steps)
    assert ends > 0, "trial fights end"
    per_game = np.zeros(n)
    left_seen = set()
    for sel, _, _, done, info in steps:
        assert sel.shape == (n, env.sel_size)
        fight = sel[:, len(SEL_FEATURES):]
        onehot = fight[:, :-1]
        assert set(np.unique(onehot.sum(1))) <= {0.0, 1.0}
        left_seen |= set(np.round(fight[onehot.sum(1) == 1, -1] * 5).astype(int).tolist())
        assert not (info["fight_end"] & done).any(), "a trial fight's end is not an episode's end"
        assert (info["fight_boss"][info["fight_end"]] >= 0).all()
        per_game += info["win01"]
        assert (per_game <= 1 + 1e-6).all(), "a game's 0/1 return stays within [0, 1]"
        per_game[done] = 0
    assert {5, 4} <= left_seen, "the fights-left feature counts down"


def test_off_the_env_is_the_one_without(ante8):
    a = _vec(ante8, 4)
    b = _vec(ante8, 4, boss_gauntlet=False)
    assert a.sel_size == len(SEL_FEATURES)
    for (sa, aa, ra, da, ia), (sb, ab, rb, db, ib) in zip(_play(a, 120), _play(b, 120)):
        assert np.array_equal(sa, sb) and np.array_equal(ra, rb) and np.array_equal(da, db)
        assert np.array_equal(ia["win01"], ia["won_now"].astype(np.float32))
        assert not ia["fight_end"].any() and (ia["fight_boss"] < 0).all()


def _replay_pair(pool, sid, seed):
    """A random-play game of a start point in a vec env and the same actions in a single env (asserting their
    observations and fights agree); the fights' bosses and the single env's script."""
    opts = dict(hide_final_boss=True, endless_ante=16, boss_gauntlet=True, fight_obs=True)
    vec = BalatroVecEnv(1, threads=1, **opts)
    vec.set_start(0, pool, sid, reseed=False)
    one = BalatroEnv(record=True, **opts)
    one.set_start(pool, sid, reseed=False)
    o, info = vec.reset(np.array([7], np.uint64))
    o1, _ = one.reset(seed=7)
    g = np.random.default_rng(seed)
    fights = []
    for _ in range(4000):
        assert np.array_equal(o["selection"][0], o1["selection"])
        a = int(g.choice(np.flatnonzero(info["action_mask"][0])))
        picks = [0] if a in (0, 1) else []   # (play / discard one card)
        cards = np.array([picks + [-1] * (5 - len(picks))], np.int32)
        o, _, term, trunc, info = vec.step(np.array([a], np.int32), cards, reset_seeds=np.array([7], np.uint64))
        o1, _, t1, tr1, i1 = one.step((a, picks))
        assert int(info["fight_boss"][0]) == int(i1["fight_boss"])
        if i1["fight_boss"] >= 0:
            fights.append(int(i1["fight_boss"]))
        if term[0] or trunc[0]:
            assert t1 or tr1
            break
    return fights, one.script()


def test_a_gauntlet_game_replays_in_a_single_env(ante8):
    """The single env (BestGames' and the target replays' replays) plays a vec env game's actions to the same
    fights: the order comes from the reset seed, as in the vec env."""
    pool, pts = ante8
    played = [_replay_pair(pool, p["sid"], k) for k, p in enumerate(pts[:8])]
    assert any(len(f) >= 2 for f, _ in played), "random play reaches the gauntlet in some game"
    for fights, script in played:
        # (A started gauntlet with fewer than 6 fights reported has one in play: the random play can stall in any
        # fight, even the first, e.g. on Cerulean Bell's forced card.)
        started = "dbg_fight" in script
        assert script.count("dbg_fight") == (len(fights) + 1 if started and len(fights) < 6 else len(fights))


# ---- the model -------------------------------------------------------------------------------------------------------

def test_the_fight_input_starts_at_zero(ante8):
    env = _vec(ante8, 6, fight_obs=True, boss_gauntlet=True)
    o, _ = env.reset(np.arange(6, dtype=np.uint64))
    x = torch.cat([torch.from_numpy(env.obs_buffer), torch.from_numpy(o["selection"])], 1)
    x[:, -FIGHT_LEN:] = torch.rand(6, FIGHT_LEN)   # (any fight features)
    nets = []
    for on in (False, True):
        cfg = parse([*TINY, "value_bins=64", *(ON if on else [])])
        torch.manual_seed(0)
        nets.append(models.build(cfg, env.groups, CPU))
    off, on = nets
    assert on.model.n_fight == FIGHT_LEN and on.model.fight_in.weight.abs().sum() == 0
    assert filter_kwargs(on.model) == {"fight_obs": True} and filter_kwargs(off.model) == {}
    sd_off = off.model.state_dict()
    assert all(torch.equal(v, sd_off[k]) for k, v in on.model.state_dict().items() if not k.startswith("fight_in."))
    with torch.no_grad():
        a = off.model(x[:, :-FIGHT_LEN], extra=True)
        b = on.model(x, extra=True)
    for i in POLICY_OUTS + (1,):
        assert torch.equal(a[i], b[i]), i
    # the fight features reach the policy and the value once the weights move
    with torch.no_grad():
        on.model.fight_in.weight.normal_()
        c = on.model(x, extra=True)
    # (the policy's readout and token states, which its heads read; the logits' zero-init heads ignore them at first)
    assert not torch.equal(a[6], c[6]) and not torch.equal(a[2], c[2]) and not torch.equal(a[1], c[1])


# ---- config, kwargs and stats ----------------------------------------------------------------------------------------

def test_config_and_kwargs():
    with pytest.raises(SystemExit):
        parse([*TINY, "boss_gauntlet=1"])   # needs hide_final_boss
    with pytest.raises(SystemExit):
        parse([*TINY, *ON, "gauntlet_each=0", "gauntlet_combo=0"])
    with pytest.raises(SystemExit):
        parse([*TINY, *ON, "double_buffer=1"])
    off, on = as_dict(parse(TINY)), as_dict(parse([*TINY, *ON]))
    assert gauntlet_kwargs(off) == {} and "fight_obs" not in env_kwargs(off)
    assert gauntlet_kwargs(on) == {"boss_gauntlet": True, "gauntlet_each": 0.2, "gauntlet_combo": 0.5}
    assert env_kwargs(on)["fight_obs"] is True and "boss_gauntlet" not in env_kwargs(on)
    assert models.model_config(parse([*TINY, *ON]))["fight_obs"] is True
    assert "fight_obs" not in models.model_config(parse(TINY))


def test_gauntlet_stats():
    s = GauntletStats(FINAL_BOSSES)
    combo = FINAL_BOSSES.index("combo")
    info = {"fight_boss": np.array([combo, 0, -1]), "fight_won": np.array([True, False, False]),
            "fight_end": np.array([True, False, False]), "gauntlet_score": np.array([0.0, 0.7, 0.0], np.float32),
            "gauntlet_steps": np.array([0, 40, 0], np.int32)}
    s.step(info)
    row = s.row()
    assert row["gauntlet/win_combo"] == 1.0 and row["gauntlet/win_acorn"] == 0.0
    assert np.isnan(row["gauntlet/win_bell"])
    assert row["gauntlet/score"] == pytest.approx(0.7) and row["gauntlet/extra_steps"] == 40
    assert row["gauntlet/done"] == 1 and s.row()["gauntlet/done"] == 0


def test_tiny_run(tmp_path):
    """An anneal run with the gauntlet from ante-8 pool starts: the gauntlet's columns are logged."""
    main([f"out_dir={tmp_path}", "name=g", *TINY, "value_bins=64", *ON, "anneal=1", "anneal_end=2",
          "reward_mode=best_score", "endless_ante=16", "num_envs=16", "num_steps=64", "minibatch_size=256",
          f"total_steps={3 * 16 * 64}", f"start_pool={POOL}", "start_frac=1", "start_ante_min=8",
          "start_antes=8"])
    rows = list(csv.DictReader(open(tmp_path / "g" / "log.csv")))
    assert len(rows) == 3
    for k in ("gauntlet/win_combo", "gauntlet/score", "gauntlet/extra_steps", "gauntlet/done"):
        assert k in rows[0], k
    assert sum(int(r["gauntlet/done"]) for r in rows) > 0
