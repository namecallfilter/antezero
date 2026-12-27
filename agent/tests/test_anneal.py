"""The anneal (config anneal=1, algorithms/anneal.py, curriculum.AnnealPlan): the schedule, the per-game draws, the
two value heads' returns (the 0/1 head's terminal win and post-win mask, the source head's truncation bootstrap at a
trainer stop), the advantage mix, the collector's stops, checkpoints without the extra head, and a tiny run."""
import csv

import numpy as np
import pytest
import torch

from antezero_agent import models
from antezero_agent.algorithms.anneal import AnnealBuffer, AnnealSteps, combine_adv, masked_norm
from antezero_agent.algorithms.ppo import PPO
from antezero_agent.algorithms.rollout import RolloutBuffer
from antezero_agent.config import parse
from antezero_agent.curriculum import AnnealPlan, Curriculum
from antezero_agent.env import DECKS, BalatroEnv, make_vec_env
from antezero_agent.train import main

TINY = ["num_envs=8", "num_steps=16", "minibatch_size=64", "microbatch_size=32", "d_model=32", "layers=1", "heads=2",
        "embed_from=", "compile=0", "bf16=0", "env_threads=2", "keep_ckpt_every=0", "save_every=100", "seed=1",
        "eval_every=0"]
# the source of the user's arm: best_score on White / Red / Green with Endless Mode, the human_wrg_v1 pool at 20%
SRC_BEST = ["reward_mode=best_score", "endless_ante=16", "all_stakes=1", "stakes=1,2,3", "value_bins=64",
            "value_min=-1", "value_max=15", "start_pool=pools/human_wrg_v1", "start_frac=0.2"]
# a run-114-like source: 0.25 per blind / 6 for the win, no Endless, Gold (Black, Plasma 2x), doc_human_gold_v1 at 50%
SRC_114 = ["reward_mode=blinds", "reward_blind=0.25", "reward_win=6", "win_log=0", "reward_skip_deferred=1",
           "endless_ante=8", "value_bins=49", "value_min=-0.125", "value_max=12.125",
           "start_pool=pools/doc_human_gold_v1", "start_frac=0.5", "start_frac_end=0.5",
           "start_frac_anneal_updates=1"]
GOLD_117E = {"default": [0, 0, 0, 0, 0, 0, 0, 1], "b_black": [0, 0, 0, 0, 0, 0, 0, 2],
             "b_plasma": [0, 0, 0, 0, 0, 0, 0, 2]}
# the target of 117e: Gold, 0/1 win, doc_human_gold_v1 at 50% (117e's fresh-game weights: Black / Plasma 2x)
TGT_117E = ["anneal=1", f"tgt_combo_weights={GOLD_117E!r}", "tgt_start_pool=pools/doc_human_gold_v1",
            "tgt_start_frac=0.5"]


def cfg_of(*args):
    return parse([*TINY, "value_bins=64", *args])


# ---- schedule --------------------------------------------------------------------------------------------------------

def test_alpha_schedule():
    c = cfg_of("anneal=1", "anneal_start=10", "anneal_end=20")
    assert [c.alpha_at(u) for u in (0, 9, 10, 15, 20, 99)] == [0, 0, 0, 0.5, 1, 1]
    c = cfg_of("anneal=1", "anneal_start=10", "anneal_end=20", "anneal_shape=cosine")
    assert c.alpha_at(15) == pytest.approx(0.5) and c.alpha_at(12) == pytest.approx(0.5 - 0.5 * np.cos(0.2 * np.pi))
    assert cfg_of("anneal=1").alpha_at(0) == 1.0   # start == end == 0: the target from the first update
    assert cfg_of("anneal=0", "anneal_start=10", "anneal_end=20").alpha_at(15) == 0.0
    assert cfg_of(*SRC_BEST, "anneal=1").anneal_endless_mode() == "prob"
    assert cfg_of(*SRC_114, "anneal=1").anneal_endless_mode() == "off"
    with pytest.raises(SystemExit):
        cfg_of("anneal=1", "double_buffer=1")
    with pytest.raises(SystemExit):
        cfg_of("anneal=1", "anneal_start=5", "anneal_end=2")


# ---- per-game draws --------------------------------------------------------------------------------------------------

def _plan(*args, E=4000, update=0):
    cfg = cfg_of(*args)
    p = AnnealPlan(cfg, E, update)
    p.start()
    return p


@pytest.mark.parametrize("alpha_update", [0, 3, 5, 8, 10])
def test_draw_proportions_match_alpha(alpha_update):
    p = _plan(*SRC_BEST, "anneal=1", "anneal_start=0", "anneal_end=10", "anneal_adv=per_game", update=alpha_update)
    a, E = alpha_update / 10, 4000
    tol = 4.5 * np.sqrt(max(a * (1 - a), 1e-9) / E) + 1e-9
    assert abs(p.tgt_cur.mean() - a) <= tol
    assert abs(p.win_cur.mean() - a) <= tol
    # the environment and the reward draws are independent (the stake does not tell the reward)
    both = (p.tgt_cur & p.win_cur).mean()
    assert abs(both - a * a) <= tol
    # a 0/1 game always stops at the win; a source game continues into Endless with probability 1 - alpha
    assert (p.stop_cur[p.win_cur] == 8).all()
    src = ~p.win_cur
    if src.sum() > 100:
        cont = (p.stop_cur[src] == 0).mean()
        assert abs(cont - (1 - a)) <= 4.5 * np.sqrt(max(a * (1 - a), 1e-9) / src.sum()) + 1e-9


@pytest.mark.parametrize("alpha_update", [0, 4, 10])
def test_endless_continuation_rate_blend(alpha_update):
    p = _plan(*SRC_BEST, "anneal=1", "anneal_start=0", "anneal_end=10", update=alpha_update)
    a = alpha_update / 10
    assert not p.win_cur.any()   # blend: no per-game reward
    cont = (p.stop_cur == 0).mean()
    assert abs(cont - (1 - a)) <= 4.5 * np.sqrt(max(a * (1 - a), 1e-9) / 4000) + 1e-9
    assert set(np.unique(p.stop_cur)) <= {0, 8}


def test_endless_cap_and_off_and_no_endless_source():
    cap = lambda u: set(np.unique(_plan(*SRC_BEST, "anneal=1", "anneal_end=8", "anneal_endless=cap",   # noqa: E731
                                        "anneal_endless_cap_max=4", E=50, update=u).stop_cur))
    assert cap(0) == {12} and cap(4) == {10} and cap(8) == {8}   # K = round((1 - alpha) * 4) endless antes
    off = lambda u: set(np.unique(_plan(*SRC_BEST, "anneal=1", "anneal_end=8", "anneal_endless=off",   # noqa: E731
                                        E=50, update=u).stop_cur))
    assert off(0) == {0} and off(4) == {0} and off(8) == {8}
    # a source without Endless Mode: the env ends every game at the win itself
    assert not _plan(*SRC_114, *TGT_117E, "anneal_end=8", E=50, update=4).stop_cur.any()


def test_curriculum_target_combos_and_pools():
    """alpha = 1: every game is the target's (Gold, the target pool); alpha = 0: every game is the source's."""
    for alpha_args, want in ((["anneal_start=0", "anneal_end=0"], "tgt"), (["anneal_start=99", "anneal_end=100"], "src")):
        cfg = cfg_of(*SRC_BEST, "anneal=1", "tgt_stakes=8", "tgt_start_pool=pools/doc_human_gold_v1",
                     "tgt_start_frac=0.5", "num_envs=64", *alpha_args)
        env = make_vec_env(cfg)
        plan = Curriculum(cfg, env, 0, None)
        plan.start()
        env.reset()
        plan.after_reset()
        pool = plan.starts
        fresh = pool.nxt < 0
        stakes = {plan.combos.nxt[i][1] for i in range(64) if fresh[i]}
        if want == "tgt":
            assert plan.anneal.tgt_nxt.all() and pool.nxt_tgt.all() and stakes == {8}
            assert 0.3 < (~fresh).mean() < 0.7
            assert plan.eval_combos() == [(d, 8) for d in DECKS]
        else:
            assert not plan.anneal.tgt_nxt.any() and not pool.nxt_tgt.any() and stakes <= {1, 2, 3}
            assert (~fresh).mean() < 0.45


def test_deck_and_stake_are_in_the_observation():
    for d, s in (("b_red", 1), ("b_blue", 8), ("b_plasma", 3)):
        o, _ = BalatroEnv(deck=d, stake=s).reset(seed=5)
        assert o["scalars"].reshape(-1)[37] == s and o["scalars"].reshape(-1)[38] > 0


# ---- returns ---------------------------------------------------------------------------------------------------------

def _buffer(T=6, E=3):
    return AnnealBuffer(T, E, 4, 3, torch.device("cpu"), torch.device("cpu"))


def test_source_head_equals_plain_gae_without_stops():
    torch.manual_seed(0)
    T, E = 7, 5
    ab, rb = _buffer(T, E), RolloutBuffer(T, E, 4, 3, torch.device("cpu"), torch.device("cpu"))
    ab.v.copy_(torch.randn(T, E, 2))
    rb.v.copy_(ab.v[..., 0])
    r, d = torch.randn(T, E), (torch.rand(T, E) < 0.2).float()
    for b in (ab, rb):
        b.r.copy_(r)
        b.d.copy_(d)
    last = torch.randn(E, 2)
    b1 = ab.gae_heads(last, torch.zeros(0), (0.99, 1.0), 0.95)
    b0 = rb.gae(last[:, 0], 0.99, 0.95)
    assert torch.allclose(b1.adv[:, 0], b0.adv) and torch.allclose(b1.ret[:, 0], b0.ret)


def test_win_head_terminal_at_win_and_post_win_masked():
    """One env: steps 0-2 before the win, step 2 wins (Endless goes on), steps 3-5 past it, the game ends at 5."""
    b = _buffer(T=6, E=1)
    b.v[..., 0] = 0.5
    b.v[..., 1] = torch.tensor([0.2, 0.3, 0.4, 9.0, 9.0, 9.0])[:, None]
    won_now = np.array([0, 0, 1, 0, 0, 0], bool)
    done = np.array([0, 0, 0, 0, 0, 1], bool)
    before = False
    for t in range(6):
        b.store_anneal(t, won_now[t:t + 1], (done | won_now)[t:t + 1], np.array([not before]), np.array([0]))
        before = (before or won_now[t]) and not done[t]
    b.d[:, 0] = torch.from_numpy(done.astype(np.float32))
    b.r[5, 0] = 3.0   # the source reward arrives at the end of Endless
    out = b.gae_heads(torch.tensor([[7.0, 7.0]]), torch.zeros(0), (1.0, 1.0), 1.0)
    assert out.valid[:, 1].tolist() == [True, True, True, False, False, False]
    assert out.valid[:, 0].all()
    assert out.ret[:3, 1].tolist() == pytest.approx([1.0, 1.0, 1.0])   # the win: return 1, terminal (lam 1, gamma 1)
    assert out.ret[:, 0].tolist() == pytest.approx([3.0] * 6)          # the source head sees the post-win reward
    assert out.vw[:, 1].tolist() == pytest.approx([2.0, 2.0, 2.0, 0, 0, 0])   # per-head mean over its valid rows
    assert out.vw[:, 0].tolist() == pytest.approx([1.0] * 6)


def test_trainer_stop_is_a_truncation_for_the_source_head():
    """A game stopped at the win (the env would play on): the source head bootstraps from its value of the state
    after the stop (no zero terminal); the 0/1 head ends with return 1."""
    b = _buffer(T=4, E=2)
    b.v[..., 0] = 1.0
    b.v[..., 1] = 0.5
    for t in range(4):
        won = np.array([t == 1, False])
        b.store_anneal(t, won, won, np.array([t <= 1, True]), np.array([1, 0]))
    b.d[1, 0] = 1.0   # the stop (and the next game starts at t = 2)
    b.store_boot(1, np.array([0]), torch.zeros(1, 4))
    out = b.gae_heads(torch.tensor([[1.0, 0.5], [1.0, 0.5]]), torch.tensor([4.0]), (0.9, 1.0), 1.0)
    ret = out.ret.reshape(4, 2, 2)
    assert ret[1, 0, 0] == pytest.approx(0.9 * 4.0)   # gamma * V_src(stop state), not 0
    assert ret[0, 0, 0] == pytest.approx(0.9 * 0.9 * 4.0)
    assert ret[1, 0, 1] == pytest.approx(1.0) and ret[0, 0, 1] == pytest.approx(1.0)


# ---- advantages ------------------------------------------------------------------------------------------------------

def test_blend_at_the_ends_equals_the_pure_heads():
    torch.manual_seed(1)
    adv = torch.randn(256, 2) * torch.tensor([5.0, 0.3]) + torch.tensor([2.0, -0.1])
    valid = torch.ones(256, 2, dtype=torch.bool)
    assert torch.allclose(combine_adv(adv, valid, 0.0, "blend"), PPO.norm_adv(adv[:, 0]), atol=1e-6)
    assert torch.allclose(combine_adv(adv, valid, 1.0, "blend"), PPO.norm_adv(adv[:, 1]), atol=1e-6)
    mid = combine_adv(adv, valid, 0.3, "blend")
    assert torch.allclose(mid, 0.7 * PPO.norm_adv(adv[:, 0]) + 0.3 * PPO.norm_adv(adv[:, 1]), atol=1e-6)
    # post-win rows (no 0/1 advantage) take the source's at full weight; the 0/1 head normalises over its own rows
    valid[200:, 1] = False
    z = masked_norm(adv, valid)
    out = combine_adv(adv, valid, 0.3, "blend")
    assert torch.allclose(out[200:], PPO.norm_adv(adv[:, 0])[200:], atol=1e-6)
    assert torch.allclose(z[:200, 1], PPO.norm_adv(adv[:200, 1]), atol=1e-6) and (z[200:, 1] == 0).all()
    assert (combine_adv(adv, valid, 1.0, "blend")[200:] == 0).all()


def test_per_game_picks_the_games_head():
    torch.manual_seed(2)
    adv = torch.randn(100, 2)
    valid = torch.ones(100, 2, dtype=torch.bool)
    rid = (torch.arange(100) % 3 == 0).long()
    z = masked_norm(adv, valid)
    out = combine_adv(adv, valid, 0.5, "per_game", rid)
    assert torch.equal(out, torch.where(rid == 1, z[:, 1], z[:, 0]))


# ---- the collector's stops --------------------------------------------------------------------------------------------

class FakeEnv:
    def __init__(self, E):
        self.n = E
        self.obs_buffer = np.arange(E * 3, dtype=np.float32).reshape(E, 3)
        self.reset_seeds = np.arange(100, 100 + E, dtype=np.uint64)
        self.resets = []

    def reset_some(self, ids, seeds):
        self.resets.append((list(ids), list(seeds)))
        self.obs_buffer[ids] = -1


def test_annealsteps_stops_masks_and_bootstraps():
    cfg = cfg_of(*SRC_BEST, "anneal=1", "anneal_end=0")
    plan = AnnealPlan(cfg, 3, 0)
    plan.stop_cur[:] = [8, 0, 10]   # env 0 stops at the win, env 1 plays on, env 2 after 2 endless antes
    env = FakeEnv(3)
    buf = AnnealBuffer(3, 3, 4, 3, torch.device("cpu"), torch.device("cpu"))
    steps = AnnealSteps(env, plan)
    o = {"selection": np.ones((3, 1), np.float32)}
    f = np.zeros(3, bool)
    info = {"won_now": np.array([True, True, True]), "ante": np.array([9, 9, 9]), "won": f.copy()}
    term = steps.after_step(0, buf, o, f.copy(), f.copy(), info)
    assert term.tolist() == [True, False, False] and info["won"].tolist() == [True, False, False]
    assert env.resets == [([0], [100])]
    t, ids, x = buf.boot[0]
    assert t == 0 and ids.tolist() == [0] and x.tolist() == [[0, 1, 2, 1]]   # the state after the win (pre-reset)
    assert buf.r01[0].tolist() == [1, 1, 1] and buf.d01[0].tolist() == [1, 1, 1] and buf.m01[0].tolist() == [1, 1, 1]
    # a start-pool point already past the win (ante 9, no won_now) is masked too
    steps2 = AnnealSteps(env, plan)
    info2 = {"won_now": f.copy(), "ante": np.array([9, 3, 12]), "won": f.copy()}
    plan.stop_cur[:] = 0
    steps2.after_step(2, buf, o, f.copy(), f.copy(), info2)
    assert buf.m01[2].tolist() == [0, 1, 0]
    plan.stop_cur[:] = [8, 0, 10]
    # next step: envs 1, 2 are past the win (masked for the 0/1 head); env 2 passes ante 10 and stops
    info = {"won_now": f.copy(), "ante": np.array([1, 10, 11]), "won": f.copy()}
    term = steps.after_step(1, buf, o, f.copy(), f.copy(), info)
    assert term.tolist() == [False, False, True] and buf.m01[1].tolist() == [1, 0, 0]
    assert buf.d01[1].tolist() == [0, 0, 1]


# ---- model and checkpoints ---------------------------------------------------------------------------------------------

def test_two_heads_and_loading_a_checkpoint_without_the_win_head(tmp_path):
    src = cfg_of(*SRC_114)
    env = make_vec_env(src)
    plain = models.build(src, env.groups, torch.device("cpu"))
    torch.save({"model": plain.model.state_dict(), "config": models.model_config(src)}, tmp_path / "m.pt")
    ann = cfg_of(*SRC_114, *TGT_117E)
    net = models.build(ann, env.groups, torch.device("cpu"))
    net.init_from(tmp_path / "m.pt", env.groups, torch.device("cpu"))
    m = net.model
    assert torch.equal(m.v[2].weight, plain.model.v[2].weight)
    o, info = env.reset()
    x = torch.cat([torch.from_numpy(env.obs_buffer), torch.from_numpy(o["selection"])], 1)
    m.eval()
    with torch.no_grad():
        _, vout = m(x)
        _, v0 = plain.model.eval()(x)
    assert vout.shape == (8, 49 + 51)
    vals = m.value(vout)
    assert vals.shape == (8, 2) and torch.allclose(vals[:, 0], plain.model.value(v0), atol=1e-5)
    assert vals[:, 1].abs().max() < 0.05   # a fresh 0/1 head reads ~0
    loss = m.value_loss(vout, torch.tensor([[3.0, 1.0]]).expand(8, 2))
    assert loss.shape == (8, 2) and torch.allclose(loss[:, 0], plain.model.value_loss(v0, torch.full((8,), 3.0)))
    # one shared value readout, a thin output layer per reward
    assert set(m.value_heads_out()) == {"src", "win"} and m.value_heads_out()["win"] is m.v_aux[0]
    assert isinstance(m.v_aux[0], torch.nn.Linear) and m.v_aux[0].weight.shape == (51, 32)
    # the 0/1 head from an A1 critic file: the output layer, and with readout=True its first layer as the readout
    head = torch.nn.Sequential(torch.nn.Linear(32, 32), torch.nn.GELU(), torch.nn.Linear(32, 51))
    torch.save({"kind": "A1", "state_dict": {f"v.{k}": t for k, t in head.state_dict().items()},
                "meta": {"bins": 51, "vmin": -0.01, "vmax": 1.01}}, tmp_path / "c.pt")
    net.init_win_head(tmp_path / "c.pt", readout=False)
    assert torch.equal(m.v_aux[0].weight, head[2].weight) and not torch.equal(m.v[0].weight, head[0].weight)
    net.init_win_head(tmp_path / "c.pt")
    assert torch.equal(m.v[0].weight, head[0].weight)
    seen = []
    hook = m.v[0].register_forward_hook(lambda mod, inp, out: seen.append(inp[0]))
    with torch.no_grad():
        _, vout = m(x)
        want = head(seen[0])   # the win head is now exactly the critic on the readout state
    hook.remove()
    assert torch.allclose(m.value_heads(vout)[1], want, atol=1e-5)
    from antezero_agent.algorithms.optim import muon_params
    assert not any(p is q for p in muon_params(m, ann) for q in m.v_aux.parameters())   # value heads: Adam


# ---- end to end --------------------------------------------------------------------------------------------------------

def _rows(p):
    return list(csv.DictReader(open(p)))


def test_tiny_anneal_run_best_score_endless(tmp_path):
    """The user's arm in miniature: best_score with Endless on stakes 1-3 annealing to Gold / 0/1 over updates
    1 -> 3. alpha and the target shares move; both heads train; resume works."""
    args = [f"out_dir={tmp_path}", "name=a", *TINY, *SRC_BEST, "anneal=1", "anneal_start=1", "anneal_end=3", "tgt_stakes=8",
            "tgt_start_pool=pools/doc_human_gold_v1", "tgt_start_frac=0.5", "num_envs=16", "num_steps=32",
            "minibatch_size=128"]
    main([*args, f"total_steps={4 * 16 * 32}"])
    rows = _rows(tmp_path / "a" / "log.csv")
    assert [float(r["alpha"]) for r in rows] == [0.0, 0.0, 0.5, 1.0]
    assert float(rows[0]["anneal_stake8_share"] or 0) == 0.0
    for r in rows:
        assert np.isfinite(float(r["vl_src"])) and np.isfinite(float(r["vl_win"])) and float(r["vl_win"]) > 0
        assert 0.9 < float(r["win_valid_share"]) <= 1.0   # (only steps past a win, or from a post-win pool start,
        #                                                       lack a 0/1 target)
    main([*args, f"total_steps={5 * 16 * 32}"])   # resumes
    assert len(_rows(tmp_path / "a" / "log.csv")) == 5


def test_tiny_anneal_run_per_game_from_114_source(tmp_path):
    args = [f"out_dir={tmp_path}", "name=p", *TINY, *SRC_114, *TGT_117E, "anneal_adv=per_game", "anneal_start=0",
            "anneal_end=2"]
    main([*args, "value_head_weights={'src': 0.5, 'win': 2.0}", f"total_steps={3 * 8 * 16}"])
    rows = _rows(tmp_path / "p" / "log.csv")
    assert [float(r["alpha"]) for r in rows] == [0.0, 0.5, 1.0]
    assert float(rows[-1]["boot_rows"]) == 0   # (no Endless source: the env ends games at the win itself)


# ---- the two ends ------------------------------------------------------------------------------------------------------

class RecordingEnv:
    """An env stand-in that records what the curriculum calls on it."""

    def __init__(self, n):
        self.n, self.calls = n, set()

    def __getattr__(self, name):
        def f(*a, **k):
            self.calls.add(name)
        return f


@pytest.mark.parametrize("end", ["src", "tgt"])
def test_alpha_ends_reproduce_the_source_and_117e(end):
    """alpha = 0 with run 114's recipe as the source: every game is 114's (its combos, pool and env reward) and the
    policy's advantages are the source head's alone. alpha = 1: every game is 117e's (Gold with Black / Plasma 2x,
    doc_human_gold_v1 at 50%, ended at the win: no Endless) and the advantages are the 0/1 head's alone."""
    sched = ["anneal_start=99", "anneal_end=100"] if end == "src" else ["anneal_start=0", "anneal_end=0"]
    cfg = cfg_of(*SRC_114, *TGT_117E, "num_envs=400", *sched)
    env = RecordingEnv(400)
    plan = Curriculum(cfg, env, 0, None)
    plan.start()
    plan.after_reset()
    # the curriculum only picks decks / stakes / start points: nothing that tells the env (or the policy) a reward
    assert env.calls <= {"set_deck", "set_start"}
    ann, starts = plan.anneal, plan.starts
    fresh = starts.nxt < 0
    combos = [plan.combos.nxt[i] for i in range(400) if fresh[i]]
    assert 0.38 < (~fresh).mean() < 0.62   # 50% pool starts on both sides
    assert not ann.stop_nxt.any()          # no Endless source: the env ends every game at the win itself
    assert all(s == 8 for _, s in combos)  # 114 and 117e are both Gold (Black / Plasma 2x)
    if end == "src":
        assert not ann.tgt_nxt.any() and not starts.nxt_tgt.any()
    else:
        assert ann.tgt_nxt.all() and starts.nxt_tgt.all()
        black = sum(d == "b_black" for d, _ in combos) / len(combos)
        assert 0.04 < black < 0.25   # 2 / 17 of the fresh games
    torch.manual_seed(3)
    adv = torch.randn(512, 2)
    valid = torch.ones(512, 2, dtype=torch.bool)
    a = cfg.alpha_at(0)
    want = PPO.norm_adv(adv[:, 0] if end == "src" else adv[:, 1])
    assert torch.allclose(combine_adv(adv, valid, a, "blend"), want, atol=1e-6)
    # the env is the source's: 114's reward options (117e's 0/1 reward is the won_now column of the same env)
    from antezero_agent.env import env_kwargs
    import dataclasses
    kw = env_kwargs(dataclasses.asdict(cfg))
    assert (kw["reward_blind"], kw["reward_win"], kw["endless_ante"], kw["reward_win_log"]) == (0.25, 6.0, 8, False)
