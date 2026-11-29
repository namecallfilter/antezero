"""reward_mode=best_score (BalConfig::reward_best_score): an episode's return is log10 of its best hand score, paid as
it improves (port of RLBalatro 0a7fe85, tests/test_best_score_reward.py).

(a) random legal play from new runs, stake 1-3: every episode's return equals log10(max(1, best info["hand_score"])),
and no step pays anything but a rise in that best; the observation's last round_ctx slot is ln(1 + that best).
(b) apart from that slot, the option changes rewards only: observations, masks and infos match a run without it.
"""
import math

import numpy as np

from antezero_agent.env import ACTIONS, SEL_VERBS, BalatroEnv

_RC = next(off + c - 1 for name, off, r, c in BalatroEnv().groups if name == "round_ctx")  # the best_score slot
SEL = {ACTIONS.index(v): i for i, v in enumerate(SEL_VERBS) if v in ACTIONS}
HAND_VERBS = {ACTIONS.index(v) for v in SEL_VERBS if v.startswith("PLAY_") or v == "REORDER_JOKERS"}


def lg(x):
    return math.log10(max(1.0, x))


def random_action(e, rng):
    m = np.flatnonzero(e.action_masks())
    m = [a for a in m if a not in HAND_VERBS] or list(m)
    a = int(rng.choice(m))
    if a not in SEL:
        return a
    lo, hi, el = e.sel_specs()[SEL[a]]
    el = int(np.uint32(np.int32(el)))
    opts = [i for i in range(32) if el >> i & 1]
    n = int(rng.integers(max(lo, 0), max(min(hi, len(opts)), lo, 0) + 1)) if opts else 0
    return a, [int(c) for c in rng.choice(opts, size=min(n, len(opts)), replace=False)] if n else []


def test_return_is_log10_of_the_best_hand():
    rng = np.random.default_rng(0)
    for stake in (1, 2, 3):
        e = BalatroEnv(deck="b_red", stake=stake, reward_best_score=True, disable_softlocks=True, max_steps=1500,
                       endless_ante=16, reward_win_log=True)
        hands = 0
        for ep in range(15):
            _, info = e.reset(seed=100 * stake + ep)
            ret, best, done = 0.0, 0.0, False
            assert e.obs_buffer[_RC] == 0.0
            while not done:
                _, r, term, trunc, info = e.step(random_action(e, rng))
                hs = float(info["hand_score"]) if info["hand_score"] > 0 else 0.0
                want = lg(max(best, hs)) - lg(best)
                assert abs(r - want) < 1e-4, (stake, ep, r, want)
                hands += hs > 0
                best = max(best, hs)
                ret += r
                if not (term or trunc):
                    assert math.isclose(float(e.obs_buffer[_RC]), math.log1p(best), rel_tol=1e-6)
                done = term or trunc
            assert abs(ret - lg(best)) < 1e-3, (stake, ep, ret, lg(best))
        assert hands > 50  # the random games did play hands


def test_the_option_changes_rewards_only():
    rng = np.random.default_rng(1)
    ea = BalatroEnv(deck="b_blue", stake=2, reward_best_score=True)
    eb = BalatroEnv(deck="b_blue", stake=2)
    oa, _ = ea.reset(seed=3)
    ob, _ = eb.reset(seed=3)
    for t in range(800):
        assert (ea.action_masks() == eb.action_masks()).all()
        assert all(np.array_equal(oa[k], ob[k]) for k in oa if k != "round_ctx")
        assert np.array_equal(oa["round_ctx"][..., :-1], ob["round_ctx"][..., :-1]) and ob["round_ctx"][..., -1].max() == 0
        a = random_action(ea, rng)
        oa, _, ta, tra, ia = ea.step(a)
        ob, _, tb, trb, ib = eb.step(a)
        assert (ta, tra) == (tb, trb)
        assert all(np.array_equal(ia[k], ib[k]) for k in ia if k != "reward")
        if ta or tra:
            oa, _ = ea.reset(seed=4 + t)
            ob, _ = eb.reset(seed=4 + t)
