"""reward_best_score_scale, reward_win_bonus and reward_endless_bonus (BalConfig): the scale multiplies every best_score
payment; the win bonus is paid once, at the winning step (Endless Mode or not); the endless bonus once, at the step
that beats the boss of endless_ante.

(a) config: defaults, validation, and env_kwargs passing them to the sim (a config without them: left out).
(b) games from a White Stake start point at ante 8 whose High Card is levelled far enough to beat every blind to ante
    10, played to the end with one card a hand: the return is scale x log10(best hand) + the bonuses earned +
    reward_deckfix x the deck drops, the win bonus at the won_now step, the endless bonus at the last step.
(c) at the defaults (set explicitly), every reward is the one of an env without the options, bit for bit.
"""
import dataclasses
import math
from pathlib import Path

import numpy as np
import pytest

from antezero_agent.config import parse
from antezero_agent.env import ACTIONS, BalatroEnv, StartPool, env_kwargs
from test_best_score_reward import random_action

A = {n: i for i, n in enumerate(ACTIONS)}
POOL = Path(__file__).resolve().parents[1] / "pools" / "human_wrg_v1"
REC = "20261110-114957_1R68WFJN_b_red_s1.bal"   # (a White Stake Red Deck run; action 491: the ante-8 blind select)
NEW = ("reward_best_score_scale", "reward_win_bonus", "reward_endless_bonus")
PLAN = ["reward_mode=best_score", "reward_deckfix=2.0", "reward_best_score_scale=0.1", "reward_win_bonus=1.0",
        "reward_endless_bonus=1.0", "max_steps=3000"]


def test_config_defaults_validation_and_env_options():
    cfg = parse([])
    assert (cfg.reward_best_score_scale, cfg.reward_win_bonus, cfg.reward_endless_bonus) == (1.0, 0.0, 0.0)
    cfg = parse(PLAN)
    assert (cfg.reward_best_score_scale, cfg.reward_win_bonus, cfg.reward_endless_bonus) == (0.1, 1.0, 1.0)
    opts = env_kwargs(dataclasses.asdict(cfg))
    assert {k: opts[k] for k in NEW} == {"reward_best_score_scale": 0.1, "reward_win_bonus": 1.0,
                                         "reward_endless_bonus": 1.0}
    old = {k: v for k, v in dataclasses.asdict(parse([])).items() if k not in NEW}   # (a config from before them)
    assert not set(NEW) & set(env_kwargs(old))
    for bad in ("reward_best_score_scale=0", "reward_best_score_scale=-1", "reward_best_score_scale=1e999",
                "reward_win_bonus=-1", "reward_win_bonus=1e999", "reward_endless_bonus=-0.5"):
        with pytest.raises(SystemExit, match="reward_"):
            parse([bad])
    for k in NEW:
        with pytest.raises(SystemExit, match=k):
            dataclasses.replace(parse([]), **{k: float("nan")}).check()
    for bad in (dict(reward_best_score_scale=0.0), dict(reward_win_bonus=-1.0),
                dict(reward_endless_bonus=float("nan"))):
        with pytest.raises(ValueError):
            BalatroEnv(**bad)


def ante8_pool(levels=300):
    """A start pool whose last point is the recording's ante-8 blind select with High Card `levels` levels up."""
    pool = StartPool()
    pid = pool.add((POOL / "recordings" / REC).read_text(), 491)
    assert pid >= 0, pool.error()
    for _ in range(levels):
        pid = pool._p.edit_hand_level(pid, "High Card")
    return pool, pid


def one_card(e):
    """Select every blind, play the first card the hand allows (the fewest cards a hand needs), leave every shop and
    pack."""
    m = e.action_masks()
    for name in ("SELECT_BLIND", "CASH_OUT", "END_SHOP", "SKIP_PACK"):
        if m[A[name]]:
            return A[name]
    assert m[A["PLAY"]], [ACTIONS[i] for i in np.flatnonzero(m)]
    lo, _, el = e.sel_specs()[0]
    el = int(np.uint32(np.int32(el)))
    return A["PLAY"], [i for i in range(32) if el >> i & 1][:max(lo, 1)]


def play(args):
    """The infos and rewards of the episode from the levelled ante-8 point, under the config `args`."""
    pool, pid = ante8_pool()
    e = BalatroEnv(**env_kwargs(dataclasses.asdict(parse(args))))
    e.set_start(pool, pid, reseed=False)
    e.reset(seed=0)
    infos, rewards = [], []
    while True:
        _, r, term, trunc, info = e.step(one_card(e))
        assert not info["illegal"]
        infos.append(info)
        rewards.append(r)
        if term or trunc:
            assert term
            return infos, np.asarray(rewards, np.float64)


@pytest.mark.parametrize("endless_ante,second_win", [(0, False), (10, True), (16, False)])
def test_episode_returns(endless_ante, second_win):
    """No Endless Mode: the win ends the game; endless_ante 10: the levelled hand beats its boss (the second win);
    16: the game is lost in Endless Mode before it."""
    infos, rewards = play([*PLAN, f"endless_ante={endless_ante}"])
    plain, base = play(["reward_mode=best_score", "reward_deckfix=2.0", "max_steps=3000",
                        f"endless_ante={endless_ante}"])
    assert [i["hand_score"] for i in infos] == [i["hand_score"] for i in plain]   # (the same game)
    wins = [k for k, i in enumerate(infos) if i["won_now"]]
    assert len(wins) == 1
    last = infos[-1]
    assert last["won"]   # (the run was won; in Endless Mode, also when the game is lost later)
    if endless_ante == 0:
        assert wins == [len(infos) - 1]
    elif second_win:
        assert int(last["ante"]) == endless_ante + 1
    else:
        assert 8 < int(last["ante"]) <= endless_ante
    best = max(float(i["hand_score"]) for i in infos)
    drops = sum(float(i["deck_drop"]) for i in infos)
    bonus = 1.0 + (1.0 if second_win else 0.0)
    assert math.isclose(rewards.sum(), 0.1 * math.log10(best) + bonus + 2.0 * drops, abs_tol=1e-4)
    assert math.isclose(base.sum(), math.log10(best) + 2.0 * drops, abs_tol=1e-4)
    # The bonuses are in the source part (the reward minus the deck-fixing part), at their steps.
    src = rewards - 2.0 * np.array([float(i["deck_drop"]) for i in infos])
    src_base = base - 2.0 * np.array([float(i["deck_drop"]) for i in plain])
    extra = src - 0.1 * src_base
    paid = {k: round(float(x), 4) for k, x in enumerate(extra) if abs(x) > 1e-4}
    want = {wins[0]: 1.0}
    if second_win:
        want[len(infos) - 1] = 1.0
    assert paid == want


def test_the_defaults_change_nothing():
    rng = np.random.default_rng(3)
    kw = dict(deck="b_red", stake=1, reward_best_score=True, disable_softlocks=True, max_steps=1500, endless_ante=16,
              reward_deckfix=2.0)
    ea = BalatroEnv(reward_best_score_scale=1.0, reward_win_bonus=0.0, reward_endless_bonus=0.0, **kw)
    eb = BalatroEnv(**kw)
    for ep in range(6):
        ea.reset(seed=ep)
        eb.reset(seed=ep)
        done = False
        while not done:
            a = random_action(ea, rng)
            _, ra, ta, tra, ia = ea.step(a)
            _, rb, tb, trb, ib = eb.step(a)
            assert np.float32(ra).tobytes() == np.float32(rb).tobytes() and (ta, tra) == (tb, trb)
            done = ta or tra
