"""reward_deckfix (BalConfig::reward_deckfix): at each round start, reward_deckfix per bit the deck's card entropy
falls below its lowest this game; the lowest starts at the deck the game began with.

(a) a fresh deck's card entropy: Red log2 52, Abandoned (no face cards) log2 40, Checkered (26 cards twice) log2 26.
(b) random play, stakes 1-3: the option adds exactly reward_deckfix x deck_drop to the reward (same observations,
    masks, infos otherwise); a drop is paid at most once a round, it is the fall below the
    previous lowest, and the game's drops sum to (entropy at the start) - (lowest round-start entropy).
(c) off (0, the default), the rewards are the ones of an env that never heard of it, bit for bit.
"""
import math

import numpy as np
import pytest

from antezero_agent.rl.config import parse
from antezero_agent.rl.env import BalatroEnv
from test_best_score_reward import random_action


def test_fresh_deck_entropy():
    for deck, want in (("b_red", math.log2(52)), ("b_abandoned", math.log2(40)), ("b_checkered", math.log2(26))):
        e = BalatroEnv(deck=deck, stake=1)
        e.reset(seed=1)
        now, low = e.deck_entropy()
        assert math.isclose(now, want, rel_tol=1e-9) and now == low, (deck, now, low, want)


def test_reward_is_the_drop_below_the_lowest():
    rng = np.random.default_rng(0)
    coef = 0.7
    drops = 0
    for stake in (1, 2, 3):
        kw = dict(deck="b_red", stake=stake, reward_best_score=True, disable_softlocks=True, max_steps=1500)
        ea, eb = BalatroEnv(reward_deckfix=coef, **kw), BalatroEnv(**kw)
        for ep in range(12):
            oa, _ = ea.reset(seed=50 * stake + ep)
            ob, _ = eb.reset(seed=50 * stake + ep)
            start, low = ea.deck_entropy()
            total, paid_rounds = 0.0, set()
            done = False
            while not done:
                assert all(np.array_equal(oa[k], ob[k]) for k in oa)
                a = random_action(ea, rng)
                oa, ra, ta, tra, ia = ea.step(a)
                ob, rb, tb, trb, ib = eb.step(a)
                assert (ta, tra) == (tb, trb)
                assert all(np.array_equal(ia[k], ib[k]) for k in ia if k != "reward")
                d = float(ia["deck_drop"])
                assert abs(ra - rb - coef * d) < 1e-5, (ra, rb, d)
                now, new_low = ea.deck_entropy()
                if d > 0:
                    drops += 1
                    assert ia["round_start"]
                    assert int(ia["round"]) not in paid_rounds  # at most once per round (at its start)
                    paid_rounds.add(int(ia["round"]))
                    assert math.isclose(low - now, d, abs_tol=1e-5) and new_low == now
                else:
                    assert new_low == low
                low = new_low
                total += d
                done = ta or tra
            assert math.isclose(total, start - low, abs_tol=1e-4), (total, start, low)
    assert drops > 0  # random play does fix decks now and then (Hanged Man, Strength copies, ...)


def test_off_leaves_the_rewards_bit_for_bit():
    """reward_deckfix=0 (set explicitly) vs an env where it was never set: identical rewards, every step, while
    the decks do get fixed (deck_drop > 0 somewhere)."""
    rng = np.random.default_rng(0)
    drops = 0.0
    for stake in (1, 2, 3):
        kw = dict(deck="b_red", stake=stake, disable_softlocks=True, max_steps=1500, reward_win_log=True,
                  endless_ante=16)
        ea, eb = BalatroEnv(reward_deckfix=0.0, **kw), BalatroEnv(**kw)
        for ep in range(12):
            ea.reset(seed=50 * stake + ep)
            eb.reset(seed=50 * stake + ep)
            done = False
            while not done:
                a = random_action(ea, rng)
                _, ra, ta, tra, ia = ea.step(a)
                _, rb, *_ = eb.step(a)
                assert np.float32(ra).tobytes() == np.float32(rb).tobytes()
                drops += float(ia["deck_drop"])
                done = ta or tra
    assert drops > 0


def test_config_rejects_a_negative_reward():
    assert parse(["reward_deckfix=0.5"]).reward_deckfix == 0.5
    with pytest.raises(SystemExit):
        parse(["reward_deckfix=-1"])
