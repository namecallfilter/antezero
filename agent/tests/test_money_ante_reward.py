"""reward_mode=money_ante: only the money earned, each step's dollars over money_per_reward x max(1, ante), with no
win reward and no loss partial credit (sim/tests/money_rewards.rs tests the env's payments; this tests the config, the
options and that random play pays exactly that, deck fixing on top)."""
import dataclasses
from pathlib import Path

import numpy as np
import pytest

from antezero_agent.config import parse
from antezero_agent.curriculum.start_points import load_pool
from antezero_agent.env import BalatroEnv, env_kwargs
from test_best_score_reward import random_action

POOL = Path(__file__).resolve().parents[1] / "pools/human_wrg_v1"
MONEY = ["reward_mode=money_ante", "money_per_reward=40", "endless_ante=16", "embed_from="]


def test_money_ante_options():
    opts = env_kwargs(dataclasses.asdict(parse(MONEY)))
    assert opts["reward_money"] is True and opts["money_per_ante"] is True
    assert opts["reward_best_score"] is False and opts["reward_lose_partial"] is False
    assert (opts["reward_win"], opts["reward_win_log"], opts["money_per_reward"]) == (0.0, False, 40.0)
    BalatroEnv(**opts).reset(seed=0)


@pytest.mark.parametrize("bad", ["money_per_reward=0", "money_per_reward=-3"])
def test_money_ante_refuses_a_bad_scale(bad):
    with pytest.raises(SystemExit, match="money_per_reward"):
        parse(MONEY + [bad])


def test_random_play_pays_money_over_ante_plus_deckfix():
    rng = np.random.default_rng(0)
    opts = env_kwargs(dataclasses.asdict(parse(MONEY + ["reward_deckfix=2.0", "max_steps=1500"])))
    # fresh runs at three stakes, and runs from human start points at antes 3-6 (random play rarely passes ante 1)
    pool, points = load_pool(POOL, "", 3, 6, verbose=False)
    starts = [(stake, -1) for stake in (1, 5, 8) for _ in range(4)] + [(1, p["sid"]) for p in points[::40]]
    paid_late = 0
    for ep, (stake, sid) in enumerate(starts):
        e = BalatroEnv(**{**opts, "deck": "b_red", "stake": stake})
        if sid >= 0:
            e.set_start(pool, sid, True)
        e.reset(seed=ep)
        done = False
        while not done:
            _, r, term, trunc, info = e.step(random_action(e, rng))
            earned, ante = float(info["earned"]), int(info["ante"])
            want = earned / (40.0 * max(1, ante)) + 2.0 * float(info["deck_drop"])
            assert abs(r - want) < 1e-5, (r, want, earned, ante)
            paid_late += earned > 0 and ante >= 2
            done = term or trunc
    assert paid_late > 0, "some money is earned past ante 1"
