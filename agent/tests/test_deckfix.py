"""Deck-fixing metrics (antezero_agent.rl.deckfix), measured from .bal scripts replayed in the sim, and their
agreement with the sim's own round-start metrics (the step infos' deck_metrics)."""
import math

import numpy as np

from antezero_agent.rl import deckfix
from antezero_agent.rl.env import BalatroEnv
from test_best_score_reward import random_action


def stats(cards, hand_size=8, hands=4, discards=3):
    return {"cards": np.asarray(cards, dtype=np.uint8).reshape(-1, 3), "hand_size": hand_size,
            "hands_left": hands, "discards_left": discards, "hands_played": 0, "discards_used": 0}


def test_entropies_and_unreachable_cards():
    full = [(r, s, 0) for r in range(2, 15) for s in range(4)]
    m = deckfix.deck_metrics(stats(full))
    assert math.isclose(m["rank_entropy"], math.log2(13))
    assert math.isclose(m["suit_entropy"], 2.0)
    assert math.isclose(m["idol_entropy"], math.log2(52))
    assert m["unreachable"] == 52 - 8 - 5 * 6

    one = deckfix.deck_metrics(stats([(14, 1, 0)] * 10))  # ten Ace of Hearts
    assert one["rank_entropy"] == one["suit_entropy"] == one["idol_entropy"] == 0.0
    assert one["unreachable"] == 0

    # Stone cards are one more category, whatever their printed rank and suit
    stones = deckfix.deck_metrics(stats([(14, 1, 0), (2, 0, deckfix.STONE), (9, 3, deckfix.STONE)]))
    assert math.isclose(stones["suit_entropy"], deckfix.entropy([1, 2]))


def test_baseline_decks_differ_where_they_should():
    rows = {r["deck"]: r for r in deckfix.baseline(erratic_seeds=5)}
    assert math.isclose(rows["b_red"]["idol_entropy"], math.log2(52))
    assert math.isclose(rows["b_abandoned"]["rank_entropy"], math.log2(10))  # no face cards
    assert math.isclose(rows["b_checkered"]["suit_entropy"], 1.0)  # Spades and Hearts only
    assert rows["b_erratic"]["idol_entropy"] < math.log2(52)
    assert rows["b_red"]["unreachable"] == 52 - 8 - 5 * (4 + 3 - 1)  # Gold stake: 3 discards on Red
    assert rows["b_painted"]["unreachable"] == rows["b_red"]["unreachable"] - 2 + 5  # hand +2, one fewer discard


def test_a_recorded_episode_replays_and_matches_the_sims_round_starts():
    """A random game's script replays to its end, and its round starts give the metrics the sim reported."""
    rng = np.random.default_rng(0)
    n_rounds = 0
    for ep in range(6):
        env = BalatroEnv(deck="b_red", stake=2, record=True, max_steps=600, disable_softlocks=True)
        env.reset(seed=f"DFTEST{ep}")
        seen = {}
        for _ in range(600):
            *_, term, trunc, info = env.step(random_action(env, rng))
            if info["round_start"]:
                seen[(info["ante"], info["round"])] = info["deck_metrics"]
            if term or trunc:
                break
        rounds, rinfo = deckfix.replay_rounds(env.script())
        assert rinfo["replayed"] == rinfo["actions"] > 0 and not rinfo["skipped"], rinfo
        assert rinfo["ended"] == (term and not info["won"])
        assert rounds and rounds[0]["ante"] == 1 and rounds[0]["deck_size"] == 52
        got = {(r["ante"], r["round"]): r for r in rounds}
        assert seen and set(seen) <= set(got)
        for k, m in seen.items():
            want = [got[k][f] for f in ("rank_entropy", "suit_entropy", "idol_entropy", "unreachable")]
            assert np.allclose(m, want, atol=1e-5), (k, m, want)
        n_rounds += len(seen)
    assert n_rounds >= 6
