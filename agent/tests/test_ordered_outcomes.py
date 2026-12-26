"""Batched exact game oracle, not a feature supplied to a policy."""

import json

import antezero_sim as az
import numpy as np
import pytest


def scalar(g, jokers, hands):
    result = np.empty((len(jokers), len(hands), 4))
    for j, jm in enumerate(jokers):
        for i, (hm, mask) in enumerate(hands):
            copy = g.clone()
            for f, t in jm:
                copy.step(f"move_joker {f} {t}")
            for f, t in hm:
                copy.step(f"move_hand {f} {t}")
            copy.step(f"play {mask}")
            result[j, i] = (
                copy.chips - g.chips,
                copy.blinds_cleared > g.blinds_cleared,
                copy.dollars - g.dollars,
                copy.is_terminal() and not copy.run_won,
            )
    return result


def test_batched_orders_match_scalar_in_each_common_world():
    g = az.Game("ORDTEST", "b_red", 8, False)
    g.inject("inject_joker 0 0 0")
    g.inject("inject_joker 1 0 0")
    g.step("select")
    jokers = [[], [(0, 1)]]
    hands = [([], 1), ([], 3), ([(1, 0)], 1), ([(1, 0)], 3)]
    before = g.state_json()
    for seed in ("ORDW0", "ORDW1", "ORDW2"):
        world = g.clone()
        world.resample_hidden(seed)
        state = world.state_json()
        expected = scalar(world, jokers, hands)
        for parallel in (True, False):
            np.testing.assert_array_equal(world.exact_ordered_play_outcomes(jokers, hands, parallel), expected)
        assert world.state_json() == state
        with pytest.raises(RuntimeError):
            world.exact_ordered_play_outcomes([[(0, 0)]], hands)
        with pytest.raises(RuntimeError):
            world.exact_ordered_play_outcomes(jokers, [([], 0)])
        assert world.state_json() == state
        assert world.exact_ordered_play_outcomes([], hands).shape == (0, len(hands), 4)
        assert world.exact_ordered_play_outcomes(jokers, []).shape == (len(jokers), 0, 4)
    assert g.state_json() == before


def test_cerulean_held_card_moves_with_the_card_not_the_slot():
    g = az.Game("BELL", "b_red", 8)
    g.step("select")
    d = json.loads(g.state_json())
    # Equivalent to the native forced-card test fixture: lock slot 2.
    d["hand"][2]["ability"]["forced_selection"] = True
    d["hand"][2]["highlighted"] = 1
    g.load_state(json.dumps(d))
    before = g.state_json()
    hands = [([], 4), ([(2, 0)], 1)]
    np.testing.assert_array_equal(g.exact_ordered_play_outcomes([[]], hands), scalar(g, [[]], hands))
    with pytest.raises(RuntimeError):
        g.exact_ordered_play_outcomes([[]], [([(2, 0)], 4)])
    assert g.state_json() == before
