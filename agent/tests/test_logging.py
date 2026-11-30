"""The per-update row's game statistics and the per-game tables."""
from types import SimpleNamespace

import numpy as np

from antezero_agent.config import parse
from antezero_agent.env import ACTIONS, HANDS
from antezero_agent.logging import GameStats, Trackers


def info(won, ante, hand_played=-1):
    return {"won": np.array([won]), "ante": np.array([ante]), "score": np.array([1e6]), "steps": np.array([300]),
            "hand_played": np.array([hand_played])}


def test_rows_hold_every_key_and_the_pool_share_of_recent_games():
    g = GameStats(1)
    empty = g.row()
    assert all(np.isnan(empty[k]) for k in ("win", "deck_cards", "start_share", "start_win"))
    for k in range(2000):   # every fifth game from the pool, and won; half the new runs won
        start = k % 5 == 0
        g.game_over(0, info(start or k % 2 == 1, 9), 3 if start else None, 16)
    r = g.row()
    assert r.keys() == empty.keys()
    assert r["start_share"] == 0.2 and r["start_win"] == 1.0 and r["start_ante_gain"] == 6 and r["win"] == 0.5
    for _ in range(1999):   # the pool share annealing: one pool game (lost) among the last 2000
        g.game_over(0, info(False, 2), None, 16)
    g.game_over(0, info(False, 2), 1, 16)
    r = g.row()
    assert r["start_share"] == 0.0005 and r["start_win"] == 0 and r["start_ante_gain"] == 1
    for _ in range(2000):   # annealed to 0: no pool game among the last 2000
        g.game_over(0, info(False, 2), None, 16)
    r = g.row()
    assert r["start_share"] == 0 and np.isnan(r["start_win"]) and r["win"] == 0


def test_the_per_game_tables_count_new_runs_only(tmp_path):
    tr = Trackers(parse(["embed_from=", f"out_dir={tmp_path}"]), SimpleNamespace(n=2, actions=ACTIONS), tmp_path,
                  None)
    tr.hands.last[:] = 1   # every hand played once in both games before their last step, which played a Pair
    pair = HANDS.index("Pair")
    both = {k: np.array([v[0]] * 2) for k, v in info(False, 4, pair).items()}
    tr.game_over(0, False, both, ("b_red", 8), 3, None, 1)   # from the pool
    tr.game_over(1, False, both, ("b_red", 8), None, None, 1)
    hands, wins = tr.hands.flush()
    assert tr.fresh_games == 1 and wins == 0 and hands[pair, 0] == 2 and np.delete(hands[:, 0], pair).tolist() == [1] * 11
