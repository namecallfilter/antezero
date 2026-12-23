"""challenge=jokerless: the config, the env options of the training envs only, the observation of a Jokerless game,
and its bookkeeping (kept apart from the combos' and the normal games' statistics)."""
from types import SimpleNamespace

import numpy as np
import pytest

from antezero_agent.config import as_dict, parse
from antezero_agent.curriculum import Combos
from antezero_agent.env import BalatroEnv, BalatroVecEnv, challenge_kwargs, env_kwargs
from antezero_agent.logging import GameStats

# The Challenge Deck's deck feature: 1 + its place among the decks by key (RLBalatro's ids, ids.json b_challenge = 4).
CHALLENGE_DECK = 5.0
SC_JOKER_SLOTS, SC_DECK = 21, 38


def test_the_config_takes_jokerless_and_a_share():
    cfg = parse(["challenge=jokerless", "challenge_frac=0.25"])
    assert (cfg.challenge, cfg.challenge_frac) == ("jokerless", 0.25)
    assert challenge_kwargs(as_dict(cfg)) == {"challenge": "jokerless", "challenge_frac": 0.25}
    for bad in (["challenge=omelette"], ["challenge=jokerless", "challenge_frac=1.5"],
                ["challenge_frac=-0.1"]):
        with pytest.raises(SystemExit):
            parse(bad)


def test_without_a_challenge_the_envs_get_no_option():
    d = as_dict(parse([]))
    assert d["challenge"] == "none" and challenge_kwargs(d) == {}
    assert "challenge" not in env_kwargs({**d, "challenge": "jokerless"})   # (evaluation, replays: normal games)


def test_a_jokerless_game_shows_the_challenge_deck_and_no_joker_slot():
    env = BalatroEnv(deck="b_red", stake=8, challenge="jokerless")
    o, info = env.reset(seed=7)
    sc = o["scalars"].reshape(-1)
    assert sc[SC_DECK] == CHALLENGE_DECK and sc[SC_JOKER_SLOTS] == 0
    assert not o["jokers"].any()
    a = int(np.flatnonzero(info["action_mask"])[0])
    _, _, _, _, info = env.step(a)
    assert info["challenge"] is True
    normal = BalatroEnv(deck="b_red", stake=8)
    o, _ = normal.reset(seed=7)
    assert o["scalars"].reshape(-1)[SC_DECK] != CHALLENGE_DECK


def test_challenge_frac_draws_the_games_from_their_seeds():
    env = BalatroVecEnv(64, threads=2, deck="b_red", stake=8, challenge="jokerless", challenge_frac=0.5)
    seen = []
    for rep in range(2):   # the same seeds give the same kinds of game
        o, _ = env.reset(seeds=np.arange(64, dtype=np.uint64))
        seen.append(o["scalars"][:, SC_DECK] == CHALLENGE_DECK)
    assert (seen[0] == seen[1]).all() and 16 < seen[0].sum() < 48


def test_challenge_games_are_kept_apart_in_the_row():
    g = GameStats(1, challenge=True)
    keys = g.row().keys()
    assert {"challenge_win", "challenge_ante", "challenge_return", "challenge_share"} <= keys
    def info(won, ante, ch):
        return {"won": np.array([won]), "ante": np.array([ante]), "score": np.array([1e6]),
                "steps": np.array([300]), "challenge": np.array([ch])}
    for k in range(100):
        g.game_over(0, info(k % 4 == 0, 9, False), None, 16)   # normal: a quarter won
        g.game_over(0, info(False, 2, True), None, 16)          # Jokerless: all lost at ante 2
    r = g.row()
    assert r.keys() == keys
    assert r["win"] == 0.25 and r["ante"] == 9
    assert r["challenge_win"] == 0 and r["challenge_ante"] == 2 and r["challenge_share"] == 0.5
    assert "challenge_win" not in GameStats(1).row()


def test_a_challenge_game_does_not_count_for_its_combo():
    cfg = parse(["stake_only=8"])
    c = Combos(cfg, SimpleNamespace(n=1, set_deck=lambda *a: None), np.random.default_rng(0))
    c.start()
    combo = c.cur[0]
    c.game_over(0, True, 9, False)   # what Curriculum.game_over passes for a challenge run
    assert combo not in c.games and combo not in c.wins
