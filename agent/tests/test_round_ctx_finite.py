"""The game whose observation overflowed on the box (az_0101b, update 4679): round_ctx slot 3, the last hand's
score over the blind's chips, was inf (score 6.1e54 over a blind of about 1.2e14 at ante 15, endless). It is now
ln(1 + score) - ln(chips), finite."""
import json
from pathlib import Path

import numpy as np

from antezero_agent.rl.env import BalatroEnv

GAME = json.loads((Path(__file__).parent / "data" / "az_0101b_inf_game.json").read_text())


def test_the_replayed_game_reaches_ante_15_with_a_finite_observation():
    env = BalatroEnv(deck=GAME["deck"], stake=GAME["stake"], max_steps=GAME["env"]["max_steps"],
                     max_free_actions=GAME["env"]["max_free_actions"], endless_ante=GAME["env"]["endless_ante"],
                     disable_softlocks=GAME["env"]["disable_softlocks"],
                     obs_hide_face_down=GAME["env"]["obs_hide_face_down"], reward_win_log=GAME["env"]["win_log"],
                     reward_skip_deferred=GAME["env"]["reward_skip_deferred"],
                     reward_best_score=GAME["env"]["reward_mode"] == "best_score")
    env.reset(seed=GAME["seed"])
    for a, picks in zip(GAME["acts"], GAME["picks"]):
        o, _, term, trunc, info = env.step((a, picks))
        assert not info["illegal"] and not term and not trunc
    assert info["ante"] == 15
    assert np.isfinite(env.obs_buffer).all()
    share = float(o["round_ctx"].reshape(-1)[3])
    assert 90 < share < 97, share   # ln(6.1e54) - ln(~1.2e14) = 93.8
