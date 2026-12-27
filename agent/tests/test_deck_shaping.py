"""reward_deck_beta (BalConfig::reward_deck_beta): the win-kept deck shaping. Each round start pays
beta * (Phi^_t - Phi^_{t-1}); a game that ends without the win pays -beta * Phi^_last, so a lost game's shaping nets
-beta * Phi^_0 and a won game keeps beta * (Phi^_final - Phi^_0). (The exact per-step values on a constructed deck
sequence and the win case are the sim's tests: sim/src/balatro/rewards.rs.)

(a) random play from human mid-run start points: the shaping is part of the reward (same observations and other infos as without it), it is paid
    only at round starts and on a game's last step, and every lost or truncated game nets -beta * Phi^_0.
(b) the config passes it to the env only when on, and checks the 0/1 win head's grid covers [-beta, 1 + beta].
(c) the anneal's 0/1 reward adds the step's deck_shaping when the shaping is on.
"""
import dataclasses
from pathlib import Path

import numpy as np
import pytest
import torch

from antezero_agent.algorithms.anneal import AnnealBuffer, AnnealSteps
from antezero_agent.config import Config, parse
from antezero_agent.curriculum.start_points import load_pool
from antezero_agent.env import BalatroEnv, expert_kwargs
from test_best_score_reward import random_action

BETA = 0.15
SHAPING = dict(deck_target="four_kind_dig", reward_deck_beta=BETA, deck_phi_good=1.0)


def test_random_games_net_minus_beta_phi0_and_leave_the_rest_unchanged():
    """Random play from every 40th ante 3-6 start point of the human Gold pool (mid-run decks, jokers and money,
    so decks change between rounds)."""
    pool, pts = load_pool(Path(__file__).resolve().parents[1] / "pools/doc_human_gold_v1", ante_min=3, ante_max=6,
                          verbose=False)
    rng = np.random.default_rng(0)
    rounds_paid = 0
    kw = dict(deck="b_red", stake=8, reward_best_score=True, disable_softlocks=True, max_steps=1500)
    ea, eb = BalatroEnv(**SHAPING, **kw), BalatroEnv(**kw)
    for p in pts[::40]:
        for e in (ea, eb):
            e.set_start(pool, p["sid"], reseed=False)
        oa, _ = ea.reset(seed=0)
        eb.reset(seed=0)
        total, phi0, done, won = 0.0, None, False, False
        while not done:
            a = random_action(ea, rng)
            oa, ra, ta, tra, ia = ea.step(a)
            ob, rb, tb, trb, ib = eb.step(a)
            assert (ta, tra) == (tb, trb) and all(np.array_equal(oa[k], ob[k]) for k in oa)
            assert all(np.array_equal(ia[k], ib[k]) for k in ia
                       if k not in ("reward", "deck_shaping", "deck_phi", "deck_phi0"))
            s = float(ia["deck_shaping"])
            assert abs(ra - rb - s) < 1e-6, (ra, rb, s)
            phi0 = float(ia["deck_phi0"]) if phi0 is None else phi0
            assert float(ia["deck_phi0"]) == phi0 and 0.0 <= float(ia["deck_phi"]) <= 1.0
            done = ta or tra
            if s != 0.0 and not done:
                assert ia["round_start"]
                rounds_paid += 1
            won = bool(ia["won"])
            total += s
        assert not won   # (random play)
        assert abs(total + BETA * phi0) < 1e-5, (total, phi0)
    assert rounds_paid > 0   # random play does change decks at round starts


def test_config_passes_the_shaping_and_checks_the_win_grid():
    on = dataclasses.asdict(Config(**SHAPING))
    assert expert_kwargs(on) == SHAPING
    assert "reward_deck_beta" not in expert_kwargs(dataclasses.asdict(Config(deck_target="low_cards",
                                                                             reward_deck_target=2.0)))
    base = ["embed_from=", "start_frac=0.0", "reward_mode=best_score", "value_bins=64", "value_min=-1",
            "value_max=15", "anneal=1", "anneal_end=10", "tgt_stakes=8",
            "deck_target=four_kind_dig", "reward_deck_beta=0.15", "deck_phi_good=1.0"]
    with pytest.raises(SystemExit, match="win_min / win_max"):
        parse(base).check()
    parse(base + ["win_min=-0.17", "win_max=1.17", "win_bins=67"]).check()
    with pytest.raises(SystemExit, match="win_min / win_max"):
        parse(base + ["win_hand_target=four_kind", "reward_win_hand=0.05",
                      "win_min=-0.17", "win_max=1.17", "win_bins=67"]).check()
    parse(base + ["win_hand_target=four_kind", "reward_win_hand=0.05",
                  "win_min=-0.17", "win_max=1.23", "win_bins=70"]).check()
    ek = expert_kwargs(dataclasses.asdict(Config(boost_jokers="j_family,j_dna", boost_jokers_mult=2.0,
                                                 boost_jokers_rare_mult=4.0, win_hand_target="four_kind",
                                                 reward_win_hand=0.05)))
    assert ek["boost_jokers_rare_mult"] == 4.0 and ek["win_hand_target"] == "four_kind"
    assert ek["reward_win_hand"] == 0.05
    c_split = Config(ban_jokers_frac=1.0, ban_jokers_frac_end=0.8, target_frac=0.6, target_frac_end=0.0,
                     expert_anneal_start=2000, expert_anneal_end=15000,
                     target_anneal_start=2882, target_anneal_end=5000, expert_anneal_shape="cosine",
                     embed_from="", start_frac=0.0).check()
    assert c_split.has_expert_anneal()
    b0, t0 = c_split.expert_schedule_at(2882)[:2]
    b5, t5 = c_split.expert_schedule_at(5000)[:2]
    b15, t15 = c_split.expert_schedule_at(15000)[:2]
    assert t0 == pytest.approx(0.6) and t5 == pytest.approx(0.0) and t15 == pytest.approx(0.0)
    assert b0 > 0.99 and 0.95 < b5 < 0.99 and b15 == pytest.approx(0.8)
    c_wo = Config(deck_target="four_kind_dig", reward_deck_beta=0.40, reward_deck_beta_end=0.10,
                  win_hand_target="four_kind", win_other_scale=0.25, win_other_scale_end=0.80,
                  expert_anneal_start=2000, expert_anneal_end=12000, expert_anneal_shape="cosine",
                  embed_from="", start_frac=0.0).check()
    assert c_wo.deck_beta_at(0) == pytest.approx(0.40) and c_wo.deck_beta_at(12000) == pytest.approx(0.10)
    assert c_wo.win_other_scale_at(2000) == pytest.approx(0.25) and c_wo.win_other_scale_at(12000) == pytest.approx(0.80)
    buf = AnnealBuffer(1, 2, 4, 3, torch.device("cpu"), torch.device("cpu"))
    steps = AnnealSteps(FakeEnv(2), FakePlan(2), deck_shaping=True, cfg=c_wo)
    steps.set_update(2000)
    f = np.zeros(2, bool)
    info = {"won_now": np.array([True, True]), "ante": np.array([8, 8]), "won": f.copy(),
            "win_hand_hit": np.array([True, False]), "deck_shaping": np.array([0.08, -0.04], np.float32)}
    steps.after_step(0, buf, {}, f.copy(), f.copy(), info)
    assert buf.r01[0].tolist() == pytest.approx([1.08, 0.21])
    steps.set_update(12000)
    steps.after_step(0, buf, {}, f.copy(), f.copy(), info)
    # At u12000: w_other=0.80, beta_scale=0.10/0.40=0.25 -> [1.0 + 0.02, 0.80 - 0.01]
    assert buf.r01[0].tolist() == pytest.approx([1.02, 0.79])
    with pytest.raises(SystemExit, match="deck_phi_good"):
        Config(deck_target="low_cards", reward_deck_beta=0.1, deck_phi_good=float("inf"),
               embed_from="", start_frac=0.0).check()


class FakeEnv:
    def __init__(self, E):
        self.n = E


class FakePlan:
    def __init__(self, E):
        self.stop_cur = np.zeros(E, np.int32)
        self.win_cur = np.zeros(E, np.int64)


@pytest.mark.parametrize("on", [False, True])
def test_the_win_heads_reward_adds_the_shaping(on):
    E = 3
    buf = AnnealBuffer(1, E, 4, 3, torch.device("cpu"), torch.device("cpu"))
    steps = AnnealSteps(FakeEnv(E), FakePlan(E), deck_shaping=on, win_hand=on)
    f = np.zeros(E, bool)
    info = {"won_now": np.array([True, False, False]), "ante": np.array([8, 3, 2]), "won": f.copy(),
            "deck_shaping": np.array([0.0, 0.05, -0.1], np.float32),
            "win_hand_bonus": np.array([0.05, 0.0, 0.0], np.float32)}
    steps.after_step(0, buf, {}, f.copy(), np.array([False, False, True]), info)
    want = [1.05, 0.05, -0.1] if on else [1.0, 0.0, 0.0]
    assert buf.r01[0].tolist() == pytest.approx(want)


def test_game_stats_split_the_shaping_by_outcome():
    from antezero_agent.logging.games import GameStats

    g = GameStats(2, deck_shaping=True)
    z = np.zeros(2)
    info = {"blinds": z, "earned": z, "hand_score": z, "deck_drop": z, "round_start": np.zeros(2, bool),
            "deck_shaping": np.array([0.03, -0.01]), "deck_phi0": np.array([0.2, 0.4]),
            "deck_phi": np.array([0.4, 0.3]), "won": np.array([True, False]), "ante": np.array([9, 4]),
            "score": z, "steps": z, "target": np.array([-1, -1])}
    g.step(z, info)
    for i in (0, 1):
        g.game_over(i, info, None, 16)
    row = g.row()
    assert row["deck_phi_gain_win"] == pytest.approx(0.2) and row["deck_phi_gain_loss"] == pytest.approx(-0.1)
    assert row["deck_shaping_win"] == pytest.approx(0.03) and row["deck_shaping_loss"] == pytest.approx(-0.01)
    assert row["deck_phi_final"] == pytest.approx(0.35) and row["deck_phi0"] == pytest.approx(0.3)
    assert "deck_phi0" not in GameStats(2).row()
