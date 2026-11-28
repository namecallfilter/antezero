"""The start-pool anneal and the combo weights of the curriculum (antezero_agent.rl)."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from antezero_agent.rl.config import Config, as_dict, combo_weight_table, parse
from antezero_agent.rl.curriculum import Combos, StartStates
from antezero_agent.rl.env import DECKS


def stub_env(n=4):
    return SimpleNamespace(n=n, set_deck=lambda *a: None, set_start=lambda *a: None)


# ---- start_frac anneal ----------------------------------------------------------------------------------------------

def test_without_an_end_the_share_stays_start_frac():
    cfg = parse([])
    assert [cfg.start_frac_at(u) for u in (0, 500, 10**6)] == [0.2, 0.2, 0.2]


def test_the_share_anneals_linearly_then_holds():
    cfg = parse(["start_frac=0.2", "start_frac_end=0", "start_frac_anneal_updates=20000"])
    assert cfg.start_frac_at(0) == pytest.approx(0.2)
    assert cfg.start_frac_at(5000) == pytest.approx(0.15)
    assert cfg.start_frac_at(10000) == pytest.approx(0.1)
    assert cfg.start_frac_at(20000) == pytest.approx(0.0)
    assert cfg.start_frac_at(50000) == pytest.approx(0.0)
    up = parse(["start_frac=0", "start_frac_end=0.4", "start_frac_anneal_updates=10"])
    assert up.start_frac_at(5) == pytest.approx(0.2)


@pytest.mark.parametrize("args", [["start_frac_end=1.5", "start_frac_anneal_updates=10"],
                                  ["start_frac_end=0"]])
def test_bad_anneals_are_rejected(args):
    with pytest.raises(SystemExit):
        parse(args)


def test_start_states_draw_with_the_annealed_share(monkeypatch):
    import antezero_agent.rl.curriculum as cur
    pts = [{"sid": i, "tags": {"ante": 3}} for i in range(5)]
    monkeypatch.setattr(cur, "load_pool", lambda *a, **k: (object(), pts))
    cfg = parse(["start_frac=0.5", "start_frac_end=0", "start_frac_anneal_updates=100"])
    s = StartStates(cfg, stub_env(64), "pool", seed=0, update=0)
    s.start()
    assert 0 < (s.nxt >= 0).sum() < 64
    s.set_update(100)
    assert s.frac == 0
    for i in range(64):
        s.assign(i)
    assert (s.nxt < 0).all()
    # resumed after the anneal: the first games already use the end share
    s1 = StartStates(cfg, stub_env(64), "pool", seed=0, update=150)
    assert s1.frac == 0
    s1.start()
    assert (s1.nxt < 0).all()
    # a pool is loaded when only the end share is positive
    s0 = StartStates(parse(["start_frac=0", "start_frac_end=0.3", "start_frac_anneal_updates=10"]), stub_env(), "p",
                     seed=0, update=0)
    assert s0.on and s0.frac == 0


# ---- combo weights --------------------------------------------------------------------------------------------------

GOLD = {"default": [0, 0, 0, 0, 0, 0, 0, 1], "b_black": [0, 0, 0, 0, 0, 0, 0, 2], "b_plasma": [0, 0, 0, 0, 0, 0, 0, 2]}


def test_empty_weights_keep_the_old_draws():
    """combo_weights={} samples exactly as before: the same combos from the same RNG state."""
    cfg = parse(["stake_only=0"])
    a, b = Combos(cfg, stub_env(), np.random.default_rng(7)), Combos(cfg, stub_env(), np.random.default_rng(7))
    ref = [a.all_combos[a.rng.integers(len(a.all_combos))] for _ in range(200)]
    assert [b._sample() for _ in range(200)] == ref


def test_sampling_frequencies_match_the_weights():
    cfg = parse([f"combo_weights={GOLD!r}"])
    c = Combos(cfg, stub_env(), np.random.default_rng(0))
    assert sorted(c.all_combos) == sorted((d, 8) for d in DECKS)
    n = 170_000
    counts = {}
    for _ in range(n):
        k = c._sample()
        counts[k] = counts.get(k, 0) + 1
    total_w = len(DECKS) - 2 + 2 * 2
    for d in DECKS:
        want = (2 if d in ("b_black", "b_plasma") else 1) / total_w
        assert counts[(d, 8)] / n == pytest.approx(want, abs=0.004), d


def test_there_are_no_challenge_runs():
    """This sim plays no challenge runs: no Jokerless combo, and challenge=jokerless is refused (it used to play a
    plain Red deck at White stake under the Jokerless label)."""
    assert len(combo_weight_table({"default": [1] * 8})) == len(DECKS) * 8
    for args in (["stake_only=0"], ["all_stakes=0", "stake_only=0", "all_white=1"]):
        c = Combos(parse(args), stub_env(), np.random.default_rng(0))
        assert all(d in DECKS for d, _ in c.all_combos + [(d, 1) for d in c.all_white])
    with pytest.raises(SystemExit):
        parse(["all_stakes=0", "stake_only=0", "challenge=jokerless"])


@pytest.mark.parametrize("cw", [
    {"b_nope": [1] * 8},                          # unknown deck
    {"default": [1] * 7},                         # 7 weights
    {"default": [1] * 9},                         # 9 weights
    {"default": [1, 1, 1, 1, 1, 1, 1, -1]},       # negative
    {"default": [1, 1, 1, 1, 1, 1, 1, "x"]},      # not a number
    {"default": [1, 1, 1, 1, 1, 1, 1, float("inf")]},
    {"default": [0] * 8},                         # nothing positive
    {"jokerless": [1, 0, 0, 0, 0, 0, 0, 0]},      # no challenge runs
])
def test_bad_weight_tables_are_rejected(cw):
    with pytest.raises(SystemExit):
        parse([f"combo_weights={cw!r}"])


def test_weights_need_all_stakes_and_exclude_stakes():
    with pytest.raises(SystemExit):
        parse([f"combo_weights={GOLD!r}", "all_stakes=0"])
    with pytest.raises(SystemExit):
        parse([f"combo_weights={GOLD!r}", "stakes=1,2"])
    with pytest.raises(SystemExit):
        parse(["combo_weights=not-a-dict"])


def test_weights_parse_from_yaml_and_land_in_the_config_dict(tmp_path):
    y = tmp_path / "c.yaml"
    y.write_text("combo_weights:\n  default:  [0, 0, 0, 0, 0, 0, 0, 1]\n  b_black:  [0, 0, 0, 0, 0, 0, 0, 2]\n")
    cfg = parse([str(y)])
    assert cfg.combo_weights == {"default": [0] * 7 + [1], "b_black": [0] * 7 + [2]}
    d = json.loads(json.dumps(as_dict(cfg)))
    assert d["combo_weights"] == cfg.combo_weights
    assert Config().combo_weights == {} and Config().combo_weights is not Config().combo_weights
