"""Tests for string seeds in BalatroVecEnv / GreedyEval and TEST/VAL benchmark suites."""
import json

import numpy as np
import pytest
import torch

from antezero_agent import eval_bench, models
from antezero_agent.config import as_dict, parse
from antezero_agent.env import DECKS, BalatroEnv, BalatroVecEnv
from antezero_agent.evaluation import BENCH_SUITES, SEED0, make_seed_fn
from test_rl_train import TINY


def test_bench_suites_seed_formatting():
    fn_test = make_seed_fn("test")
    assert fn_test(0) == "TESTOOOO"
    assert fn_test(42) == "TESTOO42"
    assert fn_test(9999) == "TEST9999"
    assert BENCH_SUITES["test"]["games"] == 10_000
    assert BENCH_SUITES["test"]["stake"] == 8

    fn_val = make_seed_fn("val")
    assert fn_val(0) == "VALOOOOO"
    assert fn_val(1234) == "VALO1234"
    assert fn_val(9999) == "VALO9999"

    fn_dev = make_seed_fn("dev")
    assert fn_dev(0) == SEED0
    assert fn_dev(7) == SEED0 + 7

    fn_custom = make_seed_fn(prefix="EVAL", width=3)
    assert fn_custom(5) == "EVALOO5"

    with pytest.raises(ValueError, match="unknown suite"):
        make_seed_fn("bogus")


def test_vec_env_str_seeds_match_single_env():
    seeds = ["TEST0000", "TEST0001", "VAL00042", "TEST9999"]
    decks = [DECKS[i % len(DECKS)] for i in range(len(seeds))]

    vec = BalatroVecEnv(len(seeds), threads=2, endless_ante=8)
    for i, d in enumerate(decks):
        vec.set_deck(i, d, 8)
    vec.reset(seeds=seeds)

    for i, (seed, deck) in enumerate(zip(seeds, decks)):
        single = BalatroEnv(deck=deck, stake=8, endless_ante=8)
        single.reset(seed=seed)
        np.testing.assert_array_equal(vec.obs_buffer[i], single._buf)
        np.testing.assert_array_equal(vec._masks[i], single._mask)
        single.close()


def test_vec_env_step_str_seeds_start_the_next_games():
    vec = BalatroVecEnv(2, threads=2, endless_ante=8, max_steps=5)
    vec.reset(seeds=["TESTOOOO", "TESTOOO1"])
    nxt, ended = ["TESTOO1O", "TESTOO11"], set()
    for _ in range(5):
        first_legal = np.array([np.flatnonzero(m)[0] for m in vec._masks], dtype=np.int32)
        _, _, term, trunc, _ = vec.step(first_legal, reset_seeds=nxt)
        for i in np.flatnonzero(term | trunc):
            single = BalatroEnv(endless_ante=8, max_steps=5)
            single.reset(seed=nxt[i])
            np.testing.assert_array_equal(vec.obs_buffer[i], single._buf)
            ended.add(int(i))
    assert ended == {0, 1}


@pytest.mark.parametrize("dtype", ["U", "S", object])
def test_vec_env_str_seed_arrays_play_the_same_games(dtype):
    seeds = ["TESTOOOO", "TESTOOO1"]
    vec = BalatroVecEnv(2, threads=2)
    vec.reset(seeds=seeds)
    want = vec.obs_buffer.copy()
    vec.reset(seeds=np.array(seeds, dtype=dtype))
    np.testing.assert_array_equal(vec.obs_buffer, want)


def _checkpoint(path, *args):
    cfg = parse([*TINY, "embed_from=", "start_pool=", "all_stakes=1", *args])
    torch.manual_seed(0)
    net = models.build(cfg, BalatroEnv().groups, torch.device("cpu"))
    path.mkdir()
    torch.save({"model": net.model.state_dict(), "config": models.model_config(cfg)}, path / "model.pt")
    (path / "config.json").write_text(json.dumps(as_dict(cfg)))
    return str(path)


@pytest.mark.parametrize("args", [
    (),
    ("joker_filters=1", "joker_filter_gate_bias=4.0"),
    ("readout_tokens=4", "readout_mode=split"),
], ids=["plain", "joker_filters", "readouts"])
def test_an_ensemble_of_one_model_twice_plays_as_the_model(tmp_path, args):
    ckpt = _checkpoint(tmp_path / "a", *args)
    opts = ["--games", "60", "--envs", "20", "--threads", "2"]
    eval_bench.main([ckpt, *opts, "--out", str(tmp_path / "one")])
    eval_bench.main([ckpt, ckpt, *opts, "--out", str(tmp_path / "two")])
    assert (tmp_path / "one/games.csv").read_text() == (tmp_path / "two/games.csv").read_text()
    assert json.loads((tmp_path / "two/summary.json").read_text())["illegal"] == 0


def test_missing_and_differing_env_settings_warn(tmp_path):
    a, b = _checkpoint(tmp_path / "a"), _checkpoint(tmp_path / "b", "max_steps=77")
    opts = ["--games", "2", "--envs", "2", "--threads", "2"]
    with pytest.warns(UserWarning, match="max_steps"):
        eval_bench.main([a, b, *opts])
    (tmp_path / "a/config.json").unlink()
    with pytest.warns(UserWarning, match="does not exist"):
        eval_bench.main([a, *opts])


def test_vec_env_str_seed_validation():
    vec = BalatroVecEnv(2, threads=2)
    with pytest.raises(ValueError, match="length"):
        vec.reset(seeds=["TEST0000"])
    with pytest.raises(ValueError, match="whitespace"):
        vec.reset(seeds=["TEST 000", "TEST0001"])
    with pytest.raises(ValueError, match="whitespace"):
        vec.reset(seeds=["TEST#000", "TEST0001"])
    with pytest.raises(ValueError, match="whitespace"):
        vec.reset(seeds=["", "TEST0001"])
