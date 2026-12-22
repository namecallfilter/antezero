"""Tests for string seeds in BalatroVecEnv / GreedyEval and TEST/VAL benchmark suites."""
import numpy as np
import pytest

from antezero_agent.env import DECKS, BalatroEnv, BalatroVecEnv
from antezero_agent.evaluation import BENCH_SUITES, SEED0, make_seed_fn


def test_bench_suites_seed_formatting():
    fn_test = make_seed_fn("test")
    assert fn_test(0) == "TEST0000"
    assert fn_test(42) == "TEST0042"
    assert fn_test(9999) == "TEST9999"
    assert BENCH_SUITES["test"]["games"] == 10_000
    assert BENCH_SUITES["test"]["stake"] == 8

    fn_val = make_seed_fn("val")
    assert fn_val(0) == "VAL00000"
    assert fn_val(1234) == "VAL01234"
    assert fn_val(9999) == "VAL09999"

    fn_dev = make_seed_fn("dev")
    assert fn_dev(0) == SEED0
    assert fn_dev(7) == SEED0 + 7

    fn_custom = make_seed_fn(prefix="EVAL", width=3)
    assert fn_custom(5) == "EVAL005"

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


def test_vec_env_reset_some_and_step_str_seeds():
    vec = BalatroVecEnv(2, threads=2, endless_ante=8)
    vec.set_deck(0, "b_red", 8)
    vec.set_deck(1, "b_blue", 8)
    vec.reset(seeds=["TEST0000", "TEST0001"])

    obs0_before = vec.obs_buffer[0].copy()
    vec.reset_some([1], ["VAL00099"])
    np.testing.assert_array_equal(vec.obs_buffer[0], obs0_before)

    single = BalatroEnv(deck="b_blue", stake=8, endless_ante=8)
    single.reset(seed="VAL00099")
    np.testing.assert_array_equal(vec.obs_buffer[1], single._buf)
    single.close()

    # Step with string reset_seeds succeeds cleanly
    first_legal = np.array([int(np.flatnonzero(vec._masks[i])[0]) for i in range(2)], dtype=np.int32)
    _, _, _, _, info = vec.step(first_legal, reset_seeds=["TEST0010", "TEST0011"])
    assert not info["illegal"].any()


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
