"""reward_mode=clears: reward_blind per blind cleared (the winning boss too), skips paid with the next clear, the win,
no loss partial credit (sim/tests/clear_rewards.rs tests the env's payments; this tests the config and options)."""
import dataclasses

import pytest

from antezero_agent.config import parse
from antezero_agent.env import BalatroEnv, env_kwargs

CLEARS = ["reward_mode=clears", "reward_blind=0.25", "reward_win=6", "win_log=0", "endless_ante=8", "embed_from="]


def test_clears_sets_the_final_blind_and_no_partial_credit():
    cfg = parse(CLEARS)
    opts = env_kwargs(dataclasses.asdict(cfg))
    assert opts["reward_final_blind"] is True and opts["reward_lose_partial"] is False
    assert opts["reward_skip_deferred"] is True and opts["reward_win_log"] is False
    assert (opts["reward_blind"], opts["reward_win"], opts["endless_ante"]) == (0.25, 6.0, 8)
    env = BalatroEnv(**opts)   # (the env takes the options)
    env.reset(seed=0)


def test_blinds_mode_options_are_unchanged():
    opts = env_kwargs(dataclasses.asdict(parse(["embed_from="])))
    assert "reward_final_blind" not in opts and "reward_lose_partial" not in opts


@pytest.mark.parametrize("bad", ["win_log=1", "reward_skip_deferred=0", "endless_ante=16"])
def test_clears_refuses_settings_that_change_its_returns(bad):
    with pytest.raises(SystemExit, match="clears"):
        parse(CLEARS + [bad])

