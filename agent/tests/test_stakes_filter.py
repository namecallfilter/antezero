"""stakes=1,2,3 (with all_stakes): games sample every deck at those stakes only, no Jokerless."""
from types import SimpleNamespace

import numpy as np

from antezero_agent.rl.curriculum import Combos
from antezero_agent.rl.config import parse
from antezero_agent.rl.env import DECKS


def test_stakes_limits_the_combos():
    cfg = parse(["--preset", "run95", "stakes=1,2,3"])
    assert cfg.stakes == "1,2,3"
    c = Combos(cfg, SimpleNamespace(n=4), np.random.default_rng(0))
    assert set(c.all_combos) == {(d, s) for d in DECKS for s in (1, 2, 3)}
    assert {c._sample()[1] for _ in range(500)} == {1, 2, 3}
