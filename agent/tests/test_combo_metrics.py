"""The per-(deck, stake) W&B metrics of the interval tables: win rate (combo/<deck>_<stake>) and mean final ante
(combo_ante/<deck>_<stake>) over each combo's last 500 fresh games."""
from collections import deque
from types import SimpleNamespace

import pytest

from antezero_agent.env import BalatroEnv
from antezero_agent.logging import RunLogger, new_completion
from antezero_agent.logging.trackers import ConsTracker, HandTracker, JokerTracker


class FakeWandb:
    def __init__(self):
        self.logged = []

    def log(self, d, step):
        self.logged.append((step, d))


def test_each_combo_logs_its_win_rate_and_mean_ante(tmp_path):
    env = BalatroEnv()
    out = RunLogger(tmp_path, {"name": "c"}, SimpleNamespace(opts=[]), resume=False)
    out.wb = FakeWandb()
    combos = SimpleNamespace(
        games={("b_red", 8): 3, ("b_black", 8): 2}, wins={("b_red", 8): 1}, unlocked=set(), passed=set(),
        recent={("b_red", 8): deque([(1, 9), (0, 4), (0, 5)]), ("b_black", 8): deque([(0, 3), (0, 2)])})
    out.interval_tables(100, 6_553_600, 5, 5, new_completion(), ConsTracker(env.actions), JokerTracker(1),
                        HandTracker(1), combos, {})
    (step, per), = out.wb.logged
    assert step == 100
    assert per["combo/red_8"] == pytest.approx(1 / 3) and per["combo_ante/red_8"] == pytest.approx(6.0)
    assert per["combo/black_8"] == 0 and per["combo_ante/black_8"] == pytest.approx(2.5)
    # the same numbers as combos.csv's recent_win / recent_ante
    rows = (tmp_path / "combos.csv").read_text().splitlines()
    assert rows[0].endswith("recent_n,recent_win,recent_ante")
    assert sorted(r.split(",")[-3:] for r in rows[1:]) == [["2", "0.0000", "2.50"], ["3", "0.3333", "6.00"]]
