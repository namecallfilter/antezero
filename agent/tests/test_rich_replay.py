"""Round trip of the `.rich` archive: the reader rebuilds the
sim's visible state at every step of the first recordings of a start pool."""

import dataclasses
import json
import os
from pathlib import Path

import antezero_sim
import pytest

from antezero_agent import rich_replay as R
from antezero_agent.replay_pack import Replay, pack_replays

ROOT = Path(__file__).resolve().parents[2]
RECORDINGS = ROOT / "agent/pools/human_gold_v2_ante6/recordings"
SIM = Path(os.environ.get("CARGO_TARGET_DIR", ROOT / "target")) / "release/examples" / (
    "rich_steps.exe" if os.name == "nt" else "rich_steps")
GAMES = 3

# One step of every kind and effect, with each way a number is stored.
TRACE = [
    ["hand", "Full House", "chips", 40.0], ["hand", "Full House", "mult", 4.0], ["played", 0, "scoring", None],
    ["played", 0, "chips", 11.0], ["joker", 0, "xmult", 1.25], ["joker", 1, "mult", 1 / 3],
    ["held", 2, "retrigger", None],
    ["consumable", 0, "xmult", 1.5], ["joker", 0, "dollars", -3.0], ["joker", 0, "message", None],
    ["played", 1, "debuffed", None], ["joker", 0, "level_up", None], ["hand", "Pair", "not_allowed", None],
    ["deck", None, "balance", 1234567.0], ["hand", "Full House", "score", 1e30],
]


def _replays() -> list[Replay]:
    return [Replay.from_bal(p.read_text()) for p in sorted(RECORDINGS.glob("*.bal"))[:GAMES]]


def _pool_steps(_sim: str, paths: list[str]):
    """`R._sim_steps` from the Python sim, which records no scoring trace: every played hand gets `TRACE`."""
    for path in paths:
        text = Path(path).read_text()
        lines = ["", *text.splitlines()[1:-1]]   # a start point cannot be a finished game: leave out the last line
        pool = antezero_sim.StartPool()
        ids = pool.add(text, list(range(len(lines))))
        yield [{"a": a, "s": json.loads(pool.state_json(i)), "t": TRACE if a.startswith("play ") else []}
               for a, i in zip(lines, ids)]


def _check_reader(rich: Path, games: list[list[dict]]) -> None:
    """The reader rebuilds the step records `games` from the archive `rich`."""
    rr = R.RichReplay(rich.read_bytes())
    assert len(rr) == len(games)
    for k, steps in enumerate(games):
        vb = R.ViewBuilder()
        want = [{"a": r["a"], "t": r["t"], "s": R.visible(vb.view(r["s"]))} for r in steps]
        got = [{"a": s["action"], "t": [list(t) for t in s["trace"]], "s": R.visible(s["state"])}
               for s in rr.steps(k)]
        assert len(got) > 100
        assert json.loads(json.dumps(got)) == json.loads(json.dumps(want)), f"game {k}"


def test_the_reader_rebuilds_the_states(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(R, "_sim_steps", _pool_steps)
    paths = []
    for k, r in enumerate(_replays()):
        paths.append(str(tmp_path / f"{k}.bal"))
        Path(paths[-1]).write_text(r.to_bal())
    rich = tmp_path / "games.rich"
    R.build(paths, "", rich, {}, workers=1)
    _check_reader(rich, list(_pool_steps("", paths)))


@pytest.mark.skipif(not SIM.exists(),
                    reason="build: cargo build --release -p sim --features score-trace --example rich_steps")
def test_the_reader_rebuilds_the_sim_steps(tmp_path: Path) -> None:
    replay, rich = tmp_path / "games.replay", tmp_path / "games.rich"
    replay.write_bytes(pack_replays(_replays()))
    R.main(["build", str(replay), str(rich), "--sim", str(SIM), "--workers", "2"])
    paths = []
    for k, r in enumerate(_replays()):
        paths.append(str(tmp_path / f"{k}.bal"))
        Path(paths[-1]).write_text(r.to_bal())
    _check_reader(rich, list(R._sim_steps(str(SIM), paths)))


def test_a_run_lost_on_the_final_boss_is_not_a_win(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The sim's `won` is also set when the final boss beats the run."""
    path = tmp_path / "0.bal"
    path.write_text(_replays()[0].to_bal())
    steps = next(_pool_steps("", [str(path)]))
    steps[-1]["s"].update(won=True, state="GAME_OVER")
    monkeypatch.setattr(R, "_sim_steps", lambda _sim, _paths: [steps])
    assert [i["won"] for i in R.build([str(path)], "", tmp_path / "g.rich", {}, workers=1)["info"]] == [False]


def test_the_metadata_names_the_seeds_and_decks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(R, "_sim_steps", _pool_steps)
    first = _replays()[0]
    short = [dataclasses.replace(first, seed=f"VALO{i}", actions=first.actions[:2]) for i in range(1, 5)]
    for replays, want in ((short, ("VALO{k:01d}", 1, False, first.deck)), (short[::-1], (None, None, None, None))):
        replay, rich = tmp_path / "g.replay", tmp_path / "g.rich"
        for rule in ("auto", None):   # with the seeds as a rule if they follow one, and with a header per game
            replay.write_bytes(pack_replays(replays, implicit_seq=rule))
            R.main(["build", str(replay), str(rich), "--sim", "", "--workers", "1"])
            meta = R.open_archive(rich).meta
            assert tuple(meta[k] for k in ("seed_scheme", "seed_start", "seed_letter_o", "decks")) == want


def test_open_archive_reads_both_formats(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(R, "_sim_steps", _pool_steps)
    replays = _replays()
    (tmp_path / "g.replay").write_bytes(pack_replays(replays))
    R.main(["build", str(tmp_path / "g.replay"), str(tmp_path / "g.rich"), "--sim", "", "--workers", "1"])
    a, b = R.open_archive(tmp_path / "g.replay"), R.open_archive(tmp_path / "g.rich")
    assert len(a) == len(b) == GAMES
    for k in range(GAMES):
        assert b.action_lines(k) == a.action_lines(k)[:-1]   # `_pool_steps` leaves out the last action
    (tmp_path / "x").write_bytes(b"neither")
    with pytest.raises(ValueError, match="BALR"):
        R.open_archive(tmp_path / "x")


def test_the_benchmark_archives_hold_the_same_games() -> None:
    a, b = (R.open_archive(ROOT / f"agent/benchmarks/test10k_129l_136i_136k.{ext}") for ext in ("replay", "rich"))
    assert len(a) == len(b) == 10_000
    want = ("TEST{k:04d}", True, "DECKS[k % 15]", 8)
    assert tuple(b.meta[k] for k in ("seed_scheme", "seed_letter_o", "decks", "stake")) == want
    for k in (0, 42, 9999):
        assert a.action_lines(k) == b.action_lines(k)
