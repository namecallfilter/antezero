"""Deck-fixing metrics: how far a run has reshaped its deck.

Per round (taken when the round starts: its first hand is drawn, nothing played or discarded yet):

- rank_entropy:  Shannon entropy (bits) of the deck's ranks       (standard 52-card deck: log2 13 = 3.70)
- suit_entropy:  Shannon entropy (bits) of the deck's suits       (standard: log2 4 = 2.00)
- idol_entropy:  Shannon entropy (bits) of rank+suit (exact card) (standard: log2 52 = 5.70)
- unreachable:   cards still undrawn at the round's last hand if every earlier hand and discard used 5 cards:
                 max(0, deck - hand_size - 5 * (hands + discards - 1))  (Red deck at Gold stake: 52 - 8 - 5*6 = 14)

The deck is every playing card the run owns (draw pile, hand, played and discarded). Stone cards have no rank or
suit, so they count as one extra category ("stone") in all three entropies. Wild cards count under their printed
suit. The sim computes the same numbers during training (`deck_metrics` in the step infos, logged per game as
deck_*; `reward_deckfix` pays for new lows of idol_entropy); this module measures them from `.bal` scripts replayed
in the sim, so human recordings and any agent's episodes go through the same code:

    python -m antezero_agent.rl.deckfix baseline
    python -m antezero_agent.rl.deckfix measure DIR_OR_BAL ... --out rounds.csv
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np

STONE = 6  # Enhancement::Stone
DECKS = ["b_red", "b_blue", "b_yellow", "b_green", "b_black", "b_magic", "b_nebula", "b_ghost",
         "b_abandoned", "b_checkered", "b_zodiac", "b_painted", "b_anaglyph", "b_plasma", "b_erratic"]
FIELDS = ["rank_entropy", "suit_entropy", "idol_entropy", "unreachable", "deck_size"]


def entropy(counts) -> float:
    """Shannon entropy in bits of a histogram."""
    c = np.asarray([v for v in counts if v > 0], dtype=np.float64)
    if c.size == 0:
        return 0.0
    p = c / c.sum()
    return float(-(p * np.log2(p)).sum())


def deck_metrics(stats: dict) -> dict:
    """The metrics of one `deck_stats()` dict (from `BalatroEnv` or `StartPool`).

    `unreachable` is only meaningful at a round start: after a round the game resets hands/discards left but keeps
    the played/used counts, so they would be counted twice."""
    cards = np.asarray(stats["cards"]).reshape(-1, 3)
    stone = cards[:, 2] == STONE
    ranks = Counter(("stone",) if s else (int(r),) for (r, _, _), s in zip(cards, stone))
    suits = Counter(("stone",) if s else (int(u),) for (_, u, _), s in zip(cards, stone))
    idol = Counter(("stone",) if s else (int(r), int(u)) for (r, u, _), s in zip(cards, stone))
    n = len(cards)
    hands = stats["hands_left"] + stats["hands_played"]
    discards = stats["discards_left"] + stats["discards_used"]
    reach = stats["hand_size"] + 5 * max(0.0, hands + discards - 1)
    return {"rank_entropy": entropy(ranks.values()), "suit_entropy": entropy(suits.values()),
            "idol_entropy": entropy(idol.values()), "unreachable": max(0.0, n - reach), "deck_size": n}


def action_lines(script: str) -> int:
    """The number of action lines in a .bal script (every non-empty line after the header)."""
    lines = [ln.split("#")[0].strip() for ln in script.splitlines()]
    lines = [ln for ln in lines if ln]
    return max(0, len(lines) - 1)


def replay_rounds(script: str) -> tuple[list[dict], dict]:
    """Every round start of a .bal script, replayed in the sim: one dict per round (ante, round, metrics).

    Action counts the sim can't replay to (a recording quirk, or sim drift) are left out; `info` gives how many
    were, the last count that replays and the sim's reason for the last refused one. The count after a lost game's
    last action is no game state at all, so it is not counted as skipped (`info["ended"]` is set instead)."""
    from .env import StartPool

    n = action_lines(script)
    header = script.splitlines()[0].split()
    info = {"deck": header[header.index("deck") + 1] if "deck" in header else "b_red",
            "stake": int(header[header.index("stake") + 1]) if "stake" in header else 1,
            "actions": n, "replayed": n, "skipped": 0, "ended": False, "error": ""}
    pool = StartPool()
    ids = pool.add(script, list(range(n + 1)))
    ok = np.flatnonzero(ids >= 0)
    bad = np.flatnonzero(ids < 0)
    info["error"] = pool.error()
    if bad.tolist() == [n] and info["error"].startswith("the run is over"):
        bad, info["ended"], info["error"] = bad[:0], True, ""
    info["skipped"] = int(bad.size)
    info["replayed"] = n if info["ended"] else int(ok.max()) if ok.size else 0
    rounds, seen = [], set()
    for i in ids[ok]:
        s = pool.deck_stats(i)
        if not s["selecting_hand"] or s["hands_played"] or s["discards_used"]:
            continue
        key = (s["ante"], s["round"])
        if key in seen:
            continue
        seen.add(key)
        rounds.append({"ante": s["ante"], "round": s["round"], **deck_metrics(s)})
    return rounds, info


def baseline(erratic_seeds: int = 200, stake: int = 8) -> list[dict]:
    """Each deck's metrics at its first round (Erratic: the mean over `erratic_seeds` seeds)."""
    from .env import BalatroEnv

    out = []
    for deck in DECKS:
        rows = []
        for k in range(erratic_seeds if deck == "b_erratic" else 1):
            env = BalatroEnv(deck=deck, stake=stake)
            env.reset(seed=f"BASE{k:04d}")
            # select the Small Blind, so the round counters are the round's own
            env.step((env.actions.index("SELECT_BLIND"), ()))
            rows.append(deck_metrics(env.deck_stats()))
        row = {"deck": deck, **{f: float(np.mean([r[f] for r in rows])) for f in FIELDS}}
        if len(rows) > 1:
            row.update({f"{f}_min": float(np.min([r[f] for r in rows])) for f in FIELDS[:3]})
            row.update({f"{f}_max": float(np.max([r[f] for r in rows])) for f in FIELDS[:3]})
        out.append(row)
    return out


def _bal_files(paths):
    for p in map(Path, paths):
        yield from sorted(p.glob("*.bal")) if p.is_dir() else [p]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("baseline", help="every deck's metrics at its first round")
    b.add_argument("--stake", type=int, default=8)
    b.add_argument("--erratic-seeds", type=int, default=200)
    b.add_argument("--out", default="")
    m = sub.add_parser("measure", help="replay .bal scripts and write one row per round start")
    m.add_argument("paths", nargs="+")
    m.add_argument("--group", default="")
    m.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    if a.cmd == "baseline":
        rows = baseline(a.erratic_seeds, a.stake)
        for r in rows:
            print(f"{r['deck']:12s} " + " ".join(f"{f}={r[f]:.3f}" for f in FIELDS))
        if a.out:
            with open(a.out, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
                w.writeheader()
                w.writerows(rows)
        return

    cols = ["group", "file", "deck", "stake", "actions", "replayed", "skipped", "ended", "error", "ante", "round",
            *FIELDS]
    n_ok = n_cut = 0
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for path in _bal_files(a.paths):
            rounds, info = replay_rounds(path.read_text())
            n_ok += 1
            n_cut += bool(info["skipped"])
            for r in rounds:
                w.writerow({"group": a.group, "file": path.name, **info, **r})
            if info["skipped"]:
                print(f"{path.name}: {info['skipped']} of {info['actions'] + 1} action counts don't replay, last "
                      f"replayed {info['replayed']} ({info['error']})", flush=True)
    print(f"{n_ok} scripts ({n_cut} with counts that don't replay) -> {a.out}")


if __name__ == "__main__":
    main()
