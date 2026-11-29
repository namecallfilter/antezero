"""A start pool from recordings: the shops and blind selections of each, for training episodes to start from.

    python -m antezero_bridge.pool POOL_DIR run1.bal run2.bal ...

The layout is the trainer's (`agent/pools/*`). `index.jsonl` has one line per start point: the
recording's file, the number of its actions before the point (`k`) and tags of the state there.
`recordings/` has each recording through its last point. A start point is the shop after a
Cash Out, or a blind selection after a shop or a skip, before the run is won. A recording
already in the pool is replaced.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from typing import Any

import antezero_sim

SUITS = {"S": "Spades", "H": "Hearts", "C": "Clubs", "D": "Diamonds"}
RANKS = {"T": "10", "J": "Jack", "Q": "Queen", "K": "King", "A": "Ace"}


def tags(state: dict[str, Any]) -> dict[str, Any]:
    """What a start point's state is filtered by, under the names of the trainer's pools."""
    cards = [card for area in ("deck", "hand", "discard") for card in state[area]]
    enhanced = Counter(card["key"] for card in cards if card["key"] != "c_base")
    faced = [card["card"] for card in cards if card["key"] != "m_stone"]
    suit, suited = Counter(SUITS[face[0]] for face in faced).most_common(1)[0]
    rank, ranked = Counter(RANKS.get(face[2:], face[2:]) for face in faced).most_common(1)[0]
    hands = state["hands"]
    top = max(hands, key=lambda hand: (hands[hand]["level"], hands[hand]["played"]))
    jokers = [card["key"] for card in state["jokers"]]
    return {"ante": state["ante"], "round": state["round"], "state": state["state"], "dollars": state["dollars"],
            "stake": state["stake"], "deck_name": state["back"], "challenge": state["challenge"] or "", "deck_size": len(cards),
            "enhanced": enhanced.total(), **{f"enh_{key}": count for key, count in enhanced.items()},
            "editions": sum(card["edition"] is not None for card in cards), "seals": sum(card["seal"] is not None for card in cards),
            "suit_top": suit, "suit_share": round(suited / len(cards), 4), "rank_top": rank, "rank_share": round(ranked / len(cards), 4),
            "faces": sum(face[2:] in ("J", "Q", "K") for face in faced), "jokers": jokers, "n_jokers": len(jokers),
            "cons": [card["key"] for card in state["consumables"]], "vouchers": sorted(state["used_vouchers"]),
            "top_hand": top, "top_level": hands[top]["level"]}


def points(text: str) -> tuple[list[str], list[tuple[int, dict[str, Any]]]]:
    """A recording's lines without comments, and its start points: each the number of actions before it and the state there."""
    rows = [row for raw in text.splitlines() if (row := raw.split("#")[0].strip())]
    found, before = [], None
    for k in range(len(rows)):
        try:
            game = antezero_sim.Game.from_recording(text, k)
        except ValueError:  # the run is over
            break
        name = game.seen()["state"]
        if k and ((name == "SHOP" and before == "ROUND_EVAL") or (name == "BLIND_SELECT" and (before != name or rows[k] == "skip"))):
            state = json.loads(game.state_json())
            if not state["won"]:
                found.append((k, state))
        before = name
    return rows, found


def build(pool: Path, recordings: list[Path]) -> None:
    """Adds the start points of `recordings` to the pool in the directory `pool`."""
    (pool / "recordings").mkdir(parents=True, exist_ok=True)
    index = pool / "index.jsonl"
    names = {path.name for path in recordings}
    entries = [entry for row in (index.read_text().splitlines() if index.exists() else []) if (entry := json.loads(row))["rec"] not in names]
    for path in recordings:
        rows, found = points(path.read_text())
        print(f"{path.name}: {len(found)} start points")
        if not found:
            continue
        (pool / "recordings" / path.name).write_text("".join(row + "\n" for row in rows[:found[-1][0] + 1]))
        entries += [{"rec": path.name, "k": k, "tags": {**tags(state), "rec": path.name, "k": k}} for k, state in found]
    index.write_text("".join(json.dumps({**entry, "id": at}, sort_keys=True) + "\n" for at, entry in enumerate(entries)))
    print(f"{pool}: {len(entries)} start points of {len({entry['rec'] for entry in entries})} recordings")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("pool", type=Path)
    parser.add_argument("recordings", type=Path, nargs="+")
    args = parser.parse_args()
    build(args.pool, args.recordings)


if __name__ == "__main__":
    main()
