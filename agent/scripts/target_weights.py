"""Popularity-inverse target weights for the target-joker curriculum (config `target_weights`).

    python scripts/target_weights.py runs/109d [--from-update 5000] [--clip 10] [--out data/target_weights_109d.json]

Reads <run_dir>/jokers.csv (columns update,steps,games,interval_games,joker,runs,wins,losses,ante_sum,blinds: per
logged interval, the games that ended holding each joker). Each joker's held share is the sum of its `runs` over the
intervals with update >= --from-update, divided by the games of those intervals (each interval's `interval_games`
counted once, so an interval in which a joker was never held counts as 0 runs). Use a run without targeting
(target_frac=0) so the shares are the policy's own choices.

weight = 1 / share, so rarely held jokers are drawn more often. The weights are then clipped to a max/min ratio of
--clip around their geometric mean: kept within [c / sqrt(clip), c * sqrt(clip)] for c the geometric mean of the
finite weights (a joker never held gets the top), and scaled to mean 1. Legendary jokers (never a target) are
left out. Keys are written with the `j_` prefix that target_jokers uses.
"""
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

LEGENDARY = {"caino", "triboulet", "yorick", "chicot", "perkeo"}


def held_shares(rows, from_update):
    """{joker: held share} from jokers.csv rows, over the intervals with update >= from_update."""
    games, runs = {}, defaultdict(float)
    for r in rows:
        u = int(r["update"])
        if u < from_update:
            continue
        games[u] = int(r["interval_games"])
        runs[r["joker"]] += float(r["runs"])
    total = sum(games.values())
    if total <= 0:
        raise SystemExit(f"no games in intervals with update >= {from_update}")
    jokers = {r["joker"] for r in rows}
    return {j: runs[j] / total for j in sorted(jokers)}


def weights_from_shares(shares, clip):
    """1 / share, clipped to a max/min ratio of `clip` around the geometric mean, scaled to mean 1."""
    raw = {j: (1.0 / s if s > 0 else math.inf) for j, s in shares.items()}
    finite = [w for w in raw.values() if math.isfinite(w)]
    if not finite:
        raise SystemExit("no joker was ever held")
    center = math.exp(sum(math.log(w) for w in finite) / len(finite))
    lo, hi = center / math.sqrt(clip), center * math.sqrt(clip)
    w = {j: min(max(v, lo), hi) for j, v in raw.items()}
    mean = sum(w.values()) / len(w)
    return {j: v / mean for j, v in w.items()}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--from-update", type=int, default=5000)
    ap.add_argument("--clip", type=float, default=10.0, help="largest max/min weight ratio")
    ap.add_argument("--out", type=Path, default=None, help="output JSON (default: <run_dir>/target_weights.json)")
    args = ap.parse_args(argv)
    if args.clip < 1:
        raise SystemExit("--clip must be >= 1")
    with open(args.run_dir / "jokers.csv", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["joker"] not in LEGENDARY]
    shares = held_shares(rows, args.from_update)
    weights = weights_from_shares(shares, args.clip)
    out = {("j_" + j if not j.startswith("j_") else j): round(w, 6) for j, w in weights.items()}
    path = args.out or args.run_dir / "target_weights.json"
    path.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    order = sorted(weights, key=lambda j: (-weights[j], shares[j]))   # ties (clipped) by held share
    top, bottom = max(weights.values()), min(weights.values())
    n_top = sum(math.isclose(w, top) for w in weights.values())
    n_bottom = sum(math.isclose(w, bottom) for w in weights.values())
    print(f"{len(out)} jokers -> {path}  (max/min {top / bottom:.2f}; {n_top} clipped at the top, "
          f"{n_bottom} at the bottom)")
    for name, part in (("highest", order[:10]), ("lowest", order[-10:])):
        print(f"{name}: " + ", ".join(f"{j} {weights[j]:.3f} (held {shares[j]:.4f})" for j in part))
    return out


if __name__ == "__main__":
    main()
