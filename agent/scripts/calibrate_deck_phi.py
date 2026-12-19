#!/usr/bin/env python3
"""Calibrate the win-kept deck shaping's normalisation (reward_deck_beta): for each expert's deck_target, the score
of a vanilla deck (deck_phi_vanilla) and the 90th percentile of the score over the final decks of every won game in
the human Gold recordings (deck_phi_good). Every recording counts: no selection.

The pool's recordings stop at their last start point, the blind selection (or shop) before the ante-8 boss, so none
replays to the win itself. As in the phi-eval analysis (antezero-phi agent/analysis/phi/load.py), a recording that
reaches the ante-8 boss counts as won, and its deck there (the deck the boss is fought with) is its final deck. A
recording that does replay to a win stops at the win.

The vanilla deck is a fresh Yellow Deck at Gold stake (52 cards, hand size 8, 2 discards), no jokers.

Writes a JSON (per target: vanilla, good, the win count and percentiles) that build_experts.py reads.

Usage (PYTHONPATH must hold the antezero_sim build, e.g. <tree>/.pydeps):
    python agent/scripts/calibrate_deck_phi.py [--pool agent/pools/doc_human_gold_v1] \
        [--out agent/configs/experts/deck_phi_calibration.json]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import antezero_sim

REPO_ROOT = Path(__file__).resolve().parents[2]
TARGETS = ("four_kind_reach", "straight_reach", "suit_share", "low_cards", "held_mult", "face_cards",
           "concentration", "four_kind")
VANILLA_SCRIPT = "seed DECKPHI0 deck b_yellow stake 8\n"
QUANTILE = 0.9


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pool", type=Path, default=REPO_ROOT / "agent/pools/doc_human_gold_v1")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "agent/configs/experts/deck_phi_calibration.json")
    args = ap.parse_args()

    won0, vanilla, _ = antezero_sim.balatro_deck_scores(VANILLA_SCRIPT, list(TARGETS))
    assert not won0
    recs = sorted((args.pool / "recordings").glob("*.bal"))
    wins, failed, lost = [], [], 0
    for rec in recs:
        try:
            won, scores, stats = antezero_sim.balatro_deck_scores(rec.read_text(), list(TARGETS))
        except ValueError as e:
            failed.append((rec.name, str(e)))
            continue
        if not (won or stats["final_boss_next"]):
            lost += 1
            continue
        wins.append({"rec": rec.name, "scores": scores, "cards": int(stats["cards"].shape[0]),
                     "hand_size": float(stats["hand_size"]), "jokers": list(stats["jokers"]),
                     "deck": stats["cards"].tolist()})
    s = np.array([w["scores"] for w in wins])
    out = {"pool": str(args.pool.relative_to(REPO_ROOT) if args.pool.is_absolute() else args.pool),
           "recordings": len(recs), "wins": len(wins), "losses": lost, "failed": failed,
           "vanilla_deck": VANILLA_SCRIPT.strip(), "quantile": QUANTILE, "targets": {}}
    for k, t in enumerate(TARGETS):
        col = s[:, k]
        out["targets"][t] = {"vanilla": vanilla[k], "good": float(np.quantile(col, QUANTILE)),
                             "p50": float(np.quantile(col, 0.5)), "p10": float(np.quantile(col, 0.1)),
                             "max": float(col.max()), "share_above_vanilla": float((col > vanilla[k] + 1e-12).mean())}
    out["games"] = [{"rec": w["rec"], "cards": w["cards"], "hand_size": w["hand_size"], "jokers": w["jokers"],
                     **dict(zip(TARGETS, w["scores"]))} for w in wins]
    args.out.write_text(json.dumps(out, indent=1) + "\n")
    print(f"{len(recs)} recordings: {len(wins)} won (reached the ante-8 boss), {lost} not, {len(failed)} failed")
    for name, err in failed:
        print(f"  failed {name}: {err}")
    print(f"{'target':16s} {'vanilla':>8s} {'p10':>8s} {'p50':>8s} {'p90=good':>9s} {'max':>8s} {'>vanilla':>9s}")
    for t, d in out["targets"].items():
        print(f"{t:16s} {d['vanilla']:8.4f} {d['p10']:8.4f} {d['p50']:8.4f} {d['good']:9.4f} {d['max']:8.4f} "
              f"{d['share_above_vanilla']:9.2f}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
