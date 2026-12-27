#!/usr/bin/env python3
"""Calibrate the win-kept deck shaping's normalisation (reward_deck_beta): for each expert's deck_target, the top 1%
(99th percentile) of the score over the final decks of every won game in the human Gold recordings (deck_phi_good),
and the score of a fresh deck of each kind at Gold (vanilla, for reference: the sim computes each game's own).
Every recording counts: no selection.

Phi^ = clip((score - vanilla_deck) / (good - vanilla_deck), 0, 1) with vanilla_deck the game's own fresh deck, so
Phi^ > 1 exactly when score > good, whatever the deck: the raw 99th percentile is also the 99th percentile on the
normalised scale (each recording against its own deck's vanilla), and one shared deck_phi_good serves every deck.
The reach targets draw each deck's base Gold round (hand size + 5 per discard: 18, Red 23, Painted 20).

The pool's recordings stop at their last start point, the blind selection (or shop) before the ante-8 boss, so none
replays to the win itself. As in the phi-eval analysis (antezero-phi agent/analysis/phi/load.py), a recording that
reaches the ante-8 boss counts as won, and its deck there (the deck the boss is fought with) is its final deck. A
recording that does replay to a win stops at the win.

Writes a JSON (per target: vanilla, good, the win count, percentiles and the share of wins above Phi^ 0.25 / 0.5)
that build_experts.py reads.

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
TARGETS = ("four_kind_reach", "four_kind_dig", "straight_reach", "straight_count", "straight", "flush_count",
           "suit_share", "low_cards", "held_mult", "face_cards", "concentration", "four_kind")
DECKS = ("b_red", "b_blue", "b_yellow", "b_green", "b_black", "b_magic", "b_nebula", "b_ghost", "b_abandoned",
         "b_checkered", "b_zodiac", "b_painted", "b_anaglyph", "b_plasma", "b_erratic")
QUANTILE = 0.99


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pool", type=Path, default=REPO_ROOT / "agent/pools/doc_human_gold_v1")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "agent/configs/experts/deck_phi_calibration.json")
    args = ap.parse_args()

    by_deck = {d: antezero_sim.balatro_deck_scores(f"seed DECKPHI0 deck {d} stake 8\n", list(TARGETS))[1]
               for d in DECKS}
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
        wins.append({"rec": rec.name, "scores": scores, "vanilla": list(stats["vanilla"]),
                     "deck_kind": rec.read_text().split("deck ", 1)[1].split()[0], "draw": int(stats["base_draw"]),
                     "cards": int(stats["cards"].shape[0]),
                     "hand_size": float(stats["hand_size"]), "jokers": list(stats["jokers"]),
                     "deck": stats["cards"].tolist()})
    s = np.array([w["scores"] for w in wins])
    v = np.array([w["vanilla"] for w in wins])
    out = {"pool": str(args.pool.relative_to(REPO_ROOT) if args.pool.is_absolute() else args.pool),
           "recordings": len(recs), "wins": len(wins), "losses": lost, "failed": failed,
           "decks_won": {d: sum(w["deck_kind"] == d for w in wins) for d in DECKS}, "quantile": QUANTILE,
           "targets": {}}
    for k, t in enumerate(TARGETS):
        col, own = s[:, k], v[:, k]
        good = float(np.quantile(col, QUANTILE))
        span = good - own
        hat = np.where(span > 0, np.clip((col - own) / np.where(span > 0, span, 1), 0, 1), 0)
        top = wins[int(col.argmax())]
        vals = [by_deck[d][k] for d in DECKS]
        out["targets"][t] = {"vanilla": by_deck["b_yellow"][k], "vanilla_min": min(vals), "vanilla_max": max(vals),
                             "vanilla_by_deck": {d: by_deck[d][k] for d in DECKS}, "good": good,
                             "p50": float(np.quantile(col, 0.5)), "p90": float(np.quantile(col, 0.9)),
                             "max": float(col.max()), "share_above_vanilla": float((col > own + 1e-12).mean()),
                             "share_hat_above_0.25": float((hat > 0.25).mean()),
                             "share_hat_above_0.5": float((hat > 0.5).mean()),
                             "top_deck": {"rec": top["rec"], "deck": top["deck_kind"], "cards": top["cards"],
                                          "jokers": top["jokers"]}}
    out["games"] = [{"rec": w["rec"], "deck": w["deck_kind"], "draw": w["draw"], "cards": w["cards"], "hand_size": w["hand_size"], "jokers": w["jokers"],
                     **dict(zip(TARGETS, w["scores"])),
                     **{f"vanilla_{t}": x for t, x in zip(TARGETS, w["vanilla"])}} for w in wins]
    args.out.write_text(json.dumps(out, indent=1) + "\n")
    print(f"{len(recs)} recordings: {len(wins)} won (reached the ante-8 boss), {lost} not, {len(failed)} failed")
    for name, err in failed:
        print(f"  failed {name}: {err}")
    print("wins by deck:", {d[2:]: n for d, n in out["decks_won"].items() if n})
    print(f"{'target':16s} {'vanilla':>8s} {'p50':>8s} {'p90':>8s} {'p99=good':>9s} {'max':>8s} {'>vanilla':>9s} "
          f"{'hat>.25':>8s} {'hat>.5':>7s}  top deck")
    for t, d in out["targets"].items():
        print(f"{t:16s} {d['vanilla']:8.4f} {d['p50']:8.4f} {d['p90']:8.4f} {d['good']:9.4f} {d['max']:8.4f} "
              f"{d['share_above_vanilla']:9.2f} {d['share_hat_above_0.25']:8.2f} {d['share_hat_above_0.5']:7.2f}  "
              f"{d['top_deck']['cards']} cards {d['top_deck']['deck']} {d['top_deck']['rec'][:30]}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
