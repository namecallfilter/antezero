"""The final-boss eval of a checkpoint, standalone: the greedy evaluation's first `games` games (game k: seed
900,000,000 + k on the k-th of the 15 decks, at the stake), each that reaches the ante-8 boss blind select also played
from there against every showdown boss and the combo boss (evaluation.BossForks, boss_summary).

    python -m antezero_agent.eval_boss runs/129c --games 1000 --stake 8 --envs 250 --device cuda --out DIR

Writes DIR/boss_summary.json (the summary, the timings and the settings) and DIR/boss_games.csv (a row per game: its
deck, whether it won, the boss it first had at the boss blind select and the one it played, each copy's result and the
build score). With --plain, the same games are first played without the copies, to time the eval's extra cost."""
import argparse
import csv
import json
import math
import time
from pathlib import Path

import torch

from .env import DECKS, FINAL_BOSSES, BalatroEnv
from .eval_jokers import load_policy
from .evaluation import GreedyEval, boss_name
from .models import Net


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint", help="run directory (config.json + model.pt / ckpt.pt) or a .pt file")
    ap.add_argument("--games", type=int, default=1000, help="the first N games of the greedy evaluation")
    ap.add_argument("--stake", type=int, default=8)
    ap.add_argument("--envs", type=int, default=250, help="eval envs (each has 6 more for the copies)")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--amp", action="store_true", help="bf16 autocast (CUDA / ROCm)")
    ap.add_argument("--each", type=float, default=0.2, help="build score weight of each showdown boss")
    ap.add_argument("--combo", type=float, default=0.5, help="build score weight of the combo boss")
    ap.add_argument("--hide-final-boss", action=argparse.BooleanOptionalAction, default=None,
                    help="override hide_final_boss (default: inherit from the checkpoint's config)")
    ap.add_argument("--plain", action="store_true", help="also time the same games without the copies")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    dev = torch.device(a.device)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    groups = BalatroEnv().groups
    model, cfg = load_policy(a.checkpoint, groups, dev)
    net = Net(model, model.pick_cards, model.pick_cards)
    cfg.eval_games, cfg.num_envs, cfg.env_threads = a.games, a.envs, a.threads
    cfg.eval_boss_each, cfg.eval_boss_combo = a.each, a.combo
    if a.hide_final_boss is not None:
        cfg.hide_final_boss = a.hide_final_boss
    combos = [(d, a.stake) for d in DECKS]
    timing = {}
    if a.plain:
        t0 = time.time()
        plain = GreedyEval(cfg, dev).run(net, combos, a.amp)
        timing["plain_seconds"] = time.time() - t0
        timing["plain_wins"] = plain["wins"]
    t0 = time.time()
    res = GreedyEval(cfg, dev, boss=True).run(net, combos, a.amp)
    timing["boss_seconds"] = time.time() - t0
    b, g = res["boss"], res["boss_games"]
    summary = {"checkpoint": str(a.checkpoint), "games": a.games, "stake": a.stake, "envs": a.envs,
               "device": a.device, "amp": a.amp, "hide_final_boss": bool(cfg.hide_final_boss),
               "weights": [a.each, a.combo],
               "wins": res["wins"], "ante": res["ante"], "steps_per_game": res["steps_per_game"],
               "timeouts": res["timeouts"], "illegal": res["illegal"], **timing, "boss": b}
    (out / "boss_summary.json").write_text(json.dumps(summary, indent=1))
    names = [boss_name(k) for k in FINAL_BOSSES]
    with open(out / "boss_games.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["game", "deck", "stake", "won", "first_boss", "faced_boss",
                     *[f"{n}_won" for n in names], "build_score"])
        for k in range(a.games):
            first, faced = int(g["first"][k]), int(g["faced"][k])
            w.writerow([k, combos[k % len(combos)][0], a.stake, int(g["won"][k]),
                        names[first] if first >= 0 else "", names[faced] if faced >= 0 else "",
                        *["" if math.isnan(v) else int(v) for v in g["clone_won"][k]], f"{g['build_score'][k]:.3f}"])
    print(json.dumps(summary, indent=1), flush=True)


if __name__ == "__main__":
    main()
