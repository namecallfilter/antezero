"""Greedy per-game joker activation evaluation on fixed seeds (no cherry-picking: every game is counted).

Each finished game's own activation counts (antes held / triggered per joker, the target curriculum's trigger rule,
`joker_activation_stats`) are taken from its env right after the step that ends it (`take_joker_activation_at`), so
games that held a joker can be split from the rest.

Two modes:

- natural: `--games` games, game k on deck DECKS[k % 15] from seed `seed_start + k`, `target_frac=0`.
- forced: `--games` games on `--deck` from seeds `seed_start ..`, `target_frac=1`, `target_jokers=<joker>`,
  `target_sold_penalty=0` (the joker is forced into the first Buffoon pack, as in eval_jokers).

The env runs with the model's own settings (`reorder_mask` from its config), stake 8, to the ante-8 win
(`endless_ante=8`, as GreedyEval). Writes one JSON per run.

Usage:
    python -m antezero_agent.eval_activation runs/106o/ckpt.pt --mode natural --games 2010 --out nat_106o.json
    python -m antezero_agent.eval_activation runs/111b/ckpt.pt --mode forced --jokers j_blackboard,j_joker --games 512
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from .env import DECKS, JOKER_INDEX, BalatroVecEnv, _layout, filter_kwargs
from .eval_jokers import act_greedy, load_policy

REPORT_JOKERS = ["j_blackboard", "j_square", "j_green_joker", "j_blue_joker", "j_joker"]


def play(model, cfg, dev, decks, seeds, *, stake=8, envs=256, threads=8, amp=False, max_steps=3000, **target):
    """Play game k on decks[k] from seeds[k] greedily. Returns per-game arrays: won, ante, steps, truncated, the
    target fields, and act (G, 150, 2) activation counts in JOKER_KEYS order."""
    G = len(seeds)
    E = min(envs, G)
    env = BalatroVecEnv(E, threads=threads, deck=decks[0], stake=stake, max_steps=max_steps, endless_ante=8,
                        disable_softlocks=cfg.disable_softlocks, obs_hide_face_down=cfg.obs_hide_face_down,
                        reorder_mask=bool(getattr(cfg, "reorder_mask", False)), joker_activation_stats=True,
                        **filter_kwargs(model), **target)
    seeds = np.asarray(seeds, dtype=np.uint64)
    out = {k: np.zeros(G, t) for k, t in [("won", bool), ("ante", np.int64), ("steps", np.int64),
                                           ("trunc", bool), ("taken", bool), ("sold", bool),
                                           ("held_antes", np.int64), ("trig_antes", np.int64)]}
    act = np.zeros((G, len(JOKER_INDEX), 2), np.int64)
    cur, nxt = np.arange(E), np.arange(E, 2 * E)
    seed_of = lambda k: seeds[k] if k < G else np.uint64(0)   # noqa: E731
    try:
        for i in range(E):
            env.set_deck(i, decks[cur[i]], stake)
        o, info = env.reset(seeds=np.array([seed_of(k) for k in cur], np.uint64))
        for i in range(E):
            env.set_deck(i, decks[min(nxt[i], G - 1)], stake)
        env.take_joker_activation()
        left, queue = G, 2 * E
        while left:
            x = torch.cat([torch.from_numpy(env.obs_buffer).to(dev), torch.from_numpy(o["selection"]).to(dev)], 1)
            mask = torch.from_numpy(info["action_mask"]).to(dev)
            spec_t = torch.from_numpy(info["sel_spec"]).to(dev).long()
            hctx_t = torch.from_numpy(info["hand_ctx"]).to(dev)
            a, pk = act_greedy(model, x, mask, spec_t, hctx_t, info["hand_ctx"], amp=amp)
            a_np = a.cpu().numpy().astype(np.int32)
            pk_np = np.ascontiguousarray(pk.cpu().numpy(), dtype=np.int32)
            rs = np.array([seed_of(k) for k in nxt], np.uint64)
            o, _, term, trunc, info = env.step(a_np, pk_np, reset_seeds=rs)
            for i in np.flatnonzero(term | trunc):
                k = cur[i]
                a_i = env._core.take_joker_activation_at(int(i))
                if k < G:
                    act[k] = a_i
                    out["won"][k], out["ante"][k], out["steps"][k] = info["won"][i], info["ante"][i], info["steps"][i]
                    out["trunc"][k] = trunc[i]
                    out["taken"][k], out["sold"][k] = info["target_taken"][i], info["target_sold"][i]
                    out["held_antes"][k] = info["target_held_antes"][i]
                    out["trig_antes"][k] = info["target_trigger_antes"][i]
                    left -= 1
                cur[i], nxt[i], queue = nxt[i], queue, queue + 1
                env.set_deck(i, decks[min(nxt[i], G - 1)], stake)
    finally:
        env.close()
    out["act"] = act
    return out


def joker_rows(r, keys=REPORT_JOKERS):
    """Per joker: antes held / triggered, trigger rate, games that held it, their win rate."""
    rows = {}
    for j in keys:
        a = r["act"][:, JOKER_INDEX[j]]
        held = a[:, 0] > 0
        rows[j] = {"antes_held": int(a[:, 0].sum()), "antes_triggered": int(a[:, 1].sum()),
                   "trigger_rate": float(a[:, 1].sum() / max(a[:, 0].sum(), 1)),
                   "games_held": int(held.sum()), "win_rate_held": float(r["won"][held].mean()) if held.any() else None,
                   "games_held_triggered": int((a[:, 1] > 0).sum())}
    return rows


def summary(r):
    return {"games": int(len(r["won"])), "win_rate": float(r["won"].mean()), "mean_ante": float(r["ante"].mean()),
            "truncated": int(r["trunc"].sum()), "steps_per_game": float(r["steps"].mean())}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("checkpoint")
    ap.add_argument("--mode", choices=["natural", "forced"], required=True)
    ap.add_argument("--jokers", default="j_blackboard", help="forced: comma list of target jokers")
    ap.add_argument("--games", type=int, default=2010)
    ap.add_argument("--seed-start", type=int, default=0)
    ap.add_argument("--deck", default="b_red", help="forced: deck")
    ap.add_argument("--stake", type=int, default=8)
    ap.add_argument("--envs", type=int, default=256)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--torch-threads", type=int, default=4)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)

    torch.set_num_threads(args.torch_threads)
    dev = torch.device(args.device)
    groups, _ = _layout()
    model, cfg = load_policy(args.checkpoint, groups, dev)
    res = {"checkpoint": str(args.checkpoint), "mode": args.mode, "device": str(dev),
           "reorder_mask": bool(getattr(cfg, "reorder_mask", False)), "stake": args.stake,
           "seed_start": args.seed_start}
    seeds = np.arange(args.seed_start, args.seed_start + args.games)
    t0 = time.time()
    if args.mode == "natural":
        decks = [DECKS[k % len(DECKS)] for k in range(args.games)]
        r = play(model, cfg, dev, decks, seeds, stake=args.stake, envs=args.envs, threads=args.threads,
                 target_frac=0.0)
        res.update(summary(r), jokers=joker_rows(r))
        res["per_deck_games_held_blackboard"] = {
            d: int(((r["act"][:, JOKER_INDEX["j_blackboard"], 0] > 0) & (np.array(decks) == d)).sum()) for d in DECKS}
    else:
        res["deck"], res["forced"] = args.deck, {}
        for j in [k.strip() for k in args.jokers.split(",") if k.strip()]:
            r = play(model, cfg, dev, [args.deck] * args.games, seeds, stake=args.stake, envs=args.envs,
                     threads=args.threads, target_frac=1.0, target_jokers=j, target_sold_penalty=0.0)
            a = r["act"][:, JOKER_INDEX[j]]
            tk = r["taken"]
            res["forced"][j] = {
                **summary(r), "take_rate": float(tk.mean()),
                "sell_rate_of_taken": float(r["sold"][tk].mean()) if tk.any() else None,
                "target_held_antes": int(r["held_antes"].sum()), "target_trigger_antes": int(r["trig_antes"].sum()),
                "target_trigger_rate": float(r["trig_antes"].sum() / max(r["held_antes"].sum(), 1)),
                "act_antes_held": int(a[:, 0].sum()), "act_antes_triggered": int(a[:, 1].sum()),
                "act_trigger_rate": float(a[:, 1].sum() / max(a[:, 0].sum(), 1)),
                "win_rate_taken": float(r["won"][tk].mean()) if tk.any() else None,
                "seconds": time.time() - t0,
            }
            print(j, json.dumps(res["forced"][j]), flush=True)
    res["seconds"] = time.time() - t0
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1), flush=True)


if __name__ == "__main__":
    main()
