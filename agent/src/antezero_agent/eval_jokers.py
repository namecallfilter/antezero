"""Per-joker greedy evaluation on fixed seeds.

Runs `games` fixed seeds (`seed_start .. seed_start + games`) per joker with `target_frac=1.0` and
`target_jokers=<joker>`, acting greedily (argmax over masked action logits and masked card-pick logits),
and writes a CSV with columns:

    joker,games,take_rate,win_rate,mean_ante

No cherry-picking: every seed in the fixed range is evaluated once and included in the aggregates.

Usage:
    az-eval-jokers runs/109/model.pt --games 32 --out runs/109/joker_eval.csv
    python -m antezero_agent.eval_jokers runs/109 --jokers j_joker,j_baron --games 16
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .config import Config
from .env import BalatroVecEnv, DEFAULT_TARGET_JOKERS, JOKER_INDEX, LEGENDARY_KEYS, _layout, filter_kwargs
from .models import build
from .models import hand_select as HS
from .models.policy import MAX_HAND


@torch.no_grad()
def act_greedy(model, x, mask, spec_t, hctx_t, hctx_np=None, amp=False):
    """Greedy action and card-pick selection (argmax over masked logits)."""
    if getattr(model, "joker_filters", False):   # (the model's own greedy act masks picks by the filter)
        a, _, _, pk, _, _ = model.act(x, mask, spec_t, hctx_t, hctx_np, amp=amp, greedy=True)
        return a, pk
    with torch.autocast("cuda", torch.bfloat16, enabled=amp):
        out = model(x, extra=True)
        logits = out[0]
        lp_a, _ = model.action_dist(logits, out[6], mask)
    a = lp_a.argmax(dim=-1)
    vi = model.sel_vmap[a]
    lo_, hi_, el_ = spec_t.gather(1, vi.clamp(min=0)[:, None, None].expand(-1, 1, 3)).squeeze(1).unbind(1)
    hi_ = torch.where(vi >= 0, hi_, torch.full_like(hi_, -1))
    tgt = torch.where((vi >= 0) & (hi_ >= 0), model.sel_ht[vi.clamp(min=0)], -1)
    msk = HS.HandMasker(hctx_t, tgt, boss=True, ctx_host=hctx_np)

    hand_h = out[2].float()
    ro = out[3].float()
    hand_info = out[4]
    joker_h = out[5].float()

    Bn, dev = hand_h.shape[0], hand_h.device
    active = (vi >= 0) & (hi_ >= 0)
    if not active.any():
        return a, torch.full((Bn, 5), -1, dtype=torch.long, device=dev)

    vh = ro[torch.arange(Bn, device=dev), vi.clamp(min=0)] if ro.dim() == 3 else ro
    q0 = model.sel_q(torch.cat([vh, model.sel_verb(vi.clamp(min=0))], 1))
    q0 = q0 + model.hand_emb(tgt.clamp(0, 11)) * ((tgt >= 0) & (tgt < 12))[:, None]
    is_joker = (vi == model.sel_verb_reorder_jokers)[:, None, None]
    joker_h_24 = F.pad(joker_h, (0, 0, 0, MAX_HAND - joker_h.shape[1]))
    items_h = torch.where(is_joker, joker_h_24, hand_h)
    keys = model.sel_k(items_h)
    ok = ((el_[:, None] >> torch.arange(MAX_HAND, device=dev)) & 1).bool()
    use_he = (vi >= 0) & model.sel_he[vi.clamp(min=0)]
    scale = model.d ** -0.5
    prep = model._prep_hand_info(hand_info) if hand_info is not None else None
    chosen = torch.zeros(Bn, MAX_HAND, dtype=torch.bool, device=dev)
    count = torch.zeros(Bn, dtype=torch.long, device=dev)
    cond = torch.zeros_like(q0)
    done = ~active
    outs = []
    for k in range(5):
        q = q0 + model.sel_cond(cond)
        if prep is not None:
            he = model.hand_emb.weight[12] if k == 0 else model.hand_emb(model._eval_hand(chosen, prep))
            q = q + he * use_he[:, None]
        lg = torch.cat([(keys * q[:, None, :]).sum(-1), (q * model.sel_stop).sum(-1, keepdim=True)], 1).float() * scale
        allow = torch.cat([ok & ~chosen & (count < hi_)[:, None], (count >= lo_)[:, None]], 1)
        card_ok, stop_ok = msk.card_stop(chosen)
        allow = torch.where(msk.active[:, None], torch.cat([card_ok, stop_ok[:, None]], 1), allow)
        allow[:, MAX_HAND] |= done | ~allow[:, :MAX_HAND].any(1)
        c = lg.masked_fill(~allow, -1e9).argmax(dim=-1)
        live = ~done
        card = live & (c < MAX_HAND)
        outs.append(torch.where(card, c, -1))
        if k < 4:
            cc = c.clamp(max=MAX_HAND - 1)
            chosen = chosen | (F.one_hot(cc, MAX_HAND).bool() & card[:, None])
            count = count + card.long()
            cond = cond + items_h.gather(1, cc[:, None, None].expand(-1, 1, items_h.shape[2])).squeeze(1) * card[:, None]
            done = done | (c == MAX_HAND)
    return a, torch.stack(outs, 1)


def run_config_path(ckpt_path):
    """The config.json of the run a checkpoint file belongs to: beside it (`runs/N/ckpt.pt`), or in the run
    directory above a `ckpts/` folder (`runs/N/ckpts/ckpt_u18500.pt`). None if neither exists."""
    p = Path(ckpt_path)
    for d in (p.parent, p.parent.parent) if p.parent.name == "ckpts" else (p.parent,):
        if (d / "config.json").exists():
            return d / "config.json"
    return None


def load_policy(path, groups, dev):
    """Load a Policy from a run directory or `.pt` file (`model.pt`, `ckpt.pt` or `ckpts/ckpt_uN.pt`).

    The settings come from the run's config.json (see `run_config_path`), overridden by the checkpoint's model
    config. The HL-Gauss value grid comes from the checkpoint's stored `value_range`, else the run config's
    value_min / value_max; a checkpoint with a categorical value head and neither raises ValueError, as does a
    run config whose grid disagrees with the checkpoint's."""
    p = Path(path)
    if p.is_dir():
        cfg_path = p / "config.json"
        ckpt_path = p / "model.pt" if (p / "model.pt").exists() else p / "ckpt.pt"
    else:
        ckpt_path = p
        cfg_path = run_config_path(p)
    ck = torch.load(ckpt_path, map_location=dev, weights_only=False)
    mcfg = ck.get("config", {})
    cfg = Config()
    saved = {}
    if cfg_path is not None and cfg_path.exists():
        saved = json.loads(cfg_path.read_text())
        for k, v in saved.items():
            if hasattr(cfg, k):
                setattr(cfg, k, v)
    for k, v in mcfg.items():
        if hasattr(cfg, k):
            setattr(cfg, k, v)
    if cfg.value_bins:
        stored = mcfg.get("value_range")
        from_run = (saved["value_min"], saved["value_max"]) if "value_min" in saved and "value_max" in saved else None
        if stored is None and from_run is None:
            raise ValueError(f"{ckpt_path}: a {cfg.value_bins}-bin value head, but neither the checkpoint's "
                             f"value_range nor a run config.json gives its range")
        if stored is not None and from_run is not None and tuple(map(float, stored)) != tuple(map(float, from_run)):
            raise ValueError(f"{ckpt_path}: value_range {tuple(stored)} disagrees with {cfg_path}'s "
                             f"value_min / value_max {from_run}")
        cfg.value_min, cfg.value_max = map(float, stored if stored is not None else from_run)
    cfg.embed_from = ""
    cfg.compile = False
    net = build(cfg, groups, dev)
    sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    net.model.load_state_dict(sd)
    net.model.eval()
    return net.model, cfg


def eval_joker(
    model, joker_key, games, dev, *,
    seed_start=0, deck="b_red", stake=8, max_steps=3000, endless_ante=0,
    disable_softlocks=True, obs_hide_face_down=False, threads=16, amp=False,
):
    """Evaluate `games` fixed seeds (`seed_start .. seed_start + games`) for one target joker."""
    seeds = np.arange(seed_start, seed_start + games, dtype=np.uint64)
    env = BalatroVecEnv(
        games, deck=deck, stake=stake, max_steps=max_steps, endless_ante=endless_ante,
        disable_softlocks=disable_softlocks, obs_hide_face_down=obs_hide_face_down,
        threads=min(threads, games), seed_start=seed_start,
        target_frac=1.0, target_jokers=joker_key, target_legendary=joker_key in LEGENDARY_KEYS,
        target_sold_penalty=0.0, **filter_kwargs(model),
    )
    try:
        o, info = env.reset(seeds=seeds)
        finished = np.zeros(games, dtype=bool)
        taken = np.zeros(games, dtype=bool)
        wins = np.zeros(games, dtype=bool)
        antes = np.zeros(games, dtype=np.float64)
        while not finished.all():
            x = torch.cat([
                torch.from_numpy(env.obs_buffer).to(dev),
                torch.from_numpy(o["selection"]).to(dev),
            ], 1)
            mask = torch.from_numpy(info["action_mask"]).to(dev)
            spec_t = torch.from_numpy(info["sel_spec"]).to(dev).long()
            hctx_t = torch.from_numpy(info["hand_ctx"]).to(dev)
            a, pk = act_greedy(model, x, mask, spec_t, hctx_t, info["hand_ctx"], amp=amp)
            a_np = a.cpu().numpy().astype(np.int32)
            pk_np = np.ascontiguousarray(pk.cpu().numpy(), dtype=np.int32)
            o, _, term, trunc, info = env.step(a_np, pk_np)
            done = (term | trunc) & ~finished
            if done.any():
                idx = np.flatnonzero(done)
                finished[idx] = True
                taken[idx] = info["target_taken"][idx].astype(bool)
                wins[idx] = info["won"][idx].astype(bool)
                antes[idx] = info["ante"][idx]
        return {
            "joker": joker_key,
            "games": int(games),
            "take_rate": float(taken.mean()),
            "win_rate": float(wins.mean()),
            "mean_ante": float(antes.mean()),
        }
    finally:
        env.close()


def main(argv=None):
    ap = argparse.ArgumentParser(description="Per-joker greedy evaluation on fixed seeds.")
    ap.add_argument("checkpoint", help="Path to run directory or model.pt / ckpt.pt")
    ap.add_argument("--out", default="", help="Output CSV path (default: <checkpoint_dir>/joker_eval.csv)")
    ap.add_argument("--jokers", default="", help="Comma list of joker keys (default: all 145 non-legendary jokers)")
    ap.add_argument("--games", type=int, default=16, help="Fixed seeds per joker (default: 16)")
    ap.add_argument("--seed-start", type=int, default=0, help="Starting seed index (default: 0)")
    ap.add_argument("--deck", default="b_red", help="Deck key (default: b_red)")
    ap.add_argument("--stake", type=int, default=8, help="Stake 1..8 (default: 8)")
    ap.add_argument("--max-steps", type=int, default=3000, help="Max steps per episode (default: 3000)")
    ap.add_argument("--threads", type=int, default=16, help="Rust env threads (default: 16)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--no-bf16", action="store_true", help="Disable bf16 autocast on CUDA")
    args = ap.parse_args(argv)

    if args.jokers:
        jokers = [k.strip() for k in args.jokers.split(",") if k.strip()]
        for k in jokers:
            if k not in JOKER_INDEX:
                raise SystemExit(f"unknown joker key {k!r}")
    else:
        jokers = list(DEFAULT_TARGET_JOKERS)

    dev = torch.device(args.device)
    amp = dev.type == "cuda" and not args.no_bf16
    groups, _ = _layout()
    model, cfg = load_policy(args.checkpoint, groups, dev)

    p = Path(args.checkpoint)
    out_path = Path(args.out) if args.out else (p if p.is_dir() else p.parent) / "joker_eval.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    rows = []
    with open(out_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["joker", "games", "take_rate", "win_rate", "mean_ante"])
        w.writeheader()
        for j in jokers:
            row = eval_joker(
                model, j, args.games, dev,
                seed_start=args.seed_start, deck=args.deck, stake=args.stake,
                max_steps=args.max_steps, disable_softlocks=cfg.disable_softlocks,
                obs_hide_face_down=cfg.obs_hide_face_down, threads=args.threads, amp=amp,
            )
            w.writerow({
                "joker": row["joker"],
                "games": row["games"],
                "take_rate": f"{row['take_rate']:.4f}",
                "win_rate": f"{row['win_rate']:.4f}",
                "mean_ante": f"{row['mean_ante']:.3f}",
            })
            f.flush()
            rows.append(row)
    print(f"wrote {len(rows)} jokers to {out_path}", flush=True)


if __name__ == "__main__":
    main()
