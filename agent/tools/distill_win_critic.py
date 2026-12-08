#!/usr/bin/env python3
"""Distill a source checkpoint's HL-Gauss value head into a [0, 1] win-probability A1 critic.

Collects on-policy rollout states and dominance twins directly with the source checkpoint so the
distilled value head is trained on the source trunk's exact readout embeddings (`ro_v`), then fits
a fresh 2-layer HL-Gauss head on `[vmin, vmax]` with `bins` bins using:
  - HL-Gauss cross-entropy against the teacher's win probability P(R >= win_threshold), plus
  - a dominance hinge `dom_w * mean(relu(V(base) - V(twin) + dom_margin))`.

Saves `{"kind": "A1", "state_dict": {"v.*": ...}, "meta": {...}}` loadable by `critic_init=...`.
"""
import argparse
import dataclasses
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from antezero_agent import models
from antezero_agent.algorithms.dominance import DomBuilder, ProbeEnv, RELATIONS
from antezero_agent.config import Config
from antezero_agent.curriculum.start_points import load_pool
from antezero_agent.env import BalatroVecEnv, DECKS, StartPool, env_kwargs
from antezero_agent.models.policy import value_grid


def win_prob_weights(edges: torch.Tensor, threshold: float) -> torch.Tensor:
    """Per-bin share of probability mass >= threshold under a piecewise-uniform density on `edges`."""
    return ((edges[1:] - threshold) / (edges[1:] - edges[:-1])).clamp(0.0, 1.0)


def hl_gauss(target: torch.Tensor, edges: torch.Tensor, sigma: float) -> torch.Tensor:
    t = target.float().clamp(edges[0], edges[-1])[..., None]
    cdf = torch.special.ndtr((edges - t) / sigma)
    p = cdf[..., 1:] - cdf[..., :-1]
    return p / p.sum(-1, keepdim=True)


def _resolve_ckpt(path: Path) -> Path:
    if path.is_dir():
        return path / "model.pt" if (path / "model.pt").exists() else path / "ckpt.pt"
    return path


def _load_run_config(ckpt_path: Path, mc: dict, args) -> Config:
    """Build a Config matching the checkpoint's env / observation layout."""
    cfg = Config()
    for cand in (ckpt_path.parent / "config.json", ckpt_path.parent.parent / "config.json"):
        if cand.exists():
            raw = json.loads(cand.read_text())
            valid = {f.name for f in dataclasses.fields(Config)}
            for k, v in raw.items():
                if k in valid:
                    setattr(cfg, k, v)
            break
    # Model config overrides for observation-affecting options
    for k in ("joker_filters", "joker_filter_sels", "joker_filter_gate_bias", "deck_seal_tokens"):
        if k in mc:
            setattr(cfg, k, mc[k])
    cfg.num_envs = args.num_envs
    cfg.env_threads = args.threads
    cfg.seed = args.seed
    cfg.dom_money = args.dom_money
    cfg.dom_scaling_steps = args.dom_scaling_steps
    return cfg


def _make_ro_hook(model):
    """Register a forward hook on `model.v` that captures (ro_v, vout) in float32."""
    buf = []

    def _hook(_mod, inp, out):
        buf.append((inp[0].detach().float(), out.detach().float()))

    handle = model.v.register_forward_hook(_hook)
    return buf, handle


def _encode_rows(model, x_np: np.ndarray, dev: torch.device, amp: bool, batch_size: int = 1024):
    """Run `model(x)` in chunks and return (ro_v, vout) on CPU."""
    if len(x_np) == 0:
        return torch.zeros(0, model.v[0].in_features), torch.zeros(0, model.v_bins)
    buf, handle = _make_ro_hook(model)
    ros, vouts = [], []
    model.eval()
    try:
        with torch.no_grad():
            for i in range(0, len(x_np), batch_size):
                buf.clear()
                xb = torch.from_numpy(x_np[i:i + batch_size]).to(dev, non_blocking=True)
                with torch.autocast("cuda", torch.bfloat16, enabled=amp):
                    model(xb)
                ro, vo = buf[-1]
                ros.append(ro.cpu())
                vouts.append(vo.cpu())
    finally:
        handle.remove()
    return torch.cat(ros, 0), torch.cat(vouts, 0)


def _assign_starts(env, ids, rng, pool, sids, start_frac, all_stakes, stake):
    for j in ids:
        if pool is not None and len(sids) > 0 and rng.random() < start_frac:
            sid = int(sids[int(rng.integers(len(sids)))])
            env.set_start(int(j), pool, sid, True)
        else:
            env.set_start(int(j), None)
            if all_stakes:
                deck = DECKS[int(rng.integers(len(DECKS)))]
                st = stake if stake > 0 else int(rng.integers(1, 9))
                env.set_deck(int(j), deck, st)


def collect_rollout(model, cfg: Config, args, dev: torch.device, amp: bool):
    """Collect `args.states` on-policy (ro_v, p_win) samples + up to `args.dom_states` dominance snapshots."""
    rng = np.random.default_rng(args.seed)
    env = BalatroVecEnv(cfg.num_envs, threads=cfg.env_threads, deck=cfg.deck, stake=cfg.stake,
                        seed_start=args.seed * 1_000_000 + 1, joker_activation_stats=False,
                        **env_kwargs(dataclasses.asdict(cfg)))
    pool, sids = None, []
    if args.start_pool and args.start_frac > 0 and Path(args.start_pool).exists():
        pool, pts = load_pool(args.start_pool, "", 0, 99, verbose=True)
        sids = [p["sid"] for p in pts]
    stake = cfg.stake_only if cfg.all_stakes and cfg.stake_only else cfg.stake
    _assign_starts(env, range(env.n), rng, pool, sids, args.start_frac, cfg.all_stakes, stake)
    o, info = env.reset()

    w_win = win_prob_weights(model.v_edges.float().to(dev), args.win_threshold)
    buf, handle = _make_ro_hook(model)
    ros, pwins = [], []
    dom_pool = StartPool() if args.dom_states > 0 else None
    dom_sids = []
    n_steps = max(1, math.ceil(args.states / env.n))
    dom_per_step = math.ceil(args.dom_states / n_steps) if args.dom_states > 0 else 0

    model.eval()
    collected = 0
    try:
        while collected < args.states:
            x = torch.cat([torch.from_numpy(env._obs), torch.from_numpy(o["selection"])], 1).to(dev, non_blocking=True)
            mask = torch.from_numpy(info["action_mask"]).to(dev).bool()
            spec = torch.from_numpy(info["sel_spec"]).to(dev).long()
            hctx_np = info["hand_ctx"]
            hctx_t = torch.from_numpy(hctx_np).to(dev)
            if dom_per_step and len(dom_sids) < args.dom_states:
                k = min(dom_per_step, args.dom_states - len(dom_sids), env.n)
                for j in rng.choice(env.n, size=k, replace=False).tolist():
                    dom_sids.append(int(env._core.snapshot(j, dom_pool._p)))
            buf.clear()
            with torch.no_grad():
                a, _, _, pk, _, _ = model.act(x, mask, spec, hctx_t, hctx_np, amp=amp, pick_fn=model.pick_cards)
            ro, vo = buf[-1]
            pw = (vo.softmax(-1) * w_win).sum(-1)
            need = min(len(ro), args.states - collected)
            ros.append(ro[:need].cpu())
            pwins.append(pw[:need].cpu())
            collected += need

            apk = torch.cat([a[:, None], pk], 1).cpu().numpy()
            a_np, pk_np = apk[:, 0].astype(np.int32), np.ascontiguousarray(apk[:, 1:], dtype=np.int32)
            o, _, term, trunc, info = env.step(a_np, pk_np)
            done = np.flatnonzero(term | trunc)
            if len(done):
                _assign_starts(env, done, rng, pool, sids, args.start_frac, cfg.all_stakes, stake)
    finally:
        handle.remove()

    ro_all = torch.cat(ros, 0)
    pwin_all = torch.cat(pwins, 0)

    ro_b = ro_t = pwin_b = pwin_t = None
    rel = np.zeros(0, dtype=np.int64)
    if dom_pool is not None and dom_sids:
        probe = ProbeEnv(cfg, n=min(256, max(16, len(dom_sids))))
        dom = DomBuilder(cfg, env.groups, probe)
        xb, xt, rel = dom.pairs(dom_pool, dom_sids)
        if len(rel):
            ro_b, vo_b = _encode_rows(model, xb, dev, amp)
            ro_t, vo_t = _encode_rows(model, xt, dev, amp)
            w_cpu = w_win.cpu()
            pwin_b = (vo_b.softmax(-1) * w_cpu).sum(-1)
            pwin_t = (vo_t.softmax(-1) * w_cpu).sum(-1)
    return ro_all, pwin_all, ro_b, ro_t, pwin_b, pwin_t, rel


def _viol_summary(vb: np.ndarray, vt: np.ndarray, rel: np.ndarray) -> str:
    parts = []
    for k, name in enumerate(RELATIONS):
        sel = rel == k
        if sel.any():
            parts.append(f"{name}={100.0 * (vt[sel] < vb[sel]).mean():.1f}% (n={int(sel.sum())})")
    return ", ".join(parts) if parts else "none"


def distill(ro: torch.Tensor, pwin: torch.Tensor, ro_b, ro_t, rel: np.ndarray, args, dev: torch.device):
    """Fit a fresh 2-layer HL-Gauss head on `[args.vmin, args.vmax]` with `args.bins` bins."""
    grid = value_grid(args.vmin, args.vmax, args.bins)
    if grid is None:
        raise SystemExit(f"invalid value grid: bins={args.bins}, range=[{args.vmin}, {args.vmax}]")
    edges, centers, sigma = grid[0].to(dev), grid[1].to(dev), grid[2]

    dv = ro.shape[1]
    head = nn.Sequential(nn.Linear(dv, dv), nn.GELU(), nn.Linear(dv, args.bins)).to(dev)
    nn.init.orthogonal_(head[2].weight, gain=0.01)
    with torch.no_grad():
        head[2].bias.copy_(hl_gauss(pwin.mean().to(dev), edges, sigma).clamp(min=1e-6).log())

    ro_d = ro.to(dev)
    pwin_d = pwin.to(dev)
    tgt_d = hl_gauss(pwin_d, edges, sigma)
    has_dom = ro_b is not None and len(ro_b) > 0 and args.dom_w > 0
    if has_dom:
        rob_d = ro_b.to(dev)
        rot_d = ro_t.to(dev)

    opt = torch.optim.Adam(head.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.steps), eta_min=args.lr * 0.05)
    gen = torch.Generator(device=dev).manual_seed(args.seed + 13)
    n = len(ro_d)
    bs = min(args.batch_size, n)
    dbs = min(args.dom_batch, len(rob_d)) if has_dom else 0

    head.train()
    for step in range(1, args.steps + 1):
        idx = torch.randint(0, n, (bs,), generator=gen, device=dev)
        logits = head(ro_d[idx])
        ce = -(tgt_d[idx] * logits.log_softmax(-1)).sum(-1).mean()
        loss = ce
        dom_loss = 0.0
        if has_dom:
            di = torch.randint(0, len(rob_d), (dbs,), generator=gen, device=dev)
            vb = (head(rob_d[di]).softmax(-1) * centers).sum(-1)
            vt = (head(rot_d[di]).softmax(-1) * centers).sum(-1)
            dl = args.dom_w * torch.relu(vb - vt + args.dom_margin).mean()
            loss = loss + dl
            dom_loss = float(dl.detach())
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        opt.step()
        sched.step()
        if step in (1, args.steps) or step % max(1, args.steps // 5) == 0:
            print(f"  step {step:4d}/{args.steps}  ce={float(ce.detach()):.4f}  dom={dom_loss:.4f}  "
                  f"lr={sched.get_last_lr()[0]:.2e}", flush=True)

    head.eval()
    with torch.no_grad():
        preds = []
        for i in range(0, n, 2048):
            preds.append((head(ro_d[i:i + 2048]).softmax(-1) * centers).sum(-1))
        pred = torch.cat(preds, 0)
        mae = float((pred - pwin_d).abs().mean())
        rmse = float(((pred - pwin_d) ** 2).mean().sqrt())
        p_np, t_np = pred.cpu().numpy(), pwin.numpy()
        corr = float(np.corrcoef(p_np, t_np)[0, 1]) if p_np.std() > 0 and t_np.std() > 0 else float("nan")
        vb_np = vt_np = None
        if ro_b is not None and len(ro_b) > 0:
            vb_np = (head(ro_b.to(dev)).softmax(-1) * centers).sum(-1).cpu().numpy()
            vt_np = (head(ro_t.to(dev)).softmax(-1) * centers).sum(-1).cpu().numpy()
    return head, {"mae": mae, "rmse": rmse, "corr": corr, "pred_mean": float(p_np.mean()),
                  "vb": vb_np, "vt": vt_np}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", required=True, help="Source checkpoint (.pt or run dir)")
    ap.add_argument("--out", required=True, help="Output A1 critic .pt path")
    ap.add_argument("--bins", type=int, default=51)
    ap.add_argument("--vmin", type=float, default=-0.01)
    ap.add_argument("--vmax", type=float, default=1.01)
    ap.add_argument("--win-threshold", type=float, default=6.0)
    ap.add_argument("--states", type=int, default=20000)
    ap.add_argument("--dom-states", type=int, default=2000)
    ap.add_argument("--dom-w", type=float, default=256.0)
    ap.add_argument("--dom-margin", type=float, default=0.0)
    ap.add_argument("--dom-money", type=str, default="1,3,5,10")
    ap.add_argument("--dom-scaling-steps", type=int, default=1)
    ap.add_argument("--num-envs", type=int, default=256)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--start-pool", type=str, default="pools/doc_human_gold_v1")
    ap.add_argument("--start-frac", type=float, default=0.5)
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--dom-batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = torch.device(args.device)
    amp = dev.type == "cuda"

    ckpt_path = _resolve_ckpt(Path(args.ckpt))
    ck = torch.load(ckpt_path, map_location=dev, weights_only=False)
    mc = ck["config"]
    cfg = _load_run_config(ckpt_path, mc, args)

    # Probe env layout once to build the source model
    tmp_env = BalatroVecEnv(1, threads=1, deck=cfg.deck, stake=cfg.stake, **env_kwargs(dataclasses.asdict(cfg)))
    groups = tmp_env.groups
    del tmp_env

    model = models._make(mc, groups).to(dev)
    model.load_state_dict(ck["model"])
    if not model.v_bins:
        raise SystemExit(f"{ckpt_path} has a scalar value head; distillation requires an HL-Gauss value head")

    w_win = win_prob_weights(model.v_edges.float(), args.win_threshold)
    full_bins = int((w_win == 1.0).sum())
    part_bins = int(((w_win > 0.0) & (w_win < 1.0)).sum())
    print(f"source {ckpt_path}: value_spec={model.value_spec}, threshold={args.win_threshold} "
          f"({full_bins} full + {part_bins} partial bins)", flush=True)

    ro, pwin, ro_b, ro_t, pwin_b, pwin_t, rel = collect_rollout(model, cfg, args, dev, amp)
    t1 = time.perf_counter()
    print(f"collected {len(ro)} states ({len(rel)} dom pairs) in {t1 - t0:.1f}s; "
          f"teacher p_win mean={float(pwin.mean()):.4f} std={float(pwin.std()):.4f} "
          f"range=[{float(pwin.min()):.4f}, {float(pwin.max()):.4f}]", flush=True)
    if len(rel):
        print(f"  teacher dom viol: {_viol_summary(pwin_b.numpy(), pwin_t.numpy(), rel)}", flush=True)

    head, stats = distill(ro, pwin, ro_b, ro_t, rel, args, dev)
    print(f"distilled [{args.vmin}, {args.vmax}] ({args.bins} bins) in {time.perf_counter() - t1:.1f}s: "
          f"MAE={stats['mae']:.5f} RMSE={stats['rmse']:.5f} corr={stats['corr']:.5f} "
          f"pred_mean={stats['pred_mean']:.4f}", flush=True)
    if len(rel):
        print(f"  distilled dom viol: {_viol_summary(stats['vb'], stats['vt'], rel)}", flush=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "kind": "A1",
        "state_dict": {f"v.{k}": v.detach().cpu() for k, v in head.state_dict().items()},
        "meta": {
            "bins": int(args.bins),
            "vmin": float(args.vmin),
            "vmax": float(args.vmax),
            "win_threshold": float(args.win_threshold),
            "source": str(ckpt_path),
            "states": int(len(ro)),
            "dom_pairs": int(len(rel)),
            "dom_w": float(args.dom_w),
            "mae": float(stats["mae"]),
            "corr": float(stats["corr"]),
        },
    }
    torch.save(payload, out_path)
    print(f"saved {out_path}", flush=True)


if __name__ == "__main__":
    main()
