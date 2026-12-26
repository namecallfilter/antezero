"""Standardized Gold-stake benchmark runner with real-Balatro string seeds (`TESTOOOO..TEST9999`, `VALOOOOO..VALO9999`).

Game `k` (0-indexed) plays seed `TEST{k:04d}` (or `VAL{k:05d}`), with the letter O for every 0, on `DECKS[k % 15]` at Gold stake (8), matching
Balatro's canonical 15-deck UI order.

Single checkpoint:
    python -m antezero_agent.eval_bench runs/129l --suite test --device cuda --amp --out evals/test_129l

Multi-checkpoint value-weighted log-prob ensemble (`vmix_logp`, w_m = softmax(V_m / tau)):
    python -m antezero_agent.eval_bench runs/129l runs/136i --suite val --games 1500 --tau 0.05 --device cuda --amp --out DIR
"""
import argparse
import csv
import json
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from . import models
from .algorithms.collector import obs_tensor, policy_inputs
from .config import Config, as_dict
from .env import DECKS, BalatroEnv, BalatroVecEnv, env_kwargs
from .evaluation import BENCH_SUITES, GreedyEval, make_seed_fn
from .models import Net
from .models import hand_select as HS
from .replay_pack import Replay, pack_replays


def _replay_chunk_to_bal(args):
    """Worker: replay a slice of `(seed, deck, stake, apk_array)` into canonical `Replay` objects."""
    items, kwargs = args
    out = []
    envs: dict[tuple[str, int], BalatroEnv] = {}
    for seed, deck, stake, apks in items:
        key = (deck, stake)
        e = envs.get(key)
        if e is None:
            e = BalatroEnv(deck=deck, stake=stake, record=True, **kwargs)
            envs[key] = e
        e.reset(seed=seed)
        for row in apks:
            e.step((int(row[0]), row[1:]))
        out.append(Replay.from_bal(e.script()))
    return out


def save_replays_balp(path, recorded_actions, combos, seed_fn, cfg, threads=8):
    """Replay recorded `(action, picks)` arrays into `.bal` scripts and pack them into a `.replay` archive."""
    kwargs = env_kwargs({**as_dict(cfg), "endless_ante": 8})
    items = [
        (seed_fn(k), combos[k % len(combos)][0], combos[k % len(combos)][1], apks)
        for k, apks in enumerate(recorded_actions)
    ]
    n_workers = min(max(1, threads), max(1, len(items) // 32))
    if n_workers <= 1:
        replays = _replay_chunk_to_bal((items, kwargs))
    else:
        chunks = [items[i::n_workers] for i in range(n_workers)]
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            chunk_results = list(pool.map(_replay_chunk_to_bal, [(c, kwargs) for c in chunks]))
        replays = [None] * len(items)
        for w_idx, res in enumerate(chunk_results):
            for j, rep in enumerate(res):
                replays[w_idx + j * n_workers] = rep
    blob = pack_replays(replays)
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(blob)
    return len(blob), sum(len(r.actions) for r in replays)


# The env settings that change what a model sees or may do (the reward settings do not matter to an evaluation).
PLAY_KEYS = ("max_steps", "disable_softlocks", "obs_hide_face_down", "reorder_mask")


def _warn_env_mismatch(paths, cfgs):
    """Warn if the checkpoints were trained under different env settings: an ensemble plays under the first's."""
    first = env_kwargs(as_dict(cfgs[0]))
    for path, cfg in zip(paths[1:], cfgs[1:]):
        kw = env_kwargs(as_dict(cfg))
        diff = {k: (first.get(k), kw.get(k)) for k in PLAY_KEYS if first.get(k) != kw.get(k)}
        if diff:
            warnings.warn(f"{path} was trained with other env settings than {paths[0]}, whose settings are used "
                          f"(used, trained with): {diff}", stacklevel=2)


def _load_ckpt(path, groups, dev):
    model, _ = models.load(path, groups, dev)
    p = Path(path)
    cfg_path = (p if p.is_dir() else p.parent) / "config.json"
    cfg = Config()
    if cfg_path.exists():
        raw = json.loads(cfg_path.read_text())
        for k, v in raw.items():
            if hasattr(cfg, k):
                setattr(cfg, k, v)
    else:
        warnings.warn(f"{cfg_path} does not exist: {path} is evaluated with the default env settings", stacklevel=2)
    return model, cfg


@torch.no_grad()
def _pick_for(m, out, a, spec_t, hctx_t, hctx_np, amp):
    vi = m.sel_vmap[a]
    lo_, hi_, el_ = spec_t.gather(1, vi.clamp(min=0)[:, None, None].expand(-1, 1, 3)).squeeze(1).unbind(1)
    hi_ = torch.where(vi >= 0, hi_, torch.full_like(hi_, -1))
    tgt = torch.where((vi >= 0) & (hi_ >= 0), m.sel_ht[vi.clamp(min=0)], -1)
    msk = HS.HandMasker(hctx_t, tgt, boss=True, ctx_host=hctx_np)
    with torch.autocast("cuda", torch.bfloat16, enabled=amp):
        pk, _, _, _ = m.pick_cards(out[2].float(), out[3].float(), vi, lo_, hi_, el_, hand_info=out[4],
                                   masker=msk, record=True, joker_h=out[5].float(), greedy=True)
    return pk


@torch.no_grad()
def run_vmix_logp(loaded_models, cfg, combos, games, envs, threads, dev, amp, seed_fn, tau=0.05, record_actions=False):
    """Run K-model value-weighted log-prob ensemble (w_m = softmax(V_m / tau), score = sum_m w_m * logp_m)."""
    E = min(envs, games)
    kwargs = env_kwargs({**as_dict(cfg), "endless_ante": 8})
    env = BalatroVecEnv(E, threads=threads, **kwargs)
    obs_t = obs_tensor(env, dev)
    combo = lambda k: combos[k % len(combos)]   # noqa: E731
    seeds_of = lambda arr: [seed_fn(int(k)) for k in arr]   # noqa: E731
    cur, nxt = np.arange(E), np.arange(E, 2 * E)
    for i in range(E):
        env.set_deck(i, *combo(cur[i]))
    o, info = env.reset(seeds=seeds_of(cur))
    for i in range(E):
        env.set_deck(i, *combo(nxt[i]))
    won, ante, steps = np.zeros(games, bool), np.zeros(games, np.int64), np.zeros(games, np.int64)
    left, queue, timeouts, illegal = games, 2 * E, 0, 0
    rec_bufs = [[] for _ in range(E)] if record_actions else None
    recorded = [None] * games if record_actions else None
    K = len(loaded_models)
    owner_steps = np.zeros(K, dtype=np.int64)
    for m in loaded_models:
        m.eval()
    t0 = time.time()
    while left:
        x, mask, spec_t, hctx_t, hctx_np = policy_inputs(obs_t, o, info, dev)
        outs, lps, vs = [], [], []
        with torch.autocast("cuda", torch.bfloat16, enabled=amp):
            for m in loaded_models:
                out = m(x, extra=True)
                ro = out[6] if len(out) > 6 else out[3]   # models with a separate reorder query return it seventh
                lp, _ = m.action_dist(out[0], ro, mask)
                outs.append(out)
                lps.append(lp)
                v_all = m.value(out[1])
                vs.append(v_all[:, -1] if v_all.ndim > 1 else v_all)
        v_mat = torch.stack(vs, dim=1)
        w = torch.softmax(v_mat / tau, dim=1).clamp(1e-6, 1.0)
        w = w / w.sum(dim=1, keepdim=True)
        lp_stack = torch.stack(lps, dim=1)
        mix = (w[:, :, None] * lp_stack).sum(dim=1)
        score = torch.where(mask, mix, torch.full_like(mix, -1e9))
        a = score.argmax(1)
        owner = w.argmax(1)
        for j in range(K):
            owner_steps[j] += int((owner == j).sum())
        pks = torch.stack([_pick_for(m, out, a, spec_t, hctx_t, hctx_np, amp) for m, out in zip(loaded_models, outs)],
                          dim=1)
        pk = pks.gather(1, owner[:, None, None].expand(-1, 1, pks.shape[2])).squeeze(1)
        apk = torch.cat([a[:, None], pk], 1).cpu().numpy()
        if rec_bufs is not None:
            for i in range(E):
                if cur[i] < games:
                    rec_bufs[i].append(apk[i].copy())
        o, _, term, trunc, info = env.step(apk[:, 0], np.ascontiguousarray(apk[:, 1:], dtype=np.int32),
                                           reset_seeds=seeds_of(nxt))
        illegal += int(info["illegal"][cur < games].sum())
        for i in np.flatnonzero(term | trunc):
            if cur[i] < games:
                won[cur[i]], ante[cur[i]], steps[cur[i]] = info["won"][i], info["ante"][i], info["steps"][i]
                if recorded is not None:
                    recorded[cur[i]] = np.asarray(rec_bufs[i], dtype=np.int32)
                    rec_bufs[i] = []
                timeouts += int(trunc[i])
                left -= 1
            elif rec_bufs is not None:
                rec_bufs[i] = []
            cur[i], nxt[i], queue = nxt[i], queue, queue + 1
            env.set_deck(i, *combo(nxt[i]))
    k_idx = np.arange(games) % len(combos)
    per = {c: (int((k_idx == j).sum()), int(won[k_idx == j].sum()), float(ante[k_idx == j].mean()))
           for j, c in enumerate(combos[:games])}
    tot_s = max(1, int(owner_steps.sum()))
    res = {
        "combos": per, "games": games, "wins": int(won.sum()), "ante": float(ante.mean()),
        "steps_per_game": float(steps.mean()), "timeouts": timeouts, "illegal": illegal,
        "seconds": time.time() - t0, "per_game": {"won": won, "ante": ante, "steps": steps},
        "owner_step_share": [float(c / tot_s) for c in owner_steps],
    }
    if recorded is not None:
        res["recorded_actions"] = recorded
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoints", nargs="+", help="1 checkpoint (single model) or 2+ checkpoints (vmix_logp ensemble)")
    ap.add_argument("--suite", choices=sorted(BENCH_SUITES), default="test",
                    help="test (TESTOOOO..TEST9999), val (VALOOOOO..VALO9999), or dev (900M..)")
    ap.add_argument("--seed-prefix", default=None, help="override seed prefix (e.g. TEST, VAL)")
    ap.add_argument("--seed-width", type=int, default=4, help="zero-pad width when using --seed-prefix")
    ap.add_argument("--games", type=int, default=None, help="number of games (default: suite default, 10000 for test/val)")
    ap.add_argument("--stake", type=int, default=None, help="stake 1..8 (default: suite default, 8 = Gold)")
    ap.add_argument("--envs", type=int, default=300)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--amp", action="store_true", help="bf16 autocast (CUDA / ROCm)")
    ap.add_argument("--tau", type=float, default=0.05, help="vmix_logp softmax temperature for 2+ checkpoints")
    ap.add_argument("--out", default=None, help="optional output directory for summary.json and games.csv")
    ap.add_argument("--save-replays", default=None, help="optional output .replay file packing all evaluated replays")
    a = ap.parse_args(argv)

    suite_info = BENCH_SUITES[a.suite]
    games = a.games if a.games is not None else suite_info["games"]
    stake = a.stake if a.stake is not None else suite_info["stake"]
    seed_fn = make_seed_fn(a.suite, prefix=a.seed_prefix, width=a.seed_width)
    combos = [(d, stake) for d in DECKS]
    dev = torch.device(a.device)
    groups = BalatroEnv().groups

    loaded = [_load_ckpt(p, groups, dev) for p in a.checkpoints]
    loaded_models = [m for m, _ in loaded]
    cfg = loaded[0][1]
    _warn_env_mismatch(a.checkpoints, [c for _, c in loaded])

    rec = a.save_replays is not None
    if len(loaded_models) == 1:
        cfg.eval_games, cfg.num_envs, cfg.env_threads = games, a.envs, a.threads
        net = Net(loaded_models[0], loaded_models[0].pick_cards, loaded_models[0].pick_cards)
        res = GreedyEval(cfg, dev).run(net, combos, a.amp, seed_fn=seed_fn, record_actions=rec)
    else:
        res = run_vmix_logp(loaded_models, cfg, combos, games, a.envs, a.threads, dev, a.amp, seed_fn,
                            tau=a.tau, record_actions=rec)

    deck_wrs = [w / n for (n, w, _) in res["combos"].values() if n > 0]
    unweighted_wr = float(np.mean(deck_wrs)) if deck_wrs else float("nan")
    summary = {
        "checkpoints": [str(p) for p in a.checkpoints],
        "suite": a.suite if a.seed_prefix is None else f"custom:{a.seed_prefix}",
        "first_seed": str(seed_fn(0)),
        "last_seed": str(seed_fn(games - 1)),
        "games": games,
        "stake": stake,
        "wins": res["wins"],
        "win_rate": res["wins"] / games,
        "unweighted_deck_win_rate": unweighted_wr,
        "ante": res["ante"],
        "steps_per_game": res["steps_per_game"],
        "timeouts": res["timeouts"],
        "illegal": res["illegal"],
        "seconds": res["seconds"],
        "per_deck": {d: {"games": n, "wins": w, "win_rate": w / n, "ante": an}
                     for (d, _), (n, w, an) in res["combos"].items()},
    }
    if "owner_step_share" in res:
        summary["tau"] = a.tau
        summary["owner_step_share"] = res["owner_step_share"]

    if a.out:
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "summary.json").write_text(json.dumps(summary, indent=1))
        pg = res["per_game"]
        with open(out / "games.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["game", "seed", "deck", "stake", "won", "ante", "steps"])
            for k in range(games):
                w.writerow([k, str(seed_fn(k)), combos[k % len(combos)][0], stake,
                            int(pg["won"][k]), int(pg["ante"][k]), int(pg["steps"][k])])

    if a.save_replays:
        t_pack = time.time()
        n_bytes, n_acts = save_replays_balp(
            a.save_replays, res["recorded_actions"], combos, seed_fn, cfg, threads=a.threads
        )
        print(
            f"Saved {games} replays ({n_acts:,} actions) -> {a.save_replays} "
            f"({n_bytes:,} B, {n_bytes * 8 / max(n_acts, 1):.2f} bits/action) in {time.time() - t_pack:.1f}s",
            flush=True,
        )

    print(f"{summary['suite']} ({summary['first_seed']}..{summary['last_seed']}, N={games}): "
          f"WR={100*summary['win_rate']:.2f}% (unweighted={100*unweighted_wr:.2f}%, {res['wins']}/{games}), "
          f"ante={res['ante']:.3f}, t={res['seconds']:.1f}s", flush=True)


if __name__ == "__main__":
    main()
