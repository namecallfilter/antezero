"""Measure the per-game money_ante return (sum over steps of dollars earned / max(1, ante)) of a policy on a source
distribution, to pick money_per_reward.

    python tools/money_scale.py --ckpt runs/120d/ckpts/ckpt_u02500.pt --games 600 --envs 64
    python tools/money_scale.py --ckpt '' ...   # an untrained policy (built from --config_from's run config)

Games: fresh runs on a uniform (deck, stake) over the 15 decks x 8 stakes, and --pool_frac of them from --pool's start
points (all stakes it holds), sampled actions, Endless Mode to --endless_ante. Prints the raw return (money_per_reward
1) by percentile, by final ante and won / lost, and the share of the return earned per ante.
"""
import argparse
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from antezero_agent.algorithms.collector import obs_tensor, policy_inputs  # noqa: E402
from antezero_agent.config import Config  # noqa: E402
from antezero_agent.curriculum.start_points import load_pool  # noqa: E402
from antezero_agent.env import DECKS, BalatroVecEnv, env_kwargs  # noqa: E402
from antezero_agent.eval_jokers import _layout, load_policy  # noqa: E402
from antezero_agent.models import build  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--config_from", default="", help="run config.json for an untrained policy (--ckpt '')")
    ap.add_argument("--games", type=int, default=600)
    ap.add_argument("--envs", type=int, default=64)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--pool", default="pools/human_wrg_v1")
    ap.add_argument("--pool_frac", type=float, default=0.2)
    ap.add_argument("--endless_ante", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="")
    a = ap.parse_args(argv)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(a.threads)
    groups, _ = _layout()
    if a.ckpt:
        model, cfg = load_policy(a.ckpt, groups, dev)
    else:
        cfg = Config()
        for k, v in json.loads(Path(a.config_from).read_text()).items():
            if hasattr(cfg, k):
                setattr(cfg, k, v)
        cfg.embed_from, cfg.compile = "", False
        torch.manual_seed(a.seed)
        model = build(cfg, groups, dev).model.eval()
    d = {**dataclasses.asdict(cfg), "reward_mode": "money_ante", "money_per_reward": 1.0, "reward_deckfix": 0.0,
         "endless_ante": a.endless_ante, "max_steps": 3000}
    env = BalatroVecEnv(a.envs, threads=a.threads, **env_kwargs(d))
    obs = obs_tensor(env, dev)
    pool, points = load_pool(a.pool, "", 0, 99, verbose=False)
    rng = np.random.default_rng(a.seed)

    def assign(i):
        if rng.random() < a.pool_frac:
            p = points[int(rng.integers(len(points)))]
            env.set_start(i, pool, p["sid"], True)
            return int(p["tags"]["stake"])
        env.set_start(i, None, -1, True)
        s = int(rng.integers(1, 9))
        env.set_deck(i, DECKS[int(rng.integers(len(DECKS)))], s)
        return s

    stake = np.array([assign(i) for i in range(env.n)])
    o, info = env.reset(seeds=np.arange(env.n) + 10_000 * a.seed)
    nxt = env.n
    gid = np.arange(env.n)   # each env's game, in start order (the first --games of them count: no short-game bias)
    ret, earned = np.zeros(env.n), np.zeros(env.n)
    by_ante = np.zeros((env.n, 17))
    games = []
    while sum(x["id"] < a.games for x in games) < a.games:
        with torch.no_grad():
            x, mask, spec_t, hctx_t, hctx_np = policy_inputs(obs, o, info, dev)
            act, _, _, pk, _, _ = model.act(x, mask, spec_t, hctx_t, hctx_np, amp=False, pick_fn=model.pick_cards)
        apk = torch.cat([act[:, None], pk], 1).cpu().numpy()
        done_now = []
        # the next game's (deck, stake) / start is set before the step that may end the current one
        o, r, term, trunc, info = env.step(apk[:, 0], np.ascontiguousarray(apk[:, 1:], dtype=np.int32),
                                           reset_seeds=rng.integers(1 << 31, size=env.n))
        ret += r
        earned += info["earned"]
        ante = np.clip(info["ante"], 0, 16)
        np.add.at(by_ante, (np.arange(env.n), ante), r)
        for i in np.flatnonzero(term | trunc):
            games.append({"id": int(gid[i]), "ret": float(ret[i]), "earned": float(earned[i]), "ante": int(info["ante"][i]),
                          "won": bool(info["won"][i]), "stake": int(stake[i]), "by_ante": by_ante[i].tolist()})
            ret[i] = earned[i] = 0.0
            by_ante[i] = 0.0
            stake[i] = assign(i)
            gid[i] = nxt + len(done_now)
            done_now.append(i)
        nxt += len(done_now)
    g = [x for x in games if x["id"] < a.games]
    r = np.array([x["ret"] for x in g])
    pct = {q: float(np.percentile(r, q)) for q in (1, 10, 25, 50, 75, 90, 99, 100)}
    print(f"{len(g)} games ({a.ckpt or 'untrained'}): raw money/ante return mean {r.mean():.2f} sd {r.std():.2f}")
    print("percentiles " + " ".join(f"p{q}={v:.1f}" for q, v in pct.items()))
    won = np.array([x["won"] for x in g])
    ante = np.array([x["ante"] for x in g])
    print(f"won {won.mean():.1%}  mean final ante {ante.mean():.2f}  mean $ earned {np.mean([x['earned'] for x in g]):.1f}")
    for lo, hi in ((0, 1), (2, 2), (3, 3), (4, 5), (6, 8), (9, 12), (13, 99)):
        m = (ante >= lo) & (ante <= hi)
        if m.any():
            print(f"  final ante {lo}-{hi}: {m.sum():4d} games, return mean {r[m].mean():6.2f} "
                  f"p10 {np.percentile(r[m], 10):6.2f} p90 {np.percentile(r[m], 90):6.2f}")
    share = np.array([x["by_ante"] for x in g]).sum(0) / max(r.sum(), 1e-9)
    print("return share by ante: " + " ".join(f"{k}:{s:.2f}" for k, s in enumerate(share) if s > 0.005))
    if a.out:
        Path(a.out).write_text(json.dumps({"percentiles": pct, "mean": float(r.mean()), "games": g}))


if __name__ == "__main__":
    main()
