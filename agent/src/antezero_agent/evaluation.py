"""Greedy evaluation: the policy plays a fixed set of games taking its most likely action and card picks, so its curve
moves only with the policy (while the trained combos stay the same: a curriculum's unlocks change the set).

Game k plays the k-th of the combos the run trains on (cycling over Combos.played) from seed 900,000,000 + k, to the
ante-8 win (final ante 9) or the loss. With the 15 decks at Gold stake and 8,010 games, these are the games of
TODO.md's greedy numbers."""
import time

import numpy as np
import torch

from .algorithms.collector import obs_tensor, policy_inputs
from .config import as_dict
from .env import BalatroVecEnv, env_kwargs

SEED0 = 900_000_000

# Standard 8-char real-Balatro string-seed benchmark suites (deck = DECKS[k % 15], Gold stake 8). The game's seed box
# turns every 0 into the letter O, so the seeds are written with O (game 1203 of "test" is TEST12O3):
# - "test": TESTOOOO..TEST9999 (10,000 held-out final test games)
# - "val":  VALOOOOO..VALO9999 (10,000 validation / hyperparam-tuning games)
# - "dev":  legacy u64 seeds 900,000,000..900,008,009 (8,010 in-loop dev games)
BENCH_SUITES = {
    "test": {"prefix": "TEST", "width": 4, "games": 10_000, "stake": 8},
    "val":  {"prefix": "VAL",  "width": 5, "games": 10_000, "stake": 8},
    "dev":  {"prefix": None,   "width": 0, "games": 8_010,  "stake": 8},
}


def _str_seed(prefix, width, k):
    """Seed `k` of a string suite, as the game's seed box holds it: with the letter O for every 0."""
    return f"{prefix}{int(k):0{int(width)}d}".replace("0", "O")


def make_seed_fn(suite="test", prefix=None, width=4):
    """Return `k -> seed` for a benchmark suite ('test', 'val', 'dev') or a custom string prefix."""
    if prefix is not None:
        return lambda k: _str_seed(prefix, width, k)
    if suite not in BENCH_SUITES:
        raise ValueError(f"unknown suite {suite!r}: choose from {sorted(BENCH_SUITES)}")
    s = BENCH_SUITES[suite]
    if s["prefix"] is None:
        return lambda k: SEED0 + int(k)
    return lambda k: _str_seed(s["prefix"], s["width"], k)


class GreedyEval:
    """eval_games games on envs of their own (as many as the run's, at most one per game)."""

    def __init__(self, cfg, dev):
        self.games, self.dev = cfg.eval_games, dev
        self.env = BalatroVecEnv(min(cfg.num_envs, cfg.eval_games), threads=cfg.env_threads,
                                 **env_kwargs({**as_dict(cfg), "endless_ante": 8}))
        self.obs = obs_tensor(self.env, dev)

    def run(self, net, combos, amp, seed_fn=None, record_actions=False):
        """Play every game with the network (a models.Net) over `combos` (Combos.played). `seed_fn`: optional
        callable `k -> int | str` giving game k's seed (default: integer `SEED0 + k`). Returns {"combos": {combo:
        (games, wins, mean final ante)}, "games", "wins", "ante", "steps_per_game", "timeouts", "illegal" (refused
        actions), "seconds", "per_game": {"won", "ante", "steps"}}. With `record_actions=True`, also includes
        `"recorded_actions": list[np.ndarray]` of `(T, 1+P)` action+pick arrays."""
        env, G, E = self.env, self.games, self.env.n
        t0 = time.time()
        combo = lambda k: combos[k % len(combos)]   # noqa: E731
        seeds_of = (lambda arr: SEED0 + arr) if seed_fn is None else (lambda arr: [seed_fn(int(k)) for k in arr])
        cur, nxt = np.arange(E), np.arange(E, 2 * E)   # each env's game and the one after (k >= G: not counted)
        for i in range(E):
            env.set_deck(i, *combo(cur[i]))
        o, info = env.reset(seeds=seeds_of(cur))
        for i in range(E):
            env.set_deck(i, *combo(nxt[i]))
        won, ante, steps = np.zeros(G, bool), np.zeros(G, np.int64), np.zeros(G, np.int64)
        left, queue, timeouts, illegal = G, 2 * E, 0, 0
        rec_bufs = [[] for _ in range(E)] if record_actions else None
        recorded = [None] * G if record_actions else None
        net.model.eval()
        while left:
            ok = np.isfinite(env.obs_buffer).all(1) & np.isfinite(o["selection"]).all(1)
            if not ok.all():
                raise RuntimeError(f"non-finite observation features in the greedy evaluation: games "
                                   f"{cur[~ok][:8].tolist()} (seeds {list(seeds_of(cur[~ok][:8]))}, combo {combos} [k % "
                                   f"{len(combos)}])")
            x, mask, spec_t, hctx_t, hctx_np = policy_inputs(self.obs, o, info, self.dev)
            a, _, _, pk, _, _ = net.model.act(x, mask, spec_t, hctx_t, hctx_np, amp=amp, pick_fn=net.pick_roll,
                                              greedy=True)
            apk = torch.cat([a[:, None], pk], 1).cpu().numpy()
            if rec_bufs is not None:
                for i in range(E):
                    if cur[i] < G:
                        rec_bufs[i].append(apk[i].copy())
            o, _, term, trunc, info = env.step(apk[:, 0], np.ascontiguousarray(apk[:, 1:], dtype=np.int32),
                                               reset_seeds=seeds_of(nxt))
            illegal += int(info["illegal"][cur < G].sum())
            for i in np.flatnonzero(term | trunc):
                if cur[i] < G:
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
        k = np.arange(G) % len(combos)
        per = {c: (int((k == j).sum()), int(won[k == j].sum()), float(ante[k == j].mean()))
               for j, c in enumerate(combos[:G])}
        res = {"combos": per, "games": G, "wins": int(won.sum()), "ante": float(ante.mean()),
               "steps_per_game": float(steps.mean()), "timeouts": timeouts, "illegal": illegal,
               "seconds": time.time() - t0, "per_game": {"won": won, "ante": ante, "steps": steps}}
        if recorded is not None:
            res["recorded_actions"] = recorded
        return res
