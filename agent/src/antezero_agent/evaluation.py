"""Greedy evaluation: the policy plays a fixed set of games taking its most likely action and card picks, so its curve
moves only with the policy (while the trained combos stay the same: a curriculum's unlocks change the set).

Game k plays the k-th of the combos the run trains on (cycling over Combos.played) from seed 900,000,000 + k, to the
ante-8 win (final ante 9) or the loss. With the 15 decks at Gold stake and 8,010 games, these are the games of
TODO.md's greedy numbers.

eval_extra (config) adds more evaluations of the same games (seeds) on other combos, each logged apart: s<k>, the 15
decks at stake k; jokerless_s<k>, the Jokerless challenge (its Challenge Deck) at stake k.

eval_boss (config) adds the final-boss eval to the main one (BossForks): each game that reaches the ante-8 boss blind
select is copied there and played to the end of that blind against each showdown boss and the combo boss, by the same
greedy policy, while the game itself plays on. See boss_summary for what it reports."""
import time

import numpy as np
import torch

from .algorithms.collector import obs_tensor, policy_inputs
from .config import as_dict
from .env import DECKS, FINAL_BOSSES, SHOWDOWN_BOSSES, BalatroVecEnv, env_kwargs

SEED0 = 900_000_000

# Standard 8-char real-Balatro string-seed benchmark suites (deck = DECKS[k % 15], Gold stake 8):
# - "test": TEST0000..TEST9999 (10,000 held-out final test games)
# - "val":  VAL00000..VAL09999 (10,000 validation / hyperparam-tuning games)
# - "dev":  legacy u64 seeds 900,000,000..900,008,009 (8,010 in-loop dev games)
BENCH_SUITES = {
    "test": {"prefix": "TEST", "width": 4, "games": 10_000, "stake": 8},
    "val":  {"prefix": "VAL",  "width": 5, "games": 10_000, "stake": 8},
    "dev":  {"prefix": None,   "width": 0, "games": 8_010,  "stake": 8},
}


def make_seed_fn(suite="test", prefix=None, width=4):
    """Return `k -> seed` for a benchmark suite ('test', 'val', 'dev') or a custom string prefix."""
    if prefix is not None:
        return lambda k: f"{prefix}{int(k):0{int(width)}d}"
    if suite not in BENCH_SUITES:
        raise ValueError(f"unknown suite {suite!r}: choose from {sorted(BENCH_SUITES)}")
    s = BENCH_SUITES[suite]
    if s["prefix"] is None:
        return lambda k: SEED0 + int(k)
    p, w = s["prefix"], s["width"]
    return lambda k: f"{p}{int(k):0{w}d}"


JOKERLESS_DECK = "c_jokerless_1"   # (the deck column of a Jokerless evaluation's rows: the challenge's own deck)


def boss_name(key):
    """A final boss's short name (bl_final_bell -> bell, combo -> combo)."""
    return key.removeprefix("bl_final_")


def boss_summary(won, first, faced, clone_won, each, combo):
    """The final-boss eval of G games. won (G,) bool: the game was won; first (G,) int: the FINAL_BOSSES index of the
    boss the game had when it first reached the ante-8 boss blind select, -1 if it never did; faced (G,) int: the boss
    it played there (after any reroll), -1 if none; clone_won (G, 6) float: whether the copy at that blind select beat
    each FINAL_BOSSES boss (NaN for a game that never reached it). each / combo: the build score's weights.

    Returns (summary dict, build score per game). The build score of a game is each * (showdown bosses its copies
    beat) + combo * (its combo copy beat the combo), 0 for a game that never reached the boss blind select. The dict:
    games, reached, reach_rate, win (the normal win rate), orig_win_reached (the game's own win rate given it reached
    the boss), <boss>_win (each showdown boss's copies, given reached), mean_boss_win (their mean, 1/5 each),
    combo_win, build_score (mean over all games), build_score_reached; natural_<boss>_games / _wins / _win (the games
    themselves, split by the boss they played); rerolled (reached games that played another boss than they first
    had) and same_boss_agree (share of the reached, not rerolled games whose copy against their own boss ended as the
    game did: a check of the copies)."""
    won, first, faced = np.asarray(won, bool), np.asarray(first), np.asarray(faced)
    G = len(won)
    reached = first >= 0
    R = int(reached.sum())
    nan = float("nan")

    def mean(x):
        return float(np.mean(x)) if len(x) else nan

    out = {"games": G, "reached": R, "reach_rate": R / G if G else nan, "win": mean(won),
           "orig_win_reached": mean(won[reached])}
    cw = clone_won[reached]
    rates = []
    for b, key in enumerate(SHOWDOWN_BOSSES):
        rates.append(mean(cw[:, b]))
        out[f"{boss_name(key)}_win"] = rates[-1]
    out["mean_boss_win"] = float(np.mean(rates)) if R else nan
    out["combo_win"] = mean(cw[:, len(SHOWDOWN_BOSSES)])
    score = np.zeros(G)
    score[reached] = each * cw[:, :len(SHOWDOWN_BOSSES)].sum(1) + combo * cw[:, len(SHOWDOWN_BOSSES)]
    out["build_score"] = mean(score)
    out["build_score_reached"] = mean(score[reached])
    for b, key in enumerate(SHOWDOWN_BOSSES):
        m = reached & (faced == b)
        out[f"natural_{boss_name(key)}_games"] = int(m.sum())
        out[f"natural_{boss_name(key)}_wins"] = int(won[m].sum())
        out[f"natural_{boss_name(key)}_win"] = mean(won[m])
    same = reached & (faced == first)
    out["rerolled"] = int((reached & (faced != first)).sum())
    out["same_boss_agree"] = mean(clone_won[same, faced[same]] == won[same])
    return out, score


class BossForks:
    """The final-boss eval's copies (eval_boss): envs of their own, 6 per eval env (one per FINAL_BOSSES boss), each
    playing a copy of an eval game from its ante-8 boss blind select to the end of that blind (boss rerolls masked),
    stepped beside the eval games with the same greedy policy."""

    def __init__(self, main, dev, threads, kwargs):
        self.env = BalatroVecEnv(len(FINAL_BOSSES) * main.n, threads=threads, **kwargs)
        self.dev = dev
        self.obs = torch.from_numpy(self.env.obs_buffer)

    def start(self, games):
        """Clear the results for an evaluation of `games` games."""
        self.free = list(range(self.env.n))[::-1]
        self.active = {}   # fork env -> (game, FINAL_BOSSES index)
        self.first = np.full(games, -1)
        self.clone_won = np.full((games, len(FINAL_BOSSES)), np.nan)
        self.seconds, self.steps, self.illegal, self.truncated = 0.0, 0, 0, 0

    def take(self, src, cur, games):
        """Start the copies of the eval envs (`src`) that reached the boss blind select this step (their game: cur;
        only games < `games` count), and drop src's forks."""
        forks = src.boss_forks()
        if not forks:
            return
        t0 = time.time()
        ids, srcs, bosses = [], [], []
        for i, key in forks:
            g = int(cur[i])
            if g >= games:
                continue
            if len(self.free) < len(FINAL_BOSSES):
                raise RuntimeError("final-boss eval: no free envs for the copies")
            self.first[g] = FINAL_BOSSES.index(key)
            for b, boss in enumerate(FINAL_BOSSES):
                j = self.free.pop()
                ids.append(j)
                srcs.append(i)
                bosses.append(boss)
                self.active[j] = (g, b)
        if ids:
            self.env.fork_boss(ids, src, srcs, bosses)
            # A copy whose SelectBlind immediately ends the round (e.g. empty deck / 0 hand size) has no legal action;
            # record it as a loss now so step() never sees a dead env.
            for j in ids:
                if not self.env._masks[j].any():
                    g, b = self.active.pop(j)
                    self.clone_won[g, b] = 0.0
                    self.free.append(j)
        src.drop_boss_forks([i for i, _ in forks])
        self.seconds += time.time() - t0

    def step(self, net, amp):
        """One greedy step of every copy in play."""
        if not self.active:
            return
        t0 = time.time()
        e, dev = self.env, self.dev
        ids = np.array(sorted(self.active), dtype=np.int64)
        dead = ~e._masks[ids].any(1)
        if dead.any():
            raise RuntimeError(f"final-boss eval: copies {ids[dead][:8].tolist()} have no legal action")
        x = torch.cat([self.obs[ids], torch.from_numpy(e.sel_buffer[ids])], 1).to(dev)
        if not torch.isfinite(x).all():
            raise RuntimeError("non-finite observation features in the final-boss eval")
        hctx = e._hctx[ids]
        a, _, _, pk, _, _ = net.model.act(x, torch.from_numpy(e._masks[ids].view(bool)).to(dev),
                                          torch.from_numpy(e._specs[ids]).to(dev).long(),
                                          torch.from_numpy(hctx).to(dev), hctx, amp=amp, pick_fn=net.pick_roll,
                                          greedy=True)
        apk = torch.cat([a[:, None], pk], 1).cpu().numpy()
        info = e.step_some(ids, apk[:, 0], np.ascontiguousarray(apk[:, 1:], dtype=np.int32))
        self.steps += len(ids)
        self.illegal += int(info["illegal"].sum())
        for k in np.flatnonzero(info["terminated"] | info["truncated"]):
            g, b = self.active.pop(int(ids[k]))
            self.clone_won[g, b] = float(info["won"][k])
            self.truncated += int(info["truncated"][k])
            self.free.append(int(ids[k]))
        self.seconds += time.time() - t0


class GreedyEval:
    """eval_games games on envs of their own (as many as the run's, at most one per game). challenge: every game is
    a run of that challenge (on its deck, at the combo's stake). boss: the final-boss eval (BossForks) in each run."""

    def __init__(self, cfg, dev, challenge=None, boss=False):
        self.games, self.dev = cfg.eval_games, dev
        ch = dict(challenge=challenge, challenge_frac=1.0) if challenge else {}
        kwargs = {**env_kwargs({**as_dict(cfg), "endless_ante": 8}), **ch}
        self.env = BalatroVecEnv(min(cfg.num_envs, cfg.eval_games), threads=cfg.env_threads,
                                 **kwargs, **({"boss_forks": True} if boss else {}))
        self.obs = obs_tensor(self.env, dev)
        self.boss = BossForks(self.env, dev, cfg.env_threads, kwargs) if boss else None
        self.boss_weights = (cfg.eval_boss_each, cfg.eval_boss_combo)

    def run(self, net, combos, amp, forks=True, seed_fn=None, record_actions=False):
        """Play every game with the network (a models.Net) over `combos` (Combos.played). `seed_fn`: optional
        callable `k -> int | str` giving game k's seed (default: integer `SEED0 + k`). Returns {"combos": {combo:
        (games, wins, mean final ante)}, "games", "wins", "ante", "steps_per_game", "timeouts", "illegal" (refused
        actions), "seconds", "per_game": {"won", "ante", "steps"}}; with the final-boss eval (and `forks`), also
        "boss" (boss_summary's dict, with the copies' "fork_seconds", "fork_steps", "fork_illegal" and
        "fork_truncated") and "boss_games" (per game: won, first, faced, clone_won, build_score). With
        `record_actions=True`, also includes `"recorded_actions": list[np.ndarray]` of `(T, 1+P)` action+pick arrays."""
        env, G, E = self.env, self.games, self.env.n
        t0 = time.time()
        boss = self.boss if forks else None
        if self.boss is not None:
            env.drop_boss_forks(range(E))
        if boss is not None:
            boss.start(G)
        faced = np.full(G, -1)
        combo = lambda k: combos[k % len(combos)]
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
                                   f"{cur[~ok][:8].tolist()} (combo {combos} [k % {len(combos)}])")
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
            if boss is not None:   # (before the games that ended hand their envs on)
                boss.take(env, cur, G)
            for i in np.flatnonzero(term | trunc):
                if cur[i] < G:
                    won[cur[i]], ante[cur[i]], steps[cur[i]] = info["won"][i], info["ante"][i], info["steps"][i]
                    faced[cur[i]] = info["final_boss"][i]
                    if recorded is not None:
                        recorded[cur[i]] = np.asarray(rec_bufs[i], dtype=np.int32)
                        rec_bufs[i] = []
                    timeouts += int(trunc[i])
                    left -= 1
                elif rec_bufs is not None:
                    rec_bufs[i] = []
                cur[i], nxt[i], queue = nxt[i], queue, queue + 1
                env.set_deck(i, *combo(nxt[i]))
            if boss is not None:
                boss.step(net, amp)
        while boss is not None and boss.active:
            boss.step(net, amp)
        k = np.arange(G) % len(combos)
        per = {c: (int((k == j).sum()), int(won[k == j].sum()), float(ante[k == j].mean()))
               for j, c in enumerate(combos[:G])}
        res = {"combos": per, "games": G, "wins": int(won.sum()), "ante": float(ante.mean()),
               "steps_per_game": float(steps.mean()), "timeouts": timeouts, "illegal": illegal,
               "seconds": time.time() - t0, "per_game": {"won": won, "ante": ante, "steps": steps}}
        if recorded is not None:
            res["recorded_actions"] = recorded
        if boss is not None:
            summary, score = boss_summary(won, boss.first, faced, boss.clone_won, *self.boss_weights)
            res["boss"] = {**summary, "fork_seconds": boss.seconds, "fork_steps": boss.steps,
                           "fork_illegal": boss.illegal, "fork_truncated": boss.truncated}
            res["boss_games"] = {"won": won, "first": boss.first.copy(), "faced": faced,
                                 "clone_won": boss.clone_won.copy(), "build_score": score}
        return res


class ExtraEvals:
    """The extra greedy evaluations of eval_extra (config), beside the main one (`main`, a GreedyEval whose envs the
    normal ones share). `run` plays them all; yields (name, results) as GreedyEval.run."""

    def __init__(self, cfg, dev, main):
        self.evals = []
        jokerless = None
        for name in cfg.eval_extra_names():
            stake = int(name[-1])
            if name.startswith("jokerless_"):
                jokerless = jokerless or GreedyEval(cfg, dev, "jokerless")
                self.evals.append((name, jokerless, [("b_red", stake)]))
            else:
                self.evals.append((name, main, [(d, stake) for d in DECKS]))

    def run(self, net, amp):
        for name, ev, combos in self.evals:
            res = ev.run(net, combos, amp, forks=False)   # (the final-boss eval is the main one's)
            if name.startswith("jokerless_"):   # (the challenge replaces the combo's deck)
                res["combos"] = {(JOKERLESS_DECK, s): v for (_, s), v in res["combos"].items()}
            yield name, res
