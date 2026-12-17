"""Greedy evaluation: the policy plays a fixed set of games taking its most likely action and card picks, so its curve
moves only with the policy (while the trained combos stay the same: a curriculum's unlocks change the set).

Game k plays the k-th of the combos the run trains on (cycling over Combos.played) from seed 900,000,000 + k, to the
ante-8 win (final ante 9) or the loss. With the 15 decks at Gold stake and 8,010 games, these are the games of
TODO.md's greedy numbers.

eval_extra (config) adds more evaluations of the same games (seeds) on other combos, each logged apart: s<k>, the 15
decks at stake k; jokerless_s<k>, the Jokerless challenge (its Challenge Deck) at stake k."""
import time

import numpy as np
import torch

from .algorithms.collector import obs_tensor, policy_inputs
from .config import as_dict
from .env import DECKS, BalatroVecEnv, env_kwargs

SEED0 = 900_000_000


JOKERLESS_DECK = "c_jokerless_1"   # (the deck column of a Jokerless evaluation's rows: the challenge's own deck)


class GreedyEval:
    """eval_games games on envs of their own (as many as the run's, at most one per game). challenge: every game is
    a run of that challenge (on its deck, at the combo's stake)."""

    def __init__(self, cfg, dev, challenge=None):
        self.games, self.dev = cfg.eval_games, dev
        ch = dict(challenge=challenge, challenge_frac=1.0) if challenge else {}
        self.env = BalatroVecEnv(min(cfg.num_envs, cfg.eval_games), threads=cfg.env_threads,
                                 **env_kwargs({**as_dict(cfg), "endless_ante": 8}), **ch)
        self.obs = obs_tensor(self.env, dev)

    def run(self, net, combos, amp):
        """Play every game with the network (a models.Net) over `combos` (Combos.played). Returns {"combos": {combo:
        (games, wins, mean final ante)}, "games", "wins", "ante", "steps_per_game", "timeouts", "illegal" (refused
        actions), "seconds"}."""
        env, G, E = self.env, self.games, self.env.n
        t0 = time.time()
        combo = lambda k: combos[k % len(combos)]   # noqa: E731
        cur, nxt = np.arange(E), np.arange(E, 2 * E)   # each env's game and the one after (k >= G: not counted)
        for i in range(E):
            env.set_deck(i, *combo(cur[i]))
        o, info = env.reset(seeds=SEED0 + cur)
        for i in range(E):
            env.set_deck(i, *combo(nxt[i]))
        won, ante, steps = np.zeros(G, bool), np.zeros(G, np.int64), np.zeros(G, np.int64)
        left, queue, timeouts, illegal = G, 2 * E, 0, 0
        net.model.eval()
        while left:
            ok = np.isfinite(env.obs_buffer).all(1) & np.isfinite(o["selection"]).all(1)
            if not ok.all():
                raise RuntimeError(f"non-finite observation features in the greedy evaluation: games "
                                   f"{cur[~ok][:8].tolist()} (game k: seed {SEED0} + k, combo {combos} [k % "
                                   f"{len(combos)}])")
            x, mask, spec_t, hctx_t, hctx_np = policy_inputs(self.obs, o, info, self.dev)
            a, _, _, pk, _, _ = net.model.act(x, mask, spec_t, hctx_t, hctx_np, amp=amp, pick_fn=net.pick_roll,
                                              greedy=True)
            apk = torch.cat([a[:, None], pk], 1).cpu().numpy()
            o, _, term, trunc, info = env.step(apk[:, 0], np.ascontiguousarray(apk[:, 1:], dtype=np.int32),
                                               reset_seeds=SEED0 + nxt)
            illegal += int(info["illegal"][cur < G].sum())
            for i in np.flatnonzero(term | trunc):
                if cur[i] < G:
                    won[cur[i]], ante[cur[i]], steps[cur[i]] = info["won"][i], info["ante"][i], info["steps"][i]
                    timeouts += int(trunc[i])
                    left -= 1
                cur[i], nxt[i], queue = nxt[i], queue, queue + 1
                env.set_deck(i, *combo(nxt[i]))
        k = np.arange(G) % len(combos)
        per = {c: (int((k == j).sum()), int(won[k == j].sum()), float(ante[k == j].mean()))
               for j, c in enumerate(combos[:G])}
        return {"combos": per, "games": G, "wins": int(won.sum()), "ante": float(ante.mean()),
                "steps_per_game": float(steps.mean()), "timeouts": timeouts, "illegal": illegal,
                "seconds": time.time() - t0}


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
            res = ev.run(net, combos, amp)
            if name.startswith("jokerless_"):   # (the challenge replaces the combo's deck)
                res["combos"] = {(JOKERLESS_DECK, s): v for (_, s), v in res["combos"].items()}
            yield name, res
