"""What a run writes besides checkpoints: log.csv / W&B rows each update, the interval tables with each checkpoint,
the console line, and the trackers they are made from."""
import time

import numpy as np

from .. import speed as SP
from ..config import as_dict
from ..env import FINAL_BOSSES, JOKER_KEYS, is_challenge
from .games import BestGames, GameRecords, GameStats, TargetReplays
from .run_logger import RunLogger
from .trackers import (ActionShares, CompletionTracker, ConsTracker, GauntletStats, HandTracker, JokerTracker,
                       PlayStats)


class Trackers:
    """Everything counted per step and per finished game: the trackers, the completion table and the best won game
    of each deck. Like the completion table, the per-game tables (hands, jokers, consumables; `fresh_games` of them
    since the last checkpoint) count new runs only: a start-pool game begins partway through a recorded run.
    `saved`: the checkpoint resumed from, or None."""

    def __init__(self, cfg, env, run_dir, saved):
        E = env.n
        self.completion = new_completion()
        if saved:
            self.completion.load(saved["completion"])
        self.cons, self.jok, self.hands = ConsTracker(env.actions), JokerTracker(E), HandTracker(E)
        shaping = cfg.reward_deck_beta > 0 and cfg.deck_target != "none"
        win_hand = cfg.win_hand_target != "none"
        self.plays, self.games, self.acts = (PlayStats(), GameStats(E, gold=cfg.anneal, challenge=cfg.challenge != "none",
                                                                    deck_shaping=shaping, win_hand=win_hand),
                                             ActionShares(env.actions))
        cfgd = as_dict(cfg)
        self.best = BestGames(run_dir, cfgd, cfg.resume)
        self.target_replays = TargetReplays(run_dir, cfgd, cfg.resume)
        self.endless_ante = cfg.endless_ante
        self.fresh_games = 0
        self.env = env
        self.gauntlet = GauntletStats(FINAL_BOSSES) if getattr(cfg, "boss_gauntlet", False) else None

    def before_step(self, o, a_np, fresh, sl=slice(None), slot=0):
        """fresh: which envs play a new run (not a start-pool game)."""
        self.cons.before(o, a_np, fresh, slot=slot)
        self.jok.observe(o, sl=sl)
        self.hands.observe(o, sl=sl)
        self.acts.add(a_np)

    def after_step(self, r, info, ok, fresh, sl=slice(None), slot=0):
        self.plays.add(info, ok)
        self.cons.after(info["illegal"], slot=slot)
        self.games.step(r, info, sl=sl)
        self.jok.blinds_beaten(info["blinds"] * fresh, sl=sl)
        if self.gauntlet is not None:
            self.gauntlet.step(info)

    def game_over(self, i, won, info, combo, start_ante, records, update, steps=0, info_i=None):
        """Env i's game of `combo` ended (start_ante: the ante it started at from the pool; None: a new run)."""
        j = i if info_i is None else info_i
        if start_ante is None and is_challenge(info, j):
            # A challenge run (on the challenge's deck, not its combo's): no joker or best-game tables.
            self.jok.forget(i)
        elif start_ante is None:
            self.fresh_games += 1
            t_idx = int(info["target"][j]) if "target" in info else -1
            shop_tilt = bool(info["shop_tilt"][j]) if "shop_tilt" in info else False
            if won:
                self.completion.won(combo[1], self.jok.last[i])
                if t_idx < 0 and not shop_tilt:
                    self.best.won(i, combo, info["score"][j], records, update)
            if t_idx >= 0:
                self.target_replays.maybe_save(i, combo, JOKER_KEYS[t_idx], records, steps)
                if "target_held_antes" in info:
                    sold = "target_sold_ante" in info and bool(info["target_sold"][j])
                    self.jok.target_over(JOKER_KEYS[t_idx], int(info["target_held_antes"][j]),
                                         int(info["target_trigger_antes"][j]), int(info["target_reset_antes"][j]),
                                         sold, sold and bool(info["target_sold_trig"][j]),
                                         int(info["target_sold_ante"][j]) if sold else 0)
            self.jok.game_over(i, won, int(info["ante"][j]))
            self.hands.game_over(i, won, int(info["hand_played"][j]))
        else:
            self.jok.forget(i)
        self.games.game_over(i, info, start_ante, self.endless_ante, info_i=j, stake=combo[1])


def new_completion():
    return CompletionTracker(JokerTracker(1).key_index)


def _combo_mean(qs, k):
    """The mean over the combos' recent games (field k of each (won, ante)), every combo weighted alike."""
    return float(np.mean([np.mean([g[k] for g in q]) for q in qs])) if qs else float("nan")


class Logger:
    """The per-update row (log.csv, W&B, console) and the interval tables."""

    def __init__(self, cfg, run_dir, opt, plan, tally, state, meta):
        """meta: what W&B keeps with the config besides it (code version, parameter count, device)."""
        self.cfg, self.tr, self.plan, self.combos, self.starts = cfg, tally, plan, plan.combos, plan.starts
        self.anneal = getattr(plan, "anneal", None)
        self.loss_replay = getattr(plan, "loss_replay", None)
        self.run_dir = run_dir
        self.out = RunLogger(run_dir, {**as_dict(cfg), **meta}, opt, cfg.resume, state.update)
        self.last_time, self.last_steps = time.time(), state.steps
        c, combos = cfg, plan.combos
        eval_combos = plan.eval_combos()
        if self.anneal is not None and eval_combos:
            self.stake = max(s for (_, s) in eval_combos)
        elif c.all_stakes and c.combo_weights:   # (the stake jokers_won1 / jokers_won100 count: the highest played)
            self.stake = max(s for (_, s) in combos.all_combos)
        else:
            self.stake = (max(int(x) for x in c.stakes.split(",")) if c.all_stakes and c.stakes
                          else c.stake_only if c.all_stakes and c.stake_only else c.stake)

    def update(self, state, roll, m, times):
        """Write the row of the update that just ended (roll: the collector's counts, m: the algorithm's metrics,
        times: the seconds of the update's parts).

        win / ante average the last 2000 new runs as sampled, so combo_weights tilt them; win_unweighted /
        ante_unweighted weight every combo's last 500 vanilla new runs alike: no start-pool game, no target joker
        (target_frac), no shop tilt (ban_jokers_frac), and with anneal only the target's (Gold) combos. (Before
        2026-12-19 they counted every new run, the means of the combo/* and combo_ante/* charts.) post_win_share: the share of the rollout's steps taken past ante 8 (Endless Mode after an ante-8
        win), new runs and start-pool games alike. reorder_unneeded_share: the share of the rollout's steps that
        reordered the jokers where their order cannot change the next action (0 with reorder_mask). With a reorder
        cost: reorder_cost, the total the rollout's reorders paid (all envs), reorders_charged / reorders_exempt,
        the reorders that paid / were exempt (reorder_cost.py)."""
        tr, combos, comp = self.tr, self.combos, self.tr.completion
        now = time.time()
        sps = (state.steps - self.last_steps) / max(1e-9, now - self.last_time)
        self.last_time, self.last_steps = now, state.steps
        eval_set = set(self.plan.eval_combos())
        recent = [q for c, q in combos.recent_vanilla.items() if q and (not eval_set or c in eval_set)]
        roll_steps = max(1, roll.get("steps", self.cfg.num_steps * self.cfg.num_envs))
        row = {"update": state.update, "steps": state.steps, "games": state.games, "sps": round(sps),
               **tr.games.row(), "win_unweighted": _combo_mean(recent, 0), "ante_unweighted": _combo_mean(recent, 1),
               "illegal": roll["illegal"], "timeouts": roll["timeouts"],
               "post_win_share": roll["post_win"] / roll_steps,
               "reorder_unneeded_share": roll["reorders_unneeded"] / roll_steps,
               **({k: roll.get(k, 0) for k in ("reorder_cost", "reorders_charged", "reorders_exempt")}
                  if self.cfg.reorder_cost or self.cfg.reorder_cost_unneeded else {}),
               **m, **times,
               "best_score": tr.games.best_score, "unlocked": len(combos.unlocked), "passed": len(combos.passed),
               "combos_won": sum(1 for c in combos.unlocked if combos.wins.get(c)), "dead_ends": roll["dead_ends"],
               "softlocks_avoided": roll["softlocks_avoided"], "blinds_attempted": state.blinds_attempted,
               "jokers_won1": comp.coverage(self.stake, 1), "jokers_won100": comp.coverage(self.stake, 100),
               **tr.plays.row(), "start_frac": self.starts.frac}
        if tr.gauntlet is not None:
            row.update(tr.gauntlet.row())
        ann_wb = {}
        if self.anneal is not None:
            ann_row, ann_wb = self.anneal.flush()
            row.update(ann_row)
        if self.loss_replay is not None:
            row.update(self.loss_replay.flush())
        self.out.write(
            row,
            {**tr.plays.wandb(), **tr.acts.wandb(), **tr.games.target_wandb(), **ann_wb} if self.out.wb else None,
        )
        tr.plays.reset()
        tr.acts.reset()
        if self.cfg.compile and state.update <= 2:
            print(f"update {state.update}: {SP.summary()}", flush=True)
        f = lambda k, spec: format(row[k], spec)   # noqa: E731
        print(f"update {state.update:5d}  steps {state.steps:>12,}  games {state.games:>9,}  {sps:6.0f} sps  "
              f"return {f('return', '.3f')}  ante {f('ante', '.2f')}  win {f('win', '.2%')}  blinds/g "
              f"{f('blinds', '.2f')}  money ${f('money', '.2f')}  best hand 10^{f('best_hand', '.3f')}  "
              f"deck fixed {f('deck_bits', '.2f')} bits  "
              f"ent {m['ent']:.2f}  ent_coef {m['ent_coef']:.4f}  kl {m['kl']:.4f}"
              + (f"  starts: win {f('start_win', '.2%')} ante +{f('start_ante_gain', '.2f')}" if self.starts.on else "")
              + (f"  alpha {row['alpha']:.3f}  gold: win {f('gold_win', '.2%')} ante {f('gold_ante', '.2f')}"
                 f"  vl src/win {m['vl_src']:.4f}/{m['vl_win']:.4f}  ev src/win {m['ev_src']:.3f}/{m['ev_win']:.3f}"
                 if self.anneal is not None else ""),
              flush=True)

    def eval(self, state, res, name=""):
        """A greedy evaluation's results (evaluation.GreedyEval.run): eval.csv (eval_<name>.csv for an eval_extra
        one), W&B and the console. Its seconds are left out of the next row's sps."""
        self.out.eval_table(state.update, state.steps, res, name)
        self.last_time += res["seconds"]
        print(f"eval{' ' + name if name else ''} at update {state.update}: greedy win {res['wins'] / res['games']:.2%} of {res['games']:,} games, "
              f"ante {res['ante']:.2f}, {res['steps_per_game']:.0f} steps/game, {res['timeouts']} timeouts, "
              f"{res['illegal']} refused actions, "
              f"{res['seconds']:.0f} s", flush=True)

    def tables(self, state):
        """The interval tables (hands, jokers, consumables, combos, completion), written with each checkpoint."""
        tr = self.tr
        if self.cfg.joker_activation_stats and hasattr(tr.env, "take_joker_activation"):
            tr.jok.add_activation(tr.env.take_joker_activation())
        self.out.interval_tables(state.update, state.steps, state.games, tr.fresh_games,
                                 tr.completion, tr.cons, tr.jok, tr.hands, self.combos, tr.best.best)
        if self.loss_replay is not None:
            self.loss_replay.write_tables(self.run_dir)
        tr.fresh_games = 0

    def finish(self, stopped):
        self.out.finish(stopped=stopped)


__all__ = [
    "BestGames", "GameRecords", "GameStats", "Logger", "RunLogger", "TargetReplays", "Trackers", "new_completion",
]
