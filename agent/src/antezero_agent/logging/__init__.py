"""What a run writes besides checkpoints: log.csv / W&B rows each update, the interval tables with each checkpoint,
the console line, and the trackers they are made from."""
import time

from .. import speed as SP
from ..config import as_dict
from .games import BestGames, GameRecords, GameStats
from .run_logger import RunLogger
from .trackers import CompletionTracker, ConsTracker, HandTracker, JokerTracker, PlayStats


class Trackers:
    """Everything counted per step and per finished game: the trackers, the completion table and the best won game
    of each deck. `saved`: the checkpoint resumed from, or None."""

    def __init__(self, cfg, env, run_dir, saved):
        E = env.n
        self.completion = new_completion()
        if saved:
            self.completion.load(saved["completion"])
        self.cons, self.jok, self.hands = ConsTracker(env.actions), JokerTracker(E), HandTracker(E)
        self.plays, self.games = PlayStats(), GameStats(E)
        self.best = BestGames(run_dir, as_dict(cfg), cfg.resume)
        self.endless_ante = cfg.endless_ante

    def before_step(self, o, a_np):
        self.cons.before(o, a_np)
        self.jok.observe(o)
        self.hands.observe(o)

    def after_step(self, r, info, ok):
        self.plays.add(info, ok)
        self.cons.after(info["illegal"])
        self.games.step(r, info)
        self.jok.blinds_beaten(info["blinds"])

    def game_over(self, i, won, info, combo, start_ante, records, update):
        """Env i's game of `combo` ended (start_ante: the ante it started at from the pool; None: a new run)."""
        if won and start_ante is None:
            self.completion.won(combo[1], self.jok.last[i])
            self.best.won(i, combo, info["score"][i], records, update)
        self.jok.game_over(i, won, int(info["ante"][i]))
        self.hands.game_over(i, won)
        self.games.game_over(i, info, start_ante, self.endless_ante)


def new_completion():
    return CompletionTracker(JokerTracker(1).key_index)


class Logger:
    """The per-update row (log.csv, W&B, console) and the interval tables."""

    def __init__(self, cfg, run_dir, opt, plan, tally, state):
        self.cfg, self.tr, self.combos, self.starts = cfg, tally, plan.combos, plan.starts
        self.out = RunLogger(run_dir, as_dict(cfg), opt, cfg.resume, state.update)
        self.last_time, self.last_steps, self.games_at_save = time.time(), state.steps, state.games
        c, combos = cfg, plan.combos
        if c.all_stakes and c.combo_weights:   # (the stake jokers_won1 / jokers_won100 count: the highest played)
            self.stake = max(s for (_, s) in combos.all_combos)
        else:
            self.stake = (max(int(x) for x in c.stakes.split(",")) if c.all_stakes and c.stakes
                          else c.stake_only if c.all_stakes and c.stake_only else c.stake)

    def update(self, state, roll, m):
        """Write the row of the update that just ended (roll: the collector's counts, m: the algorithm's metrics)."""
        tr, combos, comp = self.tr, self.combos, self.tr.completion
        now = time.time()
        sps = (state.steps - self.last_steps) / max(1e-9, now - self.last_time)
        self.last_time, self.last_steps = now, state.steps
        row = {"update": state.update, "steps": state.steps, "games": state.games, "sps": round(sps),
               **tr.games.row(), "illegal": roll["illegal"], **m, "best_score": tr.games.best_score,
               "unlocked": len(combos.unlocked), "passed": len(combos.passed),
               "combos_won": sum(1 for c in combos.unlocked if combos.wins.get(c)), "dead_ends": roll["dead_ends"],
               "softlocks_avoided": roll["softlocks_avoided"], "blinds_attempted": state.blinds_attempted,
               "jokers_won1": comp.coverage(self.stake, 1), "jokers_won100": comp.coverage(self.stake, 100),
               **tr.plays.row()}
        if self.cfg.start_frac_end >= 0:
            row["start_frac"] = self.starts.frac
        self.out.write(row, tr.plays.wandb() if self.out.wb else None)
        tr.plays.reset()
        if self.cfg.compile and state.update <= 2:
            print(f"update {state.update}: {SP.summary()}", flush=True)
        f = lambda k, spec: format(row[k], spec) if k in row else "nan"   # noqa: E731
        print(f"update {state.update:5d}  steps {state.steps:>12,}  games {state.games:>9,}  {sps:6.0f} sps  "
              f"return {f('return', '.3f')}  ante {f('ante', '.2f')}  win {f('win', '.2%')}  blinds/g "
              f"{f('blinds', '.2f')}  money ${f('money', '.2f')}  best hand 10^{f('best_hand', '.3f')}  "
              f"deck fixed {f('deck_bits', '.2f')} bits  "
              f"ent {m['ent']:.2f}  ent_coef {m['ent_coef']:.4f}  kl {m['kl']:.4f}"
              + (f"  starts: win {f('start_win', '.2%')} ante +{f('start_ante_gain', '.2f')}" if self.starts.on else ""),
              flush=True)

    def tables(self, state):
        """The interval tables (hands, jokers, consumables, combos, completion), written with each checkpoint."""
        tr = self.tr
        self.out.interval_tables(state.update, state.steps, state.games, state.games - self.games_at_save,
                                 tr.completion, tr.cons, tr.jok, tr.hands, self.combos, tr.best.best)
        self.games_at_save = state.games

    def finish(self, stopped):
        self.out.finish(stopped=stopped)


__all__ = ["BestGames", "GameRecords", "GameStats", "Logger", "RunLogger", "Trackers", "new_completion"]
