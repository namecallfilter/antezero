"""What a run writes besides checkpoints: log.csv / W&B rows each update, the interval tables with each checkpoint,
the console line, and the trackers they are made from."""
import time

from .. import speed as SP
from .games import BestGames, GameRecords, GameStats
from .run_logger import RunLogger
from .trackers import CompletionTracker, ConsTracker, HandTracker, JokerTracker, PlayStats


class Trackers:
    """Everything counted per step and per finished game."""

    def __init__(self, env, completion, endless_ante):
        E = env.n
        self.completion = completion
        self.cons, self.jok, self.hands = ConsTracker(env.actions), JokerTracker(E), HandTracker(E)
        self.plays, self.games = PlayStats(), GameStats(E)
        self.endless_ante = endless_ante

    def before_step(self, o, a_np):
        self.cons.before(o, a_np)
        self.jok.observe(o)
        self.hands.observe(o)

    def after_step(self, r, info, ok):
        self.plays.add(info, ok)
        self.cons.after(info["illegal"])
        self.games.step(r, info)
        self.jok.blinds_beaten(info["blinds"])

    def game_over(self, i, won, info, start_ante):
        self.jok.game_over(i, won, int(info["ante"][i]))
        self.hands.game_over(i, won)
        self.games.game_over(i, info, start_ante, self.endless_ante)


def new_completion():
    return CompletionTracker(JokerTracker(1).key_index)


class Logger:
    """The per-update row (log.csv, W&B, console) and the interval tables."""

    def __init__(self, run_dir, cfg, cfgd, opt, trackers, combos, starts, best, st):
        self.cfg, self.tr, self.combos, self.starts, self.best = cfg, trackers, combos, starts, best
        self.out = RunLogger(run_dir, cfgd, opt, cfg.resume, st["update"])
        self.t_start, self.s_start, self.games_at_save = time.time(), st["steps"], st["games"]
        c = cfg
        if c.all_stakes and c.combo_weights:   # (the stake jokers_won1 / jokers_won100 count: the highest played)
            self.stake = max(s for (_, s) in combos.all_combos)
        else:
            self.stake = (max(int(x) for x in c.stakes.split(",")) if c.all_stakes and c.stakes
                          else c.stake_only if c.all_stakes and c.stake_only else c.stake)

    def update(self, st, roll, m):
        """Write the row of the update that just ended (roll: the collector's counts, m: the algorithm's metrics)."""
        tr, combos, comp = self.tr, self.combos, self.tr.completion
        sps = (st["steps"] - self.s_start) / (time.time() - self.t_start)
        row = {"update": st["update"], "steps": st["steps"], "games": st["games"], "sps": round(sps),
               **tr.games.row(), "illegal": roll["illegal"], **m, "best_score": tr.games.best_score,
               "unlocked": len(combos.unlocked), "passed": len(combos.passed),
               "combos_won": sum(1 for c in combos.unlocked if combos.wins.get(c)), "dead_ends": roll["dead_ends"],
               "softlocks_avoided": roll["softlocks_avoided"], "blinds_attempted": st["blinds_attempted"],
               "jokers_won1": comp.coverage(self.stake, 1), "jokers_won100": comp.coverage(self.stake, 100),
               **tr.plays.row()}
        if self.cfg.start_frac_end >= 0:
            row["start_frac"] = self.starts.frac
        self.out.write(row, tr.plays.wandb() if self.out.wb else None)
        tr.plays.reset()
        if self.cfg.compile and st["update"] <= 2:
            print(f"update {st['update']}: {SP.summary()}", flush=True)
        f = lambda k, spec: format(row[k], spec) if k in row else "nan"   # noqa: E731
        print(f"update {st['update']:5d}  steps {st['steps']:>12,}  games {st['games']:>9,}  {sps:6.0f} sps  "
              f"return {f('return', '.3f')}  ante {f('ante', '.2f')}  win {f('win', '.2%')}  blinds/g "
              f"{f('blinds', '.2f')}  money ${f('money', '.2f')}  best hand 10^{f('best_hand', '.3f')}  "
              f"deck fixed {f('deck_bits', '.2f')} bits  "
              f"ent {m['ent']:.2f}  ent_coef {m['ent_coef']:.4f}  kl {m['kl']:.4f}"
              + (f"  starts: win {f('start_win', '.2%')} ante +{f('start_ante_gain', '.2f')}" if self.starts.on else ""),
              flush=True)

    def tables(self, st):
        """The interval tables (hands, jokers, consumables, combos, completion), written with each checkpoint."""
        tr = self.tr
        self.out.interval_tables(st["update"], st["steps"], st["games"], st["games"] - self.games_at_save,
                                 tr.completion, tr.cons, tr.jok, tr.hands, self.combos, self.best.best)
        self.games_at_save = st["games"]

    def finish(self, stopped):
        self.out.finish(stopped=stopped)


__all__ = ["BestGames", "GameRecords", "GameStats", "Logger", "RunLogger", "Trackers", "new_completion"]
