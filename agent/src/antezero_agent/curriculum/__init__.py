"""Which game each env plays next: its (deck, stake) combo (`Combos`), and whether it starts from a start-pool
state (`StartStates`); `Curriculum` is the two together."""
from collections import deque

import numpy as np

from ..config import combo_weight_table
from ..env import DECKS
from .start_points import load_pool


class Curriculum:
    """The combos and the start states of a run's envs. `saved`: the checkpoint resumed from, or None."""

    def __init__(self, cfg, env, update, saved):
        # (a resumed run draws its combos from a new stream, so it does not replay the first games' draws)
        self.combos = Combos(cfg, env, np.random.default_rng(cfg.seed + update if saved else cfg.seed))
        if saved:
            self.combos.load(saved["combos"])
        pool = cfg.start_pool if max(cfg.start_frac, cfg.start_frac_end) > 0 else None
        self.starts = StartStates(cfg, env, pool, cfg.seed, update)

    def start(self):
        """Pick every env's first game (before the envs' first reset)."""
        self.starts.start()
        self.combos.start()

    def after_reset(self):
        self.starts.after_reset()

    def set_update(self, update):
        self.starts.set_update(update)

    def fresh(self):
        """Which envs play a new run (not a start-pool game)."""
        return self.starts.cur < 0

    def game_over(self, i, won, ante):
        """Env i's game ended: pick its next one. Returns the ante its game started at from the pool (None: a new
        run)."""
        start_ante = self.starts.game_over(i)
        self.combos.game_over(i, won, ante, start_ante is None)
        return start_ante


class Combos:
    """Per env: the combo of the game being played (`cur`) and of the next one (`nxt`, already set in the env)."""

    def __init__(self, cfg, env, rng):
        self.cfg, self.env, self.rng = cfg, env, rng
        self.dynamic = bool(cfg.all_stakes or cfg.all_white or cfg.curriculum)
        self.all_white = list(DECKS)
        self.all_combos = [(d, s) for d in DECKS for s in range(1, 9)]
        self.p = self._cdf = None
        if cfg.combo_weights:
            table = combo_weight_table(cfg.combo_weights)
            self.all_combos = [c for c, _ in table]
            w = np.array([w for _, w in table], dtype=np.float64)
            self.p = w / w.sum()
            self._cdf = np.cumsum(self.p)
            self._cdf[-1] = 1.0
        elif cfg.stakes:
            keep = {int(x) for x in cfg.stakes.split(",")}
            self.all_combos = [c for c in self.all_combos if c[1] in keep]
        elif cfg.stake_only:
            self.all_combos = [c for c in self.all_combos if c[1] == cfg.stake_only]
        if cfg.all_stakes:
            self.unlocked = set(self.all_combos)
        elif cfg.all_white or (cfg.curriculum and cfg.all_decks):
            self.unlocked = {(d, 1) for d in self.all_white}
        else:
            self.unlocked = {(cfg.deck, cfg.stake)}
        self.passed = set()
        self.games, self.wins = {}, {}
        self.recent = {}
        E = env.n
        self.cur = [(cfg.deck, cfg.stake)] * E
        self.nxt = [(cfg.deck, cfg.stake)] * E

    def played(self):
        """The combos games are played on now, in all_combos order (deck, then stake)."""
        return [c for c in self.all_combos if c in self.unlocked]

    def state(self):
        return {"unlocked": sorted(self.unlocked), "passed": sorted(self.passed), "combo_games": list(self.games.items()),
                "combo_wins": list(self.wins.items()), "combo_recent": [(k, list(v)) for k, v in self.recent.items()]}

    def load(self, st):
        if self.cfg.curriculum:
            self.unlocked = set(map(tuple, st["unlocked"]))
        self.passed = set(map(tuple, st["passed"]))
        self.games = {tuple(k): v for k, v in st["combo_games"]}
        self.wins = {tuple(k): v for k, v in st["combo_wins"]}
        self.recent = {tuple(k): deque(map(tuple, v), maxlen=500) for k, v in st["combo_recent"]}

    def _sample(self):
        c = self.cfg
        if c.all_stakes:
            if self._cdf is not None:
                return self.all_combos[int(np.searchsorted(self._cdf, self.rng.random()))]
            return self.all_combos[self.rng.integers(len(self.all_combos))]
        if c.all_white:
            return (self.all_white[self.rng.integers(len(self.all_white))], 1)
        pool = sorted(self.unlocked)
        if not c.curriculum_uniform:
            frontier = [k for k in pool if (k not in self.passed if c.unlock_rate > 0 else not self.wins.get(k))]
            if frontier and self.rng.random() < 0.5:
                pool = frontier
        return pool[self.rng.integers(len(pool))]

    def assign(self, i):
        self.nxt[i] = d, s = self._sample()
        self.env.set_deck(i, d, s)

    def start(self):
        if self.dynamic:
            for i in range(self.env.n):
                self.assign(i)
                self.cur[i] = self.nxt[i]

    def game_over(self, i, won, ante, counted):
        c = self.cur[i]
        if counted:
            self.games[c] = self.games.get(c, 0) + 1
            q = self.recent.setdefault(c, deque(maxlen=500))
            q.append((int(won), int(ante)))
            if won:
                self.wins[c] = self.wins.get(c, 0) + 1
            cfg = self.cfg
            if cfg.unlock_rate > 0:
                w = list(q)[-cfg.unlock_window:]
                ok = len(q) >= cfg.unlock_window and sum(x for x, _ in w) >= cfg.unlock_rate * cfg.unlock_window
            else:
                ok = won
            if ok and c not in self.passed and self.dynamic:
                self.passed.add(c)
                if cfg.curriculum:
                    if not cfg.all_decks and DECKS.index(c[0]) + 1 < len(DECKS):
                        self.unlocked.add((DECKS[DECKS.index(c[0]) + 1], 1))
                    if c[1] < 8:
                        self.unlocked.add((c[0], c[1] + 1))
        if self.dynamic:
            self.cur[i] = self.nxt[i]
            self.assign(i)


class StartStates:
    """With probability start_frac (annealed by set_update when start_frac_end is set), an env's next game starts
    from a random start-pool state."""

    def __init__(self, cfg, env, pool_dir, seed, update):
        self.cfg, self.env = cfg, env
        self.on = max(cfg.start_frac, cfg.start_frac_end) > 0
        self.frac = cfg.start_frac_at(update)   # (a resumed run continues its anneal from the first games on)
        self.cur = np.full(env.n, -1)
        self.nxt = np.full(env.n, -1)
        if not self.on:
            return
        self.pool, self.points = load_pool(pool_dir, cfg.start_filter, cfg.start_ante_min, cfg.start_ante_max)
        assert self.points, f"no start points in {pool_dir} pass the filter"
        self.rng = np.random.default_rng([seed, update, 4])
        anneal = (f" -> {cfg.start_frac_end:.0%} over {cfg.start_frac_anneal_updates} updates"
                  if cfg.start_frac_end >= 0 else "")
        print(f"start pool: {cfg.start_frac:.0%}{anneal} of games start from {len(self.points)} points of {pool_dir}"
              f" ({'reseeded' if cfg.start_reseed else 'recorded seeds'})", flush=True)

    def assign(self, i):
        k = int(self.rng.integers(len(self.points))) if self.rng.random() < self.frac else -1
        self.nxt[i] = k
        self.env.set_start(i, self.pool, self.points[k]["sid"] if k >= 0 else -1, self.cfg.start_reseed)

    def set_update(self, update):
        """The share of games that start from a pool state from now on (start_frac, or its anneal)."""
        self.frac = self.cfg.start_frac_at(update)

    def start(self):
        if self.on:
            for i in range(self.env.n):
                self.assign(i)
                self.cur[i] = self.nxt[i]

    def after_reset(self):
        if self.on:
            for i in range(self.env.n):
                self.assign(i)

    def game_over(self, i):
        if not self.on:
            return None
        k = self.cur[i]
        self.cur[i] = self.nxt[i]
        self.assign(i)
        return self.points[k]["tags"]["ante"] if k >= 0 else None
