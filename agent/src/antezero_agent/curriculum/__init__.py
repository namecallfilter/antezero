"""Which game each env plays next: its (deck, stake) combo (`Combos`), and whether it starts from a start-pool
state (`StartStates`); `Curriculum` is the two together."""
from collections import deque

import numpy as np

from ..config import combo_weight_table
from ..env import DECKS
from .loss_replay import LossReplayQueue
from .start_points import load_pool


class Curriculum:
    """The combos and the start states of a run's envs. `saved`: the checkpoint resumed from, or None."""

    def __init__(self, cfg, env, update, saved):
        # anneal: each game's draws of its environment (source / target) and reward, read by combos and starts
        self.anneal = AnnealPlan(cfg, env.n, update) if getattr(cfg, "anneal", False) else None
        # (a resumed run draws its combos from a new stream, so it does not replay the first games' draws)
        self.combos = Combos(cfg, env, np.random.default_rng(cfg.seed + update if saved else cfg.seed), self.anneal)
        if saved:
            self.combos.load(saved["combos"])
        pool = cfg.start_pool if max(cfg.start_frac, cfg.start_frac_end) > 0 else None
        self.starts = StartStates(cfg, env, pool, cfg.seed, update, self.anneal)
        self.loss_replay = (LossReplayQueue(cfg, env, update, saved)
                            if getattr(cfg, "loss_replay_frac", 0.0) > 0 else None)

    def start(self):
        """Pick every env's first game (before the envs' first reset)."""
        if self.anneal:
            self.anneal.start()
        self.starts.start()
        self.combos.start()
        if self.loss_replay:
            self.loss_replay.start()

    def after_reset(self):
        if self.anneal:
            self.anneal.after_reset()
        self.starts.after_reset()
        if self.anneal:   # (each env's second game follows its own draw too)
            self.combos.after_reset()
        if self.loss_replay:
            self.loss_replay.after_reset(self.combos, self.starts, self.anneal)

    def set_update(self, update):
        self.starts.set_update(update)
        if self.anneal:
            self.anneal.set_update(update)
        if self.loss_replay:
            self.loss_replay.set_update(update)

    def init_seeds(self):
        return self.loss_replay.cur_seeds if self.loss_replay else None

    def next_reset_seeds(self, sl=slice(None)):
        return self.loss_replay.nxt_seeds[sl].copy() if self.loss_replay else None

    def eval_combos(self):
        """The combos the greedy evaluation plays: the target's with anneal, else the played ones."""
        return self.combos.tgt_combos if self.anneal else self.combos.played()

    def fresh(self):
        """Which envs play a new run (not a start-pool game)."""
        return self.starts.cur < 0

    def game_over(self, i, won, ante, challenge=False, vanilla=False):
        """Env i's game ended: pick its next one. Returns the ante its game started at from the pool (None: a new
        run). challenge: the game was a challenge run (config challenge), on the challenge's deck in place of its
        combo's, so its combo does not count it. vanilla: no target joker and no shop tilt (env.is_vanilla)."""
        combo = self.combos.cur[i]
        if self.anneal:
            self.anneal.game_over(i, combo, self.starts.cur[i] < 0, won, ante)
        start_ante = self.starts.game_over(i)
        was_replay = self.loss_replay is not None and bool(self.loss_replay.cur_replay[i])
        self.combos.game_over(i, won, ante, start_ante is None and not was_replay and not challenge, vanilla)
        if self.loss_replay:
            self.loss_replay.game_over(i, combo, start_ante is None, won, ante,
                                       self.combos, self.starts, self.anneal)
        return start_ante


class AnnealPlan:
    """anneal (config): per env, the draws of the game being played (`*_cur`) and of the next one (`*_nxt`, already
    applied to the env by Combos / StartStates):
    - `tgt`: the game plays the target's environment (start pool and fresh combos), probability alpha;
    - `win`: it pays the 0/1 win (anneal_adv per_game only), probability alpha;
    - `stop`: with a source in Endless Mode, the trainer ends the game once its ante passes `stop` (8: at the win,
      8 + K: after K endless antes; 0: never, the env's own end). anneal_endless prob: 8 with probability alpha (the
      game continues into Endless with probability 1 - alpha); cap: 8 + round((1 - alpha) anneal_endless_cap_max);
      off: 8 only once alpha is 1. A per_game 0/1 game always stops at the win.
    The draws are independent, so neither the deck nor the stake tells the policy which reward a game pays. Also the
    counts of the finished games' draws, decks and stakes since the last `flush`."""

    def __init__(self, cfg, E, update):
        self.cfg = cfg
        self.rng = np.random.default_rng([cfg.seed, update, 11])
        self.alpha = cfg.alpha_at(update)
        self.per_game = cfg.anneal_adv == "per_game"
        self.endless = cfg.endless_ante > 8
        self.mode = cfg.anneal_endless_mode()
        z = lambda dt=bool: np.zeros(E, dt)   # noqa: E731
        self.tgt_cur, self.tgt_nxt, self.win_cur, self.win_nxt = (z() for _ in range(4))
        self.stop_cur, self.stop_nxt = z(np.int32), z(np.int32)
        self._reset_counts()

    def _reset_counts(self):
        self.n = {"games": 0, "tgt_env": 0, "win_reward": 0, "endless_on": 0, "fresh": 0, "won": 0,
                  "endless_antes": 0}
        self.stakes = np.zeros(9, np.int64)
        self.decks = {}

    def set_update(self, update):
        self.alpha = self.cfg.alpha_at(update)

    def stop_ante(self, win):
        """The `stop` of a new game (win: it pays the 0/1 win under per_game); consumes one draw in prob mode."""
        if not self.endless:
            return 0   # (the env itself ends every game at the win)
        a = self.alpha
        if self.mode == "prob":
            cont = self.rng.random() < 1.0 - a
            return 8 if win or not cont else 0
        if win:
            return 8
        if self.mode == "cap":
            k = int(round((1.0 - a) * self.cfg.anneal_endless_cap_max))
            return 8 + k if 8 + k < self.cfg.endless_ante else 0
        return 8 if a >= 1.0 else 0   # off

    def draw(self, i):
        a = self.alpha
        self.tgt_nxt[i] = self.rng.random() < a
        if self.per_game:
            self.win_nxt[i] = self.rng.random() < a
        self.stop_nxt[i] = self.stop_ante(bool(self.win_nxt[i]))

    def _shift(self, i):
        self.tgt_cur[i], self.win_cur[i], self.stop_cur[i] = self.tgt_nxt[i], self.win_nxt[i], self.stop_nxt[i]

    def start(self):
        for i in range(len(self.tgt_nxt)):
            self.draw(i)
            self._shift(i)

    def after_reset(self):
        for i in range(len(self.tgt_nxt)):
            self.draw(i)

    def game_over(self, i, combo, fresh, won=False, ante=0):
        """Env i's game (combo: its fresh-run combo; fresh: not a pool start; won / ante: its end) ended: count it,
        then move on."""
        n = self.n
        n["games"] += 1
        n["tgt_env"] += int(self.tgt_cur[i])
        n["win_reward"] += int(self.win_cur[i])
        n["endless_on"] += int(self.endless and self.stop_cur[i] != 8)
        if won:
            n["won"] += 1
            n["endless_antes"] += max(0, int(ante) - 9)
        if fresh:
            n["fresh"] += 1
            self.stakes[combo[1]] += 1
            self.decks[combo[0]] = self.decks.get(combo[0], 0) + 1
        self._shift(i)
        self.draw(i)

    def flush(self):
        """(row metrics, W&B-only metrics) of the games finished since the last call. anneal_endless_rate: the share
        of games that may play on past the win; anneal_endless_antes: the endless antes cleared per won game."""
        n, nan = self.n, float("nan")
        g, f = n["games"], n["fresh"]
        row = {"alpha": self.alpha, "anneal_tgt_env_share": n["tgt_env"] / g if g else nan,
               "anneal_win_reward_share": (n["win_reward"] / g if g else nan) if self.per_game else self.alpha,
               "anneal_endless_rate": n["endless_on"] / g if g else nan,
               "anneal_endless_antes": n["endless_antes"] / n["won"] if n["won"] else nan}
        row.update({f"anneal_stake{s}_share": self.stakes[s] / f if f else nan for s in range(1, 9)})
        wb = {f"anneal_deck/{d}": c / f for d, c in self.decks.items()} if f else {}
        self._reset_counts()
        return row, wb


class Combos:
    """Per env: the combo of the game being played (`cur`) and of the next one (`nxt`, already set in the env)."""

    def __init__(self, cfg, env, rng, anneal=None):
        self.cfg, self.env, self.rng, self.anneal = cfg, env, rng, anneal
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
        self.recent_vanilla = {}   # the same, vanilla games only (env.is_vanilla): win_unweighted
        E = env.n
        self.cur = [(cfg.deck, cfg.stake)] * E
        self.nxt = [(cfg.deck, cfg.stake)] * E
        self.tgt_combos, self._tgt_cdf = [], None
        if anneal is not None:   # the target's fresh-game combos
            if cfg.tgt_combo_weights:
                table = combo_weight_table(cfg.tgt_combo_weights)
                self.tgt_combos = [c for c, _ in table]
                w = np.array([w for _, w in table], dtype=np.float64)
                self._tgt_cdf = np.cumsum(w / w.sum())
                self._tgt_cdf[-1] = 1.0
            else:
                keep = {int(x) for x in cfg.tgt_stakes.split(",")}
                self.tgt_combos = [(d, s) for d in DECKS for s in range(1, 9) if s in keep]
            self.unlocked |= set(self.tgt_combos)

    def played(self):
        """The combos games are played on now, in all_combos order (deck, then stake)."""
        return [c for c in self.all_combos if c in self.unlocked]

    def state(self):
        return {"unlocked": sorted(self.unlocked), "passed": sorted(self.passed), "combo_games": list(self.games.items()),
                "combo_wins": list(self.wins.items()), "combo_recent": [(k, list(v)) for k, v in self.recent.items()],
                "combo_recent_vanilla": [(k, list(v)) for k, v in self.recent_vanilla.items()]}

    def load(self, st):
        if self.cfg.curriculum:
            self.unlocked = set(map(tuple, st["unlocked"]))
        self.passed = set(map(tuple, st["passed"]))
        self.games = {tuple(k): v for k, v in st["combo_games"]}
        self.wins = {tuple(k): v for k, v in st["combo_wins"]}
        self.recent = {tuple(k): deque(map(tuple, v), maxlen=500) for k, v in st["combo_recent"]}
        self.recent_vanilla = {tuple(k): deque(map(tuple, v), maxlen=500)
                               for k, v in st.get("combo_recent_vanilla", [])}   # (older checkpoints: none)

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

    def _sample_tgt(self):
        if self._tgt_cdf is not None:
            return self.tgt_combos[int(np.searchsorted(self._tgt_cdf, self.rng.random()))]
        return self.tgt_combos[self.rng.integers(len(self.tgt_combos))]

    def assign(self, i):
        tgt = self.anneal is not None and self.anneal.tgt_nxt[i]
        self.nxt[i] = d, s = self._sample_tgt() if tgt else self._sample()
        self.env.set_deck(i, d, s)

    def after_reset(self):
        """anneal: every env's next game drawn again (its draws were renewed after the first reset)."""
        for i in range(self.env.n):
            self.assign(i)

    def start(self):
        if self.dynamic:
            for i in range(self.env.n):
                self.assign(i)
                self.cur[i] = self.nxt[i]

    def game_over(self, i, won, ante, counted, vanilla=False):
        c = self.cur[i]
        if counted and vanilla:   # (metric only: nothing below reads recent_vanilla)
            self.recent_vanilla.setdefault(c, deque(maxlen=500)).append((int(won), int(ante)))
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

    def __init__(self, cfg, env, pool_dir, seed, update, anneal=None):
        self.cfg, self.env, self.anneal = cfg, env, anneal
        src_on = max(cfg.start_frac, cfg.start_frac_end) > 0
        tgt_on = anneal is not None and max(cfg.tgt_start_frac, cfg.tgt_start_frac_end) > 0
        self.on = src_on or tgt_on
        self.frac = cfg.start_frac_at(update)   # (a resumed run continues its anneal from the first games on)
        self.tgt_frac = cfg.tgt_start_frac_at(update)
        self.cur = np.full(env.n, -1)
        self.nxt = np.full(env.n, -1)
        self.cur_tgt = np.zeros(env.n, bool)   # anneal: the game's start is from the target's pool
        self.nxt_tgt = np.zeros(env.n, bool)
        if not self.on:
            return
        self.pool, self.points = None, []
        self.tgt_pool, self.tgt_points = None, []
        if tgt_on:
            self.tgt_pool, self.tgt_points = load_pool(cfg.tgt_start_pool, cfg.start_filter if cfg.tgt_start_filter == "inherit"
                                                         else cfg.tgt_start_filter, cfg.start_ante_min,
                                                       cfg.start_ante_max)
            assert self.tgt_points, f"no start points in {cfg.tgt_start_pool} pass the filter"
        self.rng = np.random.default_rng([seed, update, 4])
        if not src_on:
            return
        self.pool, self.points = load_pool(pool_dir, cfg.start_filter, cfg.start_ante_min, cfg.start_ante_max)
        assert self.points, f"no start points in {pool_dir} pass the filter"
        anneal = (f" -> {cfg.start_frac_end:.0%} over {cfg.start_frac_anneal_updates} updates"
                  if cfg.start_frac_end >= 0 else "")
        print(f"start pool: {cfg.start_frac:.0%}{anneal} of games start from {len(self.points)} points of {pool_dir}"
              f" ({'reseeded' if cfg.start_reseed else 'recorded seeds'})", flush=True)

    def assign(self, i):
        if self.anneal is not None:
            return self._assign_anneal(i)
        k = int(self.rng.integers(len(self.points))) if self.rng.random() < self.frac else -1
        self.nxt[i] = k
        self.env.set_start(i, self.pool, self.points[k]["sid"] if k >= 0 else -1, self.cfg.start_reseed)

    def _assign_anneal(self, i):
        tgt = bool(self.anneal.tgt_nxt[i])
        pool, points, frac = ((self.tgt_pool, self.tgt_points, self.tgt_frac) if tgt
                              else (self.pool, self.points, self.frac))
        k = int(self.rng.integers(len(points))) if points and self.rng.random() < frac else -1
        self.nxt[i], self.nxt_tgt[i] = k, tgt
        self.env.set_start(i, pool, points[k]["sid"] if k >= 0 else -1, self.cfg.start_reseed)

    def set_update(self, update):
        """The share of games that start from a pool state from now on (start_frac / tgt_start_frac, or their anneals)."""
        self.frac = self.cfg.start_frac_at(update)
        self.tgt_frac = self.cfg.tgt_start_frac_at(update)

    def start(self):
        if self.on:
            for i in range(self.env.n):
                self.assign(i)
                self.cur[i], self.cur_tgt[i] = self.nxt[i], self.nxt_tgt[i]

    def after_reset(self):
        if self.on:
            for i in range(self.env.n):
                self.assign(i)

    def game_over(self, i):
        if not self.on:
            return None
        k, tgt = self.cur[i], self.cur_tgt[i]
        self.cur[i], self.cur_tgt[i] = self.nxt[i], self.nxt_tgt[i]
        self.assign(i)
        return (self.tgt_points if tgt else self.points)[k]["tags"]["ante"] if k >= 0 else None
