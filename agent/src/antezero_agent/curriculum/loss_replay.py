"""Loss-replay seed queue: allocate a target share of fresh games to seeds the agent previously lost on, requeue
repeated losses (FIFO), and track attempts-to-solve + the hardest unsolved seeds."""
from collections import deque
import csv
import json

import numpy as np


class LossReplayQueue:
    """FIFO queue of lost fresh seeds with per-env cur/nxt staging, solve tracking, and hardest-seed leaderboard."""

    def __init__(self, cfg, env, update, saved=None):
        self.cfg, self.env = cfg, env
        self.stake = int(cfg.loss_replay_stake)
        self.cap = max(1, int(cfg.loss_replay_cap))
        self.target_qlen = max(0, int(cfg.loss_replay_target_qlen))
        self.max_attempts = int(cfg.loss_replay_max_attempts)
        self.rng = np.random.default_rng([cfg.seed, update, 37])
        self.update = int(update)
        self.frac = self.frac_at(update)
        self.queue = deque()   # (seed_u64, deck_str, stake_int, attempts_int, first_lost_u, best_ante)
        self.hardest = {}      # (seed_u64, deck_str, stake_int) -> [attempts, first_lost_u, last_u, best_ante]
        self.solved_buf = []   # (seed_u64, deck_str, stake_int, attempts_total, first_lost_u, solved_u)
        self.retired_buf = []  # (seed_u64, deck_str, stake_int, attempts_total, first_lost_u, retired_u, best_ante)
        self.next_seed = int(env.next_seed)

        E = env.n
        self.cur_seeds = np.zeros(E, dtype=np.uint64)
        self.nxt_seeds = np.zeros(E, dtype=np.uint64)
        self.cur_replay = np.zeros(E, dtype=bool)
        self.nxt_replay = np.zeros(E, dtype=bool)
        self.cur_att = np.zeros(E, dtype=np.int32)
        self.nxt_att = np.zeros(E, dtype=np.int32)
        self.cur_first_u = np.zeros(E, dtype=np.int32)
        self.nxt_first_u = np.zeros(E, dtype=np.int32)
        self.cur_best_ante = np.zeros(E, dtype=np.int32)
        self.nxt_best_ante = np.zeros(E, dtype=np.int32)

        if saved and "loss_replay" in saved and saved["loss_replay"]:
            self.load(saved["loss_replay"])
        self._reset_counts()

    def frac_at(self, update):
        """Target share of fresh target games drawn from the lost-seed queue at `update`."""
        c = self.cfg
        if c.loss_replay_frac <= 0 or update < c.loss_replay_start:
            return 0.0
        if c.loss_replay_anneal <= 0:
            return float(c.loss_replay_frac)
        t = min(1.0, max(0.0, (update - c.loss_replay_start) / c.loss_replay_anneal))
        return float(c.loss_replay_frac) * t

    def set_update(self, update):
        self.update = int(update)
        self.frac = self.frac_at(update)

    def _reset_counts(self):
        self.c = {
            "fresh_n": 0, "fresh_w": 0,
            "replay_n": 0, "replay_w": 0,
            "solved_n": 0, "solved_att": 0, "solved_wait": 0,
        }

    def _alloc_fresh(self):
        s = self.next_seed
        self.next_seed += 1
        self.env.next_seed = self.next_seed
        return s

    def start(self):
        """Assign fresh seeds for every env's initial reset."""
        for i in range(self.env.n):
            self.cur_seeds[i] = self._alloc_fresh()
            self.cur_replay[i] = False
            self.cur_att[i] = 0
            self.cur_first_u[i] = 0
            self.cur_best_ante[i] = 0

    def assign(self, i, combos, starts, anneal):
        """Stage env i's next seed (and override combo/deck when replaying a lost seed)."""
        fresh_nxt = starts.nxt[i] < 0
        tgt_nxt = anneal is None or bool(anneal.tgt_nxt[i])
        q_ready = len(self.queue) >= self.target_qlen if self.target_qlen > 0 else bool(self.queue)
        if fresh_nxt and tgt_nxt and q_ready and self.frac > 0.0 and self.rng.random() < self.frac:
            seed, deck, stake, att, first_u, best_a = self.queue.popleft()
            combos.nxt[i] = (deck, stake)
            self.env.set_deck(i, deck, stake)
            self.nxt_seeds[i] = seed
            self.nxt_replay[i] = True
            self.nxt_att[i] = att
            self.nxt_first_u[i] = first_u
            self.nxt_best_ante[i] = best_a
        else:
            self.nxt_seeds[i] = self._alloc_fresh()
            self.nxt_replay[i] = False
            self.nxt_att[i] = 0
            self.nxt_first_u[i] = 0
            self.nxt_best_ante[i] = 0

    def after_reset(self, combos, starts, anneal):
        for i in range(self.env.n):
            self.assign(i, combos, starts, anneal)

    def _prune_hardest(self):
        if len(self.hardest) <= 2000:
            return
        top = sorted(self.hardest.items(), key=lambda kv: (-kv[1][0], kv[1][3], kv[1][1]))[:1000]
        self.hardest = dict(top)

    def game_over(self, i, combo, was_fresh, won, ante, combos, starts, anneal):
        """Record the finished game on env i, enqueue/requeue if lost, shift cur <- nxt, and stage next."""
        if was_fresh and combo[1] == self.stake:
            seed = int(self.cur_seeds[i])
            deck, stake = combo
            is_rep = bool(self.cur_replay[i])
            if is_rep:
                self.c["replay_n"] += 1
                self.c["replay_w"] += int(won)
            else:
                self.c["fresh_n"] += 1
                self.c["fresh_w"] += int(won)

            key = (seed, deck, stake)
            if won:
                if is_rep:
                    att_total = int(self.cur_att[i]) + 1
                    first_u = int(self.cur_first_u[i])
                    self.c["solved_n"] += 1
                    self.c["solved_att"] += att_total
                    self.c["solved_wait"] += max(0, self.update - first_u)
                    self.hardest.pop(key, None)
                    self.solved_buf.append((seed, deck, stake, att_total, first_u, self.update))
            elif self.update >= self.cfg.loss_replay_start:
                att = int(self.cur_att[i]) + 1
                first_u = int(self.cur_first_u[i]) if is_rep else self.update
                best_a = max(int(self.cur_best_ante[i]), int(ante))
                if att >= 2:
                    self.hardest[key] = [att, first_u, self.update, best_a]
                    if len(self.hardest) > 2000:
                        self._prune_hardest()
                if self.max_attempts == 0 or att < self.max_attempts:
                    if len(self.queue) >= self.cap:
                        self.queue.popleft()
                    self.queue.append((seed, deck, stake, att, first_u, best_a))
                else:
                    self.retired_buf.append((seed, deck, stake, att, first_u, self.update, best_a))

        self.cur_seeds[i] = self.nxt_seeds[i]
        self.cur_replay[i] = self.nxt_replay[i]
        self.cur_att[i] = self.nxt_att[i]
        self.cur_first_u[i] = self.nxt_first_u[i]
        self.cur_best_ante[i] = self.nxt_best_ante[i]
        self.assign(i, combos, starts, anneal)

    def flush(self):
        """Per-update metrics for log.csv / W&B."""
        c, nan = self.c, float("nan")
        fn, rn, sn = c["fresh_n"], c["replay_n"], c["solved_n"]
        tot = fn + rn
        max_att = max((v[0] for v in self.hardest.values()), default=0)
        row = {
            "lrq_frac": self.frac,
            "lrq_share": rn / tot if tot else nan,
            "lrq_qlen": len(self.queue),
            "lrq_fresh_win": c["fresh_w"] / fn if fn else nan,
            "lrq_replay_win": c["replay_w"] / rn if rn else nan,
            "lrq_solved": sn,
            "lrq_solve_attempts": c["solved_att"] / sn if sn else nan,
            "lrq_solve_wait_u": c["solved_wait"] / sn if sn else nan,
            "lrq_max_attempts": max_att,
        }
        self._reset_counts()
        return row

    def write_tables(self, run_dir):
        """Flush solved-seed rows to loss_replay_solved.csv and write top-200 hardest unsolved seeds."""
        if self.solved_buf:
            p = run_dir / "loss_replay_solved.csv"
            new = not p.exists() or p.stat().st_size == 0
            with open(p, "a", newline="") as f:
                w = csv.writer(f)
                if new:
                    w.writerow(["seed", "deck", "stake", "attempts", "first_lost_update", "solved_update"])
                w.writerows(self.solved_buf)
            self.solved_buf.clear()

        if self.retired_buf:
            p = run_dir / "loss_replay_retired.csv"
            new = not p.exists() or p.stat().st_size == 0
            with open(p, "a", newline="") as f:
                w = csv.writer(f)
                if new:
                    w.writerow(["seed", "deck", "stake", "attempts", "first_lost_update", "retired_update", "best_ante"])
                w.writerows(self.retired_buf)
            self.retired_buf.clear()

        if self.hardest:
            top = sorted(self.hardest.items(), key=lambda kv: (-kv[1][0], kv[1][3], kv[1][1]))[:200]
            data = [
                {
                    "seed": int(seed), "deck": deck, "stake": int(stake),
                    "attempts": int(att), "first_lost_update": int(fu),
                    "last_update": int(lu), "best_ante": int(ba),
                }
                for (seed, deck, stake), (att, fu, lu, ba) in top
            ]
            tmp = run_dir / "hardest_seeds.tmp"
            tmp.write_text(json.dumps(data, indent=2) + "\n")
            tmp.replace(run_dir / "hardest_seeds.json")

    def state(self):
        return {
            "next_seed": int(self.next_seed),
            "queue": list(self.queue),
            "hardest": [[int(k[0]), k[1], int(k[2]), v[0], v[1], v[2], v[3]] for k, v in self.hardest.items()],
        }

    def load(self, st):
        self.next_seed = int(st.get("next_seed", self.next_seed))
        self.env.next_seed = self.next_seed
        self.queue = deque(
            (int(s), str(d), int(st_), int(a), int(fu), int(ba))
            for (s, d, st_, a, fu, ba) in st.get("queue", [])
        )
        self.hardest = {
            (int(s), str(d), int(st_)): [int(a), int(fu), int(lu), int(ba)]
            for (s, d, st_, a, fu, lu, ba) in st.get("hardest", [])
        }
