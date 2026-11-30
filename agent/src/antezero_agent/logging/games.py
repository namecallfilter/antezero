"""Per-game bookkeeping: the totals of the games in progress, their actions (to replay one), and the best won game
of each deck (best/<deck>.bal)."""
import json
from collections import deque

import numpy as np

from ..env import BalatroEnv, env_kwargs


DECK_METRICS = ("deck_rank_ent", "deck_suit_ent", "deck_idol_ent", "deck_unreachable", "deck_cards")
FRESH_KEYS = ("return", "ante", "win", "blinds", "game_steps", "win_log10", "win_endless", "money", "best_hand",
              "deck_bits", *DECK_METRICS)
START_KEYS = ("win", "blinds", "ante", "ante_gain", "return", "deck_bits", *DECK_METRICS)


def _mean(vals):
    """The mean of the values that are not NaN (NaN if none)."""
    v = np.asarray(vals, dtype=float)
    v = v[~np.isnan(v)]
    return float(v.mean()) if v.size else float("nan")


class GameStats:
    """Per-env totals of the game in progress, and the last 2000 finished games of each kind: new runs (`recent`) and
    start-pool games (`recent_starts`, logged as start_*). start_share is the pool's share of the last 2000 finished
    games; start_* is NaN once none of them started from the pool (the pool share annealed to 0).

    Deck fixing, per game: deck_bits, the bits of card entropy the deck fell below its starting deck (reward_deckfix
    pays for them), and the deck's rank / suit / card ("idol") entropy, unreachable cards and size (deck_cards) at
    the game's last round start (NaN for a game that reached none)."""

    def __init__(self, E):
        self.ret, self.blinds, self.money, self.best, self.deck_bits = (np.zeros(E) for _ in range(5))
        self.deck = np.full((E, len(DECK_METRICS)), np.nan)
        self.recent, self.recent_starts, self.from_pool = (deque(maxlen=2000) for _ in range(3))
        self.best_score = 0.0

    def step(self, r, info):
        self.ret += r
        self.blinds += info["blinds"]
        self.money += info["earned"]
        np.maximum(self.best, info["hand_score"], out=self.best)
        self.deck_bits += info["deck_drop"]
        rs = np.flatnonzero(info["round_start"])
        if rs.size:
            self.deck[rs] = info["deck_metrics"][rs]

    def game_over(self, i, info, start_ante, endless_ante):
        won, ante, score = bool(info["won"][i]), int(info["ante"][i]), float(info["score"][i])
        self.from_pool.append(start_ante is not None)
        if start_ante is not None:
            self.recent_starts.append({"win": won, "blinds": self.blinds[i], "ante": ante,
                                       "ante_gain": ante - start_ante, "return": self.ret[i],
                                       "deck_bits": self.deck_bits[i], **self._deck(i)})
        else:
            self.recent.append({"return": self.ret[i], "ante": ante, "win": won, "blinds": self.blinds[i],
                                "game_steps": info["steps"][i], "win_log10": np.log10(max(1.0, score)) if won else np.nan,
                                "win_endless": won and endless_ante > 8 and ante > endless_ante,
                                "money": self.money[i], "best_hand": np.log10(max(1.0, self.best[i])),
                                "deck_bits": self.deck_bits[i], **self._deck(i)})
            if won:
                self.best_score = max(self.best_score, score)
        self.ret[i] = self.blinds[i] = self.money[i] = self.best[i] = self.deck_bits[i] = 0
        self.deck[i] = np.nan

    def _deck(self, i):
        return {k: float(v) for k, v in zip(DECK_METRICS, self.deck[i])}

    def row(self):
        """Every key on every row (NaN without games): log.csv takes its columns from the first row."""
        out = {k: _mean([g[k] for g in self.recent]) for k in FRESH_KEYS}
        out["start_share"] = _mean(self.from_pool)
        starts = self.recent_starts if any(self.from_pool) else ()
        out.update({"start_" + k: _mean([g[k] for g in starts]) for k in START_KEYS})
        return out


class GameRecords:
    """The seed and the actions (with card picks) of each env's game in progress."""

    def __init__(self, env, max_steps):
        E = env.n
        self.seed = np.arange(env.next_seed - E, env.next_seed, dtype=np.uint64)
        self.acts = np.zeros((E, max_steps + 16), np.int16)
        self.picks = np.full((E, max_steps + 16, 5), -1, np.int8)
        self.len = np.zeros(E, np.int64)
        self._rows = np.arange(E)

    def step(self, a_np, pk_np):
        k = np.minimum(self.len, self.acts.shape[1] - 1)
        self.acts[self._rows, k], self.picks[self._rows, k] = a_np, pk_np
        self.len += 1

    def game_over(self, i, next_seed):
        self.seed[i], self.len[i] = next_seed, 0

    def game(self, i):
        """Env i's game so far: {"seed", "acts", "picks"} (for the non-finite observation dumps)."""
        n = self.len[i]
        return {"seed": int(self.seed[i]), "acts": self.acts[i, :n].tolist(), "picks": self.picks[i, :n].tolist()}


class BestGames:
    """The best won game of each deck (highest stake, then score), replayed and written as best/<deck>.bal."""

    def __init__(self, run_dir, cfgd, resume):
        self.run, self.cfgd = run_dir, cfgd
        self.best = json.load(open(run_dir / "best.json")) if resume and (run_dir / "best.json").exists() else {}
        (run_dir / "best").mkdir(exist_ok=True)

    def won(self, i, combo, score, records, update):
        """Env i won a new run of `combo` (deck, stake) with this score: keep it if it beats the deck's best."""
        prev = self.best.get(combo[0])
        if prev is None or (combo[1], float(score)) > (prev["stake"], prev["score"]):
            self._save(i, combo, score, records, update)

    def _save(self, i, c, score, rec, update):
        d, s = c
        e = BalatroEnv(deck=d, stake=s, record=True, **env_kwargs(self.cfgd))
        e.reset(seed=int(rec.seed[i]))
        for a_, pk in zip(rec.acts[i, :rec.len[i]], rec.picks[i, :rec.len[i]]):
            *_, inf = e.step((int(a_), [int(q) for q in pk if q >= 0]))
        if inf.get("won"):
            (self.run / "best" / f"{d}.bal").write_text(e.script())
            self.best[d] = {"stake": int(s), "score": float(score), "seed": int(rec.seed[i]), "update": update}
            json.dump(self.best, open(self.run / "best.json", "w"), indent=1)
        e.close()
