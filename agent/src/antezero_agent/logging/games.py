"""Per-game bookkeeping: the totals of the games in progress, their actions (to replay one), and the best won game
of each deck (best/<deck>.bal)."""
import json
import math
from collections import deque

import numpy as np

from ..env import BalatroEnv, env_kwargs, gauntlet_kwargs, target_kwargs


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
    """Per-env totals of the game in progress, the last 2000 new runs (`recent`), and the last 2000 finished games of
    either kind (`last`: a start-pool game's totals, None for a new run). start_share is the pool's share of `last`
    and start_* averages its pool games (NaN when it holds none, as after the pool share anneals to 0).

    Deck fixing, per game: deck_bits, the bits of card entropy the deck fell below its starting deck (reward_deckfix
    pays for them), and the deck's rank / suit / card ("idol") entropy, unreachable cards and size (deck_cards) at
    the game's last round start (NaN for a game that reached none)."""

    def __init__(self, E, gold=False, challenge=False, deck_shaping=False, win_hand=False):
        """gold (anneal): also the last 2000 new runs at Gold stake (gold_win, gold_ante with the ante capped at 9,
        the ante-8 win, so Endless games compare with games that end at the win). challenge (config challenge): the
        challenge runs are kept apart, in their own last 2000 (challenge_win, challenge_ante, and challenge_share,
        their share of the last 2000 new runs); the other columns count the normal games only. deck_shaping
        (reward_deck_beta): the last 2000 finished games' (new runs and pool games) deck potential Phi^ at the start
        (deck_phi0) and at the last round start (deck_phi_final), and the win-kept shaping each paid in all, split by
        outcome: deck_phi_final_{win,loss}, deck_phi_gain_{win,loss} (Phi^_final - Phi^_0), deck_shaping_{win,loss}
        (a loss pays -beta * Phi^_0 in all, a win beta * the gain)."""
        self.gold = deque(maxlen=2000) if gold else None
        self.challenge = deque(maxlen=2000) if challenge else None
        self.fresh_kind = deque(maxlen=2000)   # (challenge) each new run: a challenge run or not
        self.ret, self.blinds, self.money, self.best, self.deck_bits = (np.zeros(E) for _ in range(5))
        self.deck = np.full((E, len(DECK_METRICS)), np.nan)
        self.recent, self.last = deque(maxlen=2000), deque(maxlen=2000)
        self.targeted, self.untargeted = deque(maxlen=2000), deque(maxlen=2000)
        self.best_score = 0.0
        self.shaping = deque(maxlen=2000) if deck_shaping else None   # (won, Phi^_0, Phi^_final, shaping paid)
        self.deck_paid = np.zeros(E)
        self.win_hand_hits = deque(maxlen=2000) if win_hand else None   # bool: won game earned win_hand_bonus
        self.win_hand_got = np.zeros(E, bool)

    def step(self, r, info, sl=slice(None)):
        self.ret[sl] += r
        self.blinds[sl] += info["blinds"]
        self.money[sl] += info["earned"]
        np.maximum(self.best[sl], info["hand_score"], out=self.best[sl])
        self.deck_bits[sl] += info["deck_drop"]
        if self.shaping is not None:
            self.deck_paid[sl] += info["deck_shaping"]
        if self.win_hand_hits is not None:
            hit = info["win_hand_hit"].astype(bool) if "win_hand_hit" in info else (info["win_hand_bonus"] > 0)
            self.win_hand_got[sl] |= hit
        rs = np.flatnonzero(info["round_start"])
        if rs.size:
            deck = self.deck[sl]
            deck[rs] = info["deck_metrics"][rs]

    def game_over(self, i, info, start_ante, endless_ante, info_i=None, stake=None):
        j = i if info_i is None else info_i
        won, ante, score = bool(info["won"][j]), int(info["ante"][j]), float(info["score"][j])
        if self.shaping is not None:
            self.shaping.append((won, float(info["deck_phi0"][j]), float(info["deck_phi"][j]), self.deck_paid[i]))
            self.deck_paid[i] = 0.0
        if self.win_hand_hits is not None:
            if won:
                self.win_hand_hits.append(bool(self.win_hand_got[i]))
            self.win_hand_got[i] = False
        if self.challenge is not None and start_ante is None:
            ch = "challenge" in info and bool(info["challenge"][j])
            self.fresh_kind.append(ch)
            if ch:
                self.challenge.append({"win": won, "ante": ante, "return": self.ret[i]})
                self.ret[i] = self.blinds[i] = self.money[i] = self.best[i] = self.deck_bits[i] = 0
                self.deck[i] = np.nan
                return
        if self.gold is not None and start_ante is None and stake == 8:
            self.gold.append({"win": won, "ante": min(ante, 9)})
        if start_ante is not None:
            self.last.append({"win": won, "blinds": self.blinds[i], "ante": ante, "ante_gain": ante - start_ante,
                              "return": self.ret[i], "deck_bits": self.deck_bits[i], **self._deck(i)})
        else:
            self.last.append(None)
            self.recent.append({"return": self.ret[i], "ante": ante, "win": won, "blinds": self.blinds[i],
                                "game_steps": info["steps"][j], "win_log10": np.log10(max(1.0, score)) if won else np.nan,
                                "win_endless": won and endless_ante > 8 and ante > endless_ante,
                                "money": self.money[i], "best_hand": np.log10(max(1.0, self.best[i])),
                                "deck_bits": self.deck_bits[i], **self._deck(i)})
            if won:
                self.best_score = max(self.best_score, score)
            t_idx = int(info["target"][j]) if "target" in info else -1
            if t_idx >= 0:
                self.targeted.append({
                    "win": won,
                    "ante": ante,
                    "taken": bool(info["target_taken"][j]),
                    "sold": bool(info["target_sold"][j]),
                    "held": bool(info["target_held"][j]),
                    "trigger_antes": (float(info["target_trigger_antes"][j]) if "target_trigger_antes" in info
                                      else float("nan")),
                    "reset_antes": (float(info["target_reset_antes"][j]) if "target_reset_antes" in info
                                    else float("nan")),
                })
            else:
                self.untargeted.append({"win": won, "ante": ante})
        self.ret[i] = self.blinds[i] = self.money[i] = self.best[i] = self.deck_bits[i] = 0
        self.deck[i] = np.nan

    def _shaping_row(self):
        g = np.array(self.shaping, dtype=float).reshape(-1, 4)
        won = g[:, 0] > 0
        out = {"deck_phi0": _mean(g[:, 1]), "deck_phi_final": _mean(g[:, 2])}
        for tag, m in (("win", won), ("loss", ~won)):
            out[f"deck_phi_final_{tag}"] = _mean(g[m, 2])
            out[f"deck_phi_gain_{tag}"] = _mean(g[m, 2] - g[m, 1])
            out[f"deck_shaping_{tag}"] = _mean(g[m, 3])
        return out

    def _deck(self, i):
        return {k: float(v) for k, v in zip(DECK_METRICS, self.deck[i])}

    def target_summary(self):
        """Rolling stats for targeted vs untargeted fresh episodes (NaN when empty)."""
        nan = float("nan")
        if not self.targeted:
            return {
                "take_rate": nan,
                "sell_rate": nan,
                "held_rate": nan,
                "trigger_antes": nan,
                "reset_antes": nan,
                "win": nan,
                "ante": nan,
                "untargeted_win": _mean([g["win"] for g in self.untargeted]),
                "untargeted_ante": _mean([g["ante"] for g in self.untargeted]),
            }
        taken = [g for g in self.targeted if g["taken"]]
        return {
            "take_rate": _mean([g["taken"] for g in self.targeted]),
            "sell_rate": _mean([g["sold"] for g in taken]) if taken else nan,
            "held_rate": _mean([g["held"] for g in taken]) if taken else nan,
            "trigger_antes": _mean([g["trigger_antes"] for g in self.targeted]),
            "reset_antes": _mean([g["reset_antes"] for g in self.targeted]),
            "win": _mean([g["win"] for g in self.targeted]),
            "ante": _mean([g["ante"] for g in self.targeted]),
            "untargeted_win": _mean([g["win"] for g in self.untargeted]),
            "untargeted_ante": _mean([g["ante"] for g in self.untargeted]),
        }

    def target_wandb(self):
        """W&B dict under `target/*` when targeted episodes have finished."""
        if not self.targeted:
            return {}
        return {f"target/{k}": v for k, v in self.target_summary().items() if not math.isnan(v)}

    def row(self):
        """Every key on every row (NaN without games): log.csv takes its columns from the first row."""
        out = {k: _mean([g[k] for g in self.recent]) for k in FRESH_KEYS}
        starts = [g for g in self.last if g is not None]
        out["start_share"] = len(starts) / len(self.last) if self.last else float("nan")
        out.update({"start_" + k: _mean([g[k] for g in starts]) for k in START_KEYS})
        if self.challenge is not None:
            out["challenge_win"] = _mean([g["win"] for g in self.challenge])
            out["challenge_ante"] = _mean([g["ante"] for g in self.challenge])
            out["challenge_return"] = _mean([g["return"] for g in self.challenge])
            out["challenge_share"] = _mean(self.fresh_kind)
        if self.gold is not None:
            out["gold_win"] = _mean([g["win"] for g in self.gold])
            out["gold_ante"] = _mean([g["ante"] for g in self.gold])
            out["gold_games"] = len(self.gold)
        if self.shaping is not None:
            out.update(self._shaping_row())
        if self.win_hand_hits is not None:
            out["win_hand_rate"] = _mean(self.win_hand_hits)
        ts = self.target_summary()
        out["target_take_rate"] = ts["take_rate"]
        out["target_sell_rate"] = ts["sell_rate"]
        out["target_held_rate"] = ts["held_rate"]
        out["target_trigger_antes"] = ts["trigger_antes"]
        out["target_reset_antes"] = ts["reset_antes"]
        out["target_win"] = ts["win"]
        out["target_ante"] = ts["ante"]
        out["untargeted_win"] = ts["untargeted_win"]
        out["untargeted_ante"] = ts["untargeted_ante"]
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

    def step(self, a_np, pk_np, sl=slice(None)):
        rows = self._rows[sl]
        k = np.minimum(self.len[sl], self.acts.shape[1] - 1)
        self.acts[rows, k], self.picks[rows, k] = a_np, pk_np
        self.len[sl] += 1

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
        e = BalatroEnv(deck=d, stake=s, record=True, **env_kwargs(self.cfgd), **gauntlet_kwargs(self.cfgd))
        e.reset(seed=int(rec.seed[i]))
        inf = {}
        for a_, pk in zip(rec.acts[i, :rec.len[i]], rec.picks[i, :rec.len[i]]):
            *_, inf = e.step((int(a_), [int(q) for q in pk if q >= 0]))
        if inf.get("won") or inf.get("ante", 0) > 8:
            (self.run / "best" / f"{d}.bal").write_text(e.script())
            self.best[d] = {"stake": int(s), "score": float(score), "seed": int(rec.seed[i]), "update": update}
            json.dump(self.best, open(self.run / "best.json", "w"), indent=1)
        e.close()


class TargetReplays:
    """Saves targeted-game replays to `<run>/target_replays/<joker>/` once `steps >= target_replays_from * total_steps`,
    until each joker has `target_replays_per_joker` games (unselected, no cherry-picking)."""

    def __init__(self, run_dir, cfgd, resume):
        self.cfgd = cfgd
        self.per_joker = int(cfgd.get("target_replays_per_joker", 0))
        self.from_steps = int(round(float(cfgd.get("target_replays_from", 0.95)) * int(cfgd.get("total_steps", 0))))
        self.root = run_dir / "target_replays"
        self.counts = {}
        if self.per_joker > 0 and resume and self.root.exists():
            for d in self.root.iterdir():
                if d.is_dir():
                    self.counts[d.name] = sum(1 for p in d.iterdir() if p.suffix == ".bal")

    def maybe_save(self, i, combo, target_key, records, steps):
        """Replay env i's finished targeted game and write its `.bal` script if under quota."""
        if self.per_joker <= 0 or steps < self.from_steps or not target_key or records is None:
            return False
        n = self.counts.get(target_key, 0)
        if n >= self.per_joker:
            return False
        d, s = combo
        seed = int(records.seed[i])
        e = BalatroEnv(deck=d, stake=s, record=True, **env_kwargs(self.cfgd), **target_kwargs(self.cfgd),
                       **gauntlet_kwargs(self.cfgd))
        try:
            e.reset(seed=seed)
            for a_, pk in zip(records.acts[i, :records.len[i]], records.picks[i, :records.len[i]]):
                e.step((int(a_), [int(q) for q in pk if q >= 0]))
            out_dir = self.root / target_key
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / f"{n:04d}_seed{seed}.bal").write_text(e.script())
            self.counts[target_key] = n + 1
            return True
        finally:
            e.close()
