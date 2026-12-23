"""Counters of what the policy does: jokers owned and won with, hands played, consumables, plays, actions,
completion."""
import csv
import re

import numpy as np

from ..env import HANDS, IDS, JOKER_INDEX, JOKER_KEYS

TAROTS = ("fool magician high_priestess empress emperor heirophant lovers chariot justice hermit wheel_of_fortune "
          "strength hanged_man death temperance devil tower star moon sun judgement world").split()
PLANETS = "mercury venus earth mars jupiter saturn uranus neptune pluto planet_x ceres eris".split()
SPECTRALS = ("familiar grim incantation talisman aura wraith sigil ouija ectoplasm immolate ankh deja_vu hex trance "
             "medium cryptid soul black_hole").split()
CONS_EVENTS = ("used", "buy_use", "pack_pick", "bought", "sold")
CENTER = IDS["center"]


JOKER_COLUMNS = ("runs", "wins", "losses", "ante_sum", "blinds", "tgt_runs", "tgt_antes_held", "tgt_antes_trig",
                 "tgt_antes_reset", "antes_held", "antes_trig", "tgt_sold", "tgt_sold_trig", "tgt_sold_ante_sum",
                 "tgt_sold_a5", "tgt_sold_a6", "tgt_sold_a7p")
N_TGT = 4  # tgt_runs .. tgt_antes_reset
N_SOLD = 6  # tgt_sold .. tgt_sold_a7p (a target can be sold from ante 5 on)


class JokerTracker:
    """Per joker, like the game's own profile stats (JOKER_COLUMNS, jokers.csv): runs it was held in, won / lost with
    it held at the end, the summed final ante and the blinds beaten holding it; over the new runs with it as the
    target, tgt_runs and the antes it was held in (held after some step of the ante, or triggered), triggered in
    (what target_trigger_reward pays) and was reset in (what target_reset_penalty charges); and, with
    joker_activation_stats, the antes it was held / triggered in over every new run (the target's trigger rule
    applied to every held joker)."""

    def __init__(self, n_env):
        self.names = {v + 1: k[2:] for k, v in CENTER.items() if k.startswith("j_")}
        n = max(self.names) + 1
        self.is_joker = np.zeros(n + 1, bool)
        self.is_joker[list(self.names)] = True
        self.held = np.zeros((n_env, n + 1), bool)
        self.last = np.zeros((n_env, 20), np.int32)
        self.rows = np.arange(n_env)[:, None]
        self.max_id = n
        self.stats = {}
        self.blinds = np.zeros(n + 1, np.int64)
        self.tgt = {}
        self.act = np.zeros((len(JOKER_KEYS), 2), np.int64)
        self.key_index = np.full(n + 2, -1, np.int64)
        for c, nm in self.names.items():
            self.key_index[c] = JOKER_INDEX["j_" + nm]

    def observe(self, o, sl=slice(None)):
        cid = np.clip(o["jokers"][..., 1].astype(np.int32), 0, self.max_id)
        last = np.where(self.is_joker[cid], cid, 0)
        self.last[sl] = last
        self.held[self.rows[sl], last] = True

    def game_over(self, i, won, ante):
        end = set(self.last[i][self.last[i] > 0].tolist())
        for c in np.nonzero(self.held[i])[0]:
            if c in self.names:
                st = self.stats.setdefault(self.names[c], [0, 0, 0, 0])
                st[0] += 1
                st[3] += ante
                if c in end:
                    st[1 if won else 2] += 1
        self.forget(i)

    def target_over(self, key, held, trig, reset, sold=False, sold_trig=False, sold_ante=0):
        """A new run with target `key` (a JOKER_KEYS key) ended: its per-target counts (sold: the target was sold,
        sold_trig: that first sale fired its sell ability, sold_ante: the ante of that sale)."""
        st = self.tgt.setdefault(key[2:], [0] * (N_TGT + N_SOLD))
        st[0] += 1
        st[1] += held
        st[2] += trig
        st[3] += reset
        if sold:
            st[4] += 1
            st[5] += bool(sold_trig)
            st[6] += sold_ante
            st[7 + min(max(sold_ante - 5, 0), 2)] += 1

    def add_activation(self, counts):
        """(150, 2) antes held / triggered in JOKER_KEYS order (env.take_joker_activation())."""
        self.act += np.asarray(counts, np.int64)

    def forget(self, i):
        """Env i's game ended uncounted."""
        self.held[i] = False

    def blinds_beaten(self, n, sl=slice(None)):
        i = np.flatnonzero(n)
        if len(i):
            h = np.zeros((len(i), self.held.shape[1]), bool)
            h[np.arange(len(i))[:, None], self.last[sl][i]] = True
            h[:, 0] = False
            self.blinds += (h * n[i, None]).sum(0)

    def flush(self):
        st, self.stats = self.stats, {}
        for c in np.nonzero(self.blinds)[0]:
            if c in self.names:
                st.setdefault(self.names[c], [0, 0, 0, 0])
        for v in st.values():
            v.append(0)
        for c in np.nonzero(self.blinds)[0]:
            if c in self.names:
                st[self.names[c]][4] = int(self.blinds[c])
        self.blinds[:] = 0
        act = {JOKER_KEYS[k][2:]: [int(h), int(t)] for k, (h, t) in enumerate(self.act) if h or t}
        for nm in set(self.tgt) | set(act):
            st.setdefault(nm, [0, 0, 0, 0, 0])
        for nm, v in st.items():
            t = self.tgt.get(nm, [0] * (N_TGT + N_SOLD))
            v.extend(t[:N_TGT])
            v.extend(act.get(nm, [0, 0]))
            v.extend(t[N_TGT:])
        self.tgt = {}
        self.act[:] = 0
        return st


class CompletionTracker:
    """Per stake, how many won runs each joker was in the final lineup of."""

    def __init__(self, key_index):
        self.key_index = key_index
        self.wins = {}

    def won(self, stake, lineup_centers):
        j = self.key_index[lineup_centers[lineup_centers > 0]]
        w = self.wins.setdefault(int(stake), np.zeros(len(JOKER_KEYS), np.int64))
        np.add.at(w, np.unique(j[j >= 0]), 1)

    def coverage(self, stake, k):
        w = self.wins.get(int(stake))
        return 0 if w is None else int((w >= k).sum())

    def state(self):
        return {s: w.tolist() for s, w in self.wins.items()}

    def load(self, st):
        self.wins = {int(s): np.array(w, np.int64) for s, w in (st or {}).items()}

    def write_csv(self, path):
        with open(path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["stake", "joker", "wins"])
            for s in sorted(self.wins):
                for k, nm in enumerate(JOKER_KEYS):
                    w.writerow([s, nm, int(self.wins[s][k])])


class HandTracker:
    """Poker hands played per game."""

    def __init__(self, n_env):
        self.last = np.zeros((n_env, len(HANDS)), np.float32)
        self.stats = np.zeros((len(HANDS), 2), np.int64)
        self.wins = 0

    def observe(self, o, sl=slice(None)):
        np.copyto(self.last[sl], o["hand_levels"][..., 3])

    def game_over(self, i, won, final_hand):
        """final_hand: the hand the game's last step played (-1: none), which no observation of the game shows."""
        v = self.last[i].astype(np.int64)
        if final_hand >= 0:
            v[final_hand] += 1
        self.stats[:, 0] += v
        if won:
            self.stats[:, 1] += v
            self.wins += 1

    def flush(self):
        st, w = self.stats, self.wins
        self.stats, self.wins = np.zeros_like(st), 0
        return st, w


class ConsTracker:
    """Counts what the agent does with each tarot / planet / spectral."""

    def __init__(self, actions):
        self.names = {}
        for st, lst in (("tarot", TAROTS), ("planet", PLANETS), ("spectral", SPECTRALS)):
            for n in lst:
                self.names[CENTER["c_" + n] + 1] = (n, st)

        def slots(prefix):
            idx = [i for i, x in enumerate(actions) if x.startswith(prefix) and x[len(prefix):].isdigit()]
            return idx[0], len(idx)
        self.kinds = {"used": (*slots("USE_CONS_"), "consumables"), "buy_use": (*slots("BUY_USE_"), "shop"),
                      "pack_pick": (*slots("PICK_"), "pack"), "bought": (*slots("BUY_"), "shop"),
                      "sold": (*slots("SELL_CONS_"), "consumables")}
        self.counts = {}
        self._pending = {}

    def before(self, o, a, counted, slot=0):
        """counted: the envs whose actions count."""
        pending = []
        for ev, (first, n, grp) in self.kinds.items():
            k = a - first
            hit = np.nonzero((k >= 0) & (k < n) & counted)[0]
            if len(hit):
                pending.append((ev, hit, o[grp][hit, k[hit], 1].astype(int)))
        self._pending[slot] = pending

    def after(self, illegal, slot=0):
        for ev, hit, cid in self._pending.get(slot, ()):
            for c in cid[illegal[hit] == 0]:
                if c in self.names:
                    key = (self.names[c], ev)
                    self.counts[key] = self.counts.get(key, 0) + 1

    def flush(self):
        c, self.counts = self.counts, {}
        return c


class ActionShares:
    """Per update: the share of rollout steps that took each kind of action (act/play, act/buy, act/joker_right...;
    every declared-hand play is act/play)."""

    def __init__(self, actions):
        kinds = ["PLAY" if a.startswith("PLAY") else re.sub(r"_\d+$", "", a) for a in actions]
        self.names = sorted(set(kinds))
        self.kind = np.array([self.names.index(k) for k in kinds])
        self.reset()

    def reset(self):
        self.counts = np.zeros(len(self.names), np.int64)

    def add(self, a):
        self.counts += np.bincount(self.kind[a], minlength=len(self.names))

    def wandb(self):
        n = int(self.counts.sum())
        return {f"act/{nm.lower()}": int(c) / n for nm, c in zip(self.names, self.counts)}


class PlayStats:
    """Per update: declared hand usage, kickers, blue seals kept, upgrades."""
    NAMES = HANDS + ["Any"]

    def __init__(self):
        self.reset()

    def reset(self):
        self.declared = np.zeros(13, np.int64)
        self.upgraded = np.zeros(13, np.int64)
        self.plays = self.kick = self.blue_held = self.blue_kept = 0

    def add(self, info, ok):
        hp = info["hand_played"]
        played = ok & (hp >= 0)
        if not played.any():
            return
        d = np.clip(info["hs_declared"][played], 0, 12)
        np.add.at(self.declared, d, 1)
        np.add.at(self.upgraded, d, (d < 12) & (hp[played] < d))
        self.plays += int(played.sum())
        self.kick += int((info["played_cards"][played] - info["played_scoring"][played]).sum())
        sf = played & np.isin(hp, (3, 6, 7))
        held, pl = info["blue_held"][sf], info["blue_played"][sf]
        self.blue_held += int(held.sum())
        self.blue_kept += int((held - pl).sum())

    def row(self):
        n = max(1, self.plays)
        nd = int(self.declared[:12].sum())
        nan = float("nan")
        return {"play_any_share": self.declared[12] / n if self.plays else nan,
                "play_kickers": self.kick / n if self.plays else nan,
                "play_blue_kept": self.blue_kept / self.blue_held if self.blue_held else nan,
                "play_upgrade": self.upgraded[:12].sum() / nd if nd else nan}

    def wandb(self):
        n = max(1, self.plays)
        out = {f"plays/declared_{nm.lower().replace(' ', '_')}": self.declared[k] / n
               for k, nm in enumerate(self.NAMES)}
        out.update({f"plays/upgraded_{nm.lower().replace(' ', '_')}": self.upgraded[k] / self.declared[k]
                    for k, nm in enumerate(self.NAMES[:12]) if self.declared[k]})
        return out


class GauntletStats:
    """The boss gauntlet's results (config boss_gauntlet), from the step infos: each fight's result by its boss
    (fight_boss / fight_won on the step that ends it) and each gauntlet's build score and trial-fight steps (on its
    last fight's end), over the last `window` of each. row(): gauntlet/win_<boss> (the share of that boss's fights
    won; the combo's is gauntlet/win_combo), gauntlet/score (mean build score; its maximum is the weights' total),
    gauntlet/extra_steps (mean steps of the five trial fights, the steps a gauntlet adds to its game), and
    gauntlet/done (gauntlets ended since the last row)."""

    def __init__(self, bosses, window=2000):
        from collections import deque
        self.bosses = list(bosses)
        self.fights = [deque(maxlen=window) for _ in self.bosses]
        self.scores, self.steps = deque(maxlen=window), deque(maxlen=window)
        self.done = 0

    def step(self, info):
        b = info["fight_boss"]
        for i in np.flatnonzero(b >= 0):
            self.fights[int(b[i])].append(bool(info["fight_won"][i]))
            if not info["fight_end"][i]:   # (the last fight: the gauntlet's end)
                self.scores.append(float(info["gauntlet_score"][i]))
                self.steps.append(int(info["gauntlet_steps"][i]))
                self.done += 1

    def row(self):
        mean = lambda q: float(np.mean(q)) if q else float("nan")   # noqa: E731
        out = {f"gauntlet/win_{k.removeprefix('bl_final_')}": mean(q) for k, q in zip(self.bosses, self.fights)}
        out.update({"gauntlet/score": mean(self.scores), "gauntlet/extra_steps": mean(self.steps),
                    "gauntlet/done": self.done})
        self.done = 0
        return out
