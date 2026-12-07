"""Behaviour cloning on the human recordings (config bc_*): blind play and shops alike.

Labels: for every action line k of every recording in start_pool's recordings/, the env action (and card picks) that
does what the human's line did at the state before it. A line is mapped by its verb (play: the best declared-hand verb the env takes with those cards, else PLAY; discard,
buy, open, pick + targets, use + targets, sell, select, skip, reroll, end_shop, ...; move_joker by trying the legal
joker moves) and kept only if stepping an env from that state with the mapped action records the same line (the
positions compared as a set). Lines the env plays by itself (cash_out) or has no action for (sort_rank, sort_suit,
move_hand) get no label; the states after them are still the human's, since each state is the recording replayed
to that line.

The loss of a label is -log pi(action, picks | state) (the card picks under the plain pick rule, without the hand /
filter maskers), weighted by bc_weight decayed linearly to 0 over bc_decay_updates.
"""
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from ..env import ACTIONS, PLAY_HAND_ACTIONS, BalatroEnv, StartPool, env_kwargs

A = {name: i for i, name in enumerate(ACTIONS)}
SIMPLE = {"select": "SELECT_BLIND", "skip": "SKIP_BLIND", "reroll_boss": "REROLL_BOSS", "reroll": "REROLL",
          "end_shop": "END_SHOP", "skip_pack": "SKIP_PACK", "cash_out": "CASH_OUT"}
SLOT = {"buy": "BUY_", "redeem": "REDEEM_", "open": "OPEN_", "sell_joker": "SELL_JOKER_", "sell_cons": "SELL_CONS_"}
TARGETED = {"use": "USE_CONS_", "pick": "PICK_", "buy_use": "BUY_USE_"}
NO_ACTION = {"sort_rank", "sort_suit", "move_hand", "endless"}


def script_lines(text):
    """The code lines of a script (comments and blank lines dropped)."""
    out = []
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].strip()
        if line:
            out.append(line)
    return out


def canon(line):
    """A line in a comparable form: the verb, its slot, its positions as a set."""
    w = line.split()
    if w[0] in ("play", "discard"):
        return w[0], frozenset(w[1:])
    if w[0] in TARGETED:
        return w[0], w[1], frozenset(w[2:])
    return tuple(w)


def candidates(line, mask):
    """[(action, picks)] that may do `line` (picks: positions in the line's order)."""
    w = line.split()
    verb = w[0]
    if verb == "play":   # (the declared-hand verbs first, best hand first, as the policy mostly plays: the first
        # one the env takes with these cards is the hand they make)
        picks = [int(p) for p in w[1:]]
        return [(A[name], picks) for name in PLAY_HAND_ACTIONS if mask[A[name]]] + [(A["PLAY"], picks)]
    if verb == "discard":
        return [(A["DISCARD"], [int(p) for p in w[1:]])]
    if verb in SIMPLE:
        return [(A[SIMPLE[verb]], [])]
    if verb in SLOT:
        return [(A[SLOT[verb] + w[1]], [])]
    if verb in TARGETED:
        name = TARGETED[verb] + w[1]
        return [(A[name], [int(p) for p in w[2:]])] if name in A else []
    if verb == "move_joker":
        return [(a, []) for a in np.flatnonzero(mask) if ACTIONS[a].startswith(("JOKER_RIGHT_", "JOKER_BACK_"))]
    return []


class HumanBC:
    """The labels of the recordings, and batches of them observed for the loss."""

    def __init__(self, cfg, probe, verbose=True):
        self.cfg, self.probe = cfg, probe
        rec_dir = Path(cfg.start_pool) / "recordings"
        opts = env_kwargs({**cfg.__dict__, "endless_ante": 8})
        env = BalatroEnv(record=True, **opts)
        self.scripts, self.labels = {}, []
        self.stats = Counter()
        t0 = time.time()
        for path in sorted(rec_dir.glob("*.bal")):
            text = path.read_text()
            lines = script_lines(text)[1:]
            self.scripts[path.name] = text
            pool = StartPool()
            ids = pool.add(text, list(range(len(lines))))
            for k, (line, sid) in enumerate(zip(lines, ids)):
                lab = self._label(env, pool, int(sid), line) if sid >= 0 else None
                verb = line.split()[0]
                self.stats["lines"] += 1
                if lab is None:
                    self.stats[f"unlabelled_{verb}" if verb in NO_ACTION or sid < 0 else f"unmatched_{verb}"] += 1
                    continue
                self.labels.append((path.name, k, lab[0], lab[1]))
                self.stats["labelled"] += 1
            pool.close()
        if not self.labels:
            raise RuntimeError(f"imitation: no matched labels in {rec_dir}")
        self.rng = np.random.default_rng([cfg.seed, 13])
        if verbose:
            print(f"imitation: {len(self.labels):,} labels of {self.stats['lines']:,} lines in "
                  f"{len(self.scripts)} recordings ({dict(self.stats)}), {time.time() - t0:.0f} s", flush=True)

    @staticmethod
    def _label(env, pool, sid, line):
        verb = line.split()[0]
        if verb in NO_ACTION or verb.startswith("dbg_"):
            return None
        env.set_start(pool, sid, False)
        env.reset()
        mask = env.action_masks().copy()
        n0 = len(script_lines(env.script()))
        want = canon(line)
        for a, picks in candidates(line, mask):
            if not mask[a]:
                continue
            env.set_start(pool, sid, False)
            env.reset()
            _, _, _, _, info = env.step((int(a), picks))
            new = script_lines(env.script())[n0:]
            if not info["illegal"] and new and canon(new[0]) == want:
                return int(a), picks
        return None

    def sample(self, n, model):
        """n labels drawn uniformly, observed: {x, mask, a, picks, sp} tensors on the model's device."""
        dev = next(model.parameters()).device
        picked = [self.labels[i] for i in self.rng.integers(len(self.labels), size=n)]
        by_rec = {}
        for j, (rec, k, _, _) in enumerate(picked):
            by_rec.setdefault(rec, []).append((j, k))
        points = [None] * n
        pools = []
        for rec, jk in by_rec.items():
            pool = StartPool()
            pools.append(pool)
            ids = pool.add(self.scripts[rec], [k for _, k in jk])
            for (j, _), sid in zip(jk, ids):
                points[j] = (pool, int(sid))
        x, mask, spec = self.probe.rows(points)
        a = torch.tensor([p[2] for p in picked], dtype=torch.long, device=dev)
        pk = torch.full((n, 5), -1, dtype=torch.long)
        for j, p in enumerate(picked):
            pk[j, :len(p[3][:5])] = torch.tensor(p[3][:5], dtype=torch.long)
        vi = model.sel_vmap[a]
        spec_t = torch.from_numpy(spec).to(dev).long()
        lo, hi, el = spec_t.gather(1, vi.clamp(min=0)[:, None, None].expand(-1, 1, 3)).squeeze(1).unbind(1)
        hi = torch.where(vi >= 0, hi, torch.full_like(hi, -1))
        return {"x": torch.from_numpy(x).to(dev), "mask": torch.from_numpy(mask).to(dev), "a": a,
                "picks": pk.to(dev), "sp": torch.stack([vi, lo, hi, el], 1)}


def bc_logp(model, d, amp):
    """log pi(action, picks | state) of labelled rows d (HumanBC.sample)."""
    with torch.autocast("cuda", torch.bfloat16, enabled=amp):
        out = model(d["x"], extra=True)
        lp_all, _ = model.action_dist(out[0], out[6], d["mask"])
    lp = lp_all.float().gather(1, d["a"][:, None]).squeeze(1)
    sp = d["sp"]
    _, lp_pk, _ = model.pick_cards(out[2].float(), out[3].float(), sp[:, 0], sp[:, 1], sp[:, 2], sp[:, 3],
                                   picks=d["picks"], hand_info=out[4], joker_h=out[5].float())
    return lp + lp_pk
