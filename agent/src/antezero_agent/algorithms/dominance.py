"""Dominance twins for the value penalty (config dom_*).

Each update, dom_states states of the rollout (snapshot as start points while it runs) get twins that are clearly no
worse, made by the sim's state edits (antezero_sim.StartPool.edit_*):

- money: +$k, k drawn from dom_money;
- scaling: one visible scaling joker (antezero_sim.scaling_jokers()) dom_scaling_steps steps further in its better
  direction (an edit past its cap is refused and dropped);
- level_top: the most played visible poker hand one level up; level_other: another visible hand (drawn) one up.

Base and twin are both observed by rebuilding the env from the point (so they differ only by the edit). A twin whose
observation equals its base's (e.g. a face-down joker) is dropped. The loss, in GroupedPPO, is
dom_weight * mean over pairs of w_rel * max(0, V(base) - V(twin) + dom_margin); the violation rate of each relation
(V(twin) < V(base) before the update) is logged as dom/viol_<relation>.
"""
import dataclasses

import numpy as np
import torch

from ..env import BalatroVecEnv, env_kwargs
from ..models.policy import CENTER
from ..models.value_feats import (HL_F, HL_LEVEL, HL_PLAYED, HL_VISIBLE, JK_CENTER, JK_F, JK_FACE_DOWN, JK_PRESENT,
                                  JK_ROWS, N_HANDS, SC_DOLLARS, layout_offsets, scaling_table)

RELATIONS = ("money", "scaling", "level_top", "level_other")


class ProbeEnv:
    """Envs that only observe start points: rows(points) -> the obs + selection rows (and masks, specs) of each point,
    as an episode starting there would see it (the point's own RNG)."""

    def __init__(self, cfg, n=256):
        self.env = BalatroVecEnv(n, threads=cfg.env_threads, deck=cfg.deck, stake=cfg.stake,
                                 **env_kwargs(dataclasses.asdict(cfg)))

    def rows(self, points):
        env, n = self.env, self.env.n
        xs, ms, ss = [], [], []
        for i in range(0, len(points), n):
            chunk = points[i:i + n]
            for j, (pool, sid) in enumerate(chunk):
                env.set_start(j, pool, sid, False)
            ids = np.arange(len(chunk), dtype=np.int64)
            env._core.reset_some(ids, np.zeros(len(chunk), np.uint64), env._obs, env._sel, env._masks, env._specs,
                                 env._hctx)
            xs.append(np.concatenate([env._obs[:len(chunk)], env._sel[:len(chunk)]], 1))
            ms.append(env._masks[:len(chunk)].astype(bool))
            ss.append(env._specs[:len(chunk)].copy())
        if not xs:
            return np.zeros((0, 0), np.float32), np.zeros((0, 0), bool), np.zeros((0, 0, 3), np.int32)
        return np.concatenate(xs), np.concatenate(ms), np.concatenate(ss)


def joker_counters(row, jk_off, table, by_center):
    """[(slot, table entry)] of the visible scaling jokers of an obs row."""
    out = []
    for s in range(JK_ROWS):
        r = row[jk_off + s * JK_F: jk_off + (s + 1) * JK_F]
        if r[JK_PRESENT] <= 0 or r[JK_FACE_DOWN] > 0:
            continue
        t = by_center.get(int(r[JK_CENTER]))
        if t is not None:
            out.append((s, t))
    return out


def hand_levels(row, hl_off):
    """(levels, times played, visible) of the 12 hands, in balatro_hands() order."""
    hl = row[hl_off:hl_off + N_HANDS * HL_F].reshape(N_HANDS, HL_F)
    return hl[:, HL_LEVEL], hl[:, HL_PLAYED], hl[:, HL_VISIBLE] > 0


def twin_specs(row, offsets, table, by_center, money, steps, rng, hands):
    """[(relation, edit)] for one base row: edit is ("money", k) | ("scaling", slot, steps) | ("level", hand name)."""
    hl_off, jk_off = offsets
    specs = [("money", ("money", float(money[int(rng.integers(len(money)))])))]
    jc = joker_counters(row, jk_off, table, by_center)
    if jc:
        slot, _ = jc[int(rng.integers(len(jc)))]
        specs.append(("scaling", ("scaling", slot, steps)))
    _, played, vis = hand_levels(row, hl_off)
    cand = [h for h in range(N_HANDS) if vis[h]]
    if cand:
        top = max(cand, key=lambda h: (played[h], -h))
        specs.append(("level_top", ("level", hands[top])))
        others = [h for h in cand if h != top]
        if others:
            specs.append(("level_other", ("level", hands[others[int(rng.integers(len(others)))]])))
    return specs


def apply_edit(pool, sid, edit):
    """The id of point sid with the edit applied (a new point of the pool), or None where it does not apply."""
    try:
        if edit[0] == "money":
            return int(pool._p.edit_money(sid, edit[1]))
        if edit[0] == "scaling":
            return int(pool._p.edit_scaling(sid, edit[1], edit[2]))
        return int(pool._p.edit_hand_level(sid, edit[1]))
    except ValueError:
        return None


class DomBuilder:
    def __init__(self, cfg, groups, probe):
        import antezero_sim
        self.cfg, self.probe = cfg, probe
        self.offsets = layout_offsets(groups)
        self.table = scaling_table()
        self.by_center = {CENTER[t["key"]] + 1: t for t in self.table}
        self.money = [float(k) for k in cfg.dom_money.split(",")]
        self.hands = list(antezero_sim.balatro_hands())
        self.rng = np.random.default_rng([cfg.seed, 11])

    def pairs(self, pool, sids):
        """(base rows, twin rows, relation index per pair) of the base points sids."""
        xb, _, _ = self.probe.rows([(pool, s) for s in sids])
        pts, base_i, rel = [], [], []
        for i, (sid, row) in enumerate(zip(sids, xb)):
            for name, edit in twin_specs(row, self.offsets, self.table, self.by_center, self.money,
                                         self.cfg.dom_scaling_steps, self.rng, self.hands):
                q = apply_edit(pool, sid, edit)
                if q is not None:
                    pts.append((pool, q))
                    base_i.append(i)
                    rel.append(RELATIONS.index(name))
        xt, _, _ = self.probe.rows(pts)
        if not pts:
            return xb[:0], xb[:0], np.zeros(0, np.int64)
        base_i = np.asarray(base_i)
        xbb = xb[base_i]
        keep = (xbb != xt).any(1)
        return xbb[keep], xt[keep], np.asarray(rel)[keep]

    def build(self, pool, sids, algo):
        """The update's hinge data ((base x, twin x, per-pair weight) on the device, or None) and its metrics."""
        if pool is None or not sids:
            return None, {}
        xb, xt, rel = self.pairs(pool, sids)
        if not len(rel):
            return None, {"dom/pairs": 0}
        dev = algo.dev
        xb_t, xt_t = torch.from_numpy(xb).to(dev), torch.from_numpy(xt).to(dev)
        vb, vt = algo.values(xb_t).cpu().numpy(), algo.values(xt_t).cpu().numpy()
        w = np.array([self.cfg.dom_rel_weights.get(r, 0.0) for r in RELATIONS])[rel]
        m = {"dom/pairs": len(rel)}
        for k, name in enumerate(RELATIONS):
            sel = rel == k
            if sel.any():
                m[f"dom/viol_{name}"] = float((vt[sel] < vb[sel]).mean())
                m[f"dom/dv_{name}"] = float((vt[sel] - vb[sel]).mean())
                m[f"dom/n_{name}"] = int(sel.sum())
        keep = w > 0
        if not keep.any():
            return None, m
        order = np.flatnonzero(keep)[self.rng.permutation(int(keep.sum()))]
        return (xb_t[order], xt_t[order], torch.from_numpy(w[order]).float().to(dev)), m
