"""The reorder cost (config reorder_cost, reorder_cost_exempt, reorder_cost_unneeded): a charge on REORDER_JOKERS
steps, subtracted from the env's reward before the trackers and the rollout buffer see it. The buffer's reward is
the source reward: with anneal it trains the source value head (anneal.AnnealBuffer.gae_heads: src = r - the
deck-fixing part, so the cost lands in src, not deckfix) and its advantage weighs (1 - alpha) in the blend, so the
cost is annealed out with the rest of the shaped reward; the 0/1 win head (won_now) never sees it.

A reorder pays reorder_cost, plus reorder_cost_unneeded if the sim says its order cannot matter (step info
reorder_unneeded). With reorder_cost_exempt, a reorder whose order can matter (not reorder_unneeded) while a
non-debuffed Blueprint or Brainstorm is held pays nothing. Whether one is held is read from the observation before
the step (the jokers' center_id / debuff columns; a face-down joker shows no center, so it does not exempt)."""
import numpy as np

from ..env import ACTIONS, CARD_FEATURES, IDS

COPIERS = tuple(IDS["center"][k] + 1 for k in ("j_blueprint", "j_brainstorm"))   # (center_id column: ids + 1)
_PRESENT, _CID, _DEBUFF = (CARD_FEATURES.index(k) for k in ("present", "center_id", "debuff"))
REORDER = ACTIONS.index("REORDER_JOKERS")


def copier_held(jokers):
    """(E,) whether each env's jokers (E, slots, CARD_F) include a present, non-debuffed Blueprint or Brainstorm."""
    cid = np.rint(jokers[..., _CID]).astype(np.int64)
    ok = (jokers[..., _PRESENT] > 0) & (jokers[..., _DEBUFF] <= 0)
    return (ok & np.isin(cid, COPIERS)).any(-1)


class ReorderCost:
    """Per rollout step: `pre(o, a)` before env.step (the observation's arrays are overwritten by the step), then
    `charge(pre, r, info)` after it, which subtracts the cost from r in place and counts it into `roll`."""

    def __init__(self, cfg):
        self.cost = float(getattr(cfg, "reorder_cost", 0.0))
        self.unneeded = float(getattr(cfg, "reorder_cost_unneeded", 0.0))
        self.exempt = bool(getattr(cfg, "reorder_cost_exempt", True))
        self.on = self.cost > 0 or self.unneeded > 0

    @staticmethod
    def new_counts():
        return {"reorder_cost": 0.0, "reorders_charged": 0, "reorders_exempt": 0}

    def pre(self, o, a_np):
        """(which envs reorder, which of them hold a copier) for this step, or None when the cost is off."""
        if not self.on:
            return None
        reorder = np.asarray(a_np) == REORDER
        held = copier_held(o["jokers"]) if self.exempt and reorder.any() else np.zeros_like(reorder)
        return reorder, held

    def charge(self, pre, r, info, roll):
        """Subtract this step's costs from the rewards r (E,) in place; add the total and counts to roll."""
        if pre is None:
            return r
        reorder, held = pre
        reorder = reorder & ~info["illegal"].astype(bool)
        if not reorder.any():
            return r
        unneeded = info["reorder_unneeded"].astype(bool)
        exempt = reorder & held & ~unneeded if self.exempt else np.zeros_like(reorder)
        c = np.where(reorder & ~exempt, self.cost + self.unneeded * unneeded, 0.0).astype(r.dtype)
        r -= c
        roll["reorder_cost"] = roll.get("reorder_cost", 0.0) + float(c.sum())
        roll["reorders_charged"] = roll.get("reorders_charged", 0) + int((c > 0).sum())
        roll["reorders_exempt"] = roll.get("reorders_exempt", 0) + int(exempt.sum())
        return r
