"""Scalar features read from the observation row and injected into the value head (config value_feats).

money (5): money / 25, log1p(money), dollars to the next interest step / 5, interest cap / 25, min(money, cap) / cap;
per scaling joker (antezero_sim.scaling_jokers()) its counter in the better direction, summed over copies and
normalised (by its cap, else by 10 steps); the 12 hand levels ((level - 1) / 5); ante one-hot (8); blind on deck
one-hot (3); the 10 state flags. `mono` marks the features a dominating state can only raise (log money, money up to
the cap, the counters, the levels), which value_mono's monotone path reads.

The definition, order and scaling are the value-dominance critic's (scratch/vdom/vcritic.py Features), so its A2
checkpoints load into a value_token + value_feats model exactly (models.Net.init_critic).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

# observation columns (antezero_sim.balatro_obs_layout): the scalars group, the hand levels and the joker rows
SC_ANTE, SC_DOLLARS, SC_INT_CAP, SC_ON_DECK = 10, 12, 24, 26
SC_STATE = slice(0, 10)
HL_F, N_HANDS = 5, 12
HL_LEVEL, HL_PLAYED, HL_VISIBLE = 0, 3, 4
JK_ROWS, JK_F = 20, 39
JK_PRESENT, JK_CENTER, JK_FACE_DOWN, JK_SELL, JK_LIVE, JK_LIVE2 = 0, 1, 7, 10, 22, 23


def counter_column(field):
    """The joker-row column holding a scaling joker's counter field."""
    return JK_SELL if field == "extra_value" else (JK_LIVE2 if field == "extra" else JK_LIVE)


def scaling_table():
    """[{key, field, step, cap, col, base}] of the sim's scaling jokers: the counter's obs column and the value a
    fresh copy starts from."""
    import antezero_sim
    out = []
    for key, field, step, cap in antezero_sim.scaling_jokers():
        base = {"x_mult": 1.0, "caino_xmult": 1.0, "dollars": 1.0}.get(field, 0.0)
        out.append({"key": key, "field": field, "step": float(step), "cap": cap, "col": counter_column(field),
                    "base": base})
    return out


def layout_offsets(groups):
    """(hand_levels offset, jokers offset) of the obs layout."""
    g = {name: off for name, off, _, _ in groups}
    return g["hand_levels"], g["jokers"]


class ValueFeatures(nn.Module):
    """The injected features of obs rows x (B, D) -> (B, dim)."""

    def __init__(self, groups, scaling, center):
        super().__init__()
        self.hl_off, self.jk_off = layout_offsets(groups)
        ids = torch.full((max(center.values()) + 2,), -1, dtype=torch.long)
        cols, base, scale = [], [], []
        for i, t in enumerate(scaling):
            ids[center[t["key"]] + 1] = i
            cols.append(counter_column(t["field"]))
            if t["cap"] is not None:
                base.append(0.0)
                scale.append(float(t["cap"]))
            else:
                base.append({"x_mult": 1.0, "caino_xmult": 1.0, "dollars": 1.0}.get(t["field"], 0.0))
                scale.append(10 * float(t["step"]))
        self.register_buffer("jid", ids, persistent=False)
        self.register_buffer("jcol", torch.tensor(cols), persistent=False)
        self.register_buffer("jbase", torch.tensor(base), persistent=False)
        self.register_buffer("jscale", torch.tensor(scale), persistent=False)
        self.n_j = len(scaling)
        self.n_money = 5
        self.dim = self.n_money + self.n_j + N_HANDS + 8 + 3 + 10
        mono = torch.zeros(self.dim, dtype=torch.bool)
        mono[1] = mono[4] = True
        mono[self.n_money:self.n_money + self.n_j + N_HANDS] = True
        self.register_buffer("mono", mono, persistent=False)

    def forward(self, x):
        x = x.float()
        m = x[:, SC_DOLLARS]
        cap = x[:, SC_INT_CAP].clamp(min=5)
        mp = m.clamp(min=0)
        to_next = torch.where(mp < cap, 5 - torch.remainder(mp, 5), torch.zeros_like(mp)) / 5
        money = torch.stack([m / 25, torch.log1p(mp), to_next, cap / 25, torch.minimum(mp, cap) / cap], 1)
        jr = x[:, self.jk_off:self.jk_off + JK_ROWS * JK_F].view(-1, JK_ROWS, JK_F)
        j = self.jid[jr[..., JK_CENTER].long().clamp(0, self.jid.numel() - 1)]
        ok = (jr[..., JK_PRESENT] > 0) & (jr[..., JK_FACE_DOWN] == 0) & (j >= 0)
        jj = j.clamp(min=0)
        val = (jr.gather(2, self.jcol[jj][..., None])[..., 0] - self.jbase[jj]) / self.jscale[jj]
        js = torch.zeros(x.shape[0], self.n_j, device=x.device).scatter_add(1, jj, torch.where(ok, val, 0.0))
        lv = (x[:, self.hl_off:self.hl_off + N_HANDS * HL_F].view(-1, N_HANDS, HL_F)[..., HL_LEVEL] - 1) / 5
        ante = F.one_hot(x[:, SC_ANTE].long().clamp(1, 8) - 1, 8).float()
        blind = F.one_hot(x[:, SC_ON_DECK].long().clamp(1, 3) - 1, 3).float()
        return torch.cat([money, js, lv, ante, blind, x[:, SC_STATE]], 1)
