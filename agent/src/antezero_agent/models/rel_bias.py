"""Relational attention biases for Policy's Transformer encoder (pre-softmax QK^T bias, shape (B, H, L, L)):

1. PairwiseBias (ported from small-arch / 125b, flag `pair_bias`):
   - 7 discrete card/joker relations: same_rank, same_suit (w/ Wild), rank_diff_1 (Straights incl. A-2),
     rank_diff_2 (Shortcut incl. A-3), both_selected, joker_left_of, joker_adj_right.
   - Learned (group_i, group_j) pair embedding table (zero-init).

2. Unified Attr-Attr Bias (flag `rel_attr_bias`):
   - Shared ~64-concept attribute space from semantic_spec.py covering ALL token families on the table:
     suits (4), ranks (13), rankclasses (even/odd/face/fib/hack/numbered/ace, 7), enhancements + enhanced (9),
     editions (4), seals (4), poker hands (12), entity kinds (7), and live-match jokers (idol/mail/ancient/castle, 4).
   - Populates A (B, L, F) for every token: centers (jokers/tarots/spectrals/planets/vouchers/boosters/enhancements),
     playing cards (including live obs bits for Pareidolia/Smeared/fib/even/odd/hack/idol/mail/ancient/castle),
     dynamic To-Do List hand target, bosses (on the blind token), and tags.
   - Adds per-head weighted overlap: sum_a w_{h,a} A_i[a] A_j[a] (masked on diagonal i == j), zero-init so step 0
     is exact identity.
"""
import torch
import torch.nn as nn

from .. import semantic_spec as S
from ..env import CARD_FEATURES, IDS

N_CENTER, N_BLIND, N_TAG = 300, 31, 25
SUIT_NAMES = ("Spades", "Hearts", "Clubs", "Diamonds")
RANK_NAMES = ("2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A")
RANKCLASS_NAMES = ("face", "even", "odd", "fib", "hack", "numbered", "ace")
ENH_NAMES = ("bonus", "mult", "wild", "glass", "steel", "stone", "gold", "lucky")
ED_NAMES = ("foil", "holo", "polychrome", "negative")
SEAL_NAMES = ("gold", "red", "blue", "purple")
HAND_NAMES = ("Flush Five", "Flush House", "Five of a Kind", "Straight Flush", "Four of a Kind",
              "Full House", "Flush", "Straight", "Three of a Kind", "Two Pair", "Pair", "High Card")
KIND_NAMES = ("joker", "tarot", "planet", "spectral", "voucher", "tag", "booster")
LIVE_JOKERS = ("j_idol", "j_mail", "j_ancient", "j_castle")

ATTR_CONCEPTS = (
    [f"suit:{s}" for s in SUIT_NAMES]
    + [f"rank:{r}" for r in RANK_NAMES]
    + [f"rankclass:{rc}" for rc in RANKCLASS_NAMES]
    + [f"enhancement:{e}" for e in ENH_NAMES]
    + ["cond_token:enhanced"]
    + [f"edition:{e}" for e in ED_NAMES]
    + [f"seal:{s}" for s in SEAL_NAMES]
    + [f"hand:{h}" for h in HAND_NAMES]
    + [f"entity_kind:{k}" for k in KIND_NAMES]
    + [f"live:{j}" for j in LIVE_JOKERS]
)
ATTR_IDX = {c: i for i, c in enumerate(ATTR_CONCEPTS)}
N_ATTR = len(ATTR_CONCEPTS)

# Card obs column indices for live flags (CARD_FEATURES)
F_SELECTED = CARD_FEATURES.index("selected")
F_IS_FACE = CARD_FEATURES.index("is_face")
F_SUIT_COLS = [CARD_FEATURES.index(f"suit_{s.lower()}") for s in SUIT_NAMES]
F_FIB = CARD_FEATURES.index("fib")
F_EVEN = CARD_FEATURES.index("even")
F_ODD = CARD_FEATURES.index("odd")
F_HACK = CARD_FEATURES.index("hack")
F_LIVE_COLS = [CARD_FEATURES.index(f"{j[2:]}_match") for j in LIVE_JOKERS]


RANKCLASS_SETS = {
    "rankclass:fib": frozenset({"rank:A", "rank:2", "rank:3", "rank:5", "rank:8"}),
    "rankclass:even": frozenset({"rank:2", "rank:4", "rank:6", "rank:8", "rank:10"}),
    "rankclass:odd": frozenset({"rank:A", "rank:3", "rank:5", "rank:7", "rank:9"}),
    "rankclass:hack": frozenset({"rank:2", "rank:3", "rank:4", "rank:5"}),
}


def _build_attr_tables():
    """Precompute static [N, N_ATTR] float32 indicator tables from semantic_spec.py."""
    center = torch.zeros(N_CENTER + 1, N_ATTR)
    for fam in ("joker", "tarot", "spectral", "planet", "voucher", "booster", "card_mod"):
        for k, e in S.load(fam).items():
            if k not in IDS["center"]:
                continue
            row = IDS["center"][k] + 1
            refs = S.entry_refs(fam, e)
            for ref in refs:
                if ref in ATTR_IDX:
                    center[row, ATTR_IDX[ref]] = 1.0
            for rc, rset in RANKCLASS_SETS.items():
                if rset.issubset(refs):
                    center[row, ATTR_IDX[rc]] = 1.0
            if k in LIVE_JOKERS:
                center[row, ATTR_IDX[f"live:{k}"]] = 1.0
            if k == "j_todo_list":
                # Dynamic target hand is populated at runtime from joker_x (h_id); clear static all-hands refs
                for h in HAND_NAMES:
                    center[row, ATTR_IDX[f"hand:{h}"]] = 0.0

    boss = torch.zeros(N_BLIND + 1, N_ATTR)
    for k, e in S.load("boss").items():
        if k in IDS["blind"]:
            row = IDS["blind"][k] + 1
            for ref in S.entry_refs("boss", e):
                if ref in ATTR_IDX:
                    boss[row, ATTR_IDX[ref]] = 1.0

    tag = torch.zeros(N_TAG + 1, N_ATTR)
    for k, e in S.load("tag").items():
        if k in IDS["tag"]:
            row = IDS["tag"][k] + 1
            for ref in S.entry_refs("tag", e):
                if ref in ATTR_IDX:
                    tag[row, ATTR_IDX[ref]] = 1.0

    rank = torch.zeros(16, N_ATTR)
    for idx, rname in enumerate(RANK_NAMES):
        rval = idx + 2
        rank[rval, ATTR_IDX[f"rank:{rname}"]] = 1.0
        if 2 <= rval <= 10:
            rank[rval, ATTR_IDX["rankclass:numbered"]] = 1.0
        if rval == 14:
            rank[rval, ATTR_IDX["rankclass:ace"]] = 1.0

    ed = torch.zeros(6, N_ATTR)
    cm = S.load("card_mod")
    for ename in ED_NAMES:
        ed[cm[f"e_{ename}"]["sim_id"], ATTR_IDX[f"edition:{ename}"]] = 1.0

    seal = torch.zeros(6, N_ATTR)
    for sname in SEAL_NAMES:
        seal[cm[f"s_{sname}"]["sim_id"], ATTR_IDX[f"seal:{sname}"]] = 1.0

    hand = torch.zeros(13, N_ATTR)
    for i, hname in enumerate(HAND_NAMES):
        hand[i, ATTR_IDX[f"hand:{hname}"]] = 1.0

    # Mapping from the 13 live card obs flags -> their ATTR_IDX columns
    live_cols = [F_IS_FACE, *F_SUIT_COLS, F_FIB, F_EVEN, F_ODD, F_HACK, *F_LIVE_COLS]
    live_attr_idx = [
        ATTR_IDX["rankclass:face"],
        *[ATTR_IDX[f"suit:{s}"] for s in SUIT_NAMES],
        ATTR_IDX["rankclass:fib"],
        ATTR_IDX["rankclass:even"],
        ATTR_IDX["rankclass:odd"],
        ATTR_IDX["rankclass:hack"],
        *[ATTR_IDX[f"live:{j}"] for j in LIVE_JOKERS],
    ]
    return center, boss, tag, rank, ed, seal, hand, live_cols, live_attr_idx


class PairwiseBias(nn.Module):
    """Graphormer / Evoformer-style pairwise relational attention bias (+ optional unified attr-attr spec overlap).

    Produces (B, H, L, L) float bias added directly to pre-softmax QK^T logits. Zero-initialised so step 0 is
    exact identity.
    """
    N_REL = 7

    def __init__(self, heads, n_token_groups=15, pair_bias=True, rel_attr_bias=False):
        super().__init__()
        self.heads = heads
        self.n_tg = n_token_groups
        self.use_pair = bool(pair_bias)
        self.use_attr = bool(rel_attr_bias)
        if self.use_pair:
            self.rel_w = nn.Parameter(torch.zeros(self.N_REL, heads))
            self.gp_emb = nn.Embedding(n_token_groups * n_token_groups, heads)
            nn.init.zeros_(self.gp_emb.weight)
        if self.use_attr:
            center, boss, tag, rank, ed, seal, hand, live_cols, live_attr_idx = _build_attr_tables()
            self.register_buffer("center_attr", center, persistent=False)
            self.register_buffer("boss_attr", boss, persistent=False)
            self.register_buffer("tag_attr", tag, persistent=False)
            self.register_buffer("rank_attr", rank, persistent=False)
            self.register_buffer("ed_attr", ed, persistent=False)
            self.register_buffer("seal_attr", seal, persistent=False)
            self.register_buffer("hand_attr", hand, persistent=False)
            self.register_buffer("live_cols", torch.tensor(live_cols, dtype=torch.long), persistent=False)
            self.register_buffer("live_attr_idx", torch.tensor(live_attr_idx, dtype=torch.long), persistent=False)
            self.attr_w = nn.Parameter(torch.zeros(heads, N_ATTR))

    def _pair_term(self, t_gi, t_rank, t_suit, t_sel, t_jslot, not_self):
        ri, rj = t_rank[:, :, None], t_rank[:, None, :]
        has_r = (ri >= 2) & (rj >= 2) & not_self
        same_rank = has_r & (ri == rj)
        rdiff = (ri - rj).abs()
        rank_diff_1 = has_r & ((rdiff == 1) | (rdiff == 12))
        rank_diff_2 = has_r & ((rdiff == 2) | (rdiff == 11))

        si, sj = t_suit[:, :, None], t_suit[:, None, :]
        has_s = (si > 0) & (sj > 0) & not_self
        same_suit = has_s & ((si == sj) | (si == 5) | (sj == 5))

        both_sel = t_sel[:, :, None] & t_sel[:, None, :] & not_self

        ji, jj = t_jslot[:, :, None], t_jslot[:, None, :]
        both_j = (ji >= 0) & (jj >= 0)
        joker_left = both_j & (ji < jj)
        joker_adj = both_j & (jj == ji + 1)

        rels = torch.stack([
            same_rank, same_suit, rank_diff_1, rank_diff_2, both_sel, joker_left, joker_adj,
        ], dim=-1).to(self.rel_w.dtype)
        bias = torch.einsum("blir,rh->bhli", rels, self.rel_w)
        gp_idx = (t_gi[:, :, None] * self.n_tg + t_gi[:, None, :]).clamp(0, self.n_tg * self.n_tg - 1)
        return bias + self.gp_emb(gp_idx).permute(0, 3, 1, 2)

    def _attr_term(self, cid, rank, suit, ed, seal, h_id, fc, is_card, is_tag, tag_id, boss_cur, boss_next, not_self):
        Bn, Lc = cid.shape
        dev, dt = self.attr_w.device, self.attr_w.dtype
        # Card / entity slots (length Lc = L - 4)
        a_c = (self.center_attr[cid] + self.rank_attr[rank] + self.ed_attr[ed] + self.seal_attr[seal]
               + self.hand_attr[h_id.clamp(0, 12)] * (h_id >= 0)[..., None])
        # Add live card obs bits (is_face, suits w/ Smeared+Wild, fib/even/odd/hack, idol/mail/ancient/castle_match)
        is_play_card = is_card & (rank >= 2)
        live_vals = (fc[..., self.live_cols] > 0.5).to(a_c.dtype) * is_play_card[..., None].to(a_c.dtype)
        a_c = a_c.scatter_add(-1, self.live_attr_idx.view(1, 1, -1).expand(Bn, Lc, -1), live_vals)
        a_c = a_c * is_card[..., None].to(a_c.dtype)
        a_c = torch.where(is_tag[..., None], self.tag_attr[tag_id], a_c)
        # Prefix 4 tokens: [readout, glob, blind(bosses), deck]
        a_pre = a_c.new_zeros(Bn, 4, N_ATTR)
        a_pre[:, 2] = self.boss_attr[boss_cur] + self.boss_attr[boss_next]
        A = torch.cat([a_pre, a_c], dim=1).clamp(0.0, 1.0).to(dt)
        bias = torch.einsum("blf,hf,bmf->bhlm", A, self.attr_w, A)
        return bias * not_self[:, None, :, :].to(dt)

    def forward(self, t_gi, t_rank, t_suit, t_sel, t_jslot, attr_inputs=None):
        """Returns (B, H, L, L) float bias."""
        L = t_gi.shape[1]
        not_self = ~torch.eye(L, dtype=torch.bool, device=t_gi.device)[None]
        bias = None
        if self.use_pair:
            bias = self._pair_term(t_gi, t_rank, t_suit, t_sel, t_jslot, not_self)
        if self.use_attr and attr_inputs is not None:
            ab = self._attr_term(*attr_inputs, not_self)
            bias = ab if bias is None else bias + ab
        return bias
