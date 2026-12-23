"""Entity encoder: builds the model's center embedding rows (jokers, tarots, spectrals, planets, vouchers, packs,
enhancements) from the semantic spec instead of a free row per id.

    row(e) = Enc(tokens(e)) [+ graph attention over the metagraph] + dropout_row(base[e])

- tokens(e) (semantic_spec.entity_tokens): one token per slot of the entry, each a learned role embedding plus a bag of
  concept embeddings (a vocab ref such as suit:Hearts or rank:9) or a piecewise-linear encoding (PLE) of a number.
- Concepts that the playing-card tokens also use read the trunk's own tables, so both paths train them: suit, rank,
  edition, seal, hand_emb (hand types), the center table's enhancement rows (m_*, c_base) and, for `produces` targets,
  the center / tag / boss rows of the produced entity. These shared reads use the per-id `base` table, never encoder
  output, so there is no recursion. Every other concept (timing, effect, condition kind, per count, rarity, ...) has a
  row in the encoder's own table.
- Set encoder: 1-2 pre-LN self-attention layers over the entry's tokens, attention-pooled by a learned query, then
  Linear + LayerNorm (unit-variance rows, the scale of the trunk's other embedding tables).
- Graph (optional): 1-2 attention layers over the encoded entities, bias = alpha_h * log1p(metagraph weight), masked
  to metagraph neighbours (and self).
- Per-id residual: base[e] (zero-initialised here) with row dropout (whole rows, rate id_dropout, training only).
  Held-out entities (holdout=...) never get their residual: they are seen only through their spec.

The table is computed once per trunk forward (a forward pre-hook) and cached in eval mode. Live values (Ancient's suit,
counters, Oops) are not here: they stay per-state trunk inputs.

    enc = attach_entity_encoder(trunk, mode="set+graph", id_dropout=0.1)
"""
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .. import semantic_spec as S
from ..env import IDS

ENCODED_FAMILIES = ("joker", "tarot", "spectral", "planet", "voucher", "booster", "card_mod")
SUIT_ROW = {"Spades": 1, "Hearts": 2, "Clubs": 3, "Diamonds": 4}          # obs suit id = sim Suit index + 1
RANK_ROW = {**{str(r): r for r in range(2, 11)}, "J": 11, "Q": 12, "K": 13, "A": 14}   # obs rank id = Rank value
HAND_ROW = {h: i for i, h in enumerate(["Flush Five", "Flush House", "Five of a Kind", "Straight Flush",
                                        "Four of a Kind", "Full House", "Flush", "Straight", "Three of a Kind",
                                        "Two Pair", "Pair", "High Card"])}   # sim HandType index (hand_emb rows)
N_PLE = 16


def ple(x, edges):
    """Piecewise-linear encoding of x (any shape) on symlog(x) against bin edges (len K + 1) -> (..., K)."""
    s = torch.sign(x) * torch.log1p(x.abs())
    lo, hi = edges[:-1], edges[1:]
    return ((s[..., None] - lo) / (hi - lo)).clamp(0, 1)


class _Tables:
    """Where each concept's embedding comes from: ("own", i) or (trunk table name, row)."""

    def __init__(self):
        self.own = {}

    def source(self, concept):
        sec, _, val = concept.partition(":")
        if sec == "suit":
            return ("suit", SUIT_ROW[val])
        if sec == "rank":
            return ("rank", RANK_ROW[val])
        if sec == "hand":
            return ("hand_emb", HAND_ROW[val])
        if sec == "enhancement":
            return ("center", IDS["center"]["c_base" if val == "base" else f"m_{val}"] + 1)
        if sec in ("edition", "seal"):
            key = ("e_" if sec == "edition" else "s_") + val
            return (sec, S.load("card_mod")[key]["sim_id"])
        fam = S.entity_keys().get(concept)
        if fam is not None and concept in IDS["center"]:
            return ("center", IDS["center"][concept] + 1)
        if fam == "card_mod":                    # e_* / s_* entries as produce targets
            e = S.load("card_mod")[concept]
            return (e["kind"], e["sim_id"]) if e["kind"] in ("edition", "seal") else ("own", self._own(concept))
        if fam == "tag":
            return ("tag", IDS["tag"][concept] + 1)
        if fam == "boss":
            return ("boss", IDS["blind"][concept] + 1)
        return ("own", self._own(concept))

    def _own(self, concept):
        return self.own.setdefault(concept, len(self.own))


class EntityEncoder(nn.Module):
    """Spec tokens -> center embedding rows. `trunk` is the policy model whose tables are shared (not registered as a
    submodule here: its parameters stay the trunk's)."""

    SHARED = ("suit", "rank", "edition", "seal", "hand_emb", "tag", "boss")

    def __init__(self, trunk, mode="set", layers=1, graph_layers=1, heads=4, id_dropout=0.0, holdout=(),
                 ffn_mult=2):
        super().__init__()
        assert mode in ("set", "set+graph"), mode
        d = trunk.center.embedding_dim
        self.d, self.mode, self.id_dropout = d, mode, float(id_dropout)
        self.n_rows = trunk.center.num_embeddings
        keys = [k for f in ENCODED_FAMILIES for k, e in S.load(f).items() if k in IDS["center"]]
        self.keys = keys
        tabs = _Tables()
        roles, toks = {}, []                     # toks: (entity, role id, [(source, row, w)], number)
        for i, k in enumerate(keys):
            fam = S.entity_keys()[k]
            for role, bag, x in S.entity_tokens(fam, S.load(fam)[k]):
                r = roles.setdefault(role, len(roles))
                toks.append((i, r, [(*tabs.source(c), w) for c, w in bag], x))
        self.roles = list(roles)
        n_tok = np.bincount([t[0] for t in toks], minlength=len(keys))
        T = int(n_tok.max())
        slot = np.zeros(len(toks), np.int64)
        seen = np.zeros(len(keys), np.int64)
        for j, t in enumerate(toks):
            slot[j] = t[0] * T + seen[t[0]]
            seen[t[0]] += 1
        # concept index space: [own | suit | rank | edition | seal | hand_emb | tag | boss | center(base)]
        self.own = nn.Embedding(max(1, len(tabs.own)), d)
        nn.init.normal_(self.own.weight, std=1.0)
        sizes = {"own": self.own.num_embeddings, "center": self.n_rows}
        for name in self.SHARED:
            sizes[name] = getattr(trunk, name).num_embeddings if hasattr(trunk, name) else 1
        self.order = ["own", *self.SHARED, "center"]
        off, o = {}, 0
        for name in self.order:
            off[name] = o
            o += sizes[name]
        ci, cs, cw = [], [], []
        for j, (_, _, bag, _) in enumerate(toks):
            for src, row, w in bag:
                ci.append(off[src] + row)
                cs.append(slot[j])
                cw.append(w)
        self.register_buffer("c_idx", torch.tensor(ci, dtype=torch.long), persistent=False)
        self.register_buffer("c_slot", torch.tensor(cs, dtype=torch.long), persistent=False)
        self.register_buffer("c_w", torch.tensor(cw, dtype=torch.float32), persistent=False)
        self.register_buffer("t_slot", torch.tensor(slot, dtype=torch.long), persistent=False)
        self.register_buffer("t_role", torch.tensor([t[1] for t in toks], dtype=torch.long), persistent=False)
        self.register_buffer("t_num", torch.tensor([t[3] if t[3] is not None else 0.0 for t in toks]),
                             persistent=False)
        self.register_buffer("t_has_num", torch.tensor([t[3] is not None for t in toks]), persistent=False)
        self.register_buffer("pad", torch.tensor(np.arange(T)[None, :] >= n_tok[:, None]), persistent=False)
        self.register_buffer("rows", torch.tensor([IDS["center"][k] + 1 for k in keys]), persistent=False)
        self.register_buffer("edges", torch.linspace(-1.0, 4.5, N_PLE + 1), persistent=False)
        hold = torch.zeros(self.n_rows, dtype=torch.bool)
        for k in holdout:
            hold[IDS["center"][k] + 1] = True
        self.register_buffer("holdout", hold, persistent=False)
        self.T = T
        self.role = nn.Embedding(len(roles), d)
        nn.init.normal_(self.role.weight, std=1.0)
        self.num = nn.Linear(N_PLE, d)
        self.in_norm = nn.LayerNorm(d)
        self.layers = nn.ModuleList([_SetLayer(d, heads, ffn_mult) for _ in range(layers)])
        self.pool_q = nn.Parameter(torch.randn(d) / math.sqrt(d))
        self.pool_kv = nn.Linear(d, 2 * d)
        self.heads = heads
        self.out = nn.Sequential(nn.Linear(d, d), nn.LayerNorm(d))
        self.graph = None
        if mode == "set+graph":
            A = torch.from_numpy(S.metagraph_adjacency(keys))
            bias = torch.log1p(A)
            bias.fill_diagonal_(float(bias.max()))
            self.register_buffer("g_bias", bias, persistent=False)
            self.register_buffer("g_mask", (A > 0) | torch.eye(len(keys), dtype=torch.bool), persistent=False)
            self.graph = nn.ModuleList([_GraphLayer(d, heads) for _ in range(graph_layers)])
        self._trunk = [trunk]                   # (a list: not a submodule)
        self._cache = None

    def concept_table(self):
        t = self._trunk[0]
        parts = [self.own.weight]
        for name in self.SHARED:
            parts.append(getattr(t, name).weight if hasattr(t, name) else self.own.weight.new_zeros(1, self.d))
        parts.append(t.center.base.weight)
        return torch.cat(parts, 0)

    def encode(self):
        """[n_encoded, d] rows (spec + graph, no per-id residual)."""
        C = self.concept_table()
        n, T, d = len(self.keys), self.T, self.d
        x = C.new_zeros(n * T, d)
        x = x.index_add(0, self.c_slot, C[self.c_idx] * self.c_w[:, None].to(C.dtype))
        tok = self.role(self.t_role) + self.num(ple(self.t_num, self.edges)) * self.t_has_num[:, None]
        x = x.index_add(0, self.t_slot, tok.to(x.dtype))
        x = self.in_norm(x.view(n, T, d))
        keymask = torch.zeros(n, 1, 1, T, dtype=x.dtype, device=x.device).masked_fill(self.pad[:, None, None], -1e9)
        for layer in self.layers:
            x = layer(x, keymask)
        H = self.heads
        k, v = self.pool_kv(x).view(n, T, 2, H, d // H).permute(2, 0, 3, 1, 4)
        q = self.pool_q.to(x.dtype).view(1, H, 1, d // H).expand(n, H, 1, d // H)
        h = F.scaled_dot_product_attention(q, k, v, attn_mask=keymask).reshape(n, d)   # attention pooling
        h = self.out(h)
        if self.graph is not None:
            for g in self.graph:
                h = g(h, self.g_bias, self.g_mask)
        return h

    def table(self):
        """The full center table: encoded rows + (dropped-out) per-id residual; other rows = base."""
        if not self.training and self._cache is not None:
            return self._cache
        base = self._trunk[0].center.base.weight
        keep = (~self.holdout).to(base.dtype)[:, None]
        if self.training and self.id_dropout > 0:
            keep = keep * (torch.rand(self.n_rows, 1, device=base.device) >= self.id_dropout).to(base.dtype) \
                / (1 - self.id_dropout)
        enc_rows = torch.zeros_like(base).index_copy(0, self.rows, self.encode().to(base.dtype))
        is_enc = torch.zeros(self.n_rows, 1, dtype=base.dtype, device=base.device).index_fill(0, self.rows, 1.0)
        out = enc_rows + base * (keep * is_enc + (1 - is_enc))
        if not self.training:
            self._cache = out = out.detach()
        return out

    def train(self, mode=True):
        self._cache = None
        return super().train(mode)


class _SetLayer(nn.Module):
    """Pre-LN self-attention + MLP over one entity's tokens (n entities, T tokens, padding masked by `keymask`)."""

    def __init__(self, d, heads, ffn_mult=2):
        super().__init__()
        self.h = heads
        self.norm1, self.norm2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.o = nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, ffn_mult * d), nn.GELU(), nn.Linear(ffn_mult * d, d))

    def forward(self, x, keymask):
        n, T, d = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(n, T, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=keymask)
        x = x + self.o(a.transpose(1, 2).reshape(n, T, d))
        return x + self.mlp(self.norm2(x))


class _GraphLayer(nn.Module):
    """Pre-LN multi-head attention over the entity set with an additive per-head bias alpha_h * log1p(A_ij), masked
    to metagraph neighbours, then an MLP."""

    def __init__(self, d, heads):
        super().__init__()
        self.h = heads
        self.norm1, self.norm2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.o = nn.Linear(d, d)
        self.alpha = nn.Parameter(torch.ones(heads))
        self.mlp = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))

    def forward(self, x, bias, mask):
        n, d = x.shape
        q, k, v = self.qkv(self.norm1(x)).view(n, 3, self.h, d // self.h).unbind(1)
        b = (self.alpha[:, None, None] * bias.to(x.dtype)).masked_fill(~mask, float("-inf"))
        a = F.scaled_dot_product_attention(q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1), attn_mask=b)
        x = x + self.o(a.transpose(0, 1).reshape(n, d))
        return x + self.mlp(self.norm2(x))


class EncodedCenter(nn.Module):
    """Drop-in for the trunk's `center` nn.Embedding: forward(ids) reads the table of the current forward pass (set by
    the trunk's pre-hook); `.weight` is that table; `base` holds the per-id rows. With encoder None it is the plain
    table, optionally with held-out ids mapped to an UNK row (`remap`)."""

    def __init__(self, base, encoder=None, remap=None):
        super().__init__()
        self.base = base
        self.encoder = encoder
        self.num_embeddings, self.embedding_dim = base.num_embeddings, base.embedding_dim
        self.register_buffer("remap", remap if remap is not None else torch.arange(base.num_embeddings),
                             persistent=False)
        self._table = None

    def refresh(self):
        self._table = self.encoder.table() if self.encoder is not None else None

    @property
    def weight(self):
        if self._table is None:
            self.refresh()
        return self._table if self._table is not None else self.base.weight

    def forward(self, ids):
        return F.embedding(self.remap[ids], self.weight)


def attach_entity_encoder(trunk, mode="set", id_dropout=0.0, holdout=(), layers=1, graph_layers=1, heads=4):
    """Replace trunk.center by an EncodedCenter. mode "none": plain per-id rows (held-out ids -> an UNK row, the
    table's last row, unused by any center); "set" / "set+graph": rows from the entity encoder. Returns the encoder
    (None for "none")."""
    base = trunk.center
    n = base.num_embeddings
    unk = n - 1
    assert unk not in [v + 1 for v in IDS["center"].values()], "no spare center row for UNK"
    if mode == "none":
        remap = torch.arange(n)
        for k in holdout:
            remap[IDS["center"][k] + 1] = unk
        trunk.center = EncodedCenter(base, None, remap)
        return None
    with torch.no_grad():
        for k in EntityEncoder.encoded_keys():
            base.weight[IDS["center"][k] + 1].zero_()   # the per-id residual starts at 0: rows start from the spec
    trunk.center = EncodedCenter(base)
    enc = EntityEncoder(trunk, mode, layers=layers, graph_layers=graph_layers, heads=heads, id_dropout=id_dropout,
                        holdout=holdout)
    trunk.center.encoder = enc
    trunk.entity_encoder = enc
    trunk.register_forward_pre_hook(lambda m, args, kwargs=None: m.center.refresh())
    return enc


def _encoded_keys():
    return [k for f in ENCODED_FAMILIES for k in S.load(f) if k in IDS["center"]]


EntityEncoder.encoded_keys = staticmethod(_encoded_keys)


def _jokers(states, layout_groups):
    """(N, slots, fields) joker block of full obs rows, or of rows that are already just the joker block."""
    o, r, c = {name: (o, r, c) for name, o, r, c in layout_groups}["jokers"]
    x = np.asarray(states)
    return (x[:, o:o + r * c] if x.shape[1] != r * c else x).reshape(len(x), r, c)


def pick_holdout(states, layout_groups, n=15, seed=0, min_frac=0.005):
    """n joker keys drawn with a fixed RNG among jokers held in >= min_frac of `states` (obs rows or joker blocks):
    the held-out set for the generalisation arm. Same states and seed -> same jokers, whatever the arm."""
    J = _jokers(states, layout_groups)
    ids = np.where(J[..., 0] > 0, J[..., 1], 0).astype(np.int64)
    jk = sorted(k for k in IDS["center"] if k.startswith("j_"))
    frac = np.array([(ids == IDS["center"][k] + 1).any(1).mean() for k in jk])
    pool = [k for k, f in zip(jk, frac) if f >= min_frac]
    rng = np.random.default_rng(seed)
    return sorted(rng.choice(pool, min(n, len(pool)), replace=False).tolist())


def holds_any(states, layout_groups, keys):
    """Boolean per state (obs rows or joker blocks): holds at least one of the jokers `keys`."""
    J = _jokers(states, layout_groups)
    rows = np.array([IDS["center"][k] + 1 for k in keys])
    return ((J[..., 0] > 0) & np.isin(J[..., 1].astype(np.int64), rows)).any(1)
