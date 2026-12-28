"""Linked entity embeddings for the RL trainer (config ent_enc): the center rows of the encoded entities (jokers,
tarots, spectrals, planets, vouchers, packs, card modifiers) are built from the semantic spec each forward pass:

    row(e) = Enc(spec tokens of e) + drop(delta_e)

- Spec tokens (semantic_spec.entity_tokens): one per field, (role, concept bag, number). A concept is a row of the
  trunk's own tables when the card tokens also use it (suit, rank, hand_emb, edition, seal, tag, boss, and center
  rows that are not encoded, e.g. c_base) -- shared, trained by both paths -- or a row of this module's concept
  table (timing, effect, condition kind, rarity, other encoded entities as references, ...). Numbers: a
  piecewise-linear encoding (symlog bins) through a Linear.
- Encoders (ent_enc):
    sum       A  sum_tokens role (*) (bag + num)                        (bound-pair sum; VSA binding)
    rolemat   B  rho(sum_tokens W_role (bag + num)),  W_role = diag(role) + U_role V_role (rank ent_rank, U = 0)
    deepsets  C  rho(sum_tokens phi([role ; bag + num]))
    xfmr      D  tokens role (*) (bag + num) -> attention within each clause (c0.*, c1.*, the rest) -> PMA per
                 clause -> attention over the clause tokens -> PMA  (hierarchical by clause)
  rho / phi: 2-layer GELU MLPs. Output: RMS-normalised, times a learned gain at the trunk tables' scale.
- Init: concept rows = their phrase's text vector (concept_text_384.pt; entity references: text_embeddings_384_v2
  rows), centred, PCA'd to d, then the soft-orthogonality pass (text_reg, the CPU decodability test's best text
  init), at the trunk tables' scale. Roles: the sign of their phrase vector's PCA projection (+-1, a binding that
  keeps the scale); deepsets: the PCA'd phrase vector itself. The shared trunk tables keep their own init.
- delta_e: the trunk's per-id center rows, zeroed for the encoded entities (rows start from the spec); DropoutNet
  row dropout (ent_id_dropout, training passes with gradients only, no rescale); shrinkage after each optimizer
  step: delta *= 1 - lr * ent_delta_wd * min(ent_shrink_max, mean usage / usage), usage = an EMA of whether the
  row got a gradient in the step (rare entities are pulled back to their spec harder).
"""
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .. import semantic_spec as S
from ..env import IDS

KINDS = ("sum", "rolemat", "deepsets", "xfmr")
ENCODED_FAMILIES = ("joker", "tarot", "spectral", "planet", "voucher", "booster", "card_mod")
SUIT_ROW = {"Spades": 1, "Hearts": 2, "Clubs": 3, "Diamonds": 4}          # obs suit id = sim Suit index + 1
RANK_ROW = {**{str(r): r for r in range(2, 11)}, "J": 11, "Q": 12, "K": 13, "A": 14}   # obs rank id = Rank value
HAND_ROW = {h: i for i, h in enumerate(["Flush Five", "Flush House", "Five of a Kind", "Straight Flush",
                                        "Four of a Kind", "Full House", "Flush", "Straight", "Three of a Kind",
                                        "Two Pair", "Pair", "High Card"])}   # sim HandType index (hand_emb rows)
SHARED = ("suit", "rank", "edition", "seal", "hand_emb", "tag", "boss")
N_PLE = 16
DATA_DIR = Path(__file__).resolve().parents[3] / "data"


def encoded_keys(include_deck=False):
    fams = ENCODED_FAMILIES + (("deck",) if include_deck else ())
    return [k for f in fams for k in S.load(f) if k in IDS["center"]]


def role_base(r):
    """'c0.effect' -> 'effect' (the phrase key of a clause role)."""
    return r.split(".", 1)[1] if r[0] == "c" and r[1:2].isdigit() else r


def clause_of(r):
    return r.split(".", 1)[0] if r[0] == "c" and r[1:2].isdigit() else ""


def source(concept, enc):
    """("own", None) or (trunk table, row) for a concept."""
    sec, _, val = concept.partition(":")
    if sec == "suit":
        return ("suit", SUIT_ROW[val])
    if sec == "rank":
        return ("rank", RANK_ROW[val])
    if sec == "hand" and val in HAND_ROW:
        return ("hand_emb", HAND_ROW[val])
    if sec == "enhancement" and val == "base":
        return ("center", IDS["center"]["c_base"] + 1)
    if sec in ("edition", "seal"):
        e = S.load("card_mod").get(("e_" if sec == "edition" else "s_") + val)
        if e is not None:
            return (sec, e["sim_id"])
    key = val if sec == "entity" else concept
    if key in enc:
        return ("own", None)
    if key in IDS["center"]:
        return ("center", IDS["center"][key] + 1)
    fam = S.entity_keys().get(key)
    if fam == "card_mod":
        e = S.load("card_mod")[key]
        if e["kind"] in ("edition", "seal"):
            return (e["kind"], e["sim_id"])
    if fam == "tag" and key in IDS.get("tag", {}):
        return ("tag", IDS["tag"][key] + 1)
    if fam == "boss" and key in IDS.get("blind", {}):
        return ("boss", IDS["blind"][key] + 1)
    return ("own", None)


def ple(x, edges):
    s = torch.sign(x) * torch.log1p(x.abs())
    return ((s[..., None] - edges[:-1]) / (edges[1:] - edges[:-1])).clamp(0, 1)


def _unit(E):
    return E / E.norm(dim=-1, keepdim=True).clamp_min(1e-9)


def _pca(X, d, seed=42):
    X = X - X.mean(0, keepdim=True)
    if min(X.shape) < d:
        g = np.random.default_rng(seed).standard_normal((max(X.shape[1], d),) * 2)
        q, _ = torch.linalg.qr(torch.from_numpy(g).float())
        return X @ q[:X.shape[1], :d]
    _, _, V = torch.linalg.svd(X, full_matrices=False)
    return X @ V[:d].T


def ortho_steps(E0, steps=300, lr=0.01, mu=1.0):
    """text_reg: min ||U U^T - I||^2 / n + mu ||E - E0||^2 / n (U: unit rows), Adam from E0."""
    E = E0.clone().requires_grad_(True)
    opt = torch.optim.Adam([E], lr=lr)
    n = len(E0)
    with torch.enable_grad():
        for _ in range(steps):
            U = _unit(E)
            loss = ((U @ U.T - torch.eye(n)) ** 2).sum() / n + mu * ((E - E0) ** 2).sum() / n
            opt.zero_grad()
            loss.backward()
            opt.step()
    return _unit(E.detach())


def text_vectors(concepts):
    """Raw 384-d text vectors for the concepts that have one, and the role phrase vectors."""
    ct = torch.load(DATA_DIR / "concept_text_384.pt")
    ph = dict(zip(ct["concepts"], ct["concept_vec"].float()))
    pm = torch.stack(list(ph.values())).mean(0)
    v2 = torch.load(DATA_DIR / "text_embeddings_384_v2.pt")
    cm = S.load("card_mod")
    out = {}
    for c in concepts:
        key = c[7:] if c.startswith("entity:") else c
        if c in ph:
            out[c] = ph[c] - pm
        elif key in IDS["center"]:
            out[c] = v2["center.weight"][IDS["center"][key] + 1].float()
        elif key in IDS.get("tag", {}):
            out[c] = v2["tag.weight"][IDS["tag"][key] + 1].float()
        elif key in IDS.get("blind", {}):
            out[c] = v2["boss.weight"][IDS["blind"][key] + 1].float()
        elif key in cm and cm[key]["kind"] in ("edition", "seal"):
            out[c] = v2[f"{cm[key]['kind']}.weight"][cm[key]["sim_id"]].float()
    return out, {r: v.float() for r, v in zip(ct["roles"], ct["role_vec"])}


def _mlp(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.GELU(), nn.Linear(h, o))


class _Attn(nn.Module):
    """Pre-LN self-attention + MLP; mask: additive float, broadcast to (n, heads, T, T)."""

    def __init__(self, d, heads):
        super().__init__()
        self.h = heads
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.o = nn.Linear(d, d)
        self.mlp = _mlp(d, 2 * d, d)

    def forward(self, x, mask):
        n, T, d = x.shape
        q, k, v = self.qkv(self.n1(x)).view(n, T, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, attn_mask=mask.to(q.dtype))
        x = x + self.o(a.transpose(1, 2).reshape(n, T, d))
        return x + self.mlp(self.n2(x))


class _PMA(nn.Module):
    """Pooling by multi-head attention with one learned query per pooled slot (mask: additive, (n, 1, 1|G, T))."""

    def __init__(self, d, heads):
        super().__init__()
        self.h = heads
        self.q = nn.Parameter(torch.randn(d) / math.sqrt(d))
        self.kv = nn.Linear(d, 2 * d)
        self.norm = nn.LayerNorm(d)

    def forward(self, x, mask, G=1):
        n, T, d = x.shape
        k, v = self.kv(self.norm(x)).view(n, T, 2, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        q = self.q.to(x.dtype).view(1, self.h, 1, d // self.h).expand(n, self.h, G, d // self.h)
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask.to(q.dtype)).transpose(1, 2).reshape(n, G, d)


def _clause_ids(roles, t_role):
    """Per token: its clause group (0 = the entity-level fields, 1.. = c0, c1, ...)."""
    names = sorted({clause_of(r) for r in roles})
    return [names.index(clause_of(roles[r])) for r in t_role]


class _Head(nn.Module):
    """Encoder interface: forward(spec, C, R) -> [n_entities, d]. spec: the token arrays (n_ent, n_tok, t_ent,
    t_role, t_num, t_has_num, t_clause, c_idx, c_tok, c_w, edges); C: the concept table [n_concepts, d] (own rows,
    then the shared trunk tables); R: the role table [n_roles, d]. Each head owns its number projection and output
    gain (RMS norm x gain, gain initialised at the trunk tables' scale)."""

    def __init__(self, spec, d, out_std, role_scale=1.0, **_):
        super().__init__()
        self.d = d
        self.role_scale = float(role_scale)
        self.num = nn.Linear(N_PLE, d)
        with torch.no_grad():
            self.num.weight.mul_(out_std / self.num.weight.std().clamp_min(1e-9) / math.sqrt(N_PLE / 4))
            self.num.bias.zero_()
        self.gain = nn.Parameter(torch.full((d,), float(out_std)))

    def bags(self, spec, C):
        """[n_tok, d]: each token's weighted concept bag + its number's projection."""
        bag = C.new_zeros(spec.n_tok, self.d).index_add(0, spec.c_tok, C[spec.c_idx] * spec.c_w[:, None].to(C.dtype))
        return bag + self.num(ple(spec.t_num, spec.edges)).to(C.dtype) * spec.t_has_num[:, None].to(C.dtype)

    def norm(self, h):
        return h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + 1e-12) * self.gain

    def scale(self):
        return self.gain.abs().mean()


class SumEncoder(_Head):
    """A: sum_tokens role (*) (bag + num)."""

    def forward(self, spec, C, R):
        v = self.bags(spec, C)
        r = R[spec.t_role].to(v.dtype) * self.role_scale if self.role_scale != 1.0 else R[spec.t_role].to(v.dtype)
        return self.norm(v.new_zeros(spec.n_ent, self.d).index_add(0, spec.t_ent, r * v))


class RoleMatEncoder(_Head):
    """B: rho(sum_tokens W_role (bag + num)), W_role = diag(R_role) + U_role V_role (low rank, U = 0 at init)."""

    def __init__(self, spec, d, out_std, rank=16, generator=None, role_scale=1.0, **_):
        super().__init__(spec, d, out_std, role_scale=role_scale)
        nR = spec.n_roles
        self.rm_u_emb = nn.Parameter(torch.zeros(nR, d, rank))
        self.rm_v_emb = nn.Parameter(torch.randn(nR, rank, d, generator=generator) / math.sqrt(d))
        self.rho = _mlp(d, 2 * d, d)

    def forward(self, spec, C, R):
        v = self.bags(spec, C)
        n, nR, d = spec.n_ent, spec.n_roles, self.d
        agg = v.new_zeros(n * nR, d).index_add(0, spec.t_ent * nR + spec.t_role, v).view(n, nR, d)
        low = torch.einsum("nrk,rdk->nd", torch.einsum("nrd,rkd->nrk", agg, self.rm_v_emb.to(v.dtype)),
                           self.rm_u_emb.to(v.dtype))
        r = R[spec.t_role].to(v.dtype) * self.role_scale if self.role_scale != 1.0 else R[spec.t_role].to(v.dtype)
        s = v.new_zeros(n, d).index_add(0, spec.t_ent, r * v) + low
        return self.norm(s + self.rho(self.norm(s) / self.scale()))


class DeepSetsEncoder(_Head):
    """C: rho(sum_tokens phi([role ; bag + num]))."""

    def __init__(self, spec, d, out_std, **_):
        super().__init__(spec, d, out_std)
        self.phi = _mlp(2 * d, 2 * d, d)
        self.rho = _mlp(d, 2 * d, d)

    def forward(self, spec, C, R):
        v = self.bags(spec, C)
        x = torch.cat([R[spec.t_role].to(v.dtype), v], 1) / self.scale()
        p = self.phi(x)
        s = p.new_zeros(spec.n_ent, self.d).index_add(0, spec.t_ent, p)
        return self.norm(s + self.rho(self.norm(s) / self.scale()))


class XfmrEncoder(_Head):
    """D: tokens role (*) (bag + num) -> attention within each clause (c0.*, c1.*, the entity-level fields) -> PMA
    per clause (+ a clause embedding) -> attention over the entity's clause tokens -> PMA -> Linear."""

    def __init__(self, spec, d, out_std, layers=1, heads=4, role_scale=1.0, **_):
        super().__init__(spec, d, out_std, role_scale=role_scale)
        t_ent, grp = spec.t_ent.cpu().numpy(), spec.t_clause.cpu().numpy()
        n = spec.n_ent
        G = int(grp.max()) + 1
        n_tok = np.bincount(t_ent, minlength=n)
        T = int(n_tok.max())
        slot = np.zeros(len(t_ent), np.int64)
        seen = np.zeros(n, np.int64)
        for j, e in enumerate(t_ent):
            slot[j] = e * T + seen[e]
            seen[e] += 1
        gid = np.full((n, T), -1, np.int64)
        gid.reshape(-1)[slot] = grp
        pad = gid < 0
        same = (gid[:, :, None] == gid[:, None, :]) & ~pad[:, :, None] & ~pad[:, None, :]
        same |= np.eye(T, dtype=bool)[None]                                          # (padding rows: self)
        has = (gid[:, None, :] == np.arange(G)[None, :, None]).any(2)                # (n, G)
        pm = np.where(gid[:, None, :] == np.arange(G)[None, :, None], 0.0, -1e9)
        pm = np.where(has[:, :, None], pm, 0.0)                                      # (empty clause: unused)
        f = lambda a: torch.from_numpy(np.ascontiguousarray(a)).float()  # noqa: E731
        self.T, self.G = T, G
        self.register_buffer("x_slot", torch.from_numpy(slot), persistent=False)
        self.register_buffer("x_m1", f(np.where(same, 0.0, -1e9)[:, None]), persistent=False)       # (n, 1, T, T)
        self.register_buffer("x_pm", f(pm[:, None]), persistent=False)                               # (n, 1, G, T)
        self.register_buffer("x_m2q", f(np.where(has[:, None, None, :] | np.eye(G, dtype=bool)[None, None], 0.0,
                                                 -1e9)), persistent=False)                          # (n, 1, G, G)
        self.register_buffer("x_m2", f(np.where(has[:, None, None, :], 0.0, -1e9)), persistent=False)  # (n,1,1,G)
        self.in_norm = nn.LayerNorm(d)
        self.l1 = nn.ModuleList([_Attn(d, heads) for _ in range(layers)])
        self.pma1 = _PMA(d, heads)
        self.clause_emb = nn.Embedding(G, d)
        nn.init.normal_(self.clause_emb.weight, std=out_std)
        self.l2 = nn.ModuleList([_Attn(d, heads) for _ in range(layers)])
        self.pma2 = _PMA(d, heads)
        self.out = nn.Linear(d, d)

    def forward(self, spec, C, R):
        v = self.bags(spec, C)
        n, T, G, d = spec.n_ent, self.T, self.G, self.d
        sc = self.scale()
        r = R[spec.t_role].to(v.dtype) * self.role_scale if self.role_scale != 1.0 else R[spec.t_role].to(v.dtype)
        x = v.new_zeros(n * T, d).index_copy(0, self.x_slot, r * v).view(n, T, d)
        x = self.in_norm(x / sc)
        for layer in self.l1:
            x = layer(x, self.x_m1)
        c = self.pma1(x, self.x_pm, G) + self.clause_emb.weight.to(x.dtype) / sc                # (n, G, d)
        for layer in self.l2:
            c = layer(c, self.x_m2q)
        return self.norm(self.out(self.pma2(c, self.x_m2)[:, 0]))


ENCODERS = {"sum": SumEncoder, "rolemat": RoleMatEncoder, "deepsets": DeepSetsEncoder, "xfmr": XfmrEncoder}


class EntityRL(nn.Module):
    def __init__(self, trunk, base, kind, out_std, id_dropout=0.1, delta_wd=0.1, shrink_max=20.0, rank=16,
                 layers=1, heads=4, seed=0, skip_text_init=False, role_fix=False, include_deck=False):
        super().__init__()
        assert kind in KINDS, kind
        g = torch.Generator().manual_seed(seed)
        d = base.embedding_dim
        self.kind, self.d, self.n_rows = kind, d, base.num_embeddings
        self.id_dropout, self.delta_wd, self.shrink_max = float(id_dropout), float(delta_wd), float(shrink_max)
        keys = encoded_keys(include_deck=include_deck)
        enc = set(keys)
        own, roles, toks = {}, {}, []
        for i, k in enumerate(keys):
            fam = S.entity_keys()[k]
            for role, bag, x in S.entity_tokens(fam, S.load(fam)[k]):
                r = roles.setdefault(role, len(roles))
                b = []
                for c, w in bag:
                    src, row = source(c, enc)
                    if src == "own":
                        row = own.setdefault(c, len(own))
                    b.append((src, row, w))
                toks.append((i, r, b, x))
        self.keys, self.roles, self.own_concepts = keys, list(roles), list(own)
        sizes = {"own": len(own), "center": self.n_rows}
        for name in SHARED:
            sizes[name] = getattr(trunk, name).num_embeddings
        self.order = ["own", *SHARED, "center"]
        off, o = {}, 0
        for name in self.order:
            off[name] = o
            o += sizes[name]
        ci, ct_, cw = [], [], []
        for j, (_, _, bag, _) in enumerate(toks):
            for src, row, w in bag:
                ci.append(off[src] + row)
                ct_.append(j)
                cw.append(w)
        L = lambda v, dt=torch.long: torch.tensor(v, dtype=dt)  # noqa: E731
        self.n_tok, self.n_ent, self.n_roles = len(toks), len(keys), len(roles)
        self.register_buffer("c_idx", L(ci), persistent=False)
        self.register_buffer("c_tok", L(ct_), persistent=False)
        self.register_buffer("c_w", L(cw, torch.float32), persistent=False)
        self.register_buffer("t_ent", L([t[0] for t in toks]), persistent=False)
        self.register_buffer("t_role", L([t[1] for t in toks]), persistent=False)
        self.register_buffer("t_num", L([t[3] if t[3] is not None else 0.0 for t in toks], torch.float32),
                             persistent=False)
        self.register_buffer("t_has_num", L([t[3] is not None for t in toks], torch.float32), persistent=False)
        self.register_buffer("edges", torch.linspace(-1.0, 4.5, N_PLE + 1), persistent=False)
        self.register_buffer("rows", L([IDS["center"][k] + 1 for k in keys]), persistent=False)
        self.register_buffer("usage", torch.ones(len(keys)))       # EMA: share of steps the row got a gradient
        self._trunk = [trunk]                                      # (lists: not submodules)
        self._base = [base]
        self._cache = None
        self.out_std = float(out_std)
        self.role_fix = bool(role_fix)
        self._seed = int(seed)

        # tables (named *emb*: Adam's embedding group, never Muon)
        self.concept_emb = nn.Embedding(max(1, len(own)), d)
        self.role_emb = nn.Embedding(len(roles), d)
        self.register_buffer("concept_init", torch.zeros_like(self.concept_emb.weight), persistent=False)
        self.register_buffer("role_init", torch.zeros_like(self.role_emb.weight), persistent=False)
        if not skip_text_init:
            self.init_from_text(out_std=out_std, seed=seed)
        self.register_buffer("t_clause", L(_clause_ids(self.roles, [t[1] for t in toks])), persistent=False)
        rscale = (1.0 / self.out_std) if (self.role_fix and kind != "deepsets" and self.out_std > 0) else 1.0
        self.encoder = ENCODERS[kind](self, d, out_std, rank=rank, layers=layers, heads=heads, generator=g,
                                      role_scale=rscale)

    def init_from_text(self, out_std=None, seed=None):
        """Initialise concept_emb (text_reg) and role_emb (+-1 text sign, or +-out_std with role_fix, or text for deepsets)."""
        out_std = self.out_std if out_std is None else float(out_std)
        seed = self._seed if seed is None else int(seed)
        g = torch.Generator().manual_seed(seed)
        vec, rsign, rtext = self._text_init(self.d, g)
        dev, dt = self.concept_emb.weight.device, self.concept_emb.weight.dtype
        with torch.no_grad():
            self.concept_emb.weight.copy_((vec * math.sqrt(self.d) * out_std).to(device=dev, dtype=dt))
            if self.kind == "deepsets":
                r_w = rtext * math.sqrt(self.d) * out_std
            else:
                r_w = rsign * out_std if self.role_fix else rsign
            self.role_emb.weight.copy_(r_w.to(device=dev, dtype=dt))
            self.concept_init.copy_(self.concept_emb.weight)
            self.role_init.copy_(self.role_emb.weight)
        self._cache = None

    def _text_init(self, d, g):
        tv, rv = text_vectors(self.own_concepts)
        have = [c for c in self.own_concepts if c in tv]
        V = ortho_steps(_unit(_pca(torch.stack([tv[c] for c in have]), d))) if have else torch.zeros(0, d)
        m = dict(zip(have, V))
        vec = torch.stack([m[c] if c in m else _unit(torch.randn(1, d, generator=g))[0] for c in self.own_concepts]) \
            if self.own_concepts else torch.zeros(1, d)
        R = torch.stack([rv.get(role_base(r), rv.get(r, torch.randn(384, generator=g))) for r in self.roles])
        rp = _pca(R, d)
        rp = rp + 1e-6 * torch.randn(rp.shape, generator=g)
        rsign = torch.sign(rp)
        return vec, rsign, _unit(rp)

    def concept_table(self):
        t = self._trunk[0]
        return torch.cat([self.concept_emb.weight, *[getattr(t, n).weight for n in SHARED], self._base[0].weight], 0)

    def encode(self):
        """[n_encoded, d] rows from the spec: encoder(spec arrays, concept table, role table)."""
        return self.encoder(self, self.concept_table(), self.role_emb.weight)

    def table(self):
        if not self.training and self._cache is not None:
            return self._cache
        base = self._base[0].weight
        delta = base[self.rows]
        if self.training and self.id_dropout > 0 and torch.is_grad_enabled():
            delta = delta * (torch.rand(len(self.rows), 1, device=base.device) >= self.id_dropout).to(base.dtype)
        out = base.index_copy(0, self.rows, (self.encode().to(base.dtype) + delta))
        if not self.training:
            self._cache = out = out.detach()
        return out

    def train(self, mode=True):
        self._cache = None
        return super().train(mode)

    @torch.no_grad()
    def post_step(self, lr):
        """After the optimizer step: usage EMA from this step's gradient rows; frequency-scaled delta shrinkage."""
        self._cache = None
        base = self._base[0].weight
        if base.grad is not None:
            used = (base.grad[self.rows] != 0).any(1).float()
            self.usage.mul_(0.99).add_(used, alpha=0.01)
        if self.delta_wd > 0 and lr > 0:
            u = self.usage.clamp_min(1e-6)
            inv = (u.mean() / u).clamp(max=self.shrink_max)
            base[self.rows] *= (1 - lr * self.delta_wd * inv).clamp(min=0)[:, None].to(base.dtype)

    @torch.no_grad()
    def stats(self):
        """Per-update scalars: delta / spec norm ratio (mean/max), RMS, concept & role drift from init."""
        base = self._base[0].weight
        e = self.encode().float()
        dl = base[self.rows].float()
        r = (dl.norm(dim=1) / e.norm(dim=1).clamp_min(1e-9))
        out = {"ent_delta_ratio": float(r.mean()), "ent_delta_ratio_max": float(r.max()),
               "ent_usage_min": float(self.usage.min()),
               "ent_enc_rms": float(e.pow(2).mean().sqrt()), "ent_delta_rms": float(dl.pow(2).mean().sqrt())}
        cw, c0 = self.concept_emb.weight.detach().float(), self.concept_init.float()
        if c0.abs().sum() > 0:
            out["ent_own_drift"] = float(((cw - c0).norm(dim=1) / c0.norm(dim=1).clamp_min(1e-9)).median())
            out["ent_own_cos"] = float(F.cosine_similarity(cw, c0, dim=1).mean())
        rw, r0 = self.role_emb.weight.detach().float(), self.role_init.float()
        if r0.abs().sum() > 0:
            out["ent_role_drift"] = float(((rw - r0).norm(dim=1) / r0.norm(dim=1).clamp_min(1e-9)).median())
            out["ent_role_cos"] = float(F.cosine_similarity(rw, r0, dim=1).mean())
        return out


class EncodedCenter(nn.Module):
    """Drop-in for the trunk's center nn.Embedding: rows from the entity encoder (cached in eval mode, computed once
    per Policy.forward and passed into _rows). `base` holds the per-id rows (delta for encoded entities)."""

    def __init__(self, base, encoder):
        super().__init__()
        self.base = base
        self._encoder = [encoder]   # (a list: not registered twice in state_dict; authoritative module is trunk.entity_encoder)
        self.num_embeddings, self.embedding_dim = base.num_embeddings, base.embedding_dim

    @property
    def encoder(self):
        return self._encoder[0]

    @property
    def weight(self):
        return self.encoder.table()

    def forward(self, ids):
        return F.embedding(ids, self.encoder.table())


def attach_from_mc(model, mc, skip_text_init=True):
    """Attach EntityRL from a saved model_config `mc` (used by models._make for checkpoint loading)."""
    base = model.center
    out_std = float(mc.get("ent_out_std", 0.02))
    enc = EntityRL(
        model, base, mc["ent_enc"], out_std, id_dropout=mc.get("ent_id_dropout", 0.1),
        delta_wd=mc.get("ent_delta_wd", 0.1), shrink_max=mc.get("ent_shrink_max", 20.0),
        rank=mc.get("ent_rank", 16), layers=mc.get("ent_layers", 1), heads=mc.get("ent_heads", 4),
        seed=mc.get("ent_seed", 0), skip_text_init=skip_text_init, role_fix=mc.get("ent_role_fix", False),
        include_deck=bool(mc.get("rule_tokens", False) or mc.get("rule_mode", "default") != "default"),
    ).to(base.weight.device)
    model.center = EncodedCenter(base, enc)
    model.entity_encoder = enc
    return enc


def attach(model, cfg):
    """Replace model.center by an EncodedCenter (cfg.ent_enc != 'none') or finalise one attached by _make.
    Call after the text embeddings are copied and emb_fix's rescale. Returns the encoder."""
    enc = getattr(model, "entity_encoder", None)
    role_fix = bool(getattr(cfg, "ent_role_fix", False))
    if enc is None:
        base = model.center
        out_std = float(cfg.emb_std) if getattr(cfg, "emb_fix", False) else float(base.weight.detach().std())
        enc = EntityRL(model, base, cfg.ent_enc, out_std, id_dropout=cfg.ent_id_dropout, delta_wd=cfg.ent_delta_wd,
                       shrink_max=cfg.ent_shrink_max, rank=cfg.ent_rank, layers=cfg.ent_layers, heads=cfg.ent_heads,
                       seed=cfg.seed, role_fix=role_fix,
                       include_deck=bool(getattr(cfg, "rule_tokens", False) or getattr(cfg, "rule_mode", "default") != "default")).to(base.weight.device)
        model.center = EncodedCenter(base, enc)
        model.entity_encoder = enc
    else:
        base = model.center.base
        out_std = float(cfg.emb_std) if getattr(cfg, "emb_fix", False) else float(base.weight.detach().std())
        enc.out_std = out_std
        enc.role_fix = role_fix
        enc.encoder.role_scale = (1.0 / out_std) if (role_fix and enc.kind != "deepsets" and out_std > 0) else 1.0
        enc.init_from_text(out_std=out_std, seed=cfg.seed)
    with torch.no_grad():
        base.weight[enc.rows] = 0                       # delta starts at 0: rows start from the spec
    n = sum(p.numel() for p in enc.parameters())
    print(f"entity encoder {cfg.ent_enc}: {len(enc.keys)} entities, {enc.n_tok} tokens, {len(enc.roles)} roles, "
          f"{len(enc.own_concepts)} own concepts, {n / 1e3:.0f}k params, out std {out_std:.3g}"
          + (" (role_fix)" if role_fix else ""), flush=True)
    return enc
