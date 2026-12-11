"""Pretrain the entity encoder's concept and role tables on the spec graph (CPU), and compare three relational models.

    PYTHONPATH=src python scripts/graph_pretrain.py [--widths 64,128,192] [--epochs 400]
        -> data/graph_init_<method>.pt  {d: {"concepts", "vec", "roles", "role_vec", "entities", "ent_vec"}}
           data/graph_pretrain.json     (the comparison)

Graph (spec only, no game records): nodes = the encoded entities + every concept their tokens use (an entity that
is also a concept, e.g. a joker a pack contains, is one node). Edges: one (entity, role, concept, weight) triple per
token concept (role-typed; produces.* roles are the produces links), plus the metagraph (entities sharing concepts,
IDF-weighted). Node features: text vectors (entity descriptions = text_embeddings_384_v2 rows; concept phrases =
concept_text_384.pt), PCA'd to the width.

Models (all learn node AND role vectors; the composition matches the encoder's binding, token = role * concept):
  distmult  free node vectors; score(e, r, c) = sum(e * r * c)
  compgcn   2 CompGCN layers over the graph (messages W_dir (h_u * r), inverse relations, metagraph relation);
            node vectors = layer outputs; relations updated per layer; DistMult scoring on top
  rotate    complex vectors (d/2), roles = phases; score = -|e o r - c|  (binding = rotation, not a real product:
            exported as [Re, Im] with roles cos/sin, so it initialises a product encoder only approximately)
Losses: (1) masked field: per (entity, role) token, softmax over all nodes, target = the token's concept bag;
(2+3) metagraph: per entity, softmax over entities, target = its metagraph row (shared rare concepts weigh more:
IDF), the contrastive term; (4) decodability: the composed entity vector x_e = sum_tokens role * concept must give
each token's concept back after unbinding (x_e * role) . concept, a parameter-free probe at the export width.
Held out: 15 jokers (fixed RNG seed 0): no triples, no metagraph edges; scored on reconstructing their fields from
their text vector (+ graph neighbours for compgcn: packs that contain them). Baseline: a ridge map text -> fields.
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

AGENT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AGENT / "src"))
sys.path.insert(0, str(AGENT / "scripts"))
from antezero_agent import semantic_spec as S  # noqa: E402
from antezero_agent.env import IDS  # noqa: E402
from concept_decodability import FAMS, pca, text_vectors, unit  # noqa: E402

NEIGH = ["j_bloodstone", "j_lusty_joker", "bl_head", "j_baron", "j_mime", "j_cloud_9"]


def build_graph():
    ents = [k for f in FAMS for k in S.load(f) if k in IDS["center"]]
    toks = []                                       # (entity, role, [(concept, w)])
    for f in FAMS:
        for k, e in S.load(f).items():
            if k in IDS["center"]:
                toks += [(k, r, bag) for r, bag, x in S.entity_tokens(f, e) if bag]
    concepts = sorted({c for _, _, bag in toks for c, _ in bag} - set(ents))
    nodes = ents + concepts
    roles = sorted({r for _, r, _ in toks})
    return ents, nodes, roles, toks


def holdout(ents, toks, n=15):
    single = defaultdict(int)
    for k, r, bag in toks:
        single[k] += len(bag) == 1
    pool = sorted(k for k in ents if k.startswith("j_") and single[k] >= 2)
    return sorted(np.random.default_rng(0).choice(pool, n, replace=False).tolist())


class Model(nn.Module):
    def __init__(self, kind, H0, n_roles, A, edges, d):
        super().__init__()
        self.kind, self.d = kind, d
        self.H = nn.Parameter(H0.clone())
        if kind == "rotate":
            self.theta = nn.Parameter(0.1 * torch.randn(n_roles + 1, d // 2))
        else:
            sign = torch.from_numpy(np.random.default_rng(3).choice([-1.0, 1.0], (n_roles + 1, d))).float()
            self.R = nn.Parameter(sign + 0.1 * torch.randn(n_roles + 1, d))   # VSA-style +-1 roles (+ metagraph)
        if kind == "compgcn":
            self.Wi, self.Wo, self.Ws = (nn.ModuleList([nn.Linear(d, d, bias=False) for _ in range(2)]) for _ in "ios")
            self.Wr = nn.ModuleList([nn.Linear(d, d, bias=False) for _ in range(2)])
            for m in [*self.Wi, *self.Wo, *self.Ws, *self.Wr]:
                nn.init.eye_(m.weight)
                m.weight.data += 0.01 * torch.randn_like(m.weight)
            self.src, self.dst, self.rel, self.w = edges
        self.A = A

    def forward(self):
        """(node vectors, role vectors)."""
        if self.kind != "compgcn":
            return self.H, (self.R if self.kind == "distmult" else self.theta)
        h, R = self.H, self.R
        n = len(h)
        deg_in = torch.zeros(n).index_add(0, self.dst, self.w).clamp_min(1)
        deg_out = torch.zeros(n).index_add(0, self.src, self.w).clamp_min(1)
        for l in range(2):
            msg_in = self.Wi[l](h[self.src] * R[self.rel]) * self.w[:, None]       # entity -> concept direction
            msg_out = self.Wo[l](h[self.dst] * R[self.rel]) * self.w[:, None]      # inverse
            agg = torch.zeros_like(h).index_add(0, self.dst, msg_in) / deg_in[:, None] + \
                torch.zeros_like(h).index_add(0, self.src, msg_out) / deg_out[:, None]
            h = h + torch.tanh(self.Ws[l](h) + agg) if l == 0 else self.Ws[l](h) + agg
            R = self.Wr[l](R)
        return h, R

    def bind(self, c, r):
        """token = role (*) concept: [.., d] each."""
        if self.kind != "rotate":
            return c * r
        re, im = c[..., : self.d // 2], c[..., self.d // 2:]
        cs, sn = torch.cos(r), torch.sin(r)
        return torch.cat([re * cs - im * sn, re * sn + im * cs], -1)

    def unbind(self, x, r):
        return x * r if self.kind != "rotate" else self.bind(x, -r)

    def score(self, h, R, e, r, cand):
        """[len(e), len(cand)] scores of (e, r, cand)."""
        q = self.bind(h[e], R[r])
        if self.kind == "rotate":
            return -torch.cdist(q, h[cand])
        return q @ h[cand].T


def train(kind, d, H0, roles, nodes, ents, toks, A, held, epochs, lam_meta=0.5, lam_dec=0.5, seed=0):
    torch.manual_seed(seed)
    nid = {k: i for i, k in enumerate(nodes)}
    rid = {r: i for i, r in enumerate(roles)}
    meta = len(roles)
    tr = [(k, r, bag) for k, r, bag in toks if k not in held]
    src, dst, rel, w = [], [], [], []
    for k, r, bag in tr:
        for c, wc in bag:
            src.append(nid[k]); dst.append(nid[c]); rel.append(rid[r]); w.append(wc)
    ei = [i for i, k in enumerate(ents) if k not in held]
    for a in ei:
        for b in ei:
            if a < b and A[a, b] > 0:
                src.append(a); dst.append(b); rel.append(meta); w.append(float(A[a, b]) / float(A.max()))
    edges = tuple(torch.tensor(x) for x in (src, dst, rel)) + (torch.tensor(w, dtype=torch.float32),)
    m = Model(kind, H0, len(roles), A, edges, d)
    opt = torch.optim.Adam(m.parameters(), lr=0.01)
    e_idx = torch.tensor([nid[k] for k, _, _ in tr])
    r_idx = torch.tensor([rid[r] for _, r, _ in tr])
    T = torch.zeros(len(tr), len(nodes))
    for i, (_, _, bag) in enumerate(tr):
        for c, wc in bag:
            T[i, nid[c]] += wc
    T = T / T.sum(1, keepdim=True)
    Ae = torch.from_numpy(A).float()
    keep = torch.tensor([k not in held for k in ents])
    Ae = Ae * keep[:, None] * keep[None, :]
    rows = (Ae.sum(1) > 0).nonzero().squeeze(1)
    Tm = Ae[rows] / Ae[rows].sum(1, keepdim=True)
    # (4) the composed entity vectors and their per-token targets
    ent_tok = defaultdict(list)
    for i, (k, r, bag) in enumerate(tr):
        ent_tok[k].append(i)
    E_tr = [k for k in ents if k not in held]
    M = torch.zeros(len(E_tr), len(tr))
    for j, k in enumerate(E_tr):
        M[j, ent_tok[k]] = 1
    tok_ent = torch.tensor([E_tr.index(k) for k, _, _ in tr])
    cand = torch.arange(len(nodes))
    for ep in range(epochs):
        h, R = m()
        hn = h / h.norm(dim=1, keepdim=True).clamp_min(1e-6) * np.sqrt(d)
        s = m.score(hn, R, e_idx, r_idx, cand) / np.sqrt(d)
        loss = -(T * F.log_softmax(s, 1)).sum(1).mean()                                          # (1)
        sm = m.score(hn, R, rows, torch.full((len(rows),), meta), torch.arange(len(ents))) / np.sqrt(d)
        loss = loss + lam_meta * -(Tm * F.log_softmax(sm, 1)).sum(1).mean()                      # (2) + (3)
        tokv = torch.stack([(T[i] @ hn) for i in range(0)] or [T @ hn])[0]                      # concept bag vectors
        bound = m.bind(tokv, R[r_idx])
        x = M @ bound                                                                            # composed entities
        q = m.unbind(x[tok_ent], R[r_idx])
        sd = (q @ hn.T) / d if kind != "rotate" else -torch.cdist(q, hn) / np.sqrt(d)
        loss = loss + lam_dec * -(T * F.log_softmax(sd, 1)).sum(1).mean()                        # (4)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return m, float(loss.detach())


@torch.no_grad()
def evaluate(m, d, nodes, ents, roles, toks, held, H0):
    nid = {k: i for i, k in enumerate(nodes)}
    rid = {r: i for i, r in enumerate(roles)}
    h, R = m()
    hn = h / h.norm(dim=1, keepdim=True).clamp_min(1e-6) * np.sqrt(d)
    # held-out jokers: each single-concept token, argmax over the concepts seen with that role in training
    by_role = defaultdict(set)
    for k, r, bag in toks:
        if k not in held:
            for c, _ in bag:
                by_role[r].add(nid[c])
    hit = tot = 0
    for k, r, bag in toks:
        if k in held and len(bag) == 1 and r in by_role:
            cand = torch.tensor(sorted(by_role[r]))
            s = m.score(hn, R, torch.tensor([nid[k]]), torch.tensor([rid[r]]), cand)[0]
            hit += int(cand[s.argmax()] == nid[bag[0][0]])
            tot += 1
    # role separability: the same concept under two roles -> |cos(r1 * c, r2 * c)| (lower = more separable)
    rc = defaultdict(set)
    for k, r, bag in toks:
        for c, _ in bag:
            rc[nid[c]].add(rid[r])
    cs = []
    for c, rs in rc.items():
        rs = sorted(rs)
        for i in range(len(rs)):
            for j in range(i + 1, len(rs)):
                a, b = m.bind(hn[c], R[rs[i]]), m.bind(hn[c], R[rs[j]])
                cs.append(float(F.cosine_similarity(a, b, dim=0).abs()))
    # composed entity vectors and neighbours
    ent_vec = torch.zeros(len(ents), d)
    eidx = {k: i for i, k in enumerate(ents)}
    for k, r, bag in toks:
        v = sum(w * hn[nid[c]] for c, w in bag)
        ent_vec[eidx[k]] += m.bind(v, R[rid[r]])
    U = unit(ent_vec)
    neigh = {}
    for k in NEIGH:
        if k in eidx:
            top = (U @ U[eidx[k]]).topk(5).indices.tolist()[1:]
            neigh[k] = [S.load(S.entity_keys()[ents[i]])[ents[i]].get("name", ents[i]) for i in top]
    return {"held_acc": round(hit / max(1, tot), 4), "held_n": tot, "role_sep_abs_cos": round(float(np.mean(cs)), 4),
            "neighbours": neigh}, hn, R, ent_vec


def text_baseline(H0, nodes, ents, roles, toks, held, lam=1.0):
    """Ridge text vector -> each role's concept, fitted on the other entities; held-out field accuracy."""
    nid = {k: i for i, k in enumerate(nodes)}
    X = H0[[nid[k] for k in ents]]
    eidx = {k: i for i, k in enumerate(ents)}
    by = defaultdict(list)
    for k, r, bag in toks:
        if len(bag) == 1:
            by[r].append((eidx[k], bag[0][0], k in held))
    hit = tot = 0
    for r, xs in by.items():
        trn = [(i, c) for i, c, h in xs if not h]
        tst = [(i, c) for i, c, h in xs if h]
        cls = sorted({c for _, c in trn})
        if not tst or len(cls) < 1:
            continue
        mp = {c: j for j, c in enumerate(cls)}
        Xt = X[[i for i, _ in trn]]
        Y = torch.zeros(len(trn), len(cls))
        Y[torch.arange(len(trn)), torch.tensor([mp[c] for _, c in trn])] = 1
        W = torch.linalg.solve(Xt.T @ Xt + lam * torch.eye(X.shape[1]), Xt.T @ Y)
        p = (X[[i for i, _ in tst]] @ W).argmax(1)
        for (i, c), j in zip(tst, p.tolist()):
            hit += int(cls[j] == c)
            tot += 1
    return round(hit / max(1, tot), 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--widths", default="64,128,192")
    ap.add_argument("--epochs", type=int, default=400)
    ap.add_argument("--methods", default="distmult,compgcn,rotate")
    a = ap.parse_args()
    ents, nodes, roles, toks = build_graph()
    held = set(holdout(ents, toks))
    tv, miss = text_vectors(nodes)
    assert not miss, miss[:5]
    X0 = torch.stack([tv[k] for k in nodes]).float()
    A = S.metagraph_adjacency(ents)
    report = {"held_out": sorted(held), "n_nodes": len(nodes), "n_roles": len(roles), "n_triples": len(toks)}
    outs = defaultdict(dict)
    for d in [int(x) for x in a.widths.split(",")]:
        H0 = unit(pca(X0, d)) * np.sqrt(d)
        report[f"text_ridge|{d}"] = {"held_acc": text_baseline(H0, nodes, ents, roles, toks, held)}
        print(f"d={d} text ridge baseline: held-out field acc {report[f'text_ridge|{d}']['held_acc']}", flush=True)
        for kind in a.methods.split(","):
            m, loss = train(kind, d, H0, roles, nodes, ents, toks, A, held, a.epochs)
            ev, hn, R, ent_vec = evaluate(m, d, nodes, ents, roles, toks, held, H0)
            ev["loss"] = round(loss, 4)
            report[f"{kind}|{d}"] = ev
            print(f"d={d} {kind:8s} {json.dumps(ev)}", flush=True)
            if kind == "rotate":
                th = R.detach()
                Rv = torch.cat([torch.cos(th), torch.cos(th)], 1)      # approximate real role vectors
            else:
                Rv = R.detach()
            outs[kind][d] = {"concepts": nodes, "vec": hn.detach().clone(), "roles": roles, "role_vec": Rv.clone(),
                             "entities": ents, "ent_vec": ent_vec.clone()}
    for kind, o in outs.items():
        torch.save(dict(o), AGENT / "data" / f"graph_init_{kind}.pt")
    (AGENT / "data" / "graph_pretrain.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
