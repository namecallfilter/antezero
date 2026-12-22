"""Can a linear probe read every field back out of the sum of an entity's concept tokens? Per concept-init scheme,
role binding and width (CPU, ~1 min).

    PYTHONPATH=src python scripts/concept_decodability.py [--widths 64,128,192] [--out data/decodability.json]
    ... --extra NAME=path.pt      # also score a concept table from a file ({"concepts": [...], "vec": (n, d)} per
                                  # width d, e.g. the GNN init), by its own name

Entities: synthetic, so there are enough to fit probes: each takes the role set of a real encoded entity (drawn
uniformly) and, per role, a value drawn from that role's values across the real entities (single-concept tokens
only; multi-concept bags such as a pack's contents are summed in as they are, as noise). Numeric tokens are left out.
Entity vector = sum over its tokens of bind(role, concept). A ridge probe per role (one-hot targets) is fitted on 20k
entities and scored on 5k: accuracy of reading back that role's value.

Concept tables (rows = every concept the entity tokens use; entity references use the entities' text rows):
  plain     N(0, 1) (what a learned table starts as)                                                   scheme (c)
  frame     near-orthogonal: an n x d tight frame (QR of a Gaussian), rows rescaled to equal norm      scheme (b)
  text      the concept phrases' MiniLM vectors (concept_text_384.pt), centred, PCA to d               scheme (d)
  text_a.5  0.5 text + 0.5 polar(text) (the nearest matrix with orthonormal columns, i.e. whitened)     scheme (e)
  text_a0   polar(text) alone                                                                          scheme (e)
  text_reg  text after 300 Adam steps on ||E E^T - I|| (rows normalised) + ||E - E_text||              scheme (f)
Binding: add (token = role + concept; roles from the same scheme) or prod (token = role * concept, roles random
+-1: VSA/HRR-style, scheme (a)). All rows are scaled to the same norm, so only directions matter.
"""
import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

AGENT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(AGENT / "src"))
from antezero_agent import semantic_spec as S  # noqa: E402
from antezero_agent.env import IDS  # noqa: E402

FAMS = ("joker", "tarot", "spectral", "planet", "voucher", "booster", "card_mod")


def role_of(r):
    return r.split(".", 1)[1] if r[0] == "c" and r[1].isdigit() else r


def entities():
    """[(role, [(concept, w)])] per encoded entity (numeric tokens dropped; clause index kept in the role)."""
    out = []
    for f in FAMS:
        for k, e in S.load(f).items():
            if k in IDS["center"]:
                out.append([(r, bag) for r, bag, x in S.entity_tokens(f, e) if bag])
    return out


def text_vectors(concepts):
    """Raw 384-dim text vectors for every concept: phrases from concept_text_384.pt, entity refs from the v2 entity
    text tables (same encoder). Both centred on their own mean (as gen_card_embeddings does)."""
    ct = torch.load(AGENT / "data" / "concept_text_384.pt")
    ph = dict(zip(ct["concepts"], ct["concept_vec"]))
    v2 = torch.load(AGENT / "data" / "text_embeddings_384_v2.pt")
    cm = S.load("card_mod")
    out, miss = {}, []
    pm = torch.stack(list(ph.values())).mean(0)
    for c in concepts:
        if c in ph:
            out[c] = ph[c] - pm
        elif c in IDS["center"]:
            out[c] = v2["center.weight"][IDS["center"][c] + 1]
        elif c in IDS.get("tag", {}):
            out[c] = v2["tag.weight"][IDS["tag"][c] + 1]
        elif c in IDS.get("blind", {}):
            out[c] = v2["boss.weight"][IDS["blind"][c] + 1]
        elif c in cm and cm[c]["kind"] in ("edition", "seal"):
            out[c] = v2[f"{cm[c]['kind']}.weight"][cm[c]["sim_id"]]
        elif c.startswith("entity:") and c[7:] in IDS["center"]:
            out[c] = v2["center.weight"][IDS["center"][c[7:]] + 1]
        else:
            miss.append(c)
    return out, miss


def unit(E):
    return E / E.norm(dim=1, keepdim=True).clamp_min(1e-9)


def pca(X, d):
    """Centred, then PCA to d (gen_card_embeddings); with fewer rows or columns than d, a fixed random orthonormal
    map instead (as it does for widths above the encoder's)."""
    X = X - X.mean(0, keepdim=True)
    if min(X.shape) < d:
        q, _ = torch.linalg.qr(torch.from_numpy(np.random.default_rng(42).standard_normal((X.shape[1], d))).float())
        return X @ q[:, :d] if X.shape[1] >= d else X @ q.T[:X.shape[1]].T[:, :d]
    U, s, V = torch.linalg.svd(X, full_matrices=False)
    return X @ V[:d].T


def polar(E):
    U, s, Vh = torch.linalg.svd(E, full_matrices=False)
    return U @ Vh


def frame(n, d, seed):
    g = torch.from_numpy(np.random.default_rng(seed).standard_normal((max(n, d), max(n, d)))).float()
    q, _ = torch.linalg.qr(g)
    return unit(q[:n, :d])


def ortho_reg(E0, steps=300, lr=0.01, mu=1.0):
    E = E0.clone().requires_grad_(True)
    opt = torch.optim.Adam([E], lr=lr)
    n = len(E0)
    for _ in range(steps):
        U = unit(E)
        loss = ((U @ U.T - torch.eye(n)) ** 2).sum() / n + mu * ((E - E0) ** 2).sum() / n
        opt.zero_grad()
        loss.backward()
        opt.step()
    return unit(E.detach())


def offdiag(E):
    U = unit(E)
    C = (U @ U.T).abs()
    return float((C.sum() - C.diagonal().sum()) / (len(E) * (len(E) - 1)))


def make(ents, E, R, cidx, ridx, bind, n, rng):
    """n synthetic entities -> X (n, d), labels {role: (sample idx, concept idx)}."""
    by_role = defaultdict(list)
    for ent in ents:
        for r, bag in ent:
            by_role[r].append(bag)
    keys = [(r, j) for r in by_role for j in range(len(by_role[r]))]
    kid = {k: i for i, k in enumerate(keys)}
    tok = torch.stack([(R[ridx[r]] * v if bind == "prod" else R[ridx[r]] + v)
                       for r, j in keys for v in [sum(w * E[cidx[c]] for c, w in by_role[r][j])]])
    rows, cols = [], []
    lab = defaultdict(lambda: ([], []))
    for i in range(n):
        ent = ents[rng.integers(len(ents))]
        for r, _ in ent:
            j = int(rng.integers(len(by_role[r])))
            rows.append(i)
            cols.append(kid[(r, j)])
            bag = by_role[r][j]
            if len(bag) == 1:
                lab[r][0].append(i)
                lab[r][1].append(cidx[bag[0][0]])
    A = torch.sparse_coo_tensor(torch.tensor([rows, cols]), torch.ones(len(rows)), (n, len(keys)))
    return torch.sparse.mm(A, tok), lab


def probe(Xtr, ltr, Xte, lte, lam=1.0):
    mu, sd = Xtr.mean(0), Xtr.std(0).clamp_min(1e-6)
    Xtr, Xte = (Xtr - mu) / sd, (Xte - mu) / sd
    G = Xtr.T @ Xtr + lam * torch.eye(Xtr.shape[1])
    acc = {}
    for r, (i, c) in lte.items():
        it, ct = ltr.get(r, ([], []))
        if len(set(ct)) < 2 or len(i) < 20:
            continue
        cls = sorted(set(ct))
        m = {k: j for j, k in enumerate(cls)}
        Y = torch.zeros(len(it), len(cls))
        Y[torch.arange(len(it)), torch.tensor([m[x] for x in ct])] = 1
        W = torch.linalg.solve(G, Xtr[it].T @ Y)
        pred = (Xte[i] @ W).argmax(1)
        truth = torch.tensor([m.get(x, -1) for x in c])
        acc[r] = (float((pred == truth).float().mean()), len(i))
    return acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--widths", default="64,128,192")
    ap.add_argument("--ntrain", type=int, default=20000)
    ap.add_argument("--ntest", type=int, default=5000)
    ap.add_argument("--out", default=str(AGENT / "data" / "decodability.json"))
    ap.add_argument("--extra", action="append", default=[], help="NAME=path.pt with {d: {'concepts', 'vec'}}")
    a = ap.parse_args()
    torch.manual_seed(0)
    ents = entities()
    concepts = sorted({c for ent in ents for _, bag in ent for c, _ in bag})
    roles = sorted({r for ent in ents for r, _ in ent})
    cidx, ridx = {c: i for i, c in enumerate(concepts)}, {r: i for i, r in enumerate(roles)}
    tv, miss = text_vectors(concepts)
    assert not miss, miss[:10]
    T = torch.stack([tv[c] for c in concepts]).float()
    ct = torch.load(AGENT / "data" / "concept_text_384.pt")
    rt = dict(zip(ct["roles"], ct["role_vec"]))
    RT = torch.stack([rt.get(role_of(r), rt["own"]) for r in roles]).float()
    RT = RT - RT.mean(0, keepdim=True)
    # clause index: c0.* / c1.* / c2.* of the same role get the same phrase; add a small random offset so they differ
    RT = RT + 0.3 * RT.norm(dim=1, keepdim=True).mean() * unit(torch.randn(len(roles), RT.shape[1])) / np.sqrt(1)
    extra = {k: torch.load(v) for k, v in (x.split("=", 1) for x in a.extra)}
    res, neigh = {}, {}
    for d in [int(x) for x in a.widths.split(",")]:
        Td = unit(pca(T, d))
        Rtd = unit(pca(RT, d))
        tables = {"plain": unit(torch.randn(len(concepts), d)), "frame": frame(len(concepts), d, 1), "text": Td,
                  "text_a.5": unit(0.5 * Td + 0.5 * unit(polar(Td))), "text_a0": unit(polar(Td)),
                  "text_reg": ortho_reg(Td)}
        for name, X in extra.items():
            if d in X:
                m = dict(zip(X[d]["concepts"], X[d]["vec"]))
                tables[name] = unit(torch.stack([m.get(c, Td[cidx[c]]) for c in concepts]).float())
        roles_add = {"plain": unit(torch.randn(len(roles), d)), "frame": frame(len(roles), d, 2)}
        sign = torch.from_numpy(np.random.default_rng(3).choice([-1.0, 1.0], (len(roles), d))).float()
        for name, E in tables.items():
            E = E * np.sqrt(d)
            for bind in ("add", "prod"):
                R = sign if bind == "prod" else roles_add.get(name, Rtd) * np.sqrt(d)
                if name in extra and "role_vec" in extra[name][d]:        # learned roles (graph init)
                    rm = dict(zip(extra[name][d]["roles"], extra[name][d]["role_vec"]))
                    RL = torch.stack([rm.get(r, sign[i]) for i, r in enumerate(roles)]).float()
                    R = RL / RL.pow(2).mean(1, keepdim=True).sqrt() if bind == "prod" else unit(RL) * np.sqrt(d)
                rng = np.random.default_rng(7)
                Xtr, ltr = make(ents, E, R, cidx, ridx, bind, a.ntrain, rng)
                Xte, lte = make(ents, E, R, cidx, ridx, bind, a.ntest, rng)
                acc = probe(Xtr, ltr, Xte, lte)
                tot = sum(n for _, n in acc.values())
                mean = sum(v * n for v, n in acc.values()) / tot
                pick = {k: round(acc[k][0], 3) for k in ("c0.timing", "c0.effect", "c0.cond_kind", "c0.cond_value",
                                                         "c0.per_filter", "rarity", "scale.on", "c1.effect")
                        if k in acc}
                res[f"{name}|{bind}|{d}"] = {"mean": round(mean, 4), "offdiag_cos": round(offdiag(E), 4),
                                             "fields": pick, "n_fields": len(acc)}
                print(f"d={d:3d} {name:9s} {bind:4s} mean {mean:.3f}  |cos| {offdiag(E):.3f}  {pick}", flush=True)
            if name.startswith("text") or name in extra:
                U = unit(E)
                h = cidx["suit:Hearts"]
                top = (U @ U[h]).topk(6).indices.tolist()[1:]
                neigh[f"{name}|{d}"] = [concepts[i] for i in top]
    Path(a.out).write_text(json.dumps({"results": res, "hearts_neighbours": neigh, "n_concepts": len(concepts),
                                       "n_roles": len(roles)}, indent=1))
    for k, v in neigh.items():
        print("Hearts neighbours", k, v)


if __name__ == "__main__":
    main()
