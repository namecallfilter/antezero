"""How much of the joker semantic spec do the model's joker (center) embeddings already carry?

For the text-embedding init file and trained checkpoints, fit a leave-one-out linear probe (ridge classifier on the
standardized 150 joker rows, one-hot targets, closed-form LOO) from the embedding to each spec field; compare with a
LOO majority baseline. Also: nearest neighbours of a few joker pairs, and whether the joker "Hearts" direction lines up
with the trained suit embedding of Hearts. CPU only.

    python embed_probe.py --init agent/data/text_embeddings_384_v2.pt --ckpt NAME=PATH ... --out agent/data/embed_probe.json
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "agent" / "src"))
from antezero_agent.env import IDS  # noqa: E402

SPEC = json.loads((REPO / "sim" / "data" / "joker_spec.json").read_text())["entries"]
KEYS = list(SPEC)
ROWS = [IDS["center"][k] + 1 for k in KEYS]   # the model's center table: row 0 = none, key k at id + 1
SUITS = ["Spades", "Hearts", "Clubs", "Diamonds"]
PAIRS = [("j_bloodstone", "j_lusty_joker", "j_8_ball"), ("j_baron", "j_mime", "j_shoot_the_moon")]


def c0(e, f, default="none"):
    return e["clauses"][0][f] if e["clauses"] else default


def suit_of(e):
    for c in e["clauses"]:
        if c["cond_kind"] == "card_suit":
            v = c["cond_value"][0]
            return v if v in SUITS else "variable"
    return "none"


FIELDS = {
    "timing": lambda e: c0(e, "timing"),
    "effect": lambda e: c0(e, "effect"),
    "cond_kind": lambda e: c0(e, "cond_kind"),
    "cond suit": suit_of,
    "cond rank": lambda e: str(any(c["cond_kind"] in ("card_rank", "card_rankclass") for c in e["clauses"])),
    "probabilistic": lambda e: str(any(c["probability"] is not None for c in e["clauses"])),
    "scaling": lambda e: str(e["scale"] is not None),
}


def loo_ridge(X, y, lam=10.0):
    """Leave-one-out accuracy of a ridge classifier (closed form via the hat matrix)."""
    classes = sorted(set(y))
    Y = np.array([[float(v == c) for c in classes] for v in y])
    Xs = (X - X.mean(0)) / (X.std(0) + 1e-6)
    Xa = np.hstack([Xs, np.ones((len(X), 1))])
    K = Xa @ Xa.T
    H = K @ np.linalg.solve(K + lam * np.eye(len(X)), np.eye(len(X)))
    P = H @ Y
    h = np.diag(H)[:, None]
    loo = (P - h * Y) / (1 - h)          # LOO predictions (ridge identity)
    return float(np.mean([classes[i] == v for i, v in zip(loo.argmax(1), y)]))


def loo_majority(y):
    """Share of the most common class (the accuracy of always predicting it)."""
    return max(y.count(c) for c in set(y)) / len(y)


LAMS = (1.0, 10.0, 100.0, 1000.0, 10000.0)


def best_ridge(X, y):
    """Best LOO accuracy over the lambda grid (slightly optimistic: lambda is picked on the same LOO), and its lambda."""
    return max((loo_ridge(X, y, lam), lam) for lam in LAMS)


def table(path):
    sd = torch.load(path, map_location="cpu", weights_only=False)
    sd = sd.get("model", sd)
    return {k: v.float().numpy() for k, v in sd.items() if hasattr(v, "dim") and k in ("center.weight", "suit.weight")}


def nn_report(J, keys):
    Z = J / np.linalg.norm(J, axis=1, keepdims=True)
    S = Z @ Z.T
    out = []
    for group in PAIRS:
        for a in group:
            i = keys.index(a)
            order = [j for j in np.argsort(-S[i]) if j != i]
            ranks = {b: order.index(keys.index(b)) + 1 for b in group if b != a}
            top = [SPEC[keys[j]]["name"] for j in order[:3]]
            out.append((SPEC[a]["name"], "; ".join(f"{SPEC[b]['name']} #{r} (cos {S[i, keys.index(b)]:.2f})"
                                                    for b, r in ranks.items()), ", ".join(top)))
    return out


def hearts_alignment(J, suit):
    """cos(joker Hearts direction, suit-table Hearts direction), and the same for each suit vs a permutation null."""
    by = {s: [i for i, k in enumerate(KEYS) if suit_of(SPEC[k]) == s] for s in SUITS}
    res = {}
    for s in SUITS:
        if not by[s]:
            continue
        others = [i for t in SUITS if t != s for i in by[t]]
        d = J[by[s]].mean(0) - J[others].mean(0)
        if suit is None:
            continue
        si = SUITS.index(s) + 1
        u = suit[si] - suit[[SUITS.index(t) + 1 for t in SUITS if t != s]].mean(0)
        res[s] = float(d @ u / np.linalg.norm(d) / np.linalg.norm(u))
    return res, {s: len(v) for s, v in by.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", type=Path, required=True)
    ap.add_argument("--ckpt", action="append", default=[])
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    srcs = [("init (text)", a.init)] + [tuple(x.split("=", 1)) for x in a.ckpt]
    ys = {f: [fn(SPEC[k]) for k in KEYS] for f, fn in FIELDS.items()}
    cols = ["field", "classes", "majority"] + [s for s, _ in srcs]
    acc = {f: [str(len(set(y))), f"{loo_majority(y):.2f}"] for f, y in ys.items()}
    nns, align = {}, {}
    for name, p in srcs:
        t = table(p)
        J = t["center.weight"][ROWS]
        for f, y in ys.items():
            v, lam = best_ridge(J, y)
            acc[f].append(f"{v:.2f} (lambda {lam:g})")
        nns[name] = nn_report(J, KEYS)
        align[name] = hearts_alignment(J, t.get("suit.weight"))
    rows = [[f] + v for f, v in acc.items()]
    notes = []
    J0 = table(a.init)["center.weight"][ROWS]
    for name, p in srcs[1:]:
        J = table(p)["center.weight"][ROWS]
        rel = np.linalg.norm(J - J0, axis=1) / np.linalg.norm(J0, axis=1)
        cos = np.sum(J * J0, 1) / np.linalg.norm(J, axis=1) / np.linalg.norm(J0, axis=1)
        notes.append(f"{name}: joker rows moved {np.median(rel):.1%} from the text init (median relative change; "
                     f"max {rel.max():.1%}); median cosine to the init row {np.median(cos):.3f}.")
    for name in nns:
        notes.append(f"{name} nearest neighbours: " + " | ".join(f"{a}: {r} (top 3: {t})" for a, r, t in nns[name]))
    for name, (al, n) in align.items():
        if al:
            notes.append(f"{name}: cosine between the joker suit-condition direction and the suit embedding's "
                         "direction, per suit (jokers per suit: " + ", ".join(f"{s} {n[s]}" for s in SUITS) + "): "
                         + ", ".join(f"{s} {v:+.2f}" for s, v in al.items()))
        else:
            notes.append(f"{name}: no suit table in this file (the text init has none), so no suit alignment.")
    out = {"title": "How much of the spec the joker embeddings already carry",
           "summary": "Leave-one-out linear probe (ridge classifier on standardized rows, best lambda of 1 to 10^4) from "
                      "each joker's center embedding to its spec field, over the 150 jokers; majority = always "
                      "predicting the most common class. Accuracy, higher is better.",
           "cols": cols, "rows": rows, "notes": notes}
    a.out.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
