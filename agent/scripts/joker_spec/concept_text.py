"""Text embeddings of every shared concept and role, for the entity encoder's initial concept tables.

    python concept_text.py              # writes shared_vocab.json["_phrase"] and agent/data/concept_text_384.pt
    python concept_text.py --check      # compare the encoder against text_embeddings_384_v2.pt (same pipeline?)

Phrases: one short descriptive phrase per vocab value ("Hearts suit", "King card", "times Mult", "When a card
scores") and per token role ("condition value", "target"), generated from the vocab and describe.py's templates and
stored in shared_vocab.json under "_phrase" ({section: {value: phrase}}, roles under "role"); a phrase already there
is kept, so hand edits survive regeneration.

Encoder: the pipeline of RLBalatro/tools/gen_card_embeddings.py (text_embeddings_*_v2.pt): sentence-transformers
all-MiniLM-L6-v2, mean pooling over the tokens + L2 normalisation (here through transformers directly). The file keeps
the raw 384-dim unit vectors; the model side centres them, projects to its width (PCA, as gen_card_embeddings does)
and scales them (entity_encoder.text_init).
"""
import argparse
import json
import os
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
DATA = REPO / "sim" / "data"
OUT = REPO / "agent" / "data" / "concept_text_384.pt"
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "agent" / "src"))
MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RANKN = {"J": "Jack", "Q": "Queen", "K": "King", "A": "Ace", "T": "10"}
ROLE = {"timing": "when it triggers", "effect": "effect", "cond_kind": "condition", "cond_value": "condition value",
        "cond_num": "condition number", "magnitude": "amount", "probability": "chance probability",
        "flag": "flag", "per_count": "counts per", "per_zone": "counted where", "per_filter": "counted cards",
        "per_step": "count step", "scale.on": "scales up when", "scale.on_value": "scales up on", "scale.on_num":
        "scale trigger number", "scale.step": "scale step", "scale.reset": "resets when", "scale.flag": "scale flag",
        "scale.down_on": "scales down when", "scale.down_step": "scale down step", "copy": "copies another joker",
        "economy": "money", "rarity": "rarity", "pack_kind": "booster pack kind", "order.pass": "scoring pass",
        "order.op": "scoring operation", "order.at_blind": "acts at blind select", "order.special": "special ability",
        "kind": "kind of card modifier", "own": "its own identity", "voucher.effect": "voucher effect",
        "voucher.resource": "voucher changes", "voucher.magnitude": "voucher amount", "cost": "shop cost",
        "tier": "voucher tier", "level_chips": "chips per level", "level_mult": "mult per level",
        "pack_choose": "cards to choose", "pack_extra": "cards in the pack", "targets_max": "cards it can target",
        "compat": "sticker compatibility"}


EXTRA = {  # concepts the encoder reads that are not vocab values (exact concept ids)
    "flag:compat_blueprint": "can be copied by Blueprint", "flag:compat_eternal": "can be Eternal",
    "flag:compat_perishable": "can be Perishable", "flag:decay": "expires when it runs out",
    "flag:first_only": "first time only", "flag:oops_scaled": "chance doubled by Oops! All 6s",
    "m_base": "plain card with no enhancement"}


def phrase(sec, v, desc):
    import describe as Dsc
    d = desc.split(" (")[0] if isinstance(desc, str) else str(v)
    if sec == "suit":
        return f"{v} suit"
    if sec == "rank":
        return f"{RANKN.get(v, v)} card"
    if sec == "rankclass":
        return {"face": "face card", "even": "even rank card", "odd": "odd rank card", "fib": "Fibonacci rank card",
                "hack": "low rank card 2 to 5", "numbered": "numbered card", "ace": "Ace card"}.get(v, d)
    if sec == "hand":
        return f"{v} poker hand"
    if sec == "enhancement":
        return "plain card with no enhancement" if v == "base" else f"{d} card enhancement"
    if sec == "edition":
        return f"{d} edition"
    if sec == "seal":
        return d
    if sec == "rarity":
        return f"{d} rarity joker"
    if sec == "timing":
        return Dsc.WHEN.get(v, d)
    if sec == "effect":
        t = Dsc.EFFECT.get(v, (None, None))[1]
        if t:
            t = (t.replace("{m} ", "").replace("{m}", "").replace("{v} ", "").replace(" {v}", "").replace("{v}", "")
                 .replace("{s} ", "").replace("random ", "").strip())
            t = t.replace("+$", "plus money ").replace("$", "money ").replace("+", "plus ").replace("×", "times ")
            return " ".join(t.split())
        return d
    if sec == "cond_kind":
        return f"if {d}"
    if sec in ("per_count", "per_zone"):
        return f"counting {d}"
    if sec == "scale_on":
        return f"grows on {d}"
    if sec == "reset":
        return f"resets {d}"
    if sec == "flag":
        return d.replace("_", " ")
    return d.replace("_", " ")


def phrases(vocab):
    """{section: {value: phrase}} for every vocab value, + {"role": {role: phrase}}; existing ones kept."""
    old = vocab.get("_phrase", {})
    out = {}
    for sec, vals in vocab.items():
        if sec.startswith("_") or not isinstance(vals, dict):
            continue
        out[sec] = {v: old.get(sec, {}).get(v) or phrase(sec, v, d) for v, d in vals.items()}
    roles = {}
    for r, t in ROLE.items():
        roles[r] = old.get("role", {}).get(r) or t
    for r in ("condition_value", "contains", "converts_to", "copies", "creates", "destroys", "disables", "edition",
              "enhancement", "levels", "modifies", "requires", "seal", "unlocks", "rerolls", "levels_down",
              "condition"):
        roles[f"produces.{r}"] = old.get("role", {}).get(f"produces.{r}") or \
            vocab["produce_role"].get(r, r).replace("_", " ")
    out["role"] = roles
    out["extra"] = {k: old.get("extra", {}).get(k) or t for k, t in EXTRA.items()}
    return out


@torch.no_grad()
def encode(texts, bs=64):
    """all-MiniLM-L6-v2 sentence embeddings (mean pooling + L2 norm), offline from the local HF cache."""
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from transformers import AutoModel, AutoTokenizer
    tok, m = AutoTokenizer.from_pretrained(MODEL), AutoModel.from_pretrained(MODEL).eval()
    out = []
    for i in range(0, len(texts), bs):
        b = tok(texts[i:i + bs], padding=True, truncation=True, max_length=256, return_tensors="pt")
        h = m(**b).last_hidden_state
        mask = b["attention_mask"][..., None].float()
        out.append(torch.nn.functional.normalize((h * mask).sum(1) / mask.sum(1), dim=-1))
    return torch.cat(out)


def check():
    """Re-encode the v2 texts and compare with text_embeddings_384_v2.pt (d = 384: centred + normalised only)."""
    sys.path.insert(0, str(REPO.parents[0] / "RLBalatro" / "tools"))
    from gen_card_embeddings import entity_texts
    t = dict(entity_texts(fixed=True))
    keys = ("center", "blind", "tag", "edition", "seal", "hand_emb")
    allt = [x for k in keys for x in t[k]]
    raw = encode(allt)
    proj = raw - raw.mean(0, keepdim=True)
    proj = proj / proj.norm(dim=1, keepdim=True).clamp_min(1e-12) * 384 ** 0.5
    ref = torch.load(REPO.parents[0] / "antezero-120d" / "agent" / "data" / "text_embeddings_384_v2.pt")
    c = ref["center.weight"]
    n = min(len(t["center"]), c.shape[0])
    cos = torch.nn.functional.cosine_similarity(proj[1:n], c[1:n], dim=1)
    print(f"check vs text_embeddings_384_v2.pt center rows: cosine median {cos.median():.4f}, min {cos.min():.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if a.check:
        return check()
    vp = DATA / "shared_vocab.json"
    vocab = json.loads(vp.read_text())
    P = phrases(vocab)
    vocab["_phrase"] = P
    vp.write_text(json.dumps(vocab, indent=1, ensure_ascii=False) + "\n")
    concepts = [f"{s}:{v}" for s, vs in P.items() if s not in ("role", "extra") for v in vs] + list(P["extra"])
    roles = list(P["role"])
    ctext = [P["extra"][c] if c in P["extra"] else P[c.split(":", 1)[0]][c.split(":", 1)[1]] for c in concepts]
    vec = encode(ctext + [P["role"][r] for r in roles])
    torch.save({"model": MODEL, "concepts": concepts, "concept_vec": vec[:len(concepts)], "concept_phrase": ctext,
                "roles": roles, "role_vec": vec[len(concepts):]}, OUT)
    print(f"{len(concepts)} concepts + {len(roles)} roles -> {OUT}")


if __name__ == "__main__":
    main()
