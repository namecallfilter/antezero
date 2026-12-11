"""Render the semantic spec (sim/data/*_spec.json + shared_vocab.json + spec_check.json) as a sortable, filterable
page: a table per family, the missing-links report, and the graph (entity -> concept and entity -> entity links).

    python render_html.py --out DIR      # writes DIR/index.html and DIR/data.json
"""
import argparse
import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
DATA = REPO / "sim" / "data"
FAMILIES = ("joker", "card_mod", "card", "tarot", "spectral", "planet", "voucher", "boss", "tag", "booster", "deck",
            "stake")
VALUE_SECTIONS = ("suit", "rank", "rankclass", "hand", "enhancement", "edition", "seal", "rarity", "cond_token")
CLAUSE_F = ("timing", "effect", "magnitude", "cond_kind", "cond_value", "probability", "per", "first_only")

# text term -> concept id (for the "mentioned but not linked" check)
TERMS = [(r"\bHearts?\b", "suit:Hearts"), (r"\bSpades?\b", "suit:Spades"), (r"\bClubs?\b", "suit:Clubs"),
         (r"\bDiamonds?\b", "suit:Diamonds"), (r"\bKings?\b", "rank:K"), (r"\bQueens?\b", "rank:Q"),
         (r"\bJacks?\b", "rank:J"), (r"\bAces?\b", "rank:A"), (r"\bface cards?\b", "rankclass:face"),
         (r"\bCommon\b", "rarity:common"), (r"\bUncommon\b", "rarity:uncommon"), (r"(?<!Un)\bRare\b", "rarity:rare"),
         (r"\bLegendary\b", "rarity:legendary"), (r"\bTarot\b", "kind:tarot"), (r"\bPlanet\b", "kind:planet"),
         (r"\bSpectral\b", "kind:spectral"), (r"\bGlass\b", "enhancement:glass"), (r"\bSteel\b", "enhancement:steel"),
         (r"\bStone\b", "enhancement:stone"), (r"\bGold Cards?\b", "enhancement:gold"),
         (r"\bLucky\b", "enhancement:lucky"), (r"\bWild\b", "enhancement:wild"), (r"\bBonus\b", "enhancement:bonus"),
         (r"\bFoil\b", "edition:foil"), (r"\bHolographic\b", "edition:holo"), (r"\bPolychrome\b", "edition:polychrome"),
         (r"\bNegative\b", "edition:negative"), (r"\bGold Seal\b", "seal:gold"), (r"\bRed Seal\b", "seal:red"),
         (r"\bBlue Seal\b", "seal:blue"), (r"\bPurple Seal\b", "seal:purple")]
HANDS = ["Straight Flush", "Four of a Kind", "Full House", "Three of a Kind", "Two Pair", "Flush", "Straight",
         "Pair", "High Card", "Five of a Kind", "Flush House", "Flush Five"]
KIND_OF_EFFECT = {"create_tarot": "kind:tarot", "create_planet": "kind:planet", "create_spectral": "kind:spectral",
                  "create_last_used": "kind:tarot"}
PER_CONCEPT = {"steel_cards_in_full_deck": ["enhancement:steel"], "stone_cards_in_full_deck": ["enhancement:stone"],
               "nines_in_full_deck": ["rank:9"], "tarots_used": ["kind:tarot"], "unique_planets_used": ["kind:planet"],
               "times_hand_type_played": [], "jokers_held": ["kind:joker"]}
SCALE_CONCEPT = {"planet_used": ["kind:planet"], "glass_card_destroyed": ["enhancement:glass"],
                 "lucky_card_triggered": ["enhancement:lucky"], "face_card_destroyed": ["rankclass:face"],
                 "hand_played_without_scoring_face": ["rankclass:face"], "enhanced_card_scored": [],
                 "card_discarded_with_rank": [], "pack_skipped": [], "card_added_to_deck": []}
ENH_OF = {"m_" + x: x for x in ("bonus", "mult", "wild", "glass", "steel", "stone", "gold", "lucky")}


def load():
    specs = {f: json.loads((DATA / f"{f}_spec.json").read_text())["entries"] for f in FAMILIES}
    vocab = {k: v for k, v in json.loads((DATA / "shared_vocab.json").read_text()).items() if not k.startswith("_")}
    p = DATA / "spec_check.json"
    check = json.loads(p.read_text()) if p.exists() else {}
    return specs, vocab, check


def value_section(v, vocab):
    for s in VALUE_SECTIONS:
        if v in vocab[s]:
            return s
    return None


def concepts_of(fam, e, specs, vocab):
    """Concept ids an entry is linked to (fields + produces), for the graph and the mention check."""
    out = []   # (concept id, role, weight, dotted)
    for c in e.get("clauses", []):
        out.append((f"timing:{c['timing']}", "timing", 1, False))
        out.append((f"effect:{c['effect']}", "effect", 1, c["probability"] is not None))
        if c["cond_kind"] not in ("none", "self", "self_card"):
            out.append((f"cond_kind:{c['cond_kind']}", "condition", 1, False))
        for v in c["cond_value"]:
            if isinstance(v, str) and not v.startswith("live:"):
                s = value_section(v, vocab)
                if s:
                    out.append((f"{s}:{v}", "condition" if c["timing"] != "on_use" else "target", 1, False))
        if c["effect"] in KIND_OF_EFFECT:
            out.append((KIND_OF_EFFECT[c["effect"]], "effect", 1, False))
    if fam == "card":
        out += [(f"suit:{e['suit']}", "own", 1, False), (f"rank:{e['rank']}", "own", 1, False)]
        out += [(f"rankclass:{r}", "own", 1, False) for r in e["rankclass"]]
    if fam == "joker":
        out.append((f"rarity:{e['rarity']}", "own", 1, False))
    if fam == "booster":
        out.append((f"pack_kind:{e['pack_kind']}", "own", 1, False))
    if fam == "voucher":
        out.append((f"resource:{e['resource']}", "effect", 1, False))
    for c in e.get("clauses", []):
        for cid in PER_CONCEPT.get(c["per"], ()):
            out.append((cid, "counts", 1, False))
    sc = e.get("scale")
    if sc:
        out.append((f"scale_on:{sc['on']}", "scales on", 1, False))
        for cid in SCALE_CONCEPT.get(sc["on"], ()):
            out.append((cid, "scales on", 1, False))
        for v in sc.get("on_value") or []:
            sec = value_section(v, vocab) if isinstance(v, str) else None
            if sec:
                out.append((f"{sec}:{v}", "scales on", 1, False))
    return out


def mention_check(fam, e, links):
    text = e.get("text") or ""
    have = set()
    for t, role, w, dotted in links:
        have.add(t)
        if t.startswith(("j_",)):
            have.add("kind:joker")
        for pre, kind in (("c_", None), ("m_", "enhancement"), ("e_", "edition"), ("s_", "seal")):
            if t.startswith(pre) and kind:
                have.add(f"{kind}:{t[2:] if pre != 'e_' else t[2:]}")
    miss = []
    for rx, cid in TERMS:
        if re.search(rx, text) and cid not in have:
            miss.append(cid)
    for h in HANDS:
        if h in text and f"hand:{h}" not in have and not any(h in x and x != h and x in text for x in HANDS):
            miss.append(f"hand:{h}")
    return miss


def build(specs, vocab, check):
    fam_of = {k: f for f in FAMILIES for k in specs[f]}
    kind_of = {**{k: f"kind:{f}" for f in FAMILIES for k in specs[f]}}
    rows, nodes, edges, incoming = [], {}, [], {}
    for f in FAMILIES:
        for k, e in specs[f].items():
            nodes[k] = {"id": k, "label": e.get("name", k), "fam": f}
            for x in e.get("produces", []):
                incoming.setdefault(x["target"], []).append(k)
    for f in FAMILIES:
        for k, e in specs[f].items():
            links = concepts_of(f, e, specs, vocab)
            prod = []
            for x in e.get("produces", []):
                t = x["target"]
                dotted = x["weight"] < 1 or x["role"] == "condition_value"
                links.append((t, x["role"], x["weight"], dotted))
                prod.append({"t": t, "w": x["weight"], "r": x["role"], "rule": x["rule"], "s": x["source"]})
                if t in specs.get("joker", {}):
                    links.append((f"rarity:{specs['joker'][t]['rarity']}", "produces rarity", x["weight"], True))
                if t in fam_of:
                    links.append((kind_of[t], "produces kind", x["weight"], True))
                if t in ENH_OF:
                    links.append((f"enhancement:{ENH_OF[t]}", x["role"], x["weight"], dotted))
            merged = {}
            for t, role, w, dotted in links:      # one edge per (target, role): dotted weights add, solid ones max
                m = merged.get((t, role))
                merged[(t, role)] = (t, role, (m[2] + w if dotted else max(m[2], w)) if m else w, dotted)
            for t, role, w, dotted in merged.values():
                if t not in nodes:
                    sec, _, val = t.partition(":")
                    nodes[t] = {"id": t, "label": val or t, "fam": "concept", "sec": sec}
                edges.append([k, t, role, round(w, 4), int(dotted)])
            src = e.get("source", {})
            hand = sorted({p.split(".")[0].split("[")[0] for p, s in src.items() if s == "hand" and p != "notes"})
            auto = sorted({s for s in src.values() if s.startswith("auto:")})
            ck = check.get(f, {}).get(k)
            status = ck["status"] if ck else ("n/a" if f in ("card", "stake", "boss", "tag", "booster") else "pending")
            if ck and ck["status"] == "untestable" and any("no sim check" in u for u in ck.get("untestable", [])):
                status = "n/a"
            semantic = [p for p in src if p.startswith(("clauses", "scale", "copy"))]
            src_kind = ("hand" if any(src[p] == "hand" for p in semantic) and not any(
                src[p].startswith("auto") for p in semantic) else "mixed" if any(src[p] == "hand" for p in semantic)
                else "auto")
            if f == "card":
                src_kind = "auto"
            out_sem = [l for l in links if not l[0].startswith(("timing:",)) and l[1] != "own"]
            mentions = mention_check(f, e, links)
            extra = {x: e[x] for x in ("rarity", "cost", "tier", "requires", "targets", "copy", "economy",
                                       "level_chips", "level_mult", "dollars", "mult", "boss", "min_ante",
                                       "pack_kind", "weight", "extra", "choose", "level", "kind", "sim_id",
                                       "effect", "resource", "magnitude", "suit", "rank", "rankclass",
                                       "enhancement_gate") if e.get(x) not in (None, "", [], {})}
            if f == "voucher":
                extra.pop("effect", None)
                extra["voucher"] = f"{e['effect']} {e['resource']} {e['magnitude']}"
            if e.get("game_config"):
                extra["game config"] = e["game_config"][:120]
            if e.get("compat"):
                extra["compat"] = ", ".join(x for x, v in e["compat"].items() if v) or "none"
            if e.get("order_role"):
                extra["order role"] = ", ".join(f"{a}={b}" for a, b in e["order_role"].items())
            rows.append({
                "fam": f, "key": k, "name": e.get("name", k), "text": e.get("text", ""),
                "clauses": [{**{x: c.get(x) for x in CLAUSE_F},
                             "src": {x: src.get(f"clauses[{i}].{x}", "hand") for x in CLAUSE_F}}
                            for i, c in enumerate(e.get("clauses", []))],
                "scale": e.get("scale"), "scale_src": src.get("scale", src.get("scale.on")),
                "extra": extra, "prod": prod, "notes": e.get("notes", ""), "src": src_kind, "hand_fields": hand,
                "auto_from": auto, "conflicts": e.get("auto_conflicts", []), "status": status,
                "reasons": (ck or {}).get("reasons", []), "untestable": (ck or {}).get("untestable", []),
                "prob": (ck or {}).get("prob", []), "mentions": mentions,
                "no_out": not out_sem and f not in ("card",) and k not in ("m_base", "e_base", "s_none",
                                                                            "bl_small", "bl_big", "v_blank"),
                "no_in": k not in incoming and not out_sem and f != "card"})
    return {"rows": rows, "vocab": vocab, "nodes": list(nodes.values()), "edges": edges,
            "families": list(FAMILIES)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    specs, vocab, check = load()
    d = build(specs, vocab, check)
    for name in ("embed_probe.json",):
        p = DATA.parent.parent / "agent" / "data" / name
        if p.exists():
            d["probe"] = json.loads(p.read_text())
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "data.json").write_text(json.dumps(d, separators=(",", ":")))
    (a.out / "index.html").write_text((Path(__file__).with_name("page.html")).read_text())
    (a.out / "graph.js").write_text((Path(__file__).with_name("graph.js")).read_text())
    print(f"render: {len(d['rows'])} rows, {len(d['nodes'])} nodes, {len(d['edges'])} edges -> {a.out}")


if __name__ == "__main__":
    main()
