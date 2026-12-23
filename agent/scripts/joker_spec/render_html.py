"""Render the semantic spec (sim/data/*_spec.json + shared_vocab.json + spec_check.json) as a sortable, filterable
page: a table per family, the missing-links report, and the graph (entity -> concept and entity -> entity links).

    python render_html.py --out DIR      # writes DIR/index.html and DIR/data.json
    python3 sprites.py --out DIR         # (optional, needs Pillow + a local game install) DIR/sprites.png + .json

Each row carries `d`, the plain-English breakdown from describe.py (flows, chip groups, produces, live values), and
`raw`, the spec entry itself for the page's "Details / verify" section.
"""
import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
DATA = REPO / "sim" / "data"
FAMILIES = ("joker", "card_mod", "card", "tarot", "spectral", "planet", "voucher", "boss", "tag", "booster", "deck",
            "stake")
VALUE_SECTIONS = ("suit", "rank", "rankclass", "hand", "enhancement", "edition", "seal", "rarity", "cond_token")
CLAUSE_F = ("timing", "effect", "magnitude", "cond_kind", "cond_value", "probability", "per", "first_only")

sys.path.insert(0, str(REPO / "agent" / "src"))
from antezero_agent import semantic_spec as S  # noqa: E402

import loc_text  # noqa: E402
from describe import describe  # noqa: E402


def load():
    specs = {f: json.loads((DATA / f"{f}_spec.json").read_text())["entries"] for f in FAMILIES}
    vocab = {k: v for k, v in json.loads((DATA / "shared_vocab.json").read_text()).items() if not k.startswith("_")}
    p = DATA / "spec_check.json"
    check = json.loads(p.read_text()) if p.exists() else {}
    return specs, vocab, check


def build(specs, vocab, check):
    rows, nodes, edges, incoming = [], {}, [], {}
    filled = loc_text.fill_texts(specs)
    for f in FAMILIES:
        for k, e in specs[f].items():
            nodes[k] = {"id": k, "label": e.get("name", k), "fam": f}
            for x in e.get("produces", []):
                incoming.setdefault(x["target"], []).append(k)
    for f in FAMILIES:
        for k, e in specs[f].items():
            links = S.entry_links(f, e)
            prod = [{"t": x["target"], "w": x["weight"], "r": x["role"], "rule": x["rule"], "s": x["source"]}
                    for x in e.get("produces", [])]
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
            mentions = S.missing_mentions(f, e)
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
                "fam": f, "key": k, "name": e.get("name", k), "text": filled.get(k, e.get("text", "")),
                "text_raw": e.get("text", ""),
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
                "no_in": k not in incoming and not out_sem and f != "card",
                "d": describe(f, k, e, specs, vocab), "raw": e})
    g = S.metagraph()
    prof = {k: [[c, r, w] for c, (r, w) in S.concept_profile(S.entity_keys()[k], S.load(S.entity_keys()[k])[k]).items()]
             for k in S.entity_keys()}
    return {"rows": rows, "vocab": vocab, "nodes": list(nodes.values()), "edges": edges,
            "families": list(FAMILIES), "meta": {"profiles": prof, "idf": g["idf"], "produces": g["produces"]}}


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
    for js in ("graph.js", "meta.js", "panel.js"):
        (a.out / js).write_text((Path(__file__).with_name(js)).read_text())
    print(f"render: {len(d['rows'])} rows, {len(d['nodes'])} nodes, {len(d['edges'])} edges -> {a.out}")


if __name__ == "__main__":
    main()
