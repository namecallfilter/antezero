"""Loader for the semantic spec files (sim/data/<family>_spec.json + shared_vocab.json).

`family_arrays(family)` turns one family into per-entry int / float feature arrays, row-aligned to the model's
embedding tables: row = id + 1 (row 0 = none, as in the model's nn.Embedding(N + 1, d) tables) of `IDS["center"]` for
jokers, tarots, planets, spectrals and vouchers (`IDS["blind"]` / `IDS["tag"]` for bosses / tags), and the sim's enum ids for the card
modifiers (Enhancement 0-8, Edition 0-4 and Seal 0-4, 0 = none). Int features are vocab ids: 1 + the value's position
in its vocab section, 0 = none / padding. `center_arrays()` stacks the center families into one table indexed by center
id (rows of other centers are zero).
"""
import json
import math
import re
from functools import cache
from pathlib import Path

import numpy as np

from .env import IDS

DATA = Path(__file__).resolve().parents[3] / "sim" / "data"
FAMILIES = ("joker", "card_mod", "card", "tarot", "spectral", "planet", "voucher", "boss", "tag", "booster", "deck",
            "stake")
CENTER_FAMILIES = ("joker", "tarot", "spectral", "planet", "voucher", "booster", "deck")
# Families whose rows align to another id table (IDS[...]); card / stake have no id of their own.
ID_TABLE = {**{f: "center" for f in CENTER_FAMILIES}, "boss": "blind", "tag": "tag"}
MAX_CLAUSES = 3
# Sections whose values may appear in a clause's cond_value / a scale's on_value.
VALUE_SECTIONS = ("suit", "rank", "rankclass", "hand", "enhancement", "edition", "seal", "rarity", "cond_token")
N_CENTER = 300   # the model's center table has N_CENTER + 1 rows (models/policy.py)
CARD_MOD_IDS = {"enhancement": "m_", "edition": "e_", "seal": "s_"}


@cache
def vocab():
    return {k: v for k, v in json.loads((DATA / "shared_vocab.json").read_text()).items() if not k.startswith("_")}


@cache
def load(family):
    return json.loads((DATA / f"{family}_spec.json").read_text())["entries"]


@cache
def value_tokens():
    """The joint value vocabulary of cond_value / on_value (deduplicated, section order)."""
    out = []
    for s in VALUE_SECTIONS:
        out += [v for v in vocab()[s] if v not in out]
    return out


def _vid(section, value):
    if value is None:
        return 0
    return list(vocab()[section]).index(value) + 1


def _is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def validate():
    """Every vocab-typed value of every spec entry, checked against shared_vocab.json. Returns the error list."""
    V, toks, errs = vocab(), set(value_tokens()), []

    def check(where, section, value, allow_none=True):
        if value is None and allow_none:
            return
        if value not in V[section]:
            errs.append(f"{where}: {value!r} not in vocab[{section}]")

    for fam in FAMILIES:
        for key, e in load(fam).items():
            w = f"{fam}/{key}"
            if len(e.get("clauses", [])) > MAX_CLAUSES:
                errs.append(f"{w}: {len(e['clauses'])} clauses > {MAX_CLAUSES}")
            for i, c in enumerate(e.get("clauses", [])):
                check(f"{w}.clauses[{i}].timing", "timing", c["timing"], False)
                check(f"{w}.clauses[{i}].effect", "effect", c["effect"], False)
                check(f"{w}.clauses[{i}].cond_kind", "cond_kind", c["cond_kind"], False)
                errs += _check_per(f"{w}.clauses[{i}].per", c["per"])
                for v in c["cond_value"]:
                    if not (_is_num(v) or v in toks):
                        errs.append(f"{w}.clauses[{i}].cond_value: {v!r} not a vocab value")
                m = c["magnitude"]
                if isinstance(m, str):
                    check(f"{w}.clauses[{i}].magnitude", "magnitude_token", m)
                p = c["probability"]
                if p is not None and not (0 < p <= 1):
                    errs.append(f"{w}.clauses[{i}].probability: {p} not in (0, 1]")
            s = e.get("scale")
            if s:
                check(f"{w}.scale.on", "scale_on", s["on"], False)
                check(f"{w}.scale.reset", "reset", s["reset"])
                if not _is_num(s["step"]):
                    check(f"{w}.scale.step", "magnitude_token", s["step"])
                check(f"{w}.scale.down_on", "scale_on", s.get("down_on"))
                for v in s["on_value"]:
                    if not (_is_num(v) or v in toks):
                        errs.append(f"{w}.scale.on_value: {v!r} not a vocab value")
            for f, sec in (("copy", "copy"), ("economy", "economy"), ("rarity", "rarity"), ("kind", "card_mod_kind"),
                           ("pack_kind", "pack_kind")):
                check(f"{w}.{f}", sec, e.get(f))
            for f, sec in (("pass", "order_pass"), ("op", "order_op"), ("at_blind", "order_at_blind"),
                           ("special", "order_special")):
                check(f"{w}.order_role.{f}", sec, (e.get("order_role") or {}).get(f))
            if fam == "voucher":
                check(f"{w}.effect", "voucher_effect", e["effect"], False)
                check(f"{w}.resource", "resource", e["resource"], False)
                for x in e.get("extra_effects", []):
                    check(f"{w}.extra_effects", "voucher_effect", x["effect"], False)
                    check(f"{w}.extra_effects", "resource", x["resource"], False)
            for x in e.get("produces", []):
                check(f"{w}.produces.role", "produce_role", x["role"], False)
                if resolve(x["target"]) is None:
                    errs.append(f"{w}.produces: unknown target {x['target']!r}")
                if not 0 < x["weight"] <= 2:
                    errs.append(f"{w}.produces: weight {x['weight']} out of range")
    return errs


PER_KEYS = ("count", "zone", "filter", "step")


def _check_per(where, per):
    """`per` is None or {count: per_count, zone: per_zone, filter: [vocab refs], step: number > 0}."""
    if per is None:
        return []
    if not isinstance(per, dict) or set(per) != set(PER_KEYS):
        return [f"{where}: {per!r} is not {{{', '.join(PER_KEYS)}}}"]
    V, errs = vocab(), []
    for f, sec in (("count", "per_count"), ("zone", "per_zone")):
        if per[f] not in V[sec]:
            errs.append(f"{where}.{f}: {per[f]!r} not in vocab[{sec}]")
    for r in per["filter"]:
        if not is_ref(r):
            errs.append(f"{where}.filter: {r!r} is not a vocab ref '<section>:<value>'")
    if not (_is_num(per["step"]) and per["step"] > 0):
        errs.append(f"{where}.step: {per['step']!r} not a positive number")
    return errs


def is_ref(r):
    """'<section>:<value>' with value in shared_vocab[section]."""
    if not isinstance(r, str):
        return False
    sec, _, val = r.partition(":")
    return sec in vocab() and val in vocab()[sec]


@cache
def entity_keys():
    return {k: fam for fam in FAMILIES for k in load(fam)}


def resolve(target):
    """A produces target -> ("entity", family) / ("vocab", section) / ("concept", name), None if unknown."""
    if target in entity_keys():
        return ("entity", entity_keys()[target])
    sec, _, val = target.partition(":")
    if sec == "concept" and val in vocab()["concept"]:
        return ("concept", val)
    if sec in vocab() and val in vocab()[sec]:
        return ("vocab", sec)
    return None


def produce_edges():
    """[(source key, target, weight, role)] of every entry's `produces` list (the cross-entity links)."""
    return [(k, x["target"], x["weight"], x["role"]) for fam in FAMILIES for k, e in load(fam).items()
            for x in e.get("produces", [])]


INT_NAMES = ["timing", "effect", "cond_kind", "per_count", "per_zone"]           # per clause
FLOAT_NAMES = ["magnitude", "mag_live", "probability", "first_only", "per_step"]   # per clause
FILTER_SECTIONS = VALUE_SECTIONS + ("entity_kind",)


@cache
def ref_tokens():
    """The refs a per.filter may hold, '<section>:<value>' over FILTER_SECTIONS (the clause_per_filter columns)."""
    return [f"{s}:{v}" for s in FILTER_SECTIONS for v in vocab()[s]]
ENTRY_INT = ["scale_on", "scale_reset", "scale_down_on", "copy", "economy", "rarity", "order_pass", "order_op",
             "order_at_blind", "order_special", "card_mod_kind", "voucher_effect", "voucher_resource"]
ENTRY_FLOAT = ["scale_step", "scale_decay", "scale_down_step", "cost", "tier", "targets_min", "targets_max",
               "compat_blueprint", "compat_perishable", "compat_eternal", "level_chips", "level_mult",
               "voucher_magnitude"]


def _row_ids(family, entries):
    if family == "card_mod":
        return np.array([e["sim_id"] for e in entries.values()])
    if family not in ID_TABLE:
        return np.arange(len(entries))
    return np.array([IDS[ID_TABLE[family]][k] + 1 for k in entries])   # the model's table row (0 = none)


def family_arrays(family):
    """{"keys", "row_ids", "clause_int" [N, 3, 5], "clause_float" [N, 3, 5], "clause_values" [N, 3, n_values]
    (multi-hot of cond_value), "clause_per_filter" [N, 3, len(ref_tokens())] (multi-hot of per.filter), "entry_int" [N, len(ENTRY_INT)], "entry_float" [N, len(ENTRY_FLOAT)]}.
    For card_mod, row_ids are enum ids within each `kind` (see "kinds")."""
    entries, toks = load(family), value_tokens()
    n = len(entries)
    ci = np.zeros((n, MAX_CLAUSES, len(INT_NAMES)), np.int64)
    cf = np.zeros((n, MAX_CLAUSES, len(FLOAT_NAMES)), np.float32)
    cv = np.zeros((n, MAX_CLAUSES, len(toks)), np.float32)
    refs = {r: i for i, r in enumerate(ref_tokens())}
    pf = np.zeros((n, MAX_CLAUSES, len(refs)), np.float32)
    ei = np.zeros((n, len(ENTRY_INT)), np.int64)
    ef = np.zeros((n, len(ENTRY_FLOAT)), np.float32)
    for r, e in enumerate(entries.values()):
        for j, c in enumerate(e.get("clauses", [])):
            per = c.get("per") or {}
            ci[r, j] = [_vid("timing", c["timing"]), _vid("effect", c["effect"]), _vid("cond_kind", c["cond_kind"]),
                        _vid("per_count", per.get("count")), _vid("per_zone", per.get("zone"))]
            m = c["magnitude"]
            cf[r, j] = [m if _is_num(m) else 0.0, float(isinstance(m, str)), c["probability"] or 0.0,
                        float(bool(c.get("first_only"))), per.get("step", 0.0)]
            for x in per.get("filter", []):
                pf[r, j, refs[x]] = 1.0
            for v in c["cond_value"]:
                if not _is_num(v):
                    cv[r, j, toks.index(v)] = 1.0
        s = e.get("scale") or {}
        o = e.get("order_role") or {}
        ei[r] = [_vid("scale_on", s.get("on")), _vid("reset", s.get("reset")), _vid("scale_on", s.get("down_on")),
                 _vid("copy", e.get("copy")), _vid("economy", e.get("economy")), _vid("rarity", e.get("rarity")),
                 _vid("order_pass", o.get("pass")), _vid("order_op", o.get("op")),
                 _vid("order_at_blind", o.get("at_blind")), _vid("order_special", o.get("special")),
                 _vid("card_mod_kind", e.get("kind")), _vid("voucher_effect", e.get("effect")),
                 _vid("resource", e.get("resource"))]
        step = s.get("step")
        t = e.get("targets") or {}
        cp = e.get("compat") or {}
        ef[r] = [step if _is_num(step) else 0.0, float(bool(s.get("decay"))), s.get("down_step") or 0.0,
                 e.get("cost") or 0.0, e.get("tier") or 0.0, t.get("min", 0), t.get("max", 0),
                 float(bool(cp.get("blueprint"))), float(bool(cp.get("perishable"))), float(bool(cp.get("eternal"))),
                 e.get("level_chips") or 0.0, e.get("level_mult") or 0.0,
                 e.get("magnitude") or 0.0 if family == "voucher" else 0.0]
    out = {"keys": list(entries), "row_ids": _row_ids(family, entries), "clause_int": ci, "clause_float": cf,
           "clause_values": cv, "clause_per_filter": pf, "entry_int": ei, "entry_float": ef}
    if family == "card_mod":
        out["kinds"] = [e["kind"] for e in entries.values()]
    return out


def center_arrays():
    """The center families stacked into tables indexed like the model's center embedding: row = center id + 1, row 0 =
    none ([n_center + 1, ...]; other rows zero)."""
    n = N_CENTER + 1
    out = None
    for fam in CENTER_FAMILIES:
        a = family_arrays(fam)
        if out is None:
            out = {k: np.zeros((n, *v.shape[1:]), v.dtype) for k, v in a.items() if isinstance(v, np.ndarray)
                   and k != "row_ids"}
        for k in out:
            out[k][a["row_ids"]] = a[k]
    return out


# ---- links: every vocab ref / entity an entry points at (the bipartite graph) ---------------------------------------
KIND_OF_EFFECT = {"create_tarot": "entity_kind:tarot", "create_planet": "entity_kind:planet",
                  "create_spectral": "entity_kind:spectral", "create_last_used": "entity_kind:tarot",
                  "create_joker": "entity_kind:joker", "create_voucher": "entity_kind:voucher",
                  "create_tag": "entity_kind:tag", "create_pack": "entity_kind:booster"}
RANK_CONDS = ("card_rank", "card_rank_suit", "hand_contains_and_rank", "card_discarded_with_rank")
CARD_MOD_REF = {"m_": "enhancement", "e_": "edition", "s_": "seal"}


def value_ref(v, cond_kind=None):
    """A bare cond_value / on_value token -> its vocab ref ('rank:9', 'suit:Hearts', ...); None for numbers in
    non-rank conditions and live tokens."""
    if _is_num(v):
        return f"rank:{int(v)}" if cond_kind in RANK_CONDS and 2 <= v <= 10 else None
    if v.startswith("live:"):
        return None
    if cond_kind == "card_enhancement" and v in vocab()["enhancement"]:
        return f"enhancement:{v}"
    for s in VALUE_SECTIONS:
        if v in vocab()[s]:
            return f"{s}:{v}"
    return None


def entry_links(fam, e):
    """[(target, role, weight, dotted)]: what one entry points at. Targets are vocab refs '<section>:<value>',
    entity keys, or 'concept:<name>'. Dotted = conditional on chance or on a variable value; weight = probability."""
    out = []
    for c in e.get("clauses", []):
        p = c["probability"]
        out.append((f"timing:{c['timing']}", "timing", 1, False))
        out.append((f"effect:{c['effect']}", "effect", p or 1, p is not None))
        if c["cond_kind"] not in ("none", "self", "self_card"):
            out.append((f"cond_kind:{c['cond_kind']}", "condition", 1, False))
        role = "target" if c["timing"] == "on_use" else "debuff" if c["effect"].startswith("debuff") else "condition"
        for v in c["cond_value"]:
            r = value_ref(v, c["cond_kind"])
            if r:
                out.append((r, role, p or 1, p is not None))
        if c["effect"] in KIND_OF_EFFECT:
            out.append((KIND_OF_EFFECT[c["effect"]], "effect", p or 1, p is not None))
        per = c.get("per")
        if per:
            out.append((f"per_count:{per['count']}", "counts", 1, False))
            out.append((f"per_zone:{per['zone']}", "counts", 1, False))
            out += [(r, "counts", 1, False) for r in per["filter"]]
    if fam == "card":
        out += [(f"suit:{e['suit']}", "own", 1, False), (f"rank:{e['rank']}", "own", 1, False)]
        out += [(f"rankclass:{r}", "own", 1, False) for r in e["rankclass"]]
    if fam == "card_mod" and e["key"][2:] in vocab()[e["kind"]]:
        out.append((f"{e['kind']}:{e['key'][2:]}", "own", 1, False))
    if fam == "joker" and e.get("rarity"):
        out.append((f"rarity:{e['rarity']}", "own", 1, False))
    if fam == "booster":
        out.append((f"pack_kind:{e['pack_kind']}", "own", 1, False))
    if fam == "voucher":
        out.append((f"resource:{e['resource']}", "effect", 1, False))
        out += [(f"resource:{x['resource']}", "effect", 1, False) for x in e.get("extra_effects", [])]
    sc = e.get("scale")
    if sc:
        out.append((f"scale_on:{sc['on']}", "scales on", 1, False))
        for v in sc.get("on_value") or []:
            r = value_ref(v, sc["on"])
            if r:
                out.append((r, "scales on", 1, False))
        if sc.get("reset"):
            out.append((f"reset:{sc['reset']}", "resets on", 1, False))
    for x in e.get("produces", []):
        t, w = x["target"], x["weight"]
        dotted = w < 1 or x["role"] == "condition_value"
        out.append((t, x["role"], w, dotted))
        fam_t = entity_keys().get(t)
        if fam_t:
            out.append((f"entity_kind:{fam_t}", "produces kind", w, True))
        if fam_t == "joker":
            out.append((f"rarity:{load('joker')[t]['rarity']}", "produces rarity", w, True))
        if t[:2] in CARD_MOD_REF and fam_t == "card_mod" and t[2:] in vocab()[CARD_MOD_REF[t[:2]]]:
            out.append((f"{CARD_MOD_REF[t[:2]]}:{t[2:]}", x["role"], w, dotted))
        if fam_t == "card":
            c = load("card")[t]
            out += [(f"suit:{c['suit']}", x["role"], w, True), (f"rank:{c['rank']}", x["role"], w, True)]
    return out


# ---- the text check: game-text terms that no ref of the entry covers -------------------------------------------------
RANKCLASS_RANKS = {"face": "J Q K", "even": "10 8 6 4 2", "odd": "A 9 7 5 3", "fib": "A 2 3 5 8",
                   "hack": "2 3 4 5", "ace": "A", "numbered": "2 3 4 5 6 7 8 9 10"}
REF_IMPLIES = {"cond_token:planet": ["entity_kind:planet"], "cond_token:spectral_in_shop": ["entity_kind:spectral"],
               "cond_token:any_suit": [f"suit:{s}" for s in ("Spades", "Hearts", "Clubs", "Diamonds")],
               "cond_token:random_seal": [f"seal:{s}" for s in ("gold", "red", "blue", "purple")],
               "pack_kind:arcana": ["entity_kind:tarot"], "pack_kind:celestial": ["entity_kind:planet"],
               "pack_kind:spectral": ["entity_kind:spectral"], "rankclass:face": ["rank:J", "rank:Q", "rank:K"]}
_HANDS = sorted(["High Card", "Pair", "Two Pair", "Three of a Kind", "Straight", "Flush", "Full House",
                 "Four of a Kind", "Straight Flush", "Five of a Kind", "Flush House", "Flush Five"], key=len,
                reverse=True)
_TERMS = [(r"\b(Gold|Red|Blue|Purple) Seals?\b", lambda m: f"seal:{m[1].lower()}"),
          (r"\b(Bonus|Mult|Wild|Glass|Steel|Stone|Gold|Lucky) [Cc]ards?\b", lambda m: f"enhancement:{m[1].lower()}"),
          (r"\b(Glass|Steel|Stone|Lucky|Wild)\b", lambda m: f"enhancement:{m[1].lower()}"),
          (r"\b(Foil|Holographic|Polychrome|Negative)\b",
           lambda m: f"edition:{'holo' if m[1] == 'Holographic' else m[1].lower()}"),
          (r"\b(Common|Uncommon|Rare|Legendary)\b", lambda m: f"rarity:{m[1].lower()}"),
          (r"\b(Tarot|Planet|Spectral)s?\b", lambda m: f"entity_kind:{m[1].lower()}"),
          (r"\b(Heart|Spade|Club|Diamond)s?\b", lambda m: f"suit:{m[1]}s"),
          (r"\b(Ace|King|Queen|Jack)s?\b", lambda m: f"rank:{m[1][0]}"),
          (r"\bnines?\b", lambda m: "rank:9"),
          (r"\bEnhanced\b", lambda m: "cond_token:enhanced"),
          (r"\b[Ff]ace(?!\s+down)\b", lambda m: "rankclass:face"),
          (r"(?<![#\w$+\-X.])(10|[2-9])(?![#\w%.])(?!\s*(?:cards?|Rounds?|copies|random)\b)",
           lambda m: f"rank:{m[1]}")]


def text_mentions(text):
    """Vocab refs named in a game text: ranks (digits 2-10, Ace/King/Queen/Jack, 'nine'), 'face', suits, poker
    hands, enhancement / edition / seal names, rarities and consumable kinds. '(ex: ...)' asides are skipped."""
    t = re.sub(r"\(ex:[^)]*\)", " ", text or "")
    t = re.sub(r"\b\w+ (Stake|Tag|Deck)\b", " ", t)    # entity names ("Gold Stake", "Red Deck")
    out = set()
    for h in _HANDS:
        if h in t:
            out.add(f"hand:{h}")
            t = t.replace(h, " ")
    for rx, ref in _TERMS:
        for m in re.finditer(rx, t):
            out.add(ref(m))
        t = re.sub(rx, " ", t)
    return out


def entry_refs(fam, e):
    """Every ref an entry covers: its link targets, refs implied by them (rank classes -> ranks, produced entities ->
    their kind, ...) and its own identity (a Tarot covers 'Tarot')."""
    have = {fam and f"entity_kind:{fam}"}
    todo = [t for t, *_ in entry_links(fam, e)]
    while todo:
        t = todo.pop()
        if t in have:
            continue
        have.add(t)
        todo += REF_IMPLIES.get(t, [])
        sec, _, val = t.partition(":")
        if sec == "enhancement" and val != "base":
            todo.append("cond_token:enhanced")
        if sec == "rankclass":
            todo += [f"rank:{r}" for r in RANKCLASS_RANKS.get(val, "").split()]
        fam_t = entity_keys().get(t)
        if fam_t:
            todo.append(f"entity_kind:{fam_t}")
            todo += [t2 for t2, role, *_ in entry_links(fam_t, load(fam_t)[t]) if role == "own"]
            if fam_t == "planet":
                todo += [f"hand:{v}" for c in load("planet")[t].get("clauses", []) for v in c["cond_value"]
                         if isinstance(v, str)]
    return have


def missing_mentions(fam, e):
    """Text terms of an entry that no ref of the entry covers (sorted)."""
    return sorted(text_mentions(e.get("text")) - entry_refs(fam, e))


def all_missing_mentions():
    return {f"{fam}/{k}": m for fam in FAMILIES for k, e in load(fam).items() if (m := missing_mentions(fam, e))}


# ---- the metagraph: one-mode projection of the entity <-> concept graph ---------------------------------------------
def concept_profile(fam, e):
    """{concept ref: (role, weight)} of one entry: its non-entity link targets, strongest link per concept."""
    out = {}
    for t, role, w, _ in entry_links(fam, e):
        if t in entity_keys():
            continue
        if t not in out or w > out[t][1]:
            out[t] = (role, w)
    return out


def metagraph(sections=None, min_weight=0.0):
    """The entity graph. Two entities are linked iff they share a concept; the edge carries the shared concepts
    [{concept, role_a, role_b, weight}] and weight = sum of idf(c) * w_a * w_b, idf = log(N / df), df = summed link weight. `produces` links are
    directed entity -> entity edges with their weight. `sections` (iterable of vocab section names) restricts the
    shared concepts; None = all. Returns {"nodes", "idf", "edges", "produces"}."""
    prof = {k: concept_profile(fam, load(fam)[k]) for k, fam in entity_keys().items()}
    if sections is not None:
        sections = set(sections)
        prof = {k: {c: v for c, v in p.items() if c.partition(":")[0] in sections} for k, p in prof.items()}
    n = len(prof)
    df = {}                                  # soft document frequency: a link of weight w counts w
    for p in prof.values():
        for c, (_, w) in p.items():
            df[c] = df.get(c, 0) + w
    idf = {c: math.log(n / max(d, 1)) for c, d in df.items()}
    by_c = {}
    for k, p in prof.items():
        for c in p:
            by_c.setdefault(c, []).append(k)
    pair = {}
    for c, ks in by_c.items():
        if idf[c] <= 0:
            continue
        for i, a in enumerate(ks):
            for b in ks[i + 1:]:
                (ra, wa), (rb, wb) = prof[a][c], prof[b][c]
                pair.setdefault((a, b), []).append({"concept": c, "role_a": ra, "role_b": rb,
                                                    "weight": round(idf[c] * wa * wb, 4)})
    edges = []
    for (a, b), shared in pair.items():
        w = sum(s["weight"] for s in shared)
        if w > min_weight:
            edges.append({"a": a, "b": b, "weight": round(w, 4),
                          "shared": sorted(shared, key=lambda s: -s["weight"])})
    prod = [{"a": k, "b": x["target"], "weight": x["weight"], "role": x["role"]}
            for k, fam in entity_keys().items() for x in load(fam)[k].get("produces", [])
            if x["target"] in entity_keys()]
    return {"nodes": [{"key": k, "family": fam} for k, fam in entity_keys().items()],
            "idf": {c: round(v, 4) for c, v in sorted(idf.items())}, "edges": edges, "produces": prod}


@cache
def load_metagraph():
    """sim/data/semantic_metagraph.json (written by agent/scripts/joker_spec/gen_metagraph.py)."""
    return json.loads((DATA / "semantic_metagraph.json").read_text())


def metagraph_adjacency(keys, use_produces=True):
    """Dense [len(keys), len(keys)] float32 weights of the saved metagraph, rows / cols in `keys` order (e.g. the
    center ids' key list); produces edges add their weight (symmetrised). For an attention bias or an aux loss."""
    idx = {k: i for i, k in enumerate(keys)}
    g = load_metagraph()
    A = np.zeros((len(keys), len(keys)), np.float32)
    for x in g["edges"]:
        if x["a"] in idx and x["b"] in idx:
            A[idx[x["a"]], idx[x["b"]]] = A[idx[x["b"]], idx[x["a"]]] = x["weight"]
    if use_produces:
        for x in g["produces"]:
            if x["a"] in idx and x["b"] in idx:
                i, j = idx[x["a"]], idx[x["b"]]
                A[i, j] += x["weight"]
                A[j, i] += x["weight"]
    return A


# ---- entity tokens: one entry as a set of (role, concepts, number) tokens, for a set encoder -------------------------
NUM_FIELDS = {"cost": "cost", "tier": "tier", "level_chips": "level_chips", "level_mult": "level_mult",
              "choose": "pack_choose", "extra": "pack_extra"}


def entity_tokens(fam, e):
    """The entry as tokens [(role, [(concept, weight)], number or None)]. A concept is a vocab ref
    '<section>:<value>', an entity key, or 'flag:<name>' / 'entity:<key>' for things with no vocab section; a token's
    concepts are summed with their weights (a bag: one token per produces role, a rank class with its member ranks).
    Roles name the slot ('c0.effect', 'scale.on', 'produces.creates', ...). Live values (Ancient's suit, counters)
    appear only as their 'live:*' token; their per-state value is the trunk's input."""
    out = []

    def ref(role, r, w=1.0):
        out.append((role, _bag(r, w), None))

    def num(role, x):
        if _is_num(x):
            out.append((role, [], float(x)))

    for i, c in enumerate(e.get("clauses", [])):
        p = f"c{i}"
        ref(f"{p}.timing", f"timing:{c['timing']}")
        ref(f"{p}.effect", f"effect:{c['effect']}")
        if c["cond_kind"] != "none":
            ref(f"{p}.cond_kind", f"cond_kind:{c['cond_kind']}")
        for v in c["cond_value"]:
            r = value_ref(v, c["cond_kind"])
            if r:
                ref(f"{p}.cond_value", r)
            elif _is_num(v):
                num(f"{p}.cond_num", v)
            elif isinstance(v, str):
                ref(f"{p}.cond_value", f"cond_token:{v}")
        m = c["magnitude"]
        if isinstance(m, str):
            ref(f"{p}.magnitude", f"magnitude_token:{m}")
        num(f"{p}.magnitude", m)
        num(f"{p}.probability", c["probability"])
        if c.get("first_only"):
            ref(f"{p}.flag", "flag:first_only")
        if c.get("oops_scaled"):
            ref(f"{p}.flag", "flag:oops_scaled")
        per = c.get("per")
        if per:
            ref(f"{p}.per_count", f"per_count:{per['count']}")
            ref(f"{p}.per_zone", f"per_zone:{per['zone']}")
            for r in per["filter"]:
                ref(f"{p}.per_filter", r)
            num(f"{p}.per_step", per["step"])
    s = e.get("scale")
    if s:
        ref("scale.on", f"scale_on:{s['on']}")
        for v in s.get("on_value") or []:
            r = value_ref(v, s["on"])
            ref("scale.on_value", r) if r else num("scale.on_num", v)
        if isinstance(s["step"], str):
            ref("scale.step", f"magnitude_token:{s['step']}")
        num("scale.step", s["step"])
        if s.get("reset"):
            ref("scale.reset", f"reset:{s['reset']}")
        if s.get("decay"):
            ref("scale.flag", "flag:decay")
        if s.get("down_on"):
            ref("scale.down_on", f"scale_on:{s['down_on']}")
            num("scale.down_step", s.get("down_step"))
    for f, sec in (("copy", "copy"), ("economy", "economy"), ("rarity", "rarity"), ("pack_kind", "pack_kind")):
        if e.get(f):
            ref(f, f"{sec}:{e[f]}")
    for f, sec in (("pass", "order_pass"), ("op", "order_op"), ("at_blind", "order_at_blind"),
                   ("special", "order_special")):
        v = (e.get("order_role") or {}).get(f)
        if v:
            ref(f"order.{f}", f"{sec}:{v}")
    if fam == "card_mod":
        ref("kind", f"card_mod_kind:{e['kind']}")
        if e["key"][2:] in vocab()[e["kind"]]:
            ref("own", f"{e['kind']}:{e['key'][2:]}")
    if fam == "voucher":
        ref("voucher.effect", f"voucher_effect:{e['effect']}")
        ref("voucher.resource", f"resource:{e['resource']}")
        num("voucher.magnitude", e.get("magnitude"))
        for x in e.get("extra_effects", []):
            ref("voucher.effect", f"voucher_effect:{x['effect']}")
            ref("voucher.resource", f"resource:{x['resource']}")
    for f, role in NUM_FIELDS.items():
        num(role, e.get(f))
    num("targets_max", (e.get("targets") or {}).get("max"))
    for k, v in (e.get("compat") or {}).items():
        if v:
            ref("compat", f"flag:compat_{k}")
    by_role = {}
    for x in e.get("produces", []):
        by_role.setdefault(x["role"], []).extend(_bag(x["target"], x["weight"]))
    for role, bag in by_role.items():
        out.append((f"produces.{role}", bag, None))
    return out


def _bag(r, w=1.0):
    """A concept and the concepts it stands for: a rank class adds its member ranks (sharing 1/n of the weight), a
    playing card is its suit + rank, an entity with no table of its own (deck, stake) is 'entity:<key>'."""
    sec, _, val = r.partition(":")
    if sec == "rankclass":
        ranks = RANKCLASS_RANKS.get(val, "").split()
        return [(r, w)] + [(f"rank:{x}", w / len(ranks)) for x in ranks]
    fam = entity_keys().get(r)
    if fam == "card":
        c = load("card")[r]
        return [(f"suit:{c['suit']}", w), (f"rank:{c['rank']}", w)]
    if fam in ("deck", "stake"):
        return [(f"entity:{r}", w)]
    return [(r, w)]
