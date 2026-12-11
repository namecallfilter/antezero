"""Loader for the semantic spec files (sim/data/<family>_spec.json + shared_vocab.json).

`family_arrays(family)` turns one family into per-entry int / float feature arrays, row-aligned to the model's ids:
center ids (`IDS["center"]`) for jokers, tarots, planets, spectrals and vouchers, and the sim's enum ids for the card
modifiers (Enhancement 0-8, Edition 0-4 and Seal 0-4, 0 = none). Int features are vocab ids: 1 + the value's position
in its vocab section, 0 = none / padding. `center_arrays()` stacks the center families into one table indexed by center
id (rows of other centers are zero).
"""
import json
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
                check(f"{w}.clauses[{i}].per", "per", c["per"])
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


@cache
def entity_keys():
    return {k: fam for fam in FAMILIES for k in load(fam)}


def resolve(target):
    """A produces target -> ("entity", family) / ("vocab", section) / ("concept", name), None if unknown."""
    if target in entity_keys():
        return ("entity", entity_keys()[target])
    sec, _, val = target.partition(":")
    if sec == "concept":
        return ("concept", val)
    if sec in vocab() and val in vocab()[sec]:
        return ("vocab", sec)
    return None


def produce_edges():
    """[(source key, target, weight, role)] of every entry's `produces` list (the cross-entity links)."""
    return [(k, x["target"], x["weight"], x["role"]) for fam in FAMILIES for k, e in load(fam).items()
            for x in e.get("produces", [])]


INT_NAMES = ["timing", "effect", "cond_kind", "per"]           # per clause
FLOAT_NAMES = ["magnitude", "mag_live", "probability", "first_only"]   # per clause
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
    return np.array([IDS[ID_TABLE[family]][k] for k in entries])


def family_arrays(family):
    """{"keys", "row_ids", "clause_int" [N, 3, 4], "clause_float" [N, 3, 4], "clause_values" [N, 3, n_values]
    (multi-hot of cond_value), "entry_int" [N, len(ENTRY_INT)], "entry_float" [N, len(ENTRY_FLOAT)]}.
    For card_mod, row_ids are enum ids within each `kind` (see "kinds")."""
    entries, toks = load(family), value_tokens()
    n = len(entries)
    ci = np.zeros((n, MAX_CLAUSES, len(INT_NAMES)), np.int64)
    cf = np.zeros((n, MAX_CLAUSES, len(FLOAT_NAMES)), np.float32)
    cv = np.zeros((n, MAX_CLAUSES, len(toks)), np.float32)
    ei = np.zeros((n, len(ENTRY_INT)), np.int64)
    ef = np.zeros((n, len(ENTRY_FLOAT)), np.float32)
    for r, e in enumerate(entries.values()):
        for j, c in enumerate(e.get("clauses", [])):
            ci[r, j] = [_vid("timing", c["timing"]), _vid("effect", c["effect"]), _vid("cond_kind", c["cond_kind"]),
                        _vid("per", c["per"])]
            m = c["magnitude"]
            cf[r, j] = [m if _is_num(m) else 0.0, float(isinstance(m, str)), c["probability"] or 0.0,
                        float(bool(c.get("first_only")))]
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
           "clause_values": cv, "entry_int": ei, "entry_float": ef}
    if family == "card_mod":
        out["kinds"] = [e["kind"] for e in entries.values()]
    return out


def center_arrays():
    """The center families stacked into tables indexed by center id ([n_center, ...]; other centers zero)."""
    n = max(IDS["center"].values()) + 1
    out = None
    for fam in CENTER_FAMILIES:
        a = family_arrays(fam)
        if out is None:
            out = {k: np.zeros((n, *v.shape[1:]), v.dtype) for k, v in a.items() if isinstance(v, np.ndarray)
                   and k != "row_ids"}
        for k in out:
            out[k][a["row_ids"]] = a[k]
    return out
