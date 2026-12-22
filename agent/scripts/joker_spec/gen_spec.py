"""Build / refresh the semantic spec files (sim/data/<family>_spec.json) from the sim sources and the real game's data.

The spec files are the source of truth for every hand-annotated field. This script only (re)computes the automatic
fields (names, rarity, cost, compat, order role, n_targets, tiers, game config, locale text) and each field's `source`:
a hand value that an extractor confirms is marked `auto:<extractor>`, one no extractor covers stays `hand`, and one an
extractor contradicts is listed in the entry's `auto_conflicts`.

    python gen_spec.py                  # refresh in place (keeps every hand field)
    python gen_spec.py --check          # exit 1 if a refresh would change a file (drift between sim and spec)
    python gen_spec.py --bootstrap DIR  # one-time: seed the hand fields from DIR/joker_hand.py and family_hand.py

The game files are optional (--game-lua, --locale); without them the stored game-derived fields are kept as they are.
"""
import argparse
import importlib
import json
import math
import sys
from pathlib import Path

import produces as PR
import sources as S

REPO = Path(__file__).resolve().parents[3]
DATA = REPO / "sim" / "data"
FAMILIES = ("joker", "card_mod", "card", "tarot", "spectral", "planet", "voucher", "boss", "tag", "booster", "deck",
            "stake")
_ROOT = REPO.parent
GAME_LUA = _ROOT / "backups/balatro_profiles_20261204-080655/steam_AppData_Roaming_Balatro/Mods/lovely/dump/game.lua"
LOCALE = _ROOT / "RLBalatro/train/data/en-us.lua"

PASS_TIMING = {"played": "on_scored_card", "held": "on_held_card", "main": "joker_pass"}
OP_EFFECT = {"add": "plus_mult", "mul": "x_mult"}
HAND_NAME = {"Pair": "Pair", "ThreeOfAKind": "Three of a Kind", "TwoPair": "Two Pair", "Straight": "Straight",
             "Flush": "Flush", "FourOfAKind": "Four of a Kind"}
RARITY = {1: "common", 2: "uncommon", 3: "rare", 4: "legendary"}
CLAUSE_FIELDS = ("timing", "effect", "magnitude", "cond_kind", "cond_value", "probability", "per", "first_only")


def _close(a, b):
    return isinstance(a, (int, float)) and isinstance(b, (int, float)) and math.isclose(a, b, rel_tol=1e-6)


def _confirm_numbers(e, src, nums, i, c):
    """Mark a clause's magnitude / probability auto:game_lua when the game's config holds that number."""
    vals = list(nums.values())
    if any(_close(abs(c["magnitude"]) if isinstance(c["magnitude"], (int, float)) else None, v) for v in vals):
        src[f"clauses[{i}].magnitude"] = "auto:game_lua"
    p = c.get("probability")
    if p is not None and any(_close(p, 1 / v) for v in vals if v):
        src[f"clauses[{i}].probability"] = "auto:game_lua"


def _base_sources(e):
    src = {}
    for i, c in enumerate(e.get("clauses", [])):
        for f in CLAUSE_FIELDS:
            src[f"clauses[{i}].{f}"] = "hand" if c.get(f) not in (None, False, [], "none") else "default"
        src[f"clauses[{i}].oops_scaled"] = "auto:rule"
        c["oops_scaled"] = c.get("probability") is not None
    if e.get("scale"):
        for f in ("on", "on_value", "step", "reset", "decay", "down_on", "down_step"):
            src[f"scale.{f}"] = "hand" if e["scale"].get(f) not in (None, False, []) else "default"
    return src


# ---------------------------------------------------------------- jokers


def build_jokers(prev, game, loc):
    defs, roles, passive, stored = S.joker_defs(), S.order_roles(), S.passive(), S.stored()
    hands, cards = S.hand_jokers(), S.card_conditions()
    out = {}
    for key, d in defs.items():
        var = d["variant"]
        e = dict(prev.get(key, {}))
        e.setdefault("clauses", [])
        e.setdefault("scale", None)
        e.setdefault("copy", None)
        e.setdefault("notes", "")
        conf = []
        e["key"], e["name"], e["variant"], e["discriminant"] = key, d["name"], var, d["discriminant"]
        e["rarity"], e["cost"] = d["rarity"], d["cost"]
        role = roles[var]
        e["order_role"] = {k: (v.lower() if isinstance(v, str) else v) for k, v in role.items() if v}
        e["economy"] = role["money"].lower() if role["money"] else None
        compat = dict(e.get("compat") or {})
        compat["perishable"], compat["eternal"] = d["perishable_compat"], d["eternal_compat"]
        e["enhancement_gate"] = d["enhancement_gate"]
        src = _base_sources(e)
        src.update({"name": "auto:JOKER_DEFS", "rarity": "auto:JOKER_DEFS", "cost": "auto:JOKER_DEFS",
                    "compat.perishable": "auto:JOKER_DEFS", "compat.eternal": "auto:JOKER_DEFS",
                    "enhancement_gate": "auto:JOKER_DEFS", "order_role": "auto:order_role",
                    "economy": "auto:order_role", "copy": "hand" if e["copy"] else "default", "notes": "hand"})
        if game is not None:
            gc = game[key]
            compat["blueprint"] = gc["blueprint_compat"]
            e["game_config"] = gc["config"]
            if RARITY[gc["rarity"]] != d["rarity"]:
                conf.append(f"rarity: sim {d['rarity']} vs game {RARITY[gc['rarity']]}")
            if gc["cost"] != d["cost"]:
                conf.append(f"cost: sim {d['cost']} vs game {gc['cost']}")
        if loc is not None:
            e["text"] = loc[key]["text"]
        src["compat.blueprint"] = src["game_config"] = "auto:game_lua"
        src["text"] = "auto:en_us"
        e["compat"] = compat
        nums = S.config_numbers(e.get("game_config"))

        # copy (Blueprint / Brainstorm)
        if role["special"] == "Copies":
            src["copy"] = "auto:order_role"
            if not e["copy"]:
                conf.append("order_role says Copies but copy is empty")
        elif e["copy"]:
            conf.append("copy set but order_role is not Copies")

        cl = e["clauses"]
        # per-card condition
        if var in cards:
            ck, cv = cards[var]
            hit = [i for i, c in enumerate(cl) if c["cond_kind"] == ck and set(c["cond_value"]) == set(cv)]
            if e["scale"] and set(e["scale"]["on_value"]) == set(cv):
                src["scale.on_value"] = "auto:card_possible"
            elif not hit:
                conf.append(f"card_possible gives {ck}={cv}, no clause has it")
            for i in hit:
                src[f"clauses[{i}].cond_kind"] = src[f"clauses[{i}].cond_value"] = "auto:card_possible"
                if cl[i]["timing"] in ("on_scored_card", "before_scoring"):
                    src[f"clauses[{i}].timing"] = "auto:card_possible"
        # hand-type condition
        if var in hands:
            h, pays = hands[var]
            want = "x_mult" if not pays else None
            hit = [i for i, c in enumerate(cl) if c["cond_kind"] == "hand_contains" and c["cond_value"] == [HAND_NAME[h]]]
            if not hit:
                conf.append(f"hand_joker gives {h}, no clause has it")
            for i in hit:
                src[f"clauses[{i}].cond_kind"] = src[f"clauses[{i}].cond_value"] = "auto:hand_joker"
                ok = (cl[i]["effect"] == "x_mult") == (want == "x_mult")
                if ok:
                    src[f"clauses[{i}].effect"] = "auto:hand_joker"
                else:
                    conf.append(f"hand_joker says pays_itself={pays} but effect is {cl[i]['effect']}")
        # mult pass and op
        if role["pass"]:
            t, eff = PASS_TIMING[role["pass"]], OP_EFFECT[role["op"]]
            hit = [i for i, c in enumerate(cl) if c["timing"] == t and c["effect"] == eff]
            if not hit:
                conf.append(f"order_role gives mult({role['pass']}, {role['op']}), no clause has {t}/{eff}")
            for i in hit:
                src[f"clauses[{i}].timing"] = src[f"clauses[{i}].effect"] = "auto:order_role"
        # passive
        if var in passive:
            hit = [i for i, c in enumerate(cl) if c["timing"] == "passive"]
            if not hit:
                conf.append("trigger.rs PASSIVE lists it, no passive clause")
            for i in hit:
                src[f"clauses[{i}].timing"] = "auto:PASSIVE"
        # stored scaling value
        if var in stored:
            field = stored[var]
            if not e["scale"]:
                conf.append(f"trigger.rs stored() keeps ab.{field}, no scale")
            for i, c in enumerate(cl):
                if c["magnitude"] == f"live:{field}":
                    src[f"clauses[{i}].magnitude"] = "auto:stored"
            if e["scale"]:
                src["scale.on"] = "hand"
                src["scale"] = "auto:stored"
        elif e["scale"] and not any(str(c["magnitude"]).startswith("live:") for c in cl):
            pass
        for i, c in enumerate(cl):
            _confirm_numbers(e, src, nums, i, c)
        if e["scale"] and isinstance(e["scale"]["step"], (int, float)):
            if any(_close(abs(e["scale"]["step"]), v) for v in nums.values()):
                src["scale.step"] = "auto:game_lua"
        e["source"] = dict(sorted(src.items()))
        e["auto_conflicts"] = conf
        out[key] = _order(e)
    return out


# ---------------------------------------------------------------- non-joker families


def build_card_mods(prev, game, loc):
    keys = ["m_base", "m_bonus", "m_mult", "m_wild", "m_glass", "m_steel", "m_stone", "m_gold", "m_lucky",
            "e_base", "e_foil", "e_holo", "e_polychrome", "e_negative",
            "s_none", "s_gold", "s_red", "s_blue", "s_purple"]
    ids = {"enhancement": ["m_base", "m_bonus", "m_mult", "m_wild", "m_glass", "m_steel", "m_stone", "m_gold",
                           "m_lucky"],
           "edition": ["e_base", "e_foil", "e_holo", "e_polychrome", "e_negative"],
           "seal": ["s_none", "s_gold", "s_red", "s_blue", "s_purple"]}
    seal_loc = {"s_gold": "gold_seal", "s_red": "red_seal", "s_blue": "blue_seal", "s_purple": "purple_seal"}
    out = {}
    for key in keys:
        e = dict(prev[key])
        e["key"] = key
        kind = next(k for k, v in ids.items() if key in v)
        e["kind"], e["sim_id"] = kind, ids[kind].index(key)
        src = _base_sources(e)
        src.update({"kind": "auto:enum", "sim_id": "auto:enum", "notes": "hand"})
        if game is not None and key in game:
            e["game_config"] = game[key]["config"]
        src["game_config"] = "auto:game_lua"
        if loc is not None:
            lk = seal_loc.get(key, key)
            if lk in loc:
                e["name"], e["text"] = loc[lk]["name"], loc[lk]["text"]
        e.setdefault("name", key)
        src["text"] = "auto:en_us"
        nums = S.config_numbers(e.get("game_config"))
        for i, c in enumerate(e["clauses"]):
            _confirm_numbers(e, src, nums, i, c)
        e["source"] = dict(sorted(src.items()))
        e["auto_conflicts"] = []
        out[key] = _order(e)
    return out


_ENH = {"m_lucky": "lucky", "m_mult": "mult", "m_bonus": "bonus", "m_wild": "wild", "m_steel": "steel",
        "m_glass": "glass", "m_gold": "gold", "m_stone": "stone"}


def build_consumables(prev, game, loc, defs_name, set_index):
    out = {}
    for d in S.consumable_defs(defs_name):
        key = d["key"]
        e = dict(prev.get(key, {}))
        e.setdefault("clauses", [])
        e.setdefault("notes", "")
        e["key"], e["name"], e["cost"], e["inject_code"] = key, d["name"], d["cost"], [set_index, d["index"]]
        mx, mn = d["max_highlighted"], d["min_highlighted"]
        e["targets"] = {"min": mn if mn is not None else (1 if mx else 0), "max": mx or 0}
        src = _base_sources(e)
        src.update({"name": "auto:CONSUMABLE_DEFS", "cost": "auto:CONSUMABLE_DEFS", "targets": "auto:CONSUMABLE_DEFS",
                    "inject_code": "auto:enum", "notes": "hand"})
        conf = []
        if game is not None:
            gc = game[key]
            e["game_config"] = gc["config"]
            if gc["cost"] != d["cost"]:
                conf.append(f"cost: sim {d['cost']} vs game {gc['cost']}")
        src["game_config"] = "auto:game_lua"
        if loc is not None and key in loc:
            e["text"] = loc[key]["text"]
        src["text"] = "auto:en_us"
        nums, strs = S.config_numbers(e.get("game_config")), S.config_strings(e.get("game_config"))
        for i, c in enumerate(e["clauses"]):
            _confirm_numbers(e, src, nums, i, c)
            if mx and c["cond_kind"] == "selected_cards" and c["magnitude"] == mx:
                src[f"clauses[{i}].magnitude"] = "auto:CONSUMABLE_DEFS"
            conv = strs.get("mod_conv") or strs.get("suit_conv") or strs.get("extra")
            if conv:
                want = _ENH.get(conv, conv).lower()
                if [want] == [v.lower() for v in c["cond_value"]]:
                    src[f"clauses[{i}].cond_value"] = "auto:game_lua"
        if defs_name == "PLANET_DEFS":
            levels = S.game_hand_levels(GAME_LUA) if game is not None else None
            hand = strs.get("hand_type") or (e["clauses"][0]["cond_value"][0] if e["clauses"] else None)
            lc, lm = levels[hand] if levels else (e.get("level_chips"), e.get("level_mult"))
            e["clauses"] = [{"timing": "on_use", "effect": "level_hand", "magnitude": 1, "cond_kind": "none",
                             "cond_value": [hand], "probability": None, "per": None, "first_only": False,
                             "oops_scaled": False}]
            e["level_chips"], e["level_mult"] = lc, lm
            for f in CLAUSE_FIELDS:
                src[f"clauses[0].{f}"] = "auto:game_lua"
            src["clauses[0].oops_scaled"] = "auto:rule"
            src["level_chips"] = src["level_mult"] = "auto:game_lua"
        e["source"] = dict(sorted(src.items()))
        e["auto_conflicts"] = conf
        out[key] = _order(e)
    return out


def build_vouchers(prev, game, loc, mag_override):
    out = {}
    for d in S.voucher_defs():
        key = d["key"]
        e = dict(prev.get(key, {}))
        e.setdefault("notes", "")
        e.setdefault("extra_effects", [])
        e["key"], e["name"], e["cost"], e["index"] = key, d["name"], d["cost"], d["index"]
        e["requires"], e["tier"] = d["requires"], 2 if d["requires"] else 1
        src = {"name": "auto:VOUCHER_DEFS", "cost": "auto:VOUCHER_DEFS", "requires": "auto:VOUCHER_DEFS",
               "tier": "auto:VOUCHER_DEFS", "index": "auto:enum", "effect": "hand", "resource": "hand",
               "notes": "hand", "extra_effects": "hand"}
        conf = []
        if key in mag_override:
            e["magnitude"] = mag_override[key]
            src["magnitude"] = "hand"
        else:
            e["magnitude"] = d["extra"]
            src["magnitude"] = "auto:VOUCHER_DEFS"
        if game is not None:
            gc = game[key]
            e["game_config"] = gc["config"]
            if gc["requires"] != d["requires"]:
                conf.append(f"requires: sim {d['requires']} vs game {gc['requires']}")
            gx = S.config_numbers(gc["config"]).get("extra")
            if gx is not None and key not in mag_override and not _close(gx, d["extra"]):
                conf.append(f"extra: sim {d['extra']} vs game {gx}")
        src["game_config"] = "auto:game_lua"
        if loc is not None and key in loc:
            e["text"] = loc[key]["text"]
        src["text"] = "auto:en_us"
        e["source"] = dict(sorted(src.items()))
        e["auto_conflicts"] = conf
        out[key] = _order(e)
    return out


def _simple(prev, defs, fam, src_name, game, loc, extra_fields):
    out = {}
    for d in defs:
        key = d["key"]
        e = dict(prev.get(key, {}))
        e.setdefault("clauses", [])
        e.setdefault("notes", "")
        e["key"], e["name"] = key, d["name"]
        src = _base_sources(e)
        src.update({"name": src_name, "notes": "hand"})
        for f in extra_fields:
            e[f] = d[f]
            src[f] = src_name
        if game is not None and key in game:
            e["game_config"] = game[key][:200]
        src["game_config"] = "auto:game_lua"
        lk = key.rsplit("_", 1)[0] if fam == "booster" else key
        if loc is not None and lk in loc:
            e["text"] = loc[lk]["text"]
        src["text"] = "auto:en_us"
        nums = S.config_numbers(e.get("game_config"))
        for i, c in enumerate(e["clauses"]):
            _confirm_numbers(e, src, nums, i, c)
        e["source"] = dict(sorted(src.items()))
        e["auto_conflicts"] = []
        out[key] = _order(e)
    return out


def build_cards():
    out = {}
    classes = {"face": {"J", "Q", "K"}, "even": {"2", "4", "6", "8", "10"}, "odd": {"A", "3", "5", "7", "9"},
               "fib": {"A", "2", "3", "5", "8"}, "hack": {"2", "3", "4", "5"},
               "numbered": {"2", "3", "4", "5", "6", "7", "8", "9", "10"}, "ace": {"A"}}
    for s in PR.SUITS:
        for r in PR.RANKS:
            k = PR.card_key(s, r)
            out[k] = {"key": k, "name": f"{r} of {s}", "suit": s, "rank": r,
                      "rankclass": [c for c, v in classes.items() if r in v], "clauses": [],
                      "notes": "", "source": {"suit": "auto:rule", "rank": "auto:rule", "rankclass": "auto:rule"},
                      "auto_conflicts": []}
    return out


_FIRST = ("key", "name", "variant", "discriminant", "kind", "sim_id", "text", "rarity", "cost", "tier", "requires",
          "targets", "clauses", "scale", "copy", "economy", "order_role", "compat")


def _order(e):
    return {**{k: e[k] for k in _FIRST if k in e}, **{k: v for k, v in e.items() if k not in _FIRST}}


# ---------------------------------------------------------------- main


def _bootstrap(dirpath):
    sys.path.insert(0, str(dirpath))
    jh, fh = importlib.import_module("joker_hand"), importlib.import_module("family_hand")
    f2 = importlib.import_module("family_hand2")
    prev = {"joker": jh.J, "card_mod": fh.CARD, "tarot": fh.TAROT, "spectral": fh.SPECTRAL, "planet": {},
            "voucher": fh.VOUCHER, "card": {}, "boss": f2.BOSS, "tag": f2.TAG, "booster": {}, "deck": f2.DECK,
            "stake": f2.STAKE}
    return prev, fh.VOUCHER_MAG, f2.PRODUCES


def load(family):
    p = DATA / f"{family}_spec.json"
    return json.loads(p.read_text())["entries"] if p.exists() else {}


def build(prev, mag_override, game_lua, locale, hand_produces=None):
    global GAME_LUA
    GAME_LUA = game_lua
    g_j = S.game_centers(game_lua)
    g_any = {p: S.game_any_centers(game_lua, p) for p in ("c_", "v_", "m_", "e_")}
    loc = {p: S.locale_any(locale, p) for p in ("j_", "c_", "v_", "m_", "e_")}
    seal_loc = {k: v for k in ("gold_seal", "red_seal", "blue_seal", "purple_seal")
                for v in [(S.locale_any(locale, k) or {}).get(k)] if v}
    loc.update({p: S.locale_any(locale, p) for p in ("bl_", "tag_", "b_", "stake_", "p_")})
    gl = {p: S.game_lines(game_lua, p) for p in ("bl_", "tag_", "b_", "stake_", "p_")}
    cm_game = None if g_any["m_"] is None else {**g_any["m_"], **g_any["e_"]}
    cm_loc = None if loc["m_"] is None else {**loc["m_"], **loc["e_"], **seal_loc}
    out = {
        "joker": build_jokers(prev["joker"], g_j, loc["j_"]),
        "card_mod": build_card_mods(prev["card_mod"], cm_game, cm_loc),
        "tarot": build_consumables(prev["tarot"], g_any["c_"], loc["c_"], "TAROT_DEFS", 0),
        "planet": build_consumables(prev["planet"], g_any["c_"], loc["c_"], "PLANET_DEFS", 1),
        "spectral": build_consumables(prev["spectral"], g_any["c_"], loc["c_"], "SPECTRAL_DEFS", 2),
        "voucher": build_vouchers(prev["voucher"], g_any["v_"], loc["v_"], mag_override),
        "card": build_cards(),
        "boss": _simple(prev["boss"], S.blind_defs(), "boss", "auto:BLIND_DEFS", gl["bl_"], loc["bl_"],
                        ("dollars", "mult", "boss", "min_ante")),
        "tag": _simple(prev["tag"], S.tag_defs(), "tag", "auto:TAG_DEFS", gl["tag_"], loc["tag_"], ("min_ante",)),
        "booster": _simple(prev["booster"], S.booster_defs(), "booster", "auto:BOOSTER_DEFS", gl["p_"], loc["p_"],
                           ("pack_kind", "cost", "weight", "extra", "choose")),
        "deck": _simple(prev["deck"], S.back_defs(), "deck", "auto:BACK_DEFS", gl["b_"], loc["b_"], ()),
        "stake": _simple(prev["stake"], [{"key": k, "name": v.split("'")[1], "level": int(
            __import__("re").search(r"stake_level = (\d+)", v).group(1))} for k, v in (gl["stake_"] or {}).items()]
            or [{"key": k, "name": e["name"], "level": e["level"]} for k, e in prev["stake"].items()],
            "stake", "auto:game_lua", gl["stake_"], loc["stake_"], ("level",)),
    }
    PR.build_all(out, hand_produces or {})
    return {f: out[f] for f in FAMILIES}


DOC = {"joker": "Per-joker semantics. Hand fields are the source of truth; refresh auto fields with "
                "agent/scripts/joker_spec/gen_spec.py. Vocabulary: sim/data/shared_vocab.json.",
       "card_mod": "Playing-card modifiers: enhancements (sim Enhancement ids 0-8), editions (Edition ids 0-4, 0 = "
                   "none) and seals (Seal ids 0-4, 0 = none).",
       "tarot": "Tarot cards (inject_cons set 0).", "planet": "Planet cards (inject_cons set 1).",
       "spectral": "Spectral cards (inject_cons set 2).", "voucher": "Vouchers (VOUCHER_DEFS order).",
       "card": "The 52 playing cards (suit, rank, rank classes).", "boss": "Blinds (BLIND_DEFS order).",
       "tag": "Tags (TAG_DEFS order).", "booster": "Booster packs (BOOSTER_DEFS order).",
       "deck": "Decks (BACK_DEFS order).", "stake": "Stakes (game.lua order)."}


def dump(family, entries):
    return json.dumps({"_doc": DOC[family], "entries": entries}, indent=1, ensure_ascii=False) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--bootstrap", type=Path)
    ap.add_argument("--game-lua", type=Path, default=GAME_LUA)
    ap.add_argument("--locale", type=Path, default=LOCALE)
    a = ap.parse_args()
    prev = {f: load(f) for f in FAMILIES}
    mag = {k: e["magnitude"] for k, e in prev["voucher"].items() if e["source"]["magnitude"] == "hand"}
    hand_prod = {}
    if a.bootstrap:     # seed only the families (and hand produces) that have no file yet
        bprev, bmag, bprod = _bootstrap(a.bootstrap)
        for f in FAMILIES:
            if not prev[f]:
                prev[f] = bprev[f]
        mag = mag or bmag
        hand_prod = {k: v for k, v in bprod.items()}
    if not a.game_lua.exists() or not a.locale.exists():
        print("gen_spec: game.lua / en-us.lua missing: keeping the stored game-derived fields", file=sys.stderr)
    built = build(prev, mag, a.game_lua, a.locale, hand_prod)
    drift = []
    for fam, entries in built.items():
        p = DATA / f"{fam}_spec.json"
        text = dump(fam, entries)
        if a.check:
            if not p.exists() or p.read_text() != text:
                drift.append(fam)
        else:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(text)
    n_conf = sum(len(e["auto_conflicts"]) for es in built.values() for e in es.values())
    print(f"gen_spec: {sum(map(len, built.values()))} entries, {n_conf} auto conflicts"
          + (f", drift in {drift}" if drift else ""))
    for fam, es in built.items():
        for k, e in es.items():
            for c in e["auto_conflicts"]:
                print(f"  {fam}/{k}: {c}")
    sys.exit(1 if drift else 0)


if __name__ == "__main__":
    main()
