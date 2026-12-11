"""Plain-English breakdown of a spec entry, generated from its fields (so it stays in sync with the spec):

    describe(fam, key, entry, specs, vocab) -> {
        "flows":   [[{"k": when|if|chance|effect|per|reset|note, "t": text, "g": glyph, "live": note?}, ...], ...],
        "lines":   ["When a card scores → if it's ♥ Hearts → 1 in 2 chance (×2 with Oops) → ×1.5 Mult", ...],
        "groups":  [{"label": "Condition", "chips": [{"t": text, "c": concept id or None, "sec": vocab section}]}],
        "produce": [{"label": "Can create…", "summary": "20 Rare jokers, 5% each", "items": [[key, weight]]}],
        "live":    ["suit — changes at the end of each round; any of 4 at 1/4"],
    }

One flow per clause (plus one for a scaling rule, a copy rule, a voucher or a pack). Each step is a pill on the page:
WHEN (timing) → IF (condition) → CHANCE (probability) → EFFECT (with its magnitude and `per` count). Templates are keyed
by timing, condition kind and effect; anything without a template falls back to the vocab's own phrase.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from antezero_agent import semantic_spec as S  # noqa: E402

SUIT = {"Spades": "♠", "Hearts": "♥", "Clubs": "♣", "Diamonds": "♦"}
RANK = {"T": "10", "J": "J", "Q": "Q", "K": "K", "A": "A"}
WHEN = {
    "joker_pass": "When the joker scores", "on_scored_card": "When a card scores",
    "on_held_card": "For each card held in hand", "before_scoring": "Before scoring",
    "on_hand_played": "When a hand is played", "on_discard_action": "On each discard",
    "on_discard_card": "For each discarded card", "on_blind_select": "When a blind is selected",
    "on_round_start": "At the start of the round", "on_round_end": "At end of round",
    "on_shop_end": "When leaving the shop", "on_pack_open": "When a pack is opened", "on_sell_self": "When sold",
    "on_use": "On use", "passive": "Always", "blind_active": "While the blind is up",
    "on_run_start": "For the whole run", "on_tag_trigger": "When the tag triggers",
    "on_boss_defeated": "When a Boss Blind is beaten",
}
IF = {  # {v} = the condition values in words
    "card_suit": "if it's {v}", "card_rank": "if it's a {v}", "card_rankclass": "if it's a {v} card",
    "card_rank_suit": "if it's the {v}", "card_enhancement": "if it's a {v} card", "card_held": "if it's held",
    "hand_contains": "if the hand contains a {v}", "hand_is": "if the hand is a {v}",
    "hand_contains_and_rank": "if the hand contains {v}", "hand_size_le": "if the hand has at most {v} cards",
    "hand_size_ge": "if the hand has at least {v} cards", "money_le": "if you have at most ${v}",
    "discards_left_eq": "if exactly {v} discards are left", "every_n_hands": "every {v} hands",
    "rounds_held_ge": "once held for {v} rounds", "enhanced_cards_in_deck_ge": "if the deck has at least {v} enhanced cards",
    "discard_face_count_ge": "if at least {v} face cards are discarded", "other_joker_rarity": "for each other {v} joker",
    "selected_cards": "on up to {n} selected cards", "random_hand_card": "on random cards in hand",
    "all_hand_cards": "on every card in hand", "all_cards": "on every card",
}
SELECTOR = {"random_joker", "random_joker_without_edition", "all_other_jokers", "joker_right_neighbour",
            "random_other_joker", "all_jokers_and_consumables", "on_joker", "on_consumable", "first_scored_card",
            "held_lowest_rank", "card_drawn", "card_drawn_after_play", "first_hand_drawn"}
SKIP_IF = {"none", "self", "self_card"}
EFFECT = {  # {m} = magnitude, {v} = values in words; (glyph, template)
    "plus_chips": ("+", "+{m} Chips"), "plus_mult": ("+", "+{m} Mult"), "x_mult": ("×", "×{m} Mult"),
    "retrigger": ("↻", "retrigger {m}×"), "money": ("$", "earn ${m}"), "debt": ("$", "go up to ${m} into debt"),
    "interest": ("$", "+${m} interest"), "sell_value": ("$", "+${m} sell value"),
    "create_tarot": ("✦", "create {m} Tarot"), "create_planet": ("✦", "create {m} Planet"),
    "create_spectral": ("✦", "create {m} Spectral"), "create_joker": ("✦", "create {m} random {v} joker"),
    "create_playing_card": ("✦", "add {m} playing card"), "create_tag": ("✦", "create a {v} tag"),
    "create_pack": ("✦", "get a {v} pack"), "create_voucher": ("✦", "get a voucher"),
    "create_last_used": ("✦", "create the last Tarot/Planet used"), "copy_consumable": ("✦", "copy a consumable"),
    "duplicate_joker": ("✦", "copy a joker"), "copy_card": ("✦", "copy {m} card"),
    "destroy_card": ("✕", "destroy {m} card"), "destroy_joker": ("✕", "destroy {m} joker"),
    "level_hand": ("↑", "level up {v}"), "level_down": ("↓", "level down {v}"),
    "set_money_zero": ("$", "set money to $0"), "plus_hands": ("+", "+{m} hands"), "plus_discards": ("+", "+{m} discards"),
    "hand_size": ("+", "{s} hand size"), "joker_slots": ("+", "+{m} joker slots"),
    "consumable_slots": ("+", "+{m} consumable slots"), "add_edition": ("✦", "add {v}"), "add_seal": ("✦", "add a {v}"),
    "set_enhancement": ("✦", "make them {v}"), "set_suit": ("✦", "convert them to {v}"), "set_rank": ("✦", "set rank to {v}"),
    "rank_up": ("↑", "raise their rank by 1"), "card_perma_chips": ("+", "+{m} Chips to the card, permanently"),
    "double_odds": ("×", "double every listed chance"), "free_reroll": ("↻", "{m} free reroll"),
}
VOUCHER = {"plus": "+{m} {r}", "minus": "−{m} {r}", "set": "{r} set to {m}", "discount_pct": "{m}% off {r}",
           "rate_mult": "{r} ×{m}", "rate_set": "{r} weight set to {m}", "x_mult": "×{m} {r}",
           "rule_change": "changes {r}", "none": "no effect"}
PROD_LABEL = {"creates": "Can create…", "contains": "Contains…", "converts_to": "Converts cards to…",
              "edition": "Gives edition…", "seal": "Gives seal…", "enhancement": "Gives enhancement…",
              "levels": "Levels up…", "levels_down": "Levels down…", "condition_value": "Condition can be…",
              "copies": "Copies…", "modifies": "Modifies…", "destroys": "Destroys…", "requires": "Requires…",
              "unlocks": "Unlocks…", "rerolls": "Rerolls…", "disables": "Disables…", "condition": "Conditions on…"}
FAMWORD = {"joker": "joker", "card_mod": "card mod", "card": "card", "tarot": "Tarot", "spectral": "Spectral",
           "planet": "Planet", "voucher": "voucher", "boss": "blind", "tag": "tag", "booster": "pack", "deck": "deck",
           "stake": "stake"}


def num(x):
    if isinstance(x, float):
        return f"{x:g}"
    return str(x)


class Words:
    def __init__(self, vocab, specs):
        self.V, self.specs = vocab, specs
        self.fam = {k: f for f, es in specs.items() for k in es}

    def short(self, sec, v):
        w = self.V.get(sec, {}).get(v, v)
        return w.split(" (")[0] if isinstance(w, str) else str(v)

    def value(self, v):
        """A condition value / filter ref in words: suits as symbols, ranks as text."""
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return num(v)
        sec, _, val = v.partition(":") if ":" in v and not v.startswith("live:") else ("", "", v)
        if sec:
            return self.value(val) if sec in ("suit", "rank", "hand", "rankclass", "enhancement", "edition", "seal",
                                              "rarity") else self.ref(v)
        if v in SUIT:
            return f"{SUIT[v]} {v}"
        if v in self.V["rank"]:
            return RANK.get(v, v)
        if v in self.V["rankclass"]:
            return v.replace("fib", "Fibonacci").replace("hack", "2–5")
        for sec in ("hand", "enhancement", "edition", "seal", "rarity", "cond_token", "pack_kind"):
            if v in self.V.get(sec, {}):
                return self.short(sec, v)
        return v.replace("_", " ")

    def ref(self, t):
        sec, _, val = t.partition(":")
        if t in self.fam:
            return self.specs[self.fam[t]][t].get("name", t)
        if sec in self.V and sec not in ("suit", "rank", "hand", "rankclass", "enhancement", "edition", "seal",
                                         "rarity"):
            return self.V[sec].get(val, val)
        return self.value(val) if sec else t

    def values(self, vs):
        return " or ".join(self.value(v) for v in vs) if vs else ""




def describe(fam, key, e, specs, vocab):
    W = Words(vocab, specs)
    prof = S.concept_profile(fam, e) if key in S.entity_keys() else {}
    sec_of = lambda v: next((s for s in ("suit", "rank", "rankclass", "hand", "enhancement", "edition", "seal",
                                          "rarity", "cond_token", "pack_kind") if v in vocab.get(s, {})), None)
    cid = lambda v: (v if isinstance(v, str) and ":" in v and not v.startswith("live:")
                     else (f"{sec_of(v)}:{v}" if isinstance(v, str) and sec_of(v) else None))
    flows, groups, live = [], {}, []

    def chip(label, t, c=None, sec=None):
        g = groups.setdefault(label, [])
        if not any(x["t"] == t for x in g):
            g.append({"t": t, "c": c, "sec": sec or (c.split(":")[0] if c else None)})

    def live_note(v):
        alts = [(c, w) for c, (r, w) in prof.items() if r == "condition_value"]
        what = vocab["cond_token"].get(v, v)
        s = f"{what} — {e.get('notes') or 'changes during the run'}"
        if alts:
            ws = {round(w, 3) for _, w in alts}
            s += f"; any of {len(alts)}" + (f" at 1/{round(1 / alts[0][1])}" if len(ws) == 1 and alts[0][1] > 0 else "")
        live.append(s)
        return s

    for c in e.get("clauses", []):
        steps = [{"k": "when", "t": WHEN.get(c["timing"], W.short("timing", c["timing"])), "g": "clock"}]
        chip("When", WHEN.get(c["timing"], W.short("timing", c["timing"])), f"timing:{c['timing']}")
        vals = c.get("cond_value") or []
        lv = [v for v in vals if isinstance(v, str) and v.startswith("live:")]
        vtxt = W.values(vals)
        if c["cond_kind"] not in SKIP_IF:
            ck = c["cond_kind"]
            t = IF.get(ck) or (("on " if ck in SELECTOR else "if ") + W.short("cond_kind", ck))
            if lv:
                t = t.replace("it's a {v}", "it matches {v}").replace("it's {v}", "it matches {v}")
            t = t.format(v=vtxt, n=num((e.get("targets") or {}).get("max") or "")).replace("  ", " ")
            for a in ("A", "8"):
                t = t.replace(f" a {a}", f" an {a}")
            steps.append({"k": "if", "t": t, "g": "filter", **({"live": live_note(lv[0])} if lv else {})})
            chip("Condition", W.short("cond_kind", ck).capitalize(), f"cond_kind:{ck}")
            vals_used = "{v}" in IF.get(ck, "")
        else:
            vals_used = False
        for v in vals:
            if not (isinstance(v, str) and v.startswith("live:")):
                chip("Condition" if vals_used else "Target", W.value(v), cid(v))
        p = c.get("probability")
        if p is not None:
            n = 1 / p if p else 0
            t = f"1 in {round(n)} chance" if p and abs(n - round(n)) < 1e-6 else f"{p * 100:g}% chance"
            steps.append({"k": "chance", "t": t + (" (×2 with Oops)" if c.get("oops_scaled") else ""), "g": "dice"})
            chip("Chance", t + (", doubled by Oops" if c.get("oops_scaled") else ""))
        m = c.get("magnitude")
        mlive = isinstance(m, str) and m.startswith(("live:", "random:"))
        mt = (vocab["magnitude_token"].get(m, m) if isinstance(m, str) else num(m) if m is not None else "")
        g, tpl = EFFECT.get(c["effect"], ("•", None))
        if tpl is None:
            tpl = W.short("effect", c["effect"]) + (" {m}" if m not in (None, 1) and not isinstance(m, str) else "")
            if vals and not vals_used:
                tpl += " ({v})"
        if isinstance(m, (int, float)) and m != 1:
            for w in ("card", "joker", "Tarot", "Planet", "Spectral", "playing card"):
                tpl = tpl.replace("{m} " + w, "{m} " + w + "s").replace("{m} random {v} joker", "{m} random {v} jokers")
            tpl = tpl.replace("{m} cards", "{m} cards").replace("cardss", "cards")
        if isinstance(m, str):
            tpl = tpl.replace("+{m} ", "+").replace("×{m} ", "×").replace("${m}", "$").replace("{m} ", "")
            et = tpl.format(m="", v=vtxt, s="").strip() + f" ({mt})"
        else:
            et = tpl.format(m=mt, v=vtxt, s=(f"+{num(m)}" if isinstance(m, (int, float)) and m > 0 else num(m)))
        if c["cond_kind"] == "self_card" and c["effect"] == "destroy_card":
            et = "destroy this card"
        if fam == "planet" and e.get("level_chips"):
            et += f" (+{e['level_chips']} Chips, +{e['level_mult']} Mult)"
        if c.get("per"):
            pr = c["per"]
            filt = " ".join(W.value(x) for x in pr["filter"])
            noun = filt if filt and pr["count"] == "card" else (
                W.short("per_count", pr["count"]) + (f" ({filt})" if filt else ""))
            step = f"{num(pr['step'])} " if pr.get("step", 1) not in (1, None) else ""
            et += f" per {step}{noun} {W.short('per_zone', pr['zone'])}"
            chip("Counts…", W.short("per_count", pr["count"]), f"per_count:{pr['count']}")
            chip("Counts…", W.short("per_zone", pr["zone"]), f"per_zone:{pr['zone']}")
            for x in pr["filter"]:
                chip("Counts…", W.value(x), x)
        if c.get("first_only"):
            et += " (first time only)"
        steps.append({"k": "effect", "t": et, "g": g, **({"live": f"{mt} — changes as it scales"} if mlive else {})})
        et_short = EFFECT.get(c["effect"], (None, None))[1]
        et_short = (et_short.replace("{m} ", "").replace("{m}", "").replace(" {v}", "").replace("{v}", "").replace("{s} ", "")
                    .replace("random ", "").strip() if et_short else W.short("effect", c["effect"]))
        chip("Effect", et_short[0].upper() + et_short[1:], f"effect:{c['effect']}")
        flows.append(steps)

    s = e.get("scale")
    if s:
        on = W.short("scale_on", s["on"]).capitalize()
        if s.get("on_value") and W.values(s["on_value"]).lower() not in on.lower():
            on += f" ({W.values(s['on_value'])})"
        st = [{"k": "when", "t": on, "g": "clock"},
              {"k": "effect", "t": f"{'+' if isinstance(s['step'], (int, float)) and s['step'] > 0 else ''}"
                                  f"{num(s['step']) if not isinstance(s['step'], str) else vocab['magnitude_token'].get(s['step'], s['step'])}"
                                  " to its stored value", "g": "↗"}]
        if s.get("down_on"):
            st.append({"k": "effect", "t": f"{num(s['down_step'])} on {W.short('scale_on', s['down_on'])}", "g": "↘"})
        if s.get("reset"):
            st.append({"k": "reset", "t": "resets " + W.short("reset", s["reset"]), "g": "↺"})
        flows.append(st)
        chip("Scales up when…", W.short("scale_on", s["on"]), f"scale_on:{s['on']}")
        for v in s.get("on_value") or []:
            chip("Scales up when…", W.value(v), cid(v))
        if s.get("reset"):
            chip("Resets when…", W.short("reset", s["reset"]), f"reset:{s['reset']}")
    if e.get("copy"):
        flows.append([{"k": "when", "t": "Always", "g": "clock"},
                      {"k": "effect", "t": vocab["copy"][e["copy"]].capitalize(), "g": "⧉"}])
        chip("Copies", W.short("copy", e["copy"]))
    if fam == "voucher":
        def vline(x):
            return VOUCHER.get(x["effect"], "{r} {m}").format(m=num(x["magnitude"]), r=W.short("resource", x["resource"]))
        flows.append([{"k": "when", "t": "Permanently", "g": "clock"},
                      *[{"k": "effect", "t": vline(x), "g": "+"} for x in [e, *(e.get("extra_effects") or [])]]])
        chip("Effect", W.short("resource", e["resource"]), f"resource:{e['resource']}")
    if fam == "booster":
        flows.append([{"k": "when", "t": "When opened", "g": "clock"},
                      {"k": "effect", "t": f"choose {e['choose']} of {e['extra']} {W.short('pack_kind', e['pack_kind'])} cards",
                       "g": "✦"}])
        chip("Pack", W.short("pack_kind", e["pack_kind"]), f"pack_kind:{e['pack_kind']}")
    if fam == "card":
        flows.append([{"k": "effect", "t": f"{SUIT[e['suit']]} {RANK.get(e['rank'], e['rank'])} — scores its rank's chips",
                       "g": "•"}])
        chip("Card", f"{SUIT[e['suit']]} {e['suit']}", f"suit:{e['suit']}")
        chip("Card", RANK.get(e["rank"], e["rank"]), f"rank:{e['rank']}")
        for rc in e.get("rankclass") or []:
            chip("Card", W.value(rc), f"rankclass:{rc}")
    if not flows:
        flows.append([{"k": "note", "t": "No effect of its own" if fam != "boss" else "No ability", "g": "•"}])

    if e.get("economy"):
        chip("Money", W.short("economy", e["economy"]))
    for k2, lab in (("pass", "Scoring order"), ("op", "Scoring order"), ("special", "Scoring order"),
                    ("at_blind", "Scoring order")):
        v = (e.get("order_role") or {}).get(k2)
        if v:
            chip(lab, W.short(f"order_{k2}", v))
    if e.get("rarity"):
        chip("Rarity", W.short("rarity", e["rarity"]), f"rarity:{e['rarity']}")

    produce = []
    by = {}
    for x in e.get("produces", []):
        if not any(y["target"] == x["target"] for y in by.get(x["role"], [])):
            by.setdefault(x["role"], []).append(x)
    for role, xs in by.items():
        xs = sorted(xs, key=lambda x: -x["weight"])
        items = [[x["target"], x["weight"]] for x in xs]
        fams = {W.fam.get(x["target"]) for x in xs}
        ws = {round(x["weight"], 4) for x in xs}
        if len(xs) > 1:
            kind = FAMWORD.get(next(iter(fams)), "") + "s" if len(fams) == 1 and None not in fams else "options"
            rar = {specs["joker"][x["target"]].get("rarity") for x in xs} if fams == {"joker"} else set()
            if len(rar) == 1:
                kind = W.short("rarity", rar.pop()) + " " + kind
            summary = f"{len(xs)} {kind}" + (f", {xs[0]['weight'] * 100:.3g}% each" if len(ws) == 1 and xs[0]["weight"] < 1
                                             else "")
        else:
            w = xs[0]["weight"]
            summary = W.ref(xs[0]["target"]) + (f" ({w * 100:.3g}%)" if w < 1 else "")
        produce.append({"label": PROD_LABEL.get(role, role), "summary": summary, "items": items[:400],
                        "names": {t: W.ref(t) for t, _ in items[:400]}})

    # an effect-only clause with the same timing as the one before joins it (Wraith: create · set money to $0)
    merged = []
    for f in flows:
        if merged and len(f) == 2 and f[0]["k"] == "when" and f[1]["k"] == "effect" and merged[-1][0]["t"] == f[0]["t"] \
                and merged[-1][-1]["k"] == "effect":
            merged[-1].append({**f[1], "and": 1})
        else:
            merged.append(f)
    flows = merged
    cre = next((p for p in produce if p["label"] == "Can create…" and len(p["items"]) > 1), None)
    if cre:
        ws = {round(w, 4) for _, w in cre["items"]}
        for f in flows:
            for st in f:
                if st["k"] == "effect" and st["t"].startswith("create ") and "last" not in st["t"] and len(ws) == 1:
                    st["t"] += f" (each of {len(cre['items'])} at {cre['items'][0][1] * 100:.3g}%)"
                    break
    lines = [" → ".join(s["t"] for s in f) for f in flows]
    order = ["When", "Condition", "Target", "Chance", "Effect", "Counts…", "Scales up when…", "Resets when…",
             "Copies", "Pack", "Card", "Money", "Rarity", "Scoring order"]
    return {"flows": flows, "lines": lines, "live": live,
            "groups": [{"label": k, "chips": groups[k]} for k in order if k in groups],
            "produce": produce}


if __name__ == "__main__":
    import json
    DATA = Path(__file__).resolve().parents[3] / "sim" / "data"
    fams = ("joker", "card_mod", "card", "tarot", "spectral", "planet", "voucher", "boss", "tag", "booster", "deck",
            "stake")
    specs = {f: json.loads((DATA / f"{f}_spec.json").read_text())["entries"] for f in fams}
    vocab = json.loads((DATA / "shared_vocab.json").read_text())
    for k in sys.argv[1:]:
        f = next(f for f in fams if k in specs[f])
        d = describe(f, k, specs[f][k], specs, vocab)
        print(k, *d["lines"], *d["live"], *[f"{p['label']} {p['summary']}" for p in d["produce"]], sep="\n  ")
