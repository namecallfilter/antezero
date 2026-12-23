"""Sim checks of the non-joker families (see sim_check.py for the joker check and the channel definitions).

card_mod  a card carrying the modifier vs the same plain card: scored (played alone), held (another card played),
          held at round end, discarded; joker editions on a null joker.
tarot / spectral / planet  use the consumable on random states with every legal selection size; the state diff must
          show exactly the spec's effect channels, on the selected cards, with the spec's target value.
voucher   redeem (inject) the voucher in a shop and diff the shop / run limits against the spec's resource + magnitude.
deck      a new run on the deck vs on the Red Deck (minus Red's +1 discard).
Other families (boss, tag, booster, stake, card) are data-only here: reported as untestable.
"""
import json
import random
from collections import Counter, defaultdict

import sim_check as S

ENH_ID = {k: i for i, k in enumerate(S.ENH_KEY)}
EDITION_ID = {"e_base": 0, "e_foil": 1, "e_holo": 2, "e_polychrome": 3, "e_negative": 4}
SEAL_NAME = {"s_none": None, "s_gold": "Gold", "s_red": "Red", "s_blue": "Blue", "s_purple": "Purple"}
CARD_CTX = {"on_scored_card": "scored", "on_held_card": "held", "on_round_end": "round_end",
            "on_discard_card": "discard", "passive": "*", "joker_pass": "joker"}


def result(reasons, untest, observed, n, extra=None):
    status = "fail" if reasons else ("untestable" if untest and not observed else ("partial" if untest else "pass"))
    out = {"status": status, "reasons": reasons, "untestable": untest, "observed": observed, "n": n}
    out.update(extra or {})
    return out


def fresh(seed, dollars=20):
    g = S.A.Game(seed, "b_red", 1, False)
    g.step("select")
    s = S.js(g)
    s["blind"]["chips"] = S.HUGE
    s["dollars"] = dollars
    S.put(g, s)
    return g


def set_hand(g, cards):
    s = S.js(g)
    tpl = s["hand"][0]
    s["hand"] = [S.card_json(tpl, c, 20000 + i) for i, c in enumerate(cards)]
    S.put(g, s)


# ---------------------------------------------------------------- card modifiers


def check_card_mod(key, spec, n, seed):
    rng = random.Random(f"{seed}:{key}")
    kind = spec["kind"]
    seen, n_ctx = defaultdict(Counter), Counter()
    for t in range(n):
        base = S.rand_card(rng, p_enh=0)
        mod = dict(base)
        if kind == "enhancement":
            mod["enh"] = ENH_ID["c_base" if key == "m_base" else key]
        elif kind == "edition":
            mod["edition"] = {"e_base": None, "e_foil": "foil", "e_holo": "holo", "e_polychrome": "polychrome",
                              "e_negative": "negative"}[key]
        else:
            mod["seal"] = SEAL_NAME[key]
        others = [S.rand_card(rng, p_enh=0) for _ in range(7)]
        sd = f"CM{rng.randrange(10 ** 9)}"
        for ctx in ("scored", "held", "round_end", "discard"):
            r = {}
            for w, c in ((True, mod), (False, base)):
                g = fresh(sd)
                set_hand(g, [c] + others)
                if ctx == "round_end":
                    s = S.js(g)
                    s["blind"]["chips"] = 1
                    S.put(g, s)
                b = _bare(g)
                lv = []
                for extra in (0, 7):
                    h = g.clone()
                    if extra:
                        s = S.js(h)
                        for x in s["hands"].values():
                            x["mult"] += extra
                        S.put(h, s)
                    if ctx == "scored":
                        h.step("play 1")
                    elif ctx in ("held", "round_end"):
                        h.step("play 2")
                        if ctx == "round_end" and "cash_out" in h.legal_codes():
                            h.step("cash_out")
                    else:
                        h.step("discard 1")
                    lv.append(h)
                r[w] = (b, _bare(lv[0]), [S.last_hand(x) for x in lv])
            ch = S.channels(S.delta(r[True][0], r[True][1]), S.delta(r[False][0], r[False][1]),
                            skip=("cards_mod", "sell"))
            if ctx in ("scored", "held"):
                ch |= S.score_channels(r[True][2], r[False][2])
            n_ctx[ctx] += 1
            for c in ch:
                seen[ctx][c] += 1
        if kind == "edition":       # on a joker: the null joker with and without the edition
            g = fresh(sd)
            set_hand(g, others + [base])
            r = {}
            for w in (True, False):
                h = g.clone()
                h.inject(f"inject_joker {S.jidx(S.NULL)} {EDITION_ID[key] if w else 0} 0")
                b = _bare(h)
                lv = []
                for extra in (0, 7):
                    x = h.clone()
                    if extra:
                        s = S.js(x)
                        for y in s["hands"].values():
                            y["mult"] += extra
                        S.put(x, s)
                    x.step("play 1")
                    lv.append(x)
                r[w] = (b, _bare(lv[0]), [S.last_hand(x) for x in lv])
            ch = S.score_channels(r[True][2], r[False][2])
            if r[True][0]["joker_slots"] != r[False][0]["joker_slots"]:
                ch.add("joker_slots")
            n_ctx["joker"] += 1
            for c in ch:
                seen["joker"][c] += 1
    reasons, untest = [], []
    allowed = defaultdict(set)
    for c in spec["clauses"]:
        x = CARD_CTX.get(c["timing"])
        if c["cond_kind"] == "on_joker":
            x = "joker"
        need, side = S.EFFECT_CH[c["effect"]]
        for ctx in (list(n_ctx) if x == "*" else [x]):
            allowed[ctx] |= need | side
        if c["cond_kind"] == "on_consumable":
            untest.append(f"{c['effect']} on a consumable: not generated")
            continue
        if c["effect"] == "rule_change" or (c["effect"] == "hand_size" and c["cond_kind"] == "self_card"):
            untest.append(f"{c['effect']} ({c['cond_kind']}): no context for it")
            continue
        if x and x != "*" and not any(seen[x][ch] for ch in need):
            untest.append(f"{c['timing']}/{c['effect']} never observed in {n_ctx[x]} {x} states")
    allowed["round_end"] |= allowed["held"] & {"dollars"}
    if any(c["effect"] == "retrigger" for c in spec["clauses"]):
        allowed["round_end"] |= {"dollars", "consumables"}
    for ctx, cnt in seen.items():
        extra = {c for c in cnt if c not in allowed[ctx]}
        if extra:
            reasons.append(f"{ctx}: unexpected {sorted(extra)} ({max(cnt[c] for c in extra)}/{n_ctx[ctx]})")
    return result(reasons, untest, {k: dict(v) for k, v in seen.items()}, dict(n_ctx))


def _bare(g):
    s = S.js(g)
    cards = s["deck"] + s["hand"] + s["discard"]
    return {"dollars": s["dollars"], "consumables": len(s["consumables"]), "jokers": Counter(), "sell": [],
            "cards_count": len(cards), "cards_mod": Counter((c["card"], c["key"], c["edition"], c["seal"])
                                                            for c in cards),
            "card_perma": sum(c.get("perma_bonus", 0) for c in cards),
            "level": {k: v["level"] for k, v in s["hands"].items()}, "hands": s["hands_left"],
            "discards": s["discards_left"], "hand_size": s["hand_limit"],
            "free_reroll": (s["free_rerolls"], s["reroll_cost"]), "debt": s["bankrupt_at"],
            "odds": s["probabilities"], "blind": s["blind"]["disabled"], "tags": json.dumps(s.get("tag_info")),
            "joker_slots": s["joker_limit"], "consumable_slots": s["consumable_limit"], "phase": g.phase,
            "hand_name": s.get("last_hand_played"), "shop_cost": [], "self": None, "hand_cards": len(s["hand"])}


# ---------------------------------------------------------------- consumables

CONS_CH = {"set_enhancement": "cards_mod", "set_suit": "cards_mod", "set_rank": "cards_mod", "rank_up": "cards_mod",
           "add_seal": "cards_mod", "destroy_card": "cards_count", "create_playing_card": "cards_count",
           "copy_card": "cards_count|cards_mod", "create_tarot": "consumables", "create_planet": "consumables",
           "create_spectral": "consumables", "create_last_used": "consumables", "create_joker": "jokers",
           "destroy_joker": "jokers", "duplicate_joker": "jokers", "money": "dollars", "set_money_zero": "dollars",
           "hand_size": "hand_size", "level_hand": "level"}


def check_consumable(fam, key, spec, n, seed):
    rng = random.Random(f"{seed}:{key}")
    code = spec["inject_code"]
    seen, n_use, sizes = Counter(), 0, Counter()
    target_bad, fired = [], 0
    for t in range(n):
        g = fresh(f"CS{rng.randrange(10 ** 9)}", dollars=rng.choice([0, 6, 15, 30]))
        set_hand(g, [S.rand_card(rng, p_enh=0.2) for _ in range(8)])
        for k in rng.sample(["j_joker", "j_egg", "j_golden", "j_baron"], 2):
            g.inject(f"inject_joker {S.jidx(k)} 0 0")
        if key == "c_fool":
            g.inject("inject_cons 1 4 0")
            g.step("use 0 0")
        g.inject(f"inject_cons {code[0]} {code[1]} 0")
        ci = len(S.js(g)["consumables"]) - 1
        codes = [c for c in g.legal_codes() if c.startswith(f"use {ci}")]
        if not codes:
            continue
        for c in codes:
            parts = c.split()
            sizes[bin(int(parts[2])).count("1") if len(parts) > 2 else 0] += 1
        c = rng.choice(codes)
        mask = int(c.split()[2]) if len(c.split()) > 2 else 0
        sel = [i for i in range(8) if mask >> i & 1]
        before = S.js(g)
        b = _bare(g)
        g.step(c)
        a = _bare(g)
        after = S.js(g)
        n_use += 1
        ch = set()
        for k in ("dollars", "jokers_n", "cards_count", "level", "hand_size", "cards_mod", "consumables"):
            if k == "jokers_n":
                if [(j["key"], j["edition"]) for j in before["jokers"]] != [(j["key"], j["edition"])
                                                                            for j in after["jokers"]]:
                    ch.add("jokers")
            elif k == "consumables":
                if a[k] - b[k] != -1:
                    ch.add(k)
            elif k == "cards_mod":
                if b["cards_count"] == a["cards_count"] and b[k] != a[k]:
                    ch.add(k)
            elif b[k] != a[k]:
                ch.add(k)
        for x in ch:
            seen[x] += 1
        fired += bool(ch)
        # target values on the selected cards
        for cl in spec["clauses"]:
            if cl["cond_kind"] != "selected_cards" or not sel:
                continue
            ids = [before["hand"][i]["sort_id"] for i in sel]
            now = {x["sort_id"]: x for x in after["hand"] + after["deck"] + after["discard"]}
            v = (cl["cond_value"] or [None])[0]
            for sid in ids:
                x = now.get(sid)
                if x is None:
                    continue
                ok = {"set_enhancement": lambda: x["key"] == f"m_{v}", "set_suit": lambda: x["suit"] == v,
                      "add_seal": lambda: (x["seal"] or "").lower() == v,
                      "add_edition": lambda: x["edition"] in ("foil", "holo", "polychrome")}.get(cl["effect"])
                if ok and not ok() and len(target_bad) < 4:
                    target_bad.append(f"{cl['effect']}={v}: selected card became {x['card']} {x['key']} "
                                      f"{x['edition']} {x['seal']}")
    reasons, untest = list(target_bad), []
    need = set()
    for cl in spec["clauses"]:
        ch = CONS_CH.get(cl["effect"])
        if cl["effect"] == "add_edition":
            ch = "jokers" if "joker" in cl["cond_kind"] else "cards_mod"
        if ch is None:
            untest.append(f"{cl['effect']}: no channel")
            continue
        need |= set(ch.split("|"))
        if not any(seen[x] for x in ch.split("|")):
            untest.append(f"{cl['effect']} never observed in {n_use} uses")
    side = {"cards_count": {"cards_mod"}, "level": set(),
            "jokers": {"dollars", "hand_size", "consumables", "cards_count", "cards_mod"}}   # a created joker acts
    allowed = need | set().union(*(side.get(x, set()) for x in need)) if need else set()
    extra = {c for c in seen if c not in allowed}
    if extra:
        reasons.append(f"unexpected {sorted(extra)}")
    t = spec.get("targets") or {}
    if t.get("max"):
        lo, hi = min(sizes), max(sizes)
        if (lo, hi) != (t["min"], t["max"]):
            reasons.append(f"legal selection sizes {lo}..{hi} vs spec {t['min']}..{t['max']}")
    probs = [cl["probability"] for cl in spec["clauses"] if cl["probability"]]
    extra_info = {"prob": [f"fired {fired}/{n_use} (p={probs[0]:.3g})"]} if probs else {}
    if fam == "planet" and n_use:
        reasons += _check_planet(spec, rng)
    return result(reasons, untest, dict(seen), {"use": n_use}, extra_info)


def _check_planet(spec, rng):
    g = fresh("PL")
    hand = spec["clauses"][0]["cond_value"][0]
    b = S.js(g)["hands"][hand]
    code = spec["inject_code"]
    g.inject(f"inject_cons {code[0]} {code[1]} 0")
    g.step("use 0 0")
    a = S.js(g)["hands"][hand]
    out = []
    if (a["chips"] - b["chips"], a["mult"] - b["mult"], a["level"] - b["level"]) != (spec["level_chips"],
                                                                                     spec["level_mult"], 1):
        out.append(f"{hand}: +{a['chips'] - b['chips']} chips +{a['mult'] - b['mult']} mult +{a['level'] - b['level']}"
                   f" level vs spec +{spec['level_chips']} / +{spec['level_mult']}")
    return out


# ---------------------------------------------------------------- vouchers

V_FIELD = {"shop_slots": "shop_joker_max", "shop_prices": "discount_percent", "edition_rate": "edition_rate",
           "reroll_cost": "reroll_cost", "consumable_slots": "consumable_limit", "tarot_rate": "tarot_rate",
           "planet_rate": "planet_rate", "playing_card_rate": "playing_card_rate", "interest_cap": "interest_cap",
           "joker_slots": "joker_limit", "hand_size": "hand_limit", "ante": "ante", "hands": "rr_hands",
           "discards": "rr_discards"}


def check_voucher(key, spec, n, seed):
    g = S.A.Game("VC", "b_red", 1, False)
    g.step("select")
    s = S.js(g)
    s["blind"]["chips"] = 1
    S.put(g, s)
    g.step("play 1")
    g.step("cash_out")
    reasons, untest = [], []
    req = spec["requires"]
    h0 = g.clone()
    vs = json.loads((S.DATA / 'voucher_spec.json').read_text())['entries']
    if req:
        h0.inject(f"inject_voucher {vs[req]['index']}")
    st = S.js(h0)
    st["dollars"] = 100
    S.put(h0, st)
    h1 = h0.clone()
    st = S.js(h1)          # redeem it from the shop (as a player would): put it in the shop's voucher slot
    st["shop_vouchers"][0]["key"] = key
    S.put(h1, st)
    h1.step("redeem 0")
    a, b = S.js(h0), S.js(h1)
    b["dollars"] = a["dollars"]
    a2, b2 = _next_shop(h0), _next_shop(h1)   # deck-granted vouchers may only act from the next shop
    fields = [k for k in a if isinstance(a[k], (int, float)) and not isinstance(a[k], bool) and a[k] != b[k]
              and k not in ("sort_id", "rng")]
    changed = {k: (a[k], b[k]) for k in fields}
    effects = [(spec["effect"], spec["resource"], spec["magnitude"])] + [
        (x["effect"], x["resource"], x["magnitude"]) for x in spec.get("extra_effects", [])]
    for eff, res, mag in effects:
        f = V_FIELD.get(res)
        if eff in ("none",):
            continue
        if f is None:
            untest.append(f"{res}: no state field")
            continue
        if f not in a:
            untest.append(f"{res}: field {f} not in the state")
            continue
        d = b[f] - a[f]
        want = {"plus": mag, "minus": -mag, "discount_pct": None, "set": None, "rate_set": None,
                "rate_mult": None}.get(eff)
        if eff == "discount_pct":
            ok = b[f] == mag
        elif eff == "set":
            ok = b[f] == mag
        elif eff == "rate_set":
            ok = abs(b[f] - mag) < 1e-6 or abs(b[f] - mag * 4 / 4) < 1e-6
        elif eff == "rate_mult":
            ok = abs(b[f] - a[f] * mag) < 1e-6 or (a[f] and abs(b[f] / a[f] - mag) < 1e-6) or b[f] == mag
        else:
            ok = abs(d - want) < 1e-6
        if not ok and a2 is not None and f in a2:
            d2 = b2[f] - a2[f]
            ok = abs(d2 - want) < 1e-6 if want is not None else False
        if not ok:
            reasons.append(f"{res}: {f} {a[f]} -> {b[f]} vs spec {eff} {mag}")
    expl = {V_FIELD.get(r) for _, r, _ in effects}
    other = {k: v for k, v in changed.items() if k not in expl}
    return result(reasons, untest, {"changed": changed}, {"inject": 1},
                  {"unexplained_fields": other} if other else None)


def _next_shop(g):
    h = g.clone()
    try:
        h.step("end_shop")
        h.step("select")
        s = S.js(h)
        s["blind"]["chips"] = 1
        S.put(h, s)
        h.step("play 1")
        h.step("cash_out")
    except ValueError:
        return None
    return S.js(h)


# ---------------------------------------------------------------- decks


def check_deck(key, spec, n, seed):
    if key == "b_challenge":
        return result([], ["challenge deck: no plain run"], {}, {})
    a = S.js(S.A.Game("DK", "b_red", 1, False))
    b = S.js(S.A.Game("DK", key, 1, False))
    changed = {k: (a[k], b[k]) for k in a if isinstance(a[k], (int, float)) and not isinstance(a[k], bool)
               and a[k] != b[k] and k not in ("sort_id", "rng")}
    cards = lambda s: Counter((c["suit"], c["rank"]) for c in s["deck"])
    if cards(a) != cards(b):
        changed["deck_cards"] = (len(a["deck"]), len(b["deck"]))
    if [c["key"] for c in a["consumables"]] != [c["key"] for c in b["consumables"]]:
        changed["consumables"] = ([c["key"] for c in a["consumables"]], [c["key"] for c in b["consumables"]])
    vv = lambda s: sorted(k for k, v in (s.get("used_vouchers") or {}).items() if v) if isinstance(
        s.get("used_vouchers"), dict) else sorted(s.get("used_vouchers") or [])
    if vv(a) != vv(b):
        changed["vouchers"] = (vv(a), vv(b))
    want = {"plus_discards": ["discards_left", "rr_discards"], "plus_hands": ["hands_left", "rr_hands"],
            "money": ["dollars"], "joker_slots": ["joker_limit"], "hand_size": ["hand_limit"],
            "consumable_slots": ["consumable_limit"], "create_voucher": ["vouchers"], "create_tarot": ["consumables"],
            "create_spectral": ["consumables"], "remove_cards": ["deck_cards"], "set_suit": ["deck_cards"],
            "set_rank": ["deck_cards"]}
    reasons, untest = [], []
    red = key != "b_red"
    for c in spec["clauses"]:
        if c["timing"] != "on_run_start":
            untest.append(f"{c['timing']}/{c['effect']}: not visible at run start")
            continue
        fs = want.get(c["effect"])
        if fs is None:
            untest.append(f"{c['effect']}: not visible at run start")
        elif not any(f in changed for f in fs) and not (c["effect"] == "plus_discards" and key == "b_red"):
            reasons.append(f"{c['effect']}: none of {fs} differ from the Red Deck")
    return result(reasons, untest, {"changed": {k: str(v) for k, v in changed.items()}}, {"runs": 2}
                  ) if red else result([], [], {}, {})


def check(fam, key, spec, n, seed):
    if fam == "card_mod":
        return check_card_mod(key, spec, max(8, n // 2), seed)
    if fam in ("tarot", "spectral", "planet"):
        return check_consumable(fam, key, spec, n, seed)
    if fam == "voucher":
        return check_voucher(key, spec, n, seed)
    if fam == "deck":
        return check_deck(key, spec, n, seed)
    return result([], [f"no sim check for {fam} (data only)"], {}, {})
