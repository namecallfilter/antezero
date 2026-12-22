"""Clone-and-check: does the sim's behaviour match each spec entry's timing x effect bits, and does the condition
predict firing?

For every joker, N random states are built per context (play, discard, blind select, round end, shop actions, using
consumables, ...). Each state is run twice from the same clone: once with the joker in slot 0 and once with a null
joker (Luchador, which acts only when sold) in its place. The difference between the two runs gives the observed
effect channels (chips, additive / multiplicative mult, money, consumables, jokers, cards, levels, limits, ...). Additive
vs multiplicative mult is told apart by replaying each play at two hand-mult levels (a constant difference is
additive, a constant ratio multiplicative). The joker's own ability changing is the "self" channel (scaling).

Per joker the check asserts:
  1. every observed channel is explained by a spec clause whose timing maps to that context (or a side effect of one);
  2. every spec clause whose context the generator reaches is observed at least once (else `untestable`);
  3. for deterministic play clauses with a decidable condition, the condition predicts firing (fires iff true);
  4. a `scale` is observed in its context and the ability does not change elsewhere (except its reset / refresh).
Card modifiers, tarots, spectrals, planets and vouchers get the analogous check (see check_card_mods etc.).

    python sim_check.py [--n 40] [--only j_bloodstone,...] [--out sim/data/spec_check.json]
"""
import argparse
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import antezero_sim as A

REPO = Path(__file__).resolve().parents[3]
DATA = REPO / "sim" / "data"
sys.path.insert(0, str(REPO / "agent" / "src"))

SUITS = ["Spades", "Hearts", "Clubs", "Diamonds"]
SUIT_CH = {"Spades": "S", "Hearts": "H", "Clubs": "C", "Diamonds": "D"}
RANK_CH = {2: "2", 3: "3", 4: "4", 5: "5", 6: "6", 7: "7", 8: "8", 9: "9", 10: "T", 11: "J", 12: "Q", 13: "K", 14: "A"}
RANK_NAME = {2: "2", 3: "3", 4: "4", 5: "5", 6: "6", 7: "7", 8: "8", 9: "9", 10: "10", 11: "J", 12: "Q", 13: "K",
             14: "A"}
ENH_KEY = ["c_base", "m_bonus", "m_mult", "m_wild", "m_glass", "m_steel", "m_stone", "m_gold", "m_lucky"]
NULL = "j_luchador"
HUGE = 1e15
CONTAINS = {"High Card": {"High Card"}, "Pair": {"Pair", "High Card"},
            "Two Pair": {"Two Pair", "Pair", "High Card"},
            "Three of a Kind": {"Three of a Kind", "Pair", "High Card"},
            "Straight": {"Straight", "High Card"}, "Flush": {"Flush", "High Card"},
            "Full House": {"Full House", "Three of a Kind", "Two Pair", "Pair", "High Card"},
            "Four of a Kind": {"Four of a Kind", "Three of a Kind", "Pair", "High Card"},
            "Straight Flush": {"Straight Flush", "Straight", "Flush", "High Card"}}

# timing -> context; effect -> observable channels (required: at least one of them) and allowed side channels
TIMING_CTX = {"joker_pass": "play", "on_scored_card": "play", "on_held_card": "play", "before_scoring": "play",
              "on_hand_played": "play", "on_discard_action": "discard", "on_discard_card": "discard",
              "on_blind_select": "select", "on_round_start": "select", "on_round_end": "round_end",
              "on_shop_end": "end_shop", "on_pack_open": "open_pack", "on_sell_self": "sell_self", "passive": "*"}
SCORE = {"chips", "mult_add", "mult_mul", "mult_mixed"}
EFFECT_CH = {
    "plus_chips": ({"chips"}, set()), "plus_mult": ({"mult_add", "mult_mixed"}, set()),
    "x_mult": ({"mult_mul", "mult_mixed"}, set()),
    "retrigger": ({"chips", "mult_add", "mult_mul", "mult_mixed", "dollars"}, SCORE | {"dollars", "card_perma"}),
    "money": ({"dollars"}, set()), "debt": ({"debt"}, set()), "interest": ({"dollars"}, set()),
    "create_tarot": ({"consumables"}, set()), "create_planet": ({"consumables"}, set()),
    "create_spectral": ({"consumables"}, set()), "copy_consumable": ({"consumables"}, set()),
    "create_last_used": ({"consumables"}, set()),
    "create_joker": ({"jokers"}, set()), "destroy_joker": ({"jokers"}, {"sell"}), "duplicate_joker": ({"jokers"}, set()),
    "create_playing_card": ({"cards_count"}, {"cards_mod", "hand_cards"} | SCORE),
    "destroy_card": ({"cards_count"}, {"cards_mod", "hand_cards"} | SCORE),
    "copy_card": ({"cards_count", "cards_mod"}, set()),
    "modify_card_enhancement": ({"cards_mod"}, SCORE | {"dollars", "cards_count"}),
    "card_perma_chips": ({"card_perma"}, SCORE), "level_hand": ({"level"}, SCORE),
    "sell_value": ({"sell"}, set()), "plus_hands": ({"hands"}, set()), "plus_discards": ({"discards"}, set()),
    "lose_all_discards": ({"discards"}, set()), "hand_size": ({"hand_size"}, {"hand_cards", "cards_mod"}),
    "free_reroll": ({"free_reroll"}, {"dollars"}), "shop_discount": ({"shop_cost"}, set()),
    "double_odds": ({"odds"}, SCORE | {"cards_count", "cards_mod", "dollars", "consumables", "jokers", "level"}), "rule_change": ({"hand_name", "chips", "mult_add", "mult_mul", "mult_mixed"},
                                                      SCORE | {"hand_name"}),
    "disable_boss": ({"blind"}, set()), "prevent_death": ({"survive"}, {"jokers", "dollars"}),
    "create_tag": ({"tags"}, set()), "joker_slots": ({"joker_slots"}, set()),
    "consumable_slots": ({"consumable_slots"}, set())}
SCALE_CTX = {"hand_played": "play", "hand_contains": "play", "hand_size_eq": "play",
             "hand_played_without_scoring_face": "play", "hand_played_not_most_played": "play",
             "card_scored_with_rank": "play", "enhanced_card_scored": "play", "lucky_card_triggered": "play",
             "glass_card_destroyed": "play", "face_card_destroyed": "use_hanged", "card_added_to_deck": "use_cryptid",
             "card_discarded": "discard", "card_discarded_with_suit": "discard", "card_discarded_with_rank": "discard",
             "cards_discarded_23": "discard", "discard_action": "discard", "blind_select_destroy": "select",
             "blind_select_non_boss": "select", "pack_skipped": "skip_pack", "planet_used": "use_planet",
             "reroll": "reroll", "card_sold": "sell_other", "boss_defeated": None, "round_end": "round_end"}
RESET_CTX = {"face_card_scored": "play", "most_played_hand_played": "play", "counter_zero": "play",
             "round_end": "round_end", "boss_defeated": None}
CONTEXTS = ["play", "discard", "select", "round_end", "end_shop", "reroll", "sell_other", "sell_self", "open_pack",
            "skip_pack", "use_planet", "use_tarot", "use_hanged", "use_cryptid", "inject", "final_loss"]


def js(g):
    return json.loads(g.state_json())


def put(g, s):
    g.load_state(json.dumps(s))


def jidx(key, cache={}):
    if not cache:
        g = A.Game("IDX", "b_red", 1, False)
        for i in range(150):
            h = g.clone()
            h.inject(f"inject_joker {i} 0 0")
            cache[js(h)["jokers"][-1]["key"]] = i
    return cache[key]


def last_hand(g):
    gf = g.encode(build_previews=False, order_gain=False, obs_v2=True)["glob_f"]
    inv = lambda x: math.copysign(math.expm1(abs(float(x))), float(x))
    return inv(gf[217]), inv(gf[218])


# ---------------------------------------------------------------- random states


def rand_card(rng, suit=None, rank=None, p_enh=0.3, p_seal=0.0, p_ed=0.0):
    return {"suit": suit or rng.choice(SUITS), "rank": rank or rng.randint(2, 14),
            "enh": rng.randint(1, 8) if rng.random() < p_enh else 0,
            "seal": rng.choice(["Gold", "Red", "Blue", "Purple"]) if rng.random() < p_seal else None,
            "edition": rng.choice(["foil", "holo", "polychrome"]) if rng.random() < p_ed else None}


def rand_play(rng, **kw):
    """Cards of a hand template in which every played card scores (no kickers)."""
    t = rng.choice(["High Card", "Pair", "Pair", "Two Pair", "Three of a Kind", "Straight", "Flush", "Full House",
                    "Four of a Kind"])
    ranks = rng.sample(range(2, 15), 5)
    if t == "High Card":
        rs = ranks[:1]
    elif t == "Pair":
        rs = [ranks[0]] * 2
    elif t == "Two Pair":
        rs = [ranks[0]] * 2 + [ranks[1]] * 2
    elif t == "Three of a Kind":
        rs = [ranks[0]] * 3
    elif t == "Four of a Kind":
        rs = [ranks[0]] * 4
    elif t == "Full House":
        rs = [ranks[0]] * 3 + [ranks[1]] * 2
    elif t == "Straight":
        lo = rng.randint(2, 10)
        rs = list(range(lo, lo + 5))
    else:
        rs = sorted(rng.sample(range(2, 15), 5))
        while rs[4] - rs[0] == 4:
            rs = sorted(rng.sample(range(2, 15), 5))
    if t == "Flush":
        s = rng.choice(SUITS)
        cards = [rand_card(rng, s, r, **kw) for r in rs]
    else:
        cards = []
        for i, r in enumerate(rs):
            used = {c["suit"] for c in cards if c["rank"] == r}
            cards.append(rand_card(rng, rng.choice([x for x in SUITS if x not in used] or SUITS), r, **kw))
        if t == "Straight" and len({c["suit"] for c in cards}) == 1:
            cards[0]["suit"] = SUITS[(SUITS.index(cards[0]["suit"]) + 1) % 4]
    for c in cards:      # Wild / Stone would change the hand type: keep played cards' enhancements neutral to it
        if c["enh"] in (3, 6) and t not in ("High Card",):
            c["enh"] = 0
    return t, cards


def card_json(tpl, c, sid):
    d = json.loads(json.dumps(tpl))
    d.update(card=f"{SUIT_CH[c['suit']]}_{RANK_CH[c['rank']]}", rank=c["rank"], suit=c["suit"], key=ENH_KEY[c["enh"]],
             seal=c["seal"], edition=c["edition"], sort_id=sid, facing="front", highlighted=False)
    d["ability"]["set"] = "Enhanced" if c["enh"] else "Default"
    return d


class Ctx:
    """One random state: played / held cards, money, hands and discards left, the joker setup."""

    def __init__(self, rng, key, spec):
        self.rng, self.key, self.spec = rng, key, spec
        self.seed = f"SC{rng.randrange(10 ** 9)}"
        self.tmpl, self.played = rand_play(rng, p_enh=0.25, p_seal=0.05)
        k = len(self.played)
        self.held = [rand_card(rng, p_enh=0.3, p_seal=0.05) for _ in range(8 - k)]
        self.dollars = rng.choice([0, 2, 4, 7, 12, 25, 40])
        self.hands_left = rng.choice([1, 2, 3, 4])
        self.discards_left = rng.choice([0, 1, 2, 3])
        self.filler = rng.choice(["j_egg", "j_diet_cola", "j_egg"])
        self.live = {}
        self.played_this_round = rng.random() < 0.3
        self.tarots_used = rng.choice([0, 0, 3])
        self.skips = rng.choice([0, 0, 2])
        self.drop_deck = rng.choice([0, 0, 6])

    def slots(self, with_j):
        x = self.key if with_j else NULL
        if self.key == "j_blueprint":
            return [x, "j_joker"], 0
        if self.key == "j_brainstorm":
            return ["j_joker", x], 1
        return [x, self.filler], 0

    def build(self, with_j, at_select=False, blind_chips=HUGE, hand_mult_add=0):
        g = A.Game(self.seed, "b_red", 1, False)
        jk, xi = self.slots(with_j)
        if not at_select:
            g.step("select")
        for k in jk:
            g.inject(f"inject_joker {jidx(k)} 0 0")
        s = js(g)
        tpl = s["hand"][0] if s["hand"] else None
        if tpl is not None:
            cards = self.played + self.held
            s["hand"] = [card_json(tpl, c, 10000 + i) for i, c in enumerate(cards)]
            s["blind"]["chips"] = blind_chips
            s["hands_left"], s["discards_left"] = self.hands_left, self.discards_left
        s["dollars"] = self.dollars
        for h in s["hands"].values():
            h["mult"] += hand_mult_add
            h["played_this_round"] = int(self.played_this_round)
            h["played"] = max(h["played"], h["played_this_round"])
        s["consumeable_usage_total"]["tarot"] = self.tarots_used
        s["skips"] = self.skips
        ab = s["jokers"][xi]["ability"]
        if self.drop_deck and not at_select:
            s["deck"] = s["deck"][self.drop_deck:]
        for f, v in (self.live if with_j else {}).items():
            if f in ab and not isinstance(ab[f], dict):
                ab[f] = v
            elif isinstance(ab.get("extra"), dict) and f in ab["extra"]:
                ab["extra"][f] = v
        put(g, s)
        return g, xi


def set_live(ctx, spec):
    """Nonzero stored values for scaling jokers, so their scoring clause can be seen."""
    for c in spec["clauses"]:
        if c["cond_kind"] == "rounds_held_ge":
            ctx.live["invis_rounds"] = c["cond_value"][0]
        if c["cond_kind"] == "every_n_hands":
            ctx.live["loyalty_remaining"] = ctx.rng.randint(0, 4)
    for c in spec["clauses"]:
        m = c["magnitude"]
        if isinstance(m, str) and m.startswith("live:"):
            f = m[5:]
            ctx.live[f] = {"mult": 6, "chips": 40, "x_mult": 2.0, "caino_xmult": 2.0, "dollars": 3, "extra": 3}[f]


# ---------------------------------------------------------------- observations


def snap(g, xi, xkeys):
    s = js(g)
    jk = [("X" if (i == xi and j["key"] in xkeys) else j["key"], j.get("edition")) for i, j in enumerate(s["jokers"])]
    cards = s["deck"] + s["hand"] + s["discard"]
    return {
        "dollars": s["dollars"], "consumables": len(s["consumables"]),
        "jokers": Counter(jk), "sell": [j["sell_cost"] for j in s["jokers"]],
        "cards_count": len(cards),
        "cards_mod": Counter((c["card"], c["key"], c["edition"], c["seal"]) for c in cards),
        "card_perma": sum(c.get("perma_bonus", 0) for c in cards),
        "level": {k: v["level"] for k, v in s["hands"].items()},
        "hands": s["hands_left"], "discards": s["discards_left"], "hand_size": s["hand_limit"],
        "free_reroll": (s["free_rerolls"], s["reroll_cost"]), "debt": s["bankrupt_at"], "odds": s["probabilities"],
        "blind": s["blind"]["disabled"], "tags": json.dumps(s.get("tag_info")), "joker_slots": s["joker_limit"],
        "consumable_slots": s["consumable_limit"], "phase": g.phase, "hand_name": s.get("last_hand_played"),
        "shop_cost": sorted((c["key"], c["cost"]) for c in s.get("shop_jokers") or []),
        "self": json.dumps(s["jokers"][xi]["ability"], sort_keys=True)
        if xi < len(s["jokers"]) and s["jokers"][xi]["key"] in xkeys else "gone",
        "hand_cards": len(s["hand"]),
    }


def _selfdiff(a, b):
    return "gone" not in (a, b) and a != b


def delta(a, b):
    out = {}
    for k in a:
        if isinstance(a[k], (int, float)) and not isinstance(a[k], bool):
            out[k] = b[k] - a[k]
        elif isinstance(a[k], Counter):
            out[k] = (b[k] - a[k], a[k] - b[k])
        elif k == "sell":
            out[k] = [y - x for x, y in zip(a[k], b[k])] if len(a[k]) == len(b[k]) else None
        else:
            out[k] = (a[k], b[k]) if a[k] != b[k] else None
    return out


def channels(dw, db, skip=()):
    """Channels where the with-joker run's change differs from the null run's."""
    out = set()
    for k in dw:
        if k in ("self", "phase", "shop_cost") or k in skip:
            continue
        a, b = dw[k], db[k]
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            if not math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9):
                out.add(k)
        elif a != b:
            out.add(k)
    if dw["phase"] != db["phase"]:
        out.add("survive" if dw["phase"] not in ("game_over",) and db["phase"] in ("game_over",) else "phase")
    return out


def score_channels(rw, rb):
    """rw / rb: [(chips, mult) at mult level 0, at level +7] for the with / null runs."""
    out = set()
    (cw0, mw0), (cw1, mw1) = rw
    (cb0, mb0), (cb1, mb1) = rb
    if not math.isclose(cw0, cb0, rel_tol=1e-4, abs_tol=0.5):
        out.add("chips")
    d0, d1 = mw0 - mb0, mw1 - mb1
    if abs(d0) < 1e-3 * max(1, mb0) and abs(d1) < 1e-3 * max(1, mb1):
        return out
    r0, r1 = mw0 / mb0 if mb0 else 0, mw1 / mb1 if mb1 else 0
    if math.isclose(d0, d1, rel_tol=2e-3, abs_tol=0.02):
        out.add("mult_add")
    elif math.isclose(r0, r1, rel_tol=2e-3):
        out.add("mult_mul")
    else:
        out.add("mult_mixed")
    return out


# ---------------------------------------------------------------- conditions


def scoring_cards(ctx):
    return ctx.played


def is_suit(c, s):
    return c["enh"] == 3 or (c["enh"] != 6 and c["suit"] == s)


def per_count(ctx, per, s):
    """The count a structured `per` {count, zone, filter, step} multiplies by in this context (None = unknown)."""
    if per is None:
        return 1
    held = s["hand"]
    full = s["deck"] + s["hand"] + s["discard"]
    cnt, zone, filt, step = per["count"], per["zone"], per["filter"], per["step"]

    def card_ok(c):
        for r in filt:
            sec, _, val = r.partition(":")
            if sec == "rank" and str(c["rank"] if c["rank"] <= 10 else "JQKA"[c["rank"] - 11]) != val:
                return False
            if sec == "enhancement" and c["key"] != "m_" + val:
                return False
        return True

    if cnt == "card":
        pool = {"full_deck": full, "remaining_deck": s["deck"], "held": held}.get(zone)
        if zone == "played":
            return len(ctx.played)
        return None if pool is None else sum(map(card_ok, pool)) // step
    n = {("discard_left", "round"): ctx.discards_left, ("money", "wallet"): ctx.dollars, ("joker", "jokers"): 1,
         ("joker_slot_empty", "jokers"): 1, ("blind_skipped", "run"): ctx.skips, ("hand_played", "run"): 1,
         ("card_shortfall", "full_deck"): max(0, 52 - len(full)), ("sell_value", "other_jokers"): 1,
         ("rank_value", "held"): 1 if held else 0}.get((cnt, zone))
    if cnt == "consumable_used":
        n = ctx.tarots_used if filt == ["entity_kind:tarot"] else 0
    return None if n is None else n // step


def predicate(c, ctx, s, hand_name):
    """Does the play condition hold (True / False), or None when this checker cannot decide it."""
    k, v = c["cond_kind"], c["cond_value"]
    played = scoring_cards(ctx)
    held = ctx.held
    if c["timing"] == "on_held_card":
        pool = held
    else:
        pool = played
    if c["probability"] is not None or c["effect"] == "retrigger":
        return None
    if isinstance(c["magnitude"], str) and not c["magnitude"].startswith("live:"):
        return None
    sc = ctx.spec.get("scale")
    if isinstance(c["magnitude"], str) and sc and RESET_CTX.get(sc.get("reset")) == "play":
        return None
    if (c["per"] or {}).get("count") == "money" and any(x["seal"] == "Gold" or x["enh"] == 8 for x in played):
        return None                  # money earned while scoring counts (dollar_buffer), as in the game
    n = per_count(ctx, c["per"], s)
    if n is None:
        return None
    if n == 0:
        return False
    if any(str(x).startswith("live:") for x in v):
        if k == "card_suit":
            v = [s["ancient"]]
        elif k == "card_rank_suit":
            ic = s["idol_card"]
            return any(x["rank"] == int(ic["id"]) and is_suit(x, ic["suit"]) and x["enh"] != 6 for x in pool)
        else:
            return None
    if k == "none":
        return True
    if k == "card_suit":
        return any(is_suit(x, sv) for x in pool for sv in v)
    if k == "card_rank":
        return any(x["enh"] != 6 and RANK_NAME[x["rank"]] in v for x in pool)
    if k == "card_rankclass" and v == ["face"]:
        return any(x["enh"] != 6 and x["rank"] in (11, 12, 13) for x in pool)
    if k == "card_enhancement":
        return any((x["enh"] != 0) if v[0] == "any" else ENH_KEY[x["enh"]] == "m_" + v[0] for x in pool)
    if k == "first_scored_card":
        return True
    if k == "hand_contains":
        return hand_name is not None and v[0] in CONTAINS.get(hand_name, {hand_name})
    if k == "hand_size_le":
        return len(played) <= v[0]
    if k == "discards_left_eq":
        return ctx.discards_left == v[0]
    if k == "final_hand_of_round":
        return ctx.hands_left == 1
    if k == "money_le":
        return ctx.dollars <= v[0]
    if k == "held_all_suits":
        return all(any(is_suit(x, sv) for sv in v) for x in held)
    if k == "held_lowest_rank":
        return any(x["enh"] != 6 for x in held)
    if k in ("hand_has_all_suits", "hand_has_club_and_other"):
        if any(x["enh"] == 3 for x in played):
            return None
        su = {x["suit"] for x in played if x["enh"] != 6}
        return len(su) == 4 if k == "hand_has_all_suits" else ("Clubs" in su and len(su) > 1)
    if k == "other_joker_rarity":
        return ctx.filler == "j_diet_cola"
    if k == "first_hand_single_card":
        return len(played) == 1 and (not v or RANK_NAME[played[0]["rank"]] in [str(x) for x in v])
    if k == "hand_contains_and_rank":
        return (v[0] in CONTAINS.get(hand_name, {hand_name})) and any(x["rank"] == 14 for x in played)
    if k == "boss_ability_triggered":
        return False
    if k == "hand_type_already_played_this_round":
        return ctx.played_this_round
    if k == "enhanced_cards_in_deck_ge":
        full = s["deck"] + s["hand"] + s["discard"]
        return sum(x["key"] != "c_base" for x in full) >= v[0]
    return None


# ---------------------------------------------------------------- per-joker run


def run_play(ctx, with_j, extra_mult=0, win=False):
    g, xi = ctx.build(with_j, blind_chips=1 if win else HUGE, hand_mult_add=extra_mult)
    k = len(ctx.played)
    before = snap(g, xi, {ctx.key, NULL})
    s0 = js(g)
    g.step(f"play {(1 << k) - 1}")
    return g, xi, before, s0


def joker_contexts(ctx, rng):
    """{context: (observed channels, self changed, extra info)} for one random state."""
    keys = {ctx.key, NULL}
    out = {}
    # play: score at two mult levels + other channels
    res, rec = {}, {}
    for w in (True, False):
        g0, xi, b0, s0 = run_play(ctx, w)
        g1, _, _, _ = run_play(ctx, w, extra_mult=7)
        res[w] = [last_hand(g0), last_hand(g1)]
        rec[w] = (b0, snap(g0, xi, keys), s0, js(g0).get("last_hand_played"))
    ch = channels(delta(rec[True][0], rec[True][1]), delta(rec[False][0], rec[False][1]))
    ch |= score_channels(res[True], res[False])
    out["play"] = (ch, _selfdiff(rec[True][0]["self"], rec[True][1]["self"]),
                   {"s0": rec[True][2], "hand": rec[False][3]})
    play_nonscore = ch - SCORE
    # discard
    for name in ("discard",):
        r = {}
        for w in (True, False):
            g, xi = ctx.build(w)
            s = js(g)
            s["discards_left"] = max(1, ctx.discards_left)
            put(g, s)
            b = snap(g, xi, keys)
            g.step(f"discard {(1 << len(ctx.played)) - 1}")
            r[w] = (b, snap(g, xi, keys))
        out[name] = (channels(delta(*r[True]), delta(*r[False])), _selfdiff(r[True][0]["self"], r[True][1]["self"]), {})
    # blind select
    r = {}
    for w in (True, False):
        g, xi = ctx.build(w, at_select=True)
        b = snap(g, xi, keys)
        g.step("select")
        r[w] = (b, snap(g, xi, keys))
    out["select"] = (channels(delta(*r[True]), delta(*r[False])), _selfdiff(r[True][0]["self"], r[True][1]["self"]), {})
    # round end: winning play + cash_out vs the same play not winning
    r = {}
    for w in (True, False):
        g, xi, b, _ = run_play(ctx, w, win=True)
        g.step("cash_out") if "cash_out" in g.legal_codes() else None
        r[w] = (b, snap(g, xi, keys), g)
    ch = channels(delta(r[True][0], r[True][1]), delta(r[False][0], r[False][1]),
                  skip=("cards_mod", "cards_count", "card_perma", "hand_cards", "level", "hand_name"))
    self_ch = _selfdiff(r[True][1]["self"], rec[True][1]["self"])
    out["round_end"] = (ch - play_nonscore, self_ch, {})
    # shop contexts from the round-end state
    shops = {w: r[w][2] for w in (True, False)}
    alive = all(snap(g, ctx.slots(w)[1], keys)["jokers"].get(("X", None), 0) for w, g in shops.items())
    if alive and all(g.phase == "shop" for g in shops.values()):
        for w, g in shops.items():
            s = js(g)
            s["dollars"] = 60
            put(g, s)
        xi = ctx.slots(True)[1]
        fi = 1 - xi
        acts = {"end_shop": ["end_shop"], "reroll": ["reroll"], "sell_other": [f"sell_joker {fi}"],
                "sell_self": [f"sell_joker {xi}"], "open_pack": ["open 0"], "skip_pack": ["open 0", "skip_pack"]}
        if ctx.key in ("j_blueprint", "j_brainstorm"):
            del acts["sell_other"]           # selling the copied Joker moves the copier
        for name, codes in acts.items():
            rr = {}
            ok = True
            for w, g0 in shops.items():
                g = g0.clone()
                b = snap(g, xi, keys)
                for c in codes:
                    if c not in g.legal_codes():
                        ok = False
                        break
                    g.step(c)
                rr[w] = (b, snap(g, xi, keys))
            if ok:
                skip = ("shop_cost",) + (("self", "dollars", "sell") if name == "sell_self" else ()) + \
                    (("dollars",) if name == "sell_other" else ())
                sch = False if name == "sell_self" else _selfdiff(rr[True][0]["self"], rr[True][1]["self"])
                out[name] = (channels(delta(*rr[True]), delta(*rr[False]), skip=skip), sch, {})
        # shop prices (Astronomer): the cost of the same item in both shops
        cw, cb = (dict(snap(shops[w], xi, keys)["shop_cost"]) for w in (True, False))
        out["shop"] = ({"shop_cost"} if any(cw[k] != cb[k] for k in cw.keys() & cb.keys()) else set(), False, {})
    # consumables
    for name, cons, pick in (("use_planet", "1 4", None), ("use_hanged", "0 12", "face"),
                             ("use_cryptid", "2 15", "one")):
        r = {}
        ok = True
        for w in (True, False):
            g, xi = ctx.build(w)
            g.inject(f"inject_cons {cons} 0")
            b = snap(g, xi, keys)
            codes = [c for c in g.legal_codes() if c.startswith("use 0")]
            if pick == "face":
                s = js(g)
                faces = [i for i, c in enumerate(s["hand"]) if c["rank"] in (11, 12, 13)]
                want = sum(1 << i for i in faces[:2])
                codes = [c for c in codes if c == f"use 0 {want}"] if faces else []
            elif pick == "one":
                codes = [c for c in codes if c == "use 0 1"]
            if not codes:
                ok = False
                break
            g.step(codes[0])
            r[w] = (b, snap(g, xi, keys))
        if ok:
            out[name] = (channels(delta(*r[True]), delta(*r[False])), _selfdiff(r[True][0]["self"], r[True][1]["self"]), {})
    # passive limits right after the joker arrives (null vs joker)
    gw, xi = ctx.build(True)
    gb, _ = ctx.build(False)
    sw, sb = snap(gw, xi, keys), snap(gb, xi, keys)
    ch = {k for k in ("hand_size", "debt", "odds", "free_reroll", "joker_slots", "consumable_slots", "hands",
                      "discards") if sw[k] != sb[k]}
    out["inject"] = (ch, False, {})
    # last hand lost: does the joker keep the run alive?
    r = {}
    for w in (True, False):
        g, xi = ctx.build(w)
        s = js(g)
        s["hands_left"] = 1
        put(g, s)
        h = g.clone()
        h.step(f"play {(1 << len(ctx.played)) - 1}")
        sc = js(h)["chips"]
        s["blind"]["chips"] = max(sc * 2, 2)
        put(g, s)
        b = snap(g, xi, keys)
        g.step(f"play {(1 << len(ctx.played)) - 1}")
        r[w] = (b, snap(g, xi, keys))
    ch = set()
    if r[True][1]["phase"] != r[False][1]["phase"]:
        ch.add("survive")
    out["final_loss"] = (ch, False, {})
    return out


def expected(spec):
    """{context: (required channel sets per clause, allowed channels)}"""
    req = defaultdict(list)
    allowed = defaultdict(set)
    for i, c in enumerate(spec["clauses"]):
        ctxs = TIMING_CTX[c["timing"]]
        need, side = EFFECT_CH[c["effect"]]
        ctxs = CONTEXTS + ["shop"] if ctxs == "*" else [ctxs]
        for x in ctxs:
            allowed[x] |= need | side
            if TIMING_CTX[c["timing"]] != "*":
                req[x].append((i, need))
            else:
                req["passive"].append((i, need))
    everything = set().union(*(v[0] | v[1] for v in EFFECT_CH.values())) | {"phase", "survive"}
    for c in spec["clauses"]:      # a created / copied joker may then do anything
        if c["effect"] in ("create_joker", "duplicate_joker") and TIMING_CTX[c["timing"]] != "*":
            allowed[TIMING_CTX[c["timing"]]] |= everything
    allowed["play"] |= allowed["round_end"]
    allowed["final_loss"] |= allowed["round_end"] | allowed["play"]
    allowed["skip_pack"] |= allowed["open_pack"]
    if any(c["effect"] == "retrigger" and c["timing"] == "on_held_card" for c in spec["clauses"]):
        allowed["round_end"] |= {"dollars"}
    return req, allowed


def check_joker(key, spec, n, seed):
    rng = random.Random(f"{seed}:{key}")
    req, allowed = expected(spec)
    copy_neighbour = spec["copy"] is not None
    if copy_neighbour:                     # Blueprint / Brainstorm copy a plain Joker (+4 mult)
        req, allowed = defaultdict(list), defaultdict(set)
        req["play"].append((0, {"mult_add"}))
        allowed["play"] = {"mult_add"}
    seen = defaultdict(Counter)            # ctx -> channel counts
    self_seen = Counter()
    n_ctx = Counter()
    cond_bad = []
    fire = defaultdict(lambda: [0, 0])     # clause -> [fired, eligible]
    for t in range(n):
        ctx = Ctx(rng, key, spec)
        set_live(ctx, spec)
        try:
            obs = joker_contexts(ctx, rng)
        except Exception as ex:            # noqa: BLE001 - report the sim error as a failure
            return {"status": "fail", "reasons": [f"sim error: {ex!r}"], "observed": {}}
        for name, (ch, self_ch, info) in obs.items():
            n_ctx[name] += 1
            for c in ch:
                seen[name][c] += 1
            if self_ch is True:
                self_seen[name] += 1
        # condition -> firing, play clauses
        if "play" in obs and not copy_neighbour:
            ch, _, info = obs["play"]
            s0, hand = info["s0"], info["hand"]
            for i, c in enumerate(spec["clauses"]):
                if TIMING_CTX[c["timing"]] != "play":
                    continue
                need = EFFECT_CH[c["effect"]][0]
                p = predicate(c, ctx, s0, hand)
                others = [j for j, d in enumerate(spec["clauses"]) if j != i and TIMING_CTX[d["timing"]] == "play"
                          and EFFECT_CH[d["effect"]][0] & need]
                fired = bool(ch & need)
                if c["probability"] is not None:
                    fire[i][1] += 1
                    fire[i][0] += fired
                if p is None or others:
                    continue
                if p != fired and len(cond_bad) < 6:
                    cond_bad.append(f"clause {i} cond {c['cond_kind']}={c['cond_value']} was {p} but "
                                    f"{'fired' if fired else 'did not fire'} ({ctx.tmpl}: "
                                    f"{[(x['suit'][0] + RANK_NAME[x['rank']], ENH_KEY[x['enh']]) for x in ctx.played]}"
                                    f", held {[(x['suit'][0] + RANK_NAME[x['rank']]) for x in ctx.held]}, "
                                    f"${ctx.dollars}, hands {ctx.hands_left}, discards {ctx.discards_left})")
    reasons, untest = [], []
    # 1. unexplained channels
    for name, cnt in seen.items():
        extra = {c for c in cnt if c not in allowed[name]}
        if name == "round_end" and "jokers" in extra and spec["key"] == "j_egg":
            pass
        if extra:
            reasons.append(f"{name}: unexpected {sorted(extra)} (in {max(cnt[c] for c in extra)}/{n_ctx[name]})")
    # 2. required channels seen
    for name, clauses in req.items():
        for i, need in clauses:
            c = spec["clauses"][i] if spec["clauses"] else None
            if name == "passive":
                msg = f"passive clause {i} ({c['effect']}) not observed in any context"
                if not any(seen[x][ch] for x in seen for ch in need) and msg not in untest:
                    untest.append(msg)
                continue
            if n_ctx[name] == 0:
                untest.append(f"clause {i}: context {name} not reached")
            elif not any(seen[name][ch] for ch in need):
                untest.append(f"clause {i} ({c['timing']}/{c['effect']}) never observed in {n_ctx[name]} {name} states")
    # 3. conditions
    reasons += cond_bad
    # probabilities
    prob_note = []
    for i, (f, m) in fire.items():
        p = spec["clauses"][i]["probability"]
        if m:
            prob_note.append(f"clause {i}: fired {f}/{m} (p={p:.3g} per trigger)")
    # 4. scaling
    sc = spec.get("scale")
    ok_self = set()
    if sc:
        for x in (SCALE_CTX.get(sc["on"]), RESET_CTX.get(sc.get("reset")), SCALE_CTX.get(sc.get("down_on"))):
            if x:
                ok_self.add(x)
        if sc.get("decay"):
            ok_self |= {"round_end", "play", "discard"}
        tgt = SCALE_CTX.get(sc["on"])
        if tgt is None:
            untest.append(f"scale on {sc['on']}: context not generated")
        elif n_ctx[tgt] and not self_seen[tgt]:
            untest.append(f"scale on {sc['on']} never seen in {n_ctx[tgt]} {tgt} states")
    if any(str(v).startswith("live:") for c in spec["clauses"] for v in c["cond_value"]):
        ok_self.add("round_end")
    for c in spec["clauses"]:      # its own sell value lives in its ability
        if c["effect"] == "sell_value":
            ok_self.add(TIMING_CTX[c["timing"]])
    if "round_end" in ok_self:
        ok_self.add("play")          # a lost last hand ends the round
    if any(c["per"] or c["cond_kind"].endswith("_in_deck_ge") for c in spec["clauses"]):
        ok_self |= set(CONTEXTS)     # the ability caches the count it multiplies (Stencil, Steel, Swashbuckler, ...)
    bad_self = {x: k for x, k in self_seen.items() if x not in ok_self}
    if bad_self:
        reasons.append(f"ability changes outside its scale/refresh contexts: {dict(bad_self)}")
    status = "fail" if reasons else ("untestable" if untest else "pass")
    if status == "untestable" and len(untest) < len([1 for v in req.values() for _ in v]) + bool(sc):
        status = "partial"
    return {"status": status, "reasons": reasons, "untestable": untest, "prob": prob_note,
            "observed": {k: dict(v) for k, v in seen.items()}, "self": dict(self_seen), "n": dict(n_ctx)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--only", default="")
    ap.add_argument("--seed", default="0")
    ap.add_argument("--out", type=Path, default=DATA / "spec_check.json")
    ap.add_argument("--families", default="joker,card_mod,tarot,spectral,planet,voucher")
    a = ap.parse_args()
    if "joker" not in a.families or a.families != "joker":
        import family_checks
    prev = json.loads(a.out.read_text()) if a.out.exists() else {}
    only = set(filter(None, a.only.split(",")))
    for fam in a.families.split(","):
        entries = json.loads((DATA / f"{fam}_spec.json").read_text())["entries"]
        res = prev.get(fam, {})
        for key, spec in entries.items():
            if only and key not in only:
                continue
            r = check_joker(key, spec, a.n, a.seed) if fam == "joker" else family_checks.check(fam, key, spec, a.n,
                                                                                               a.seed)
            res[key] = r
            print(f"{fam}/{key}: {r['status']}" + "".join(f"\n    - {x}" for x in r["reasons"] + r.get("untestable", [])),
                  flush=True)
        prev[fam] = res
    a.out.write_text(json.dumps(prev, indent=1, sort_keys=True) + "\n")
    for fam, res in prev.items():
        print(fam, dict(Counter(r["status"] for r in res.values())))


if __name__ == "__main__":
    main()
