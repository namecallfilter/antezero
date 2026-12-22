"""The `produces` links of every spec entry: the concrete entities (or concepts) an effect can create, convert to,
level, or condition on, each with a probability weight and the rule that gave it.

Rules (source `auto:pool_rule`) are derived from the clauses and the pool tables; links no rule covers are hand entries
(source `hand`) kept in the spec file. Weights are the chance that one produced item is that target, under the base
deck and default pools (no vouchers, no Showman, no "already owned" exclusions); `rule` says how.
"""

SUITS = ["Spades", "Hearts", "Clubs", "Diamonds"]
RANKS = ["2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A"]
RANK_CH = {"10": "T"}
VISIBLE_HANDS = ["High Card", "Pair", "Two Pair", "Three of a Kind", "Straight", "Flush", "Full House",
                 "Four of a Kind", "Straight Flush"]
ALL_HANDS = VISIBLE_HANDS + ["Five of a Kind", "Flush House", "Flush Five"]
RARITY_ODDS = {"common": 0.70, "uncommon": 0.25, "rare": 0.05}
EDITION_ODDS = {"foil": 0.5, "holo": 0.35, "polychrome": 0.15}   # poll_edition(guaranteed, no negative)
SECRET_PLANETS = {"c_planet_x", "c_ceres", "c_eris"}
HIDDEN_SPECTRALS = {"c_soul", "c_black_hole"}
ENHS = ["bonus", "mult", "wild", "glass", "steel", "stone", "gold", "lucky"]


def card_key(suit, rank):
    return f"card_{suit[0]}{RANK_CH.get(rank, rank)}"


def P(target, weight, role, rule):
    return {"target": target, "weight": round(weight, 6), "role": role, "rule": rule, "source": "auto:pool_rule"}


class Pools:
    def __init__(self, specs):
        j = specs["joker"]
        self.jokers = {r: [k for k, e in j.items() if e["rarity"] == r] for r in ("common", "uncommon", "rare",
                                                                                 "legendary")}
        self.tarots = list(specs["tarot"])
        self.planets = [k for k in specs["planet"] if k not in SECRET_PLANETS]
        self.all_planets = list(specs["planet"])
        self.planet_of = {e["clauses"][0]["cond_value"][0]: k for k, e in specs["planet"].items()}
        self.spectrals = [k for k in specs["spectral"] if k not in HIDDEN_SPECTRALS]
        self.vouchers1 = [k for k, e in specs["voucher"].items() if e["tier"] == 1]

    def jokers_of(self, val):
        if val in (["random"], []):
            out = []
            for r, p in RARITY_ODDS.items():
                out += [P(k, p / len(self.jokers[r]), "creates",
                          f"rarity roll {r} {p:.2f} / {len(self.jokers[r])} {r} jokers") for k in self.jokers[r]]
            return out
        r = val[0]
        return [P(k, 1 / len(self.jokers[r]), "creates", f"uniform over {len(self.jokers[r])} {r} jokers")
                for k in self.jokers[r]]


def uniform(keys, role, what):
    return [P(k, 1 / len(keys), role, f"uniform over {len(keys)} {what}") for k in keys]


def cards(filter_fn, what):
    ks = [card_key(s, r) for s in SUITS for r in RANKS if filter_fn(s, r)]
    return uniform(ks, "creates", what)


def live_values(v):
    """A live:<col> condition value -> the values it can take."""
    if v in ("live:ancient_suit", "live:castle_suit"):
        return uniform([f"suit:{s}" for s in SUITS], "condition_value", "suits (re-rolled each round)")
    if v == "live:idol_card":
        return (uniform([f"rank:{r}" for r in RANKS], "condition_value", "ranks (a random deck card; base deck)") +
                uniform([f"suit:{s}" for s in SUITS], "condition_value", "suits (a random deck card; base deck)"))
    if v == "live:mail_rank":
        return uniform([f"rank:{r}" for r in RANKS], "condition_value", "ranks (a random deck card; base deck)")
    if v == "live:todo_hand":
        return uniform([f"hand:{h}" for h in VISIBLE_HANDS], "condition_value",
                       "visible hand types (re-rolled each round)")
    if v in ("live:last_hand_played", "live:most_played", "live:played_hand"):
        return uniform([f"hand:{h}" for h in ALL_HANDS], "condition_value", "hand types (state-dependent)")
    return []


def rules(fam, key, e, pools, hand_keys):
    out = []
    for c in e.get("clauses", []):
        eff, val = c["effect"], c["cond_value"]
        for v in val:
            if isinstance(v, str) and v.startswith("live:"):
                out += live_values(v)
        if key in hand_keys and eff.startswith(("create_", "copy")):
            continue
        if eff == "create_joker" or eff == "free_shop_item":
            out += pools.jokers_of(val)
        elif eff == "create_tarot":
            out += uniform(pools.tarots, "creates", "Tarots")
        elif eff == "create_planet":
            if any(str(v).startswith("live:") for v in val):
                out += uniform(pools.all_planets, "creates", "Planets (the last hand's planet; state-dependent)")
            else:
                out += uniform(pools.planets, "creates", "unlocked Planets (secret planets excluded)")
        elif eff == "create_spectral":
            out += uniform(pools.spectrals, "creates", "Spectrals (Soul / Black Hole are hidden)")
        elif eff == "create_playing_card":
            if "face" in val:
                out += cards(lambda s, r: r in ("J", "Q", "K"), "face cards")
            elif "A" in val:
                out += cards(lambda s, r: r == "A", "Aces")
            elif "numbered" in val:
                out += cards(lambda s, r: r not in ("J", "Q", "K", "A"), "numbered cards")
            elif "random_seal" in val or "stone" in val:
                out += cards(lambda s, r: True, "cards")
            if "enhanced" in val:
                out += uniform([f"m_{x}" for x in ENHS], "enhancement", "enhancements")
            if "random_seal" in val:
                out += uniform(["s_gold", "s_red", "s_blue", "s_purple"], "seal", "seals")
        elif eff == "set_enhancement":
            out += [P(f"m_{val[0]}", 1, "converts_to", "named")]
        elif eff == "set_suit":
            ss = SUITS if val == ["random"] else val
            out += uniform([f"suit:{s}" for s in ss], "converts_to", "suits")
        elif eff == "set_rank":
            out += uniform([f"rank:{r}" for r in RANKS], "converts_to", "ranks")
        elif eff == "add_edition":
            p = c["probability"] or 1
            note = f" x {p:.3g} chance" if c["probability"] else ""
            if len(val) == 1:
                out += [P(f"e_{val[0]}", p, "edition", "named" + note)]
            else:
                out += [P(f"e_{x}", EDITION_ODDS[x] * p, "edition", "poll_edition odds, no Negative" + note)
                        for x in val]
        elif eff == "add_seal":
            out += [P(f"s_{val[0]}", 1, "seal", "named")]
        elif eff == "level_hand":
            if val == ["all"]:
                out += [P(f"hand:{h}", 1, "levels", "every hand type") for h in ALL_HANDS]
            elif val == ["random"]:
                out += uniform([f"hand:{h}" for h in VISIBLE_HANDS], "levels", "visible hand types")
            elif val:
                out += [P(f"hand:{val[0]}", 1, "levels", "named")]
        elif eff == "create_tag" and val:
            out += [P(f"tag_{val[0]}", 1, "creates", "named")]
        elif eff == "create_voucher":
            out += uniform(pools.vouchers1, "creates", "tier-1 vouchers (approx.: next voucher in the pool)")
        elif eff == "create_last_used":
            ks = [k for k in pools.tarots if k != key] + pools.all_planets
            out += uniform(ks, "creates", "Tarots and Planets (state: the last one used; uniform shown)")
        elif eff == "destroy_joker" and c["cond_kind"] == "all_other_jokers":
            out += [P("concept:other_jokers", 1, "destroys", "every other joker (not Eternal)")]
        elif eff in ("money", "set_money_zero", "hand_size") and fam in ("tarot", "spectral"):
            cap = f", at most ${c['magnitude']}" if c["per"] else ""
            out += [P(f"effect:{eff}", 1, "modifies", f"{eff} {c['magnitude']}{cap}")]
        elif eff in ("destroy_card", "rank_up") and c["cond_kind"] == "selected_cards":
            out += [P("concept:selected_card", 1, "modifies", "the selected cards")]
        elif eff == "destroy_card" and c["cond_kind"] == "random_hand_card":
            out += [P("concept:held_card", 1, "destroys", "random cards in hand")]
    if fam == "planet":
        h = e["clauses"][0]["cond_value"][0]
        out += [P(f"hand:{h}", 1, "levels", "the planet's hand")]
    if fam == "booster":
        k = e["pack_kind"]
        if k == "arcana":
            out += uniform(pools.tarots, "contains", "Tarots (Omen Globe adds Spectrals)")
        elif k == "celestial":
            out += uniform(pools.planets, "contains", "unlocked Planets")
        elif k == "spectral":
            out += uniform(pools.spectrals, "contains", "Spectrals")
        elif k == "buffoon":
            out += [dict(x, role="contains") for x in pools.jokers_of([])]
        elif k == "standard":
            out += [dict(x, role="contains") for x in cards(lambda s, r: True, "cards")]
            out += [P(f"m_{x}", 0.4 / 8, "enhancement", "40% enhanced, uniform over 8") for x in ENHS]
            out += [P(s, 0.2 / 4, "seal", "20% sealed, uniform over 4") for s in ("s_gold", "s_red", "s_blue",
                                                                                     "s_purple")]
    if fam == "voucher":
        if e["requires"]:
            out += [P(e["requires"], 1, "requires", "VOUCHER_DEFS.requires")]
    return out


def build_all(specs, hand_produces):
    pools = Pools(specs)
    tier2 = {e["requires"]: k for k, e in specs["voucher"].items() if e["requires"]}
    for fam, entries in specs.items():
        for key, e in entries.items():
            hand = [dict(x, source="hand") for x in (hand_produces.get(key) or
                                                     [x for x in e.get("produces", []) if x["source"] == "hand"])]
            auto = rules(fam, key, e, pools, {key} if any(x["role"] == "creates" for x in hand) else set())
            if fam == "voucher" and key in tier2:
                auto.append(P(tier2[key], 1, "unlocks", "VOUCHER_DEFS.requires"))
            e["produces"] = hand + auto
