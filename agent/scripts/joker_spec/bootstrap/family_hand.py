"""One-time bootstrap of the hand-annotated semantics of the non-joker families."""
from joker_hand import C


def U(effect, mag=None, val=None, prob=None, per=None, cond="selected_cards", timing="on_use"):
    return C(timing, effect, mag, cond, val, prob, per)


CARD = {}
CARD["m_base"] = dict(kind="enhancement", clauses=[], notes="no enhancement")
CARD["m_bonus"] = dict(kind="enhancement", clauses=[C("on_scored_card", "plus_chips", 30, "self_card")])
CARD["m_mult"] = dict(kind="enhancement", clauses=[C("on_scored_card", "plus_mult", 4, "self_card")])
CARD["m_wild"] = dict(kind="enhancement", clauses=[C("passive", "rule_change", None, "self_card", ["any_suit"])],
                      notes="counts as every suit; cannot be debuffed by suit bosses")
CARD["m_glass"] = dict(kind="enhancement", clauses=[C("on_scored_card", "x_mult", 2, "self_card"),
                                                    C("on_scored_card", "destroy_card", 1, "self_card", prob=0.25)],
                       notes="1 in 4 to shatter after scoring")
CARD["m_steel"] = dict(kind="enhancement", clauses=[C("on_held_card", "x_mult", 1.5, "self_card")],
                       notes="held in hand, not when played (Glass is the opposite)")
CARD["m_stone"] = dict(kind="enhancement", clauses=[C("on_scored_card", "plus_chips", 50, "self_card"),
                                                    C("passive", "rule_change", None, "self_card", ["no_rank_suit"])],
                       notes="no rank or suit; always scores")
CARD["m_gold"] = dict(kind="enhancement", clauses=[C("on_round_end", "money", 3, "card_held")],
                      notes="held in hand at end of round (Gold seal pays when scored instead)")
CARD["m_lucky"] = dict(kind="enhancement", clauses=[C("on_scored_card", "plus_mult", 20, "self_card", prob=0.2),
                                                    C("on_scored_card", "money", 20, "self_card", prob=1 / 15)])
CARD["e_base"] = dict(kind="edition", clauses=[], notes="no edition")
CARD["e_foil"] = dict(kind="edition", clauses=[C("on_scored_card", "plus_chips", 50, "self_card"),
                                               C("joker_pass", "plus_chips", 50, "on_joker")])
CARD["e_holo"] = dict(kind="edition", clauses=[C("on_scored_card", "plus_mult", 10, "self_card"),
                                               C("joker_pass", "plus_mult", 10, "on_joker")])
CARD["e_polychrome"] = dict(kind="edition", clauses=[C("on_scored_card", "x_mult", 1.5, "self_card"),
                                                     C("joker_pass", "x_mult", 1.5, "on_joker")])
CARD["e_negative"] = dict(kind="edition", clauses=[C("passive", "joker_slots", 1, "on_joker"),
                                                   C("passive", "consumable_slots", 1, "on_consumable"),
                                                   C("passive", "hand_size", 1, "self_card")],
                          notes="on a joker +1 joker slot, on a consumable +1 consumable slot, on a playing card"
                                " +1 hand size")
CARD["s_none"] = dict(kind="seal", clauses=[], notes="no seal")
CARD["s_gold"] = dict(kind="seal", clauses=[C("on_scored_card", "money", 3, "self_card")])
CARD["s_red"] = dict(kind="seal", clauses=[C("on_scored_card", "retrigger", 1, "self_card"),
                                           C("on_held_card", "retrigger", 1, "self_card")])
CARD["s_blue"] = dict(kind="seal", clauses=[C("on_round_end", "create_planet", 1, "card_held",
                                              ["live:last_hand_played"])],
                      notes="planet of the last hand played; needs a free consumable slot")
CARD["s_purple"] = dict(kind="seal", clauses=[C("on_discard_card", "create_tarot", 1, "self_card")],
                        notes="needs a free consumable slot")

TAROT = {}
for k, enh, n in (("magician", "lucky", 2), ("empress", "mult", 2), ("heirophant", "bonus", 2), ("lovers", "wild", 1),
                  ("chariot", "steel", 1), ("justice", "glass", 1), ("devil", "gold", 1), ("tower", "stone", 1)):
    TAROT[f"c_{k}"] = dict(clauses=[U("set_enhancement", n, [enh])])
for k, s in (("star", "Diamonds"), ("moon", "Clubs"), ("sun", "Hearts"), ("world", "Spades")):
    TAROT[f"c_{k}"] = dict(clauses=[U("set_suit", 3, [s])])
TAROT["c_fool"] = dict(clauses=[U("create_last_used", 1, cond="none")],
                       notes="copy of the last Tarot or Planet used this run (not The Fool)")
TAROT["c_high_priestess"] = dict(clauses=[U("create_planet", 2, cond="none")], notes="up to free slots")
TAROT["c_emperor"] = dict(clauses=[U("create_tarot", 2, cond="none")], notes="up to free slots")
TAROT["c_hermit"] = dict(clauses=[U("money", 20, cond="none", per="money_doubled_cap")],
                         notes="doubles money, at most +$20")
TAROT["c_wheel_of_fortune"] = dict(clauses=[U("add_edition", 1, ["foil", "holo", "polychrome"], prob=0.25,
                                              cond="random_joker_without_edition")])
TAROT["c_strength"] = dict(clauses=[U("rank_up", 2)], notes="+1 rank to up to 2 cards (K->A, A->2)")
TAROT["c_hanged_man"] = dict(clauses=[U("destroy_card", 2)])
TAROT["c_death"] = dict(clauses=[U("copy_card", 2)], notes="the left selected card becomes a copy of the right one")
TAROT["c_temperance"] = dict(clauses=[U("money", 50, cond="none", per="sell_value_of_jokers")],
                             notes="total sell value of jokers, at most $50")
TAROT["c_judgement"] = dict(clauses=[U("create_joker", 1, ["random"], cond="none")], notes="needs a free joker slot")

SPECTRAL = {}
SPECTRAL["c_familiar"] = dict(clauses=[U("destroy_card", 1, cond="random_hand_card"),
                                       U("create_playing_card", 3, ["face", "enhanced"], cond="none")])
SPECTRAL["c_grim"] = dict(clauses=[U("destroy_card", 1, cond="random_hand_card"),
                                   U("create_playing_card", 2, ["A", "enhanced"], cond="none")])
SPECTRAL["c_incantation"] = dict(clauses=[U("destroy_card", 1, cond="random_hand_card"),
                                          U("create_playing_card", 4, ["numbered", "enhanced"], cond="none")])
for k, s in (("talisman", "gold"), ("deja_vu", "red"), ("trance", "blue"), ("medium", "purple")):
    SPECTRAL[f"c_{k}"] = dict(clauses=[U("add_seal", 1, [s])])
SPECTRAL["c_aura"] = dict(clauses=[U("add_edition", 1, ["foil", "holo", "polychrome"])])
SPECTRAL["c_wraith"] = dict(clauses=[U("create_joker", 1, ["rare"], cond="none"), U("set_money_zero", cond="none")])
SPECTRAL["c_sigil"] = dict(clauses=[U("set_suit", 8, ["random"], cond="all_hand_cards")],
                           notes="every card in hand becomes one random suit")
SPECTRAL["c_ouija"] = dict(clauses=[U("set_rank", 8, ["random"], cond="all_hand_cards"),
                                    U("hand_size", -1, cond="none")],
                           notes="every card in hand becomes one random rank")
SPECTRAL["c_ectoplasm"] = dict(clauses=[U("add_edition", 1, ["negative"], cond="random_joker_without_edition"),
                                        U("hand_size", -1, cond="none")],
                               notes="the hand-size cost grows by 1 each use")
SPECTRAL["c_immolate"] = dict(clauses=[U("destroy_card", 5, cond="random_hand_card"), U("money", 20, cond="none")])
SPECTRAL["c_ankh"] = dict(clauses=[U("duplicate_joker", 1, cond="random_joker"),
                                   U("destroy_joker", 1, cond="all_other_jokers")],
                          notes="copy of a random joker; destroys the others (not eternal); the copy loses Negative")
SPECTRAL["c_hex"] = dict(clauses=[U("add_edition", 1, ["polychrome"], cond="random_joker_without_edition"),
                                  U("destroy_joker", 1, cond="all_other_jokers")])
SPECTRAL["c_cryptid"] = dict(clauses=[U("copy_card", 2)], notes="2 copies of the selected card added to the deck")
SPECTRAL["c_soul"] = dict(clauses=[U("create_joker", 1, ["legendary"], cond="none")])
SPECTRAL["c_black_hole"] = dict(clauses=[U("level_hand", 1, ["all"], cond="none")])

PLANET = {}  # all auto from game.lua (hand_type, l_chips, l_mult)

VOUCHER = {}
for k, eff, res, notes in (
        ("overstock_norm", "plus", "shop_slots", ""), ("overstock_plus", "plus", "shop_slots", ""),
        ("clearance_sale", "discount_pct", "shop_prices", ""), ("liquidation", "discount_pct", "shop_prices", ""),
        ("hone", "rate_mult", "edition_rate", ""), ("glow_up", "rate_mult", "edition_rate", ""),
        ("reroll_surplus", "minus", "reroll_cost", ""), ("reroll_glut", "minus", "reroll_cost", ""),
        ("crystal_ball", "plus", "consumable_slots", ""),
        ("omen_globe", "rule_change", "spectral_in_arcana", "Spectral cards may appear in Arcana packs"),
        ("telescope", "rule_change", "celestial_pack_contents",
         "Celestial packs always contain the planet of the most played hand"),
        ("observatory", "x_mult", "held_planet", "each held Planet gives X1.5 Mult for its hand"),
        ("grabber", "plus", "hands", ""), ("nacho_tong", "plus", "hands", ""),
        ("wasteful", "plus", "discards", ""), ("recyclomancy", "plus", "discards", ""),
        ("tarot_merchant", "rate_set", "tarot_rate", "shop tarot weight 4 -> 9.6"),
        ("tarot_tycoon", "rate_set", "tarot_rate", "shop tarot weight -> 32"),
        ("planet_merchant", "rate_set", "planet_rate", "shop planet weight 4 -> 9.6"),
        ("planet_tycoon", "rate_set", "planet_rate", "shop planet weight -> 32"),
        ("seed_money", "set", "interest_cap", "max interest $10"), ("money_tree", "set", "interest_cap",
                                                                    "max interest $20"),
        ("blank", "none", "none", "does nothing"), ("antimatter", "plus", "joker_slots", ""),
        ("magic_trick", "rate_set", "playing_card_rate", "playing cards can appear in the shop"),
        ("illusion", "rule_change", "shop_playing_card_mods",
         "shop playing cards may have an enhancement, edition or seal"),
        ("hieroglyph", "minus", "ante", "-1 ante and -1 hand per round"),
        ("petroglyph", "minus", "ante", "-1 ante and -1 discard per round"),
        ("directors_cut", "rule_change", "boss_reroll", "reroll the Boss Blind once per ante for $10"),
        ("retcon", "rule_change", "boss_reroll", "unlimited Boss rerolls for $10"),
        ("paint_brush", "plus", "hand_size", ""), ("palette", "plus", "hand_size", "")):
    VOUCHER[f"v_{k}"] = dict(effect=eff, resource=res, notes=notes)
VOUCHER["v_hieroglyph"]["extra_effects"] = [{"effect": "minus", "resource": "hands", "magnitude": 1}]
VOUCHER["v_petroglyph"]["extra_effects"] = [{"effect": "minus", "resource": "discards", "magnitude": 1}]
# Magnitudes the game.lua config holds in another form (or not at all).
VOUCHER_MAG = {"v_overstock_norm": 1, "v_overstock_plus": 1, "v_crystal_ball": 1, "v_hieroglyph": 1,
               "v_petroglyph": 1, "v_blank": 0, "v_tarot_merchant": 9.6, "v_planet_merchant": 9.6,
               "v_tarot_tycoon": 32, "v_planet_tycoon": 32}
