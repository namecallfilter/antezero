"""Bootstrap of bosses, tags, boosters, decks and stakes (hand), with produces lists where no rule applies."""
from joker_hand import C


def B(effect, mag=None, cond="none", val=None, prob=None, per=None, timing="blind_active"):
    return C(timing, effect, mag, cond, val, prob, per)


BOSS = {
    "bl_small": dict(clauses=[], notes="no effect"), "bl_big": dict(clauses=[], notes="no effect"),
    "bl_hook": dict(clauses=[B("destroy_card", 2, "random_hand_card", timing="on_hand_played")],
                    notes="discards 2 random held cards per hand played"),
    "bl_ox": dict(clauses=[B("set_money_zero", None, "hand_is", ["live:most_played"], timing="on_hand_played")],
                  notes="playing the most played hand sets money to $0"),
    "bl_house": dict(clauses=[B("face_down", None, "first_hand_drawn")]),
    "bl_wall": dict(clauses=[B("blind_size", 2)], notes="extra large blind (4x base)"),
    "bl_wheel": dict(clauses=[B("face_down", None, "card_drawn", prob=1 / 7)]),
    "bl_arm": dict(clauses=[B("level_down", 1, "hand_is", ["live:played_hand"], timing="on_hand_played")]),
    "bl_club": dict(clauses=[B("debuff_cards", None, "card_suit", ["Clubs"])]),
    "bl_fish": dict(clauses=[B("face_down", None, "card_drawn_after_play")]),
    "bl_psychic": dict(clauses=[B("restrict_hands", None, "hand_size_ge", [5])], notes="must play 5 cards"),
    "bl_goad": dict(clauses=[B("debuff_cards", None, "card_suit", ["Spades"])]),
    "bl_water": dict(clauses=[B("set_discards", 0)]),
    "bl_window": dict(clauses=[B("debuff_cards", None, "card_suit", ["Diamonds"])]),
    "bl_manacle": dict(clauses=[B("hand_size", -1)]),
    "bl_eye": dict(clauses=[B("restrict_hands", None, "hand_type_repeat")], notes="no repeat hand types this round"),
    "bl_mouth": dict(clauses=[B("restrict_hands", None, "hand_not_first_type")], notes="only one hand type this round"),
    "bl_plant": dict(clauses=[B("debuff_cards", None, "card_rankclass", ["face"])]),
    "bl_serpent": dict(clauses=[B("draw_limit", 3)], notes="always draws 3 cards after play or discard"),
    "bl_pillar": dict(clauses=[B("debuff_cards", None, "card_played_this_ante")]),
    "bl_needle": dict(clauses=[B("set_hands", 1)]),
    "bl_head": dict(clauses=[B("debuff_cards", None, "card_suit", ["Hearts"])]),
    "bl_tooth": dict(clauses=[B("money", -1, "none", per="cards_played", timing="on_hand_played")]),
    "bl_flint": dict(clauses=[B("halve_base", 0.5)], notes="base chips and mult are halved"),
    "bl_mark": dict(clauses=[B("face_down", None, "card_rankclass", ["face"])]),
    "bl_final_acorn": dict(clauses=[B("shuffle_jokers", None, timing="on_blind_select")],
                           notes="flips and shuffles all jokers"),
    "bl_final_leaf": dict(clauses=[B("debuff_cards", None, "all_cards")], notes="until a joker is sold"),
    "bl_final_vessel": dict(clauses=[B("blind_size", 3)], notes="very large blind (6x base)"),
    "bl_final_heart": dict(clauses=[B("debuff_joker", 1, "random_joker", timing="on_hand_played")]),
    "bl_final_bell": dict(clauses=[B("force_select", 1, "random_hand_card")], notes="one card is always selected"),
}

T = lambda effect, mag=None, cond="none", val=None, per=None, timing="on_tag_trigger": C(timing, effect, mag, cond, val, per=per)
TAG = {
    "tag_uncommon": dict(clauses=[T("free_shop_item", 1, "none", ["uncommon"])]),
    "tag_rare": dict(clauses=[T("free_shop_item", 1, "none", ["rare"])]),
    "tag_negative": dict(clauses=[T("add_edition", 1, "none", ["negative"])], notes="next base-edition shop joker"),
    "tag_foil": dict(clauses=[T("add_edition", 1, "none", ["foil"])]),
    "tag_holo": dict(clauses=[T("add_edition", 1, "none", ["holo"])]),
    "tag_polychrome": dict(clauses=[T("add_edition", 1, "none", ["polychrome"])]),
    "tag_investment": dict(clauses=[T("money", 25, "boss_defeated")]),
    "tag_voucher": dict(clauses=[T("create_voucher", 1)]),
    "tag_boss": dict(clauses=[T("reroll_boss", 1)]),
    "tag_standard": dict(clauses=[T("create_pack", 1)]), "tag_charm": dict(clauses=[T("create_pack", 1)]),
    "tag_meteor": dict(clauses=[T("create_pack", 1)]), "tag_buffoon": dict(clauses=[T("create_pack", 1)]),
    "tag_ethereal": dict(clauses=[T("create_pack", 1)]),
    "tag_handy": dict(clauses=[T("money", 1, per="hands_played_run")]),
    "tag_garbage": dict(clauses=[T("money", 1, per="unused_discards_run")]),
    "tag_coupon": dict(clauses=[T("shop_discount", 1)], notes="initial shop cards and packs are free"),
    "tag_double": dict(clauses=[T("create_tag", 1)], notes="copy of the next tag taken"),
    "tag_juggle": dict(clauses=[T("hand_size", 3)], notes="next round only"),
    "tag_d_six": dict(clauses=[T("free_reroll", 1)], notes="rerolls start at $0 in the next shop"),
    "tag_top_up": dict(clauses=[T("create_joker", 2, "none", ["common"])]),
    "tag_skip": dict(clauses=[T("money", 5, per="blinds_skipped")]),
    "tag_orbital": dict(clauses=[T("level_hand", 3, "none", ["random"])]),
    "tag_economy": dict(clauses=[T("money", 40, per="money_doubled_cap")], notes="doubles money, at most +$40"),
}

D = lambda effect, mag=None, cond="none", val=None, per=None: C("on_run_start", effect, mag, cond, val, per=per)
DECK = {
    "b_red": dict(clauses=[D("plus_discards", 1)]), "b_blue": dict(clauses=[D("plus_hands", 1)]),
    "b_yellow": dict(clauses=[D("money", 10)]),
    "b_green": dict(clauses=[D("money", 2, per="hands_left"), D("money", 1, per="discards_left"),
                             D("no_interest")]),
    "b_black": dict(clauses=[D("joker_slots", 1), D("plus_hands", -1)]),
    "b_magic": dict(clauses=[D("create_voucher", 1, val=[]), D("create_tarot", 2)]),
    "b_nebula": dict(clauses=[D("create_voucher", 1), D("consumable_slots", -1)]),
    "b_ghost": dict(clauses=[D("create_spectral", 1), D("rule_change", None, val=["spectral_in_shop"])]),
    "b_abandoned": dict(clauses=[D("remove_cards", 12, "card_rankclass", ["face"])]),
    "b_checkered": dict(clauses=[D("set_suit", 52, "all_cards", ["Spades", "Hearts"])],
                        notes="26 Spades and 26 Hearts"),
    "b_zodiac": dict(clauses=[D("create_voucher", 3)]),
    "b_painted": dict(clauses=[D("hand_size", 2), D("joker_slots", -1)]),
    "b_anaglyph": dict(clauses=[C("on_boss_defeated", "create_tag", 1, "none", ["double"])]),
    "b_plasma": dict(clauses=[D("balance_chips_mult"), D("blind_size", 2)]),
    "b_erratic": dict(clauses=[D("set_rank", 52, "all_cards", ["random"]), D("set_suit", 52, "all_cards", ["random"])]),
    "b_challenge": dict(clauses=[], notes="challenge runs only"),
}

STAKE = {
    "stake_white": dict(level=1, clauses=[], notes="base difficulty"),
    "stake_red": dict(level=2, clauses=[D("no_blind_reward", None, "none", ["small_blind"])]),
    "stake_green": dict(level=3, clauses=[D("blind_scaling", 1)]),
    "stake_black": dict(level=4, clauses=[D("eternal_sticker", 0.3)]),
    "stake_blue": dict(level=5, clauses=[D("plus_discards", -1)]),
    "stake_purple": dict(level=6, clauses=[D("blind_scaling", 2)]),
    "stake_orange": dict(level=7, clauses=[D("perishable_sticker", 0.3)]),
    "stake_gold": dict(level=8, clauses=[D("rental_sticker", 0.3)]),
}
for k in STAKE:
    STAKE[k]["notes"] = (STAKE[k].get("notes", "") + "; includes every lower stake").strip("; ")

# produces that no pool rule derives (target, weight, role, rule)
P = lambda t, w=1.0, role="creates", rule="named in the game data": {"target": t, "weight": w, "role": role, "rule": rule}
PRODUCES = {
    "b_magic": [P("v_crystal_ball"), P("c_fool", 2.0, rule="2 copies")],
    "b_nebula": [P("v_telescope")], "b_ghost": [P("c_hex")],
    "b_zodiac": [P("v_tarot_merchant"), P("v_planet_merchant"), P("v_overstock_norm")],
    "b_anaglyph": [P("tag_double")], "tag_double": [P("concept:next_tag", role="copies")],
    "tag_standard": [P("p_standard_mega_1")], "tag_charm": [P("p_arcana_mega_1")],
    "tag_meteor": [P("p_celestial_mega_1")], "tag_buffoon": [P("p_buffoon_mega_1")],
    "tag_ethereal": [P("p_spectral_normal_1")],
    "tag_boss": [P("concept:boss_blind", role="rerolls")],
    "j_diet_cola": [P("tag_double")],
    "j_perkeo": [P("concept:held_consumable", role="copies"), P("e_negative", role="edition")],
    "j_invisible": [P("concept:held_joker", role="copies")], "c_ankh": [P("concept:held_joker", role="copies")],
    "j_dna": [P("concept:selected_card", role="copies")], "c_death": [P("concept:selected_card", role="copies")],
    "c_cryptid": [P("concept:selected_card", 2.0, role="copies")],
    "j_marble": [P("m_stone")], "j_midas_mask": [P("m_gold", role="converts_to")],
    "j_vampire": [P("m_base", role="converts_to")],
    "j_blueprint": [P("concept:right_joker", role="copies")], "j_brainstorm": [P("concept:leftmost_joker", role="copies")],
    "j_space": [P("concept:played_hand", role="levels")], "j_burnt": [P("concept:discarded_hand", role="levels")],
    "bl_arm": [P("concept:played_hand", role="levels_down")], "bl_ox": [P("concept:most_played_hand", role="condition")],
    "j_luchador": [P("concept:boss_blind", role="disables")], "j_chicot": [P("concept:boss_blind", role="disables")],
    "c_fool": [P("concept:last_tarot_planet", role="copies")],
}
