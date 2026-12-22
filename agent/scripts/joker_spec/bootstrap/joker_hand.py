"""One-time bootstrap of the hand-annotated joker semantics (seeds sim/data/joker_spec.json; the JSON is then the source
of truth). C(timing, effect, magnitude, cond_kind, cond_value, prob, per, first_only)."""


def C(timing, effect, mag=None, cond="none", val=None, prob=None, per=None, first_only=False):
    return {"timing": timing, "effect": effect, "magnitude": mag, "cond_kind": cond, "cond_value": val or [],
            "probability": prob, "per": per, "first_only": first_only}


def S(on, step, reset=None, decay=None, on_value=None):
    return {"on": on, "on_value": on_value or [], "step": step, "reset": reset, "decay": decay}


SUIT = {"greedy": "Diamonds", "lusty": "Hearts", "wrathful": "Spades", "gluttenous": "Clubs"}
J = {}
J["j_joker"] = dict(clauses=[C("joker_pass", "plus_mult", 4)])
for k, s in SUIT.items():
    J[f"j_{k}_joker"] = dict(clauses=[C("on_scored_card", "plus_mult", 3, "card_suit", [s])])
for k, (h, m, eff) in {"jolly": ("Pair", 8, "plus_mult"), "zany": ("Three of a Kind", 12, "plus_mult"),
                       "mad": ("Two Pair", 10, "plus_mult"), "crazy": ("Straight", 12, "plus_mult"),
                       "droll": ("Flush", 10, "plus_mult"), "sly": ("Pair", 50, "plus_chips"),
                       "wily": ("Three of a Kind", 100, "plus_chips"), "clever": ("Two Pair", 80, "plus_chips"),
                       "devious": ("Straight", 100, "plus_chips"), "crafty": ("Flush", 80, "plus_chips"),
                       "duo": ("Pair", 2, "x_mult"), "trio": ("Three of a Kind", 3, "x_mult"),
                       "family": ("Four of a Kind", 4, "x_mult"), "order": ("Straight", 3, "x_mult"),
                       "tribe": ("Flush", 2, "x_mult")}.items():
    J[f"j_{k}"] = dict(clauses=[C("joker_pass", eff, m, "hand_contains", [h])])
J["j_half"] = dict(clauses=[C("joker_pass", "plus_mult", 20, "hand_size_le", [3])])
J["j_stencil"] = dict(clauses=[C("joker_pass", "x_mult", 1, per="empty_joker_slots")],
                      notes="X1 per empty joker slot, Stencil itself counts as empty")
J["j_four_fingers"] = dict(clauses=[C("passive", "rule_change", cond="none", val=["Flush", "Straight"])],
                           notes="Flushes and Straights can be made with 4 cards")
J["j_mime"] = dict(clauses=[C("on_held_card", "retrigger", 1)], notes="retriggers all held-in-hand card abilities")
J["j_credit_card"] = dict(clauses=[C("passive", "debt", 20)])
J["j_ceremonial"] = dict(clauses=[C("on_blind_select", "destroy_joker", 1, "joker_right_neighbour"),
                                  C("joker_pass", "plus_mult", "live:mult")],
                         scale=S("blind_select_destroy", "twice_destroyed_sell_value"),
                         notes="destroys the joker to its right (not eternal) and adds 2x its sell value to its mult")
J["j_banner"] = dict(clauses=[C("joker_pass", "plus_chips", 30, per="discards_left")])
J["j_mystic_summit"] = dict(clauses=[C("joker_pass", "plus_mult", 15, "discards_left_eq", [0])])
J["j_marble"] = dict(clauses=[C("on_blind_select", "create_playing_card", 1, val=["stone"])],
                     notes="adds a Stone card to the deck")
J["j_loyalty_card"] = dict(clauses=[C("joker_pass", "x_mult", 4, "every_n_hands", [5])],
                           scale=S("hand_played", -1, reset="counter_zero"), notes="countdown of 5 hands")
J["j_8_ball"] = dict(clauses=[C("on_scored_card", "create_tarot", 1, "card_rank", ["8"], prob=0.25)],
                     notes="needs a free consumable slot")
J["j_misprint"] = dict(clauses=[C("joker_pass", "plus_mult", "random:0-23")])
J["j_dusk"] = dict(clauses=[C("on_scored_card", "retrigger", 1, "final_hand_of_round")])
J["j_raised_fist"] = dict(clauses=[C("on_held_card", "plus_mult", 2, "held_lowest_rank", per="rank_value")],
                          notes="adds 2x the rank of the lowest held card")
J["j_chaos"] = dict(clauses=[C("passive", "free_reroll", 1)])
J["j_fibonacci"] = dict(clauses=[C("on_scored_card", "plus_mult", 8, "card_rank", ["2", "3", "5", "8", "A"])])
J["j_steel_joker"] = dict(clauses=[C("joker_pass", "x_mult", 0.2, per="steel_cards_in_full_deck")],
                          notes="X(1 + 0.2 per Steel card)")
J["j_scary_face"] = dict(clauses=[C("on_scored_card", "plus_chips", 30, "card_rankclass", ["face"])])
J["j_abstract"] = dict(clauses=[C("joker_pass", "plus_mult", 3, per="jokers_held")])
J["j_delayed_grat"] = dict(clauses=[C("on_round_end", "money", 2, "no_discards_used", per="discards_left")])
J["j_hack"] = dict(clauses=[C("on_scored_card", "retrigger", 1, "card_rank", ["2", "3", "4", "5"])])
J["j_pareidolia"] = dict(clauses=[C("passive", "rule_change", val=["face"])], notes="all cards count as face cards")
J["j_gros_michel"] = dict(clauses=[C("joker_pass", "plus_mult", 15),
                                   C("on_round_end", "destroy_joker", 1, "self", prob=1 / 6)],
                          notes="destroyed: Cavendish can then appear")
J["j_even_steven"] = dict(clauses=[C("on_scored_card", "plus_mult", 4, "card_rank", ["2", "4", "6", "8", "10"])])
J["j_odd_todd"] = dict(clauses=[C("on_scored_card", "plus_chips", 31, "card_rank", ["3", "5", "7", "9", "A"])])
J["j_scholar"] = dict(clauses=[C("on_scored_card", "plus_chips", 20, "card_rank", ["A"]),
                               C("on_scored_card", "plus_mult", 4, "card_rank", ["A"])])
J["j_business"] = dict(clauses=[C("on_scored_card", "money", 2, "card_rankclass", ["face"], prob=0.5)])
J["j_supernova"] = dict(clauses=[C("joker_pass", "plus_mult", 1, per="times_hand_type_played")])
J["j_ride_the_bus"] = dict(clauses=[C("joker_pass", "plus_mult", "live:mult")],
                           scale=S("hand_played_without_scoring_face", 1, reset="face_card_scored"))
J["j_space"] = dict(clauses=[C("on_hand_played", "level_hand", 1, prob=0.25)])
J["j_egg"] = dict(clauses=[C("on_round_end", "sell_value", 3, "self")])
J["j_burglar"] = dict(clauses=[C("on_blind_select", "plus_hands", 3), C("on_blind_select", "lose_all_discards")])
J["j_blackboard"] = dict(clauses=[C("joker_pass", "x_mult", 3, "held_all_suits", ["Spades", "Clubs"])],
                         notes="all cards held in hand are Spades or Clubs (vacuously true with an empty hand)")
J["j_runner"] = dict(clauses=[C("joker_pass", "plus_chips", "live:chips")],
                     scale=S("hand_contains", 15, on_value=["Straight"]))
J["j_ice_cream"] = dict(clauses=[C("joker_pass", "plus_chips", "live:chips")],
                        scale=S("hand_played", -5, decay=True), notes="starts at 100, destroyed at 0")
J["j_dna"] = dict(clauses=[C("on_hand_played", "create_playing_card", 1, "first_hand_single_card")],
                  notes="copies the single played card into the deck and draws it")
J["j_splash"] = dict(clauses=[C("passive", "rule_change")], notes="every played card scores")
J["j_blue_joker"] = dict(clauses=[C("joker_pass", "plus_chips", 2, per="cards_in_draw_pile")])
J["j_sixth_sense"] = dict(clauses=[C("on_hand_played", "destroy_card", 1, "first_hand_single_card", ["6"]),
                                   C("on_hand_played", "create_spectral", 1, "first_hand_single_card", ["6"])],
                          notes="needs a free consumable slot for the Spectral")
J["j_constellation"] = dict(clauses=[C("joker_pass", "x_mult", "live:x_mult")],
                            scale=S("planet_used", 0.1))
J["j_hiker"] = dict(clauses=[C("on_scored_card", "card_perma_chips", 5)])
J["j_faceless"] = dict(clauses=[C("on_discard_action", "money", 5, "discard_face_count_ge", [3])])
J["j_green_joker"] = dict(clauses=[C("joker_pass", "plus_mult", "live:mult")],
                          scale=S("hand_played", 1, decay="discard:-1"))
J["j_superposition"] = dict(clauses=[C("on_hand_played", "create_tarot", 1, "hand_contains_and_rank",
                                       ["Straight", "A"])], notes="needs a free consumable slot")
J["j_todo_list"] = dict(clauses=[C("on_hand_played", "money", 4, "hand_is", ["live:todo_hand"])],
                        notes="the hand changes at the end of each round")
J["j_cavendish"] = dict(clauses=[C("joker_pass", "x_mult", 3),
                                 C("on_round_end", "destroy_joker", 1, "self", prob=1 / 1000)])
J["j_card_sharp"] = dict(clauses=[C("joker_pass", "x_mult", 3, "hand_type_already_played_this_round")])
J["j_red_card"] = dict(clauses=[C("joker_pass", "plus_mult", "live:mult")], scale=S("pack_skipped", 3))
J["j_madness"] = dict(clauses=[C("on_blind_select", "destroy_joker", 1, "random_other_joker"),
                               C("joker_pass", "x_mult", "live:x_mult")],
                      scale=S("blind_select_non_boss", 0.5), notes="only on Small or Big Blind")
J["j_square"] = dict(clauses=[C("joker_pass", "plus_chips", "live:chips")],
                     scale=S("hand_size_eq", 4, on_value=[4]))
J["j_seance"] = dict(clauses=[C("on_hand_played", "create_spectral", 1, "hand_is", ["Straight Flush"])],
                     notes="needs a free consumable slot")
J["j_riff_raff"] = dict(clauses=[C("on_blind_select", "create_joker", 2, val=["common"])],
                        notes="needs free joker slots")
J["j_vampire"] = dict(clauses=[C("before_scoring", "modify_card_enhancement", 1, "card_enhancement", ["any"]),
                               C("joker_pass", "x_mult", "live:x_mult")],
                      scale=S("enhanced_card_scored", 0.1), notes="removes the enhancement of scoring enhanced cards")
J["j_shortcut"] = dict(clauses=[C("passive", "rule_change", val=["Straight"])], notes="straights may skip 1 rank")
J["j_hologram"] = dict(clauses=[C("joker_pass", "x_mult", "live:x_mult")], scale=S("card_added_to_deck", 0.25))
J["j_vagabond"] = dict(clauses=[C("on_hand_played", "create_tarot", 1, "money_le", [4])],
                       notes="needs a free consumable slot")
J["j_baron"] = dict(clauses=[C("on_held_card", "x_mult", 1.5, "card_rank", ["K"])])
J["j_cloud_9"] = dict(clauses=[C("on_round_end", "money", 1, per="nines_in_full_deck")])
J["j_rocket"] = dict(clauses=[C("on_round_end", "money", "live:dollars")], scale=S("boss_defeated", 2))
J["j_obelisk"] = dict(clauses=[C("joker_pass", "x_mult", "live:x_mult")],
                      scale=S("hand_played_not_most_played", 0.2, reset="most_played_hand_played"))
J["j_midas_mask"] = dict(clauses=[C("before_scoring", "modify_card_enhancement", 1, "card_rankclass", ["face"])],
                         notes="played face cards become Gold")
J["j_luchador"] = dict(clauses=[C("on_sell_self", "disable_boss", 1, "boss_blind_active")])
J["j_photograph"] = dict(clauses=[C("on_scored_card", "x_mult", 2, "card_rankclass", ["face"], first_only=True)])
J["j_gift"] = dict(clauses=[C("on_round_end", "sell_value", 1, "all_jokers_and_consumables")])
J["j_turtle_bean"] = dict(clauses=[C("passive", "hand_size", "live:extra")],
                          scale=S("round_end", -1, decay=True), notes="+5 hand size, -1 per round, destroyed at 0")
J["j_erosion"] = dict(clauses=[C("joker_pass", "plus_mult", 4, per="cards_below_starting_deck")])
J["j_reserved_parking"] = dict(clauses=[C("on_held_card", "money", 1, "card_rankclass", ["face"], prob=0.5)])
J["j_mail"] = dict(clauses=[C("on_discard_card", "money", 5, "card_rank", ["live:mail_rank"])],
                   notes="the rank changes every round")
J["j_to_the_moon"] = dict(clauses=[C("passive", "interest", 1)], notes="+$1 interest per $5 held at round end")
J["j_hallucination"] = dict(clauses=[C("on_pack_open", "create_tarot", 1, prob=0.5)], notes="needs a free slot")
J["j_fortune_teller"] = dict(clauses=[C("joker_pass", "plus_mult", 1, per="tarots_used")])
J["j_juggler"] = dict(clauses=[C("passive", "hand_size", 1)])
J["j_drunkard"] = dict(clauses=[C("passive", "plus_discards", 1)])
J["j_stone"] = dict(clauses=[C("joker_pass", "plus_chips", 25, per="stone_cards_in_full_deck")])
J["j_golden"] = dict(clauses=[C("on_round_end", "money", 4)])
J["j_lucky_cat"] = dict(clauses=[C("joker_pass", "x_mult", "live:x_mult")], scale=S("lucky_card_triggered", 0.25))
J["j_baseball"] = dict(clauses=[C("joker_pass", "x_mult", 1.5, "other_joker_rarity", ["uncommon"])],
                       notes="X1.5 for each Uncommon joker (on that joker)")
J["j_bull"] = dict(clauses=[C("joker_pass", "plus_chips", 2, per="money")])
J["j_diet_cola"] = dict(clauses=[C("on_sell_self", "create_tag", 1, val=["double"])])
J["j_trading"] = dict(clauses=[C("on_discard_action", "destroy_card", 1, "first_discard_single_card"),
                               C("on_discard_action", "money", 3, "first_discard_single_card")])
J["j_flash"] = dict(clauses=[C("joker_pass", "plus_mult", "live:mult")], scale=S("reroll", 2))
J["j_popcorn"] = dict(clauses=[C("joker_pass", "plus_mult", "live:mult")],
                      scale=S("round_end", -4, decay=True), notes="starts at 20, destroyed at 0")
J["j_trousers"] = dict(clauses=[C("joker_pass", "plus_mult", "live:mult")],
                       scale=S("hand_contains", 2, on_value=["Two Pair"]))
J["j_ancient"] = dict(clauses=[C("on_scored_card", "x_mult", 1.5, "card_suit", ["live:ancient_suit"])],
                      notes="the suit changes at the end of each round")
J["j_ramen"] = dict(clauses=[C("joker_pass", "x_mult", "live:x_mult")],
                    scale=S("card_discarded", -0.01, decay=True), notes="starts at X2, destroyed at X1")
J["j_walkie_talkie"] = dict(clauses=[C("on_scored_card", "plus_chips", 10, "card_rank", ["10", "4"]),
                                     C("on_scored_card", "plus_mult", 4, "card_rank", ["10", "4"])])
J["j_selzer"] = dict(clauses=[C("on_scored_card", "retrigger", 1)],
                     scale=S("hand_played", -1, decay=True), notes="for the next 10 hands")
J["j_castle"] = dict(clauses=[C("joker_pass", "plus_chips", "live:chips")],
                     scale=S("card_discarded_with_suit", 3, on_value=["live:castle_suit"]),
                     notes="the suit changes every round")
J["j_smiley"] = dict(clauses=[C("on_scored_card", "plus_mult", 5, "card_rankclass", ["face"])])
J["j_campfire"] = dict(clauses=[C("joker_pass", "x_mult", "live:x_mult")],
                       scale=S("card_sold", 0.25, reset="boss_defeated"))
J["j_ticket"] = dict(clauses=[C("on_scored_card", "money", 4, "card_enhancement", ["gold"])])
J["j_mr_bones"] = dict(clauses=[C("passive", "prevent_death", 1, "chips_ge_quarter_of_blind")],
                       notes="self-destructs when it saves the run")
J["j_acrobat"] = dict(clauses=[C("joker_pass", "x_mult", 3, "final_hand_of_round")])
J["j_sock_and_buskin"] = dict(clauses=[C("on_scored_card", "retrigger", 1, "card_rankclass", ["face"])])
J["j_swashbuckler"] = dict(clauses=[C("joker_pass", "plus_mult", 1, per="sell_value_of_other_jokers")])
J["j_troubadour"] = dict(clauses=[C("passive", "hand_size", 2), C("passive", "plus_hands", -1)])
J["j_certificate"] = dict(clauses=[C("on_round_start", "create_playing_card", 1, val=["random_seal"])],
                          notes="adds a random card with a random seal to the hand")
J["j_smeared"] = dict(clauses=[C("passive", "rule_change", val=["Hearts", "Diamonds", "Spades", "Clubs"])],
                      notes="Hearts=Diamonds and Spades=Clubs")
J["j_throwback"] = dict(clauses=[C("joker_pass", "x_mult", 0.25, per="blinds_skipped")],
                        notes="X(1 + 0.25 per blind skipped this run)")
J["j_hanging_chad"] = dict(clauses=[C("on_scored_card", "retrigger", 2, "first_scored_card", first_only=True)])
J["j_rough_gem"] = dict(clauses=[C("on_scored_card", "money", 1, "card_suit", ["Diamonds"])])
J["j_bloodstone"] = dict(clauses=[C("on_scored_card", "x_mult", 1.5, "card_suit", ["Hearts"], prob=0.5)])
J["j_arrowhead"] = dict(clauses=[C("on_scored_card", "plus_chips", 50, "card_suit", ["Spades"])])
J["j_onyx_agate"] = dict(clauses=[C("on_scored_card", "plus_mult", 7, "card_suit", ["Clubs"])])
J["j_glass"] = dict(clauses=[C("joker_pass", "x_mult", "live:x_mult")], scale=S("glass_card_destroyed", 0.75))
J["j_ring_master"] = dict(clauses=[C("passive", "rule_change")], notes="Showman: duplicate cards may appear")
J["j_flower_pot"] = dict(clauses=[C("joker_pass", "x_mult", 3, "hand_has_all_suits")])
J["j_blueprint"] = dict(clauses=[], copy="right_neighbour")
J["j_brainstorm"] = dict(clauses=[], copy="leftmost")
J["j_wee"] = dict(clauses=[C("joker_pass", "plus_chips", "live:chips")],
                  scale=S("card_scored_with_rank", 8, on_value=["2"]))
J["j_merry_andy"] = dict(clauses=[C("passive", "plus_discards", 3), C("passive", "hand_size", -1)])
J["j_oops"] = dict(clauses=[C("passive", "double_odds", 2)])
J["j_idol"] = dict(clauses=[C("on_scored_card", "x_mult", 2, "card_rank_suit", ["live:idol_card"])],
                   notes="the card changes every round")
J["j_seeing_double"] = dict(clauses=[C("joker_pass", "x_mult", 2, "hand_has_club_and_other")])
J["j_matador"] = dict(clauses=[C("on_hand_played", "money", 8, "boss_ability_triggered")])
J["j_hit_the_road"] = dict(clauses=[C("joker_pass", "x_mult", "live:x_mult")],
                           scale=S("card_discarded_with_rank", 0.5, reset="round_end", on_value=["J"]))
J["j_stuntman"] = dict(clauses=[C("joker_pass", "plus_chips", 250), C("passive", "hand_size", -2)])
J["j_invisible"] = dict(clauses=[C("on_sell_self", "duplicate_joker", 1, "rounds_held_ge", [2])],
                        scale=S("round_end", 1))
J["j_satellite"] = dict(clauses=[C("on_round_end", "money", 1, per="unique_planets_used")])
J["j_shoot_the_moon"] = dict(clauses=[C("on_held_card", "plus_mult", 13, "card_rank", ["Q"])])
J["j_drivers_license"] = dict(clauses=[C("joker_pass", "x_mult", 3, "enhanced_cards_in_deck_ge", [16])])
J["j_cartomancer"] = dict(clauses=[C("on_blind_select", "create_tarot", 1)], notes="needs a free consumable slot")
J["j_astronomer"] = dict(clauses=[C("passive", "shop_discount", 1, val=["planet"])],
                         notes="Planet cards and Celestial packs in the shop are free")
J["j_burnt"] = dict(clauses=[C("on_discard_action", "level_hand", 1, "first_discard_of_round")],
                    notes="levels up the poker hand of the first discard")
J["j_bootstraps"] = dict(clauses=[C("joker_pass", "plus_mult", 2, per="money_div_5")])
J["j_caino"] = dict(clauses=[C("joker_pass", "x_mult", "live:caino_xmult")],
                    scale=S("face_card_destroyed", 1))
J["j_triboulet"] = dict(clauses=[C("on_scored_card", "x_mult", 2, "card_rank", ["Q", "K"])])
J["j_yorick"] = dict(clauses=[C("joker_pass", "x_mult", "live:x_mult")], scale=S("cards_discarded_23", 1))
J["j_chicot"] = dict(clauses=[C("passive", "disable_boss", 1)])
J["j_perkeo"] = dict(clauses=[C("on_shop_end", "copy_consumable", 1, val=["negative"])],
                     notes="Negative copy of a random held consumable when leaving the shop")
