import json
V = {}
V["_doc"] = ("Shared semantic vocabulary for every spec family (sim/data/*_spec.json). Each section maps an allowed "
             "value to its meaning in plain words. Ids for the model are 1 + the value's position in its section "
             "(0 = none / padding). Numbers are allowed in cond_value where the cond_kind is numeric.")
V["suit"] = {"Spades": "Spades", "Hearts": "Hearts", "Clubs": "Clubs", "Diamonds": "Diamonds"}
V["rank"] = {r: f"rank {r}" for r in ["2", "3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A"]}
V["rankclass"] = {"face": "J, Q, K (every card with Pareidolia)", "even": "2, 4, 6, 8, 10",
                  "odd": "A, 3, 5, 7, 9", "fib": "A, 2, 3, 5, 8", "hack": "2, 3, 4, 5",
                  "numbered": "2 to 10", "ace": "A"}
V["hand"] = {h: h for h in ["High Card", "Pair", "Two Pair", "Three of a Kind", "Straight", "Flush", "Full House",
                            "Four of a Kind", "Straight Flush", "Five of a Kind", "Flush House", "Flush Five"]}
V["enhancement"] = {"base": "none", "bonus": "Bonus", "mult": "Mult", "wild": "Wild (counts as every suit)",
                    "glass": "Glass", "steel": "Steel", "stone": "Stone (no rank or suit, always scores)",
                    "gold": "Gold", "lucky": "Lucky"}
V["edition"] = {"foil": "Foil", "holo": "Holographic", "polychrome": "Polychrome", "negative": "Negative"}
V["seal"] = {"gold": "Gold seal", "red": "Red seal", "blue": "Blue seal", "purple": "Purple seal"}
V["rarity"] = {"common": "Common", "uncommon": "Uncommon", "rare": "Rare", "legendary": "Legendary"}
V["timing"] = {
    "joker_pass": "when the joker itself scores, after all played cards",
    "on_scored_card": "per played card as it scores",
    "on_held_card": "per card held in hand during scoring",
    "before_scoring": "after the hand is chosen, before any card scores",
    "on_hand_played": "when a hand is played (not tied to scoring)",
    "on_discard_action": "once per discard action",
    "on_discard_card": "per discarded card",
    "on_blind_select": "when a blind is selected",
    "on_round_start": "when the round's first hand is drawn",
    "on_round_end": "at end of round (blind beaten)",
    "on_shop_end": "when leaving the shop",
    "on_pack_open": "when a booster pack is opened",
    "on_sell_self": "when this card is sold",
    "on_use": "when the consumable is used",
    "passive": "always on while owned (changes a rule or a limit)"}
V["effect"] = {
    "plus_chips": "+chips", "plus_mult": "+mult", "x_mult": "xmult", "retrigger": "retriggers cards",
    "money": "gives money", "debt": "allows debt", "interest": "extra interest",
    "create_tarot": "creates a Tarot", "create_planet": "creates a Planet", "create_spectral": "creates a Spectral",
    "create_last_used": "creates the last Tarot/Planet used", "copy_consumable": "copies a consumable",
    "create_joker": "creates a joker", "destroy_joker": "destroys a joker", "duplicate_joker": "copies a joker",
    "create_playing_card": "adds a playing card", "destroy_card": "destroys a playing card",
    "copy_card": "copies a playing card", "modify_card_enhancement": "changes a card's enhancement",
    "set_enhancement": "sets the enhancement of selected cards", "set_suit": "sets the suit",
    "set_rank": "sets the rank", "rank_up": "raises the rank by 1", "add_edition": "adds an edition",
    "add_seal": "adds a seal", "card_perma_chips": "permanently adds chips to a card",
    "level_hand": "levels up a poker hand", "sell_value": "raises sell value",
    "plus_hands": "+hands", "plus_discards": "+discards", "lose_all_discards": "removes all discards",
    "hand_size": "changes hand size", "joker_slots": "+joker slots", "consumable_slots": "+consumable slots",
    "free_reroll": "free shop rerolls", "shop_discount": "makes shop items free / cheaper",
    "double_odds": "doubles every listed probability", "rule_change": "changes a game rule",
    "disable_boss": "disables the Boss Blind", "prevent_death": "prevents a lost run",
    "create_tag": "creates a tag", "set_money_zero": "sets money to $0"}
V["cond_kind"] = {
    "none": "always", "self": "this card itself", "self_card": "the playing card that carries it",
    "card_suit": "the card has suit", "card_rank": "the card has rank", "card_rankclass": "the card is in rank class",
    "card_rank_suit": "the card has rank and suit", "card_enhancement": "the card has enhancement",
    "card_held": "the card is held in hand", "first_scored_card": "the first scoring card",
    "hand_contains": "the played hand contains", "hand_is": "the played hand is exactly",
    "hand_contains_and_rank": "the hand contains a hand type and a rank",
    "hand_size_le": "at most N cards played", "hand_has_all_suits": "scoring cards include all 4 suits",
    "hand_has_club_and_other": "scoring cards include a Club and another suit",
    "hand_type_already_played_this_round": "this hand type was already played this round",
    "final_hand_of_round": "the last hand of the round", "first_hand_single_card": "first hand of round, 1 card",
    "first_discard_single_card": "first discard of round, 1 card", "first_discard_of_round": "first discard of round",
    "discard_face_count_ge": "at least N face cards discarded at once", "discards_left_eq": "exactly N discards left",
    "no_discards_used": "no discards used this round", "every_n_hands": "every N hands played",
    "money_le": "money at most $N", "held_all_suits": "every held card has one of the suits",
    "held_lowest_rank": "the lowest-ranked held card", "enhanced_cards_in_deck_ge": "at least N enhanced cards in deck",
    "other_joker_rarity": "each other joker of rarity", "joker_right_neighbour": "the joker to the right",
    "random_other_joker": "a random other joker", "random_joker": "a random joker",
    "random_joker_without_edition": "a random joker without an edition", "all_other_jokers": "every other joker",
    "all_jokers_and_consumables": "every joker and consumable", "rounds_held_ge": "held for at least N rounds",
    "boss_blind_active": "a Boss Blind is up", "boss_ability_triggered": "the hand triggers the Boss ability",
    "chips_ge_quarter_of_blind": "score is at least 25% of the blind", "selected_cards": "the selected cards",
    "random_hand_card": "random cards in hand", "all_hand_cards": "every card in hand",
    "on_joker": "when on a joker", "on_consumable": "when on a consumable"}
V["cond_token"] = {
    "any": "any", "all": "all", "random": "random", "enhanced": "enhanced", "any_suit": "counts as any suit",
    "no_rank_suit": "has no rank or suit", "random_seal": "a random seal", "planet": "Planet", "double": "Double Tag",
    "live:ancient_suit": "Ancient Joker's current suit", "live:castle_suit": "Castle's current suit",
    "live:idol_card": "The Idol's current card", "live:mail_rank": "Mail-In Rebate's current rank",
    "live:todo_hand": "To Do List's current hand", "live:last_hand_played": "the last hand played"}
V["per"] = {
    "blinds_skipped": "per blind skipped this run", "cards_below_starting_deck": "per card below the starting deck size",
    "cards_in_draw_pile": "per card left in the draw pile", "discards_left": "per discard left",
    "empty_joker_slots": "per empty joker slot", "jokers_held": "per joker held", "money": "per $1",
    "money_div_5": "per $5", "money_doubled_cap": "your money, capped", "nines_in_full_deck": "per 9 in the deck",
    "rank_value": "x the rank value", "sell_value_of_jokers": "the jokers' total sell value",
    "sell_value_of_other_jokers": "the other jokers' total sell value",
    "steel_cards_in_full_deck": "per Steel card in the deck", "stone_cards_in_full_deck": "per Stone card in the deck",
    "tarots_used": "per Tarot used this run", "times_hand_type_played": "per time this hand type was played",
    "unique_planets_used": "per distinct Planet used this run"}
V["magnitude_token"] = {"live:mult": "its stored +mult", "live:chips": "its stored +chips",
                        "live:x_mult": "its stored xmult", "live:caino_xmult": "its stored xmult",
                        "live:dollars": "its stored payout", "live:extra": "its stored amount",
                        "random:0-23": "random 0 to 23"}
V["scale_on"] = {
    "hand_played": "each hand played", "hand_contains": "each hand containing the value",
    "hand_size_eq": "each hand with exactly N cards", "hand_played_without_scoring_face": "each hand with no scoring face",
    "hand_played_not_most_played": "each hand that is not the most played hand",
    "card_scored_with_rank": "each scored card of the rank", "enhanced_card_scored": "each scored enhanced card",
    "lucky_card_triggered": "each Lucky trigger", "glass_card_destroyed": "each Glass card destroyed",
    "face_card_destroyed": "each face card destroyed", "card_added_to_deck": "each playing card added",
    "card_discarded": "each card discarded", "card_discarded_with_suit": "each discarded card of the suit",
    "card_discarded_with_rank": "each discarded card of the rank", "cards_discarded_23": "every 23 cards discarded",
    "discard_action": "each discard action", "blind_select_destroy": "when it destroys a joker at blind select",
    "blind_select_non_boss": "each Small/Big Blind selected", "pack_skipped": "each booster pack skipped",
    "planet_used": "each Planet used", "reroll": "each shop reroll", "card_sold": "each card sold",
    "boss_defeated": "each Boss Blind beaten", "round_end": "each round end"}
V["reset"] = {"counter_zero": "when its counter hits 0", "face_card_scored": "when a face card scores",
              "most_played_hand_played": "when the most played hand is played",
              "boss_defeated": "when a Boss Blind is beaten", "round_end": "at end of round"}
V["copy"] = {"right_neighbour": "copies the joker to its right", "leftmost": "copies the leftmost joker"}
V["economy"] = {"pays": "pays money", "reads": "reads money"}
V["card_mod_kind"] = {"enhancement": "enhancement", "edition": "edition", "seal": "seal"}
V["order_pass"] = {"played": "per played card", "held": "per held card", "main": "joker pass"}
V["order_op"] = {"add": "additive", "mul": "multiplicative"}
V["order_at_blind"] = {"slicesright": "destroys the joker to its right at blind select",
                       "acts": "acts at blind select", "actswhencopied": "acts at blind select when copied"}
V["order_special"] = {"copies": "copies another joker", "boostsuncommon": "boosts Uncommon jokers",
                      "editsplayed": "edits played cards", "readsplayed": "reads played cards",
                      "createsconsumable": "creates consumables", "doublesodds": "doubles odds",
                      "rollsatroundend": "rolls at round end", "actsatfirstdraw": "acts at the first draw",
                      "actsatpackopen": "acts when a pack opens"}
V["voucher_effect"] = {"plus": "+N", "minus": "-N", "set": "sets to N", "discount_pct": "N% off",
                       "rate_mult": "multiplies the rate by N", "rate_set": "sets the shop weight to N",
                       "x_mult": "xN mult", "rule_change": "changes a rule", "none": "nothing"}
V["resource"] = {"shop_slots": "shop card slots", "shop_prices": "shop prices", "edition_rate": "edition odds",
                 "reroll_cost": "reroll cost", "consumable_slots": "consumable slots",
                 "spectral_in_arcana": "Spectrals in Arcana packs",
                 "celestial_pack_contents": "Celestial pack contents", "held_planet": "held Planet cards",
                 "hands": "hands per round", "discards": "discards per round", "tarot_rate": "shop Tarot weight",
                 "planet_rate": "shop Planet weight", "interest_cap": "interest cap", "joker_slots": "joker slots",
                 "playing_card_rate": "shop playing-card weight", "shop_playing_card_mods": "shop playing-card mods",
                 "ante": "ante", "boss_reroll": "Boss rerolls", "hand_size": "hand size", "none": "nothing"}
V["timing"].update({"blind_active": "while the blind is up", "on_run_start": "from the start of the run",
                    "on_tag_trigger": "when the tag triggers", "on_boss_defeated": "when a Boss Blind is beaten"})
V["effect"].update({
    "balance_chips_mult": "balances chips and mult", "blind_scaling": "faster blind scaling",
    "blind_size": "multiplies the blind size", "create_pack": "gives a booster pack",
    "create_voucher": "gives a voucher", "debuff_cards": "debuffs cards", "debuff_joker": "debuffs a joker",
    "draw_limit": "limits cards drawn", "eternal_sticker": "jokers may be Eternal", "face_down": "draws cards face down",
    "force_select": "forces a card to be selected", "free_shop_item": "a free shop item",
    "halve_base": "halves base chips and mult", "level_down": "levels a hand down", "no_blind_reward": "no blind reward",
    "no_interest": "no interest", "perishable_sticker": "jokers may be Perishable",
    "remove_cards": "removes cards from the deck", "rental_sticker": "jokers may be Rental",
    "reroll_boss": "rerolls the Boss Blind", "restrict_hands": "restricts playable hands",
    "set_discards": "sets discards", "set_hands": "sets hands", "shuffle_jokers": "flips and shuffles jokers"})
V["cond_kind"].update({
    "all_cards": "every card", "boss_defeated": "after the Boss Blind is beaten",
    "card_drawn_after_play": "cards drawn after a play or discard", "card_drawn": "each card drawn",
    "card_played_this_ante": "cards already played this ante", "first_hand_drawn": "the first hand drawn",
    "hand_not_first_type": "a hand type other than the first one played", "hand_size_ge": "at least N cards",
    "hand_type_repeat": "a hand type already played this round"})
V["per"].update({"cards_played": "per card played", "hands_left": "per hand left",
                 "hands_played_run": "per hand played this run", "unused_discards_run": "per unused discard this run"})
V["cond_token"].update({"live:most_played": "the most played hand", "live:played_hand": "the played hand",
                        "small_blind": "the Small Blind", "spectral_in_shop": "Spectral cards in the shop"})
V["pack_kind"] = {"arcana": "Arcana (Tarot)", "celestial": "Celestial (Planet)", "spectral": "Spectral",
                  "standard": "Standard (playing cards)", "buffoon": "Buffoon (jokers)"}
V["entity_kind"] = {"joker": "Joker", "card_mod": "card modifier", "card": "playing card", "tarot": "Tarot",
                    "spectral": "Spectral", "planet": "Planet", "voucher": "Voucher", "boss": "Blind", "tag": "Tag",
                    "booster": "Booster pack", "deck": "Deck", "stake": "Stake"}
V["produce_role"] = {"creates": "creates", "contains": "pack contains", "converts_to": "converts to",
                     "edition": "gives edition", "seal": "gives seal", "enhancement": "gives enhancement",
                     "levels": "levels up", "levels_down": "levels down", "condition_value": "condition can be",
                     "copies": "copies", "modifies": "modifies", "destroys": "destroys", "requires": "requires",
                     "unlocks": "unlocks", "rerolls": "rerolls", "disables": "disables", "condition": "conditions on"}
json.dump(V, open(__import__("pathlib").Path(__file__).resolve().parents[4] / "sim/data/shared_vocab.json", "w"),
          indent=1, ensure_ascii=False)
