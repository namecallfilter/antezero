"""One-time migration (2026-12-10): free-text `per` names -> structured {count, zone, filter, step}, and explicit
scale.on_value refs for scale triggers that name a card class. Edits sim/data/*_spec.json and shared_vocab.json."""
import json
from pathlib import Path

DATA = Path(__file__).resolve().parents[4] / "sim" / "data"
P = lambda count, zone, filt=(), step=1: {"count": count, "zone": zone, "filter": list(filt), "step": step}
PER = {
    "empty_joker_slots": P("joker_slot_empty", "jokers"),
    "discards_left": P("discard_left", "round"),
    "rank_value": P("rank_value", "held"),
    "steel_cards_in_full_deck": P("card", "full_deck", ["enhancement:steel"]),
    "stone_cards_in_full_deck": P("card", "full_deck", ["enhancement:stone"]),
    "nines_in_full_deck": P("card", "full_deck", ["rank:9"]),
    "jokers_held": P("joker", "jokers"),
    "times_hand_type_played": P("hand_played", "run", ["cond_token:live:played_hand"]),
    "cards_in_draw_pile": P("card", "remaining_deck"),
    "cards_below_starting_deck": P("card_shortfall", "full_deck"),
    "tarots_used": P("consumable_used", "run", ["entity_kind:tarot"]),
    "unique_planets_used": P("consumable_used", "run", ["entity_kind:planet", "cond_token:distinct"]),
    "money": P("money", "wallet"),
    "money_div_5": P("money", "wallet", step=5),
    "money_doubled_cap": P("money", "wallet"),
    "sell_value_of_other_jokers": P("sell_value", "other_jokers"),
    "sell_value_of_jokers": P("sell_value", "jokers"),
    "blinds_skipped": P("blind_skipped", "run"),
    "cards_played": P("card", "played"),
    "hands_left": P("hand_left", "round"),
    "hands_played_run": P("hand_played", "run"),
    "unused_discards_run": P("discard_unused", "run"),
}
PER_COUNT = {"card": "cards", "joker": "jokers", "joker_slot_empty": "empty joker slots", "money": "dollars",
             "sell_value": "sell value ($)", "hand_played": "hands played", "hand_left": "hands left",
             "discard_left": "discards left", "discard_unused": "discards not used", "blind_skipped": "blinds skipped",
             "consumable_used": "consumables used", "rank_value": "the rank's chip value",
             "card_shortfall": "cards short of the starting deck size"}
PER_ZONE = {"full_deck": "in the full deck", "remaining_deck": "in the draw pile", "held": "held in hand",
            "played": "in the played hand", "scored": "among the scoring cards", "jokers": "among the jokers",
            "other_jokers": "among the other jokers", "consumables": "among the consumables",
            "wallet": "in your money", "round": "this round", "run": "this run"}
# scale triggers that name a card class: make the class an explicit on_value ref
SCALE_REFS = {"planet_used": "planet", "glass_card_destroyed": "glass", "lucky_card_triggered": "lucky",
              "face_card_destroyed": "face", "hand_played_without_scoring_face": "face"}


def main():
    vp = DATA / "shared_vocab.json"
    V = json.loads(vp.read_text())
    out = {}
    for k, v in V.items():
        if k == "per":
            out["per_count"], out["per_zone"] = PER_COUNT, PER_ZONE
        else:
            out[k] = v
    out["cond_token"]["distinct"] = "distinct ones only"
    out["_doc"] += (" A clause's `per` is {count, zone, filter, step}: count is a per_count value, zone a per_zone"
                    " value, filter a list of vocab refs '<section>:<value>' (each a graph edge), step the divisor.")
    vp.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    changed = []
    for p in sorted(DATA.glob("*_spec.json")):
        d = json.loads(p.read_text())
        for key, e in d["entries"].items():
            hit = False
            for i, c in enumerate(e.get("clauses", [])):
                if isinstance(c.get("per"), str):
                    c["per"] = PER[c["per"]]
                    e["source"][f"clauses[{i}].per"] = "hand"
                    hit = True
            s = e.get("scale")
            if s and s["on"] in SCALE_REFS and SCALE_REFS[s["on"]] not in s["on_value"]:
                s["on_value"].append(SCALE_REFS[s["on"]])
                e["source"]["scale.on_value"] = "hand"
                hit = True
            if hit:
                changed.append(key)
        p.write_text(json.dumps(d, indent=1, ensure_ascii=False) + "\n")
    print(len(changed), "entries:", " ".join(changed))


if __name__ == "__main__" and "--fixes" not in __import__("sys").argv:
    main()


# Second step: data fixes for the text check (semantic_spec.missing_mentions). Run with --fixes.
COND_ADD = {"j_faceless": ["face"], "j_drivers_license": ["enhanced"],
            "j_flower_pot": ["Diamonds", "Clubs", "Hearts", "Spades"], "j_seeing_double": ["Clubs"]}
SCALE_ADD = {"j_vampire": ["enhanced"]}
MODIFIES = {"j_ring_master": ["entity_kind:joker", "entity_kind:tarot", "entity_kind:planet", "entity_kind:spectral"],
            "v_hone": ["e_foil", "e_holo", "e_polychrome"], "v_glow_up": ["e_foil", "e_holo", "e_polychrome"],
            "v_omen_globe": ["entity_kind:spectral"], "v_telescope": ["entity_kind:planet"],
            "v_observatory": ["entity_kind:planet"], "v_tarot_merchant": ["entity_kind:tarot"],
            "v_tarot_tycoon": ["entity_kind:tarot"], "v_planet_merchant": ["entity_kind:planet"],
            "v_planet_tycoon": ["entity_kind:planet"]}


def fixes():
    changed = []
    for p in sorted(DATA.glob("*_spec.json")):
        d = json.loads(p.read_text())
        for key, e in d["entries"].items():
            if key in COND_ADD:
                c = e["clauses"][0]
                c["cond_value"] += [v for v in COND_ADD[key] if v not in c["cond_value"]]
                e["source"]["clauses[0].cond_value"] = "hand"
            if key in SCALE_ADD:
                e["scale"]["on_value"] += [v for v in SCALE_ADD[key] if v not in e["scale"]["on_value"]]
                e["source"]["scale.on_value"] = "hand"
            if key in MODIFIES:
                have = {(x["target"], x["role"]) for x in e["produces"]}
                e["produces"] += [{"target": t, "weight": 1, "role": "modifies", "rule": "named in the game text",
                                   "source": "hand"} for t in MODIFIES[key] if (t, "modifies") not in have]
            if key in COND_ADD or key in SCALE_ADD or key in MODIFIES:
                changed.append(key)
        p.write_text(json.dumps(d, indent=1, ensure_ascii=False) + "\n")
    print(len(changed), "entries:", " ".join(changed))


if __name__ == "__main__" and "--fixes" in __import__("sys").argv:
    fixes()
