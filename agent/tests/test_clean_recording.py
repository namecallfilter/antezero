"""clean_recording's notes: the recorder's card codes and its card / targets notes."""
from antezero_agent.curriculum.clean_recording import card_code, notes_for, parse


def test_card_codes_match_the_recorder():
    assert card_code({"card": "S_A", "key": "c_base", "edition": None, "seal": None}) == "S_A"
    assert card_code({"card": "H_J", "key": "m_gold", "edition": "foil", "seal": "Red"}) == "H_J/m_gold/foil/Red"
    assert card_code({"key": "j_banner", "edition": "polychrome", "seal": None}) == "j_banner/polychrome"


def test_notes_name_the_card_and_the_targets_in_selection_order():
    c = lambda k: {"card": k, "key": "c_base"}  # noqa: E731
    st = {"hand": [c("S_A"), c("D_K"), c("C_2")], "consumables": [{"key": "c_death", "edition": "negative"}],
          "shop_jokers": [{"key": "j_crazy"}]}
    assert notes_for("play 2 0", st) == ["targets: C_2 S_A"]
    assert notes_for("use 0 1 2", st) == ["card: c_death/negative", "targets: D_K C_2"]
    assert notes_for("buy 0", st) == ["card: j_crazy"]
    assert notes_for("discard 5", st) == ["targets: ? (1 not in hand)"]
    assert notes_for("cash_out", st) == []


def test_parse_keeps_busy_notes_and_checkpoints():
    head, items = parse("seed X deck b_red stake 1\n#rlrec {}\n#@ {\"i\":0}\nselect\n"
                        "play 0 1   # busy: taken before the previous action settled; targets: S_A D_K\n#@ {\"i\":2}\n")
    assert head[0].startswith("seed") and items[0] == ("select", [], [])
    assert items[1][0] == "play 0 1" and items[1][1] == ["busy: taken before the previous action settled"]
    assert items[1][2] == ['#@ {"i":2}']
