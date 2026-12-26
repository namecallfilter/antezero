"""clean_recording's notes: the recorder's card codes and its card / targets notes."""
from pathlib import Path

from antezero_agent.curriculum.clean_recording import PLAY, card_code, notes_for, parse, replay, script
from antezero_agent.curriculum.human_pool import add_clean
from antezero_agent.env import BalatroEnv, StartPool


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



def test_illegal_final_play_is_not_a_complete_recording():
    text = "seed X deck b_red stake 8\nselect\nplay 99\n"
    _, reached, complete, outcome = replay(*parse(text), BalatroEnv())
    assert reached == 1 and not complete and not outcome["won"]


def test_legal_terminal_loss_and_extra_action():
    text = "seed X deck b_red stake 8\nselect\n" + "play 0\n" * 4
    _, reached, complete, outcome = replay(*parse(text), BalatroEnv())
    assert reached == 4 and complete and not outcome["won"]
    assert outcome["best_round"] == 61.0 and outcome["ante"] == 1
    _, _, complete, _ = replay(*parse(text + "play 0\n"), BalatroEnv())
    assert not complete


def test_final_boss_win_loss_endless_and_stale_clean_metadata(tmp_path):
    # This existing recording ends with a winning play, endless, and cash-out.
    recorded = Path("pools/human_wrg_v1/recordings/20261121-210307_W2ZHNU6M_b_yellow_s3.bal").read_text()
    head, items = parse(recorded)
    assert items[-2][0] == "endless"
    win = script(head, items, len(items) - 2)
    # The same run at the last hand of ante 8: removing the jokers and playing
    # one weak card loses, even though the simulator's raw `won` becomes true.
    loss = script(head, items, len(items) - 3) + "sell_joker 0\n" * 5 + "play 7\n"
    for text, expected, ante in [(win, True, 9), (loss, False, 8), (recorded, True, 9)]:
        _, _, complete, outcome = replay(*parse(text), BalatroEnv(endless_ante=16))
        assert complete and outcome["won"] == expected and outcome["ante"] == ante

    (tmp_path / "recordings").mkdir()
    index = []
    def add(text, name, stale_win):
        head, items = parse(text)
        cleaned = head[0] + '\n#azclean {"won":' + str(stale_win).lower() + '}\n'
        cleaned += "\n".join(a for a, _, _ in items) + "\n"
        return add_clean(Path(name), cleaned, {"deck": "b_yellow", "stake": 3}, {"shop", "blind"},
                         True, tmp_path, index, BalatroEnv())

    assert add(loss, "loss.bal", True) == 0
    assert add(win + "play 99\n", "incomplete.bal", True) == 0
    assert add(win, "win.bal", False) > 0
    assert all(row["rec"] == "win.bal" for row in index)



def test_mr_bones_can_win_below_the_final_blind_target():
    # A recorded Gold run at ante 8's Verdant Leaf, with Mr. Bones retained.
    recorded = Path("pools/human_gold_v2_ante6/recordings/20261116-171835_2R84F2DD_b_black_s8.bal").read_text()
    text = recorded + "select\nsell_joker 5\nplay 5\nplay 1 2 4 5\nplay 4 5 6\nplay 6\n"
    head, items = parse(text)
    pool = StartPool()
    sid = pool.add(script(head, items, len(items) - 1), len(items) - 1)
    env = BalatroEnv()
    env.set_start(pool, sid, reseed=False)
    env.reset(seed=0)
    _, _, terminal, _, info = env.step((PLAY, [6]))
    assert terminal and info["won"] and not info["illegal"]
    assert info["score"] == 240581.0 < 400000.0  # Mr. Bones saves the run; raw score would claim a loss.
    _, _, complete, outcome = replay(head, items, BalatroEnv(endless_ante=16))
    assert complete and outcome["won"] and outcome["ante"] == 9
