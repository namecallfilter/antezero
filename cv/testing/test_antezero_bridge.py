"""The adapter between the video pipeline and AnteZero's simulator.

Run from the `cv` folder: `python -m unittest testing.test_antezero_bridge`.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import json
from pathlib import Path
import random
import sys
from types import SimpleNamespace
from typing import Any
import unittest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    import antezero_sim
except ImportError:
    antezero_sim = None

# What `antezero_bridge.video` made of the first ten minutes of youtube.com/watch?v=wInI1W_EaEw.
RECORDING = REPO_ROOT / "testing" / "antezero_fixtures" / "wInI1W_EaEw_0-600.bal"
# And of the whole video, 58 minutes.
WHOLE = REPO_ROOT / "testing" / "antezero_fixtures" / "wInI1W_EaEw.bal"
# White Stake, Red Deck: the first hand holds a straight (`play 31`, 324 chips) and a flush
# (`play 158`, 308 chips). Either wins the blind, so the screen after it differs in the score alone.
CASE8 = ("CASE8", "play 31", "play 158")
# Its first shop, with $10: Runner for $5 and Splash for $3.
CASE8_SHOP = ["select", "play 31", "cash_out"]
# White Stake, Red Deck: after this the shop has a Buffoon Pack, which deals no hand, and an
# Arcana Pack, which does, at one price.
PACKS = ("PACK63", ["select", "play 31", "cash_out"])
# Jokers by their injection codes, and what they sell for.
JOKER, CAVENDISH, BLUEPRINT = ("inject_joker 0 0 0", 1), ("inject_joker 60 0 0", 2), ("inject_joker 122 0 0", 5)
# Pluto, by its injection code, and what it sells for.
PLUTO = ("inject_cons 1 8 0", 1)
# White Stake, Red Deck: a Celestial Pack is open; Mercury (`pick 0 0`) raises the pair that `play 3` then plays, Mars does not.
LATER = ("PICK10", ["select", "play 31", "cash_out", "open 1"], "pick 0 0", "pick 1 0", "play 3")
# White Stake, Red Deck: after this the shop sells Saturn for $3 and Supernova for $5.
PLANET_SHOP = ("SHOP147", ["select", "play 31", "cash_out"])
# The first pack of this run holds The Soul, whose joker vanilla rolls a rarity for and Steamodded does not.
SOUL = ("RULES2541", ["skip", "pick 0 96", "pick 1 0", "select"])


def random_game(seed: str, steps: int) -> tuple["antezero_sim.Game", list[str]]:
    rng = random.Random(seed)
    game = antezero_sim.Game(seed, "b_red", 1)
    codes = []
    while len(codes) < steps and not game.is_terminal():
        codes.append(rng.choice(game.legal_codes()))
        game.step(codes[-1])
    return game, codes


def played(seed: str, codes: list[str]) -> "antezero_sim.Game":
    game = antezero_sim.Game(seed, "b_red", 1)
    for code in codes:
        game.inject(code) if code.startswith("inject") else game.step(code)
    return game


@unittest.skipIf(antezero_sim is None, "antezero_sim is not installed")
class TestBal(unittest.TestCase):
    def test_lines_are_the_codes(self) -> None:
        from antezero_bridge import bal

        for code in ("select", "play 21", "discard 1", "use 2 0", "use 0 6", "pick 1 3", "buy_use 0 0",
                     "sell_consumable 1", "sell_joker 4", "sort 0", "sort 1", "move_joker 3 0", "end_shop"):
            self.assertEqual(bal.code(bal.line(code)), code)
        self.assertEqual(bal.line("play 21"), "play 0 2 4")
        self.assertEqual(bal.line("sell_consumable 1"), "sell_cons 1")

    def test_simulator_replays_what_is_written(self) -> None:
        from antezero_bridge import bal

        for seed in ("BRIDGE1", "BRIDGE2", "BRIDGE3"):
            _, codes = random_game(seed, 300)
            bal.check(bal.script(seed, "b_red", 1, codes, steamodded=False))
        with self.assertRaises(ValueError):
            bal.check(bal.script("BRIDGE1", "b_red", 1, ["select", "cash_out"], steamodded=False))

    def test_a_recording_is_replayed_by_the_rules_it_was_played_by(self) -> None:
        from antezero_bridge import bal

        seed, codes = SOUL
        rolled = {}
        for steamodded in (False, True):
            text = bal.script(seed, "b_red", 1, codes, steamodded=steamodded)
            bal.check(text)
            game = bal.start(text)
            self.assertIs(game.steamodded, steamodded)
            for row in text.splitlines()[1:]:
                game.step(bal.legal_code(game, row))
            rolled[steamodded] = "rng.rarity1sou" in game.canonical()
            self.assertEqual(game.canonical(), antezero_sim.Game.from_recording(text, len(codes)).canonical())
        self.assertEqual(rolled, {False: True, True: False})

    def test_a_vanilla_header_is_the_one_older_recordings_have(self) -> None:
        from antezero_bridge import bal

        self.assertEqual(bal.script("OLD", "b_red", 1, ["select"], steamodded=False), "seed OLD deck b_red stake 1\nselect\n")
        self.assertEqual(bal.script("NEW", "b_red", 1, ["select"], steamodded=True),
                         "seed NEW deck b_red stake 1 rules steamodded\nselect\n")

    def test_a_header_is_read_as_the_simulator_reads_it(self) -> None:
        from antezero_bridge import bal

        commented = "# a note\n\nseed NEW deck b_red stake 1 rules steamodded  # from a video\nselect\n"
        bal.check(commented)
        self.assertTrue(bal.start(commented).steamodded)
        self.assertFalse(bal.start("seed OLD deck b_red stake 1  # no rules named\n").steamodded)
        for header in ("seed OLD deck b_red stake 1 rules other", "seed OLD deck b_red stake 1 rules", "select"):
            for read in (bal.check, bal.start):
                with self.assertRaises(ValueError, msg=(header, read.__name__)):
                    read(header + "\nselect\n")

    def test_a_comment_on_a_line_is_not_part_of_its_action(self) -> None:
        from antezero_bridge import bal

        text = bal.script("BRIDGE1", "b_red", 1, ["select", "play 21"], steamodded=False, comments={1: "unconfirmed"})
        self.assertEqual(text.splitlines()[2], "play 0 2 4  # unconfirmed")
        self.assertEqual(bal.code(text.splitlines()[2]), "play 21")
        bal.check(text)

    def test_recording_from_video_ends_with_the_deck_on_screen(self) -> None:
        """The video's last frame is its deck view: 47 cards, counted here by suit and by rank."""
        from antezero_bridge import bal

        text = RECORDING.read_text()
        bal.check(text)
        game = bal.start(text)
        self.assertTrue(game.steamodded, "the streamer's game ran under Steamodded")
        for row in text.splitlines()[1:]:
            game.step(bal.legal_code(game, row))
        state = json.loads(game.state_json())
        cards = [c["card"] for area in ("deck", "hand", "discard") for c in state[area]]
        self.assertEqual(Counter(c[0] for c in cards), {"S": 15, "H": 12, "C": 12, "D": 8})
        self.assertEqual(
            Counter(c[2] for c in cards),
            {"A": 5, "K": 4, "Q": 4, "J": 3, "T": 4, "9": 2, "8": 7, "7": 4, "6": 1, "5": 3, "4": 4, "3": 3, "2": 3},
        )
        # before the clip's last click, a $5 reroll that no later screen confirms
        self.assertEqual((state["ante"], state["round"], state["dollars"]), (3, 7, 57))

    def test_recording_of_the_whole_video_ends_as_the_video_does(self) -> None:
        """The video ends on the hand that beats the last boss blind, with Steamodded's rules or vanilla's."""
        from antezero_bridge import bal

        text = WHOLE.read_text()
        self.assertEqual(text.splitlines()[:90], RECORDING.read_text().splitlines()[:90])
        for rules in (text, text.replace(" rules steamodded", "", 1)):
            game = bal.start(rules)
            for row in rules.splitlines()[1:]:
                game.step(bal.legal_code(game, row))
            self.assertTrue(game.run_won)
            self.assertEqual((game.ante, game.round, game.chips), (9, 22, 53822814))


@unittest.skipIf(antezero_sim is None, "antezero_sim is not installed")
class TestReconcile(unittest.TestCase):
    def test_a_misread_play_is_repaired_from_the_screen(self) -> None:
        from antezero_bridge import reconcile

        game = antezero_sim.Game("BRIDGE1", "b_red", 1)
        game.step("select")
        true = "play 3"
        after = game.clone()
        after.step(true)
        screen = reconcile.observe(after, hand=True)
        # one card too many, and an action that is not legal at all
        self.assertEqual(reconcile.repair(game, "play 7", screen), true)
        self.assertEqual(reconcile.repair(game, "play 0", screen), true)

    def test_no_action_fits_a_screen_from_another_game(self) -> None:
        from antezero_bridge import reconcile

        game = antezero_sim.Game("BRIDGE1", "b_red", 1)
        game.step("select")
        screen = reconcile.observe(game) | {"dollars": 999}
        self.assertIsNone(reconcile.repair(game, "play 3", screen))


@dataclass
class SimScreen:
    """A screen of a game in the simulator, as perfect classifiers read it (`reconcile.Screen`)."""

    hud: dict[str, Any]
    cards: dict[str, list[str]]
    hand: list[tuple[Any, ...]]
    wares: list[str]
    opened: list[str] = field(default_factory=list)

    @classmethod
    def of(cls, game: "antezero_sim.Game") -> "SimScreen":
        from antezero_bridge import reconcile

        state = game.seen()
        return cls({name: state[name] for name in reconcile.HUD_NUMBERS},
                   {area: [c["key"] for c in state[area]] for area in ("jokers", "consumables")}, reconcile.hand_faces(state),
                   reconcile.wares(state))

    def held(self) -> dict[str, list[str]]:
        return self.cards

    def shop(self) -> list[str]:
        return self.wares

    def pack(self) -> list[str]:
        return self.opened

    def faces(self, in_pack: bool) -> list[tuple[Any, ...]]:
        return self.hand


def results(game: "antezero_sim.Game", buttons: tuple[str, ...], read: str | None, screen: SimScreen,
            following: tuple[str, ...]) -> list[tuple[tuple[str, str], ...]]:
    """The steps of each way a click that the classifiers read as `read` leads to `screen`."""
    from antezero_bridge import reconcile

    return [fit.steps for fit in reconcile.results(game, buttons, lambda base, legal: read, SimScreen.of(game), screen, following)]


@unittest.skipIf(antezero_sim is None, "antezero_sim is not installed")
class TestResults(unittest.TestCase):
    def setUp(self) -> None:
        seed, self.straight, self.flush = CASE8
        self.game = played(seed, ["select"])
        self.won = played(seed, ["select", self.straight])
        self.screen = SimScreen.of(self.won)

    def test_the_score_on_screen_tells_two_winning_plays_apart(self) -> None:
        from antezero_bridge import reconcile

        wrong = SimScreen.of(played(CASE8[0], ["select", self.flush]))
        self.assertEqual({name for name in reconcile.HUD_NUMBERS if wrong.hud[name] != self.screen.hud[name]}, {"chips"})
        self.assertEqual((wrong.cards, wrong.hand), (self.screen.cards, self.screen.hand))

        self.assertEqual(results(self.game, ("play",), self.flush, self.screen, ("cash_out",)), [((self.straight, "repaired"),)])
        self.assertEqual(results(self.game, ("play",), self.straight, self.screen, ("cash_out",)), [((self.straight, "read"),)])

    def test_an_unread_score_leaves_both_and_the_read_first(self) -> None:
        del self.screen.hud["chips"]
        for read, other in ((self.straight, self.flush), (self.flush, self.straight)):
            fits = results(self.game, ("play",), read, self.screen, ("cash_out",))
            self.assertEqual(fits[0], ((read, "read"),))
            self.assertIn(((other, "repaired"),), fits)

    def test_the_hand_on_screen_tells_plays_of_one_score_apart(self) -> None:
        """A pair with any three of the other cards scores the same; the cards left in the hand say which three."""
        pair = "play 211"  # S_A, D_K and D_T with the pair of twos
        screen = SimScreen.of(played(CASE8[0], ["select", pair]))
        for read in ("play 199", None, "play 0"):
            self.assertEqual([[code for code, _ in steps] for steps in results(self.game, ("play",), read, screen, ("play",))], [[pair]])

        screen.hand = [*screen.hand[:-1], ("X_X", "c_base", None, None)]
        self.assertEqual(results(self.game, ("play",), pair, screen, ("play",)), [], "a card that is in no result's hand")
        screen.hand = []
        self.assertEqual(results(self.game, ("play",), pair, screen, ("play",)), [], "a hand that was not read")

    def test_a_face_card_read_as_another_of_its_suit_is_that_card(self) -> None:
        from antezero_bridge import reconcile

        state, screen = self.game.seen(), SimScreen.of(self.game)
        cards = [face[0] for face in screen.hand]
        at = next(i for i, card in enumerate(cards) if card[-1] in "JQK")
        suit, rank = cards[at][0], cards[at][-1]
        other = next(s for s in "SHDC" if not any(card[0] == s and card[-1] in "JQK" for card in cards))
        plain = next(r for r in "23456789TA" if f"{suit}_{r}" not in cards)
        for read, shown in ((f"{suit}_{'Q' if rank != 'Q' else 'J'}", True), (f"{other}_{rank}", False), (f"{suit}_{plain}", False)):
            screen.hand = [*screen.hand[:at], (read, *screen.hand[at][1:]), *screen.hand[at + 1:]]
            self.assertEqual(reconcile.hand_shown(state, screen, alike=True), shown, read)
            self.assertFalse(reconcile.hand_shown(state, screen), read)

    def test_a_click_that_did_nothing_is_told_by_the_next_click(self) -> None:
        shop = played(CASE8[0], CASE8_SHOP)
        left = played(CASE8[0], [*CASE8_SHOP, "end_shop"])
        self.assertEqual(SimScreen.of(shop).hud, SimScreen.of(left).hud)
        # still in the shop: its Next Round button is clicked again
        self.assertEqual(results(shop, ("end_shop",), "end_shop", SimScreen.of(shop), ("end_shop",)), [()])
        # the blind is selected next: the click left the shop, or did nothing and the detector missed the one that did
        self.assertEqual(results(shop, ("end_shop",), "end_shop", SimScreen.of(left), ("select", "skip")),
                         [(("end_shop", "forced"),), (("end_shop", "bridged"),)])
        self.assertEqual(results(shop, ("end_shop",), "end_shop", SimScreen.of(left), ("cash_out",)), [])

    def test_a_click_no_screen_tells_from_nothing_comes_before_nothing(self) -> None:
        start = antezero_sim.Game(CASE8[0], "b_red", 1)
        for screen in (SimScreen.of(start), SimScreen.of(played(CASE8[0], ["skip"]))):
            self.assertEqual(results(start, ("skip",), "skip", screen, ("select",)), [(("skip", "forced"),), ()])

    def test_a_pack_that_deals_no_hand_is_told_from_one_that_does(self) -> None:
        seed, codes = PACKS
        shop = played(seed, codes)
        opened = {code: played(seed, [*codes, code]) for code in ("open 0", "open 1")}
        self.assertEqual({code: bool(SimScreen.of(game).hand) for code, game in opened.items()}, {"open 0": False, "open 1": True})
        self.assertEqual(SimScreen.of(opened["open 0"]).hud, SimScreen.of(opened["open 1"]).hud)
        for true, wrong in (("open 0", "open 1"), ("open 1", "open 0")):
            screen = SimScreen.of(opened[true])
            # the click opened it, or did nothing and the detector missed the one that did
            self.assertEqual(results(shop, ("open",), wrong, screen, ("skip_pack",)), [((true, "repaired"),), ((true, "bridged"),)])
            self.assertEqual(results(shop, ("open",), true, screen, ("skip_pack",)), [((true, "read"),), ((true, "bridged"),)])

    def test_a_sale_missed_beside_a_purchase_is_not_taken_for_another_action(self) -> None:
        # Runner bought and Blueprint sold, both for $5: the money is where it was
        shop = played(CASE8[0], [*CASE8_SHOP, BLUEPRINT[0]])
        screen = SimScreen.of(played(CASE8[0], [*CASE8_SHOP, BLUEPRINT[0], "buy 0", "sell_joker 0"]))
        self.assertEqual(screen.hud, SimScreen.of(shop).hud)
        self.assertEqual(results(shop, ("buy",), "buy 0", screen, ("end_shop",))[0], (("buy 0", "read"), ("sell_joker 0", "inferred")))

        # Runner bought for $5 and Cavendish sold for $2: the money of buying Splash for $3
        shop = played(CASE8[0], [*CASE8_SHOP, CAVENDISH[0]])
        screen = SimScreen.of(played(CASE8[0], [*CASE8_SHOP, CAVENDISH[0], "buy 0", "sell_joker 0"]))
        self.assertEqual(screen.hud, SimScreen.of(played(CASE8[0], [*CASE8_SHOP, CAVENDISH[0], "buy 1"])).hud)
        self.assertEqual(results(shop, ("buy",), "buy 0", screen, ("end_shop",))[0], (("buy 0", "read"), ("sell_joker 0", "inferred")))

    def test_a_missed_pick_from_a_pack_is_followed_beside_the_skip(self) -> None:
        seed, codes = PACKS
        shop = played(seed, codes)
        picks = [code for code in played(seed, [*codes, "open 0"]).legal_codes() if code.startswith("pick")]
        self.assertGreater(len(picks), 1)
        # the shop again before the next click: a joker was picked from the pack, or it was skipped
        screen = SimScreen.of(played(seed, [*codes, "open 0", picks[1]]))
        self.assertEqual(results(shop, ("open",), "open 0", screen, ("end_shop",)), [(("open 0", "read"), (picks[1], "bridged"))])
        screen = SimScreen.of(played(seed, [*codes, "open 0", "skip_pack"]))
        self.assertEqual(results(shop, ("open",), "open 0", screen, ("end_shop",))[0], (("open 0", "read"), ("skip_pack", "bridged")))

    def test_jokers_dragged_are_moved(self) -> None:
        shop = played(CASE8[0], [*CASE8_SHOP, JOKER[0], CAVENDISH[0]])
        screen = SimScreen.of(played(CASE8[0], [*CASE8_SHOP, JOKER[0], CAVENDISH[0], "end_shop"]))
        screen.cards["jokers"].reverse()
        self.assertEqual(results(shop, ("end_shop",), "end_shop", screen, ("select", "skip"))[0],
                         (("end_shop", "forced"), ("move_joker 1 0", "moved")))

    def test_a_hand_dragged_is_moved_before_its_cards_are_played(self) -> None:
        from antezero_bridge import reconcile

        before = SimScreen.of(self.game)
        before.hand = [before.hand[-1], *before.hand[:-1]]
        # the classifiers read the raised cards by their places on the screen
        fits = reconcile.results(self.game, ("play",), lambda base, legal: "play 3", before, SimScreen.of(played(CASE8[0], ["select", "play 129"])), ("play",))
        self.assertEqual([fit.steps for fit in fits], [(("move_hand 7 0", "moved"), ("play 3", "read"))])

        # the card dragged is not read: it is the one card of the hand that the others leave
        before.hand[0] = ("?", "c_base", None, None)
        fits = reconcile.results(self.game, ("play",), lambda base, legal: "play 3", before, SimScreen.of(played(CASE8[0], ["select", "play 129"])), ("play",))
        self.assertEqual([fit.steps for fit in fits], [(("move_hand 7 0", "moved"), ("play 3", "read"))])

    def test_hand_cards_not_read_are_the_hands_other_cards_in_each_order(self) -> None:
        from antezero_bridge import reconcile

        faces = SimScreen.of(self.game).hand
        dragged = [faces[-1], *faces[:-1]]
        unread = ("?", "c_base", None, None)
        self.assertEqual(reconcile.hand_moves(self.game, dragged), [["move_hand 7 0"]])
        self.assertEqual(reconcile.hand_moves(self.game, [unread, *dragged[1:]]), [["move_hand 7 0"]])
        self.assertEqual(reconcile.hand_moves(self.game, [unread, unread, *dragged[2:]]), [["move_hand 7 1"], ["move_hand 7 0"]])
        self.assertEqual(reconcile.hand_moves(self.game, [("X_X", "c_base", None, None), *dragged[1:]]), [], "a card that is not in the hand")
        self.assertEqual(reconcile.hand_moves(self.game, [unread] * (reconcile.MAX_UNREAD + 1) + dragged[reconcile.MAX_UNREAD + 1:]), [])

        # The House deals cards face down: the screen reads none of them. The Wheel can turn another card over in a video
        # than in the simulator: the screen reads one that the game has face down.
        state = json.loads(self.game.state_json())
        state["hand"][-1]["facing"] = "back"
        down = self.game.clone()
        down.load_state(json.dumps(state))
        self.assertEqual(reconcile.hand_moves(down, [unread, *dragged[1:]]), [["move_hand 7 0"]])
        self.assertEqual(reconcile.hand_moves(down, dragged), [["move_hand 7 0"]])

    def test_a_screen_is_the_simulators_only_in_every_number_read(self) -> None:
        from antezero_bridge import reconcile

        hud = self.screen.hud
        self.assertTrue(reconcile.shows(self.won, hud))
        self.assertFalse(reconcile.shows(self.won, hud | {"chips": 308}))
        self.assertFalse(reconcile.shows(self.game, hud))
        self.assertFalse(reconcile.shows(self.won, dict(list(hud.items())[: reconcile.MIN_AGREEMENT - 1])))
        self.assertTrue(reconcile.shows(self.won, dict(list(hud.items())[: reconcile.MIN_AGREEMENT])))

    def test_a_large_score_is_compared_as_the_game_prints_it(self) -> None:
        from antezero_bridge import reconcile

        for chips, steamodded, vanilla in ((123_400_000_000, 1.23e11, 1.234e11), (899_400_000_000, 8.99e11, 8.994e11),
                                           (99_999_999_999_999, 1.00e14, 1.000e14)):
            for shown in (steamodded, vanilla):
                self.assertEqual(reconcile.agreement({"chips": chips}, {"chips": shown}), 1, (chips, shown))
        self.assertEqual(reconcile.agreement({"chips": 899_400_000_000}, {"chips": 9.00e11}), 0)
        self.assertEqual(reconcile.agreement({"chips": 99_999_999_999}, {"chips": 1e11}), 0)

    def test_a_number_read_without_a_digit_or_with_its_last_twice_is_the_number(self) -> None:
        from antezero_bridge import reconcile

        self.assertEqual([reconcile.agreement({"chips": 1468}, {"chips": read}) for read in (1468, 146, 14, 147)], [1, 1, 0, 0])
        self.assertEqual([reconcile.agreement({"round": 24}, {"round": read}) for read in (24, 244, 2, 25, 42, 4)], [1, 1, 1, 0, 0, 0])
        self.assertEqual([reconcile.agreement({"dollars": 51}, {"dollars": read}) for read in (51, 5, 1, 50)], [1, 1, 0, 0])
        self.assertEqual([reconcile.agreement({"chips": 7}, {"chips": read}) for read in (7, 0)], [1, 0])
        self.assertEqual([reconcile.agreement({"chips": 8557}, {"chips": read}) for read in (557, 857, 855, 57, 8)], [1, 1, 1, 0, 0])
        self.assertEqual([reconcile.agreement({"chips": 480}, {"chips": read}) for read in (40, 80, 48, 4, 408)], [1, 1, 1, 0, 0])
        self.assertEqual([reconcile.agreement({"chips": 308}, {"chips": read}) for read in (38, 30, 8)], [1, 1, 0])
        self.assertEqual([reconcile.agreement({"chips": 30}, {"chips": read}) for read in (0, 3)], [0, 1])


@unittest.skipIf(antezero_sim is None, "antezero_sim is not installed")
class TestSeen(unittest.TestCase):
    def test_seen_is_the_part_of_the_dump_a_screen_shows(self) -> None:
        """In every state of the whole video's run, and of random play."""
        from antezero_bridge import bal, reconcile

        def shown(card: dict[str, Any]) -> dict[str, Any]:
            return {name: card[name] for name in ("key", "edition", "facing", "card", "seal") if name in card}

        def compare(game: "antezero_sim.Game") -> None:
            dump = json.loads(game.state_json())
            expected = {name: dump[name] for name in (*reconcile.HUD_NUMBERS, "state")}
            for area in ("hand", "jokers", "consumables", "shop_jokers", "pack_cards"):
                expected[area] = None if dump[area] is None else [shown(card) for card in dump[area]]
            self.assertEqual(game.seen(), expected)

        text = WHOLE.read_text()
        game = bal.start(text)
        for row in text.splitlines()[1:]:
            game.step(bal.legal_code(game, row))
            compare(game)
        for seed in ("BRIDGE1", "BRIDGE2", "BRIDGE3"):
            game, rng = antezero_sim.Game(seed, "b_red", 1), random.Random(seed)
            while not game.is_terminal():
                game.step(rng.choice(game.legal_codes()))
                compare(game)


@unittest.skipIf(antezero_sim is None, "antezero_sim is not installed")
class TestMissedClicks(unittest.TestCase):
    def missed(self, game: "antezero_sim.Game", money: Any, jokers: list[str], consumables: list[str],
               wares: list[str] | None = None) -> list[str]:
        """The missed clicks that lead to a screen with these cards held and, if given, these for sale."""
        from antezero_bridge import reconcile

        screen = SimScreen.of(game)
        screen.cards = {"jokers": jokers, "consumables": consumables}
        if wares is not None:
            screen.wares = wares
        return reconcile.missed_clicks(game, money, screen)

    def test_a_joker_gone_from_the_bar_was_sold_if_the_money_agrees(self) -> None:
        game = played(CASE8[0], [*CASE8_SHOP, JOKER[0], CAVENDISH[0]])
        money = game.dollars + CAVENDISH[1]
        self.assertEqual(self.missed(game, money, ["j_joker"], []), ["sell_joker 1"])
        self.assertEqual(self.missed(game, money + 1, ["j_joker"], []), [])
        self.assertEqual(self.missed(game, None, ["j_joker"], []), [])
        self.assertEqual(self.missed(game, money, ["j_joker", "j_blueprint"], []), [])

    def test_no_sale_is_inferred_of_a_joker_held_twice(self) -> None:
        game = played(CASE8[0], [*CASE8_SHOP, JOKER[0], JOKER[0]])
        self.assertEqual(self.missed(game, game.dollars + JOKER[1], ["j_joker"], []), [])

    def test_a_card_that_is_new_was_bought(self) -> None:
        game = played(CASE8[0], [*CASE8_SHOP, JOKER[0]])
        self.assertEqual(self.missed(game, game.dollars - 5, ["j_joker", "j_runner"], [], ["j_splash"]), ["buy 0"])
        self.assertEqual(self.missed(game, game.dollars - 5 + JOKER[1], ["j_runner"], [], ["j_splash"]), ["sell_joker 0", "buy 0"])
        self.assertEqual(self.missed(game, game.dollars - 5, ["j_joker", "j_runner"], []), [], "the shop still sells it")

    def test_a_card_gone_from_the_shop_was_bought_and_used_if_it_is_not_held(self) -> None:
        seed, codes = PLANET_SHOP
        game = played(seed, codes)
        self.assertEqual(self.missed(game, game.dollars - 3, [], [], ["j_supernova"]), ["buy_use 0 0"])
        self.assertEqual(self.missed(game, game.dollars - 3, [], ["c_saturn"], ["j_supernova"]), ["buy 0"])
        self.assertEqual(self.missed(game, game.dollars, [], [], ["j_supernova"]), [])

    def test_a_wee_joker_is_a_joker_to_the_item_detector(self) -> None:
        from antezero_bridge import reconcile

        wee = next(f"inject_joker {at} 0 0" for at in range(150)
                   if played(CASE8[0], [*CASE8_SHOP, f"inject_joker {at} 0 0"]).seen()["jokers"][0]["key"] == "j_wee")
        game = played(CASE8[0], [*CASE8_SHOP, wee, CAVENDISH[0]])
        screen = SimScreen.of(game)
        screen.cards = {**screen.cards, "jokers": ["j_joker", "j_cavendish"]}
        self.assertTrue(reconcile.holds(reconcile.look(game), screen))
        self.assertEqual(self.missed(game, game.dollars + 4, ["j_cavendish"], []), ["sell_joker 0"])

    def test_a_pack_that_was_paid_for_was_opened(self) -> None:
        from antezero_bridge import reconcile

        game = played(CASE8[0], CASE8_SHOP)
        self.assertEqual(self.missed(game, game.dollars - 6, [], []), ["open 1"])
        seed, codes = PACKS
        game = played(seed, codes)
        self.assertEqual(self.missed(game, game.dollars - 4, [], []), [], "two packs at one price")
        screen = SimScreen.of(game)
        screen.opened = [card["key"] for card in played(seed, [*codes, "open 1"]).seen()["pack_cards"]][:2]
        self.assertEqual(reconcile.missed_clicks(game, game.dollars - 4, screen), ["open 1"], "the screen shows the pack's cards")

    def test_a_joker_new_on_the_bar_was_picked_from_a_pack_that_was_paid_for(self) -> None:
        seed, codes = PACKS
        shop = played(seed, codes)
        pick = next(code for code in played(seed, [*codes, "open 0"]).legal_codes() if code.startswith("pick"))
        after = played(seed, [*codes, "open 0", pick])
        self.assertEqual(self.missed(shop, after.dollars, [c["key"] for c in after.seen()["jokers"]], []), ["open 0", pick])

    def test_a_shop_that_sells_other_cards_was_rerolled(self) -> None:
        game = played(CASE8[0], CASE8_SHOP)
        after = played(CASE8[0], [*CASE8_SHOP, "reroll"])
        self.assertEqual(self.missed(game, after.dollars, [], [], SimScreen.of(after).wares), ["reroll"])
        self.assertEqual(self.missed(game, game.dollars, [], [], SimScreen.of(after).wares), [])

    def test_a_shop_screen_can_show_fewer_cards_for_sale_than_the_game_but_no_other(self) -> None:
        from antezero_bridge import reconcile

        game = played(CASE8[0], CASE8_SHOP)
        screen = SimScreen.of(game)
        self.assertTrue(screen.wares)
        screen.wares = screen.wares[1:]
        self.assertTrue(reconcile.holds(game.seen(), screen))
        screen.wares = SimScreen.of(played(CASE8[0], [*CASE8_SHOP, "reroll"])).wares
        self.assertFalse(reconcile.holds(game.seen(), screen))

    def test_a_joker_that_lies_face_down_is_any_card_on_the_bar(self) -> None:
        from antezero_bridge import reconcile

        game = played(CASE8[0], [*CASE8_SHOP, JOKER[0], CAVENDISH[0]])
        state, screen = game.seen(), SimScreen.of(game)
        state["jokers"][0]["facing"] = "back"
        for bar, held in ((["j_certificate", "j_cavendish"], True), (["j_cavendish", "j_certificate"], True),
                          (["j_certificate", "j_blueprint"], False), (["j_cavendish"], False)):
            screen.cards = {**screen.cards, "jokers": bar}
            self.assertEqual(reconcile.holds(state, screen), held, bar)
        self.assertEqual(reconcile.joker_moves(state, ["j_cavendish", "j_certificate"]), [])

    def test_a_card_that_wears_other_art_is_any_card_on_the_screen(self) -> None:
        from antezero_bridge import reconcile

        game = played(CASE8[0], [*CASE8_SHOP, JOKER[0], CAVENDISH[0]])
        state, screen = game.seen(), SimScreen.of(game)
        state["jokers"][0]["key"] = "j_ring_master"
        for bar, held in ((["j_smiley", "j_cavendish"], True), (["c_moon", "j_cavendish"], True), (["j_smiley", "j_blueprint"], False)):
            screen.cards = {**screen.cards, "jokers": bar}
            self.assertEqual(reconcile.holds(state, screen), held, bar)
        self.assertEqual(reconcile.joker_moves(state, ["j_cavendish", "j_smiley"]), [])

        state["jokers"][0]["key"] = "j_joker"
        state["shop_jokers"][0]["key"] = "j_ring_master"
        screen.cards = {**screen.cards, "jokers": ["j_joker", "j_cavendish"]}
        screen.wares = ["j_smiley", *reconcile.wares(state)[1:]]
        self.assertTrue(reconcile.holds(state, screen))
        screen.wares = ["j_smiley", "j_blueprint", *reconcile.wares(state)[2:]]
        self.assertFalse(reconcile.holds(state, screen))

    def test_a_card_the_screen_does_not_name_is_any_card_of_the_game_and_the_screen_can_show_fewer(self) -> None:
        from antezero_bridge import reconcile

        game = played(CASE8[0], [*CASE8_SHOP, JOKER[0], CAVENDISH[0]])
        state, screen = game.seen(), SimScreen.of(game)
        for bar, held in ((["?", "j_cavendish"], True), (["?", "j_joker"], True), (["?", "?"], True), (["?"], True),
                          (["?", "j_blueprint"], False), (["j_joker"], False), (["?", "j_joker", "j_cavendish"], False)):
            screen.cards = {**screen.cards, "jokers": bar}
            self.assertEqual(reconcile.holds(state, screen), held, bar)
        self.assertEqual(reconcile.joker_moves(state, ["j_cavendish", "?"]), [])

    def test_a_use_on_hand_cards_is_told_by_the_hand_with_a_card_not_read(self) -> None:
        from antezero_bridge import reconcile

        codes = [*CASE8_SHOP, "inject_cons 0 11 0", "end_shop", "select"]  # Strength
        game, used = played(CASE8[0], codes), played(CASE8[0], [*codes, "use 0 3"])
        screen = SimScreen.of(used)
        self.assertEqual(reconcile.missed_clicks(game, used.dollars, screen), ["use 0 3"])
        screen.hand = [*screen.hand[:4], ("?", "c_base", None, None), *screen.hand[5:]]
        self.assertEqual(reconcile.missed_clicks(game, used.dollars, screen), ["use 0 3"])
        screen.hand = screen.hand[1:]
        self.assertEqual(reconcile.missed_clicks(game, used.dollars, screen), [], "a hand of fewer cards than the game's")

    def test_a_missed_use_of_death_on_a_card_dragged_left_of_the_one_it_copies_is_found(self) -> None:
        from antezero_bridge import reconcile

        codes = [*CASE8_SHOP, "inject_cons 0 13 0", "end_shop", "select"]  # Death
        game = played(CASE8[0], codes)
        last = len(game.seen()["hand"]) - 1
        unseen = [f"move_hand {last} 0", "use 0 3"]
        used = played(CASE8[0], [*codes, *unseen])
        self.assertNotEqual(reconcile.hand_faces(game.seen())[0], reconcile.hand_faces(game.seen())[last])
        self.assertEqual(reconcile.missed_clicks(game, used.dollars, SimScreen.of(used)), unseen)

    def test_the_hand_right_after_a_card_used_on_it_tells_which_cards_it_was_used_on(self) -> None:
        from antezero_bridge import reconcile

        codes = [*CASE8_SHOP, "inject_cons 0 15 0", "end_shop", "select"]  # The Devil
        game = played(CASE8[0], codes)
        used, before = SimScreen.of(played(CASE8[0], [*codes, "use 0 1"])), SimScreen.of(game)
        right, wrong = reconcile.used_hand(game, "use 0 1"), reconcile.used_hand(game, "use 0 2")
        self.assertEqual(right, used.hand)
        self.assertTrue(reconcile.used_shown(right, [used], False))
        self.assertFalse(reconcile.used_shown(wrong, [used], False))
        self.assertTrue(reconcile.used_shown(right, [before, used], False), "the last screen counts, not one before the use")
        missed = SimScreen.of(game)
        missed.hand = used.hand[:-1]
        self.assertFalse(reconcile.used_shown(wrong, [missed], False), "a card at the end not read")
        leaving = SimScreen.of(game)
        leaving.hand = used.hand[2:]
        self.assertTrue(reconcile.used_shown(right, [used, leaving], False), "a hand on its way out is passed over")
        unread = SimScreen.of(game)
        unread.hand = [*used.hand[:reconcile.DEALT - 1], *[("?", "c_base", None, None)] * (len(used.hand) - reconcile.DEALT + 1)]
        self.assertIsNone(reconcile.used_shown(right, [unread, leaving], False), "no screen tells")

    def test_a_consumable_that_is_gone_was_used_or_sold_by_the_money(self) -> None:
        game = played(CASE8[0], [*CASE8_SHOP, PLUTO[0]])
        self.assertEqual(self.missed(game, game.dollars, [], []), ["use 0 0"])
        self.assertEqual(self.missed(game, game.dollars + PLUTO[1], [], []), ["sell_consumable 0"])
        # two of them are one card: either was used
        game = played(CASE8[0], [*CASE8_SHOP, PLUTO[0], PLUTO[0]])
        self.assertEqual(self.missed(game, game.dollars, [], ["c_pluto"]), ["use 0 0"])


class TestScreen(unittest.TestCase):
    def test_an_item_the_detector_takes_for_no_card_is_none_and_a_wee_joker_goes_by_jokers_name(self) -> None:
        from unittest import mock

        import numpy as np

        from antezero_bridge import video

        frame = (np.zeros((1080, 1920, 3), np.uint8), 0, 0.0)
        bar = [SimpleNamespace(key="unknown", box=[20, 40, 70, 265]), SimpleNamespace(key="j_wee", box=[100, 40, 268, 265]),
               SimpleNamespace(key="j_half", box=[450, 40, 618, 180])]
        with mock.patch.object(video, "recognize_shop", return_value=SimpleNamespace(joker_bar=bar, consumeables=[])):
            held = video.Screen(frame, {}, video.Walk(), "cpu").held()
        self.assertEqual(held["jokers"], ["j_joker", "j_half"])

    def test_no_card_is_named_on_a_shelf_where_one_is_mostly_under_the_next(self) -> None:
        from unittest import mock

        import numpy as np

        from antezero_bridge import video

        frame = (np.zeros((1080, 1920, 3), np.uint8), 0, 0.0)
        bar = [SimpleNamespace(key=key, box=[x, 60, x + 87, 280]) for key, x in (("j_mail", 500), ("j_sly", 560), ("j_golden", 650))]
        with mock.patch.object(video, "recognize_shop", return_value=SimpleNamespace(joker_bar=bar, consumeables=[])):
            held = video.Screen(frame, {}, video.Walk(), "cpu").held()
        self.assertEqual(held["jokers"], ["?", "?", "?"])

    def test_a_consumable_in_a_box_of_no_card_s_shape_is_none(self) -> None:
        from unittest import mock

        import numpy as np

        from antezero_bridge import video

        frame = (np.zeros((1080, 1920, 3), np.uint8), 0, 0.0)
        shelf = [SimpleNamespace(key="c_pluto", box=[1371, 60, 1460, 280]), SimpleNamespace(key="j_red_card", box=[1480, 31, 1712, 301])]
        with mock.patch.object(video, "recognize_shop", return_value=SimpleNamespace(joker_bar=[], consumeables=shelf)):
            held = video.Screen(frame, {}, video.Walk(), "cpu").held()
        self.assertEqual(held["consumables"], ["c_pluto"])


class SimScreens:
    """The screens of a game played in the simulator: frame `k` is the screen before its click `k`."""

    def __init__(self, seed: str, codes: list[str]) -> None:
        game = antezero_sim.Game(seed, "b_red", 1)
        self.truth = codes
        self.screens = [SimScreen.of(game)]
        for code in codes:
            game.step(code)
            self.screens.append(SimScreen.of(game))
        # What a test makes the classifiers read of a click, by its frame.
        self.misreads: dict[int, str | None] = {}
        # The screens a little before those of `screens`, where a test has them differ.
        self.befores: dict[int, SimScreen] = {}
        # The screens of `screens` with their HUD read again in the frame moved a little, where a test has them.
        self.moves: dict[int, list[SimScreen]] = {}

    def clicks(self) -> list[SimpleNamespace]:
        from antezero_bridge import video
        from game.balatro_models import ActionType

        types = {verb: kind for kind, verbs in video.BUTTONS.items() for verb in verbs}
        types |= {"sort 0": ActionType.SORT_RANK, "sort 1": ActionType.SORT_SUIT}
        return [SimpleNamespace(action_type=types.get(code, types[code.split()[0]]), target_frame=at, frame_id=at)
                for at, code in enumerate(self.truth)]

    def at(self, click: SimpleNamespace) -> SimScreen:
        return self.screens[click.target_frame]

    def earlier(self, click: SimpleNamespace) -> SimScreen:
        return self.befores.get(click.target_frame, self.at(click))

    def moved(self, click: SimpleNamespace) -> list[SimScreen]:
        return self.moves.get(click.target_frame, [])

    def after(self, click: SimpleNamespace) -> list[SimScreen]:
        return []

    def read(self, game: "antezero_sim.Game", click: SimpleNamespace, legal: list[str]) -> str | None:
        return self.misreads.get(click.target_frame, self.truth[click.target_frame])


@unittest.skipIf(antezero_sim is None, "antezero_sim is not installed")
class TestWalk(unittest.TestCase):
    def walk(self, seed: str, screens: SimScreens, clicks: list[SimpleNamespace] | None = None) -> Any:
        from antezero_bridge import video

        walk = video.Walk()
        video.follow(antezero_sim.Game(seed, "b_red", 1), clicks or screens.clicks(), screens, walk)
        return walk

    def test_true_screens_are_walked_to_the_last_click_which_no_screen_follows(self) -> None:
        for seed in ("BRIDGE1", "BRIDGE2", "BRIDGE3"):
            _, codes = random_game(seed, 300)
            walk = self.walk(seed, SimScreens(seed, codes))
            self.assertEqual(walk.codes, codes[:-1])
            self.assertGreater(len(walk.codes), 5)
            self.assertIsNone(walk.stopped)
            self.assertNotIn("repaired", walk.outcomes)

    def test_a_misread_play_is_repaired_by_the_score(self) -> None:
        seed, straight, flush = CASE8
        screens = SimScreens(seed, ["select", straight, "cash_out", "end_shop"])
        screens.misreads[1] = flush
        walk = self.walk(seed, screens)
        self.assertEqual(walk.codes, ["select", straight, "cash_out"])
        self.assertEqual(walk.outcomes["repaired"], 1)
        self.assertEqual((walk.unconfirmed, walk.stopped), ([], None))

    def test_of_plays_that_no_screen_tells_apart_the_read_is_recorded_and_marked(self) -> None:
        seed, straight, flush = CASE8
        for read in (straight, flush):
            screens = SimScreens(seed, ["select", straight, "cash_out", "end_shop"])
            screens.misreads[1] = read
            del screens.screens[2].hud["chips"]
            walk = self.walk(seed, screens)
            self.assertEqual(walk.codes, ["select", read, "cash_out"])
            self.assertEqual((walk.unconfirmed, walk.stopped), ([1], None))

    def test_a_result_that_only_a_later_screen_rules_out_is_taken_back(self) -> None:
        """Which planet was picked from a pack shows in no number or card until its hand is played, a round later."""
        seed, codes, picked, other, pair = LATER
        truth = [*codes, picked, "end_shop", "select", pair, "play 1"]
        screens = SimScreens(seed, truth)
        screens.misreads[len(codes)] = other
        walk = self.walk(seed, screens)
        self.assertEqual((walk.codes, walk.stopped), (truth[:-1], None))
        self.assertTrue(any("another result of" in note for note in walk.notes), walk.notes)
        self.assertIn(len(codes), walk.unconfirmed)

    def test_a_misread_pick_is_repaired_by_the_joker_on_the_bar(self) -> None:
        seed, codes = PACKS
        truth = [*codes, "open 0", "pick 0 0", "end_shop", "select"]
        screens = SimScreens(seed, truth)
        screens.misreads[len(codes) + 1] = "pick 1 0"
        walk = self.walk(seed, screens)
        self.assertEqual(walk.codes, truth[:-1])
        self.assertIsNone(walk.stopped)

    def test_a_screen_with_a_joker_hidden_is_read_again_a_little_earlier(self) -> None:
        codes = [*CASE8_SHOP, "buy 0", "buy 0", "end_shop", "select"]
        screens = SimScreens(CASE8[0], codes)
        whole = screens.screens[5]
        screens.befores[5] = whole
        screens.screens[5] = SimScreen(whole.hud, {**whole.cards, "jokers": whole.cards["jokers"][:1]}, whole.hand, whole.wares)
        walk = self.walk(CASE8[0], screens)
        self.assertEqual((walk.codes, walk.stopped), (codes[:-1], None))

        del screens.befores[5]
        self.assertIn("frame 4: Buy Card", self.walk(CASE8[0], screens).stopped)

    def test_a_pack_screen_with_its_cards_misread_is_read_by_its_hud(self) -> None:
        """youtube.com/watch?v=FXwhuP3NBpw, frame 37702: the joker bar read a second Red Card in a pack."""
        seed, codes = PACKS
        truth = [*codes, "open 0", "skip_pack", "end_shop", "select"]
        screens = SimScreens(seed, truth)
        pack = screens.screens[len(codes) + 1]
        screens.screens[len(codes) + 1] = SimScreen(pack.hud, {**pack.cards, "jokers": [*pack.cards["jokers"], "j_joker"]},
                                                    pack.hand, pack.wares)
        walk = self.walk(seed, screens)
        self.assertEqual((walk.codes, walk.stopped), (truth[:-1], None))
        self.assertTrue(any("misread" in note for note in walk.notes), walk.notes)

    def test_a_screen_with_its_score_misread_is_read_again_in_the_frame_moved_a_little(self) -> None:
        seed, straight, _ = CASE8
        screens = SimScreens(seed, ["select", straight, "cash_out", "end_shop"])
        right = screens.screens[2]
        screens.screens[2] = SimScreen({**right.hud, "chips": 9}, right.cards, right.hand, right.wares)
        self.assertIn("frame 1: Play Hand", self.walk(seed, screens).stopped)

        screens.moves[2] = [SimScreen({**right.hud, "chips": 7}, right.cards, right.hand, right.wares), right]
        walk = self.walk(seed, screens)
        self.assertEqual((walk.codes, walk.stopped), (["select", straight, "cash_out"], None))
        self.assertTrue(any("moved a little" in note for note in walk.notes), walk.notes)

    def test_the_walk_stops_at_a_screen_that_is_not_the_simulators(self) -> None:
        seed, straight, _ = CASE8
        screens = SimScreens(seed, ["select", straight, "cash_out", "end_shop", "select"])
        screens.screens[3].hud["dollars"] += 1
        walk = self.walk(seed, screens)
        self.assertEqual(walk.codes, ["select", straight])
        self.assertIn("frame 2: Cash Out: no result of it is on the next screen", walk.stopped)

        screens = SimScreens("OTHER", ["select", "play 1"])
        screens.screens[0].hud["dollars"] = 99
        walk = self.walk("OTHER", screens)
        self.assertEqual(walk.codes, [])
        self.assertIn("the first screen is not a new run", walk.stopped)

    def test_the_walk_stops_at_a_click_whose_button_is_not_legal(self) -> None:
        from game.balatro_models import ActionType

        seed, straight, _ = CASE8
        screens = SimScreens(seed, ["select", straight, "cash_out", "end_shop"])
        del screens.screens[2].hud["chips"]  # else the score tells the Play that the click is taken for none
        for at in (0, 1):
            clicks = screens.clicks()
            clicks[at].action_type = ActionType.NEXT_ROUND
            walk = self.walk(seed, screens, clicks)
            self.assertEqual(walk.codes, [])
            self.assertIn("frame 0", walk.stopped)

    def test_clicks_on_a_button_that_is_not_legal_after_a_click_on_the_same_button_are_none(self) -> None:
        from game.balatro_models import ActionType

        truth = ["select", *["discard 1"] * 4, "play 1", "play 1"]
        screens = SimScreens(CASE8[0], truth)
        self.assertEqual(screens.screens[5].hud["discards_left"], 0)
        clicks = screens.clicks()
        clicks.insert(5, SimpleNamespace(action_type=ActionType.DISCARD, target_frame=5, frame_id=5))
        walk = self.walk(CASE8[0], screens, clicks)
        self.assertEqual((walk.codes, walk.stopped), (truth[:-1], None))
        self.assertTrue(any("Discard is not legal there" in note for note in walk.notes), walk.notes)

        for _ in range(2):
            clicks.insert(5, SimpleNamespace(action_type=ActionType.DISCARD, target_frame=5, frame_id=5))
            walk = self.walk(CASE8[0], screens, clicks)
            self.assertEqual((walk.codes, walk.stopped), (truth[:-1], None))

    def test_plays_and_a_discard_the_detector_missed_are_found_by_the_cards_gone_from_the_hand(self) -> None:
        truth = ["select", "play 1", "play 3", "discard 6", "play 16", "discard 1", "discard 1"]
        screens = SimScreens(CASE8[0], truth)
        clicks = screens.clicks()
        del clicks[2:4]
        walk = self.walk(CASE8[0], screens, clicks)
        self.assertIsNone(walk.stopped)
        self.assertEqual(walk.outcomes["inferred"], 2)
        after = played(CASE8[0], walk.codes).seen()
        self.assertEqual(after, played(CASE8[0], truth[:-1]).seen())

    def test_a_missed_play_that_won_the_round_is_found_by_the_score(self) -> None:
        """The round's end shows no hand to tell the Play's cards by (youtube.com/watch?v=i02Znoxt8rA, frame 16592)."""
        seed, straight, _ = CASE8
        screens = SimScreens(seed, ["select", straight, "cash_out", "end_shop"])
        clicks = screens.clicks()
        del clicks[1]
        walk = self.walk(seed, screens, clicks)
        self.assertEqual(walk.codes, ["select", straight, "cash_out"])
        self.assertEqual(walk.outcomes["inferred"], 1)

    def test_two_clicks_missed_on_end_before_a_button_that_needs_both_are_filled_in(self) -> None:
        seed, straight, _ = CASE8
        truth = ["select", straight, "cash_out", "end_shop", "select", "play 1", "play 1"]
        screens = SimScreens(seed, truth)
        clicks = screens.clicks()
        del clicks[3:5]
        walk = self.walk(seed, screens, clicks)
        self.assertEqual((walk.codes, walk.stopped), (truth[:-1], None))
        self.assertEqual(walk.outcomes["bridged"], 2)

    def test_a_click_the_classifiers_read_nothing_of_is_recorded_if_the_screen_tells_it(self) -> None:
        seed, straight, _ = CASE8
        screens = SimScreens(seed, ["select", straight, "cash_out", "end_shop"])
        screens.misreads[1] = None
        self.assertEqual(self.walk(seed, screens).codes, ["select", straight, "cash_out"])

        screens = SimScreens(seed, ["select", "play 211", "play 1"])
        screens.misreads[1] = None
        screens.screens[2].hand = []
        walk = self.walk(seed, screens)
        self.assertEqual(walk.codes, ["select"])
        self.assertIn("frame 1: Play Hand", walk.stopped)


class TestPool(unittest.TestCase):
    def test_a_recordings_shops_and_blind_selections_are_its_start_points(self) -> None:
        import tempfile

        from antezero_bridge import pool

        with tempfile.TemporaryDirectory() as made:
            pool.build(Path(made), [WHOLE])
            pool.build(Path(made), [WHOLE])
            entries = [json.loads(row) for row in (Path(made) / "index.jsonl").read_text().splitlines()]
            recording = (Path(made) / "recordings" / WHOLE.name).read_text()
        self.assertEqual([entry["id"] for entry in entries], list(range(len(entries))))
        self.assertEqual(Counter(entry["tags"]["state"] for entry in entries), {"SHOP": 21, "BLIND_SELECT": 23})
        self.assertEqual(sorted({entry["tags"]["ante"] for entry in entries}), list(range(1, 9)))
        self.assertEqual(len(recording.splitlines()) - 1, entries[-1]["k"])
        for entry in entries:
            state = json.loads(antezero_sim.Game.from_recording(recording, entry["k"]).state_json())
            self.assertEqual((state["state"], [card["key"] for card in state["jokers"]], state["won"]),
                             (entry["tags"]["state"], entry["tags"]["jokers"], False))
        self.assertEqual((entries[0]["tags"]["deck_name"], entries[0]["tags"]["stake"], entries[0]["tags"]["deck_size"]), ("b_magic", 8, 52))


if __name__ == "__main__":
    unittest.main()
