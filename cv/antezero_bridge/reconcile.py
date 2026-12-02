"""Chooses the simulator action that a vision read of a click stands for.

Stage 1 of the video pipeline names the button that was clicked, the classifiers read which
cards or which slot it applied to, and the HUD shows the result. With the seed known the
simulator lists the legal actions of that button and predicts the result of each, so a read
that is illegal, or whose result is not the one on screen, is replaced by the nearest action
that is.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from itertools import combinations, permutations
import json
import math
import re
from typing import Any, Protocol

import antezero_sim

# What the pipeline can read off the screen after an action, by level of effort: the HUD's
# numbers (its OCR model), then the faces of the hand cards (its card classifier), then which
# jokers, consumables, shop items and pack cards are there (its shop classifier).
HUD = ("dollars", "chips", "hands_left", "discards_left", "ante", "round", "reroll_cost", "state")
AREAS = ("jokers", "consumables", "shop_jokers", "shop_booster", "shop_vouchers", "pack_cards")


def observe(game: antezero_sim.Game, hand: bool = False, items: bool = False) -> dict[str, Any]:
    """The simulator's prediction of what the screen shows."""
    state = json.loads(game.state_json())
    seen = {key: state[key] for key in HUD}
    seen["blind_chips"] = state["blind"]["chips"]
    for area in AREAS:
        seen[area] = len(state[area] or [])
    seen["hand_size"] = len(state["hand"])
    if hand:
        seen["hand"] = [_face(c) for c in state["hand"]]
    if items:
        for area in AREAS:
            seen[f"{area}_cards"] = [(c.get("card", c["key"]), c["edition"]) for c in state[area] or []]
    return seen


def _face(card: dict[str, Any]) -> tuple[Any, ...] | None:
    if card["facing"] != "front":
        return None
    return (card["card"], card["key"], card["edition"], card["seal"])


def verb(code: str) -> str:
    return code.split()[0]


def candidates(game: antezero_sim.Game, button: str) -> list[str]:
    """The legal actions of one button."""
    if button == "sort":
        # `legal_codes` leaves out the free reorders; the two sort buttons are there in every round.
        return ["sort 0", "sort 1"] if game.phase == "round" else []
    return game.legal_codes_of([button])


def clickable(game: antezero_sim.Game, buttons: tuple[str, ...]) -> bool:
    """Whether any of the buttons has a legal action."""
    return game.has_legal(buttons) or ("sort" in buttons and game.phase == "round")


def consistent(game: antezero_sim.Game, codes: list[str], screen: dict[str, Any]) -> list[str]:
    """The actions whose result is the one on `screen` (an `observe` of the next state, or part of one)."""
    out = []
    for code in codes:
        after = game.clone()
        after.step(code)
        predicted = observe(after, hand="hand" in screen, items="jokers_cards" in screen)
        if all(predicted[key] == value for key, value in screen.items()):
            out.append(code)
    return out


def distance(a: str, b: str) -> int:
    """How far a read is from an action of the same button: slots that differ, plus hand cards that differ."""
    x, y = a.split()[1:], b.split()[1:]
    if len(x) != len(y):
        return 99
    if not x:
        return 0
    cards = bin(int(x[-1]) ^ int(y[-1])).count("1") if len(x) == 2 or verb(a) in ("play", "discard") else None
    if cards is None:
        return sum(p != q for p, q in zip(x, y))
    return cards + sum(p != q for p, q in zip(x[:-1], y[:-1]))


def repair(game: antezero_sim.Game, read: str, screen: dict[str, Any]) -> str | None:
    """The action to record for `read`: the legal action of its button nearest to it among those
    that give `screen`; None if no action of that button does (the click or the HUD was misread)."""
    fits = consistent(game, candidates(game, verb(read)), screen)
    return min(fits, key=lambda code: distance(read, code), default=None)


# The HUD's numbers that the video walk reads on every screen, by their names in the simulator's state.
HUD_NUMBERS = ("dollars", "chips", "hands_left", "discards_left", "ante", "round")
# How many of them a screen must show for it to be checked against the simulator at all: the OCR
# leaves a number unread when it is not sure of it. Under a boss blind, which colours the HUD, that
# is often the money, the ante and the round score.
MIN_AGREEMENT = 3
# From here the game prints a number as a few digits and an exponent (`number_format`).
E_SWITCH_POINT = 1e11
# Clicks the detector can miss without the game stopping: the next click's button is then legal
# only after them. Opening a pack is one, and leaving it, by its Skip button or by picking a card.
# It misses two on end (Next Round and Select Blind, a Cash Out and a pack opened), not seen: three.
BRIDGES = ("cash_out", "end_shop", "select", "open", "skip_pack", "pick")
MAX_BRIDGES = 2
# How many clicks on the cards held (`missed_clicks`) the detector may have missed between two it saw.
MAX_MISSED = 3
# Missed clicks are looked for after the read action and the ones nearest it, this many: a Play has up to 218 legal
# actions, and looking behind each of them made a backtrack at a stop take seconds per click (FXwhuP3NBpw, click 423).
SEARCHED = 8


class Screen(Protocol):
    """What the classifiers read on the frame just before a click."""

    # The HUD numbers that were read, by their names in `HUD_NUMBERS`.
    hud: dict[str, Any]

    def held(self) -> dict[str, list[str]]:
        """The jokers and the consumables on the screen, each from the left; "?" for one it does not name."""

    def shop(self) -> list[str]:
        """The jokers and the consumables for sale on the screen of a shop, from the left."""

    def pack(self) -> list[str]:
        """The jokers and the consumables of the open pack on the screen, from the left."""

    def faces(self, in_pack: bool) -> list[tuple[Any, ...]]:
        """The hand cards on the screen, from the left, as `hand_faces` has the game's; "?" for the card of one face down."""


@dataclass(frozen=True)
class Fit:
    """One way a click led to the screen before the next click."""

    # The game on that screen.
    game: antezero_sim.Game
    # What was played to get there, each code with how it is known: "moved" (a card dragged),
    # "forced" (the button's one legal action), "read" (the classifiers' read), "repaired" (another
    # action of the button), "inferred" (a click the detector missed, seen on the cards held),
    # "bridged" (a click the detector missed, without which the next click's button is not legal).
    steps: tuple[tuple[str, str], ...]
    # Whether the click itself did nothing.
    rejected: bool


def predicted(game: antezero_sim.Game) -> dict[str, Any]:
    """What the HUD OCR and the detectors should read in `game`, and its state."""
    state = json.loads(game.state_json())
    return {**{name: state[name] for name in HUD_NUMBERS},
            "jokers": sorted(c["key"] for c in state["jokers"]),
            "consumables": sorted(c["key"] for c in state["consumables"]),
            "hand": sorted(c["card"] for c in state["hand"] if c["facing"] == "front"), "state": state}


def _displays(number: float) -> set[float]:
    """What the HUD's text for `number` reads as.

    From `E_SWITCH_POINT` the game prints a mantissa and an exponent (`number_format`): vanilla
    three decimals, Steamodded two (one from 1e100).
    """
    if number < E_SWITCH_POINT:
        return {number}
    rounded = float(f"{number:.4g}")
    exponent = math.floor(math.log10(rounded))
    mantissa = math.floor(rounded / 10**exponent * 1000 + 0.4999999999999994) / 1000
    if mantissa >= 10:
        mantissa, exponent = mantissa / 10, exponent + 1
    return {float(f"{mantissa:.{decimals}f}e{exponent}") for decimals in (3, 1 if exponent >= 100 else 2)}


def _reads(value: float, number: float) -> bool:
    """Whether the OCR's read `value` of a HUD number is what the HUD shows for `number`.

    Under boss blinds, which colour the HUD, the OCR loses the last digit of a number ("1,468"
    read as "146", $51 as "5", round 21 as "2"), reads it twice (round 24 as "244"), or loses
    any digit of a number of three or more ("8,557" read as "557", 480 as "40"): such a read is
    the number's too.
    """
    if value in _displays(number) or not 10 <= number < E_SWITCH_POINT:
        return value in _displays(number)
    digits = str(int(number))
    lost = {int(rest) for at in range(len(digits) if number >= 100 else 0) if not (rest := digits[:at] + digits[at + 1:]).startswith("0")}
    return value in (number // 10, number * 10 + number % 10) or value in lost


def agreement(expected: dict[str, Any], hud: dict[str, Any]) -> int:
    """How many of the HUD numbers read are the ones the HUD shows for `expected`."""
    return sum(_reads(value, expected[name]) for name, value in hud.items())


def shows(game: antezero_sim.Game, hud: dict[str, Any]) -> bool:
    """Whether a screen with the HUD numbers `hud` is `game`: `MIN_AGREEMENT` numbers were read, and each is the game's."""
    return len(hud) >= MIN_AGREEMENT and agreement(predicted(game), hud) == len(hud)


def reaching(game: antezero_sim.Game, buttons: tuple[str, ...]) -> list[tuple[antezero_sim.Game, list[str]]]:
    """The games in which a click of one of `buttons` is legal, each with the missed clicks that lead to it.

    That is `game`; or, if none is legal in it, `game` after the fewest clicks of `BRIDGES`
    (`MAX_BRIDGES` at most) after which one is.
    """
    out, level = [], [(game, [])]
    for _ in range(MAX_BRIDGES + 1):
        out = [(at, codes) for at, codes in level if clickable(at, buttons)]
        if out:
            break
        ahead = []
        for at, codes in level:
            for bridge in at.legal_codes_of(BRIDGES):
                after = at.clone()
                after.step(bridge)
                ahead.append((after, [*codes, bridge]))
        level = ahead
    return out


# A Wee Joker is the Joker's picture, smaller. The item detector names either one the other: both go by one name.
ALIKE = {"j_wee": "j_joker"}
# Cards that wear other art in the channel's videos, which the item detector names as some other card: Showman
# is a man at a microphone (youtube.com/watch?v=JlRFOtTFWM0, frame 13198).
UNNAMED = {"j_ring_master"}


def look(game: antezero_sim.Game) -> dict[str, Any]:
    """`Game.seen` with the cards the item detector does not tell apart under one name (`ALIKE`)."""
    state = game.seen()
    for area in ("jokers", "shop_jokers", "pack_cards"):
        for card in state[area] or []:
            card["key"] = ALIKE.get(card["key"], card["key"])
    return state


def wares(state: dict[str, Any]) -> list[str]:
    """The jokers and consumables for sale in a game's state. (A shop can sell playing cards too, which the item detector does not name.)"""
    return [c["key"] for c in state["shop_jokers"] if "card" not in c]


def _same(cards: list[dict[str, Any]], keys: list[str]) -> bool:
    """Whether cards of a game's state are the ones read on the screen (`Screen.held`), in any order.

    A card that lies face down (Amber Acorn turns the jokers over), or that wears other art
    (`UNNAMED`), is any card on the screen. A card the screen does not name ("?") is any card
    of the state, and lies among cards so close that the screen can show fewer than there are.
    """
    front = Counter(c["key"] for c in cards if c["facing"] == "front" and c["key"] not in UNNAMED)
    named = Counter(key for key in keys if key != "?")
    unnamed = len(keys) - named.total()
    return ((len(keys) == len(cards) or 0 < unnamed and len(keys) < len(cards))
            and (front - named).total() <= len(cards) - named.total() and (named - front).total() <= len(cards) - front.total())


def holds(state: dict[str, Any], screen: Screen) -> bool:
    """Whether the jokers and consumables of a game's state are the ones on the screen (`_same`), and it sells what the screen has for sale.

    (A shop that slides back in after a pack shows none of its cards yet: the screen can have fewer for sale.)
    """
    other = sum(key in UNNAMED for key in wares(state))
    return (all(_same(state[area], keys) for area, keys in screen.held().items())
            and (state["state"] != "SHOP" or (Counter(screen.shop()) - Counter(wares(state))).total() <= other))


def hand_faces(state: dict[str, Any]) -> list[tuple[Any, ...]]:
    """The hand of a game's state (`Game.seen`), from the left: each card ("S_A"; None for a Stone Card), then its enhancement, edition and seal."""
    return [(None if c["key"] == "m_stone" else c["card"], c["key"], c["edition"], c["seal"]) for c in state["hand"]]


def used_hand(game: antezero_sim.Game, code: str) -> list[tuple[Any, ...]]:
    """The hand of `game` as `code` leaves it (`hand_faces`): each card in its place, as a card used on it changed it,
    those destroyed gone. The screen shows it right after the click, also when the hand is gone from the game's state by
    then (a pack the card was picked from closes)."""
    before = json.loads(game.state_json())["hand"]
    after = game.clone()
    after.step(code)
    state = json.loads(after.state_json())
    cards = {c["sort_id"]: c for zone in ("hand", "deck", "discard") for c in state[zone]}
    return hand_faces({"hand": [cards[c["sort_id"]] for c in before if c["sort_id"] in cards]})


def used_shown(hand: list[tuple[Any, ...]], screens: list[Screen], in_pack: bool) -> bool | None:
    """Whether the last of `screens` that shows as many hand cards as `hand` (`used_hand`) or one fewer, `DEALT` of them
    read at least, shows `hand`: each card read one of it with its enhancement. None if no screen shows so many. The
    last: a card used on several turns them one by one, and a screen between two fits a use on fewer (5zf23GgGYyY); a
    hand on its way out shows some cards only, and they can fit a wrong use as well (0WTg0SvyPhI frame 31710). One
    fewer: the detector misses the card at the end of a long hand at times (l8LgWa6I-PA frame 22960, 11 of 12)."""
    for screen in reversed(screens):
        faces = screen.faces(in_pack)
        read = Counter(face[:2] for face in faces if face[0] != "?")
        if len(hand) - 1 <= len(faces) <= len(hand) and sum(read.values()) >= DEALT:
            return not read - Counter(face[:2] for face in hand)
    return None


def _hand_is(state: dict[str, Any], screen: Screen) -> bool:
    """Whether the screen shows the whole hand of a game's state: as many cards, each one read (not "?") one of the hand's."""
    faces = screen.faces(state["pack_cards"] is not None)
    return len(faces) == len(state["hand"]) and not Counter(face for face in faces if face[0] != "?") - Counter(hand_faces(state))


def missed_clicks(game: antezero_sim.Game, money: Any, screen: Screen) -> list[str]:
    """The clicks the detector missed, if they turn `game` into a game with `money` and the cards on `screen` (`holds`).

    They are sales and uses of cards that are gone (Death's after a drag), purchases of cards that are new or gone from
    the shop (bought, or bought and used) and of playing cards for sale, a Reroll of a shop that sells other cards, a pack
    opened, picks of its cards that are new, and the Cash Out: `MAX_MISSED` at most and no more than needed. A use on hand cards counts only if it
    leaves the hand that `screen` shows. Nothing is inferred without the money read, or if such
    clicks lead to more than one game (but for two that differ in which of two equal cards was
    used on: then the one with the hand in the screen's order; and for two packs: the one with
    the cards the screen shows).
    """
    if money is None:
        return []
    held = screen.held()
    found: dict[str, tuple[list[str], dict[str, Any]]] = {}
    paths = [(game, [])]
    for _ in range(MAX_MISSED + 1):
        ahead = []
        for at, codes in paths:
            state = look(at)
            owned = {area: Counter(c["key"] for c in state[area]) for area in held}
            # No other of these clicks changes the hand, so a use on hand cards is followed only if it leaves the screen's.
            if aimed(codes[-1:]) and not _hand_is(state, screen):
                continue
            if state["dollars"] == money and holds(state, screen):
                found.setdefault(at.state_json(), (codes, state))
                continue
            gone = {area: owned[area] - Counter(held[area]) for area in held}
            new = Counter(held["jokers"]) - owned["jokers"] + Counter(held["consumables"]) - owned["consumables"]
            clicks = [f"sell_joker {i}" for i, c in enumerate(state["jokers"]) if gone["jokers"][c["key"]]]
            legal = at.legal_codes()
            for i, c in enumerate(state["consumables"]):
                # Of consumables that are the same card, the first stands for all (the screen's keys do not tell
                # Perkeo's Negative copy from the card it copied).
                if gone["consumables"][c["key"]] and c["key"] not in [o["key"] for o in state["consumables"][:i]]:
                    clicks += [f"sell_consumable {i}", *(code for code in legal if code.startswith(f"use {i} "))]
            sold, restocked = Counter(), False
            if state["state"] == "SHOP":
                sold = Counter(wares(state)) - Counter(screen.shop())
                restocked = bool(Counter(screen.shop()) - Counter(wares(state)))
            for i, c in enumerate(state["shop_jokers"]):
                # The item detector names no playing card for sale: only the money tells that one was bought.
                if new[c["key"]] or sold[c["key"]] or "card" in c:
                    clicks += [f"buy {i}", f"buy_use {i} 0"]
            if restocked:
                clicks.append("reroll")
            clicks += [code for code in legal if code.startswith("open ")]
            for i, c in enumerate(state["pack_cards"] or []):
                if new[c["key"]]:
                    clicks += [code for code in legal if code.startswith(f"pick {i} ")]
            # A Cash Out counts its money up for seconds: the screen before a click made meanwhile does not show it
            # yet, and the click then counts as one that did nothing.
            clicks.append("cash_out")
            for code in clicks:
                if code in legal:
                    after = at.clone()
                    after.step(code)
                    ahead.append((after, [*codes, code]))
            # Death turns the left of its two cards into the right one: for the right one to become the left, it
            # was dragged before it, unseen like the use (youtube.com/watch?v=WEHAuBmXtek, frame 102032).
            for i, c in enumerate(state["consumables"]):
                if c["key"] == "c_death" and gone["consumables"][c["key"]]:
                    for to, dragged in combinations(range(len(state["hand"])), 2):
                        drag, use = f"move_hand {dragged} {to}", f"use {i} {3 << to}"
                        after = at.clone()
                        after.step(drag)
                        if use in after.legal_codes():
                            after.step(use)
                            ahead.append((after, [*codes, drag, use]))
        if found or not ahead:
            break
        paths = ahead
    fits = list(found.values())
    if len(fits) > 1 and all(aimed(codes) for codes, _ in fits):
        fits = [(codes, state) for codes, state in fits if hand_faces(state) == screen.faces(state["pack_cards"] is not None)]
    if len(fits) > 1 and screen.pack():
        # Of two packs at one price, the one whose cards the screen shows was opened.
        fits = [(codes, state) for codes, state in fits
                if not Counter(screen.pack()) - Counter(c["key"] for c in state["pack_cards"] or [])]
    return fits[0][0] if len(fits) == 1 else []


# How many cards may have left the hand for `missed_hands` to look for the Plays and Discards that took them.
MAX_GONE = 6
# How many Plays and Discards in a row `missed_hands` looks for. Over 82 videos' walks each one it found was alone, and
# with every subset of `MAX_GONE` cards a third level made a backtrack at a stop take seconds per click.
MAX_HANDS = 2


def missed_hands(game: antezero_sim.Game, screen: Screen) -> list[str]:
    """The Plays and Discards the detector missed in a round, if they turn `game` into the game on `screen`.

    The HUD tells that there are any: fewer hands or discards are left than in `game`. Each
    took cards that are no longer in the hand on the screen (`MAX_GONE` at most, or nothing is
    inferred); a Play that ended the round, which leaves no hand on the screen, is told by the
    score. `MAX_HANDS` at most and no more than needed; of several ways to the screen's game,
    the first found.
    """
    hud = screen.hud
    paths = [(game, [])]
    for _ in range(MAX_HANDS):
        ahead = []
        for at, codes in paths:
            if at.phase != "round":
                continue
            state = look(at)
            verbs = [verb for verb, left in (("play", "hands_left"), ("discard", "discards_left")) if hud.get(left, state[left]) < state[left]]
            faces = screen.faces(False)
            shown = Counter(face[0] for face in faces)
            gone = []
            for i, face in enumerate(hand_faces(state)):
                if shown[face[0]]:
                    shown[face[0]] -= 1
                else:
                    gone.append(i)
            if not verbs:
                continue
            legal = set(at.legal_codes_of(verbs))
            # A Play that ended the round leaves no hand on the screen to tell its cards by: the score does, and nothing
            # came after it (youtube.com/watch?v=i02Znoxt8rA, frame 16592).
            last = not faces and "chips" in hud
            if last:
                tries = sorted(code for code in legal if code.startswith("play "))
            elif 0 < len(gone) <= MAX_GONE:
                tries = [f"{verb} {sum(1 << i for at_, i in enumerate(gone) if mask >> at_ & 1)}"
                         for mask in range(1, 1 << len(gone)) for verb in verbs]
            else:
                continue
            for code in tries:
                if code in legal:
                    after = at.clone()
                    after.step(code)
                    result = look(after)
                    if agreement(result, hud) == len(hud) and holds(result, screen) and hand_shown(result, screen):
                        return [*codes, code]
                    if not last:
                        ahead.append((after, [*codes, code]))
        paths = ahead
    return []


def _moves(verb: str, have: list[Any], want: list[Any]) -> list[str]:
    """The moves that put the cards `have` in the order `want`, which lists the same cards."""
    have, codes = list(have), []
    for to, card in enumerate(want):
        at = have.index(card, to)
        if at != to:
            have.insert(to, have.pop(at))
            codes.append(f"{verb} {at} {to}")
    return codes


def joker_moves(state: dict[str, Any], bar: list[str]) -> list[str]:
    """The moves that put the jokers of a game's state, which are the ones on `bar`, in the bar's order; none while the bar does not tell them all."""
    if any(c["facing"] == "back" or c["key"] in UNNAMED for c in state["jokers"]) or "?" in bar:
        return []
    return _moves("move_joker", [c["key"] for c in state["jokers"]], bar)


def aimed(legal: list[str]) -> bool:
    """Whether any of the actions applies to cards of the hand."""
    return any(code.split()[-1] != "0" for code in legal if verb(code) in ("play", "discard", "use", "pick", "buy_use"))


# How many hand cards the screen may not tell (`hand_moves`): each order of them is followed.
MAX_UNREAD = 3


def hand_moves(game: antezero_sim.Game, faces: list[tuple[Any, ...]]) -> list[list[str]]:
    """The moves that put the game's hand in the order of `faces`, the hand cards on screen from the left: one list for each order they allow.

    A face is the card ("S_A"; None for a Stone Card, "?" for one not read), then its
    enhancement, edition and seal as the game's state has them. Cards of one rank and suit are
    told apart by those three, as far as they were read right. The cards not read, those face
    down among them, are the hand's others, in any order (`MAX_UNREAD` of them at most). Which
    cards lie face down is not compared: The Wheel turns another card over in the simulator than
    in a video at times (youtube.com/watch?v=IvdbSVW3hDI, frame 86072), and it changes no score.
    None if the faces read are not cards of the game's hand.
    """
    state = game.seen()
    hand, mine = state["hand"], hand_faces(state)
    if len(faces) != len(hand):
        return []
    unread = [at for at, face in enumerate(faces) if face[0] == "?"]
    if len(unread) > MAX_UNREAD or Counter(face[0] for face in faces if face[0] != "?") - Counter(face[0] for face in mine):
        return []
    pairs = sorted((-sum(a == b for a, b in zip(face, card)), at, own)
                   for at, face in enumerate(faces) for own, card in enumerate(mine) if face[0] == card[0])
    order: dict[int, int] = {}
    for _, at, own in pairs:
        if at not in order and own not in order.values():
            order[at] = own
    left = [own for own in range(len(hand)) if own not in order.values()]
    orders, seen = [], set()
    for owns in permutations(left):
        order.update(zip(unread, owns))
        shown = tuple(mine[order[at]] for at in range(len(hand)))
        if shown not in seen:
            seen.add(shown)
            orders.append(_moves("move_hand", list(range(len(hand))), [order[at] for at in range(len(hand))]))
    return orders


# A pack that deals no hand shows fewer cards than this where the hand would be: the detector finds
# one or two in the pack's own cards and their descriptions.
DEALT = 3


# The hand detector takes a face card for another of its suit at times: the King of Hearts for the Queen
# (youtube.com/watch?v=0WTg0SvyPhI, frame 31618), the Queen of Clubs for the Jack (z-5FwSX3KkM, frame 59672).
FACES = {"J": "F", "Q": "F", "K": "F"}


def _alike(card: Any) -> Any:
    """A card ("S_Q") with the face cards of its suit under one name (`FACES`)."""
    return f"{card[:-1]}{FACES.get(card[-1], card[-1])}" if isinstance(card, str) else card


def hand_shown(state: dict[str, Any], screen: Screen, alike: bool = False) -> bool:
    """Whether the hand cards read on the screen are of the hand of a game's state.

    Every card read must be in the hand; with `alike`, a face card as any face card of its suit
    (`FACES`). The screen can show fewer (a hand is dealt card by card, and a card face down is
    not read) but not none, and a pack that deals no hand shows no hand (`DEALT`).
    """
    in_pack = state["pack_cards"] is not None
    if not state["hand"] and not in_pack:
        return True
    name = _alike if alike else (lambda card: card)
    seen = screen.faces(in_pack)
    read = Counter(name(face[0]) for face in seen if face[0] != "?")
    if not state["hand"]:
        return sum(read.values()) < DEALT
    return bool(seen) and not read - Counter(name(face[0]) for face in hand_faces(state))


def results(game: antezero_sim.Game, buttons: tuple[str, ...], read: Callable[[antezero_sim.Game, list[str]], str | None],
            before: Screen, screen: Screen, following: tuple[str, ...], search: bool = True, cards: bool = True) -> Iterator[Fit]:
    """Every way a click of one of `buttons` in `game` leads to `screen`, the likeliest first.

    `before` is the screen before the click, `read(game, legal)` the classifiers' read of the
    click among the buttons' legal actions (None if they read nothing), `screen` the screen
    before the next click and `following` the buttons that click may be of.

    A way is: the hand dragged into an order on `before` (`hand_moves`), one of the legal actions or nothing
    (the click did nothing), the clicks missed after it (`missed_clicks` and `missed_hands`, if no
    way fits without any and `search`), the missed clicks without which the next click's button is not legal (`reaching`), the
    jokers dragged into the order on `screen`. It fits if `screen` shows its game: every HUD
    number read (`agreement`) and, with `cards`, the cards held (`holds`) and the hand
    (`hand_shown`); where no way fits so, a face card read in the hand as any face card of its
    suit (`FACES`). Without `cards`, the screen's cards are taken for misread and no missed
    click is looked for.

    The read comes first, then the actions by how near the read they are, then nothing; and
    the ways whose next click needs no missed click come before the others. They are found as
    they are asked for: a caller that wants the first few does not pay for the rest.
    """
    hud = screen.hud
    legal = [code for button in buttons for code in candidates(game, button)]
    if len(hud) < MIN_AGREEMENT or not legal:
        return
    starts = []
    for dragged in (hand_moves(game, before.faces(game.seen()["pack_cards"] is not None)) if aimed(legal) else []) or [[]]:
        start, moved = game, legal
        if dragged:
            start = game.clone()
            for code in dragged:
                start.step(code)
            # Cerulean Bell forces one card into every play: which plays are legal goes by where the cards lie.
            moved = [code for button in buttons for code in candidates(start, button)]
        starts.append((dragged, start, moved, moved[0] if len(moved) == 1 else read(start, moved)))

    def fitting(search: bool, alike: bool = False) -> Iterator[Fit]:
        bridged = []
        for dragged, start, legal, guess in starts:
            options = sorted(legal, key=lambda code: distance(guess, code) if guess else 0)
            for option in [*(options[:SEARCHED] if search else options), None]:
                after = start.clone()
                if option is not None:
                    after.step(option)
                # Told before the game's state is read, for speed: only a Cash Out changes the score without a click seen.
                if "chips" in hud and after.phase != "round_eval" and not _reads(hud["chips"], after.chips):
                    # Unless more hands were played than this one (`missed_hands`): the HUD then has fewer left.
                    if not (search and hud.get("hands_left", math.inf) < after.seen()["hands_left"]):
                        continue
                missed = missed_clicks(after, hud.get("dollars"), screen) if search else []
                for code in missed:
                    after.step(code)
                if search:
                    hands = missed_hands(after, screen)
                    for code in hands:
                        after.step(code)
                    missed += hands
                for end, bridge in reaching(after, following):
                    state = look(end)
                    if agreement(state, hud) < len(hud) or cards and (not holds(state, screen) or not hand_shown(state, screen, alike)):
                        continue
                    moves = joker_moves(state, screen.held()["jokers"]) if cards else []
                    if moves:
                        end = end.clone()
                        for code in moves:
                            end.step(code)
                    outcome = "forced" if len(legal) == 1 else "read" if option == guess else "repaired"
                    steps = [*((code, "moved") for code in dragged), *((code, outcome) for code in (option,) if code is not None),
                             *((code, "inferred") for code in missed), *((code, "bridged") for code in bridge),
                             *((code, "moved") for code in moves)]
                    fit = Fit(end, tuple(steps), option is None)
                    if bridge:
                        bridged.append(fit)
                    else:
                        yield fit
        yield from bridged

    # Missed clicks are looked for only where no result is on the screen without them.
    found = False
    for fit in fitting(False):
        found = True
        yield fit
    for fit in fitting(True) if not found and search and cards else []:
        found = True
        yield fit
    if not found and cards:
        yield from fitting(False, alike=True)
