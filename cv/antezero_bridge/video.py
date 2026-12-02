"""Stage 2 with the simulator in the loop (prototype): the clicks `main.py` found in a video,
as a `.bal` recording.

    python -m antezero_bridge.video <video> <actions json> --seed S --deck b_magic --stake 8 \
        --rules steamodded --out run.bal [--device cuda]

The simulator holds the game. A click whose button has one legal action needs no classifier.
For the others the hand detector says which cards are raised and the item detector which
slot the button sits at. The screen before the next click then says what the click did
(`reconcile.results`): the simulator's game after it must be the one on that screen in every
HUD number, joker, consumable and hand card read. Where several results are, the walk takes
the likeliest, and comes back for another when a later click has no result on any screen. It
stops at a click for which that does not help, and the recording is what came before it. The
last click has no screen after it and is not recorded.
"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field
import json
from pathlib import Path
import re
import time
from typing import Any

import antezero_sim
import numpy as np

from antezero_bridge import bal, reconcile
from classifiers.common.video_utils import extract_video_frames
from classifiers.inference import batch_recognize_hud, recognize_hand_cards, recognize_shop
from game.balatro_models import ActionType as A
from post_processing import filter_premature_next_rounds, plan_action_pipeline, remove_duplicates

BUTTONS = {
    A.SELECT_BLIND: ("select",), A.SKIP_BLIND: ("skip",), A.REROLL_BOSS: ("reroll_boss",),
    A.PLAY_HAND: ("play",), A.DISCARD: ("discard",), A.CASH_OUT: ("cash_out",),
    A.NEXT_ROUND: ("end_shop",), A.REROLL_SHOP: ("reroll",), A.BUY_CARD: ("buy",),
    A.BUY_AND_USE: ("buy_use",), A.REDEEM_VOUCHER: ("redeem",), A.OPEN_PACK: ("open",),
    A.USE_IN_PACK: ("pick",), A.SKIP_PACK: ("skip_pack",), A.USE_CONSUMABLE: ("use",),
    A.SELL_CARD: ("sell_joker", "sell_consumable"), A.SORT_RANK: ("sort",), A.SORT_SUIT: ("sort",),
}
# The detector's shelf each button's slot is in, and the attribute a shelf's items come back in.
SHELVES = {"buy": "shop", "buy_use": "shop", "redeem": "voucher", "open": "booster", "pick": "pack",
           "sell_joker": "joker_bar", "sell_consumable": "consumeables", "use": "consumeables"}
SHELF_ITEMS = {"shop": "shop_items", "voucher": "vouchers", "booster": "boosters", "pack": "pack_items",
               "joker_bar": "joker_bar", "consumeables": "consumeables"}
# The OCR's field of each HUD number.
OCR_FIELDS = {"dollars": "hud_money", "chips": "hud_round_score", "hands_left": "hud_hands",
              "discards_left": "hud_discards", "ante": "hud_ante", "round": "hud_round"}


@dataclass
class Walk:
    codes: list[str] = field(default_factory=list)
    # How each recorded action is known (`reconcile.Fit.steps`), and "rejected" for the clicks that did nothing.
    outcomes: Counter = field(default_factory=Counter)
    notes: list[str] = field(default_factory=list)
    # The lines whose click has another result on the next screen as well: they rest on the
    # classifiers' read, and on no later screen having ruled them out.
    unconfirmed: list[int] = field(default_factory=list)
    # Why the walk stopped before the video's last click, if it did.
    stopped: str | None = None
    seconds: Counter = field(default_factory=Counter)
    # HUD numbers read on the screens of the recorded clicks; each is the simulator's.
    hud_reads: int = 0


RANKS = {"10": "T", "Jack": "J", "Queen": "Q", "King": "K", "Ace": "A"}
# The item detector's boxes are 0.6 of a card wide. A card whose next lies nearer than this share of its box shows
# less than half of itself (a bar of twelve jokers). The detector read two of twelve such jokers wrong, and found
# eleven of thirteen.
COVERED = 0.8
# A consumable's box is 0.3 to 0.4 times as wide as high (7,292 of them in 30 videos). The detector takes empty
# background there for a card at times, in a box near square (QVTRCMRfH2U frame 33282: a Red Card 232 x 270).
CARD_SHAPE = 0.6


def _named(read: str, prefix: str = "") -> str | None:
    """A classifier's name of an enhancement, edition or seal as the simulator's state has it."""
    return None if read == "None" else prefix + read.lower() if prefix or read in ("Foil", "Holo", "Polychrome") else read


def hud_numbers(hud: Any) -> dict[str, Any]:
    """The HUD numbers the OCR read on a frame, by their names in the simulator's state.

    The game writes a number's digits in threes between commas ("15,875"), or as a mantissa and
    an exponent: one read otherwise ("15,87", "1587") has lost a digit, and is not read.
    """
    values = {}
    for name, at in OCR_FIELDS.items():
        value, text = hud.values.get(at), hud.results[at].text if at in hud.results else ""
        if value is not None and re.fullmatch(r"\D*(\d{1,3}(,\d{3})*|[\d.]+e\d+)\D*", text):
            values[name] = value
    return values


def _slot(box: list[int] | None, items: list[Any], side: bool) -> int | None:
    """The item a button belongs to: buy and use buttons hang under their card, sell buttons at its right."""
    if box is None or not items:
        return None
    bx, by = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2

    def far(item: Any) -> float:
        x1, y1, x2, y2 = item.box
        ax = x2 + 1.2 * (x2 - x1) if side else (x1 + x2) / 2
        return abs(bx - ax) + 0.25 * abs(by - (y1 + y2) / 2) + (1000 if side and bx < x1 else 0)

    return min(range(len(items)), key=lambda i: far(items[i]))


class Screen:
    """What the classifiers read on one frame of a video (`reconcile.Screen`). Each detector looks at a part of it once."""

    def __init__(self, frame: tuple[Any, int, float], hud: dict[str, Any], walk: Walk, device: str) -> None:
        self.frame, self.hud, self.walk, self.device = frame, hud, walk, device
        self._shelves: dict[str, list[Any]] = {}
        self._hands: dict[str, list[Any]] = {}

    def with_hud(self, hud: dict[str, Any]) -> "Screen":
        """This screen with its HUD numbers read otherwise; the detectors' reads are this screen's."""
        screen = Screen(self.frame, hud, self.walk, self.device)
        screen._shelves, screen._hands = self._shelves, self._hands
        return screen

    def shelf(self, name: str) -> list[Any]:
        """The items the detector sees on one shelf, from the left, without those it takes for no card ("unknown") and,
        among the consumables, those in a box of no card's shape (`CARD_SHAPE`)."""
        if name not in self._shelves:
            start = time.perf_counter()
            found = recognize_shop(self.frame, shelves=[name], device=self.device)
            items = [item for item in getattr(found, SHELF_ITEMS[name]) if item.key != "unknown" and not (
                name == "consumeables" and item.box[2] - item.box[0] > CARD_SHAPE * (item.box[3] - item.box[1]))]
            self._shelves[name] = sorted(items, key=lambda item: item.box[0])
            self.walk.seconds["item detector"] += time.perf_counter() - start
        return self._shelves[name]

    def hand(self, in_pack: bool) -> list[Any]:
        """The hand cards the detector sees, from the left."""
        roi = "pack_hand" if in_pack else "card_hand"
        if roi not in self._hands:
            start = time.perf_counter()
            cards = recognize_hand_cards(self.frame, device=self.device, roi_key=roi).cards
            self._hands[roi] = sorted(cards, key=lambda c: c.box[0])
            self.walk.seconds["hand detector"] += time.perf_counter() - start
        return self._hands[roi]

    def faces(self, in_pack: bool) -> list[tuple[Any, ...]]:
        """The hand cards on the screen, from the left (`reconcile.hand_moves`)."""
        return [(None if "Stone" in (c.rank, c.enhancement) else "?" if c.face_down or "None" in (c.rank, c.suit)
                 else f"{c.suit[0]}_{RANKS.get(c.rank, c.rank)}",
                 _named(c.enhancement, "m_") or "c_base", _named(c.edition), _named(c.seal)) for c in self.hand(in_pack)]

    def keys(self, name: str) -> list[str]:
        """The cards on one shelf, from the left; each "?" if one of them is mostly under the next (`COVERED`)."""
        items = self.shelf(name)
        if any(after.box[0] - item.box[0] < COVERED * (item.box[2] - item.box[0]) for item, after in zip(items, items[1:])):
            return ["?"] * len(items)
        return [reconcile.ALIKE.get(item.key, item.key) for item in items]

    def held(self) -> dict[str, list[str]]:
        return {"jokers": self.keys("joker_bar"), "consumables": self.keys("consumeables")}

    def shop(self) -> list[str]:
        return [key for key in self.keys("shop") if key.startswith(("j_", "c_")) and key != "c_base"]

    def pack(self) -> list[str]:
        return [key for key in self.keys("pack") if key.startswith(("j_", "c_")) and key != "c_base"]

    def read(self, game: antezero_sim.Game, action: Any, legal: list[str]) -> str | None:
        """The classifiers' read of a click that has several legal actions; None if they do not see what it applied to."""
        state = game.seen()
        in_pack = state["pack_cards"] is not None
        mask, raised = 0, None
        if reconcile.aimed(legal):
            cards = self.hand(in_pack)
            if len(cards) == len(state["hand"]):
                raised = sum(1 << i for i, card in enumerate(cards) if card.selected)
            mask = raised or 0
        button = reconcile.verb(legal[0])
        if button in ("play", "discard"):
            return None if raised is None else f"{button} {mask}"
        if button == "sort":
            return "sort 0" if action.action_type == A.SORT_RANK else "sort 1"

        best: tuple[float, str] | None = None
        for name in sorted({reconcile.verb(code) for code in legal}):
            items = self.shelf(SHELVES[name])
            side = name in ("sell_joker", "sell_consumable", "use")
            slot = _slot(action.button_box, items, side)
            if slot is None:
                continue
            x1, _, x2, _ = items[slot].box
            gap = abs((action.button_box[0] + action.button_box[2]) / 2 - (x2 + 1.2 * (x2 - x1) if side else (x1 + x2) / 2))
            code = f"{name} {slot}" + (f" {mask}" if name in ("use", "pick", "buy_use") else "")
            if best is None or gap < best[0]:
                best = (gap, code)
        return best[1] if best else None


# How many frames before a click the walk looks again if the frame at the click shows no result of
# the click before: a joker that is being dragged hides the one beside it.
EARLIER = 30
# The frames after a pick from a pack where the walk looks at the hand: the pack closes a second or two later and takes
# the hand along, so the screen before the next click shows none. A card used on the hand showed its change 60 frames
# after the click on l8LgWa6I-PA (frame 22900, the hand gone at 100) and 170 after it on 0XjTIumE07A (frame 122060).
AFTER = range(30, 270, 30)
# The HUD OCR reads a number otherwise when the frame lies a few pixels off: "28,565" as "256" where it is, and as
# itself 3 pixels lower (youtube.com/watch?v=lREwKHzOfCk, frame 82490). On 60 frames of that video every offset up to
# 3 pixels read the numbers of 57 to 60 right, none offset at all 58: a misread is a frame's, not the video's. (dy, dx).
SHIFTS = ((3, 0), (-3, 0), (0, 3), (0, -3))


def moved_huds(frame: tuple[Any, int, float], device: str) -> list[dict[str, Any]]:
    """The HUD numbers of a frame read again with the frame moved by each of `SHIFTS`."""
    image, index, seconds = frame
    shots = [(np.roll(image, shift, axis=(0, 1)), index, seconds) for shift in SHIFTS]
    return [hud_numbers(out) for out in batch_recognize_hud(shots, fields=tuple(OCR_FIELDS.values()), device=device)]


class Screens:
    """What the classifiers read on the frames just before the clicks of a video."""

    def __init__(self, video: Path, clicks: list[Any], walk: Walk, device: str) -> None:
        self.video, self.walk, self.device = video, walk, device
        self.again: dict[int, Screen] = {}
        self.later: dict[int, list[Screen]] = {}
        self.shifted: dict[int, list[Screen]] = {}
        start = time.perf_counter()
        images = extract_video_frames(video, [click.target_frame for click in clicks])
        walk.seconds["frame extraction"] = time.perf_counter() - start
        start = time.perf_counter()
        frames = {click.target_frame: (images[click.target_frame], click.target_frame, 0.0) for click in clicks}
        huds = batch_recognize_hud(list(frames.values()), fields=tuple(OCR_FIELDS.values()), device=device)
        self.screens = {out.frame_index: Screen(frames[out.frame_index], hud_numbers(out), walk, device) for out in huds}
        walk.seconds["HUD OCR"] = time.perf_counter() - start

    def at(self, click: Any) -> Screen:
        return self.screens[click.target_frame]

    def earlier(self, click: Any) -> Screen:
        """The screen `EARLIER` frames before the one of `at`."""
        frame = max(0, click.target_frame - EARLIER)
        if frame not in self.again:
            shot = (extract_video_frames(self.video, [frame])[frame], frame, 0.0)
            hud = batch_recognize_hud([shot], fields=tuple(OCR_FIELDS.values()), device=self.device)[0]
            self.again[frame] = Screen(shot, hud_numbers(hud), self.walk, self.device)
        return self.again[frame]

    def after(self, click: Any) -> list[Screen]:
        """The screens `AFTER` frames after a click, their HUD not read."""
        if click.frame_id not in self.later:
            images = extract_video_frames(self.video, [click.frame_id + d for d in AFTER])
            self.later[click.frame_id] = [Screen((image, frame, 0.0), {}, self.walk, self.device) for frame, image in images.items()]
        return self.later[click.frame_id]

    def moved(self, click: Any) -> list[Screen]:
        """The screen of `at`, its HUD read again in the frame moved a little (`moved_huds`), as far as that reads otherwise."""
        if click.target_frame not in self.shifted:
            screen = self.at(click)
            start = time.perf_counter()
            huds = [screen.hud]
            for hud in moved_huds(screen.frame, self.device):
                if hud not in huds:
                    huds.append(hud)
            self.walk.seconds["HUD OCR"] += time.perf_counter() - start
            self.shifted[click.target_frame] = [screen.with_hud(hud) for hud in huds[1:]]
        return self.shifted[click.target_frame]

    def read(self, game: antezero_sim.Game, click: Any, legal: list[str]) -> str | None:
        return self.at(click).read(game, click, legal)


# How many clicks the walk may replay in all when it goes back to try another result of an earlier click.
RETRIES = 20_000


@dataclass
class _Point:
    """A point of the walk: the game before the click at `at`, how the walk came there from the point before, and the ways on not yet tried."""

    at: int
    game: antezero_sim.Game
    # What was played: (code or None for a click that did nothing, how it is known, the click's frame).
    steps: tuple[tuple[str | None, str, int], ...]
    notes: tuple[str, ...]
    # The screen that showed the result of the click before.
    screen: Any
    ways: Iterator["_Point"]


def follow(game: antezero_sim.Game, clicks: list[Any], screens: Any, walk: Walk) -> None:
    """Plays in `game` what the clicks did and records it in `walk`, up to the first click that no result fits.

    `screens.at(click)` is the `reconcile.Screen` just before a click, `screens.earlier(click)`
    one a little before that, `screens.after(click)` those right after it, and `screens.read` the
    classifiers' read of a click.

    The walk takes the likeliest result of every click. A wrong one can fit its own screen and
    show only later (which card of a pack was picked, when that card is dealt): at a click with
    no result, the walk goes back click by click, takes another result there and follows it; the
    first that leads past the click without a result is how the walk goes on.
    """
    if not clicks:
        return
    hud = screens.at(clicks[0]).hud
    if not reconcile.shows(game, hud):
        walk.stopped = f"frame {clicks[0].frame_id}: the first screen is not a new run of this deck and stake (HUD {hud})"
        return
    walk.hud_reads += len(hud)

    def own(game: antezero_sim.Game, steps: tuple[tuple[str, str], ...]) -> antezero_sim.Game:
        """`game` after the steps of a click that come before the clicks bridged in for the next click's button."""
        game = game.clone()
        for code, outcome in steps:
            if outcome == "bridged":
                break
            game.step(code)
        return game

    def used(game: antezero_sim.Game, click: Any, fits: list[reconcile.Fit]) -> list[reconcile.Fit]:
        """`fits` of a pick from a pack without those whose hand the screens right after the click (`AFTER`) show
        otherwise, if they show the hand of one of them. A wrong pick fits the next screen when the pack closes before
        it and takes the hand along (l8LgWa6I-PA frame 22900, 0XjTIumE07A frame 122060; a6QskpKm20E frame 96226: The
        Wheel of Fortune, not The Magician on two cards)."""
        shown = []
        for fit in fits:
            start, hand = game.clone(), None
            for code, outcome in fit.steps:
                if outcome != "moved":
                    if outcome in ("forced", "read", "repaired"):
                        hand = reconcile.used_hand(start, code)
                    break
                start.step(code)
            if hand is None:
                hand = reconcile.hand_faces(start.seen())
            shown.append(reconcile.used_shown(hand, screens.after(click), start.seen()["pack_cards"] is not None) if hand else None)
        if not any(shown):
            return fits
        return [fit for fit, seen in zip(fits, shown) if seen is not False]

    def results(game: antezero_sim.Game, at: int, target: int, screen: Any, absent: tuple[str, ...] = (),
                search: bool = True, cards: bool = True) -> Iterator[tuple[antezero_sim.Game, Any]]:
        """The games after the click at `at`, by a screen before the click at `target`, which shows the click's result.

        Without those in which a button of `absent` is legal, right after the click or at the
        end, or was clicked unseen: a Skip Pack taken for none must not be passed by a pick.
        """
        click = clicks[at]
        fits = reconcile.results(game, BUTTONS[click.action_type], lambda base, legal: screens.read(base, click, legal),
                                 screens.at(click), screen, BUTTONS[clicks[target].action_type], search, cards)
        if click.action_type == A.USE_IN_PACK:
            fits = used(game, click, list(fits))
        for fit in fits:
            unseen = [code for code, outcome in fit.steps if outcome in ("inferred", "bridged")]
            if absent and (reconcile.clickable(fit.game, absent) or reconcile.clickable(own(game, fit.steps), absent)
                           or any(reconcile.verb(code) in absent for code in unseen)):
                continue
            steps = tuple((code, outcome, click.frame_id) for code, outcome in fit.steps)
            yield fit.game, steps + ((None, "rejected", click.frame_id),) * fit.rejected

    def ways(game: antezero_sim.Game, at: int) -> Iterator[_Point]:
        """The ways on from the click at `at`, the likeliest first, without the games the walk has been in before that click already.

        Its results on the screen before the next click; if there are none, those on the screen a
        little earlier, and those on the first screen with its HUD read again moved a little
        (`moved_huds`); and before a click in a pack, those its HUD numbers show (the detectors
        misread a pack's screen at times: a joker twice, a rank; the click in the pack is checked
        on the screen after it). Then those on the screen before the click after the next, for a next click
        that is none. The detector takes a button that is greyed out for one pressed: after a
        click without a result, the next is none if its button is not legal, and so are the
        clicks of that button right after it; as they did nothing, no click was missed among
        them (`reconcile.results`' search, which is costly so far from the click). And it takes the
        button beside the one just clicked, a frame or two later: the screen before that click
        is too early to show the result of the one before it, which it shows as none.
        """
        following, found = clicks[at + 1], False

        def points(target: int, screen: Any, *notes: str, absent: tuple[str, ...] = (), search: bool = True,
                   cards: bool = True) -> Iterator[_Point]:
            nonlocal found
            for after, steps in results(game, at, target, screen, absent, search, cards):
                found = True
                state = (target, after.state_json())
                if state not in been:
                    been.add(state)
                    yield _Point(target, after, steps, notes, screen, ways(after, target))

        yield from points(at + 1, screens.at(following))
        if not found:
            yield from points(at + 1, screens.earlier(following),
                              f"frame {following.frame_id}: the screen {EARLIER} frames earlier shows the result, the one at the click none")
        for moved in screens.moved(following) if not found else []:
            yield from points(at + 1, moved, f"frame {following.frame_id}: the HUD read again in the frame moved a little shows the result")
            if found:
                break
        if not found and following.action_type in (A.USE_IN_PACK, A.SKIP_PACK):
            yield from points(at + 1, screens.at(following),
                              f"frame {following.frame_id}: the cards on the screen of the pack are misread, its HUD shows the result",
                              search=False, cards=False)
        if at + 2 < len(clicks):
            none = f"frame {following.frame_id}: no click: "
            if found:
                yield from points(at + 2, screens.at(clicks[at + 2]), none + "the next screen shows what the click before it did")
            else:
                after = at + 2
                while after + 1 < len(clicks) and clicks[after].action_type == following.action_type:
                    after += 1
                yield from points(after, screens.at(clicks[after]),
                                  none + f"{following.action_type.value} is not legal there"
                                  + (f", nor at the {after - at - 2} more clicks of it" if after > at + 2 else ""),
                                  absent=BUTTONS[following.action_type], search=after == at + 2)

    def reaches(path: list[_Point], goal: int) -> bool:
        """Walks on from the end of `path`, the likeliest way each time, until past the click at `goal`; False at a click without a result."""
        while path[-1].at <= goal and path[-1].at + 1 < len(clicks):
            onward = next(path[-1].ways, None)
            if onward is None:
                return False
            path.append(onward)
        return True

    been: set[tuple[int, str]] = set()
    path = [_Point(0, game, (), (), None, ways(game, 0))]
    replays = 0
    while not reaches(path, len(clicks)):
        dead = path[-1].at
        for back in range(len(path) - 2, -1, -1):
            for other in path[back].ways:
                branch = [other]
                if reaches(branch, dead):
                    other.notes += (f"frame {clicks[path[back].at].frame_id}: another result of "
                                    f"{clicks[path[back].at].action_type.value} taken: after the first, no result of the click "
                                    f"at frame {clicks[dead].frame_id} was on a screen",)
                    path[back + 1:] = branch
                    break
                replays += len(branch)
                if replays >= RETRIES:
                    break
            if path[-1].at > dead or replays >= RETRIES:
                break
        if path[-1].at == dead:
            screen = screens.at(clicks[dead + 1])
            walk.stopped = (f"frame {clicks[dead].frame_id}: {clicks[dead].action_type.value}: no result of it is on the next screen "
                            f"(HUD {screen.hud}, cards {screen.held()})")
            break
    else:
        walk.notes.append(f"frame {clicks[-1].frame_id}: {clicks[-1].action_type.value} is the last click: "
                          "no screen after it shows what it did, and it is not recorded")

    for before, point in zip(path, path[1:]):
        walk.hud_reads += len(point.screen.hud)
        walk.notes.extend(point.notes)
        states = set()
        for after, _ in results(before.game, before.at, point.at, point.screen):
            states.add(after.state_json())
            if len(states) > 1:
                walk.unconfirmed.append(len(walk.codes))
                break
        for code, outcome, frame in point.steps:
            walk.outcomes[outcome] += 1
            if code is None:
                walk.notes.append(f"frame {frame}: the click did nothing")
                continue
            if outcome in ("bridged", "inferred", "repaired"):
                walk.notes.append(f"frame {frame}: {outcome}: {code}")
            walk.codes.append(code)


def walk_clicks(video: Path, actions: dict[str, Any], seed: str, back: str, stake: int, steamodded: bool,
                device: str = "cpu") -> Walk:
    game = antezero_sim.Game(seed, back, stake)
    game.steamodded = steamodded
    walk = Walk()
    frames = filter_premature_next_rounds(remove_duplicates(actions["frames"]), actions["key"])
    clicks = plan_action_pipeline({"key": actions["key"], "frames": frames})["scheduled_actions"]
    follow(game, clicks, Screens(video, clicks, walk, device), walk)
    return walk


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("video", type=Path)
    parser.add_argument("actions", type=Path, help="the actions JSON of main.py --skip-post-processing")
    parser.add_argument("--seed", required=True)
    parser.add_argument("--deck", required=True, help="the deck's key, e.g. b_magic")
    parser.add_argument("--stake", type=int, required=True, help="1 (white) to 8 (gold)")
    parser.add_argument("--rules", choices=("steamodded", "vanilla"), required=True,
                        help="whether the game in the video ran under Steamodded")
    parser.add_argument("--device", default="cpu", help="the torch device of the classifiers, e.g. cuda")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    start = time.perf_counter()
    steamodded = args.rules == "steamodded"
    walk = walk_clicks(args.video, json.loads(args.actions.read_text()), args.seed, args.deck, args.stake, steamodded,
                       args.device)
    comments = dict.fromkeys(walk.unconfirmed, "unconfirmed: another result fits the next screen as well")
    text = bal.script(args.seed, args.deck, args.stake, walk.codes, steamodded=steamodded, comments=comments)
    bal.check(text)
    if walk.stopped:
        text += f"# stopped at {walk.stopped}\n"
    args.out.write_text(text)
    print(f"{len(walk.codes)} actions -> {args.out} in {time.perf_counter() - start:.1f} s")
    print(f"stopped at {walk.stopped}" if walk.stopped else "walked to the video's last click, which is not recorded")
    print("clicks:", dict(walk.outcomes), "| lines that another result fits as well:", len(walk.unconfirmed))
    print(f"HUD numbers read on the screens of the recorded clicks, each the simulator's: {walk.hud_reads}")
    print("seconds:", {name: round(value, 1) for name, value in walk.seconds.items()})
    for note in walk.notes:
        print(" ", note)


if __name__ == "__main__":
    main()
