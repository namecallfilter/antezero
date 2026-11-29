"""Stage 2 with the simulator in the loop (prototype): the clicks `main.py` found in a video,
as a `.bal` recording.

    python -m antezero_bridge.video <video> <actions json> --seed S --deck b_magic --stake 8 \
        --rules steamodded --out run.bal [--device cuda]

The simulator holds the game. A click whose button has one legal action needs no classifier.
For the others the hand detector says which cards are raised and the item detector which
slot the button sits at. The screen before the next click then says what the click did
(`reconcile.results`): the simulator's game after it must be the one on that screen in every
HUD number, joker, consumable and hand card read. Where several results are, the walk follows
each until a later screen leaves one. It stops at the first click no result of which is on the
next screen, and the recording is what came before it. The last click has no screen after it
and is not recorded.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass, field
import json
from pathlib import Path
import re
import time
from typing import Any

import antezero_sim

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
    # The other recordings that every screen fits as well, and the first line this one differs
    # from any of them in: from there it rests on the classifiers' reads.
    rivals: int = 0
    doubt: int | None = None
    # The most games followed at once (`BEAM` at most).
    widest: int = 1
    # Why the walk stopped before the video's last click, if it did.
    stopped: str | None = None
    seconds: Counter = field(default_factory=Counter)
    # HUD numbers read on the screens of the recorded clicks; each is the simulator's.
    hud_reads: int = 0


RANKS = {"10": "T", "Jack": "J", "Queen": "Q", "King": "K", "Ace": "A"}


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

    def shelf(self, name: str) -> list[Any]:
        """The items the detector sees on one shelf, from the left."""
        if name not in self._shelves:
            start = time.perf_counter()
            found = recognize_shop(self.frame, shelves=[name], device=self.device)
            self._shelves[name] = sorted(getattr(found, SHELF_ITEMS[name]), key=lambda item: item.box[0])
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

    def held(self) -> dict[str, list[str]]:
        return {"jokers": [item.key for item in self.shelf("joker_bar")],
                "consumables": [item.key for item in self.shelf("consumeables")]}

    def shop(self) -> list[str]:
        return [item.key for item in self.shelf("shop") if item.key.startswith(("j_", "c_")) and item.key != "c_base"]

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


class Screens:
    """What the classifiers read on the frames just before the clicks of a video."""

    def __init__(self, video: Path, clicks: list[Any], walk: Walk, device: str) -> None:
        self.video, self.walk, self.device = video, walk, device
        self.again: dict[int, Screen] = {}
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

    def read(self, game: antezero_sim.Game, click: Any, legal: list[str]) -> str | None:
        return self.at(click).read(game, click, legal)


# How many games the walk follows at once, the likeliest first.
BEAM = 16


def follow(game: antezero_sim.Game, clicks: list[Any], screens: Any, walk: Walk) -> None:
    """Plays in `game` what the clicks did and records it in `walk`, up to the first click that no result fits.

    `screens.at(click)` is the `reconcile.Screen` just before a click, `screens.earlier(click)`
    one a little before that, and `screens.read` the classifiers' read of a click.
    """
    if not clicks:
        return
    hud = screens.at(clicks[0]).hud
    if not reconcile.shows(game, hud):
        walk.stopped = f"frame {clicks[0].frame_id}: the first screen is not a new run of this deck and stake (HUD {hud})"
        return
    walk.hud_reads += len(hud)
    # Each game followed, with what was played in it: (code or None for a click that did nothing, how it is known, the click's frame).
    paths: list[tuple[tuple[tuple[str | None, str, int], ...], antezero_sim.Game]] = [((), game)]

    def results(games: list[Any], click: Any, following: Any, screen: Any, absent: tuple[str, ...] = ()) -> dict[str, Any]:
        """The games after a click in each of `games`, by a screen before the next click, which shows the click's result.

        Without those in which a button of `absent` is legal, or was clicked unseen.
        """
        ahead = {}
        for played, at in games:
            fits = reconcile.results(at, BUTTONS[click.action_type], lambda base, legal: screens.read(base, click, legal),
                                     screens.at(click), screen, BUTTONS[following.action_type])
            for fit in fits:
                if (absent and reconcile.clickable(fit.game, absent)) or any(reconcile.verb(code) in absent for code, _ in fit.steps):
                    continue
                steps = [(code, outcome, click.frame_id) for code, outcome in fit.steps]
                steps += [(None, "rejected", click.frame_id)] * fit.rejected
                ahead.setdefault(fit.game.state_json(), ((*played, *steps), fit.game))
                if len(ahead) == BEAM:
                    return ahead
        return ahead

    at, before = 0, None
    while at + 1 < len(clicks):
        click, following = clicks[at], clicks[at + 1]
        ahead = results(paths, click, following, screens.at(following))
        if not ahead:
            ahead = results(paths, click, following, screens.earlier(following))
            if ahead:
                walk.notes.append(f"frame {following.frame_id}: the screen {EARLIER} frames earlier shows the result, the one at the click none")
        if not ahead and at + 2 < len(clicks):
            # The detector takes a button that is greyed out for one pressed: such a click is legal after no result.
            ahead = results(paths, click, clicks[at + 2], screens.at(clicks[at + 2]), BUTTONS[following.action_type])
            if ahead:
                walk.notes.append(f"frame {following.frame_id}: no click: {following.action_type.value} is not legal there")
                at, following = at + 1, clicks[at + 2]
        if not ahead and before is not None:
            # Or a button beside the one just clicked, a frame or two later: then the screen before this click is too
            # early to show what the click before it did, and the screen after it shows that.
            ahead = results(*before, following, screens.at(following))
            if ahead:
                walk.notes.append(f"frame {click.frame_id}: no click: no result of {click.action_type.value} is on the next screen, "
                                  f"which shows the click before it")
        if not ahead:
            screen = screens.at(following)
            walk.stopped = (f"frame {click.frame_id}: {click.action_type.value}: no result of it is on the next screen "
                            f"(HUD {screen.hud}, cards {screen.held()})")
            break
        before, paths = (paths, click), list(ahead.values())
        walk.widest = max(walk.widest, len(paths))
        walk.hud_reads += len(screens.at(following).hud)
        at += 1
    else:
        walk.notes.append(f"frame {clicks[-1].frame_id}: {clicks[-1].action_type.value} is the last click: "
                          "no screen after it shows what it did, and it is not recorded")

    recordings = [[code for code, _, _ in played if code is not None] for played, _ in paths]
    walk.codes = recordings[0]
    walk.rivals = len(recordings) - 1
    if walk.rivals:
        walk.doubt = min(next((at for at, (mine, its) in enumerate(zip(recordings[0], other)) if mine != its), len(other))
                         for other in recordings[1:])
    for code, outcome, frame in paths[0][0]:
        walk.outcomes[outcome] += 1
        if code is None:
            walk.notes.append(f"frame {frame}: the click did nothing")
        elif outcome in ("bridged", "inferred", "repaired"):
            walk.notes.append(f"frame {frame}: {outcome}: {code}")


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
    comments = {} if walk.doubt is None else {walk.doubt: f"unconfirmed from here: {walk.rivals} other recordings fit every screen"}
    text = bal.script(args.seed, args.deck, args.stake, walk.codes, steamodded=steamodded, comments=comments)
    bal.check(text)
    if walk.stopped:
        text += f"# stopped at {walk.stopped}\n"
    args.out.write_text(text)
    print(f"{len(walk.codes)} actions -> {args.out} in {time.perf_counter() - start:.1f} s")
    print(f"stopped at {walk.stopped}" if walk.stopped else "walked to the video's last click, which is not recorded")
    print("clicks:", dict(walk.outcomes), "| other recordings that fit every screen:", walk.rivals,
          "" if walk.doubt is None else f"(from line {walk.doubt + 2})", "| most games followed at once:", walk.widest)
    print(f"HUD numbers read on the screens of the recorded clicks, each the simulator's: {walk.hud_reads}")
    print("seconds:", {name: round(value, 1) for name, value in walk.seconds.items()})
    for note in walk.notes:
        print(" ", note)


if __name__ == "__main__":
    main()
