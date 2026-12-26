"""Rich replay archive (`.rich`, magic `BALR`): a whole game cohort in one file,
holding what a viewer needs to draw every step without the simulator.

Per step the file holds the action and only what does not follow from it: the
cards revealed (draws, shop, packs), the boss and tags, the scoring trace of
each hand, and the counters the action does not explain. A reader applies the
action as a plain move (`predict`), then the coded differences fix the rest.

One model (`_step`) drives both directions: encoding records the symbols it
would read, decoding reads them.

File
----
Integers are little-endian::

    "BALR" | u8 version = 1 | u8 flags = 0 | u32 header_len | u32 n_games
    header: gzip(JSON {meta, vocab, tables})           (header_len bytes)
    index:  u32 offsets[n_games + 1], relative to the first block
    blocks: one rANS stream per game

A remote reader fetches bytes [0, 14 + header_len + 4 (n_games + 1)) once, then
any game's block with one HTTP Range request. `meta` describes the cohort: game
`i` has number `k = seed_start + i`, its seed is `seed_scheme` with `k` put in
(then with the letter O for every 0 if `seed_letter_o`) and its deck is `decks`
(`DECKS` being `deck_list`). They are null if the seeds follow no such rule.

Coding
------
A block is a rANS stream (`replay_common.Rans`): the u32 big-endian state, then
bytes read whenever the state is below 2^23. Table frequencies sum to 2^15.
It decodes to these elements:

- `sym(ctx)`: a value coded with `tables[ctx]`, or if there is none, with the
  table of the part of `ctx` before its "|". A table is the flat list
  [value, frequency, value, frequency, ...].
- `bits(n)`: an n-bit number, a symbol of 2^n equally frequent ones.
- `int(ctx)`: s = sym(ctx). Below 1000 it is the number. Otherwise the number
  has b = (s - 1000) >> 1 binary digits and is negative if s is odd; the b - 1
  digits after the leading 1 follow, highest first, as bits(12) and at last
  bits(the rest).
- `num(ctx, ref)`: kind = sym(ctx:k), where `ctx:k` has ":k" put before the "|"
  of `ctx`. 0: ref + int(ctx:d). 1: int(ctx:i). 2: int(ctx:h) / 100.
  3: a big-endian f64 as 8 times bits(8).
- `value(ctx, old)`: a = sym(ctx). 0 null, 1 false, 2 true, 3 num("n" + ctx, old
  if that is a number), 4 the key is removed, from 5 on the string vocab[a - 5].
- `dict(ctx, extra)`: changes to a key-value map. Repeat i = sym("K{ctx}|{prev}"),
  `prev` being the key before ("^" at first), until i = 0; the key is
  vocab[i - 1] and its new value is value("V{key}|{extra}", the old value).

Steps
-----
The state is the counters `g`, the `cards` by id (ids count up from 0 as cards
first appear) and the ids in each area of `AREAS`; it starts empty. The first
step is the new run, with the verb "". Each step is, in this order:

1. The verb: v = sym("A|{verb of the last step}") ("^" at first). 0 ends the
   game, otherwise it is VERBS[v - 1].
2. Its arguments. For a verb with a card mask: each slot sym("S{verb}"), then
   the mask of hand positions sym("M{verb}|{hand size}"). For the others:
   slot n is sym("S{verb}{n}").
3. The scoring trace, entries until c = 0 with c = sym("T{verb}|{prev}"). The
   entry's kind and effect are the quotient and remainder of c - 1 by
   len(TRACE_EFFECTS), and `prev` is the last entry's "{kind}.{effect}" ("^" at
   first). Where it happens: HAND_NAMES[sym("Th")] for a hand, nothing for the
   deck, otherwise the position sym("Ti{kind}"). Effects in VALUED have the value
   num("Tv{kind}.{effect}|{sub}", nothing), `sub` being the joker's key (before
   the step), the hand's name or "".
4. The areas, against those that `predict` gives:
   - Each area `a` of ORDERED: if sym("Q{a}|{verb}") is 1 it is as predicted.
     Else if sym("E{a}") is 0, sym("k{a}") for each predicted card tells whether
     it stays, then sym("n{a}|{verb}") cards are inserted one by one, each a
     position sym("p{a}") and a `ref`. Else it is a list of sym("N{a}") refs.
   - Each area `a` of SETS (kept in id order): it starts as predicted without the
     cards already placed in this step. Operations sym("O{a}|{verb}") follow until 0.
     1: add the unplaced cards of the predicted area AREAS[sym("F{a}")]. 2: add
     a ref. 3: remove the sym("X{a}")-th card in id order.
   - A `ref` into area `a`: r = sym("R{a}"). If AREAS has an r-th area, the card
     at sym("I{that area}|{its size}") of that predicted area. SRC_NEW: a new
     card, dict("new", a) from empty. SRC_ID: the card with the id int("ID").
5. `normalize`, which has no symbols.
6. For each area `a` of AREAS, if sym("D{a}|{verb}") is 1: for each of its cards,
   if sym("d{a}") is 1, the card's changes dict("card", a).
7. The changes of the predicted counters, dict("g", verb).
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import pickle
import struct
import subprocess
import tempfile
from array import array
from collections import Counter
from multiprocessing import Pool
from pathlib import Path
from typing import Any, Iterable, Iterator

from .replay_common import DECKS, MASK_VERBS, SLOTS, Rans, RansReader, RansTable, format_action, parse_action
from .replay_pack import MAGIC as REPLAY_MAGIC
from .replay_pack import Replay, ReplayPack, detect_implicit_seq

MAGIC = b"BALR"
VERSION = 1
SCALE_BITS = 15
SCALE = 1 << SCALE_BITS
RANS = Rans(prob_bits=SCALE_BITS, low=1 << 23)
MIN_CTX_COUNT = 64  # specific contexts rarer than this back off to their base

ORDERED = ("hand", "jokers", "consumables", "shop_jokers", "shop_vouchers", "shop_booster", "pack_cards")
SETS = ("deck", "discard")
AREAS = ORDERED + SETS
SRC_NEW = len(AREAS)
SRC_ID = len(AREAS) + 1

# The order of these names is part of the format.
VERBS = ("", "play", "discard", "use", "buy_use", "pick", "move_joker", "move_hand", "sell_joker",
         "sell_cons", "buy", "redeem", "open", "select", "skip", "reroll_boss", "reroll", "end_shop",
         "cash_out", "skip_pack", "sort_rank", "sort_suit", "endless", "dbg_skip_pack")
TRACE_KINDS = ("hand", "played", "held", "joker", "consumable", "deck")
TRACE_EFFECTS = ("chips", "mult", "xmult", "dollars", "balance", "score", "message", "scoring",
                 "retrigger", "debuffed", "level_up", "not_allowed")
VALUED = {"chips", "mult", "xmult", "dollars", "balance", "score"}
HAND_NAMES = ("Flush Five", "Flush House", "Five of a Kind", "Straight Flush", "Four of a Kind",
              "Full House", "Flush", "Straight", "Three of a Kind", "Two Pair", "Pair", "High Card")

# ---------------------------------------------------------------- view

G_KEYS = ("state", "ante", "round", "dollars", "chips", "hands_left", "discards_left", "hand_limit",
          "joker_limit", "consumable_limit", "reroll_cost", "skips", "won", "blind_on_deck", "pack_choices")
ABILITY_SKIP = {"couponed", "hands_played_at_create", "queue_negative_removal", "set", "booster_pos",
                "extra_value", "forced_selection", "played_this_ante", "wheel_flipped", "perma_bonus",
                "eternal", "perishable", "rental", "perish_tally"}


def _card_def(c: dict) -> dict:
    ab = c.get("ability") or {}
    if "card" in c:
        return {"card": c["card"], "key": c["key"], "edition": c.get("edition"), "seal": c.get("seal"),
                "debuff": bool(c.get("debuff")), "facing": c.get("facing"),
                "bonus": c.get("perma_bonus", 0)}
    d = {"key": c["key"], "set": ab.get("set"), "edition": c.get("edition"), "debuff": bool(c.get("debuff")),
         "facing": c.get("facing"), "cost": c.get("cost"), "sell": c.get("sell_cost")}
    for k in ("eternal", "perishable", "rental"):
        if ab.get(k):
            d[k] = True
    if ab.get("perishable"):
        d["perish_tally"] = ab.get("perish_tally")
    for k, v in ab.items():
        if k in ABILITY_SKIP:
            continue
        if isinstance(v, dict):
            for k2, v2 in v.items():
                if v2 is None or isinstance(v2, (int, float, str, bool)):
                    d[f"ab.{k}.{k2}"] = v2
        elif v is None or isinstance(v, (int, float, str, bool)):
            d[f"ab.{k}"] = v
    return d


def normalize(cards: dict, areas: dict) -> None:
    """Cards in the deck and discard show no facing or debuff; a playing card
    entering a visible area faces up unless the residual says otherwise."""
    for a in SETS:
        for i in areas[a]:
            d = cards[i]
            d.pop("facing", None)
            d.pop("debuff", None)
    for a in ORDERED:
        for i in areas[a]:
            d = cards[i]
            if "card" in d and "facing" not in d:
                d["facing"] = "front"
                d["debuff"] = False


class ViewBuilder:
    """Projects sim state dumps to the visible state, numbering cards (local
    ids) in order of first appearance, as the decoder does."""

    def __init__(self) -> None:
        self.local: dict[int, int] = {}

    def view(self, s: dict) -> dict:
        g: dict[str, Any] = {k: s.get(k) for k in G_KEYS}
        b = s.get("blind") or {}
        for k in ("name", "chips", "dollars", "disabled"):
            g["blind." + k] = b.get(k)
        for part in ("blind_choices", "blind_states", "blind_tags"):
            for k, v in sorted((s.get(part) or {}).items()):
                g[f"{part}.{k}"] = v
        for name, h in sorted((s.get("hands") or {}).items()):
            for k in ("level", "chips", "mult", "played"):
                g[f"hands.{name}.{k}"] = h.get(k)
        for i, t in enumerate(s.get("tag_info") or []):
            g[f"tags.{i}"] = t.get("key") if isinstance(t, dict) else t
        for i, v in enumerate(sorted(s.get("used_vouchers") or [])):
            g[f"vouchers.{i}"] = v
        cards: dict[int, dict] = {}
        areas: dict[str, list[int]] = {}
        for a in AREAS:
            ids = []
            for c in s.get(a) or []:
                sid = c["sort_id"]
                if sid not in self.local:
                    self.local[sid] = len(self.local)
                lid = self.local[sid]
                cards[lid] = _card_def(c)
                ids.append(lid)
            areas[a] = sorted(ids) if a in SETS else ids
        normalize(cards, areas)
        return {"g": g, "cards": cards, "areas": areas}


def parse_trace(t: list) -> list[tuple[str, Any, str, Any]]:
    return [(k, at, e, v) for k, at, e, v in t]


# ---------------------------------------------------------------- coder

class Tokens:
    """Encode side: records `(context, value)` symbols and uniform bits."""

    decoding = False

    def __init__(self) -> None:
        self.items: list[tuple] = []

    def sym(self, ctx: str, v: int) -> int:
        self.items.append((ctx, v))
        return v

    def bits(self, k: int, v: int) -> int:
        self.items.append((k, v))
        return v


class Tables:
    """Per-context tables (`ctx -> (values, frequencies, index of each value)`)."""

    def __init__(self, raw: dict[str, list[int]]) -> None:
        self.t: dict[str, tuple[list[int], RansTable, dict[int, int]]] = {}
        for ctx, flat in raw.items():
            vals = flat[0::2]
            self.t[ctx] = (vals, RANS.table(flat[1::2]), {v: i for i, v in enumerate(vals)})

    def get(self, ctx: str) -> tuple[list[int], RansTable, dict[int, int]]:
        t = self.t.get(ctx) or self.t.get(ctx.split("|", 1)[0])
        if t is None:
            raise KeyError(f"no table for context {ctx!r}")
        return t


class Reader:
    """Decode side: reads symbols from one game's rANS stream."""

    decoding = True

    def __init__(self, data: bytes, tables: Tables) -> None:
        self.rans = RansReader(RANS, data)
        self.tables = tables

    def sym(self, ctx: str, _v: Any = None) -> int:
        vals, table, _ = self.tables.get(ctx)
        return vals[self.rans.get(table)]

    def bits(self, k: int, _v: Any = None) -> int:
        return self.rans.get_bits(k)


def encode_tokens(items: list[tuple], tables: Tables) -> bytes:
    steps = []
    for ctx, v in items:
        if isinstance(ctx, int):
            f = 1 << (SCALE_BITS - ctx)
            steps.append((f, v * f))
        else:
            _, table, index = tables.get(ctx)
            i = index[v]
            steps.append((table.freqs[i], table.cums[i]))
    return RANS.encode(steps)


def quantize(counts: dict[int, int]) -> list[int]:
    """`counts` as the flat `[value, frequency, ...]` of a table. The leftover of the rounding goes to the most frequent
    values one by one (`.replay` gives it by largest remainder; changing either would change the encoded bytes)."""
    items = sorted(counts.items())
    if len(items) > SCALE:
        raise ValueError(f"{len(items)} values in one context, but a table holds {SCALE}")
    total = sum(c for _, c in items)
    freqs = [max(1, int(c * SCALE / total)) for _, c in items]
    diff = SCALE - sum(freqs)
    order = sorted(range(len(items)), key=lambda i: -items[i][1])
    j = 0
    while diff != 0:
        i = order[j % len(order)]
        if diff > 0:
            freqs[i] += 1
            diff -= 1
        elif freqs[i] > 1:
            freqs[i] -= 1
            diff += 1
        j += 1
    flat: list[int] = []
    for (v, _), f in zip(items, freqs):
        flat += [v, f]
    return flat


# ---------------------------------------------------------------- values

ATOM_NULL, ATOM_FALSE, ATOM_TRUE, ATOM_NUM, ATOM_DEL, ATOM_STR = 0, 1, 2, 3, 4, 5
NK_DELTA, NK_INT, NK_HUND, NK_F64 = 0, 1, 2, 3
SMALL = 24


def _cx(ctx: str, suffix: str) -> str:
    """`ctx` with `suffix` on its base part (before the backoff `|`)."""
    base, bar, spec = ctx.partition("|")
    return base + suffix + bar + spec


def _int_code(c, ctx: str, n: int | None) -> int:
    if not c.decoding:
        if -SMALL <= n <= SMALL:
            c.sym(ctx, n)
            return n
        m = abs(n)
        bl = m.bit_length()
        c.sym(ctx, 1000 + 2 * bl + (n < 0))
        rest = m - (1 << (bl - 1))
        k = bl - 1
        while k > 0:
            take = min(12, k)
            k -= take
            c.bits(take, (rest >> k) & ((1 << take) - 1))
        return n
    s = c.sym(ctx)
    if s < 1000:
        return s
    bl, neg = (s - 1000) >> 1, (s - 1000) & 1
    rest, k = 0, bl - 1
    while k > 0:
        take = min(12, k)
        k -= take
        rest = (rest << take) | c.bits(take)
    m = (1 << (bl - 1)) + rest
    return -m if neg else m


def _num_code(c, ctx: str, v: float | None, ref: float | None) -> float:
    """A number, as an exact delta from `ref`, an integer, hundredths or raw."""
    if not c.decoding:
        if ref is not None and float(v - ref).is_integer() and ref + (v - ref) == v and abs(v - ref) < 2**52:
            kind = NK_DELTA
        elif float(v).is_integer() and abs(v) < 2**52:
            kind = NK_INT
        elif math.isfinite(v) and abs(v) < 2**40 and round(v * 100) / 100 == v:
            kind = NK_HUND
        else:
            kind = NK_F64
        c.sym(_cx(ctx, ":k"), kind)
        if kind == NK_DELTA:
            _int_code(c, _cx(ctx, ":d"), int(v - ref))
        elif kind == NK_INT:
            _int_code(c, _cx(ctx, ":i"), int(v))
        elif kind == NK_HUND:
            _int_code(c, _cx(ctx, ":h"), round(v * 100))
        else:
            b = struct.unpack("<Q", struct.pack("<d", v))[0]
            for sh in range(56, -8, -8):
                c.bits(8, (b >> sh) & 0xFF)
        return v
    kind = c.sym(_cx(ctx, ":k"))
    if kind == NK_DELTA:
        return ref + _int_code(c, _cx(ctx, ":d"), None)
    if kind == NK_INT:
        return _int_code(c, _cx(ctx, ":i"), None)
    if kind == NK_HUND:
        return _int_code(c, _cx(ctx, ":h"), None) / 100
    b = 0
    for _ in range(8):
        b = (b << 8) | c.bits(8)
    return struct.unpack("<d", struct.pack("<Q", b))[0]


def _is_num(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _same(a: Any, b: Any) -> bool:
    return type(a) is type(b) and a == b if not (_is_num(a) and _is_num(b)) else a == b


MISSING = object()


class Vocab:
    def __init__(self, words: list[str] | None = None) -> None:
        self.words = list(words or [])
        self.ids = {w: i for i, w in enumerate(self.words)}

    def id(self, w: str) -> int:
        i = self.ids.get(w)
        if i is None:
            i = self.ids[w] = len(self.words)
            self.words.append(w)
        return i


def _value_code(c, vocab: Vocab, ctx: str, v: Any, old: Any) -> Any:
    if not c.decoding:
        if v is MISSING:
            c.sym(ctx, ATOM_DEL)
        elif v is None:
            c.sym(ctx, ATOM_NULL)
        elif v is True or v is False:
            c.sym(ctx, ATOM_TRUE if v else ATOM_FALSE)
        elif _is_num(v):
            c.sym(ctx, ATOM_NUM)
            _num_code(c, "n" + ctx, v, old if _is_num(old) else None)
        else:
            c.sym(ctx, ATOM_STR + vocab.id(v))
        return v
    a = c.sym(ctx)
    if a == ATOM_DEL:
        return MISSING
    if a in (ATOM_NULL, ATOM_FALSE, ATOM_TRUE):
        return (None, False, True)[a]
    if a == ATOM_NUM:
        return _num_code(c, "n" + ctx, None, old if _is_num(old) else None)
    return vocab.words[a - ATOM_STR]


def _dict_code(c, vocab: Vocab, ctx: str, cur: dict, new: dict | None, extra: str = "") -> None:
    """Updates `cur` in place to `new`: the changed keys, each with its value."""
    if not c.decoding:
        keys = sorted(k for k in set(cur) | set(new) if not _same(cur.get(k, MISSING), new.get(k, MISSING)))
    prev = "^"
    i = 0
    while True:
        if not c.decoding:
            k = keys[i] if i < len(keys) else None
            kid = c.sym(f"K{ctx}|{prev}", 0 if k is None else 1 + vocab.id(k))
        else:
            kid = c.sym(f"K{ctx}|{prev}")
        if kid == 0:
            return
        k = vocab.words[kid - 1]
        old = cur.get(k, MISSING)
        v = _value_code(c, vocab, f"V{k}|{extra}", None if c.decoding else new.get(k, MISSING), old)
        if v is MISSING:
            cur.pop(k, None)
        else:
            cur[k] = v
        prev = k
        i += 1


# ---------------------------------------------------------------- model

def predict(state: dict, verb: str, args: list[int], mask: int) -> dict:
    """The plain move of an action: the state the viewer shows before the
    residual (copies what it changes)."""
    g = dict(state["g"])
    areas = {a: list(v) for a, v in state["areas"].items()}
    cards = state["cards"]
    hand = areas["hand"]

    def dollars(d: float | None) -> None:
        if _is_num(g.get("dollars")) and _is_num(d):
            g["dollars"] = g["dollars"] + d

    if verb in ("play", "discard"):
        moved = [x for i, x in enumerate(hand) if mask >> i & 1]
        areas["hand"] = [x for i, x in enumerate(hand) if not mask >> i & 1]
        areas["discard"] = sorted(areas["discard"] + moved)
        k = "hands_left" if verb == "play" else "discards_left"
        if _is_num(g.get(k)):
            g[k] -= 1
    elif verb in ("move_hand", "move_joker"):
        a = "hand" if verb == "move_hand" else "jokers"
        lst = areas[a]
        f, t = args
        if f < len(lst) and t < len(lst):
            x = lst.pop(f)
            lst.insert(t, x)
    elif verb in ("sell_joker", "sell_cons"):
        a = "jokers" if verb == "sell_joker" else "consumables"
        if args[0] < len(areas[a]):
            x = areas[a].pop(args[0])
            dollars(cards[x].get("sell"))
    elif verb in ("buy", "buy_use", "redeem", "open"):
        a = {"buy": "shop_jokers", "buy_use": "shop_jokers", "redeem": "shop_vouchers", "open": "shop_booster"}[verb]
        if args[0] < len(areas[a]):
            x = areas[a].pop(args[0])
            cost = cards[x].get("cost")
            dollars(-cost if _is_num(cost) else None)
            if verb == "buy":
                st = cards[x].get("set")
                if st == "Joker":
                    areas["jokers"].append(x)
                elif "card" in cards[x]:
                    areas["deck"] = sorted(areas["deck"] + [x])
                else:
                    areas["consumables"].append(x)
    elif verb == "use":
        if args[0] < len(areas["consumables"]):
            areas["consumables"].pop(args[0])
    elif verb == "pick":
        if args[0] < len(areas["pack_cards"]):
            x = areas["pack_cards"].pop(args[0])
            if cards[x].get("set") == "Joker":
                areas["jokers"].append(x)
            elif "card" in cards[x]:
                areas["deck"] = sorted(areas["deck"] + [x])
    elif verb == "reroll":
        rc = g.get("reroll_cost")
        dollars(-rc if _is_num(rc) else None)
        areas["shop_jokers"] = []
    return {"g": g, "areas": areas}


def _ref_code(c, vocab: Vocab, dest: str, x: int | None, pred_areas: dict, where: dict, cards: dict,
              target_cards: dict | None, next_id: list[int]) -> int:
    """A card entering area `dest`: from another area of the prediction (by
    index), new (with its definition) or by id."""
    if not c.decoding:
        src_area = where.get(x)
        if src_area is not None:
            src = AREAS.index(src_area)
        elif x >= next_id[0]:
            assert x == next_id[0], (x, next_id[0])
            src = SRC_NEW
        else:
            src = SRC_ID
    src = c.sym("R" + dest, None if c.decoding else src)
    if src < SRC_NEW:
        lst = pred_areas[AREAS[src]]
        i = c.sym("I" + AREAS[src] + "|" + str(len(lst)), None if c.decoding else lst.index(x))
        return lst[i]
    if src == SRC_NEW:
        nid = next_id[0]
        next_id[0] += 1
        d: dict = {}
        _dict_code(c, vocab, "new", d, None if c.decoding else target_cards[nid], dest)
        cards[nid] = d
        return nid
    return _int_code(c, "ID", x)


def _step(c, vocab: Vocab, state: dict, line: str | None, trace: list | None, target: dict | None,
          next_id: list[int], prev_verb: str) -> tuple[str, list[int], int, list]:
    """One step: the action, its scoring trace and the residual from the
    prediction to the next state. Updates `state` to the next state."""
    enc = not c.decoding
    # action
    if enc:
        parsed = parse_action(line) if line else ("", [], 0)
        if parsed is None:
            raise ValueError(f"the format has no action {line!r}")
        verb, slots, mask = parsed
    vi = c.sym("A|" + prev_verb, None if not enc else 1 + VERBS.index(verb))
    if vi == 0:
        return "<end>", [], 0, []
    verb = VERBS[vi - 1]
    args: list[int] = []
    if verb in MASK_VERBS:
        for k in range(SLOTS[verb]):
            args.append(c.sym("S" + verb, None if not enc else slots[k]))
        mask = c.sym(f"M{verb}|{len(state['areas']['hand'])}", None if not enc else mask)
    else:
        mask = 0
        for k in range(SLOTS.get(verb, 0)):
            args.append(c.sym(f"S{verb}{k}", None if not enc else slots[k]))
    # scoring trace
    out_trace: list = []
    prev = "^"
    jokers = state["areas"]["jokers"]
    for n in range(10**9):
        if enc:
            ev = trace[n] if n < len(trace) else None
            code = 0 if ev is None else 1 + TRACE_KINDS.index(ev[0]) * len(TRACE_EFFECTS) + TRACE_EFFECTS.index(ev[2])
        code = c.sym(f"T{verb}|{prev}", None if not enc else code)
        if code == 0:
            break
        kind, eff = TRACE_KINDS[(code - 1) // len(TRACE_EFFECTS)], TRACE_EFFECTS[(code - 1) % len(TRACE_EFFECTS)]
        if kind == "hand":
            at = HAND_NAMES[c.sym("Th", None if not enc else HAND_NAMES.index(ev[1]))]
        elif kind == "deck":
            at = None
        else:
            at = c.sym("Ti" + kind, None if not enc else ev[1])
        val = None
        if eff in VALUED:
            sub = ""
            if kind == "joker" and isinstance(at, int) and at < len(jokers):
                sub = state["cards"][jokers[at]].get("key", "")
            elif kind == "hand":
                sub = at
            val = _num_code(c, f"Tv{kind}.{eff}|{sub}", None if not enc else ev[3], None)
        out_trace.append((kind, at, eff, val))
        prev = f"{kind}.{eff}"
    # areas
    pred = predict(state, verb, args, mask)
    pa = pred["areas"]
    cards = state["cards"]
    where = {x: a for a in AREAS for x in pa[a]}
    tcards = target["cards"] if enc else None
    new_areas: dict[str, list[int]] = {}
    claimed: set[int] = set()
    for a in ORDERED:
        p = pa[a]
        t = target["areas"][a] if enc else None
        same = c.sym(f"Q{a}|{verb}", None if not enc else int(p == t))
        if same:
            lst = list(p)
        else:
            if enc:
                tset = set(t)
                kept = [x for x in p if x in tset]
                kset = set(kept)
                edit = [x for x in t if x in kset] == kept
            mode = c.sym("E" + a, None if not enc else (0 if edit else 1))
            if mode == 0:
                lst = []
                for x in p:
                    if c.sym("k" + a, None if not enc else int(x in kset)):
                        lst.append(x)
                ins = [] if not enc else [(i, x) for i, x in enumerate(t) if x not in kset]
                n_ins = c.sym(f"n{a}|{verb}", None if not enc else len(ins))
                for j in range(n_ins):
                    pos = c.sym("p" + a, None if not enc else ins[j][0])
                    x = _ref_code(c, vocab, a, None if not enc else ins[j][1], pa, where, cards, tcards, next_id)
                    lst.insert(pos, x)
            else:
                n = c.sym("N" + a, None if not enc else len(t))
                lst = [_ref_code(c, vocab, a, None if not enc else t[j], pa, where, cards, tcards, next_id)
                       for j in range(n)]
        new_areas[a] = lst
        claimed.update(lst)
    for a in SETS:
        cur = [x for x in pa[a] if x not in claimed]
        cset = set(cur)
        if enc:
            tset = set(target["areas"][a])
            adds = tset - cset
            ops: list[tuple] = []
            for src in AREAS:
                if src == a:
                    continue
                group = {x for x in pa[src] if x not in claimed and x not in cset}
                if len(group) >= 2 and group <= adds:
                    ops.append((1, src))
                    adds -= group
                    cset |= group
            for x in sorted(adds):
                ops.append((2, x))
            removes = sorted(cset - tset)
            ops += [(3, x) for x in removes]
            cset = set(cur)
        k = 0
        while True:
            op = c.sym(f"O{a}|{verb}", None if not enc else (ops[k][0] if k < len(ops) else 0))
            if op == 0:
                break
            if op == 1:
                src = AREAS[c.sym("F" + a, None if not enc else AREAS.index(ops[k][1]))]
                for x in pa[src]:
                    if x not in claimed and x not in cset:
                        cur.append(x)
                        cset.add(x)
            elif op == 2:
                x = _ref_code(c, vocab, a, None if not enc else ops[k][1], pa, where, cards, tcards, next_id)
                if x not in cset:
                    cur.append(x)
                    cset.add(x)
            else:
                srt = sorted(cur)
                i = c.sym(f"X{a}", None if not enc else srt.index(ops[k][1]))
                cur.remove(srt[i])
                cset.discard(srt[i])
            k += 1
        new_areas[a] = sorted(cur)
        claimed.update(cur)
    normalize(cards, new_areas)
    # card definitions
    for a in AREAS:
        lst = new_areas[a]
        if enc:
            changed = [x for x in lst if not _dict_eq(cards[x], tcards[x])]
        anyc = c.sym(f"D{a}|{verb}", None if not enc else int(bool(changed)))
        if not anyc:
            continue
        for x in lst:
            if c.sym("d" + a, None if not enc else int(x in changed)):
                _dict_code(c, vocab, "card", cards[x], None if not enc else tcards[x], a)
    # global counters
    g = pred["g"]
    _dict_code(c, vocab, "g", g, None if not enc else target["g"], verb)
    state["g"] = g
    state["areas"] = new_areas
    return verb, args, mask, out_trace


def _dict_eq(a: dict, b: dict) -> bool:
    return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)


def empty_state() -> dict:
    return {"g": {}, "cards": {}, "areas": {a: [] for a in AREAS}}


# ---------------------------------------------------------------- encode

def encode_game(steps: Iterable[dict], vocab: Vocab, check: bool = True) -> tuple[list, int]:
    """Tokens of one game from the sim's per-step records (`rich_steps`)."""
    c = Tokens()
    vb = ViewBuilder()
    state = empty_state()
    next_id = [0]
    prev = "^"
    n = 0
    for r in steps:
        target = vb.view(r["s"])
        verb, _, _, _ = _step(c, vocab, state, r["a"], parse_trace(r["t"]), target, next_id, prev)
        if check and not view_eq(state, target):
            raise AssertionError(f"step {n}: model state differs from the sim view")
        prev = verb
        n += 1
    c.sym("A|" + prev, 0)
    return c.items, n


def view_eq(state: dict, target: dict) -> bool:
    if state["areas"] != target["areas"] or not _dict_eq(state["g"], target["g"]):
        return False
    return all(_dict_eq(state["cards"][x], target["cards"][x]) for a in AREAS for x in target["areas"][a])


def visible(state: dict) -> dict:
    """The visible state as plain JSON: counters, areas, and the cards in them."""
    return {"g": dict(sorted(state["g"].items())), "areas": {a: list(v) for a, v in state["areas"].items()},
            "cards": {str(x): dict(sorted(state["cards"][x].items())) for a in AREAS for x in state["areas"][a]}}


def _sim_steps(sim_bin: str, paths: list[str]) -> Iterator[list[dict]]:
    """Per-game step records from the `rich_steps` sim example."""
    p = subprocess.Popen([sim_bin, "-"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1 << 20)
    assert p.stdin is not None and p.stdout is not None
    p.stdin.write("\n".join(paths) + "\n")
    p.stdin.close()
    game: list[dict] = []
    for line in p.stdout:
        r = json.loads(line)
        if r.get("end"):
            if r.get("err"):
                raise RuntimeError(f"replay diverged: {r['err']}")
            yield game
            game = []
        else:
            game.append(r)
    if p.wait() != 0:
        raise RuntimeError("rich_steps failed")


def _worker_tokens(job: tuple) -> tuple:
    sim_bin, paths, out_path = job
    vocab = Vocab()
    games = []
    info = []
    for k, steps in enumerate(_sim_steps(sim_bin, paths)):
        last = steps[-1]["s"]
        # The game also sets `won` when the run dies on the final boss.
        won = bool(last.get("won")) and last.get("state") != "GAME_OVER"
        info.append({"steps": len(steps), "ante": last.get("ante"), "won": won,
                     "state": last.get("state")})
        items, _ = encode_game(steps, vocab)
        games.append(items)
    with open(out_path, "wb") as f:
        pickle.dump((vocab.words, games), f)
    return out_path, vocab.words, info


def _remap(items: list, local: list[str], glob: Vocab) -> None:
    """Rewrites local vocabulary ids in symbols to the global vocabulary."""
    for j, (ctx, v) in enumerate(items):
        if isinstance(ctx, str):
            if ctx[0] == "K" and v:
                items[j] = (ctx, 1 + glob.id(local[v - 1]))
            elif ctx[0] == "V" and v >= ATOM_STR:
                items[j] = (ctx, ATOM_STR + glob.id(local[v - ATOM_STR]))


def _worker_encode(job: tuple) -> list[bytes]:
    path, gwords, raw = job
    tables = Tables(raw)
    glob = Vocab(gwords)
    with open(path, "rb") as f:
        local, games = pickle.load(f)
    out = []
    for items in games:
        _remap(items, local, glob)
        out.append(encode_tokens(items, tables))
    return out


def _map(fn, jobs: list, workers: int) -> list:
    if workers <= 1:
        return [fn(job) for job in jobs]
    with Pool(workers) as pool:
        return pool.map(fn, jobs)


def build(paths: list[str], sim_bin: str, out: Path, meta: dict, workers: int = 12) -> dict:
    """Writes the archive `out` of the `.bal` scripts `paths`; returns its sizes and each game's length and result."""
    with tempfile.TemporaryDirectory(prefix="rich_") as tmp:
        return _build(paths, sim_bin, out, meta, workers, Path(tmp))


def _build(paths: list[str], sim_bin: str, out: Path, meta: dict, workers: int, tmp: Path) -> dict:
    chunk = max(1, math.ceil(len(paths) / (workers * 16)))
    jobs = [(sim_bin, paths[i:i + chunk], str(tmp / f"t{i}.pkl")) for i in range(0, len(paths), chunk)]
    res = _map(_worker_tokens, jobs, workers)
    glob = Vocab()
    counts: dict[str, Counter] = {}
    infos = []
    for path, local, info in res:
        infos += info
        with open(path, "rb") as f:
            _, games = pickle.load(f)
        for items in games:
            _remap(items, local, glob)
            for ctx, v in items:
                if isinstance(ctx, str):
                    counts.setdefault(ctx, Counter())[v] += 1
    # rare specific contexts back off to their base
    final: dict[str, Counter] = {}
    for ctx, cnt in counts.items():
        base = ctx.split("|", 1)[0]
        if "|" in ctx and sum(cnt.values()) < MIN_CTX_COUNT:
            final.setdefault(base, Counter()).update(cnt)
        else:
            final.setdefault(ctx, Counter()).update(cnt)
    raw = {ctx: quantize(cnt) for ctx, cnt in final.items() if cnt}
    blobs_nested = _map(_worker_encode, [(p, glob.words, raw) for p, _, _ in res], workers)
    blobs = [b for bs in blobs_nested for b in bs]
    header = gzip.compress(json.dumps({"meta": meta, "vocab": glob.words, "tables": raw},
                                      separators=(",", ":")).encode(), 9)
    offs = [0]
    for b in blobs:
        offs.append(offs[-1] + len(b))
    with open(out, "wb") as f:
        f.write(MAGIC + bytes([VERSION, 0]) + struct.pack("<II", len(header), len(blobs)))
        f.write(header)
        f.write(array("I", offs).tobytes())
        for b in blobs:
            f.write(b)
    return {"games": len(blobs), "header_bytes": len(header), "index_bytes": 4 * len(offs),
            "block_bytes": offs[-1], "total": out.stat().st_size, "info": infos}


# ---------------------------------------------------------------- read

class RichReplay:
    """Reader for a `.rich` file: `decode(k)` replays game `k`'s steps."""

    def __init__(self, data: bytes) -> None:
        if data[:4] != MAGIC or data[4] != VERSION:
            raise ValueError("not a BALR v1 file")
        hlen, n = struct.unpack_from("<II", data, 6)
        h = json.loads(gzip.decompress(data[14:14 + hlen]))
        self.meta = h["meta"]
        self.vocab = Vocab(h["vocab"])
        self.tables = Tables(h["tables"])
        self.n = n
        io = 14 + hlen
        self.offs = array("I", data[io:io + 4 * (n + 1)])
        self.base = io + 4 * (n + 1)
        self.data = data

    def __len__(self) -> int:
        return self.n

    def steps(self, k: int) -> Iterator[dict]:
        """Yields `{"action", "trace", "state"}` per step (state is live: copy it to keep it)."""
        blob = self.data[self.base + self.offs[k]:self.base + self.offs[k + 1]]
        c = Reader(blob, self.tables)
        state = empty_state()
        next_id = [0]
        prev = "^"
        while True:
            verb, args, mask, trace = _step(c, self.vocab, state, None, None, None, next_id, prev)
            if verb == "<end>":
                c.rans.verify_end()
                return
            yield {"action": format_action(verb, args, mask), "trace": trace, "state": state}
            prev = verb


    def action_lines(self, k: int) -> list[str]:
        """The `.bal` action lines of game `k`."""
        return [s["action"] for s in self.steps(k)][1:]


def open_archive(path: Path | str) -> ReplayPack | RichReplay:
    """Opens a `.replay` or `.rich` archive, told apart by their magic. Both have `len()` and `action_lines(k)`."""
    data = Path(path).read_bytes()
    if data[:4] == REPLAY_MAGIC:
        return ReplayPack(data)
    return RichReplay(data)


def _cohort_meta(pack: ReplayPack, replays: list[Replay]) -> dict:
    """The rule of the seeds and decks of `replays`, the first games of `pack`, which may hold a header per game."""
    spec = pack.implicit_spec or detect_implicit_seq(replays)
    return {"games": len(replays), "seed_scheme": f"{spec.prefix}{{k:0{spec.width}d}}" if spec else None,
            "seed_start": spec.start_index if spec else None,
            "seed_letter_o": spec.letter_o if spec else None,
            "decks": None if spec is None else "DECKS[k % 15]" if spec.deck_cycle else spec.fixed_deck,
            "deck_list": list(DECKS),
            "stake": spec.stake if spec else None}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("replay", help=".replay archive (BALP)")
    b.add_argument("out")
    b.add_argument("--sim", required=True, help="path to the rich_steps sim example")
    b.add_argument("--games", type=int, default=0, help="first N games only (0: all)")
    b.add_argument("--workers", type=int, default=12)
    b.add_argument("--meta", default="{}", help="extra JSON metadata")
    r = sub.add_parser("show")
    r.add_argument("rich")
    r.add_argument("index", type=int)
    a = ap.parse_args(argv)
    if a.cmd == "build":
        pack = ReplayPack(Path(a.replay).read_bytes())
        n = a.games or len(pack)
        replays = [pack.decode_game(k) for k in range(n)]
        meta = {**_cohort_meta(pack, replays), "source": Path(a.replay).name, **json.loads(a.meta)}
        with tempfile.TemporaryDirectory(prefix="richbal_") as tmp:
            paths = []
            for k, replay in enumerate(replays):
                p = Path(tmp) / f"{k:05d}.bal"
                p.write_text(replay.to_bal())
                paths.append(str(p))
            st = build(paths, a.sim, Path(a.out), meta, a.workers)
        info = st.pop("info")
        st["wins"] = sum(i["won"] for i in info)
        st["mean_ante"] = sum(i["ante"] for i in info) / len(info)
        st["not_over"] = [k for k, i in enumerate(info) if i["state"] != "GAME_OVER" and not i["won"]]
        st["bytes_per_game"] = st["block_bytes"] / st["games"]
        print(json.dumps(st, indent=1))
    else:
        rr = RichReplay(Path(a.rich).read_bytes())
        for s in rr.steps(a.index):
            print(json.dumps({"a": s["action"], "t": s["trace"], "s": visible(s["state"])}))


if __name__ == "__main__":
    main()
