"""Compressed binary replay pack format (`.replay`, magic `BALP`) for Balatro `.bal` recordings.

Design
------
A `.replay` file packs 1 to N `.bal` game scripts into a single compact binary
archive with O(1) per-game random access:

1. **JPEG-style Header Codebook**:
   Right at the start of the file sits a learned codebook that maps:
   - Frequent canonical atomic actions (e.g., `select`, `cash_out`, `end_shop`,
     `open 0`, `pick 1`, `play 0 1 2 3 4`, `discard 3 4 5 6 7`) -> symbol IDs.
   - Learned multi-action combos (BPE macros, e.g., `end_shop -> select`,
     `cash_out -> end_shop -> select`, `open 0 -> pick 0`) -> symbol IDs.
   - Structured escape opcodes for rare card masks / slots / debug lines.
   Followed by a 12-bit quantized frequency table (`M = 4096`) defining each
   symbol's exact fractional bit length `-log2(freq / 4096)`, plus an optional
   compact 256-entry rANS table for escaped sideband bytes.

2. **Modern Entropy Coding — Multi-Table rANS (Range Asymmetric Numeral Systems)**:
   Unlike Huffman coding (which wastes bits rounding each symbol to an integer
   bit length >= 1), rANS encodes symbols at fractional bit lengths within
   ~0.005 bits/symbol of Shannon entropy (the same entropy-coding family used in
   Zstd, AV1, and JPEG XL). Both codebook symbols and escaped sideband bytes are
   interleaved into ONE unified 24-bit-state rANS bitstream per game (3-byte
   termination overhead), giving O(1) random access to any game without decoding
   the rest of the pack.

3. **Lossless Semantics**:
   All `Step` variants from `sim/src/balatro/script.rs` are supported losslessly.
   Hand-position arguments (`play`, `discard`, `use`, `buy_use`, `pick`) are
   canonicalized into their unordered `CardMask` bitset (ascending indices),
   which is 100% replay-equivalent in `BalEnv`.

4. **Implicit Sequential Suite Mode**:
   When packing benchmark suites like `TESTOOOO..TEST9999` (`deck = DECKS[k % 15]`,
   `stake = 8`; the number written with the letter O for 0, or with plain digits), per-game
   seed/deck/stake headers are elided completely
   (0 bytes/game header overhead).
"""

from __future__ import annotations

import argparse
import dataclasses
import gzip
import heapq
import math
import shutil
import subprocess
import time
from collections import Counter
from pathlib import Path
from typing import Iterable, Sequence

from .replay_common import (
    DECKS,
    MASK_VERBS,
    VERBS_0,
    VERBS_1,
    VERBS_2,
    VERBS_MASK,
    VERBS_SLOT_MASK,
    Rans,
    RansReader,
    RansTable,
    format_action,
    parse_action,
)

# ---------------------------------------------------------------------------
# Format constants
# ---------------------------------------------------------------------------

MAGIC = b"BALP"
VERSION = 1

FLAG_IMPLICIT_SEQ = 1 << 0
FLAG_HAS_SIDE_RANS = 1 << 1
FLAG_SEQ_LETTER_O = 1 << 2  # the implicit seeds write every 0 of their number as the letter O

PROB_BITS = 12
PROB_SCALE = 1 << PROB_BITS  # 4096
RANS = Rans(prob_bits=PROB_BITS, low=1 << 16)  # 24-bit state, so 3 bytes end each game

DECK_TO_ID = {d: i for i, d in enumerate(DECKS)}
DECK_ID_CUSTOM = 0xFF

# Atomic action binary tags (used in codebook header)
TAG_VERB0 = 0        # [tag:u8][verb0_id:u8]
TAG_VERB1 = 1        # [tag:u8][verb1_id:u8][slot:u8]
TAG_VERB2 = 2        # [tag:u8][verb2_id:u8][from:u8][to:u8]
TAG_MASK = 3         # [tag:u8][verbmask_id:u8][mask:varint]
TAG_SLOT_MASK = 4    # [tag:u8][verbslotmask_id:u8][slot:u8][mask:varint]
TAG_RAW = 5          # [tag:u8][len:varint][utf8]

VERB_TABLES = {
    TAG_VERB0: VERBS_0,
    TAG_VERB1: VERBS_1,
    TAG_VERB2: VERBS_2,
    TAG_MASK: VERBS_MASK,
    TAG_SLOT_MASK: VERBS_SLOT_MASK,
}
VERB_IDS = {verb: (tag, i) for tag, verbs in VERB_TABLES.items() for i, verb in enumerate(verbs)}

# Structured escape opcodes (appended after atomic + macro symbols)
ESC_PLAY_MASK8 = 0        # sideband: [mask:u8] (hand pos 0..7)
ESC_PLAY_MASK16 = 1       # sideband: [mask_lo:u8][mask_hi:u8] (hand pos 0..15)
ESC_PLAY_MASK_VAR = 2     # sideband: [mask:varint]
ESC_DISCARD_MASK8 = 3     # sideband: [mask:u8]
ESC_DISCARD_MASK16 = 4    # sideband: [mask_lo:u8][mask_hi:u8]
ESC_DISCARD_MASK_VAR = 5  # sideband: [mask:varint]
ESC_USE = 6               # sideband: [slot:u8][mask:varint]
ESC_BUY_USE = 7           # sideband: [slot:u8][mask:varint]
ESC_PICK = 8              # sideband: [slot:u8][mask:varint]
ESC_SLOT1 = 9             # sideband: [verb1_id:u8][slot:u8]
ESC_SLOT2 = 10            # sideband: [verb2_id:u8][from:u8][to:u8]
ESC_RAW = 11              # sideband: [len:varint][utf8]
NUM_ESCAPES = 12

ESC_NAMES: tuple[str, ...] = (
    "<ESC:play_mask8>",
    "<ESC:play_mask16>",
    "<ESC:play_mask_var>",
    "<ESC:discard_mask8>",
    "<ESC:discard_mask16>",
    "<ESC:discard_mask_var>",
    "<ESC:use>",
    "<ESC:buy_use>",
    "<ESC:pick>",
    "<ESC:slot1>",
    "<ESC:slot2>",
    "<ESC:raw>",
)


# ---------------------------------------------------------------------------
# Varint helpers (unsigned LEB128)
# ---------------------------------------------------------------------------

def _put_uvarint(buf: bytearray, val: int) -> None:
    if val < 0:
        raise ValueError(f"negative varint: {val}")
    while val >= 0x80:
        buf.append((val & 0x7F) | 0x80)
        val >>= 7
    buf.append(val)


def _get_uvarint(data: memoryview | bytes, pos: int) -> tuple[int, int]:
    val = 0
    shift = 0
    while True:
        b = data[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, pos
        shift += 7


def _put_str(buf: bytearray, s: str) -> None:
    b = s.encode("utf-8")
    _put_uvarint(buf, len(b))
    buf.extend(b)


def _get_str(data: memoryview | bytes, pos: int) -> tuple[str, int]:
    n, pos = _get_uvarint(data, pos)
    s = bytes(data[pos : pos + n]).decode("utf-8")
    return s, pos + n


# ---------------------------------------------------------------------------
# Canonical Action & Script representation
# ---------------------------------------------------------------------------

ActionTok = tuple


def parse_action_line(line: str) -> ActionTok:
    """Parse one non-empty `.bal` action line into a canonical `ActionTok`."""
    parsed = parse_action(line)
    if parsed is None:
        # Debug commands (dbg_reseed, dbg_fight, dbg_pack_joker, dbg_pack_card) or future verbs
        return (TAG_RAW, " ".join(line.split()))
    verb, slots, mask = parsed
    return (*VERB_IDS[verb], *slots, mask) if verb in MASK_VERBS else (*VERB_IDS[verb], *slots)


def format_token(tok: ActionTok) -> str:
    """Format a canonical `ActionTok` back into a `.bal` action line."""
    tag, *rest = tok
    if tag == TAG_RAW:
        return rest[0]
    verb = VERB_TABLES[tag][rest[0]]
    if verb in MASK_VERBS:
        return format_action(verb, rest[1:-1], rest[-1])
    return format_action(verb, rest[1:])


def _encode_atomic_def(buf: bytearray, tok: ActionTok) -> None:
    tag = tok[0]
    buf.append(tag)
    if tag == TAG_VERB0:
        buf.append(tok[1])
    elif tag == TAG_VERB1:
        buf.append(tok[1])
        buf.append(tok[2])
    elif tag == TAG_VERB2:
        buf.append(tok[1])
        buf.append(tok[2])
        buf.append(tok[3])
    elif tag == TAG_MASK:
        buf.append(tok[1])
        _put_uvarint(buf, tok[2])
    elif tag == TAG_SLOT_MASK:
        buf.append(tok[1])
        buf.append(tok[2])
        _put_uvarint(buf, tok[3])
    elif tag == TAG_RAW:
        _put_str(buf, tok[1])
    else:
        raise ValueError(f"unknown action tag: {tag}")


def _decode_atomic_def(data: memoryview | bytes, pos: int) -> tuple[ActionTok, int]:
    tag = data[pos]
    pos += 1
    if tag == TAG_VERB0:
        return (TAG_VERB0, data[pos]), pos + 1
    if tag == TAG_VERB1:
        return (TAG_VERB1, data[pos], data[pos + 1]), pos + 2
    if tag == TAG_VERB2:
        return (TAG_VERB2, data[pos], data[pos + 1], data[pos + 2]), pos + 3
    if tag == TAG_MASK:
        vid = data[pos]
        mask, pos = _get_uvarint(data, pos + 1)
        return (TAG_MASK, vid, mask), pos
    if tag == TAG_SLOT_MASK:
        vid = data[pos]
        slot = data[pos + 1]
        mask, pos = _get_uvarint(data, pos + 2)
        return (TAG_SLOT_MASK, vid, slot, mask), pos
    if tag == TAG_RAW:
        s, pos = _get_str(data, pos)
        return (TAG_RAW, s), pos
    raise ValueError(f"unknown atomic tag: {tag}")


@dataclasses.dataclass(frozen=True)
class Replay:
    """One parsed Balatro `.bal` replay."""
    seed: str
    deck: str
    stake: int
    actions: tuple[ActionTok, ...]
    challenge: str | None = None

    def header_line(self) -> str:
        base = f"seed {self.seed} deck {self.deck} stake {self.stake}"
        if self.challenge:
            return f"{base} challenge {self.challenge}"
        return base

    def to_bal(self) -> str:
        lines = [self.header_line()]
        lines.extend(format_token(a) for a in self.actions)
        return "\n".join(lines) + "\n"

    @classmethod
    def from_bal(cls, text: str) -> "Replay":
        header: str | None = None
        actions: list[ActionTok] = []
        for raw in text.splitlines():
            hash_idx = raw.find("#")
            if hash_idx != -1:
                raw = raw[:hash_idx]
            line = raw.strip()
            if not line:
                continue
            if header is None:
                header = line
            else:
                actions.append(parse_action_line(line))
        if header is None:
            raise ValueError("empty .bal script")
        words = header.split()
        if len(words) == 6 and words[0] == "seed" and words[2] == "deck" and words[4] == "stake":
            seed, deck, stake, challenge = words[1], words[3], int(words[5]), None
        elif (
            len(words) == 8
            and words[0] == "seed"
            and words[2] == "deck"
            and words[4] == "stake"
            and words[6] == "challenge"
        ):
            seed, deck, stake, challenge = words[1], words[3], int(words[5]), words[7]
        else:
            raise ValueError(f"invalid .bal header: {header!r}")
        return cls(seed=seed, deck=deck, stake=stake, actions=tuple(actions), challenge=challenge)


@dataclasses.dataclass(frozen=True)
class ImplicitSeqSpec:
    """Compact header-elision spec for sequential benchmark suites (e.g. TESTOOOO..TEST9999)."""
    prefix: str
    start_index: int
    width: int
    stake: int
    deck_cycle: bool = True   # True => DECKS[(start_index + k) % 15]; False => fixed_deck
    fixed_deck: str = "b_red"
    letter_o: bool = False    # True => every 0 of the number is the letter O, as Balatro's seed box writes it

    def seed_for(self, k: int) -> str:
        num = f"{self.start_index + k:0{self.width}d}"
        return self.prefix + (num.replace("0", "O") if self.letter_o else num)

    def header_for(self, k: int) -> tuple[str, str, int, None]:
        idx = self.start_index + k
        deck = DECKS[idx % len(DECKS)] if self.deck_cycle else self.fixed_deck
        return self.seed_for(k), deck, self.stake, None


def _split_number(seed: str, letter_o: bool) -> tuple[str, str]:
    """`seed` as `(prefix, trailing number)`, the number written with the letter O for 0 if `letter_o`."""
    prefix = seed.rstrip("O123456789" if letter_o else "0123456789")
    return prefix, seed[len(prefix) :]


def detect_implicit_seq(replays: Sequence[Replay]) -> ImplicitSeqSpec | None:
    """Auto-detect if replays follow a sequential `PREFIX{idx:0W}` pattern (e.g. TESTOOOO.. or TEST0000..)."""
    if len(replays) < 4:
        return None
    if any(r.challenge is not None for r in replays):
        return None
    stake = replays[0].stake
    if any(r.stake != stake for r in replays):
        return None
    for letter_o in (False, True):
        prefix, num = _split_number(replays[0].seed, letter_o)
        if not num:
            continue
        start_idx = int(num.replace("O", "0"))
        spec = ImplicitSeqSpec(prefix=prefix, start_index=start_idx, width=len(num), stake=stake, letter_o=letter_o)
        if any(r.seed != spec.seed_for(k) for k, r in enumerate(replays)):
            continue
        if all(r.deck == DECKS[(start_idx + k) % len(DECKS)] for k, r in enumerate(replays)):
            return spec
        d0 = replays[0].deck
        if all(r.deck == d0 for r in replays):
            return dataclasses.replace(spec, deck_cycle=False, fixed_deck=d0)
    return None


# ---------------------------------------------------------------------------
# rANS tables: frequencies and sideband numbers
# ---------------------------------------------------------------------------

def quantize_frequencies(counts: Sequence[int], scale: int = PROB_SCALE) -> list[int]:
    """Quantize non-negative counts into integer frequencies summing to `scale`.

    Every symbol with `count > 0` is guaranteed `freq >= 1`; symbols with
    `count == 0` get `freq == 0`.
    """
    total = sum(counts)
    n = len(counts)
    if total == 0:
        return [0] * n
    nonzero = [i for i, c in enumerate(counts) if c > 0]
    if len(nonzero) > scale:
        raise ValueError(f"too many active symbols ({len(nonzero)}) for scale {scale}")

    freqs = [0] * n
    remainders: list[tuple[float, int]] = []
    used = 0
    for i in nonzero:
        exact = counts[i] * scale / total
        floored = max(1, int(math.floor(exact)))
        freqs[i] = floored
        used += floored
        remainders.append((exact - floored, i))

    diff = scale - used
    if diff > 0:
        remainders.sort(reverse=True)
        for j in range(diff):
            freqs[remainders[j % len(remainders)][1]] += 1
    elif diff < 0:
        remainders.sort()
        need = -diff
        while need > 0:
            changed = False
            for _, i in remainders:
                if freqs[i] > 1:
                    freqs[i] -= 1
                    need -= 1
                    changed = True
                    if need == 0:
                        break
            if not changed:
                raise RuntimeError("failed to normalize frequencies")
    assert sum(freqs) == scale
    return freqs


def _get_rans_uvarint(reader: RansReader, tbl: RansTable) -> int:
    val = 0
    shift = 0
    while True:
        b = reader.get(tbl)
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val
        shift += 7


# ---------------------------------------------------------------------------
# Codebook & MDL-guided BPE Macro Learning
# ---------------------------------------------------------------------------

def _xlog2x(x: int) -> float:
    return x * math.log2(x) if x > 0 else 0.0


def _escape_action(tok: ActionTok) -> tuple[int, bytes]:
    """Encode a non-codebook atomic action into `(esc_offset, sideband_bytes)`."""
    tag = tok[0]
    sb = bytearray()
    if tag == TAG_MASK:
        vid, mask = tok[1], tok[2]
        if vid == 0:  # play
            if mask <= 0xFF:
                sb.append(mask)
                return ESC_PLAY_MASK8, bytes(sb)
            if mask <= 0xFFFF:
                sb.append(mask & 0xFF)
                sb.append((mask >> 8) & 0xFF)
                return ESC_PLAY_MASK16, bytes(sb)
            _put_uvarint(sb, mask)
            return ESC_PLAY_MASK_VAR, bytes(sb)
        else:  # discard
            if mask <= 0xFF:
                sb.append(mask)
                return ESC_DISCARD_MASK8, bytes(sb)
            if mask <= 0xFFFF:
                sb.append(mask & 0xFF)
                sb.append((mask >> 8) & 0xFF)
                return ESC_DISCARD_MASK16, bytes(sb)
            _put_uvarint(sb, mask)
            return ESC_DISCARD_MASK_VAR, bytes(sb)
    if tag == TAG_SLOT_MASK:
        vid, slot, mask = tok[1], tok[2], tok[3]
        sb.append(slot)
        _put_uvarint(sb, mask)
        return ESC_USE + vid, bytes(sb)
    if tag == TAG_VERB1:
        sb.append(tok[1])
        sb.append(tok[2])
        return ESC_SLOT1, bytes(sb)
    if tag == TAG_VERB2:
        sb.append(tok[1])
        sb.append(tok[2])
        sb.append(tok[3])
        return ESC_SLOT2, bytes(sb)
    _put_str(sb, format_token(tok))
    return ESC_RAW, bytes(sb)


def _unescape_action_rans(esc_id: int, reader: RansReader, side_tbl: RansTable) -> ActionTok:
    if esc_id == ESC_PLAY_MASK8:
        return (TAG_MASK, 0, reader.get(side_tbl))
    if esc_id == ESC_PLAY_MASK16:
        lo = reader.get(side_tbl)
        hi = reader.get(side_tbl)
        return (TAG_MASK, 0, lo | (hi << 8))
    if esc_id == ESC_PLAY_MASK_VAR:
        return (TAG_MASK, 0, _get_rans_uvarint(reader, side_tbl))
    if esc_id == ESC_DISCARD_MASK8:
        return (TAG_MASK, 1, reader.get(side_tbl))
    if esc_id == ESC_DISCARD_MASK16:
        lo = reader.get(side_tbl)
        hi = reader.get(side_tbl)
        return (TAG_MASK, 1, lo | (hi << 8))
    if esc_id == ESC_DISCARD_MASK_VAR:
        return (TAG_MASK, 1, _get_rans_uvarint(reader, side_tbl))
    if esc_id in (ESC_USE, ESC_BUY_USE, ESC_PICK):
        slot = reader.get(side_tbl)
        m = _get_rans_uvarint(reader, side_tbl)
        return (TAG_SLOT_MASK, esc_id - ESC_USE, slot, m)
    if esc_id == ESC_SLOT1:
        vid = reader.get(side_tbl)
        slot = reader.get(side_tbl)
        return (TAG_VERB1, vid, slot)
    if esc_id == ESC_SLOT2:
        vid = reader.get(side_tbl)
        frm = reader.get(side_tbl)
        to = reader.get(side_tbl)
        return (TAG_VERB2, vid, frm, to)
    if esc_id == ESC_RAW:
        n = _get_rans_uvarint(reader, side_tbl)
        raw = bytes(reader.get(side_tbl) for _ in range(n))
        return parse_action_line(raw.decode("utf-8"))
    raise ValueError(f"unknown escape id: {esc_id}")


def _escape_sideband_bits(tok: ActionTok) -> int:
    tag = tok[0]
    if tag == TAG_MASK:
        m = tok[2]
        if m <= 0xFF:
            return 7
        if m <= 0xFFFF:
            return 13
        return 20
    if tag == TAG_SLOT_MASK:
        return 13 if tok[3] <= 0x7F else 20
    if tag == TAG_VERB1:
        return 13
    if tag == TAG_VERB2:
        return 20
    return 7 * (len(format_token(tok)) + 1)


def _learn_codebook(
    replays: Sequence[Replay],
    *,
    max_atomic: int = 320,
    max_macros: int = 256,
    min_macro_gain_bits: float = 24.0,
) -> tuple[list[ActionTok], list[tuple[int, int]], list[list[int]], list[list[bytes]]]:
    """Build atomic codebook + MDL-optimal BPE macros, and tokenize every replay.

    Returns `(atomics, macros, sym_seqs, esc_payloads)` where `esc_payloads[g]`
    holds the sideband `bytes` for each escape symbol in `sym_seqs[g]` in order.
    """
    raw_counts: Counter[ActionTok] = Counter()
    for r in replays:
        raw_counts.update(r.actions)

    candidates: list[tuple[int, ActionTok]] = []
    for tok, cnt in raw_counts.items():
        if tok[0] == TAG_VERB0:
            candidates.append((cnt * 1000, tok))
        else:
            side_bits = _escape_sideband_bits(tok)
            if cnt * side_bits >= 36:
                candidates.append((cnt * side_bits, tok))

    candidates.sort(key=lambda x: (-x[0], format_token(x[1])))
    atomics = [tok for _, tok in candidates[:max_atomic]]
    atomic_to_id = {tok: i for i, tok in enumerate(atomics)}
    n_atomic = len(atomics)

    seqs: list[list[int]] = []
    esc_payloads: list[list[bytes]] = []
    for r in replays:
        seq: list[int] = []
        payloads: list[bytes] = []
        for tok in r.actions:
            aid = atomic_to_id.get(tok)
            if aid is not None:
                seq.append(aid)
            else:
                esc_off, sb = _escape_action(tok)
                seq.append(-(esc_off + 1))
                payloads.append(sb)
        seqs.append(seq)
        esc_payloads.append(payloads)

    # Learn BPE combos greedily using exact entropy-delta MDL criterion
    macros: list[tuple[int, int]] = []
    if max_macros > 0:
        sym_counts: Counter[int] = Counter()
        pair_counts: Counter[tuple[int, int]] = Counter()
        total_syms = 0
        for seq in seqs:
            total_syms += len(seq)
            sym_counts.update(seq)
            for j in range(len(seq) - 1):
                a, b = seq[j], seq[j + 1]
                if a >= 0 and b >= 0:
                    pair_counts[(a, b)] += 1

        for _ in range(max_macros):
            if not pair_counts:
                break
            hot = ((k, p) for p, k in pair_counts.items() if k >= 4)
            top_pairs = heapq.nlargest(16, hot)
            if not top_pairs:
                break
            best_pair: tuple[int, int] | None = None
            best_gain = min_macro_gain_bits
            for k, (a, b) in top_pairs:
                ca = sym_counts[a]
                cb = sym_counts[b]
                if a == b:
                    k_eff = min(k, ca // 2)
                    if k_eff < 4:
                        continue
                    old_h = _xlog2x(total_syms) - _xlog2x(ca)
                    new_total = total_syms - k_eff
                    new_h = _xlog2x(new_total) - _xlog2x(ca - 2 * k_eff) - _xlog2x(k_eff)
                else:
                    k_eff = min(k, ca, cb)
                    old_h = _xlog2x(total_syms) - _xlog2x(ca) - _xlog2x(cb)
                    new_total = total_syms - k_eff
                    new_h = (
                        _xlog2x(new_total)
                        - _xlog2x(ca - k_eff)
                        - _xlog2x(cb - k_eff)
                        - _xlog2x(k_eff)
                    )
                net_gain = (old_h - new_h) - 28.0
                if net_gain > best_gain:
                    best_gain = net_gain
                    best_pair = (a, b)

            if best_pair is None:
                break

            a, b = best_pair
            new_id = n_atomic + len(macros)
            macros.append((a, b))

            merged_total = 0
            for idx, seq in enumerate(seqs):
                n = len(seq)
                if n < 2:
                    continue
                has_pair = False
                for j in range(n - 1):
                    if seq[j] == a and seq[j + 1] == b:
                        has_pair = True
                        break
                if not has_pair:
                    continue

                for j in range(n - 1):
                    x, y = seq[j], seq[j + 1]
                    if x >= 0 and y >= 0:
                        c = pair_counts[(x, y)] - 1
                        if c <= 0:
                            del pair_counts[(x, y)]
                        else:
                            pair_counts[(x, y)] = c

                new_seq: list[int] = []
                j = 0
                while j < n:
                    if j + 1 < n and seq[j] == a and seq[j + 1] == b:
                        new_seq.append(new_id)
                        merged_total += 1
                        j += 2
                    else:
                        new_seq.append(seq[j])
                        j += 1
                seqs[idx] = new_seq

                for j in range(len(new_seq) - 1):
                    x, y = new_seq[j], new_seq[j + 1]
                    if x >= 0 and y >= 0:
                        pair_counts[(x, y)] += 1

            sym_counts[a] -= merged_total
            sym_counts[b] -= merged_total
            sym_counts[new_id] = merged_total
            total_syms -= merged_total

    esc_base = n_atomic + len(macros)
    for seq in seqs:
        for j, s in enumerate(seq):
            if s < 0:
                seq[j] = esc_base + (-s - 1)

    return atomics, macros, seqs, esc_payloads


# ---------------------------------------------------------------------------
# Pack / Unpack API
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class GameEntry:
    """Index metadata for one replay inside a `.replay` archive."""
    seed: str
    deck: str
    stake: int
    challenge: str | None
    n_syms: int
    data_offset: int
    data_len: int


class ReplayPack:
    """In-memory reader for a `.replay` archive with O(1) per-game random access."""

    def __init__(self, raw: bytes | memoryview) -> None:
        mv = memoryview(raw)
        if len(mv) < 6 or bytes(mv[:4]) != MAGIC:
            raise ValueError("not a .replay replay pack (bad magic)")
        version = mv[4]
        if version != VERSION:
            raise ValueError(f"unsupported .replay version: {version}")
        flags = mv[5]
        pos = 6

        num_games, pos = _get_uvarint(mv, pos)

        # Optional implicit sequential header spec
        implicit_spec: ImplicitSeqSpec | None = None
        if flags & FLAG_IMPLICIT_SEQ:
            prefix, pos = _get_str(mv, pos)
            start_idx, pos = _get_uvarint(mv, pos)
            width = mv[pos]
            stake = mv[pos + 1]
            deck_mode = mv[pos + 2]
            letter_o = bool(flags & FLAG_SEQ_LETTER_O)
            pos += 3
            if deck_mode == 1:
                implicit_spec = ImplicitSeqSpec(
                    prefix=prefix, start_index=start_idx, width=width, stake=stake, deck_cycle=True, letter_o=letter_o
                )
            else:
                deck_id = mv[pos]
                pos += 1
                if deck_id == DECK_ID_CUSTOM:
                    fixed_deck, pos = _get_str(mv, pos)
                else:
                    fixed_deck = DECKS[deck_id]
                implicit_spec = ImplicitSeqSpec(
                    prefix=prefix,
                    start_index=start_idx,
                    width=width,
                    stake=stake,
                    deck_cycle=False,
                    fixed_deck=fixed_deck,
                    letter_o=letter_o,
                )

        # Codebook header: atomics, macros, main rANS frequencies, optional sideband rANS frequencies
        n_atomic, pos = _get_uvarint(mv, pos)
        atomics: list[ActionTok] = []
        for _ in range(n_atomic):
            tok, pos = _decode_atomic_def(mv, pos)
            atomics.append(tok)

        n_macros, pos = _get_uvarint(mv, pos)
        macros: list[tuple[int, int]] = []
        for _ in range(n_macros):
            left, pos = _get_uvarint(mv, pos)
            right, pos = _get_uvarint(mv, pos)
            macros.append((left, right))

        n_syms_total = n_atomic + n_macros + NUM_ESCAPES
        freqs: list[int] = [0] * n_syms_total
        for s in range(n_syms_total):
            freqs[s], pos = _get_uvarint(mv, pos)

        side_freqs: list[int] | None = None
        if flags & FLAG_HAS_SIDE_RANS:
            side_freqs = [0] * 256
            n_nz, pos = _get_uvarint(mv, pos)
            for _ in range(n_nz):
                bval = mv[pos]
                pos += 1
                side_freqs[bval], pos = _get_uvarint(mv, pos)

        self.header_end_offset = pos
        self.implicit_spec = implicit_spec
        self.atomics = atomics
        self.macros = macros
        self.freqs = freqs
        self.side_freqs = side_freqs
        self.esc_base = n_atomic + n_macros
        self.main_tbl = RANS.table(freqs) if sum(freqs) == PROB_SCALE else None
        self.side_tbl = RANS.table(side_freqs) if side_freqs is not None else None

        expanded: list[tuple[ActionTok, ...]] = [(tok,) for tok in atomics]
        for left, right in macros:
            expanded.append(expanded[left] + expanded[right])
        self._expanded = expanded

        # Read game index table
        raw_index: list[tuple[str, str, int, str | None, int, int]] = []
        for k in range(num_games):
            if implicit_spec is not None:
                seed, deck, stake, challenge = implicit_spec.header_for(k)
            else:
                seed, pos = _get_str(mv, pos)
                deck_id = mv[pos]
                pos += 1
                if deck_id == DECK_ID_CUSTOM:
                    deck, pos = _get_str(mv, pos)
                else:
                    deck = DECKS[deck_id]
                stake_byte = mv[pos]
                pos += 1
                has_challenge = bool(stake_byte & 0x80)
                stake = stake_byte & 0x7F
                if has_challenge:
                    challenge, pos = _get_str(mv, pos)
                else:
                    challenge = None
            n_syms, pos = _get_uvarint(mv, pos)
            data_len, pos = _get_uvarint(mv, pos)
            raw_index.append((seed, deck, stake, challenge, n_syms, data_len))

        self.index_end_offset = pos
        payload_pos = pos
        entries: list[GameEntry] = []
        for seed, deck, stake, challenge, n_syms, data_len in raw_index:
            entries.append(
                GameEntry(
                    seed=seed,
                    deck=deck,
                    stake=stake,
                    challenge=challenge,
                    n_syms=n_syms,
                    data_offset=payload_pos,
                    data_len=data_len,
                )
            )
            payload_pos += data_len
        self._mv = mv
        self.entries = entries

    def __len__(self) -> int:
        return len(self.entries)

    def __getitem__(self, idx: int) -> Replay:
        return self.decode_game(idx)

    def decode_game(self, idx: int) -> Replay:
        """Decode a single replay at `idx` in O(1) seek time."""
        e = self.entries[idx]
        if e.n_syms == 0:
            return Replay(seed=e.seed, deck=e.deck, stake=e.stake, actions=(), challenge=e.challenge)
        assert self.main_tbl is not None
        reader = RansReader(RANS, self._mv[e.data_offset : e.data_offset + e.data_len])
        main_tbl = self.main_tbl
        side_tbl = self.side_tbl
        expanded = self._expanded
        esc_base = self.esc_base
        actions: list[ActionTok] = []
        for _ in range(e.n_syms):
            s = reader.get(main_tbl)
            if s < esc_base:
                actions.extend(expanded[s])
            else:
                assert side_tbl is not None
                actions.append(_unescape_action_rans(s - esc_base, reader, side_tbl))
        reader.verify_end()
        return Replay(
            seed=e.seed,
            deck=e.deck,
            stake=e.stake,
            actions=tuple(actions),
            challenge=e.challenge,
        )

    def action_lines(self, idx: int) -> list[str]:
        """The `.bal` action lines of the game at `idx`."""
        return [format_token(a) for a in self.decode_game(idx).actions]

    def decode_all(self) -> list[Replay]:
        return [self.decode_game(i) for i in range(len(self.entries))]

    def symbol_label(self, sym: int) -> str:
        if sym < self.esc_base:
            return " -> ".join(format_token(t) for t in self._expanded[sym])
        return ESC_NAMES[sym - self.esc_base]

    def codebook_table(self, top_k: int = 30) -> list[tuple[int, str, int, float, int]]:
        """Return top codebook entries: `(sym_id, label, freq, bits, n_actions)` sorted by freq."""
        rows = []
        for s, f in enumerate(self.freqs):
            if f == 0:
                continue
            bits = -math.log2(f / PROB_SCALE)
            n_act = len(self._expanded[s]) if s < self.esc_base else 1
            rows.append((s, self.symbol_label(s), f, bits, n_act))
        rows.sort(key=lambda r: -r[2])
        return rows[:top_k]

    def stats(self) -> dict[str, float | int]:
        total_bytes = len(self._mv)
        codebook_bytes = self.header_end_offset
        index_bytes = self.index_end_offset - self.header_end_offset
        payload_bytes = sum(e.data_len for e in self.entries)
        total_syms = sum(e.n_syms for e in self.entries)
        return {
            "num_games": len(self.entries),
            "total_bytes": total_bytes,
            "codebook_bytes": codebook_bytes,
            "index_bytes": index_bytes,
            "payload_bytes": payload_bytes,
            "total_syms": total_syms,
            "n_atomic": len(self.atomics),
            "n_macros": len(self.macros),
            "implicit_seq": int(self.implicit_spec is not None),
        }


def pack_replays(
    replays: Sequence[Replay],
    *,
    max_atomic: int = 320,
    max_macros: int = 256,
    min_macro_gain_bits: float = 24.0,
    implicit_seq: ImplicitSeqSpec | None | str = "auto",
) -> bytes:
    """Encode a sequence of `Replay` objects into a `.replay` binary buffer."""
    spec: ImplicitSeqSpec | None
    if implicit_seq == "auto":
        spec = detect_implicit_seq(replays)
    elif isinstance(implicit_seq, ImplicitSeqSpec):
        spec = implicit_seq
    else:
        spec = None

    atomics, macros, seqs, esc_payloads = _learn_codebook(
        replays,
        max_atomic=max_atomic,
        max_macros=max_macros,
        min_macro_gain_bits=min_macro_gain_bits,
    )
    esc_base = len(atomics) + len(macros)
    n_syms_total = esc_base + NUM_ESCAPES

    counts = [0] * n_syms_total
    for seq in seqs:
        for s in seq:
            counts[s] += 1
    freqs = quantize_frequencies(counts, PROB_SCALE)
    main_tbl = RANS.table(freqs) if sum(freqs) == PROB_SCALE else None

    side_counts = [0] * 256
    for payloads in esc_payloads:
        for sb in payloads:
            for b in sb:
                side_counts[b] += 1
    has_side = sum(side_counts) > 0
    side_freqs = quantize_frequencies(side_counts, PROB_SCALE) if has_side else None
    side_tbl = RANS.table(side_freqs) if side_freqs is not None else None

    # Encode each game as one interleaved rANS stream
    blobs: list[bytes] = []
    for seq, payloads in zip(seqs, esc_payloads):
        if not seq:
            blobs.append(b"")
            continue
        assert main_tbl is not None
        steps: list[tuple[int, int]] = []
        p_idx = 0
        for s in seq:
            steps.append((main_tbl.freqs[s], main_tbl.cums[s]))
            if s >= esc_base:
                assert side_tbl is not None
                for b in payloads[p_idx]:
                    steps.append((side_tbl.freqs[b], side_tbl.cums[b]))
                p_idx += 1
        blobs.append(RANS.encode(steps))

    out = bytearray()
    out.extend(MAGIC)
    out.append(VERSION)
    flags = (FLAG_IMPLICIT_SEQ if spec is not None else 0) | (FLAG_HAS_SIDE_RANS if has_side else 0)
    if spec is not None and spec.letter_o:
        flags |= FLAG_SEQ_LETTER_O
    out.append(flags)
    _put_uvarint(out, len(replays))

    if spec is not None:
        _put_str(out, spec.prefix)
        _put_uvarint(out, spec.start_index)
        out.append(spec.width)
        out.append(spec.stake)
        if spec.deck_cycle:
            out.append(1)
        else:
            out.append(0)
            did = DECK_TO_ID.get(spec.fixed_deck, DECK_ID_CUSTOM)
            out.append(did)
            if did == DECK_ID_CUSTOM:
                _put_str(out, spec.fixed_deck)

    # Codebook header
    _put_uvarint(out, len(atomics))
    for tok in atomics:
        _encode_atomic_def(out, tok)
    _put_uvarint(out, len(macros))
    for left, right in macros:
        _put_uvarint(out, left)
        _put_uvarint(out, right)
    for f in freqs:
        _put_uvarint(out, f)

    if side_freqs is not None:
        nz = [(b, f) for b, f in enumerate(side_freqs) if f > 0]
        _put_uvarint(out, len(nz))
        for b, f in nz:
            out.append(b)
            _put_uvarint(out, f)

    # Game index table
    for r, seq, blob in zip(replays, seqs, blobs):
        if spec is None:
            _put_str(out, r.seed)
            did = DECK_TO_ID.get(r.deck, DECK_ID_CUSTOM)
            out.append(did)
            if did == DECK_ID_CUSTOM:
                _put_str(out, r.deck)
            stake_byte = r.stake & 0x7F
            if r.challenge is not None:
                stake_byte |= 0x80
            out.append(stake_byte)
            if r.challenge is not None:
                _put_str(out, r.challenge)
        _put_uvarint(out, len(seq))
        _put_uvarint(out, len(blob))

    for blob in blobs:
        out.extend(blob)

    return bytes(out)


def pack_bal_files(paths: Iterable[Path | str], **kwargs) -> bytes:
    replays = [Replay.from_bal(Path(p).read_text()) for p in paths]
    return pack_replays(replays, **kwargs)


# ---------------------------------------------------------------------------
# CLI: pack / unpack / info / bench
# ---------------------------------------------------------------------------

def _collect_bal_paths(inputs: Sequence[str]) -> list[Path]:
    paths: list[Path] = []
    for inp in inputs:
        p = Path(inp)
        if p.is_dir():
            paths.extend(sorted(p.glob("*.bal")))
        else:
            paths.append(p)
    return paths


def _cmd_pack(args: argparse.Namespace) -> None:
    paths = _collect_bal_paths(args.inputs)
    t0 = time.perf_counter()
    blob = pack_bal_files(paths, max_atomic=args.max_atomic, max_macros=args.max_macros)
    dt = time.perf_counter() - t0
    out_path = Path(args.output)
    out_path.write_bytes(blob)
    raw_bytes = sum(p.stat().st_size for p in paths)
    print(
        f"Packed {len(paths)} replays: {raw_bytes:,} B -> {len(blob):,} B "
        f"({raw_bytes / max(len(blob), 1):.2f}x) in {dt:.3f}s -> {out_path}"
    )


def _cmd_unpack(args: argparse.Namespace) -> None:
    pack = ReplayPack(Path(args.input).read_bytes())
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.index is not None:
        r = pack.decode_game(args.index)
        p = out_dir / f"{args.index:05d}_{r.seed}_{r.deck}_s{r.stake}.bal"
        p.write_text(r.to_bal())
        print(f"Unpacked game {args.index} -> {p}")
        return
    for i, r in enumerate(pack.decode_all()):
        p = out_dir / f"{i:05d}_{r.seed}_{r.deck}_s{r.stake}.bal"
        p.write_text(r.to_bal())
    print(f"Unpacked {len(pack)} replays -> {out_dir}")


def _cmd_info(args: argparse.Namespace) -> None:
    pack = ReplayPack(Path(args.input).read_bytes())
    st = pack.stats()
    print(f"File: {args.input}")
    print(
        f"Games: {st['num_games']}  Total: {st['total_bytes']:,} B "
        f"({st['total_bytes'] / max(st['num_games'], 1):.1f} B/game)"
    )
    print(
        f"Breakdown: codebook={st['codebook_bytes']:,} B, index={st['index_bytes']:,} B, "
        f"rANS_payload={st['payload_bytes']:,} B"
    )
    print(
        f"Codebook: {st['n_atomic']} atomics, {st['n_macros']} BPE combos, "
        f"implicit_seq={bool(st['implicit_seq'])}"
    )
    print(f"\nTop {args.top} codebook symbols (JPEG-style header table):")
    print(f"  {'ID':>4}  {'Bits':>6}  {'Bits/Act':>8}  {'Prob':>7}  {'Acts':>4}  Action / Combo")
    for sym, label, freq, bits, n_act in pack.codebook_table(args.top):
        prob = freq / PROB_SCALE * 100.0
        print(f"  {sym:>4}  {bits:>6.2f}  {bits / n_act:>8.2f}  {prob:>6.2f}%  {n_act:>4}  {label}")


def _cmd_bench(args: argparse.Namespace) -> None:
    paths = _collect_bal_paths(args.inputs)
    replays = [Replay.from_bal(p.read_text()) for p in paths]
    raw_concat = "".join(p.read_text() for p in paths).encode("utf-8")
    canon_concat = "".join(r.to_bal() for r in replays).encode("utf-8")
    total_actions = sum(len(r.actions) for r in replays)

    t0 = time.perf_counter()
    balp_bytes = pack_replays(replays, max_atomic=args.max_atomic, max_macros=args.max_macros)
    t_enc = time.perf_counter() - t0

    t0 = time.perf_counter()
    pack = ReplayPack(balp_bytes)
    decoded = pack.decode_all()
    t_dec = time.perf_counter() - t0

    assert decoded == replays, "roundtrip mismatch!"

    t0 = time.perf_counter()
    mid = pack.decode_game(len(replays) // 2)
    t_rand = (time.perf_counter() - t0) * 1000.0
    assert mid == replays[len(replays) // 2]

    gz_bytes = gzip.compress(raw_concat, compresslevel=9)
    zstd_bytes: bytes | None = None
    if shutil.which("zstd"):
        res = subprocess.run(["zstd", "-19", "-c"], input=raw_concat, capture_output=True, check=True)
        zstd_bytes = res.stdout

    st = pack.stats()
    print(f"Corpus: {len(replays)} replays, {total_actions:,} actions ({total_actions / len(replays):.1f}/game)")
    print(f"  Raw .bal (concat)  : {len(raw_concat):>9,} B  ({len(raw_concat) * 8 / total_actions:5.2f} bits/action)  1.00x")
    print(f"  Canonical .bal     : {len(canon_concat):>9,} B  ({len(canon_concat) * 8 / total_actions:5.2f} bits/action)  {len(raw_concat) / len(canon_concat):.2f}x")
    print(f"  gzip -9 (no seek)  : {len(gz_bytes):>9,} B  ({len(gz_bytes) * 8 / total_actions:5.2f} bits/action)  {len(raw_concat) / len(gz_bytes):.2f}x")
    if zstd_bytes is not None:
        print(f"  zstd -19 (no seek) : {len(zstd_bytes):>9,} B  ({len(zstd_bytes) * 8 / total_actions:5.2f} bits/action)  {len(raw_concat) / len(zstd_bytes):.2f}x")
    print(
        f"  .replay (O(1) seek!) : {len(balp_bytes):>9,} B  ({len(balp_bytes) * 8 / total_actions:5.2f} bits/action)  "
        f"{len(raw_concat) / len(balp_bytes):.2f}x"
    )
    print(
        f"\n.replay breakdown: codebook={st['codebook_bytes']:,} B, index={st['index_bytes']:,} B, "
        f"rANS_payload={st['payload_bytes']:,} B ({st['n_atomic']} atomics + {st['n_macros']} combos)"
    )
    print(
        f"Speed: encode={t_enc * 1000:.1f} ms, decode_all={t_dec * 1000:.1f} ms, "
        f"random_access_1_game={t_rand:.3f} ms  |  Roundtrip: 100% EXACT"
    )
    print(f"\nTop {args.top} learned codebook symbols:")
    print(f"  {'ID':>4}  {'Bits':>6}  {'Bits/Act':>8}  {'Prob':>7}  {'Acts':>4}  Action / Combo")
    for sym, label, freq, bits, n_act in pack.codebook_table(args.top):
        prob = freq / PROB_SCALE * 100.0
        print(f"  {sym:>4}  {bits:>6.2f}  {bits / n_act:>8.2f}  {prob:>6.2f}%  {n_act:>4}  {label}")


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="balp", description="Balatro compressed replay pack (.replay) tool")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_pack = sub.add_parser("pack", help="Pack .bal files or directories into a .replay archive")
    p_pack.add_argument("inputs", nargs="+", help=".bal files or directories")
    p_pack.add_argument("-o", "--output", required=True, help="Output .replay file")
    p_pack.add_argument("--max-atomic", type=int, default=320)
    p_pack.add_argument("--max-macros", type=int, default=256)
    p_pack.set_defaults(func=_cmd_pack)

    p_unp = sub.add_parser("unpack", help="Unpack a .replay archive back to .bal files")
    p_unp.add_argument("input", help="Input .replay file")
    p_unp.add_argument("-o", "--output-dir", required=True, help="Output directory")
    p_unp.add_argument("--index", type=int, default=None, help="Unpack only game at this 0-based index")
    p_unp.set_defaults(func=_cmd_unpack)

    p_info = sub.add_parser("info", help="Inspect a .replay archive header & codebook")
    p_info.add_argument("input", help="Input .replay file")
    p_info.add_argument("--top", type=int, default=30)
    p_info.set_defaults(func=_cmd_info)

    p_bench = sub.add_parser("bench", help="Benchmark .replay vs raw/gzip/zstd and verify roundtrip")
    p_bench.add_argument("inputs", nargs="+", help=".bal files or directories")
    p_bench.add_argument("--max-atomic", type=int, default=320)
    p_bench.add_argument("--max-macros", type=int, default=256)
    p_bench.add_argument("--top", type=int, default=25)
    p_bench.set_defaults(func=_cmd_bench)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
