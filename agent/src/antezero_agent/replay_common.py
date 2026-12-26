"""What the two replay archives share: the action lines, the rANS coder and the deck list.

`.replay` (replay_pack.py) and `.rich` (rich_replay.py) use the same coder at different sizes (`Rans`), over their own
symbols. Each keeps its own rounding of counts to table frequencies: the rounding decides the encoded bytes.
"""

from __future__ import annotations

import dataclasses
from bisect import bisect_right
from typing import Sequence

# The 15 simulated decks, in antezero_agent.env.DECKS's order (importing that needs the sim).
DECKS: tuple[str, ...] = (
    "b_red", "b_blue", "b_yellow", "b_green", "b_black", "b_magic", "b_nebula", "b_ghost", "b_abandoned", "b_checkered",
    "b_zodiac", "b_painted", "b_anaglyph", "b_plasma", "b_erratic",
)

# ---------------------------------------------------------------- action lines

# A `.bal` action line is a verb, its slot numbers, and for the mask verbs the hand positions of the chosen cards. The
# order within each tuple is part of the `.replay` format.
VERBS_0 = ("select", "skip", "reroll_boss", "reroll", "end_shop", "cash_out", "skip_pack", "sort_rank", "sort_suit",
           "endless", "dbg_skip_pack")
VERBS_1 = ("buy", "redeem", "open", "sell_joker", "sell_cons")
VERBS_2 = ("move_joker", "move_hand")
VERBS_MASK = ("play", "discard")
VERBS_SLOT_MASK = ("use", "buy_use", "pick")
MASK_VERBS = frozenset(VERBS_MASK + VERBS_SLOT_MASK)
SLOTS = {**dict.fromkeys(VERBS_0 + VERBS_MASK, 0),
         **dict.fromkeys(VERBS_1 + VERBS_SLOT_MASK, 1), **dict.fromkeys(VERBS_2, 2)}


def parse_action(line: str) -> tuple[str, list[int], int] | None:
    """`line` as `(verb, slots, mask of hand positions)`; None if it is not a verb of `SLOTS` with its arguments."""
    verb, *words = line.split()
    n = SLOTS.get(verb)
    if n is None or len(words) < n or (len(words) > n and verb not in MASK_VERBS):
        return None
    nums = [int(w) for w in words]
    mask = 0
    for pos in nums[n:]:
        if pos < 0:
            raise ValueError(f"negative card index: {pos}")
        mask |= 1 << pos
    return verb, nums[:n], mask


def format_action(verb: str, slots: Sequence[int], mask: int = 0) -> str:
    """The action line of `parse_action`'s parts, the hand positions ascending."""
    return " ".join([verb, *map(str, slots), *(str(i) for i in range(mask.bit_length()) if mask >> i & 1)])


# ---------------------------------------------------------------- rANS


class RansTable:
    """Integer frequencies of the symbols `0..n-1`, summing to the coder's scale (make one with `Rans.table`)."""

    __slots__ = ("freqs", "cums")

    def __init__(self, freqs: Sequence[int]) -> None:
        self.freqs = list(freqs)
        self.cums = []
        run = 0
        for f in self.freqs:
            self.cums.append(run)
            run += f


@dataclasses.dataclass(frozen=True)
class Rans:
    """A byte-wise rANS coder: frequencies sum to `1 << prob_bits`, the state stays in `[low, low << 8)`. A stream is
    the final state (big-endian, `state_bytes`), then the renormalisation bytes."""

    prob_bits: int
    low: int

    @property
    def state_bytes(self) -> int:
        return (((self.low << 8) - 1).bit_length() + 7) // 8

    def table(self, freqs: Sequence[int]) -> RansTable:
        if sum(freqs) != 1 << self.prob_bits:
            raise ValueError(f"rANS frequencies must sum to {1 << self.prob_bits}, got {sum(freqs)}")
        return RansTable(freqs)

    def encode(self, steps: Sequence[tuple[int, int]]) -> bytes:
        """The stream that decodes to `steps`, each the `(frequency, cumulative frequency)` of a symbol."""
        bits = self.prob_bits
        x_max = self.low >> bits << 8
        x = self.low
        out = bytearray()
        for f, c in reversed(steps):
            while x >= x_max * f:
                out.append(x & 0xFF)
                x >>= 8
            x = ((x // f) << bits) + x % f + c
        out += x.to_bytes(self.state_bytes, "little")
        out.reverse()
        return bytes(out)


class RansReader:
    """Decodes one stream of the coder `rans`."""

    __slots__ = ("data", "pos", "state", "bits", "low", "slot_mask")

    def __init__(self, rans: Rans, data: bytes | memoryview) -> None:
        self.data = data
        self.pos = rans.state_bytes
        self.state = int.from_bytes(data[: self.pos], "big")
        self.bits = rans.prob_bits
        self.low = rans.low
        self.slot_mask = (1 << rans.prob_bits) - 1

    def get(self, table: RansTable) -> int:
        """The next symbol, coded with `table`."""
        x = self.state
        slot = x & self.slot_mask
        cums = table.cums
        sym = bisect_right(cums, slot) - 1   # a symbol of frequency 0 shares its `cums` entry with the next one
        x = table.freqs[sym] * (x >> self.bits) + slot - cums[sym]
        while x < self.low:
            x = x << 8 | self.data[self.pos]
            self.pos += 1
        self.state = x
        return sym

    def get_bits(self, k: int) -> int:
        """The next `k` raw bits: a symbol of `1 << k` equally frequent ones."""
        x = self.state
        shift = self.bits - k
        slot = x & self.slot_mask
        x = (x >> self.bits << shift) + (slot & (1 << shift) - 1)
        while x < self.low:
            x = x << 8 | self.data[self.pos]
            self.pos += 1
        self.state = x
        return slot >> shift

    def verify_end(self) -> None:
        """Raises ValueError unless the stream was decoded to exactly its end."""
        if self.state != self.low or self.pos != len(self.data):
            raise ValueError(f"rANS decode integrity check failed (state={self.state}, "
                             f"pos={self.pos}/{len(self.data)})")
