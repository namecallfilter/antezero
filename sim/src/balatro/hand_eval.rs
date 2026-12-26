//! `RLBalatro`'s fast poker-hand classifier (`sel_eval`) and its hand-first
//! `core-then-free` per-pick rule (`CoreCtx`, `core_rule`).

use std::array;
use std::ops::Range;
use std::sync::OnceLock;

use crate::card::{CardMask, HandSort, SuitTest};
use crate::data::{BlindKind, HandType, Joker, Suit};
use crate::game::{Areas, Game, State};
use crate::num;

/// The hand cards an observation has rows for; cards past them cannot be
/// picked.
pub(super) const MAX_HAND: usize = 24;
pub(super) const N_HANDS: usize = 12;
/// The declared "hand" of a plain play: any one to five cards.
pub(super) const HS_ANY: usize = N_HANDS;
/// The length of the hand context that [`BalEnv::write_all_obs`] writes, from
/// which a policy computes the pick masks of the declared-hand plays itself.
///
/// While a hand is being selected, entry `i < 24` describes hand card `i`:
/// its rank id (`2..=14`, `0` for a card without a rank) in bits 0 to 3, the
/// suits it counts as for a flush (Spades, Hearts, Clubs, Diamonds) in bits
/// 4 to 7, bit 8 if it has no rank, bit 9 if it is forced into the selection
/// and bit 10 for every card present. Entry 24 is the number of hand cards,
/// entry 25 is bit 0 for Four Fingers and bit 1 for Shortcut, and entries 28
/// and 29 are the fewest and the most cards the boss lets a play have. A
/// face-down card has no rank and no suit when face-down cards are hidden.
/// In every other state all entries are 0.
///
/// Entries 26, 27, 30 and 31 are unused, as in `RLBalatro`. Bit 3 of entry 25
/// is its "play blocked" flag, which is only set between the events of a
/// draw and so is always 0 here.
///
/// [`BalEnv::write_all_obs`]: super::BalEnv::write_all_obs
pub const HS_CTX: usize = 32;
const CORE_INF: i32 = 64;

/// The rank sets of one [`straight_lut`] mode: bit `r - 2` for rank id `r`.
const RANK_SETS: usize = 1 << 13;
/// The bit of a [`straight_lut`] entry that holds a straight.
const STRAIGHT: u16 = 0x8000;
/// The 13 rank bits of a [`straight_lut`] entry.
const RANKS: u16 = 0x1fff;
/// The number of [`straight_lut`] modes.
const STRAIGHT_MODES: usize = 4;

fn build_straight_lut() -> Vec<[u16; RANK_SETS]> {
	let mut lut = vec![[0u16; RANK_SETS]; STRAIGHT_MODES];
	for (mode, table) in lut.iter_mut().enumerate() {
		let need = if (mode & 2) != 0 { 4 } else { 5 };
		let can_skip = (mode & 1) != 0;
		for (mask, cell) in table.iter_mut().enumerate() {
			let mut len = 0;
			let mut skipped = false;
			let mut straight = false;
			let mut t: u16 = 0;
			for j in 1..=14usize {
				let slot = if j == 1 { 14 } else { j };
				if ((mask >> (slot - 2)) & 1) != 0 {
					len += 1;
					skipped = false;
					t |= 1u16 << (slot - 2);
				} else if can_skip && !skipped && j != 14 {
					skipped = true;
				} else {
					len = 0;
					skipped = false;
					if !straight {
						t = 0;
					}
					if straight {
						break;
					}
				}
				if len >= need {
					straight = true;
				}
			}
			*cell = if straight { t | STRAIGHT } else { 0 };
		}
	}
	lut
}

/// Which sets of ranks hold a straight: four tables, one for each mode
/// `2 * four_fingers + shortcut`, indexed by a rank set with bit `r - 2` for
/// rank id `r` (an Ace is bit 12).
///
/// An entry is 0 if the set holds no straight. Otherwise bit 15 is set and
/// the low 13 bits are the ranks of the straight.
#[inline]
#[must_use]
pub fn straight_lut() -> &'static [[u16; RANK_SETS]] {
	static LUT: OnceLock<Vec<[u16; RANK_SETS]>> = OnceLock::new();
	LUT.get_or_init(build_straight_lut)
}

fn build_straight_mins() -> [Vec<u16>; STRAIGHT_MODES] {
	let mut mins = [const { Vec::new() }; STRAIGHT_MODES];
	for (table, mode_mins) in straight_lut().iter().zip(&mut mins) {
		for (x, &entry) in table.iter().enumerate() {
			if (entry & STRAIGHT) == 0 {
				continue;
			}
			let mut minimal = true;
			for b in 0..13 {
				if ((x >> b) & 1) != 0 && (table[x & !(1usize << b)] & STRAIGHT) != 0 {
					minimal = false;
					break;
				}
			}
			if minimal {
				mode_mins.push(u16::try_from(x).expect("a set of the 13 ranks fits 13 bits"));
			}
		}
	}
	mins
}

/// For each [`straight_lut`] mode, the rank sets that hold a straight and no
/// smaller one.
#[inline]
fn straight_mins() -> &'static [Vec<u16>; STRAIGHT_MODES] {
	static MINS: OnceLock<[Vec<u16>; STRAIGHT_MODES]> = OnceLock::new();
	MINS.get_or_init(build_straight_mins)
}

/// The jokers that change which cards make a hand: Four Fingers (flushes and
/// straights of four cards) and Shortcut (straights with gaps).
#[derive(Clone, Copy, Debug)]
pub(super) struct HandJokers {
	pub(super) four_fingers: bool,
	pub(super) shortcut: bool,
}

impl HandJokers {
	fn of(areas: &Areas) -> HandJokers {
		HandJokers {
			four_fingers: areas.has_joker(Joker::FourFingers),
			shortcut: areas.has_joker(Joker::Shortcut),
		}
	}

	/// The [`straight_lut`] mode of these jokers.
	fn mode(self) -> usize {
		(usize::from(self.four_fingers) << 1) | usize::from(self.shortcut)
	}
}

#[derive(Clone, Copy)]
pub(super) struct SelCtx {
	pub(super) nh: usize,
	rank_bit: [u32; MAX_HAND],
	nominal: [f64; MAX_HAND],
	suit: [u32; 4],
	stone: u32,
	jokers: HandJokers,
	splash: bool,
}

pub(super) fn sel_ctx(areas: &Areas) -> SelCtx {
	let hc = &areas.hand.cards;
	let nh = hc.len().min(MAX_HAND);
	let smeared = areas.smeared();
	let mut x = SelCtx {
		nh,
		rank_bit: [0; MAX_HAND],
		nominal: [0.0; MAX_HAND],
		suit: [0; 4],
		stone: 0,
		jokers: HandJokers::of(areas),
		splash: areas.has_joker(Joker::Splash),
	};
	for (i, cd) in hc.iter().take(nh).enumerate() {
		let stone = cd.is_stone();
		let id = if stone && !cd.vampired {
			0
		} else {
			cd.rank.id()
		};
		x.rank_bit[i] = if (1..=14).contains(&id) {
			1u32 << id
		} else {
			0
		};
		for (q, s) in Suit::ALL.into_iter().enumerate() {
			if cd.is_suit(s, SuitTest::Flush, smeared) {
				x.suit[q] |= 1u32 << i;
			}
		}
		x.nominal[i] = cd.nominal(HandSort::Rank);
		if stone {
			x.stone |= 1u32 << i;
		}
	}
	x
}

fn cards_with_ranks(ctx: &SelCtx, pos: &[usize], rm: u32) -> u32 {
	let mut out = 0u32;
	for &idx in pos {
		if (ctx.rank_bit[idx] & rm) != 0 {
			out |= 1u32 << idx;
		}
	}
	out
}

/// The cards of the hand cards `bits` that score when those `count` cards
/// are played, one bit per hand position.
pub(super) fn sel_eval(ctx: &SelCtx, bits: u32, count: usize) -> u32 {
	if count == 0 {
		return 0;
	}
	let mut pos = [0usize; 5];
	let mut num_pos = 0usize;
	for (slot, idx) in pos.iter_mut().zip(CardMask::from_bits(bits).indices()) {
		*slot = idx;
		num_pos += 1;
	}
	let pos_slice = &pos[..num_pos];
	let (mut s1, mut s2, mut s3, mut s4, mut s5) = (0u32, 0u32, 0u32, 0u32, 0u32);
	for &idx in pos_slice {
		let rb = ctx.rank_bit[idx];
		s5 |= s4 & rb;
		s4 |= s3 & rb;
		s3 |= s2 & rb;
		s2 |= s1 & rb;
		s1 |= rb;
	}
	let (e2, e3, e4, e5) = (s2 & !s3, s3 & !s4, s4 & !s5, s5);
	let n2 = e2.count_ones();
	let (p5, p4, p3, p2) = (e5 != 0, e4 != 0, e3 != 0, e2 != 0);
	let high = |mask: u32| -> u32 { if mask != 0 { 1u32 << mask.ilog2() } else { 0 } };
	let need = if ctx.jokers.four_fingers { 4 } else { 5 };
	let (mut pf, mut ps) = (0u32, 0u32);
	let (mut flush, mut straight) = (false, false);
	if num_pos >= need {
		for &sm in &ctx.suit {
			if num::index((bits & sm).count_ones()) >= need {
				flush = true;
				pf = bits & sm;
				break;
			}
		}
		let st_entry = straight_lut()[ctx.jokers.mode()][num::index((s1 >> 2) & u32::from(RANKS))];
		if (st_entry & STRAIGHT) != 0 {
			straight = true;
			ps = cards_with_ranks(ctx, pos_slice, u32::from(st_entry & RANKS) << 2);
		}
	}
	let r_flags = [
		p5 && flush,
		p3 && p2 && flush,
		p5,
		flush && straight,
		p4 || p5,
		p3 && p2,
		flush,
		straight,
		p3 || p4 || p5,
		n2 == 2 || (p3 && n2 == 1),
		p2 || p3 || p4 || p5,
	];
	let hand = r_flags
		.iter()
		.position(|&flag| flag)
		.map(|i| HandType::ALL[i]);
	let scoring = match hand {
		Some(HandType::FlushFive | HandType::FiveOfAKind) => cards_with_ranks(ctx, pos_slice, e5),
		Some(HandType::FlushHouse | HandType::FullHouse) => {
			cards_with_ranks(ctx, pos_slice, e3 | high(e2))
		}
		Some(HandType::StraightFlush) => pf | ps,
		Some(HandType::FourOfAKind) => cards_with_ranks(ctx, pos_slice, e4),
		Some(HandType::Flush) => pf,
		Some(HandType::Straight) => ps,
		Some(HandType::ThreeOfAKind) => cards_with_ranks(ctx, pos_slice, e3),
		Some(HandType::TwoPair) => cards_with_ranks(ctx, pos_slice, e2),
		Some(HandType::Pair) => cards_with_ranks(ctx, pos_slice, high(e2)),
		Some(HandType::HighCard) | None => {
			let mut best = pos_slice[0];
			for &idx in &pos_slice[1..] {
				if ctx.nominal[idx] > ctx.nominal[best] {
					best = idx;
				}
			}
			1u32 << best
		}
	};
	scoring | if ctx.splash { bits } else { bits & ctx.stone }
}

/// What the per-pick rule reads of the hand being selected.
#[derive(Clone, Debug)]
pub(super) struct CoreCtx {
	pub(super) nh: usize,
	/// A card's rank id less 2, or -1 for a card without a rank.
	pub(super) rank: [i8; MAX_HAND],
	/// The suits a card counts as for a flush, bit `q` for `Suit::ALL[q]`.
	pub(super) suit: [u8; MAX_HAND],
	pub(super) forced: u32,
	pub(super) jokers: HandJokers,
	/// The fewest and the most cards the boss lets a play have.
	pub(super) lo: usize,
	pub(super) hi: usize,
	/// The hand's cards of each rank: `rank_counts[0]` of any suit,
	/// `rank_counts[1 + q]` of suit `q`.
	rank_counts: [[u8; 13]; 5],
	/// The hand's cards of each suit, `q` for `Suit::ALL[q]`.
	suit_counts: [u8; 4],
	root_picks: [OnceLock<Picks>; N_HANDS + 1],
}

/// The context of the hand being selected in `g`, or `None` if no hand is
/// being selected. With `hide`, a face-down card has no rank and no suit.
pub(super) fn core_ctx(g: &Game, hide: bool) -> Option<CoreCtx> {
	if g.flow.state != State::SelectingHand || g.is_terminal() {
		return None;
	}
	let hc = &g.areas.hand.cards;
	let mut x = CoreCtx {
		nh: hc.len().min(MAX_HAND),
		rank: [-1; MAX_HAND],
		suit: [0; MAX_HAND],
		forced: 0,
		jokers: HandJokers::of(&g.areas),
		lo: 1,
		hi: 5,
		rank_counts: [[0; 13]; 5],
		suit_counts: [0; 4],
		root_picks: array::from_fn(|_| OnceLock::new()),
	};
	let smeared = g.areas.smeared();
	for (i, cd) in hc.iter().take(x.nh).enumerate() {
		let stone = cd.is_stone() && !cd.vampired;
		let id = cd.rank.id();
		x.rank[i] = if !stone && (2..=14).contains(&id) {
			(id - 2).cast_signed()
		} else {
			-1
		};
		x.suit[i] = 0;
		for (q, s) in Suit::ALL.into_iter().enumerate() {
			if cd.is_suit(s, SuitTest::Flush, smeared) {
				x.suit[i] |= 1u8 << q;
			}
		}
		if hide && cd.core.face_down {
			x.rank[i] = -1;
			x.suit[i] = 0;
		}
		if cd.forced.is_locked() {
			x.forced |= 1u32 << i;
		}
		for (q, n) in x.suit_counts.iter_mut().enumerate() {
			*n += (x.suit[i] >> q) & 1;
		}
		if let Ok(r) = usize::try_from(x.rank[i]) {
			x.rank_counts[0][r] += 1;
			for q in 0..4 {
				x.rank_counts[1 + q][r] += (x.suit[i] >> q) & 1;
			}
		}
	}
	let lo = if g.blind.active(BlindKind::Psychic) {
		5usize
	} else {
		1usize
	};
	let hi = 5usize;
	let forced_cnt = num::index(x.forced.count_ones());
	if lo.max(forced_cnt).max(1) <= hi.min(x.nh).min(5) {
		x.lo = lo.max(1);
		x.hi = hi.min(5);
	}
	Some(x)
}

struct RuleScratch {
	/// The picked cards of each rank, in the channels of
	/// [`CoreCtx::rank_counts`].
	picked_ranks: [[u8; 13]; 5],
	/// The picked cards of each suit.
	picked_suits: [u8; 4],
	rem_budget: i32,
	cost: i32,
	use_mask: [u16; 5],
	use_suit: u8,
}

impl RuleScratch {
	fn eval_kind(&mut self, x: &CoreCtx, chans: Range<usize>, k: u8) {
		for c in chans {
			for v in 0..13 {
				if x.rank_counts[c][v] < k {
					continue;
				}
				let d = i32::from(k.saturating_sub(self.picked_ranks[c][v]));
				self.cost = self.cost.min(d);
				if d >= 1 && d <= self.rem_budget {
					self.use_mask[c] |= 1u16 << v;
				}
			}
		}
	}

	fn eval_groups(&mut self, x: &CoreCtx, chans: Range<usize>, ka: u8, kb: u8) {
		for c in chans {
			let mut da = [CORE_INF; 13];
			let mut db = [CORE_INF; 13];
			let (mut a1, mut a2, mut b1, mut b2) = (CORE_INF, CORE_INF, CORE_INF, CORE_INF);
			let (mut ia, mut ib) = (None, None);
			for v in 0..13 {
				if x.rank_counts[c][v] >= ka {
					da[v] = i32::from(ka.saturating_sub(self.picked_ranks[c][v]));
				}
				if x.rank_counts[c][v] >= kb {
					db[v] = i32::from(kb.saturating_sub(self.picked_ranks[c][v]));
				}
				if da[v] < a1 {
					a2 = a1;
					a1 = da[v];
					ia = Some(v);
				} else if da[v] < a2 {
					a2 = da[v];
				}
				if db[v] < b1 {
					b2 = b1;
					b1 = db[v];
					ib = Some(v);
				} else if db[v] < b2 {
					b2 = db[v];
				}
			}
			for v in 0..13 {
				let ob = if ib == Some(v) { b2 } else { b1 };
				let oa = if ia == Some(v) { a2 } else { a1 };
				self.cost = self.cost.min(da[v] + ob);
				let w = ((da[v] - 1).max(0) + ob).min((db[v] - 1).max(0) + oa);
				if w < self.rem_budget {
					self.use_mask[c] |= 1u16 << v;
				}
			}
		}
	}

	fn eval_straight(&mut self, x: &CoreCtx) {
		let (pres, have) = (ranks(&self.picked_ranks[0]), ranks(&x.rank_counts[0]));
		for &m in straight_sets(x) {
			if (m & !have) != 0 {
				continue;
			}
			let d = count(m & !pres);
			self.cost = self.cost.min(d);
			if d <= self.rem_budget {
				self.use_mask[0] |= m & !pres;
			}
		}
	}

	/// A straight and a flush among the cards played, as the game finds them:
	/// each on its own. With Four Fingers both take four cards, so one card
	/// of a five-card play may be off suit and one may be off the straight.
	///
	/// For a suit and a straight, each rank of the straight that the
	/// selection lacks costs a card. A card of the suit also counts towards
	/// the flush, and the cards the flush still lacks after those cost one
	/// more each. So a card lowers the cost if it has a missing rank and is
	/// of the suit, or no card of the suit has that rank, or the flush has
	/// cards to spare; and any card of the suit does while the flush lacks
	/// more cards than the missing ranks can give it.
	fn eval_straight_flush(&mut self, x: &CoreCtx) {
		let need: u8 = if x.jokers.four_fingers { 4 } else { 5 };
		let (pres, have) = (ranks(&self.picked_ranks[0]), ranks(&x.rank_counts[0]));
		for q in 0..4 {
			if x.suit_counts[q] < need {
				continue;
			}
			let suited = ranks(&x.rank_counts[1 + q]);
			let lacking = i32::from(need.saturating_sub(self.picked_suits[q]));
			for &m in straight_sets(x) {
				if (m & !have) != 0 {
					continue;
				}
				let missing = m & !pres;
				let spare = count(missing & suited) - lacking;
				let d = count(missing) + (-spare).max(0);
				self.cost = self.cost.min(d);
				if d > self.rem_budget {
					continue;
				}
				self.use_mask[1 + q] |= missing;
				self.use_mask[0] |= if spare > 0 {
					missing
				} else {
					missing & !suited
				};
				if spare < 0 {
					self.use_suit |= 1u8 << q;
				}
			}
		}
	}
}

/// The ranks `counts` has a card of, as a [`straight_lut`] rank set.
fn ranks(counts: &[u8; 13]) -> u16 {
	let mut set = 0u16;
	for (v, &n) in counts.iter().enumerate() {
		if n > 0 {
			set |= 1u16 << v;
		}
	}
	set
}

/// The smallest rank sets that hold a straight under the hand's jokers.
fn straight_sets(x: &CoreCtx) -> &'static [u16] {
	&straight_mins()[x.jokers.mode()]
}

fn count(set: u16) -> i32 {
	set.count_ones().cast_signed()
}

/// The cards a selection may pick next, and whether it may stop: the rule
/// that [`BalEnv::step_select`](super::BalEnv::step_select) checks every pick
/// with.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Picks {
	/// The positions that may be picked next, as a bit set: hand positions,
	/// or joker positions for [`ACT_REORDER_JOKERS`](super::ACT_REORDER_JOKERS).
	pub cards: u32,
	/// Whether the picks may stop with the cards picked so far.
	pub can_stop: bool,
}

/// The rule for declared hand `hand` (a position in `HandType::ALL`, or
/// [`HS_ANY`] for any cards) after the picks `prefix`, forced cards included.
pub(super) fn core_rule(ctx: &CoreCtx, hand: usize, prefix: u32) -> Picks {
	// The context is refreshed after each game action. All root masks are exact.
	if prefix == ctx.forced
		&& let Some(cache) = ctx.root_picks.get(hand)
	{
		return *cache.get_or_init(|| core_rule_uncached(ctx, hand, prefix));
	}
	core_rule_uncached(ctx, hand, prefix)
}

fn core_rule_uncached(ctx: &CoreCtx, hand: usize, prefix: u32) -> Picks {
	let hand = HandType::ALL.get(hand).copied();
	let budget = num::id(ctx.hi);
	let lo = num::id(ctx.lo);
	let num_sel = prefix.count_ones().cast_signed();
	let rem_budget = budget - num_sel;
	let avail = CardMask::first(ctx.nh).bits() & !prefix;
	if rem_budget < 0 || ctx.nh == 0 {
		return Picks::default();
	}
	let mut scratch = RuleScratch {
		picked_ranks: [[0u8; 13]; 5],
		picked_suits: [0u8; 4],
		rem_budget,
		cost: CORE_INF,
		use_mask: [0u16; 5],
		use_suit: 0u8,
	};
	for idx in CardMask::from_bits(prefix).indices() {
		for (q, n) in scratch.picked_suits.iter_mut().enumerate() {
			*n += (ctx.suit[idx] >> q) & 1;
		}
		if let Ok(rk) = usize::try_from(ctx.rank[idx]) {
			scratch.picked_ranks[0][rk] += 1;
			for q in 0..4 {
				scratch.picked_ranks[1 + q][rk] += (ctx.suit[idx] >> q) & 1;
			}
		}
	}
	match hand {
		Some(HandType::FlushFive) => scratch.eval_kind(ctx, 1..5, 5),
		Some(HandType::FlushHouse) => scratch.eval_groups(ctx, 1..5, 3, 2),
		Some(HandType::FiveOfAKind) => scratch.eval_kind(ctx, 0..1, 5),
		Some(HandType::StraightFlush) => scratch.eval_straight_flush(ctx),
		Some(HandType::FourOfAKind) => scratch.eval_kind(ctx, 0..1, 4),
		Some(HandType::FullHouse) => scratch.eval_groups(ctx, 0..1, 3, 2),
		Some(HandType::Flush) => {
			let need: u8 = if ctx.jokers.four_fingers { 4 } else { 5 };
			for q in 0..4 {
				if ctx.suit_counts[q] < need {
					continue;
				}
				let diff = i32::from(need.saturating_sub(scratch.picked_suits[q]));
				scratch.cost = scratch.cost.min(diff);
				if diff >= 1 && diff <= rem_budget {
					scratch.use_suit |= 1u8 << q;
				}
			}
		}
		Some(HandType::Straight) => scratch.eval_straight(ctx),
		Some(HandType::ThreeOfAKind) => scratch.eval_kind(ctx, 0..1, 3),
		Some(HandType::TwoPair) => {
			scratch.eval_groups(ctx, 0..1, 2, 2);
			scratch.eval_kind(ctx, 0..1, 4);
		}
		Some(HandType::Pair) => scratch.eval_kind(ctx, 0..1, 2),
		Some(HandType::HighCard) | None => {
			scratch.cost = i32::from(num_sel < 1);
		}
	}
	scratch.cost = scratch.cost.min(CORE_INF);
	let can_stop = scratch.cost == 0 && num_sel >= lo;
	if rem_budget < 1 || scratch.cost > rem_budget {
		return Picks { cards: 0, can_stop };
	}
	if scratch.cost < rem_budget || matches!(hand, Some(HandType::HighCard) | None) {
		return Picks {
			cards: avail,
			can_stop,
		};
	}
	let mut cards = 0u32;
	for idx in CardMask::from_bits(avail).indices() {
		let mut ok = (ctx.suit[idx] & scratch.use_suit) != 0;
		if let Ok(rk) = usize::try_from(ctx.rank[idx]) {
			ok |= ((scratch.use_mask[0] >> rk) & 1) != 0;
			for q in 0..4 {
				if ok {
					break;
				}
				ok |= ((ctx.suit[idx] >> q) & 1) != 0 && ((scratch.use_mask[1 + q] >> rk) & 1) != 0;
			}
		}
		if ok {
			cards |= 1u32 << idx;
		}
	}
	Picks { cards, can_stop }
}

#[cfg(test)]
mod cache_tests {
	use super::*;
	use crate::card::Forced;
	use crate::data::Back;
	use crate::inject::Inject;
	use crate::{Action, Stake};

	#[test]
	fn cached_root_rules_match_uncached_rules_after_context_changes() {
		for jokers in [false, true] {
			let mut game = Game::new_run("RULECACHE", Back::Red, Stake::White);
			if jokers {
				for joker in [Joker::FourFingers, Joker::Shortcut, Joker::Smeared] {
					game.inject(Inject::joker(joker));
				}
			}
			game.step(Action::SelectBlind).expect("first blind");
			for hidden in [false, true] {
				game.areas.hand.cards[0].core.face_down = hidden;
				for forced in [Forced::No, Forced::Locked { place: 0 }] {
					game.areas.hand.cards[0].forced = forced;
					let ctx = core_ctx(&game, true).expect("round context");
					for hand in 0..=N_HANDS {
						let expected = core_rule_uncached(&ctx, hand, ctx.forced);
						assert_eq!(core_rule(&ctx, hand, ctx.forced), expected);
						assert_eq!(core_rule(&ctx, hand, ctx.forced), expected);
						for prefix in [ctx.forced | 1, ctx.forced | 2, ctx.forced | 3] {
							assert_eq!(
								core_rule(&ctx, hand, prefix),
								core_rule_uncached(&ctx, hand, prefix)
							);
						}
					}
				}
			}
		}
	}
}
