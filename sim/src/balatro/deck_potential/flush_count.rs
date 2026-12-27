//! The expected number of Flushes of the target suit a round can play: exact
//! dynamic programming over sequential Balatro play and digging under the
//! deck's base Gold round (`hand_size`, `hands`, `discards`), holding target
//! cards (up to `need - 1`), discarding up to 5 non-target cards while
//! discards remain, playing `need` target cards whenever a Flush is in hand,
//! and digging with up to 5 non-target cards once discards are spent.

use std::cell::RefCell;
use std::collections::HashMap;

use crate::card::SuitTest;
use crate::data::{Joker, Suit};
use crate::game::Game;
use crate::num;
use crate::run::{Setup, Stake};

/// Power-of-two size of the per-thread direct-mapped cache.
const CACHE_SIZE: usize = 1024;

#[derive(Clone, Copy, PartialEq, Eq)]
struct CacheKey {
	total: u16,
	copies: u16,
	hand_size: u8,
	hands: u8,
	discards: u8,
	need: u8,
}

impl CacheKey {
	const EMPTY: Self = Self {
		total: 0,
		copies: 0,
		hand_size: 0,
		hands: 0,
		discards: 0,
		need: 0,
	};

	fn hash(self) -> usize {
		let mut h: u64 = 0xcbf2_9ce4_8422_2325;
		for b in [
			u64::from(self.total),
			u64::from(self.copies),
			u64::from(self.hand_size),
			u64::from(self.hands),
			u64::from(self.discards),
			u64::from(self.need),
		] {
			h = (h ^ b).wrapping_mul(0x0100_0000_01b3);
		}
		#[expect(clippy::cast_possible_truncation, reason = "masked to CACHE_SIZE")]
		let idx = ((h ^ (h >> 32)) as usize) & (CACHE_SIZE - 1);
		idx
	}
}

thread_local! {
	static CACHE: RefCell<Box<[(CacheKey, f64); CACHE_SIZE]>> =
		RefCell::new(Box::new([(CacheKey::EMPTY, 0.0); CACHE_SIZE]));
}

/// Exact `Hypergeom(n_cards, k_good, draw)` PMF values `(k, prob)` written
/// into `out`, computed by ratio products with no binomial overflow.
fn hypergeom_pmf(n_cards: usize, k_good: usize, draw: usize, out: &mut Vec<(usize, f64)>) {
	out.clear();
	let draw = draw.min(n_cards);
	let other = n_cards - k_good;
	let k_min = draw.saturating_sub(other);
	let k_max = k_good.min(draw);
	let mut p = if k_min == 0 {
		let lo = k_good.min(draw);
		let hi = k_good.max(draw);
		(0..lo).fold(1.0, |acc, j| {
			acc * num::float(n_cards - hi - j) / num::float(n_cards - j)
		})
	} else {
		let undrawn = n_cards - draw;
		(0..undrawn).fold(1.0, |acc, j| {
			acc * num::float(k_good - j) / num::float(n_cards - j)
		})
	};
	for k in k_min..=k_max {
		if k > k_min {
			p *= num::float(k_good - (k - 1)) * num::float(draw - (k - 1))
				/ (num::float(k) * num::float((other + k) - draw));
		}
		out.push((k, p));
	}
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct State {
	ht: u16,
	ho: u16,
	dt: u16,
	do_: u16,
	h_left: u8,
	d_left: u8,
}

#[derive(Clone, Copy)]
struct RoundRules {
	hand_size: usize,
	need: usize,
}

fn draw_and_solve(s: State, rules: RoundRules, memo: &mut HashMap<State, f64>) -> f64 {
	let (nh_t, nh_o, dt, do_) = (
		usize::from(s.ht),
		usize::from(s.ho),
		usize::from(s.dt),
		usize::from(s.do_),
	);
	let rem = dt + do_;
	let draw = rules.hand_size.saturating_sub(nh_t + nh_o).min(rem);
	if draw == 0 {
		return solve_ev(s, rules, memo);
	}
	let mut pmf = Vec::with_capacity(draw + 1);
	hypergeom_pmf(rem, dt, draw, &mut pmf);
	let mut total = 0.0;
	for (k, p) in pmf {
		let next = State {
			ht: u16::try_from(nh_t + k).unwrap_or(u16::MAX),
			ho: u16::try_from(nh_o + (draw - k)).unwrap_or(u16::MAX),
			dt: u16::try_from(dt - k).unwrap_or(u16::MAX),
			do_: u16::try_from(do_ - (draw - k)).unwrap_or(u16::MAX),
			h_left: s.h_left,
			d_left: s.d_left,
		};
		total += p * solve_ev(next, rules, memo);
	}
	total
}

fn solve_ev(s: State, rules: RoundRules, memo: &mut HashMap<State, f64>) -> f64 {
	let (ht, ho, dt, do_) = (
		usize::from(s.ht),
		usize::from(s.ho),
		usize::from(s.dt),
		usize::from(s.do_),
	);
	let (h_left, d_left) = (usize::from(s.h_left), usize::from(s.d_left));
	if h_left == 0 || ht + ho == 0 || ht + dt < rules.need {
		return 0.0;
	}
	if let Some(&v) = memo.get(&s) {
		return v;
	}

	let ans = if ht >= rules.need {
		// Play `need` target-suit cards for a Flush and refill the hand.
		let next = State {
			ht: u16::try_from(ht - rules.need).unwrap_or(u16::MAX),
			h_left: s.h_left - 1,
			..s
		};
		1.0 + draw_and_solve(next, rules, memo)
	} else {
		// Dig: discard (or play as a dig hand once discards are gone) up to 5 non-target cards.
		let throw = ho.min(5);
		if throw == 0 || dt + do_ == 0 {
			0.0
		} else if d_left > 0 {
			let next = State {
				ho: u16::try_from(ho - throw).unwrap_or(u16::MAX),
				d_left: s.d_left - 1,
				..s
			};
			draw_and_solve(next, rules, memo)
		} else if h_left <= 1 {
			0.0
		} else {
			let next = State {
				ho: u16::try_from(ho - throw).unwrap_or(u16::MAX),
				h_left: s.h_left - 1,
				d_left: 0,
				..s
			};
			draw_and_solve(next, rules, memo)
		}
	};

	memo.insert(s, ans);
	ans
}

/// Exact expected number of Flushes of a single target suit with `copies` out
/// of `total` cards in a round with `(hand_size, hands, discards)` and
/// `need` cards per Flush.
#[must_use]
pub fn flush_count_exact(
	total: usize,
	copies: usize,
	hand_size: usize,
	hands: usize,
	discards: usize,
	need: usize,
) -> f64 {
	if hands == 0 || total == 0 || copies < need || hand_size < need || need == 0 {
		return 0.0;
	}
	let copies = copies.min(total);
	if copies == total {
		return num::float(hands.min(total / need));
	}

	let key = CacheKey {
		total: u16::try_from(total).unwrap_or(u16::MAX),
		copies: u16::try_from(copies).unwrap_or(u16::MAX),
		hand_size: u8::try_from(hand_size).unwrap_or(u8::MAX),
		hands: u8::try_from(hands).unwrap_or(u8::MAX),
		discards: u8::try_from(discards).unwrap_or(u8::MAX),
		need: u8::try_from(need).unwrap_or(u8::MAX),
	};
	let cacheable = usize::from(key.total) == total
		&& usize::from(key.copies) == copies
		&& usize::from(key.hand_size) == hand_size
		&& usize::from(key.hands) == hands
		&& usize::from(key.discards) == discards
		&& usize::from(key.need) == need;
	let slot = key.hash();
	if cacheable
		&& let Some(hit) = CACHE.with(|c| {
			let (k, v) = c.borrow()[slot];
			(k == key).then_some(v)
		}) {
		return hit;
	}

	let rules = RoundRules { hand_size, need };
	let mut memo = HashMap::with_capacity(768);
	let init = State {
		ht: 0,
		ho: 0,
		dt: key.copies,
		do_: u16::try_from(total - copies).unwrap_or(u16::MAX),
		h_left: key.hands,
		d_left: key.discards,
	};
	let ans = draw_and_solve(init, rules, &mut memo);

	if cacheable {
		CACHE.with(|c| c.borrow_mut()[slot] = (key, ans));
	}
	ans
}

/// The expected number of target-suit Flushes in `game`'s base Gold round
/// (`hand_size`, `hands`, `discards` from the deck's back at Gold stake),
/// with Smeared Joker, Four Fingers, Wild cards, Stone cards, and held suit
/// jokers (Bloodstone, Arrowhead, Onyx Agate, Rough Gem, Blackboard; falling
/// back to the top suit when none or Ancient Joker is held).
#[must_use]
pub fn flush_count(game: &Game) -> f64 {
	let areas = &game.areas;
	let total = areas.playing_card_count();
	if total == 0 {
		return 0.0;
	}
	let smeared = areas.smeared();
	let need = if areas.eval_flags().four_fingers {
		4
	} else {
		5
	};
	let count_suit = |suit: Suit| {
		areas
			.playing_cards()
			.filter(|c| c.is_suit(suit, SuitTest::Flush, smeared))
			.count()
	};
	let held: [(Joker, &[Suit]); 5] = [
		(Joker::Bloodstone, &[Suit::Hearts]),
		(Joker::Arrowhead, &[Suit::Spades]),
		(Joker::OnyxAgate, &[Suit::Clubs]),
		(Joker::RoughGem, &[Suit::Diamonds]),
		(Joker::Blackboard, &[Suit::Spades, Suit::Clubs]),
	];
	let mut best: Option<usize> = None;
	for (joker, suits) in held {
		if areas.has_joker(joker) {
			for &s in suits {
				best = best.max(Some(count_suit(s)));
			}
		}
	}
	if best.is_none() || areas.has_joker(Joker::Ancient) {
		let top = Suit::ALL.iter().map(|&s| count_suit(s)).max();
		best = best.max(top);
	}
	let copies = best.unwrap_or(0);
	let p = Setup::new(game.setup.back, Stake::Gold).starting_params;
	let hand_size = num::trunc(p.hand_size);
	let hands = num::trunc(p.hands).max(1);
	let discards = num::trunc(p.discards);
	flush_count_exact(total, copies, hand_size, hands, discards, need)
}
