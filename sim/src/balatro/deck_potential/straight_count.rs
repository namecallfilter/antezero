//! The expected number of Straights a round can play: the most disjoint
//! Straights in a uniform draw from the deck, at most one per hand, averaged
//! over a fixed set of sampled draws.
//!
//! The samples come from this module's own generator under a fixed seed and
//! the deck sorted by rank, so the count is a function of the deck's ranks
//! alone and never touches the game's random streams. Under the fixed seed,
//! two decks that differ by a card share most of their samples, which keeps
//! the noise in the change of the count (what deck shaping pays) small.

use std::cell::RefCell;

use super::reach::StraightRules;
use crate::game::Game;

/// The draws averaged.
pub(crate) const SAMPLES: usize = 1024;
/// The generator's seed.
const SEED: u64 = 0x5354_5241_4947_4854;
/// The rank code of a Stone card (no rank).
const STONE: u8 = 13;
/// Power-of-two size of the per-thread direct-mapped cache.
const CACHE_SIZE: usize = 512;

#[derive(Clone, Copy, PartialEq, Eq)]
struct CacheKey {
	counts: [u8; 14],
	seen: u8,
	hands: u8,
	rules: u8,
}

impl CacheKey {
	const EMPTY: Self = Self {
		counts: [0; 14],
		seen: 0,
		hands: 0,
		rules: 0xff,
	};

	fn hash(self) -> usize {
		let mut h: u64 = 0xcbf2_9ce4_8422_2325;
		for &b in &self.counts {
			h = (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
		}
		h = (h ^ u64::from(self.seen)).wrapping_mul(0x0100_0000_01b3);
		h = (h ^ u64::from(self.hands)).wrapping_mul(0x0100_0000_01b3);
		h = (h ^ u64::from(self.rules)).wrapping_mul(0x0100_0000_01b3);
		#[expect(clippy::cast_possible_truncation, reason = "masked to CACHE_SIZE")]
		let idx = ((h ^ (h >> 32)) as usize) & (CACHE_SIZE - 1);
		idx
	}
}

thread_local! {
	static CACHE: RefCell<Box<[(CacheKey, f64); CACHE_SIZE]>> =
		RefCell::new(Box::new([(CacheKey::EMPTY, 0.0); CACHE_SIZE]));
}

/// The expected number of disjoint Straights in a draw of `seen` cards (at
/// most the deck) from `game`'s deck (every playing card it owns), capped at
/// `hands`, with Four Fingers and Shortcut as the jokers have them; Stone
/// cards are drawn but have no rank.
#[must_use]
pub fn straight_count(game: &Game, seen: usize, hands: usize) -> f64 {
	let mut hist = [0u16; 14];
	let mut total_cards = 0usize;
	for c in game.areas.playing_cards() {
		let r = if c.is_stone() {
			usize::from(STONE)
		} else {
			c.rank.index()
		};
		hist[r] += 1;
		total_cards += 1;
	}
	let seen = seen.min(total_cards);
	if hands == 0 || seen == 0 {
		return 0.0;
	}
	let flags = game.areas.eval_flags();
	let rules = StraightRules {
		need: if flags.four_fingers { 4 } else { 5 },
		shortcut: flags.shortcut,
	};
	let rules_bits = u8::from(flags.four_fingers) | (u8::from(flags.shortcut) << 1);

	let cache_key = u8::try_from(seen)
		.ok()
		.zip(u8::try_from(hands).ok())
		.and_then(|(seen_u8, hands_u8)| {
			let mut counts = [0u8; 14];
			for (dst, &src) in counts.iter_mut().zip(&hist) {
				*dst = u8::try_from(src).ok()?;
			}
			Some(CacheKey {
				counts,
				seen: seen_u8,
				hands: hands_u8,
				rules: rules_bits,
			})
		});

	if let Some(key) = cache_key {
		let idx = key.hash();
		let cached = CACHE.with(|cell| {
			let table = cell.borrow();
			(table[idx].0 == key).then_some(table[idx].1)
		});
		if let Some(val) = cached {
			return val;
		}
	}

	let val = if total_cards <= 64 {
		let mut deck = [0u8; 64];
		let mut pos = 0;
		for (r, &n) in hist.iter().enumerate() {
			#[expect(clippy::cast_possible_truncation, reason = "r < 14")]
			let code = r as u8;
			for _ in 0..n {
				deck[pos] = code;
				pos += 1;
			}
		}
		expected_count(&mut deck[..total_cards], rules, seen, hands)
	} else {
		let mut deck = Vec::with_capacity(total_cards);
		for (r, &n) in hist.iter().enumerate() {
			#[expect(clippy::cast_possible_truncation, reason = "r < 14")]
			let code = r as u8;
			deck.resize(deck.len() + usize::from(n), code);
		}
		expected_count(&mut deck, rules, seen, hands)
	};

	if let Some(key) = cache_key {
		let idx = key.hash();
		CACHE.with(|cell| {
			cell.borrow_mut()[idx] = (key, val);
		});
	}
	val
}

/// The mean, over [`SAMPLES`] draws of `seen` cards from `deck`, of the most
/// disjoint straights under `rules` a draw holds, capped at `hands`.
fn expected_count(deck: &mut [u8], rules: StraightRules, seen: usize, hands: usize) -> f64 {
	let seen = seen.min(deck.len());
	if hands == 0 || seen == 0 {
		return 0.0;
	}
	let mut rng = SplitMix(SEED);
	let mut total = 0usize;
	for _ in 0..SAMPLES {
		// A partial Fisher-Yates shuffle: deck[..seen] is the draw.
		for i in 0..seen {
			let j = i + rng.below(deck.len() - i);
			deck.swap(i, j);
		}
		let mut counts = [0u8; 14];
		for &r in &deck[..seen] {
			counts[usize::from(r)] += 1;
		}
		total += pack_straights(&counts, rules, hands);
	}
	#[expect(
		clippy::cast_precision_loss,
		reason = "the totals are at most SAMPLES * hands"
	)]
	let mean = total as f64 / SAMPLES as f64;
	mean
}

/// Disjoint straight packing by left-to-right greedy sweep across Ace splits.
///
/// Splits the Ace count (`counts[12]`) between low-Ace (position 0) and
/// high-Ace (position 13). For `shortcut == false`, greedy interval packing
/// on the resulting linear sequence is exact for both 4- and 5-card straights.
/// For `shortcut == true`, greedy gap-1-before-gap-2 packing avoids the
/// exponential backtracking blowup over 76–128 shortcut patterns.
fn pack_straights(counts: &[u8; 14], rules: StraightRules, cap: usize) -> usize {
	if cap == 0 {
		return 0;
	}
	let c_ace = usize::from(counts[12]);
	let max_low = c_ace.min(cap);
	let need = rules.need;
	let max_gap = if rules.shortcut { 2 } else { 1 };
	let mut best = 0usize;
	for a_low in 0..=max_low {
		let mut arr = [0u8; 14];
		#[expect(clippy::cast_possible_truncation, reason = "a_low <= counts[12]")]
		{
			arr[0] = a_low as u8;
			arr[13] = (c_ace - a_low) as u8;
		}
		arr[1..13].copy_from_slice(&counts[0..12]);
		let mut got = 0usize;
		let mut start = 0usize;
		let last_start = 14 - need;
		while got < cap && start <= last_start {
			if arr[start] == 0 {
				start += 1;
				continue;
			}
			let mut path = [0usize; 5];
			path[0] = start;
			let mut cur = start;
			let mut ok = true;
			for slot in path.iter_mut().take(need).skip(1) {
				let mut nxt = 14;
				for g in 1..=max_gap {
					if cur + g < 14 && arr[cur + g] > 0 {
						nxt = cur + g;
						break;
					}
				}
				if nxt == 14 {
					ok = false;
					break;
				}
				*slot = nxt;
				cur = nxt;
			}
			if ok {
				for &p in &path[..need] {
					arr[p] -= 1;
				}
				got += 1;
			} else {
				start += 1;
			}
		}
		if got > best {
			best = got;
			if best == cap {
				break;
			}
		}
	}
	best
}

/// `SplitMix64`, this module's own generator.
struct SplitMix(u64);

impl SplitMix {
	fn next(&mut self) -> u64 {
		self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
		let mut z = self.0;
		z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
		z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
		z ^ (z >> 31)
	}

	/// A uniform value in `0..n` (`n` > 0), by Lemire's multiply-shift.
	fn below(&mut self, n: usize) -> usize {
		let n = n as u64;
		let wide = u128::from(self.next()) * u128::from(n);
		#[expect(
			clippy::cast_possible_truncation,
			reason = "the high word of a product with n is below n"
		)]
		let v = (wide >> 64) as usize;
		v
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	const PLAIN: StraightRules = StraightRules {
		need: 5,
		shortcut: false,
	};

	fn ref_patterns(rules: StraightRules) -> Vec<u16> {
		fn rank_bit(j: usize) -> u16 {
			if j == 1 || j == 14 { 1 << 12 } else { 1 << (j - 2) }
		}
		fn grow(rules: StraightRules, last: usize, len: usize, mask: u16, out: &mut Vec<u16>) {
			if len == rules.need {
				if !out.contains(&mask) {
					out.push(mask);
				}
				return;
			}
			let gaps: &[usize] = if rules.shortcut { &[1, 2] } else { &[1] };
			for &gap in gaps {
				let j = last + gap;
				if j <= 14 {
					grow(rules, j, len + 1, mask | rank_bit(j), out);
				}
			}
		}
		let mut out = Vec::new();
		for start in 1..=14 {
			grow(rules, start, 1, rank_bit(start), &mut out);
		}
		out
	}

	fn ref_most_disjoint(counts: &mut [u8; 14], open: &[u16], from: usize, cap: usize) -> usize {
		if cap == 0 {
			return 0;
		}
		let mut best = 0;
		for (i, &p) in open.iter().enumerate().skip(from) {
			if (0..13).any(|r| p & (1 << r) != 0 && counts[r] == 0) {
				continue;
			}
			for (r, c) in counts.iter_mut().enumerate().take(13) {
				if p & (1 << r) != 0 {
					*c -= 1;
				}
			}
			best = best.max(1 + ref_most_disjoint(counts, open, i, cap - 1));
			for (r, c) in counts.iter_mut().enumerate().take(13) {
				if p & (1 << r) != 0 {
					*c += 1;
				}
			}
			if best == cap {
				break;
			}
		}
		best
	}

	#[test]
	fn the_packing_counts_disjoint_straights_up_to_the_hands() {
		// Two of each of A..6 hold two disjoint straights (A-5, 2-6).
		let mut counts = [0u8; 14];
		for c in counts.iter_mut().take(5) {
			*c = 2;
		}
		counts[12] = 2;
		assert_eq!(pack_straights(&counts, PLAIN, 4), 2);
		assert_eq!(pack_straights(&counts, PLAIN, 1), 1);
	}

	#[test]
	fn greedy_packing_matches_exact_dfs_without_shortcut() {
		let mut rng = SplitMix(0x1234_5678_9abc_def0);
		for need in [4, 5] {
			let rules = StraightRules {
				need,
				shortcut: false,
			};
			let pats = ref_patterns(rules);
			for _ in 0..500 {
				let mut counts = [0u8; 14];
				let draw = 10 + rng.below(15);
				for _ in 0..draw {
					counts[rng.below(13)] += 1;
				}
				let mut ref_counts = counts;
				let expected = ref_most_disjoint(&mut ref_counts, &pats, 0, 4);
				let got = pack_straights(&counts, rules, 4);
				assert_eq!(got, expected, "need={need}, counts={counts:?}");
			}
		}
	}

	#[test]
	fn a_full_draw_is_exact_and_the_mean_is_deterministic() {
		// Four of each rank: every draw of all 52 holds four disjoint
		// straights (three hands cap it at three).
		let mut deck: Vec<u8> = (0..13).flat_map(|r| [r; 4]).collect();
		assert!((expected_count(&mut deck, PLAIN, 52, 3) - 3.0).abs() < 1e-12);
		let mut a: Vec<u8> = (0..13).flat_map(|r| [r; 4]).collect();
		let mut b = a.clone();
		let x = expected_count(&mut a, PLAIN, 18, 4);
		assert_eq!(x.to_bits(), expected_count(&mut b, PLAIN, 18, 4).to_bits());
		// About 1.38: most draws of 18 hold a Straight, many two.
		assert!(x > 1.0 && x < 2.0, "{x}");
	}
}
