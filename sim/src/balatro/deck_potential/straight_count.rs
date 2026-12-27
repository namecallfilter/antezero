//! The expected number of Straights a round can play: the most disjoint
//! Straights in a uniform draw from the deck, at most one per hand, averaged
//! over a fixed set of sampled draws.
//!
//! The samples come from this module's own generator under a fixed seed and
//! the deck sorted by rank, so the count is a function of the deck's ranks
//! alone and never touches the game's random streams. Under the fixed seed,
//! two decks that differ by a card share most of their samples, which keeps
//! the noise in the change of the count (what deck shaping pays) small.

use super::reach::StraightRules;
use crate::game::Game;

/// The draws averaged.
pub(crate) const SAMPLES: usize = 1024;
/// The generator's seed.
const SEED: u64 = 0x5354_5241_4947_4854;
/// The rank code of a Stone card (no rank).
const STONE: u8 = 13;

/// The expected number of disjoint Straights in a draw of `seen` cards (at
/// most the deck) from `game`'s deck (every playing card it owns), capped at
/// `hands`, with Four Fingers and Shortcut as the jokers have them; Stone
/// cards are drawn but have no rank.
#[must_use]
pub fn straight_count(game: &Game, seen: usize, hands: usize) -> f64 {
	let mut deck: Vec<u8> = game
		.areas
		.playing_cards()
		.map(|c| {
			if c.is_stone() {
				STONE
			} else {
				u8::try_from(c.rank.index()).unwrap_or(STONE)
			}
		})
		.collect();
	deck.sort_unstable();
	let flags = game.areas.eval_flags();
	let patterns = patterns(StraightRules {
		need: if flags.four_fingers { 4 } else { 5 },
		shortcut: flags.shortcut,
	});
	expected_count(&mut deck, &patterns, seen, hands)
}

/// The mean, over [`SAMPLES`] draws of `seen` cards from `deck`, of the most
/// disjoint `patterns` a draw holds, capped at `hands`.
fn expected_count(deck: &mut [u8], patterns: &[u16], seen: usize, hands: usize) -> f64 {
	let seen = seen.min(deck.len());
	if hands == 0 || seen == 0 || patterns.is_empty() {
		return 0.0;
	}
	let mut rng = SplitMix(SEED);
	let mut total = 0usize;
	let mut open = Vec::with_capacity(patterns.len());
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
		let present = (0..13).fold(0u16, |m, r| if counts[r] > 0 { m | (1 << r) } else { m });
		open.clear();
		open.extend(patterns.iter().copied().filter(|&p| p & present == p));
		total += most_disjoint(&mut counts, &open, 0, hands);
	}
	#[expect(
		clippy::cast_precision_loss,
		reason = "the totals are at most SAMPLES * hands"
	)]
	let mean = total as f64 / SAMPLES as f64;
	mean
}

/// The most of `open[from..]` (each usable again) that `counts` holds
/// disjointly, up to `cap`.
fn most_disjoint(counts: &mut [u8; 14], open: &[u16], from: usize, cap: usize) -> usize {
	if cap == 0 {
		return 0;
	}
	let mut best = 0;
	for (i, &p) in open.iter().enumerate().skip(from) {
		if (0..13).any(|r| p & (1 << r) != 0 && counts[r] == 0) {
			continue;
		}
		take(counts, p, false);
		best = best.max(1 + most_disjoint(counts, open, i, cap - 1));
		take(counts, p, true);
		if best == cap {
			break;
		}
	}
	best
}

/// Takes (or with `back`, returns) one card of each rank of pattern `p`.
fn take(counts: &mut [u8; 14], p: u16, back: bool) {
	for (r, c) in counts.iter_mut().enumerate().take(13) {
		if p & (1 << r) != 0 {
			*c = if back { *c + 1 } else { *c - 1 };
		}
	}
}

/// Every set of ranks (bit `r` for rank index `r`, the Ace 12) that is a
/// minimal Straight under `rules`: `need` scan positions (1 is the low Ace,
/// 14 the high one, `j` in 2..=13 rank index `j - 2`) with gaps of 1, or
/// of 2 with Shortcut.
fn patterns(rules: StraightRules) -> Vec<u16> {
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

/// The rank bit of scan position `j`.
fn rank_bit(j: usize) -> u16 {
	if j == 1 || j == 14 {
		1 << 12
	} else {
		1 << (j - 2)
	}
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

	#[test]
	fn the_plain_patterns_are_the_ten_straights() {
		let p = patterns(PLAIN);
		assert_eq!(p.len(), 10);
		// A 2 3 4 5 and 10 J Q K A.
		assert!(p.contains(&0b1_0000_0000_1111));
		assert!(p.contains(&0b1_1111_0000_0000));
		let short = patterns(StraightRules {
			need: 5,
			shortcut: true,
		});
		assert!(short.contains(&0b1_0101_0101), "2 4 6 8 10");
		let four = patterns(StraightRules {
			need: 4,
			shortcut: false,
		});
		assert_eq!(four.len(), 11);
	}

	#[test]
	fn the_packing_counts_disjoint_straights_up_to_the_hands() {
		let open = patterns(PLAIN);
		// Two of each of A..6 hold two disjoint straights (A-5, 2-6).
		let mut counts = [0u8; 14];
		for c in counts.iter_mut().take(5) {
			*c = 2;
		}
		counts[12] = 2;
		assert_eq!(most_disjoint(&mut counts, &open, 0, 4), 2);
		assert_eq!(most_disjoint(&mut counts, &open, 0, 1), 1);
		assert_eq!(counts[0], 2, "the counts are restored");
	}

	#[test]
	fn a_full_draw_is_exact_and_the_mean_is_deterministic() {
		// Four of each rank: every draw of all 52 holds four disjoint
		// straights (three hands cap it at three).
		let mut deck: Vec<u8> = (0..13).flat_map(|r| [r; 4]).collect();
		let open = patterns(PLAIN);
		assert!((expected_count(&mut deck, &open, 52, 3) - 3.0).abs() < 1e-12);
		let mut a: Vec<u8> = (0..13).flat_map(|r| [r; 4]).collect();
		let mut b = a.clone();
		let x = expected_count(&mut a, &open, 18, 4);
		assert_eq!(x.to_bits(), expected_count(&mut b, &open, 18, 4).to_bits());
		// About 1.38: most draws of 18 hold a Straight, many two.
		assert!(x > 1.0 && x < 2.0, "{x}");
	}
}
