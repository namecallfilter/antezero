//! Exact draw probabilities: a uniform draw of `seen` cards without
//! replacement from a deck of `total`, as products of per-group generating
//! polynomials (the multivariate hypergeometric distribution).

use std::mem;

/// A set of deck cards and how many of them the draw must take: from `lo`
/// to `hi`, both inclusive.
#[derive(Clone, Copy, Debug)]
pub(super) struct Group {
	size: usize,
	lo: usize,
	hi: usize,
}

impl Group {
	/// At least `m` of the `size` cards.
	pub(super) fn at_least(size: usize, m: usize) -> Group {
		Group {
			size,
			lo: m,
			hi: size,
		}
	}

	/// Exactly `k` of the `size` cards.
	pub(super) fn exactly(size: usize, k: usize) -> Group {
		Group { size, lo: k, hi: k }
	}

	/// None of the `size` cards.
	pub(super) fn none(size: usize) -> Group {
		Group::exactly(size, 0)
	}
}

/// The poker-hand features of the same-rank counts of a draw.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct RankFeatures {
	pub(super) pair: f64,
	pub(super) two_pair: f64,
	pub(super) trips: f64,
	pub(super) full_house: f64,
	pub(super) quads: f64,
	pub(super) five: f64,
}

/// The same-rank state [`Draw::rank_features`] tracks: ranks with two or
/// more cards (capped at 2), and whether some rank has 3, 4 or 5.
#[derive(Clone, Copy)]
struct SameRank {
	pairs: usize,
	trips: bool,
	quads: bool,
	five: bool,
}

impl SameRank {
	const COUNT: usize = 3 * 2 * 2 * 2;

	fn from_index(s: usize) -> SameRank {
		SameRank {
			pairs: s % 3,
			trips: (s / 3) % 2 == 1,
			quads: (s / 6) % 2 == 1,
			five: s / 12 == 1,
		}
	}

	fn index(self) -> usize {
		self.pairs
			+ 3 * usize::from(self.trips)
			+ 6 * usize::from(self.quads)
			+ 12 * usize::from(self.five)
	}

	/// The state after a rank of which the draw took `k` cards.
	fn after(self, k: usize) -> SameRank {
		SameRank {
			pairs: if k >= 2 {
				(self.pairs + 1).min(2)
			} else {
				self.pairs
			},
			trips: self.trips || k >= 3,
			quads: self.quads || k >= 4,
			five: self.five || k >= 5,
		}
	}
}

/// The straight scan of `get_straight` over the ranks drawn, as
/// [`Draw::straight`] tracks it.
#[derive(Clone, Copy)]
struct Scan {
	length: usize,
	skipped: bool,
	found: bool,
}

impl Scan {
	fn index(self, need: usize) -> usize {
		if self.found {
			return 2 * (need + 1);
		}
		self.length * 2 + usize::from(self.skipped)
	}

	fn from_index(s: usize, need: usize) -> Scan {
		if s == 2 * (need + 1) {
			return Scan {
				length: 0,
				skipped: false,
				found: true,
			};
		}
		Scan {
			length: s / 2,
			skipped: s % 2 == 1,
			found: false,
		}
	}

	/// `get_straight`'s step for scan position `j` (1 is the low Ace, 14
	/// the high one).
	fn after(self, present: bool, j: usize, rules: StraightRules) -> Scan {
		if self.found {
			return self;
		}
		let mut next = self;
		if present {
			next.length += 1;
			next.skipped = false;
		} else if rules.shortcut && !self.skipped && j != 14 {
			next.skipped = true;
		} else {
			next.length = 0;
			next.skipped = false;
		}
		if next.length >= rules.need {
			next.found = true;
			next.length = 0;
			next.skipped = false;
		}
		next
	}
}

/// What a straight needs: `need` ranks (4 with Four Fingers), with one
/// skipped rank allowed between them (Shortcut).
#[derive(Clone, Copy, Debug)]
pub(super) struct StraightRules {
	pub(super) need: usize,
	pub(super) shortcut: bool,
}

/// The binomials of a draw of `seen` cards from `total`.
struct Table {
	/// `binom[n * width + k]` = C(n, k).
	binom: Vec<f64>,
	width: usize,
	total: usize,
	seen: usize,
	/// C(total, seen).
	ways: f64,
}

impl Table {
	/// C(n, k), 0 for k > n.
	fn choose(&self, n: usize, k: usize) -> f64 {
		if k > n {
			0.0
		} else {
			self.binom[n * self.width + k]
		}
	}

	/// `dst += src * g`: the polynomial `src` times group `g`'s generating
	/// polynomial, truncated at the draw size.
	fn convolve_add(&self, src: &[f64], g: Group, dst: &mut [f64]) {
		let hi = g.hi.min(g.size);
		for (j, &a) in src.iter().enumerate() {
			if a == 0.0 {
				continue;
			}
			for k in g.lo..=hi {
				let Some(d) = dst.get_mut(j + k) else { break };
				*d += a * self.choose(g.size, k);
			}
		}
	}

	/// The probability of the polynomial `poly` (coefficient `j`: the ways
	/// to take `j` cards from the constrained groups, `used` cards in all),
	/// with the other cards free.
	fn close(&self, poly: &[f64], used: usize) -> f64 {
		let free = self.total - used;
		let ways: f64 = poly
			.iter()
			.enumerate()
			.map(|(j, &a)| a * self.choose(free, self.seen - j))
			.sum();
		ways / self.ways
	}
}

/// A draw of `seen` cards from `total`, with the binomials it needs.
pub(super) struct Draw {
	table: Table,
}

impl Draw {
	/// A draw of `seen` of `total` cards (`seen` is capped at `total`).
	pub(super) fn new(total: usize, seen: usize) -> Draw {
		let seen = seen.min(total);
		let width = total + 1;
		let mut binom = vec![0.0; width * width];
		for n in 0..=total {
			binom[n * width] = 1.0;
			for k in 1..=n {
				binom[n * width + k] = binom[(n - 1) * width + k - 1] + binom[(n - 1) * width + k];
			}
		}
		let ways = binom[total * width + seen];
		Draw {
			table: Table {
				binom,
				width,
				total,
				seen,
				ways,
			},
		}
	}

	/// The same-rank features of a draw from the cards with `counts[r]`
	/// cards of rank `r` (the rest of the deck free).
	pub(super) fn rank_features(&self, counts: &[usize; 13]) -> RankFeatures {
		let width = self.table.seen + 1;
		let mut dp = vec![0.0; SameRank::COUNT * width];
		let mut next = vec![0.0; SameRank::COUNT * width];
		dp[0] = 1.0;
		for &n in counts {
			next.fill(0.0);
			for s in 0..SameRank::COUNT {
				let from = SameRank::from_index(s);
				let src = &dp[s * width..(s + 1) * width];
				for k in 0..=n.min(self.table.seen) {
					let t = from.after(k).index();
					self.table.convolve_add(
						src,
						Group::exactly(n, k),
						&mut next[t * width..(t + 1) * width],
					);
				}
			}
			mem::swap(&mut dp, &mut next);
		}
		let used: usize = counts.iter().sum();
		let mut out = RankFeatures::default();
		for s in 0..SameRank::COUNT {
			let p = self.table.close(&dp[s * width..(s + 1) * width], used);
			let st = SameRank::from_index(s);
			if st.pairs >= 1 {
				out.pair += p;
			}
			if st.pairs >= 2 {
				out.two_pair += p;
			}
			if st.trips {
				out.trips += p;
				if st.pairs >= 2 {
					out.full_house += p;
				}
			}
			if st.quads {
				out.quads += p;
			}
			if st.five {
				out.five += p;
			}
		}
		out
	}

	/// The probability that the ranks drawn (`counts[r]` cards of rank `r`
	/// in [`Rank::ALL`](crate::data::Rank::ALL) order) hold a straight.
	pub(super) fn straight(&self, counts: &[usize; 13], rules: StraightRules) -> f64 {
		const ACE: usize = 12;
		let width = self.table.seen + 1;
		let states = 2 * (rules.need + 1) + 1;
		let used: usize = counts.iter().sum();
		let mut total = 0.0;
		for ace in [false, true] {
			let ace_group = if ace {
				Group::at_least(counts[ACE], 1)
			} else {
				Group::none(counts[ACE])
			};
			let mut dp = vec![0.0; states * width];
			let mut next = vec![0.0; states * width];
			let s0 = Scan {
				length: 0,
				skipped: false,
				found: false,
			};
			let start = &mut dp[s0.index(rules.need) * width..][..width];
			for (k, a) in start.iter_mut().enumerate() {
				if (ace_group.lo..=ace_group.hi).contains(&k) {
					*a = self.table.choose(ace_group.size, k);
				}
			}
			for j in 1..=14 {
				next.fill(0.0);
				for s in 0..states {
					let from = Scan::from_index(s, rules.need);
					let src = &dp[s * width..(s + 1) * width];
					if src.iter().all(|&a| a == 0.0) {
						continue;
					}
					if j == 1 || j == 14 {
						let t = from.after(ace, j, rules).index(rules.need);
						for (d, &a) in next[t * width..(t + 1) * width].iter_mut().zip(src) {
							*d += a;
						}
						continue;
					}
					let n = counts[j - 2];
					for present in [false, true] {
						let g = if present {
							Group::at_least(n, 1)
						} else {
							Group::none(n)
						};
						let t = from.after(present, j, rules).index(rules.need);
						self.table
							.convolve_add(src, g, &mut next[t * width..(t + 1) * width]);
					}
				}
				mem::swap(&mut dp, &mut next);
			}
			let found = Scan {
				length: 0,
				skipped: false,
				found: true,
			}
			.index(rules.need);
			total += self
				.table
				.close(&dp[found * width..(found + 1) * width], used);
		}
		total
	}
}

#[cfg(test)]
mod tests {
	use std::array;

	use super::*;

	fn standard() -> [usize; 13] {
		[4; 13]
	}

	#[test]
	fn five_cards_from_a_standard_deck_match_the_poker_odds() {
		let d = Draw::new(52, 5);
		let f = d.rank_features(&standard());
		// P(at least a pair) in 5 cards = 1 - P(all distinct ranks).
		let distinct = 13.0 * 12.0 * 11.0 * 10.0 * 9.0 / 120.0 * 1024.0 / 2_598_960.0;
		assert!((f.pair - (1.0 - distinct)).abs() < 1e-12);
		// Four of a kind: 624 hands.
		assert!((f.quads - 624.0 / 2_598_960.0).abs() < 1e-12);
		// Full house: 3744 hands.
		assert!((f.full_house - 3744.0 / 2_598_960.0).abs() < 1e-12);
		// Straight ranks (incl. straight flushes): 10 * 4^5 hands.
		let s = d.straight(&standard(), StraightRules {
			need: 5,
			shortcut: false,
		});
		assert!((s - 10240.0 / 2_598_960.0).abs() < 1e-12);
	}

	/// Whether a deck of one card of each rank in `mask` (bit `i`:
	/// `Rank::ALL[i]`) holds a straight when the whole deck is drawn.
	fn holds(rules: StraightRules, mask: u16) -> bool {
		let counts: [usize; 13] = array::from_fn(|i| usize::from(mask & (1 << i) != 0));
		let total: usize = counts.iter().sum();
		let p = Draw::new(total, total).straight(&counts, rules);
		assert!(
			p.abs() < 1e-12 || (p - 1.0).abs() < 1e-12,
			"a full draw is certain: {p}"
		);
		p > 0.5
	}

	#[test]
	fn the_straight_rules_find_gapped_and_short_straights() {
		let plain = StraightRules {
			need: 5,
			shortcut: false,
		};
		let short = StraightRules {
			need: 5,
			shortcut: true,
		};
		// A 2 3 4 5 (bits 12, 0..=3).
		assert!(holds(plain, 0b1_0000_0000_1111));
		// 2 4 6 8 10 (bits 0, 2, 4, 6, 8).
		assert!(!holds(plain, 0b1_0101_0101));
		assert!(holds(short, 0b1_0101_0101));
		let four = StraightRules {
			need: 4,
			shortcut: false,
		};
		assert!(holds(four, 0b1111));
	}

	#[test]
	fn drawing_the_whole_deck_reaches_everything_it_holds() {
		let d = Draw::new(52, 60);
		let f = d.rank_features(&standard());
		assert!((f.quads - 1.0).abs() < 1e-12);
		assert!(f.five.abs() < 1e-12);
	}
}
