//! Deck-fixing metrics: how far a run has reshaped its deck, over every
//! playing card it owns (draw pile, hand, played and discarded cards).
//!
//! Stone cards have no rank or suit, so they are one extra category in all
//! three entropies. Wild cards count under their printed suit.

use crate::data::{Enhancement, Rank, Seal};
use crate::game::Game;
use crate::num;

/// A build-aligned deck-shaping target for specialist training
/// (`BalConfig::deck_target`, paid on new episode highs at round start).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DeckTarget {
	/// Off (default).
	#[default]
	None,
	/// Fraction of playing cards in ranks `2..=5` (Hack / Wee / Fibonacci).
	LowRanks,
	/// `0.5 * frac(Kings) + 0.5 * frac(Steel or Red-Seal Kings)` (Baron / Mime).
	KingsSteel,
	/// Normalized suit concentration `1 - suit_entropy / 2` (Flush / Bloodstone / Ancient).
	Suit,
	/// Best 6-consecutive-rank window share weighted by distinct ranks in the window (Straights).
	Straight,
	/// Normalized rank concentration `1 - rank_entropy / log2(13)` (4oaK / 5oaK).
	FourKind,
	/// Fraction of playing cards with any enhancement, edition, or seal (Hologram / Vampire / Driver's License).
	Enhanced,
}

impl DeckTarget {
	/// Parses a `deck_target` option name.
	///
	/// # Errors
	///
	/// Returns an error naming `s` if it is not a known target.
	pub fn parse(s: &str) -> Result<DeckTarget, String> {
		match s {
			"" | "none" => Ok(DeckTarget::None),
			"low_ranks" => Ok(DeckTarget::LowRanks),
			"kings_steel" => Ok(DeckTarget::KingsSteel),
			"suit" => Ok(DeckTarget::Suit),
			"straight" => Ok(DeckTarget::Straight),
			"four_kind" => Ok(DeckTarget::FourKind),
			"enhanced" => Ok(DeckTarget::Enhanced),
			_ => Err(format!(
				"deck_target must be none|low_ranks|kings_steel|suit|straight|four_kind|enhanced, got {s:?}"
			)),
		}
	}
}

/// The deck-fixing metrics of a game.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DeckMetrics {
	/// Shannon entropy (bits) of the ranks. A standard deck: `log2 13`.
	pub rank_entropy: f64,
	/// Shannon entropy (bits) of the suits. A standard deck: 2.
	pub suit_entropy: f64,
	/// Shannon entropy (bits) of the exact cards, rank and suit (the "idol"
	/// entropy). A standard deck: `log2 52`.
	pub idol_entropy: f64,
	/// The cards still undrawn at the round's last hand if every earlier
	/// hand and discard took 5 cards: `max(0, cards - hand size - 5 *
	/// (hands + discards - 1))`. Only meaningful at a round start, before
	/// anything is played or discarded.
	pub unreachable: f64,
	/// The number of playing cards.
	pub cards: usize,
}

fn entropy(counts: &[u32], n: u32) -> f64 {
	if n == 0 {
		return 0.0;
	}
	let n = f64::from(n);
	counts
		.iter()
		.filter(|&&c| c > 0)
		.map(|&c| {
			let p = f64::from(c) / n;
			-p * p.log2()
		})
		.sum()
}

/// The deck-fixing metrics of `game` now.
#[must_use]
pub fn deck_metrics(game: &Game) -> DeckMetrics {
	const STONE_RANK: usize = 13;
	const STONE_SUIT: usize = 4;
	const STONE_IDOL: usize = 52;
	let areas = &game.areas;
	let mut ranks = [0u32; 14];
	let mut suits = [0u32; 5];
	let mut idol = [0u32; 53];
	let mut n = 0u32;
	for card in areas.playing_cards() {
		if card.enhancement == Enhancement::Stone {
			ranks[STONE_RANK] += 1;
			suits[STONE_SUIT] += 1;
			idol[STONE_IDOL] += 1;
		} else {
			let rank = card.rank.index();
			let suit = card.suit.index();
			ranks[rank] += 1;
			suits[suit] += 1;
			idol[suit * 13 + rank] += 1;
		}
		n += 1;
	}
	let round = &game.round;
	let turns = (round.hands_left + round.hands_played + round.discards_left + round.discards_used
		- 1.0)
		.max(0.0);
	let reach = areas.hand.limit.limit + 5.0 * turns;
	DeckMetrics {
		rank_entropy: entropy(&ranks, n),
		suit_entropy: entropy(&suits, n),
		idol_entropy: entropy(&idol, n),
		unreachable: (f64::from(n) - reach).max(0.0),
		cards: num::index(n),
	}
}

/// Alignment score in `[0.0, 1.0]` of `game`'s deck with `target` (0.0 for
/// [`DeckTarget::None`] or an empty deck).
#[must_use]
pub fn deck_target_score(game: &Game, target: DeckTarget) -> f64 {
	if target == DeckTarget::None {
		return 0.0;
	}
	let mut n = 0u32;
	let mut low = 0u32;
	let mut kings = 0u32;
	let mut steel_kings = 0u32;
	let mut enhanced = 0u32;
	let mut rank_counts = [0u32; 13];
	for c in game.areas.playing_cards() {
		n += 1;
		if c.enhancement != Enhancement::Base || c.core.edition.is_some() || c.seal.is_some() {
			enhanced += 1;
		}
		if c.enhancement == Enhancement::Stone {
			continue;
		}
		rank_counts[c.rank.index()] += 1;
		if matches!(c.rank, Rank::Two | Rank::Three | Rank::Four | Rank::Five) {
			low += 1;
		}
		if c.rank == Rank::King {
			kings += 1;
			if c.enhancement == Enhancement::Steel || c.seal == Some(Seal::Red) {
				steel_kings += 1;
			}
		}
	}
	if n == 0 {
		return 0.0;
	}
	let nf = f64::from(n);
	match target {
		DeckTarget::None => 0.0,
		DeckTarget::LowRanks => f64::from(low) / nf,
		DeckTarget::KingsSteel => f64::midpoint(f64::from(kings), f64::from(steel_kings)) / nf,
		DeckTarget::Suit => (1.0 - deck_metrics(game).suit_entropy / 2.0).clamp(0.0, 1.0),
		DeckTarget::FourKind => {
			(1.0 - deck_metrics(game).rank_entropy / 13_f64.log2()).clamp(0.0, 1.0)
		}
		DeckTarget::Enhanced => f64::from(enhanced) / nf,
		DeckTarget::Straight => {
			// Best 6-consecutive-rank window (including A-2-3-4-5-6, where Ace is index 12).
			let mut best = 0.0_f64;
			for start in 0..9 {
				let mut in_win = 0u32;
				let mut distinct = 0u32;
				for off in 0..6 {
					let idx = if start == 0 && off == 0 {
						12
					} else if start == 0 {
						off - 1
					} else {
						start - 1 + off
					};
					let cnt = rank_counts[idx];
					in_win += cnt;
					if cnt > 0 {
						distinct += 1;
					}
				}
				let score = (f64::from(in_win) / nf) * (f64::from(distinct) / 6.0);
				if score > best {
					best = score;
				}
			}
			best.clamp(0.0, 1.0)
		}
	}
}
