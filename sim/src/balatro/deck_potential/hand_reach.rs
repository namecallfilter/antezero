//! The reach of a poker hand: the exact probability that a uniform draw of
//! a fixed number of cards without replacement from the deck holds it, from
//! the deck's ranks alone.

use super::reach::{Draw, StraightRules};
use crate::data::HandType;
use crate::game::Game;

/// The probability that a draw of `seen` cards (at most the deck) from
/// `game`'s deck (every playing card it owns) holds a hand of type `hand`,
/// with Four Fingers and Shortcut as the jokers have them; Stone cards are
/// drawn but have no rank. The game's own hand size and discards are not
/// read, so the reach measures the deck alone.
///
/// Returns `None` for the hand types whose reach needs suits (Flush,
/// Straight Flush, Flush House, Flush Five), which this scan does not count.
#[must_use]
pub fn hand_reach(game: &Game, hand: HandType, seen: usize) -> Option<f64> {
	let mut counts = [0usize; 13];
	let mut cards = 0;
	for c in game.areas.playing_cards() {
		cards += 1;
		if !c.is_stone() {
			counts[c.rank.index()] += 1;
		}
	}
	let draw = Draw::new(cards, seen);
	let same_rank = || draw.rank_features(&counts);
	Some(match hand {
		HandType::HighCard => 1.0,
		HandType::Pair => same_rank().pair,
		HandType::TwoPair => same_rank().two_pair,
		HandType::ThreeOfAKind => same_rank().trips,
		HandType::FullHouse => same_rank().full_house,
		HandType::FourOfAKind => same_rank().quads,
		HandType::FiveOfAKind => same_rank().five,
		HandType::Straight => {
			let flags = game.areas.eval_flags();
			draw.straight(&counts, StraightRules {
				need: if flags.four_fingers { 4 } else { 5 },
				shortcut: flags.shortcut,
			})
		}
		HandType::Flush | HandType::StraightFlush | HandType::FlushHouse | HandType::FlushFive => {
			return None;
		}
	})
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::data::{Back, Joker, Rank};
	use crate::inject::Inject;
	use crate::num;
	use crate::run::Stake;

	fn fresh(stake: Stake) -> Game {
		Game::new_run("DECKREACH", Back::Yellow, stake)
	}

	#[test]
	fn four_of_a_kind_matches_a_direct_count_and_rises_with_a_thinner_deck() {
		let g = fresh(Stake::White);
		let p = hand_reach(&g, HandType::FourOfAKind, 23).unwrap();
		// 1 - P(no rank has all 4 of its cards among 23 of 52), by
		// inclusion-exclusion over the ranks.
		let choose = |n: u64, k: u64| -> f64 {
			(0..k).fold(1.0, |acc, i| {
				acc * num::float(usize::try_from(n - i).unwrap())
			}) / (1..=k).fold(1.0, |acc, i| acc * num::float(usize::try_from(i).unwrap()))
		};
		let mut none = 0.0;
		for j in 0..=5u64 {
			let sign = if j % 2 == 0 { 1.0 } else { -1.0 };
			none += sign * choose(13, j) * choose(52 - 4 * j, 23 - 4 * j) / choose(52, 23);
		}
		assert!((p - (1.0 - none)).abs() < 1e-12, "{p} vs {}", 1.0 - none);
		let mut thin = fresh(Stake::White);
		thin.areas.deck.retain(|c| c.rank >= Rank::Seven);
		let q = hand_reach(&thin, HandType::FourOfAKind, 23).unwrap();
		assert!(q > p, "{q} <= {p}");
	}

	#[test]
	fn four_fingers_raises_the_straight_reach_and_flushes_are_not_counted() {
		let mut g = fresh(Stake::White);
		let plain = hand_reach(&g, HandType::Straight, 18).unwrap();
		g.inject(Inject::joker(Joker::FourFingers));
		let four = hand_reach(&g, HandType::Straight, 18).unwrap();
		assert!(four > plain && plain > 0.0 && four <= 1.0);
		assert_eq!(hand_reach(&g, HandType::Flush, 18), None);
		assert_eq!(hand_reach(&g, HandType::HighCard, 18), Some(1.0));
	}

	#[test]
	fn the_reach_reads_the_deck_not_the_games_discards_or_stake() {
		let red = Game::new_run("DECKREACH", Back::Red, Stake::White);
		let yellow = fresh(Stake::Gold);
		for hand in [HandType::FourOfAKind, HandType::Straight] {
			assert_eq!(hand_reach(&red, hand, 18), hand_reach(&yellow, hand, 18));
		}
	}
}
