//! The reach of a poker hand: the exact probability that one round's draw
//! (the hand size plus 5 cards per discard, uniformly without replacement)
//! holds it, from the deck's ranks alone.

use super::reach::{Draw, StraightRules};
use crate::data::{BlindKind, HandType, Joker};
use crate::game::Game;
use crate::num;

/// Cards a play or a discard spends.
const CARDS_PER_ACTION: f64 = 5.0;

/// The cards the next round's draw sees from a deck of `cards` cards: the
/// hand size plus 5 per discard. Every play and discard spends 5 cards, so
/// the deck covers `cards / 5` of them; plays come first and discards get
/// what is left. Burglar's round has 3 more hands and no discards. The
/// Manacle's -1 hand size is not counted (it ends with its blind).
fn round_seen(game: &Game, cards: usize) -> usize {
	let round = &game.round;
	let mut hands = 1f64.max(round.base_hands + round.bonus_next_hands);
	let mut discards = 0f64.max(round.base_discards + round.bonus_discards);
	if game.areas.has_joker(Joker::Burglar) {
		hands += 3.0;
		discards = 0.0;
	}
	let actions = num::float(cards.max(1)) / CARDS_PER_ACTION;
	let hands = hands.min(actions);
	let discards = discards.min(actions - hands).max(0.0);
	let manacle = if game.blind.active(BlindKind::Manacle) {
		1.0
	} else {
		0.0
	};
	let hand_size = num::trunc(game.areas.hand.limit.limit + manacle).min(cards);
	(hand_size + num::trunc(CARDS_PER_ACTION * discards)).min(cards)
}

/// The probability that the next round's draw from `game`'s deck (every
/// playing card it owns) holds a hand of type `hand`, with Four Fingers and
/// Shortcut as the jokers have them; Stone cards are drawn but have no rank.
///
/// Returns `None` for the hand types whose reach needs suits (Flush,
/// Straight Flush, Flush House, Flush Five), which this scan does not count.
#[must_use]
pub fn hand_reach(game: &Game, hand: HandType) -> Option<f64> {
	let mut counts = [0usize; 13];
	let mut cards = 0;
	for c in game.areas.playing_cards() {
		cards += 1;
		if !c.is_stone() {
			counts[c.rank.index()] += 1;
		}
	}
	let draw = Draw::new(cards, round_seen(game, cards));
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
	use crate::data::{Back, Rank};
	use crate::inject::Inject;
	use crate::run::Stake;

	fn fresh(stake: Stake) -> Game {
		Game::new_run("DECKREACH", Back::Yellow, stake)
	}

	#[test]
	fn a_white_stake_round_sees_23_cards_and_gold_18() {
		let white = fresh(Stake::White);
		assert_eq!(round_seen(&white, 52), 8 + 5 * 3);
		let gold = fresh(Stake::Gold);
		assert_eq!(round_seen(&gold, 52), 8 + 5 * 2);
		// 20 cards: 4 actions, all of them plays.
		assert_eq!(round_seen(&white, 20), 8);
	}

	#[test]
	fn four_of_a_kind_matches_a_direct_count_and_rises_with_a_thinner_deck() {
		let g = fresh(Stake::White);
		let p = hand_reach(&g, HandType::FourOfAKind).unwrap();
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
		let q = hand_reach(&thin, HandType::FourOfAKind).unwrap();
		assert!(q > p, "{q} <= {p}");
	}

	#[test]
	fn four_fingers_raises_the_straight_reach_and_flushes_are_not_counted() {
		let mut g = fresh(Stake::White);
		let plain = hand_reach(&g, HandType::Straight).unwrap();
		g.inject(Inject::joker(Joker::FourFingers));
		let four = hand_reach(&g, HandType::Straight).unwrap();
		assert!(four > plain && plain > 0.0 && four <= 1.0);
		assert_eq!(hand_reach(&g, HandType::Flush), None);
		assert_eq!(hand_reach(&g, HandType::HighCard), Some(1.0));
	}
}
