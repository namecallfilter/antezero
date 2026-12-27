//! The reach of a poker hand: the exact probability that a uniform draw of
//! a fixed number of cards without replacement from the deck holds it, from
//! the deck's ranks alone.

use super::reach::{Draw, StraightRules};
use crate::data::HandType;
use crate::game::Game;
use crate::num;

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

/// The probability that a draw of `seen` cards (at most the deck) from
/// `game`'s deck holds at least `need` cards of its single most numerous
/// non-Stone rank (Stone cards are drawn but have no rank).
///
/// When `need <= 4` and the deck's base hand size is at least 8 (all 15
/// Balatro decks at Gold stake), discarding 5 non-target cards on every
/// discard while holding up to 3 copies of the dominant rank sees the full
/// `hand_size + 5 * discards` cards, so this is the exact sequential
/// digging probability for that rank.
#[must_use]
pub fn top_rank_reach(game: &Game, need: usize, seen: usize) -> f64 {
	let mut counts = [0usize; 13];
	let mut total = 0;
	for c in game.areas.playing_cards() {
		total += 1;
		if !c.is_stone() {
			counts[c.rank.index()] += 1;
		}
	}
	let copies = counts.into_iter().max().unwrap_or(0);
	hypergeom_at_least(total, copies, seen, need)
}

/// Exact `P(Hypergeom(total, copies, min(seen, total)) >= need)` computed by
/// ratio products (no binomial overflow at any deck size).
fn hypergeom_at_least(total: usize, copies: usize, seen: usize, need: usize) -> f64 {
	if need == 0 {
		return 1.0;
	}
	let seen = seen.min(total);
	if copies < need || seen < need {
		return 0.0;
	}
	let other = total - copies;
	let k_min = seen.saturating_sub(other);
	if k_min >= need {
		return 1.0;
	}
	let mut p = if k_min == 0 {
		let lo = copies.min(seen);
		let hi = copies.max(seen);
		(0..lo).fold(1.0, |acc, j| {
			acc * num::float(total - hi - j) / num::float(total - j)
		})
	} else {
		let undrawn = total - seen;
		(0..undrawn).fold(1.0, |acc, j| {
			acc * num::float(copies - j) / num::float(total - j)
		})
	};
	let mut fail = p;
	for k in k_min..need - 1 {
		let num_term = num::float(copies - k) * num::float(seen - k);
		let den_term = num::float(k + 1) * num::float(other + k + 1 - seen);
		p *= num_term / den_term;
		fail += p;
	}
	(1.0 - fail).clamp(0.0, 1.0)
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

	#[test]
	fn top_rank_reach_is_exact_and_penalises_off_rank_bloat() {
		let g = fresh(Stake::Gold);
		// Standard 52: 4 copies of top rank in 18 draws -> C(4,4)*C(48,14)/C(52,18).
		let exact = (18.0 * 17.0 * 16.0 * 15.0) / (52.0 * 51.0 * 50.0 * 49.0);
		let p = top_rank_reach(&g, 4, 18);
		assert!((p - exact).abs() < 1e-12, "{p} vs {exact}");
		// Small non-zero k_min edge case: total=20, copies=5, seen=18 -> k_min=3, P(X>=4)=1-P(X=3).
		// P(X=3) = C(5,3)*C(15,15)/C(20,18) = 10 / 190.
		let edge = hypergeom_at_least(20, 5, 18, 4);
		assert!((edge - (1.0 - 10.0 / 190.0)).abs() < 1e-12, "{edge}");
		// Guaranteed hit when k_min >= need (total=20, copies=6, seen=18 -> k_min=4).
		assert_eq!(hypergeom_at_least(20, 6, 18, 4), 1.0);
		// Adding an off-rank card to a deck with a dominant rank lowers top_rank_reach.
		let mut stacked = fresh(Stake::Gold);
		let extra_king = *stacked
			.areas
			.deck
			.iter()
			.find(|c| c.rank == Rank::King)
			.unwrap();
		let extra_two = *stacked
			.areas
			.deck
			.iter()
			.find(|c| c.rank == Rank::Two)
			.unwrap();
		stacked.areas.deck.push(extra_king);
		let p_king = top_rank_reach(&stacked, 4, 18);
		assert!(p_king > p, "{p_king} <= {p}");
		stacked.areas.deck.push(extra_two);
		let p_bloated = top_rank_reach(&stacked, 4, 18);
		assert!(p_bloated < p_king, "{p_bloated} >= {p_king}");
	}
}
