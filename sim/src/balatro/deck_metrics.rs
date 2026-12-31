//! Deck-fixing metrics: how far a run has reshaped its deck, over every
//! playing card it owns (draw pile, hand, played and discarded cards).
//!
//! Stone cards have no rank or suit, so they are one extra category in all
//! three entropies. Wild cards count under their printed suit.

use super::deck_potential::{flush_count, hand_reach, straight_count, top_rank_reach};
use crate::card::{PlayingCard, SuitTest};
use crate::data::{Enhancement, HandType, Joker, Rank, Seal, Suit};
use crate::game::Game;
use crate::num;
use crate::run::{Setup, Stake};

/// A deck's base round at Gold stake, from the deck's and the stake's rules
/// alone: what the reach targets draw, whatever the run has bought or
/// gained since (vouchers, Juggler, Drunkard, Burglar, ...).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BaseRound {
	/// The hand size plus 5 cards per discard (18 for most decks, 23 for
	/// Red, 20 for Painted).
	pub draw: usize,
	/// The hands (4 for most decks, 5 for Blue, 3 for Black).
	pub hands: usize,
}

/// The base round at Gold stake of a run on `game`'s deck.
#[must_use]
pub fn base_round(game: &Game) -> BaseRound {
	let p = Setup::new(game.setup.back, Stake::Gold).starting_params;
	// `trunc` takes a negative count to 0.
	BaseRound {
		draw: num::trunc(p.hand_size) + 5 * num::trunc(p.discards),
		hands: num::trunc(p.hands).max(1),
	}
}

/// Calibrated `p99` good values for the three [`DeckTarget::BigHand`]
/// branches (`flush_count`, `four_kind_dig`, `straight`) from
/// `agent/configs/experts/deck_phi_calibration.json`.
pub(super) const BIG_HAND_GOOD: [f64; 3] = [4.0, 1.0, 0.842_466];

/// The fresh-deck Gold-stake baselines of the three [`DeckTarget::BigHand`]
/// branches (`flush_count`, `four_kind_dig`, `straight`) for `game`'s deck.
#[must_use]
pub(super) fn big_hand_vanilla(game: &Game) -> [f64; 3] {
	let fresh = Game::new_run(game.rng.seed(), game.setup.back, Stake::Gold);
	[
		deck_target_score(&fresh, DeckTarget::FlushCount),
		deck_target_score(&fresh, DeckTarget::FourKindDig),
		deck_target_score(&fresh, DeckTarget::Straight),
	]
}

/// Evaluates [`DeckTarget::BigHand`] given precomputed fresh-deck branch
/// baselines `vanilla` (`[flush_count, four_kind_dig, straight]`): the max
/// of each branch's normalized `[0, 1]` progress toward [`BIG_HAND_GOOD`].
#[must_use]
pub(super) fn big_hand_score_with_vanilla(game: &Game, vanilla: [f64; 3]) -> f64 {
	let norm = |score: f64, v: f64, good: f64| -> f64 {
		if good <= v {
			0.0
		} else {
			((score - v) / (good - v)).clamp(0.0, 1.0)
		}
	};
	let p_flush = norm(
		deck_target_score(game, DeckTarget::FlushCount),
		vanilla[0],
		BIG_HAND_GOOD[0],
	);
	let p_4oak = norm(
		deck_target_score(game, DeckTarget::FourKindDig),
		vanilla[1],
		BIG_HAND_GOOD[1],
	);
	let p_str = norm(
		deck_target_score(game, DeckTarget::Straight),
		vanilla[2],
		BIG_HAND_GOOD[2],
	);
	p_flush.max(p_4oak).max(p_str)
}

/// The score of `target` on a fresh deck of `game`'s kind (its back and
/// seed, so an Erratic deck is its own) at Gold stake: where deck shaping
/// counts from.
#[must_use]
pub fn deck_target_vanilla(game: &Game, target: DeckTarget) -> f64 {
	if matches!(target, DeckTarget::BigHand | DeckTarget::Thin) {
		return 0.0;
	}
	let fresh = Game::new_run(game.rng.seed(), game.setup.back, Stake::Gold);
	deck_target_score(&fresh, target)
}

/// A build-aligned deck-shaping target for specialist training
/// (`BalConfig::deck_target`): paid on new episode highs at round start
/// (`BalConfig::reward_deck_target`), or as a potential whose changes are
/// paid and kept only on a win (`BalConfig::reward_deck_beta`).
///
/// "Held" below means a joker in the joker area that is not debuffed.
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
	/// The probability that the deck's [`BaseRound`] draw holds a Four of a
	/// Kind (see [`hand_reach`]).
	FourKindReach,
	/// The exact sequential probability of digging a Four of a Kind of the
	/// deck's single most numerous rank in its [`BaseRound`] draw
	/// (see [`top_rank_reach`]).
	FourKindDig,
	/// The probability that the deck's [`BaseRound`] draw holds a Straight,
	/// with Four Fingers and Shortcut as held (see [`hand_reach`]).
	StraightReach,
	/// The expected number of disjoint Straights in the deck's [`BaseRound`]
	/// draw, at most one per hand (see [`straight_count`]).
	StraightCount,
	/// The exact expected number of target-suit Flushes playable in the
	/// deck's base Gold round under sequential play and digging (see
	/// [`flush_count`]).
	FlushCount,
	/// The share of the deck in the suit the held suit jokers pay for:
	/// Bloodstone Hearts, Arrowhead Spades, Onyx Agate Clubs, Rough Gem
	/// Diamonds, Blackboard Spades and Clubs together; the best of them if
	/// several are held. With Ancient Joker or none of them held, the top
	/// suit's share counts too. Wild cards are in every suit, Stone cards in
	/// none, and Smeared Joker merges Hearts with Diamonds and Spades with
	/// Clubs.
	SuitShare,
	/// The share of the deck in ranks A, 2, 3, 4, 5 and 8.
	LowCards,
	/// The held-in-hand multiplier per card: each card counts its x1.5
	/// effects when held (Steel; a King unless Shoot the Moon is held
	/// without Baron; a Queen with Shoot the Moon held), doubled by a Red
	/// Seal, and the mean over the deck is doubled with Mime held.
	HeldMult,
	/// The share of the deck in ranks J, Q and K (Pareidolia not counted).
	FaceCards,
	/// The larger of the rank and the suit concentration,
	/// `max(1 - rank_entropy / log2 13, 1 - suit_entropy / 2)`.
	Concentration,
	/// General Big-Hand deck potential in `[0, 1]`: the max of the normalized
	/// `[0, 1]` progress of `flush_count`, `four_kind_dig`, and `straight`
	/// from a fresh Gold-stake deck of the run's kind toward their calibrated
	/// `p99` good values (`[4.0, 1.0, 0.842466]`).
	BigHand,
	/// Pure card-removal deck thinning in `[0, 1]`:
	/// `((vanilla_cards - cur_cards) / 12.0).clamp(0.0, 1.0)`, where
	/// `vanilla_cards` is the fresh Gold-stake deck size for the run's `Back`
	/// (40 for Abandoned, 52 for standard decks). Clamped at `0.0` so adding
	/// cards (DNA, Hologram) is never penalized, reaching `1.0` at 12 cards
	/// removed.
	Thin,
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
			"four_kind_reach" => Ok(DeckTarget::FourKindReach),
			"four_kind_dig" => Ok(DeckTarget::FourKindDig),
			"straight_reach" => Ok(DeckTarget::StraightReach),
			"straight_count" => Ok(DeckTarget::StraightCount),
			"flush_count" => Ok(DeckTarget::FlushCount),
			"suit_share" => Ok(DeckTarget::SuitShare),
			"low_cards" => Ok(DeckTarget::LowCards),
			"held_mult" => Ok(DeckTarget::HeldMult),
			"face_cards" => Ok(DeckTarget::FaceCards),
			"concentration" => Ok(DeckTarget::Concentration),
			"big_hand" => Ok(DeckTarget::BigHand),
			"thin" => Ok(DeckTarget::Thin),
			_ => Err(format!(
				"deck_target must be none|low_ranks|kings_steel|suit|straight|four_kind|enhanced|\
				 four_kind_reach|four_kind_dig|straight_reach|straight_count|flush_count|suit_share|low_cards|held_mult|face_cards|concentration|big_hand|thin, \
				 got {s:?}"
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
/// [`DeckTarget::None`] or an empty deck). [`DeckTarget::HeldMult`] can go
/// above 1 (Mime, Red Seals, Steel Kings).
///
/// # Panics
///
/// Never: the reach targets score hands that need no suits.
#[must_use]
pub fn deck_target_score(game: &Game, target: DeckTarget) -> f64 {
	let n = game.areas.playing_card_count();
	if n == 0 {
		return 0.0;
	}
	let share = |test: fn(&PlayingCard) -> bool| {
		let count = game.areas.playing_cards().filter(|&c| test(c)).count();
		num::float(count) / num::float(n)
	};
	let concentration = |entropy: f64, max: f64| (1.0 - entropy / max).clamp(0.0, 1.0);
	match target {
		DeckTarget::None => 0.0,
		DeckTarget::LowRanks => share(|c| {
			!c.is_stone() && matches!(c.rank, Rank::Two | Rank::Three | Rank::Four | Rank::Five)
		}),
		DeckTarget::KingsSteel => {
			let kings = game
				.areas
				.playing_cards()
				.filter(|c| !c.is_stone() && c.rank == Rank::King);
			let (all, steel) = kings.fold((0u32, 0u32), |(all, steel), c| {
				let fixed = c.enhancement == Enhancement::Steel || c.seal == Some(Seal::Red);
				(all + 1, steel + u32::from(fixed))
			});
			f64::midpoint(f64::from(all), f64::from(steel)) / num::float(n)
		}
		DeckTarget::Suit => concentration(deck_metrics(game).suit_entropy, 2.0),
		DeckTarget::FourKind => concentration(deck_metrics(game).rank_entropy, 13_f64.log2()),
		DeckTarget::Enhanced => share(|c| {
			c.enhancement != Enhancement::Base || c.core.edition.is_some() || c.seal.is_some()
		}),
		DeckTarget::Straight => straight_window(game, n),
		DeckTarget::FourKindReach => hand_reach(game, HandType::FourOfAKind, base_round(game).draw)
			.expect("Four of a Kind needs no suits"),
		DeckTarget::FourKindDig => top_rank_reach(game, 4, base_round(game).draw),
		DeckTarget::StraightReach => hand_reach(game, HandType::Straight, base_round(game).draw)
			.expect("a Straight needs no suits"),
		DeckTarget::StraightCount => {
			let base = base_round(game);
			straight_count(game, base.draw, base.hands)
		}
		DeckTarget::FlushCount => flush_count(game),
		DeckTarget::SuitShare => suit_share(game, n),
		DeckTarget::LowCards => share(|c| {
			!c.is_stone()
				&& matches!(
					c.rank,
					Rank::Ace | Rank::Two | Rank::Three | Rank::Four | Rank::Five | Rank::Eight
				)
		}),
		DeckTarget::HeldMult => held_mult(game, n),
		DeckTarget::FaceCards => share(|c| !c.is_stone() && c.rank.is_face()),
		DeckTarget::Concentration => {
			let m = deck_metrics(game);
			concentration(m.rank_entropy, 13_f64.log2()).max(concentration(m.suit_entropy, 2.0))
		}
		DeckTarget::BigHand => big_hand_score_with_vanilla(game, big_hand_vanilla(game)),
		DeckTarget::Thin => thin_score(game, n),
	}
}

/// [`DeckTarget::Thin`] of `game`'s `n` playing cards:
/// `((vanilla_cards - n) / 12.0).clamp(0.0, 1.0)`.
fn thin_score(game: &Game, n: usize) -> f64 {
	let vanilla_cards = if Setup::new(game.setup.back, Stake::Gold)
		.starting_params
		.no_faces
	{
		40
	} else {
		52
	};
	((num::float(vanilla_cards) - num::float(n)) / 12.0).clamp(0.0, 1.0)
}

/// [`DeckTarget::Straight`] of `game`'s `n` playing cards: the best
/// 6-consecutive-rank window's share of the deck times its share of
/// distinct ranks (A-2-3-4-5-6 included, the Ace at index 12).
fn straight_window(game: &Game, n: usize) -> f64 {
	let mut rank_counts = [0u32; 13];
	for c in game.areas.playing_cards().filter(|c| !c.is_stone()) {
		rank_counts[c.rank.index()] += 1;
	}
	let nf = num::float(n);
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

/// [`DeckTarget::SuitShare`] of `game`'s `n` playing cards.
fn suit_share(game: &Game, n: usize) -> f64 {
	let areas = &game.areas;
	let smeared = areas.smeared();
	let count = |suits: &[Suit]| {
		areas
			.playing_cards()
			.filter(|c| {
				suits
					.iter()
					.any(|&s| c.is_suit(s, SuitTest::Flush, smeared))
			})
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
			best = best.max(Some(count(suits)));
		}
	}
	if best.is_none() || areas.has_joker(Joker::Ancient) {
		let top = Suit::ALL.iter().map(|&s| count(&[s])).max();
		best = best.max(top);
	}
	num::float(best.unwrap_or(0)) / num::float(n)
}

/// [`DeckTarget::HeldMult`] of `game`'s `n` playing cards.
fn held_mult(game: &Game, n: usize) -> f64 {
	let areas = &game.areas;
	let baron = areas.has_joker(Joker::Baron);
	let moon = areas.has_joker(Joker::ShootTheMoon);
	let kings = baron || !moon;
	let mut factors = 0usize;
	for c in areas.playing_cards() {
		let rank = c.effective_rank();
		let mut f = usize::from(c.enhancement == Enhancement::Steel)
			+ usize::from(kings && rank == Some(Rank::King))
			+ usize::from(moon && rank == Some(Rank::Queen));
		if c.seal == Some(Seal::Red) {
			f *= 2;
		}
		factors += f;
	}
	let mime = if areas.has_joker(Joker::Mime) {
		2.0
	} else {
		1.0
	};
	mime * num::float(factors) / num::float(n)
}
