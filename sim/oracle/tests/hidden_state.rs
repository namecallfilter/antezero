//! The learning observation reads nothing a player cannot know. A game
//! must give the same observation and ops, play candidates and build
//! previews included, as the worlds the player cannot tell from it: its
//! hidden state resampled (`Game::resample_hidden`: deck order, face-down
//! cards, every future random outcome, an unseen voucher), and worlds built
//! apart from that resampler, from the state dump: a card the player has not
//! seen (face down in the hand, or discarded so) swapped with one of the
//! deck, and a face-up card dealt with another suit than it shows; and the
//! resampler must deal the swapped worlds alike. A game
//! read from the real game's state dump holds the game's true hidden state,
//! so the games are compared as the bot reads them (imported from their
//! dumps), with and without the deck's tokens, with the ops as training
//! offers them, as the released policy is offered them (eight candidates,
//! no skips) and without the null sorts.

use std::mem;

use oracle::fingerprint::obs_fingerprint_with;
use oracle::policy::Policy;
use serde_json::Value;
use sim::data::{Back, Edition, Suit};
use sim::game::Game;
use sim::json::ValueExt;
use sim::obs::OpOptions;
use sim::{Action, CardMask, Stake, num};

const GAMES: u64 = 30;
const STEPS: usize = 200;

fn options() -> [OpOptions; 3] {
	[
		OpOptions {
			candidates: 4,
			..OpOptions::default()
		},
		OpOptions {
			candidates: 8,
			allow_skip: false,
			null_sorts: true,
			..OpOptions::default()
		},
		OpOptions {
			candidates: 8,
			allow_skip: false,
			null_sorts: false,
			..OpOptions::default()
		},
	]
}

fn imported(dump: &Value) -> Game {
	Game::from_dump(dump).expect("a dump the simulator wrote reads back")
}

fn fingerprints(g: &mut Game) -> Vec<u64> {
	let mut out = Vec::new();
	for deck_tokens in [false, true] {
		for o in options() {
			out.push(obs_fingerprint_with(g, deck_tokens, o));
		}
	}
	out
}

fn cards_mut<'d>(dump: &'d mut Value, area: &str) -> &'d mut Vec<Value> {
	let Value::Object(fields) = dump else {
		panic!("a dump is an object");
	};
	let Some(Value::Array(cards)) = fields.get_mut(area) else {
		panic!("the dump has the area {area}");
	};
	cards
}

fn field_mut<'c>(card: &'c mut Value, key: &str) -> &'c mut Value {
	let Value::Object(fields) = card else {
		panic!("a card is an object");
	};
	fields.entry(key.to_string()).or_insert(Value::Null)
}

/// A card area of the dump that can hold cards the player has not seen.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Area {
	Hand,
	Discard,
}

impl Area {
	fn key(self) -> &'static str {
		match self {
			Area::Hand => "hand",
			Area::Discard => "discard",
		}
	}
}

/// The places of the cards the player has not seen: face down in the hand,
/// or discarded face down this round (still `wheel_flipped`).
fn unseen(dump: &Value) -> Vec<(Area, usize)> {
	let hand = dump["hand"].list().iter().enumerate();
	let discard = dump["discard"].list().iter().enumerate();
	hand.filter(|(_, c)| c["facing"].as_str() == Some("back"))
		.map(|(i, _)| (Area::Hand, i))
		.chain(
			discard
				.filter(|(_, c)| c["ability"]["wheel_flipped"].flag())
				.map(|(i, _)| (Area::Discard, i)),
		)
		.collect()
}

/// `dump` with the card at `at` and the deck's card `d` changing places,
/// each place keeping how it shows the card.
fn swapped(dump: &Value, at: (Area, usize), d: usize) -> Value {
	let mut out = dump.clone();
	let mut a = cards_mut(&mut out, at.0.key())[at.1].clone();
	let mut b = cards_mut(&mut out, "deck")[d].clone();
	for key in ["facing", "debuff"] {
		mem::swap(field_mut(&mut a, key), field_mut(&mut b, key));
	}
	mem::swap(
		field_mut(field_mut(&mut a, "ability"), "wheel_flipped"),
		field_mut(field_mut(&mut b, "ability"), "wheel_flipped"),
	);
	cards_mut(&mut out, at.0.key())[at.1] = b;
	cards_mut(&mut out, "deck")[d] = a;
	out
}

/// `dump` with the hand's card `i` dealt with another suit than it was.
fn other_original_suit(dump: &Value, i: usize) -> Value {
	let mut out = dump.clone();
	let card = &mut cards_mut(&mut out, "hand")[i];
	let was = card["suit_nominal_original"].number();
	let other = Suit::ALL
		.into_iter()
		.map(Suit::nominal_original)
		.find(|&n| Some(n) != was)
		.expect("four suits");
	*field_mut(card, "suit_nominal_original") = Value::from(other);
	out
}

/// A world built from a dump, apart from the resampler.
struct Twin {
	dump: Value,
	/// Whether a card swapped places (so that resampling either world deals
	/// the same one).
	swaps_a_place: bool,
}

/// The worlds of `dump` built from it: a card the player has not seen
/// swapped with a deck card, and a face-up hand card dealt with another
/// suit.
fn twins(dump: &Value, n: u64) -> Vec<Twin> {
	let mut out = Vec::new();
	let deck = dump["deck"].list().len();
	if deck > 0 {
		for (k, at) in unseen(dump).into_iter().enumerate() {
			out.push(Twin {
				dump: swapped(dump, at, num::pick(n + num::index64(k), deck)),
				swaps_a_place: true,
			});
		}
	}
	let hand = dump["hand"].list();
	if let Some(i) = hand
		.iter()
		.position(|c| c["facing"].as_str() == Some("front"))
	{
		out.push(Twin {
			dump: other_original_suit(dump, i),
			swaps_a_place: false,
		});
	}
	out
}

/// The dump of `g` with its hidden state resampled with `seed`.
fn resampled(mut w: Game, seed: &str) -> Value {
	w.resample_hidden(seed);
	w.to_dump()
}

#[test]
fn the_observation_reads_no_hidden_state() {
	let backs: Vec<Back> = Back::simulated().collect();
	let (mut twinned, mut unseen_discards) = (0, 0);
	for n in 0..GAMES {
		let back = num::pick_of(&backs, n);
		let stake = num::pick_of(&Stake::ALL, n / 2);
		let mut g = Game::new_run(&format!("HIDE{n:04}"), back, stake);
		let mut policy = Policy::for_game(n, 0.1);
		for step in 0..STEPS {
			let dump = g.to_dump();
			let seen = fingerprints(&mut imported(&dump));
			for world in 0..2 {
				let w = resampled(g.clone(), &format!("{n}_{step}_{world}"));
				assert_eq!(
					fingerprints(&mut imported(&w)),
					seen,
					"game {n} step {step}: the observation changed with the hidden state"
				);
			}
			for twin in twins(&dump, n * 1000 + num::index64(step)) {
				twinned += 1;
				unseen_discards += usize::from(
					unseen(&twin.dump)
						.iter()
						.any(|&(area, _)| area == Area::Discard),
				);
				let mut other = imported(&twin.dump);
				assert_eq!(
					fingerprints(&mut other),
					seen,
					"game {n} step {step}: the observation tells a world the player cannot tell apart"
				);
				let world = format!("{n}_{step}_twin");
				assert!(
					!twin.swaps_a_place
						|| resampled(other, &world) == resampled(imported(&dump), &world),
					"game {n} step {step}: resampling deals a world the player cannot tell apart otherwise"
				);
			}
			if policy
				.advance(&mut g)
				.unwrap_or_else(|e| panic!("game {n}: {e}"))
				.is_none()
			{
				break;
			}
		}
	}
	assert!(
		twinned > 1000 && unseen_discards > 0,
		"{twinned} worlds, {unseen_discards} with a card discarded unseen"
	);
}

/// A card discarded face down under The Wheel: the player never saw it.
#[test]
fn a_card_discarded_unseen_stays_unseen() {
	let mut g = Game::new_run("UNSEEN", Back::Red, Stake::White);
	g.step(Action::SelectBlind).expect("the small blind");
	let mut dump = g.to_dump();
	let card = &mut cards_mut(&mut dump, "hand")[0];
	*field_mut(card, "facing") = Value::String("back".into());
	*field_mut(field_mut(card, "ability"), "wheel_flipped") = Value::Bool(true);
	let mut g = imported(&dump);
	g.step(Action::Discard(CardMask::from_iter([0])))
		.expect("a discard");
	let dump = g.to_dump();
	assert_eq!(unseen(&dump), [(Area::Discard, 0)]);
	let seen = fingerprints(&mut imported(&dump));
	let dealt = resampled(imported(&dump), "unseen");
	for d in 0..dump["deck"].list().len() {
		let mut other = imported(&swapped(&dump, (Area::Discard, 0), d));
		assert_eq!(fingerprints(&mut other), seen, "deck card {d}");
		assert!(
			resampled(other, "unseen") == dealt,
			"deck card {d}: resampled apart"
		);
	}
}

/// Two face-up Aces of Spades, one dealt a Heart: a sort orders them by the
/// suit they were dealt, which does not show.
#[test]
fn the_sort_ops_do_not_tell_the_suit_a_card_was_dealt() {
	let mut g = Game::new_run("SORTS", Back::Red, Stake::White);
	g.step(Action::SelectBlind).expect("the small blind");
	let mut dump = g.to_dump();
	let hand = cards_mut(&mut dump, "hand");
	let ace = hand[0].clone();
	for (i, original, id) in [(0, Suit::Spades, 900.0), (1, Suit::Hearts, 901.0)] {
		hand[i] = ace.clone();
		for (key, v) in [
			("rank", Value::from(14.0)),
			("suit", Value::String("Spades".into())),
			("card", Value::String("S_A".into())),
			("key", Value::String("c_base".into())),
			(
				"suit_nominal_original",
				Value::from(original.nominal_original()),
			),
			("sort_id", Value::from(id)),
		] {
			*field_mut(&mut hand[i], key) = v;
		}
	}
	let mut other = dump.clone();
	for (i, original) in [(0, Suit::Hearts), (1, Suit::Spades)] {
		*field_mut(
			&mut cards_mut(&mut other, "hand")[i],
			"suit_nominal_original",
		) = Value::from(original.nominal_original());
	}
	assert_eq!(
		fingerprints(&mut imported(&dump)),
		fingerprints(&mut imported(&other))
	);
}

/// `card` made a Stone card hiding the suit and rank it has.
fn stone(card: &mut Value, suit: Suit, rank: f64, edition: Option<Edition>) {
	for (key, v) in [
		("key", Value::String("m_stone".into())),
		("suit", Value::String(suit.name().into())),
		("rank", Value::from(rank)),
		(
			"suit_nominal_original",
			Value::from(suit.nominal_original()),
		),
		(
			"edition",
			edition.map_or(Value::Null, |e| Value::String(e.name().into())),
		),
	] {
		*field_mut(card, key) = v;
	}
}

/// What shows of the hand and the deck, in order: a Stone card without the
/// suit and rank it hides.
fn shown(dump: &Value) -> Vec<String> {
	let cards = dump["hand"].list().iter().chain(dump["deck"].list());
	cards
		.map(|c| {
			let key = c["key"].as_str().unwrap_or("?");
			let face = if key == "m_stone" {
				String::new()
			} else {
				format!("{:?} {:?}", c["suit"].as_str(), c["rank"].number())
			};
			format!(
				"{key} {:?} {:?} {face}",
				c["edition"].as_str(),
				c["facing"].as_str()
			)
		})
		.collect()
}

/// Stone cards show no suit or rank: one in the hand, and two in the deck
/// told apart only by their editions, read and resample alike whatever
/// suits and ranks they hide (with a card face down in the hand, so that the
/// play candidates deal unseen worlds too).
#[test]
fn a_stone_card_keeps_its_suit_and_rank_hidden() {
	let mut g = Game::new_run("STONES", Back::Red, Stake::White);
	g.step(Action::SelectBlind).expect("the small blind");
	let mut dump = g.to_dump();
	*field_mut(&mut cards_mut(&mut dump, "hand")[1], "facing") = Value::String("back".into());
	let mut other = dump.clone();
	for (d, hidden) in [
		(&mut dump, [
			(Suit::Spades, 14.0),
			(Suit::Spades, 14.0),
			(Suit::Hearts, 2.0),
		]),
		(&mut other, [
			(Suit::Clubs, 7.0),
			(Suit::Hearts, 2.0),
			(Suit::Spades, 14.0),
		]),
	] {
		stone(&mut cards_mut(d, "hand")[0], hidden[0].0, hidden[0].1, None);
		stone(
			&mut cards_mut(d, "deck")[0],
			hidden[1].0,
			hidden[1].1,
			Some(Edition::Foil),
		);
		stone(
			&mut cards_mut(d, "deck")[1],
			hidden[2].0,
			hidden[2].1,
			Some(Edition::Polychrome),
		);
	}
	let (mut a, mut b) = (imported(&dump), imported(&other));
	assert_eq!(
		fingerprints(&mut a),
		fingerprints(&mut b),
		"the observation"
	);
	assert_eq!(
		shown(&resampled(a, "stones")),
		shown(&resampled(b, "stones")),
		"the resampled worlds"
	);
}
