//! The joker-trigger filters on hand-made decisions: what each filter
//! allows, its legality, and the AND of several jokers.

use crate::balatro::action_ids::{
	ACT_DISCARD, ACT_PLAY, ACT_PLAY_HAND, ACT_SELECT_BLIND, ACT_SELL_JOKER, ACT_TRIGGER_JOKER,
	ACT_USE_CONS, N_ACTIONS, SEL_VERB_DISCARD, SEL_VERB_PLAY, SEL_VERB_PLAY_HAND,
	SEL_VERB_USE_CONS,
};
use crate::balatro::bal_config::BalConfig;
use crate::balatro::bal_env::BalEnv;
use crate::card::Consumable;
use crate::data::{BlindKind, Enhancement, HandType, Joker, Rank, Suit, Tarot};
use crate::game::State;
use crate::inject::Inject;

fn act(a: usize) -> i32 {
	i32::try_from(a).expect("an action id fits an i32")
}

/// The id of the declared-hand play of `h`.
fn play_hand(h: HandType) -> usize {
	ACT_PLAY_HAND + HandType::ALL.iter().position(|&x| x == h).expect("a hand")
}

/// A selection verb's bit.
fn verb_bit(v: usize) -> u32 {
	1 << v
}

/// An env selecting a hand of exactly `cards`, holding `jokers`, with the
/// joker-trigger filters on.
fn hand_env(jokers: &[Joker], cards: &[(Rank, Suit)]) -> BalEnv {
	hand_env_with(jokers, cards, &[], false)
}

/// [`hand_env`] with the hand cards at `down` face down, and
/// `hide_face_down` set to `hide`.
fn hand_env_with(jokers: &[Joker], cards: &[(Rank, Suit)], down: &[usize], hide: bool) -> BalEnv {
	let cfg = BalConfig {
		joker_filters: true,
		hide_face_down: hide,
		..BalConfig::default()
	};
	let mut env = BalEnv::try_new(cfg).expect("a valid config");
	env.reset("FILTERS1");
	assert!(!env.step_select(act(ACT_SELECT_BLIND), &[]).illegal);
	assert_eq!(env.game().flow.state, State::SelectingHand);
	let g = env.game_mut();
	g.areas.hand.cards.truncate(cards.len());
	assert_eq!(
		g.areas.hand.cards.len(),
		cards.len(),
		"the deal has enough cards"
	);
	for (c, &(rank, suit)) in g.areas.hand.cards.iter_mut().zip(cards) {
		c.rank = rank;
		c.suit = suit;
		c.enhancement = Enhancement::Base;
		c.seal = None;
		c.core.debuff = false;
	}
	for &i in down {
		g.areas.hand.cards[i].core.face_down = true;
	}
	g.areas.jokers.clear();
	for &j in jokers {
		g.inject(Inject::joker(j));
	}
	env.refresh();
	env
}

/// The selections the filter lists for selection verb `v`, as pick sets.
fn listed(env: &BalEnv, v: usize) -> Vec<u32> {
	env.filter_selections()
		.iter()
		.filter(|s| s.verbs & verb_bit(v) != 0)
		.map(|s| s.picks)
		.collect()
}

fn filter_on(env: &mut BalEnv, slot: usize) {
	let info = env.step_select(act(ACT_TRIGGER_JOKER + slot), &[]);
	assert!(!info.illegal, "joker {slot} could not join the filter");
}

fn bits(cards: &[usize]) -> u32 {
	cards.iter().map(|&i| 1u32 << i).sum()
}

/// No pick sets.
const NONE: Vec<u32> = Vec::new();

const H: Suit = Suit::Hearts;
const D: Suit = Suit::Diamonds;
const S: Suit = Suit::Spades;
const C: Suit = Suit::Clubs;

/// Positions 0 and 4 are red; 1 and 0 pair up.
const HAND: [(Rank, Suit); 8] = [
	(Rank::Two, H),
	(Rank::Two, S),
	(Rank::Nine, C),
	(Rank::King, S),
	(Rank::Five, D),
	(Rank::Seven, C),
	(Rank::Jack, S),
	(Rank::Four, C),
];

#[test]
fn blackboard_plays_every_red_card() {
	let mut env = hand_env(&[Joker::Blackboard], &HAND);
	assert_eq!(env.triggerable_jokers(), 1);
	filter_on(&mut env, 0);
	let plays = listed(&env, SEL_VERB_PLAY);
	assert_ne!(plays, NONE, "some play keeps no red card held");
	let red = bits(&[0, 4]);
	assert!(
		plays.iter().all(|p| p & red == red),
		"a play leaves a red card held"
	);
	// A Pair with the red kicker is allowed, as a declared Pair too.
	let pair = bits(&[0, 1, 4]);
	assert!(plays.contains(&pair));
	let pair_verb = SEL_VERB_PLAY_HAND + (play_hand(HandType::Pair) - ACT_PLAY_HAND);
	assert!(listed(&env, pair_verb).contains(&pair));
	// Nothing but plays satisfies it.
	let m = env.action_mask();
	assert_eq!(m[ACT_DISCARD], 0);
	assert_eq!(m[ACT_PLAY], 1);
	assert_eq!(m[play_hand(HandType::Pair)], 1);
	assert_eq!(
		m[play_hand(HandType::Flush)],
		0,
		"no flush of five holds both reds"
	);
	// The env refuses a play that leaves a red card, and takes the pair.
	assert!(env.step_select(act(ACT_PLAY), &[1]).illegal);
	let info = env.step_select(act(ACT_PLAY), &[0, 1, 4]);
	assert!(!info.illegal);
	assert_eq!(env.joker_filter(), 0, "the play clears the filter");
}

#[test]
fn face_down_cards_are_kickers() {
	// The 2 of Spades (1) and the King of Spades (3) lie face down: the only
	// pair (0 and 1) is hidden, and Blackboard cannot know them black.
	let jokers = [Joker::Blackboard, Joker::Square, Joker::Jolly];
	let env = hand_env_with(&jokers, &HAND, &[1, 3], false);
	assert_eq!(env.triggerable_jokers(), 0b111, "read as they are");

	let mut env = hand_env_with(&jokers, &HAND, &[1, 3], true);
	assert_eq!(
		env.triggerable_jokers(),
		0b011,
		"no visible pair for Jolly Joker"
	);
	assert_eq!(env.action_mask()[ACT_TRIGGER_JOKER + 2], 0);
	filter_on(&mut env, 0);
	let plays = listed(&env, SEL_VERB_PLAY);
	let red_and_down = bits(&[0, 4, 1, 3]);
	assert!(!plays.is_empty(), "the face-down cards play as kickers");
	assert!(
		plays.iter().all(|p| p & red_and_down == red_and_down),
		"a play leaves a red or a face-down card held"
	);

	let mut env = hand_env_with(&jokers, &HAND, &[1, 3], true);
	filter_on(&mut env, 1);
	let plays = listed(&env, SEL_VERB_PLAY);
	assert!(
		plays.contains(&bits(&[0, 1, 2, 3])),
		"Square Joker counts face-down cards"
	);
}

#[test]
fn square_half_and_trousers() {
	let mut env = hand_env(&[Joker::Square, Joker::Half, Joker::Trousers], &HAND);
	assert_eq!(
		env.triggerable_jokers(),
		0b011,
		"one pair only: no two pair for Spare Trousers"
	);
	assert_eq!(env.action_mask()[ACT_TRIGGER_JOKER + 2], 0);
	filter_on(&mut env, 0);
	let plays = listed(&env, SEL_VERB_PLAY);
	assert!(!plays.is_empty() && plays.iter().all(|p| p.count_ones() == 4));
	assert_eq!(listed(&env, SEL_VERB_DISCARD), NONE, "Square needs a play");

	let mut env = hand_env(&[Joker::Square, Joker::Half, Joker::Trousers], &HAND);
	filter_on(&mut env, 1);
	let plays = listed(&env, SEL_VERB_PLAY);
	assert!(!plays.is_empty() && plays.iter().all(|p| p.count_ones() <= 3));
	assert_eq!(plays.len(), 8 + 28 + 56);

	// Spare Trousers: two pair (here 2-2 and 5-5).
	let mut hand = HAND;
	hand[5] = (Rank::Five, C);
	let mut env = hand_env(&[Joker::Square, Joker::Half, Joker::Trousers], &hand);
	assert_eq!(env.triggerable_jokers(), 0b111);
	filter_on(&mut env, 2);
	let plays = listed(&env, SEL_VERB_PLAY);
	let two_pair = bits(&[0, 1, 4, 5]);
	assert!(!plays.is_empty() && plays.iter().all(|p| p & two_pair == two_pair));
}

#[test]
fn dna_and_sixth_sense_on_the_first_hand_only() {
	let mut hand = HAND;
	hand[2] = (Rank::Six, C);
	let mut env = hand_env(&[Joker::Dna, Joker::SixthSense], &hand);
	assert_eq!(env.triggerable_jokers(), 0b11);
	filter_on(&mut env, 0);
	let plays = listed(&env, SEL_VERB_PLAY);
	assert_eq!(plays.len(), 8, "any single card");
	assert!(plays.iter().all(|p| p.is_power_of_two()));

	let mut env = hand_env(&[Joker::Dna, Joker::SixthSense], &hand);
	filter_on(&mut env, 1);
	assert_eq!(
		listed(&env, SEL_VERB_PLAY),
		vec![bits(&[2])],
		"the six alone"
	);

	let mut env = hand_env(&[Joker::Dna, Joker::SixthSense], &hand);
	env.game_mut().round.hands_played = 1.0;
	env.refresh();
	assert_eq!(env.triggerable_jokers(), 0);
	let m = env.action_mask();
	assert_eq!(m[ACT_TRIGGER_JOKER] + m[ACT_TRIGGER_JOKER + 1], 0);
}

#[test]
fn trading_card_takes_one_card_on_the_first_discard() {
	let mut env = hand_env(&[Joker::Trading], &HAND);
	filter_on(&mut env, 0);
	assert_eq!(
		listed(&env, SEL_VERB_PLAY),
		NONE,
		"Trading Card needs a discard"
	);
	let discards = listed(&env, SEL_VERB_DISCARD);
	assert_eq!(discards.len(), 8);
	assert!(discards.iter().all(|p| p.is_power_of_two()));
	assert_eq!(env.action_mask()[ACT_PLAY], 0);

	let mut env = hand_env(&[Joker::Trading], &HAND);
	env.game_mut().round.discards_used = 1.0;
	env.refresh();
	assert_eq!(env.triggerable_jokers(), 0);
}

#[test]
fn canio_needs_the_hanged_man_on_a_face() {
	let env = hand_env(&[Joker::Caino], &HAND);
	assert_eq!(
		env.triggerable_jokers(),
		0,
		"no Hanged Man, nothing destroys a face"
	);
	assert_eq!(env.action_mask()[ACT_TRIGGER_JOKER], 0);

	let mut env = hand_env(&[Joker::Caino], &HAND);
	env.game_mut().inject(Inject::Consumable {
		card: Consumable::Tarot(Tarot::HangedMan),
		edition: None,
	});
	env.refresh();
	assert_eq!(env.triggerable_jokers(), 1);
	filter_on(&mut env, 0);
	let uses = listed(&env, SEL_VERB_USE_CONS);
	let faces = bits(&[3, 6]);
	assert!(!uses.is_empty() && uses.iter().all(|p| p & faces != 0));
	assert!(uses.contains(&bits(&[3])) && uses.contains(&bits(&[0, 6])));
	let m = env.action_mask();
	assert_eq!(m[ACT_USE_CONS], 1);
	assert_eq!(m[ACT_PLAY] + m[ACT_DISCARD], 0);
	assert!(
		env.step_select(act(ACT_USE_CONS), &[0]).illegal,
		"no face card"
	);
	assert!(!env.step_select(act(ACT_USE_CONS), &[0, 3]).illegal);
}

#[test]
fn luchador_sells_in_an_active_boss_only() {
	let mut env = hand_env(&[Joker::Luchador, Joker::Joker], &HAND);
	assert_eq!(env.triggerable_jokers() & 1, 0, "a small blind");
	let g = env.game_mut();
	g.blind.kind = Some(BlindKind::Club);
	g.blind.disabled = false;
	env.refresh();
	assert_eq!(env.triggerable_jokers() & 1, 1);
	filter_on(&mut env, 0);
	let m = env.action_mask();
	let legal: Vec<usize> = (0..N_ACTIONS).filter(|&a| m[a] != 0).collect();
	assert!(legal.contains(&ACT_SELL_JOKER), "{legal:?}");
	assert!(!legal.contains(&(ACT_SELL_JOKER + 1)));
	assert!(!legal.contains(&ACT_PLAY));
	env.game_mut().blind.disabled = true;
	env.refresh();
	assert_eq!(env.triggerable_jokers() & 1, 0, "a disabled boss");
}

#[test]
fn eight_ball_may_trigger_on_a_scored_eight() {
	let env = hand_env(&[Joker::J8Ball], &HAND);
	assert_eq!(env.triggerable_jokers(), 0, "no eight");
	let mut hand = HAND;
	hand[7] = (Rank::Eight, C);
	let mut env = hand_env(&[Joker::J8Ball], &hand);
	assert_eq!(env.triggerable_jokers(), 1);
	filter_on(&mut env, 0);
	let plays = listed(&env, SEL_VERB_PLAY);
	assert!(plays.contains(&bits(&[7])));
	assert!(plays.iter().all(|p| p & bits(&[7]) != 0));
	assert!(
		!plays.contains(&bits(&[0, 1, 7])),
		"the pair of twos scores, the eight does not"
	);
}

#[test]
fn several_jokers_must_all_trigger() {
	// Blackboard AND Square: four cards, every red one among them.
	let mut env = hand_env(&[Joker::Blackboard, Joker::Square], &HAND);
	filter_on(&mut env, 0);
	assert_eq!(
		env.action_mask()[ACT_TRIGGER_JOKER + 1],
		1,
		"both can trigger at once"
	);
	filter_on(&mut env, 1);
	assert_eq!(env.joker_filter(), 0b11);
	let plays = listed(&env, SEL_VERB_PLAY);
	let red = bits(&[0, 4]);
	assert_eq!(plays.len(), 15, "the 4-card plays with both reds: C(6, 2)");
	assert!(plays.iter().all(|p| p.count_ones() == 4 && p & red == red));

	// Blackboard AND Half Joker with three red cards: no play does both.
	let mut hand = HAND;
	hand[2] = (Rank::Nine, H);
	hand[3] = (Rank::King, D);
	let mut env = hand_env(&[Joker::Blackboard, Joker::Half], &hand);
	assert_eq!(env.triggerable_jokers(), 0b11, "each on its own");
	filter_on(&mut env, 0);
	assert_eq!(
		env.action_mask()[ACT_TRIGGER_JOKER + 1],
		0,
		"not both: 4 red cards"
	);
}
