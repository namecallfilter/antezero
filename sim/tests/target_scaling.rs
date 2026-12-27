//! The target joker's scale-up and lucky-roll triggers and its reset
//! penalty (`sim::balatro::target`, `joker::trigger`):
//! - Oops! All 6s triggers on a successful Lucky card roll while it is
//!   held, not on a Glass card shattering, and not when it is not held;
//! - a scaling joker triggers when its value goes up (Square Joker's 4-card
//!   hand, Green Joker's play), not on a loss (Green Joker's discard);
//! - `target_reset_penalty` costs once per ante in which the player reset
//!   the target's built value (Ride the Bus scoring a face card, Green Joker
//!   discarded to 0), and nothing for the round's own reset (Hit the Road).

#![allow(
	clippy::cast_possible_truncation,
	clippy::cast_possible_wrap,
	clippy::float_cmp,
	reason = "small action ids; rewards are exact sums of the options"
)]

use sim::balatro::{ACT_DISCARD, ACT_PLAY, ACT_SELECT_BLIND, BalConfig, BalEnv, BalStepInfo};
use sim::data::{Enhancement, Joker, Rank, Suit};
use sim::game::{Game, State};
use sim::inject::Inject;

const SEED: u64 = 3;

/// A targeted env (target `target`, options `opts`) at the start of its
/// first round, holding `jokers`, every hand card a Heart that is not a
/// face card.
fn round_env(target: Joker, jokers: &[Joker], opts: impl Fn(&mut BalConfig)) -> BalEnv {
	let mut cfg = BalConfig {
		target_frac: 1.0,
		target_jokers: vec![target],
		max_steps: 1000,
		..BalConfig::default()
	};
	opts(&mut cfg);
	let mut env = BalEnv::try_new(cfg).expect("a valid config");
	env.reset_index(SEED);
	for &j in jokers {
		env.game_mut().inject(Inject::joker(j));
	}
	env.refresh();
	let info = env.step_select(ACT_SELECT_BLIND as i32, &[]);
	assert!(!info.illegal);
	assert_eq!(env.game().flow.state, State::SelectingHand);
	for c in &mut env.game_mut().areas.hand.cards {
		c.suit = Suit::Hearts;
		c.rank = Rank::Five;
	}
	env.refresh();
	env
}

/// Takes the same steps in an env with `paid` options and one without
/// (`free`); returns the reward differences and the last infos.
struct Pair {
	paid: BalEnv,
	free: BalEnv,
	diffs: Vec<f32>,
	last: BalStepInfo,
}

impl Pair {
	fn new(target: Joker, jokers: &[Joker], paid: impl Fn(&mut BalConfig)) -> Pair {
		Pair {
			paid: round_env(target, jokers, paid),
			free: round_env(target, jokers, |_| {}),
			diffs: Vec::new(),
			last: BalStepInfo::default(),
		}
	}

	/// A trigger-reward pair (+0.5 a triggered ante).
	fn trigger(target: Joker, jokers: &[Joker]) -> Pair {
		Pair::new(target, jokers, |c| c.target_trigger_reward = 0.5)
	}

	/// A reset-penalty pair (−1 a reset ante).
	fn reset(target: Joker, jokers: &[Joker]) -> Pair {
		Pair::new(target, jokers, |c| c.target_reset_penalty = 1.0)
	}

	/// Changes both games the same way.
	fn edit(&mut self, f: impl Fn(&mut Game)) {
		for env in [&mut self.paid, &mut self.free] {
			f(env.game_mut());
			env.refresh();
		}
	}

	fn step(&mut self, a: usize, cards: &[i32]) -> &BalStepInfo {
		let p = self.paid.step_select(a as i32, cards);
		let f = self.free.step_select(a as i32, cards);
		assert!(!p.illegal && !f.illegal, "action {a} {cards:?} is legal");
		assert_eq!(p.target_trigger_antes, f.target_trigger_antes);
		assert_eq!(p.target_reset_antes, f.target_reset_antes);
		self.diffs.push(p.reward - f.reward);
		self.last = p;
		&self.last
	}

	/// Moves both games to ante `ante` and takes a discard, which closes the
	/// ante before; returns its info.
	fn close_ante(&mut self, ante: i32) -> BalStepInfo {
		self.edit(|g| g.run.ante = ante);
		*self.step(ACT_DISCARD, &[0])
	}
}

/// Sets the first `n` hand cards' enhancement to `e`, and makes every roll
/// succeed.
fn enhance(n: usize, e: Enhancement) -> impl Fn(&mut Game) {
	move |g| {
		for c in g.areas.hand.cards.iter_mut().take(n) {
			c.enhancement = e;
		}
		g.run.probabilities = 1e9;
	}
}

#[test]
fn oops_triggers_on_a_lucky_roll_while_held() {
	// A Lucky card's roll succeeds with Oops held: a trigger.
	let mut p = Pair::trigger(Joker::Oops, &[Joker::Oops]);
	p.edit(enhance(1, Enhancement::Lucky));
	p.step(ACT_PLAY, &[0]);
	let info = p.close_ante(2);
	assert_eq!(info.target_trigger_antes, 1);
	assert_eq!(p.diffs, [0.0, 0.5]);

	// A Glass card shattering alone: no trigger.
	let mut p = Pair::trigger(Joker::Oops, &[Joker::Oops]);
	p.edit(enhance(1, Enhancement::Glass));
	p.step(ACT_PLAY, &[0]);
	let n = p.paid.game().areas.playing_card_count();
	assert!(n < 52, "the Glass card shattered");
	assert_eq!(p.close_ante(2).target_trigger_antes, 0);
	assert_eq!(p.diffs, [0.0, 0.0]);

	// Oops not held: the Lucky roll succeeds, nothing triggers.
	let mut p = Pair::trigger(Joker::Oops, &[]);
	p.edit(enhance(1, Enhancement::Lucky));
	p.step(ACT_PLAY, &[0]);
	assert_eq!(p.close_ante(2).target_trigger_antes, 0);

	// Oops held but debuffed: nothing.
	let mut p = Pair::trigger(Joker::Oops, &[Joker::Oops]);
	p.edit(enhance(1, Enhancement::Lucky));
	p.edit(|g| g.areas.jokers[0].core.debuff = true);
	p.step(ACT_PLAY, &[0]);
	assert_eq!(p.close_ante(2).target_trigger_antes, 0);
}

#[test]
fn square_triggers_on_a_four_card_hand() {
	let mut p = Pair::trigger(Joker::Square, &[Joker::Square]);
	p.edit(|g| g.blind.chips = 1e9);
	p.step(ACT_PLAY, &[0, 1, 2]);
	assert_eq!(p.paid.game().areas.jokers[0].ability.chips, 0.0);
	assert_eq!(
		p.close_ante(2).target_trigger_antes,
		0,
		"3 cards: no scale-up"
	);
	p.step(ACT_PLAY, &[0, 1, 2, 3]);
	assert_eq!(p.paid.game().areas.jokers[0].ability.chips, 4.0);
	assert_eq!(p.close_ante(3).target_trigger_antes, 1);
}

#[test]
fn green_joker_triggers_on_play_not_on_discard() {
	// A discard alone (mult 3 down to 2): no trigger, no reset.
	let mut p = Pair::trigger(Joker::GreenJoker, &[Joker::GreenJoker]);
	p.edit(|g| g.areas.jokers[0].ability.mult = 3.0);
	p.step(ACT_DISCARD, &[0]);
	assert_eq!(p.paid.game().areas.jokers[0].ability.mult, 2.0);
	let info = p.close_ante(2);
	assert_eq!(info.target_trigger_antes, 0);
	assert_eq!(info.target_reset_antes, 0);
	// A hand played: +1 mult, a trigger.
	p.step(ACT_PLAY, &[0]);
	assert_eq!(p.close_ante(3).target_trigger_antes, 1);
}

#[test]
fn ice_cream_decay_alone_does_not_trigger() {
	// Ice Cream discarded: nothing (it decays only when a hand is played,
	// and then it scores; the decay alone is checked in `joker::trigger`).
	let mut p = Pair::trigger(Joker::IceCream, &[Joker::IceCream]);
	p.step(ACT_DISCARD, &[0]);
	let info = p.close_ante(2);
	assert_eq!(info.target_trigger_antes, 0);
	assert_eq!(info.target_reset_antes, 0);
}

#[test]
fn ride_the_bus_face_reset_costs_once_per_ante() {
	let mut p = Pair::reset(Joker::RideTheBus, &[Joker::RideTheBus]);
	let king = |g: &mut Game| {
		g.areas.hand.cards[0].rank = Rank::King;
		g.areas.jokers[0].ability.mult = 3.0;
	};
	// Two resets in ante 1, one penalty when it closes.
	p.edit(king);
	p.step(ACT_PLAY, &[0]);
	assert_eq!(p.paid.game().areas.jokers[0].ability.mult, 0.0, "reset");
	p.edit(king);
	p.step(ACT_PLAY, &[0]);
	let info = p.close_ante(2);
	assert_eq!(info.target_reset_antes, 1);
	assert_eq!(p.diffs, [0.0, 0.0, -1.0]);
	// Ante 2: no face card, no reset.
	p.step(ACT_PLAY, &[0]);
	let info = p.close_ante(3);
	assert_eq!(info.target_reset_antes, 1);
	assert_eq!(p.diffs[3..], [0.0, 0.0]);

	// A face card with nothing built (mult 0): no reset.
	let mut p = Pair::reset(Joker::RideTheBus, &[Joker::RideTheBus]);
	p.edit(|g| g.areas.hand.cards[0].rank = Rank::King);
	p.step(ACT_PLAY, &[0]);
	assert_eq!(p.close_ante(2).target_reset_antes, 0);

	// Trigger and reset in one ante both apply.
	let mut p = Pair::new(Joker::RideTheBus, &[Joker::RideTheBus], |c| {
		c.target_trigger_reward = 0.5;
		c.target_reset_penalty = 1.0;
	});
	p.edit(|g| g.areas.jokers[0].ability.mult = 3.0);
	p.step(ACT_PLAY, &[1]);
	p.edit(king);
	p.step(ACT_PLAY, &[0]);
	let info = p.close_ante(2);
	assert_eq!((info.target_trigger_antes, info.target_reset_antes), (1, 1));
	assert_eq!(p.diffs, [0.0, 0.0, -0.5]);
}

#[test]
fn green_joker_discarded_to_zero_is_a_reset() {
	let mut p = Pair::reset(Joker::GreenJoker, &[Joker::GreenJoker]);
	p.edit(|g| g.areas.jokers[0].ability.mult = 1.0);
	p.step(ACT_DISCARD, &[0]);
	assert_eq!(p.paid.game().areas.jokers[0].ability.mult, 0.0);
	assert_eq!(p.close_ante(2).target_reset_antes, 1);
	assert_eq!(p.diffs, [0.0, -1.0]);
}

#[test]
fn hit_the_road_end_of_round_reset_costs_nothing() {
	// max_steps 2: the winning hand (step 2) ends the episode, closing ante 1.
	let env = |penalty: f32| {
		let mut env = round_env(Joker::HitTheRoad, &[Joker::HitTheRoad], |c| {
			c.target_reset_penalty = penalty;
			c.max_steps = 2;
		});
		let g = env.game_mut();
		g.areas.jokers[0].ability.x_mult = 2.0;
		g.blind.chips = 1.0;
		env.refresh();
		env
	};
	let (mut paid, mut free) = (env(1.0), env(0.0));
	let p = paid.step_select(ACT_PLAY as i32, &[0]);
	let f = free.step_select(ACT_PLAY as i32, &[0]);
	assert!(!p.illegal && p.truncated);
	assert_ne!(paid.game().flow.state, State::SelectingHand, "round won");
	assert_eq!(
		paid.game().areas.jokers[0].ability.x_mult,
		1.0,
		"reset at the round's end"
	);
	assert_eq!(p.target_reset_antes, 0);
	assert_eq!(p.target_trigger_antes, 1, "its ×2 scored");
	assert_eq!(p.reward, f.reward);
}
