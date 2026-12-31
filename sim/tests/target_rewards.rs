//! The target joker's trigger reward, weighted draw and sell reward modes
//! (`sim::balatro::target`, `joker::trigger`):
//! - the trigger reward is paid at most once per ante, at the ante change
//!   and at the episode's end, and Blackboard triggers only when every held
//!   card is black;
//! - a passive joker counts for every ante it is held at the end of;
//! - the weighted draw follows its weights, keeps the targeted episodes of
//!   the uniform draw, and is the same for the same seed;
//! - the sell modes: Diet Cola, Luchador in a boss blind and an Invisible
//!   Joker of two rounds pay, other sales cost;
//! - the sale metrics (`target_sold_trig`, `target_sold_ante`) are those of
//!   the first sale, in either mode.

#![allow(
	clippy::cast_possible_truncation,
	clippy::cast_possible_wrap,
	clippy::cast_precision_loss,
	clippy::float_cmp,
	reason = "small action ids; rewards are exact sums of the options"
)]

use sim::balatro::{
	ACT_DISCARD, ACT_PLAY, ACT_SELECT_BLIND, ACT_SELL_JOKER, BalConfig, BalEnv, BalStepInfo,
	PASSIVE_JOKERS, TargetSellMode, default_target_jokers, is_passive, target_weights_for,
};
use sim::data::{BlindKind, Joker, Rank, Suit};
use sim::game::State;
use sim::inject::Inject;

const SEED: u64 = 3;

/// A targeted env (target `target`, the options of `opts`) at the start of
/// its first round, holding `jokers`, its hand's suits set by `suit` of the
/// position.
fn round_env(
	target: Joker, jokers: &[Joker], suit: impl Fn(usize) -> Suit, opts: impl Fn(&mut BalConfig),
) -> BalEnv {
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
	for (i, c) in env.game_mut().areas.hand.cards.iter_mut().enumerate() {
		c.suit = suit(i);
	}
	env.refresh();
	env
}

/// Moves the game to ante `ante` (as if its boss had been beaten).
fn set_ante(env: &mut BalEnv, ante: i32) {
	env.game_mut().run.ante = ante;
	env.refresh();
}

/// Takes the same steps in an env paying `reward` per triggered ante and in
/// one paying nothing; returns the reward differences and the last infos.
struct Pair {
	paid: BalEnv,
	free: BalEnv,
	diffs: Vec<f32>,
	last: BalStepInfo,
}

impl Pair {
	fn new(
		target: Joker, jokers: &[Joker], suit: impl Fn(usize) -> Suit + Copy, max_steps: i32,
	) -> Pair {
		let paid = round_env(target, jokers, suit, |c| {
			c.target_trigger_reward = 0.5;
			c.max_steps = max_steps;
		});
		let free = round_env(target, jokers, suit, |c| c.max_steps = max_steps);
		Pair {
			paid,
			free,
			diffs: Vec::new(),
			last: BalStepInfo::default(),
		}
	}

	fn step(&mut self, a: usize, cards: &[i32]) -> &BalStepInfo {
		let p = self.paid.step_select(a as i32, cards);
		let f = self.free.step_select(a as i32, cards);
		assert!(!p.illegal && !f.illegal, "action {a} {cards:?} is legal");
		assert_eq!(p.target_trigger_antes, f.target_trigger_antes);
		self.diffs.push(p.reward - f.reward);
		self.last = p;
		&self.last
	}

	fn set_ante(&mut self, ante: i32) {
		set_ante(&mut self.paid, ante);
		set_ante(&mut self.free, ante);
	}

	fn set_ranks(&mut self, ranks: &[Rank]) {
		for env in [&mut self.paid, &mut self.free] {
			for (c, &r) in env.game_mut().areas.hand.cards.iter_mut().zip(ranks) {
				c.rank = r;
			}
			env.refresh();
		}
	}
}

#[test]
fn blackboard_pays_once_per_ante_and_only_when_every_held_card_is_black() {
	// Every held card black: each hand triggers, the ante pays once.
	let black = |i: usize| {
		if i.is_multiple_of(2) {
			Suit::Spades
		} else {
			Suit::Clubs
		}
	};
	let mut p = Pair::new(Joker::Blackboard, &[Joker::Blackboard], black, 1000);
	p.step(ACT_PLAY, &[0]);
	p.step(ACT_PLAY, &[0]);
	assert_eq!(p.last.target_trigger_antes, 0, "paid at the ante's end");
	assert_eq!(p.diffs, [0.0, 0.0]);
	p.set_ante(2);
	let info = p.step(ACT_DISCARD, &[0]);
	assert_eq!(info.target_trigger_antes, 1);
	assert_eq!(p.diffs, [0.0, 0.0, 0.5], "+0.5 once for ante 1");
	// Ante 2: a discard does not trigger Blackboard.
	p.set_ante(3);
	let info = p.step(ACT_DISCARD, &[0]);
	assert_eq!(info.target_trigger_antes, 1);
	assert_eq!(p.diffs[3], 0.0);

	// A red card held: the hand does not trigger it.
	let one_red = |i: usize| if i == 7 { Suit::Hearts } else { Suit::Spades };
	let mut p = Pair::new(Joker::Blackboard, &[Joker::Blackboard], one_red, 1000);
	p.step(ACT_PLAY, &[0]);
	p.set_ante(2);
	let info = p.step(ACT_DISCARD, &[0]);
	assert_eq!(info.target_trigger_antes, 0);
	assert_eq!(p.diffs, [0.0, 0.0]);
}

#[test]
fn a_passive_target_counts_every_ante_it_is_held_at_the_end_of() {
	assert!(is_passive(Joker::Smeared) && PASSIVE_JOKERS.contains(&Joker::Splash));
	assert!(!is_passive(Joker::Shortcut) && !is_passive(Joker::FourFingers));
	// Steps: select the blind (1), three discards (2..4); max_steps 4 ends
	// the episode on the third discard, which closes ante 3.
	let mut p = Pair::new(Joker::Smeared, &[Joker::Smeared], |_| Suit::Hearts, 4);
	p.set_ante(2);
	assert_eq!(p.step(ACT_DISCARD, &[0]).target_trigger_antes, 1);
	p.set_ante(3);
	assert_eq!(p.step(ACT_DISCARD, &[0]).target_trigger_antes, 2);
	let info = p.step(ACT_DISCARD, &[0]);
	assert!(info.truncated);
	assert_eq!(
		info.target_trigger_antes, 3,
		"the last ante counts at the episode's end"
	);
	assert_eq!(p.diffs, [0.5, 0.5, 0.5]);

	// Not held: nothing.
	let mut p = Pair::new(Joker::Smeared, &[], |_| Suit::Hearts, 1000);
	p.set_ante(2);
	assert_eq!(p.step(ACT_DISCARD, &[0]).target_trigger_antes, 0);
	assert_eq!(p.diffs, [0.0]);

	// Shortcut and Four Fingers are not passive: holding without playing a
	// Straight/Flush does not trigger them.
	for j in [Joker::Shortcut, Joker::FourFingers] {
		let mut p = Pair::new(j, &[j], |_| Suit::Hearts, 1000);
		p.set_ante(2);
		assert_eq!(p.step(ACT_DISCARD, &[0]).target_trigger_antes, 0);
		assert_eq!(p.diffs, [0.0]);
	}

	// Four Fingers triggers on a 4-card Flush (all Hearts in Pair's hand).
	let mut p = Pair::new(
		Joker::FourFingers,
		&[Joker::FourFingers],
		|_| Suit::Hearts,
		1000,
	);
	p.step(ACT_PLAY, &[0, 1, 2, 3]);
	p.set_ante(2);
	assert_eq!(p.step(ACT_DISCARD, &[0]).target_trigger_antes, 1);
	assert_eq!(p.diffs, [0.0, 0.5]);

	// Shortcut triggers on a gapped Straight (2-4-6-8-10).
	let mut p = Pair::new(
		Joker::Shortcut,
		&[Joker::Shortcut],
		|i| if i % 2 == 0 { Suit::Hearts } else { Suit::Spades },
		1000,
	);
	p.set_ranks(&[Rank::Two, Rank::Four, Rank::Six, Rank::Eight, Rank::Ten]);
	p.step(ACT_PLAY, &[0, 1, 2, 3, 4]);
	p.set_ante(2);
	assert_eq!(p.step(ACT_DISCARD, &[0]).target_trigger_antes, 1);
	assert_eq!(p.diffs, [0.0, 0.5]);

	// A joker that has a trigger path but was not triggered: nothing.
	let mut p = Pair::new(Joker::Scholar, &[Joker::Scholar], |_| Suit::Hearts, 1000);
	p.set_ante(2);
	assert_eq!(p.step(ACT_DISCARD, &[0]).target_trigger_antes, 0);
}

#[test]
fn a_blueprint_target_triggers_through_what_it_copies() {
	// Blueprint copies the joker to its right: the Joker's +4 mult.
	let mut p = Pair::new(
		Joker::Blueprint,
		&[Joker::Blueprint, Joker::Joker],
		|_| Suit::Hearts,
		1000,
	);
	p.step(ACT_PLAY, &[0]);
	p.set_ante(2);
	assert_eq!(p.step(ACT_DISCARD, &[0]).target_trigger_antes, 1);
	// Copying Four Fingers (no effect) is no trigger.
	let mut p = Pair::new(
		Joker::Blueprint,
		&[Joker::Blueprint, Joker::FourFingers],
		|_| Suit::Hearts,
		1000,
	);
	p.step(ACT_PLAY, &[0]);
	p.set_ante(2);
	assert_eq!(p.step(ACT_DISCARD, &[0]).target_trigger_antes, 0);
}

#[test]
fn the_trigger_count_is_reported_with_the_reward_off() {
	let mut env = round_env(Joker::Joker, &[Joker::Joker], |_| Suit::Hearts, |_| {});
	env.step_select(ACT_PLAY as i32, &[0]);
	set_ante(&mut env, 2);
	let info = env.step_select(ACT_DISCARD as i32, &[0]);
	assert_eq!(info.target_trigger_antes, 1);
}

/// The targets of the seeds `0..n` under `cfg`.
fn targets(cfg: &BalConfig, n: u64) -> Vec<Option<Joker>> {
	let mut env = BalEnv::try_new(cfg.clone()).expect("a valid config");
	(0..n)
		.map(|s| {
			env.reset_index(s);
			env.target_joker()
		})
		.collect()
}

#[test]
fn the_weighted_draw_follows_its_weights_and_is_the_same_for_a_seed() {
	let jokers = vec![Joker::Joker, Joker::Baron, Joker::Blackboard, Joker::Splash];
	let weights = vec![1.0, 3.0, 6.0, 0.0];
	let cfg = BalConfig {
		target_frac: 1.0,
		target_jokers: jokers.clone(),
		target_weights: weights.clone(),
		..BalConfig::default()
	};
	let n = 4000;
	let drawn = targets(&cfg, n);
	assert_eq!(
		drawn,
		targets(&cfg, n),
		"the same seeds draw the same targets"
	);
	let total: f64 = weights.iter().sum();
	let mut chi2 = 0.0;
	for (j, w) in jokers.iter().zip(&weights) {
		let seen = drawn.iter().filter(|&&t| t == Some(*j)).count() as f64;
		let want = n as f64 * w / total;
		if *w == 0.0 {
			assert_eq!(seen, 0.0, "a joker of weight 0 is never drawn");
		} else {
			chi2 += (seen - want).powi(2) / want;
		}
	}
	// 2 degrees of freedom: p = 0.001 at 13.8.
	assert!(chi2 < 13.8, "chi-square {chi2}");

	// The weights change which joker, not which episodes are targeted.
	let half = |w: Vec<f64>| BalConfig {
		target_frac: 0.5,
		target_jokers: jokers.clone(),
		target_weights: w,
		..BalConfig::default()
	};
	let uniform = targets(&half(Vec::new()), 600);
	let weighted = targets(&half(weights), 600);
	for (u, w) in uniform.iter().zip(&weighted) {
		assert_eq!(u.is_some(), w.is_some());
	}
}

#[test]
fn weights_files_fill_missing_jokers_with_the_median() {
	let jokers = [Joker::Joker, Joker::Baron, Joker::Blackboard, Joker::Splash];
	let pairs = [
		("j_joker".to_string(), 1.0),
		("j_baron".to_string(), 4.0),
		("j_blackboard".to_string(), 2.0),
		("j_cavendish".to_string(), 100.0), // not a target: ignored
	];
	let w = target_weights_for(&jokers, &pairs).expect("known keys");
	assert_eq!(w, [1.0, 4.0, 2.0, 2.0]);
	assert!(target_weights_for(&jokers, &[("j_nope".to_string(), 1.0)]).is_err());
	assert!(target_weights_for(&jokers, &[("j_joker".to_string(), -1.0)]).is_err());
	let all = default_target_jokers();
	assert_eq!(
		target_weights_for(&all, &[]).expect("no pairs"),
		vec![1.0; all.len()]
	);

	let bad = BalConfig {
		target_weights: vec![1.0; 3],
		..BalConfig::default()
	};
	assert!(BalEnv::try_new(bad).is_err(), "one weight per target joker");
}

/// The reward of selling the target `target` (first joker, ante 5) in the
/// first round, after `setup` changed the game.
fn sale(
	target: Joker, others: &[Joker], mode: TargetSellMode, setup: impl Fn(&mut BalEnv),
) -> (f32, BalEnv) {
	let mut jokers = vec![target];
	jokers.extend_from_slice(others);
	let mut env = round_env(
		target,
		&jokers,
		|_| Suit::Hearts,
		|c| {
			c.target_sell_reward_mode = mode;
		},
	);
	set_ante(&mut env, 5);
	setup(&mut env);
	env.refresh();
	let info = env.step_select(ACT_SELL_JOKER as i32, &[]);
	assert!(!info.illegal, "selling the target is legal from ante 5");
	assert!(info.target_sold);
	assert_eq!(info.target_sold_ante, 5, "the ante of the sale");
	if mode == TargetSellMode::Trigger {
		assert_eq!(info.target_sold_trig, info.reward > 0.0, "the +1 case");
	}
	(info.reward, env)
}

#[test]
fn the_sell_modes_pay_a_sale_that_fires_the_jokers_sell_ability() {
	use TargetSellMode::{Flat, Trigger};
	let none = |_: &mut BalEnv| {};
	// A plain joker: -1 flat, -2 in trigger mode.
	assert_eq!(sale(Joker::Joker, &[], Flat, none).0, -1.0);
	assert_eq!(sale(Joker::Joker, &[], Trigger, none).0, -2.0);
	// Diet Cola always makes its tag.
	assert_eq!(sale(Joker::DietCola, &[], Trigger, none).0, 1.0);
	assert_eq!(sale(Joker::DietCola, &[], Flat, none).0, -1.0);

	// Luchador: only in a boss blind that is not disabled.
	assert_eq!(
		sale(Joker::Luchador, &[], Trigger, none).0,
		-2.0,
		"small blind"
	);
	let boss = |env: &mut BalEnv| env.game_mut().blind.kind = Some(BlindKind::Club);
	let (r, env) = sale(Joker::Luchador, &[], Trigger, boss);
	assert_eq!(r, 1.0, "boss blind");
	assert!(env.game().blind.disabled);
	let disabled = |env: &mut BalEnv| {
		env.game_mut().blind.kind = Some(BlindKind::Club);
		env.game_mut().blind.disabled = true;
	};
	assert_eq!(
		sale(Joker::Luchador, &[], Trigger, disabled).0,
		-2.0,
		"already disabled"
	);

	// Invisible Joker: after two rounds, and only if it copies a joker.
	let rounds = |n: f64| {
		move |env: &mut BalEnv| {
			let c = &mut env.game_mut().areas.jokers[0];
			assert_eq!(c.kind, sim::Kind::Joker(Joker::Invisible));
			c.ability.invis_rounds = n;
		}
	};
	assert_eq!(
		sale(Joker::Invisible, &[Joker::Joker], Trigger, rounds(1.0)).0,
		-2.0
	);
	let (r, env) = sale(Joker::Invisible, &[Joker::Joker], Trigger, rounds(2.0));
	assert_eq!(r, 1.0);
	assert_eq!(env.game().areas.jokers.len(), 2, "the copy is made");
	assert_eq!(
		sale(Joker::Invisible, &[], Trigger, rounds(2.0)).0,
		-2.0,
		"nothing to copy"
	);
}

/// Whether selling the target (first joker, ante 6, after a discard) fired
/// its sell ability (`target_sold_trig`), in the flat mode: the metric does
/// not depend on the reward mode.
fn sold_trig(target: Joker, others: &[Joker], setup: impl Fn(&mut BalEnv)) -> (bool, BalStepInfo) {
	let mut jokers = vec![target];
	jokers.extend_from_slice(others);
	let mut env = round_env(target, &jokers, |_| Suit::Hearts, |_| {});
	set_ante(&mut env, 6);
	setup(&mut env);
	env.refresh();
	let before = env.step_select(ACT_DISCARD as i32, &[0]);
	assert!(!before.illegal);
	assert!(!before.target_sold && !before.target_sold_trig);
	assert_eq!(before.target_sold_ante, 0, "unsold");
	let info = env.step_select(ACT_SELL_JOKER as i32, &[]);
	assert!(info.target_sold);
	assert_eq!(info.target_sold_ante, 6);
	(info.target_sold_trig, info)
}

#[test]
fn the_sale_metrics_record_the_trigger_and_the_ante() {
	assert!(
		sold_trig(Joker::DietCola, &[], |_| {}).0,
		"Diet Cola makes its tag"
	);
	assert!(!sold_trig(Joker::Joker, &[], |_| {}).0, "no sell ability");
	assert!(!sold_trig(Joker::Luchador, &[], |_| {}).0, "small blind");
	let boss = |env: &mut BalEnv| env.game_mut().blind.kind = Some(BlindKind::Club);
	assert!(sold_trig(Joker::Luchador, &[], boss).0, "boss blind");

	// Only the first sale counts: a later sale in another ante changes nothing.
	let (r, mut env) = sale(Joker::DietCola, &[], TargetSellMode::Trigger, |_| {});
	assert_eq!(r, 1.0);
	env.game_mut().inject(Inject::joker(Joker::DietCola));
	set_ante(&mut env, 7);
	env.refresh();
	let info = env.step_select(ACT_SELL_JOKER as i32, &[]);
	assert!(info.target_sold && info.target_sold_trig);
	assert_eq!(info.target_sold_ante, 5);
}

#[test]
fn only_the_first_sale_of_the_target_is_rewarded() {
	let (r, mut env) = sale(Joker::DietCola, &[], TargetSellMode::Trigger, |_| {});
	assert_eq!(r, 1.0);
	env.game_mut().inject(Inject::joker(Joker::DietCola));
	env.refresh();
	let info = env.step_select(ACT_SELL_JOKER as i32, &[]);
	assert!(!info.illegal);
	assert_eq!(info.reward, 0.0);
}
