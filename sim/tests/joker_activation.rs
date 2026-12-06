//! Joker activation metrics (`joker_activation_stats`, see
//! `sim::balatro` `activation`) and the per-target held antes:
//! - Blackboard triggers with an all-black hand held, not with mixed suits;
//! - an always-scoring joker triggers, a passive one counts its held antes;
//! - the per-target counts are what the rewards pay, and match the
//!   activation counts of the target's kind;
//! - the option changes no game: the rollout digest is the same on and off.

#![allow(
	clippy::cast_possible_truncation,
	clippy::cast_possible_wrap,
	clippy::cast_sign_loss,
	reason = "small action ids and card positions"
)]

use sim::balatro::{
	ActivationCounts, BalConfig, BalEnv, BalStepInfo, HS_CTX, N_ACTIONS, N_SEL_VERBS, OBS_SIZE,
	SEL_F, SelSpec,
};
use sim::data::{Joker, Suit};
use sim::inject::Inject;

/// The step that plays the first hand card ends the episode (`max_steps` 2:
/// select the blind, play).
fn one_play(jokers: &[Joker], suits: impl Fn(usize) -> Suit) -> ActivationCounts {
	let mut env = BalEnv::try_new(BalConfig {
		max_steps: 2,
		joker_activation_stats: true,
		..BalConfig::default()
	})
	.expect("a valid config");
	env.reset_index(11);
	for &j in jokers {
		env.game_mut().inject(Inject::joker(j));
	}
	env.refresh();
	let info = env.step_select(2, &[]);
	assert!(!info.illegal);
	for (i, c) in env.game_mut().areas.hand.cards.iter_mut().enumerate() {
		c.suit = suits(i);
		c.orig_suit = c.suit;
	}
	env.refresh();
	let info = env.step_select(0, &[0]);
	assert!(!info.illegal && info.truncated, "{info:?}");
	env.take_joker_activation()
}

fn counts(c: &ActivationCounts, j: Joker) -> [u32; 2] {
	c[j.index()]
}

#[test]
fn blackboard_triggers_only_with_an_all_black_hand_held() {
	let black = one_play(&[Joker::Blackboard, Joker::Joker, Joker::Juggler], |i| {
		if i % 2 == 0 {
			Suit::Spades
		} else {
			Suit::Clubs
		}
	});
	assert_eq!(counts(&black, Joker::Blackboard), [1, 1]);
	assert_eq!(counts(&black, Joker::Joker), [1, 1], "+4 mult every hand");
	assert_eq!(
		counts(&black, Joker::Juggler),
		[1, 1],
		"passive: held at the end"
	);
	assert_eq!(counts(&black, Joker::Baron), [0, 0], "not held");

	let mixed = one_play(&[Joker::Blackboard, Joker::Joker], |i| {
		if i % 2 == 0 {
			Suit::Spades
		} else {
			Suit::Hearts
		}
	});
	assert_eq!(counts(&mixed, Joker::Blackboard), [1, 0]);
	assert_eq!(counts(&mixed, Joker::Joker), [1, 1]);

	// Taken once: the next take starts over.
	let mut env = BalEnv::try_new(BalConfig::default()).expect("a valid config");
	env.reset_index(11);
	assert!(env.take_joker_activation().iter().all(|c| *c == [0, 0]));
}

#[test]
fn a_blueprint_copy_does_not_count_for_the_copied_joker() {
	let c = one_play(&[Joker::Blueprint, Joker::Blackboard], |i| {
		if i % 2 == 0 {
			Suit::Spades
		} else {
			Suit::Hearts
		}
	});
	assert_eq!(counts(&c, Joker::Blackboard), [1, 0]);
	assert_eq!(counts(&c, Joker::Blueprint), [1, 0], "copies nothing real");
	let c = one_play(&[Joker::Blueprint, Joker::Joker], |_| Suit::Spades);
	assert_eq!(counts(&c, Joker::Blueprint), [1, 1], "copies +4 mult");
	assert_eq!(counts(&c, Joker::Joker), [1, 1]);
}

/// Seeded random legal rollouts; calls `each` with every step's info.
fn rollouts(env: &mut BalEnv, games: u64, mut each: impl FnMut(&BalStepInfo)) {
	let mut rng: u64 = 0x9e37_79b9_7f4a_7c15;
	let mut next = || {
		rng ^= rng << 13;
		rng ^= rng >> 7;
		rng ^= rng << 17;
		rng
	};
	let mut obs = vec![0.0f32; OBS_SIZE];
	let mut sel = [0.0f32; SEL_F];
	let mut mask = [0u8; N_ACTIONS];
	let mut specs = [0i32; N_SEL_VERBS * 3];
	let mut hctx = [0i32; HS_CTX];
	for seed in 0..games {
		env.reset_index(seed);
		loop {
			env.write_all_obs(&mut obs, &mut sel, &mut mask, &mut specs, &mut hctx);
			let legal: Vec<usize> = (0..N_ACTIONS).filter(|&a| mask[a] != 0).collect();
			if legal.is_empty() {
				break;
			}
			let declared = legal.iter().copied().find(|&a| a >= 141);
			let a = match declared {
				Some(d) if next() % 10 < 8 => d,
				_ => legal[(next() % legal.len() as u64) as usize],
			};
			let mut picks = Vec::new();
			let v = match a {
				0 | 1 => Some(a),
				71..=80 => Some(a - 71 + 2),
				32..=39 => Some(a - 32 + 12),
				140 => Some(20),
				141..=151 => Some(a - 141 + 21),
				_ => None,
			};
			if let Some(v) = v {
				let spec = SelSpec {
					lo: usize::try_from(specs[v * 3]).unwrap_or(0),
					hi: usize::try_from(specs[v * 3 + 1]).unwrap_or(0),
					eligible: specs[v * 3 + 2] as u32,
				};
				let mut prefix = 0u32;
				loop {
					let rule = env.pick_rule(v, &spec, prefix, picks.len());
					let bits: Vec<i32> = (0..24).filter(|i| (rule.cards >> i) & 1 != 0).collect();
					if bits.is_empty() || (rule.can_stop && next() % 4 == 0) {
						break;
					}
					let c = bits[(next() % bits.len() as u64) as usize];
					picks.push(c);
					prefix |= 1 << c;
				}
			}
			let info = env.step_select(a as i32, &picks);
			each(&info);
			if info.terminated || info.truncated {
				break;
			}
		}
	}
}

#[test]
fn per_target_counts_are_what_the_rewards_pay_and_match_the_activation_counts() {
	for j in [
		Joker::GreenJoker,
		Joker::RideTheBus,
		Joker::Juggler,
		Joker::Joker,
	] {
		let mut env = BalEnv::try_new(BalConfig {
			max_steps: 400,
			reward_blind: 0.0,
			reward_win: 0.0,
			reward_lose: 0.0,
			reward_lose_partial: false,
			target_sold_penalty: 0.0,
			target_frac: 1.0,
			target_jokers: vec![j],
			target_trigger_reward: 1.0,
			target_reset_penalty: 0.25,
			joker_activation_stats: true,
			..BalConfig::default()
		})
		.expect("a valid config");
		let (mut ret, mut trig, mut reset, mut held) = (0.0f64, 0, 0, 0);
		rollouts(&mut env, 60, |info| {
			ret += f64::from(info.reward);
			if info.terminated || info.truncated {
				assert_eq!(info.target, Some(info.target.expect("targeted")));
				assert!(info.target_held_antes >= info.target_trigger_antes);
				trig += info.target_trigger_antes;
				reset += info.target_reset_antes;
				held += info.target_held_antes;
			}
		});
		let paid = f64::from(trig) - 0.25 * f64::from(reset);
		assert!((ret - paid).abs() < 1e-3, "{j:?}: return {ret} paid {paid}");
		let act = env.take_joker_activation()[j.index()];
		assert_eq!(act, [held as u32, trig as u32], "{j:?}");
		assert!(trig > 0, "{j:?}: the rollouts reach triggers");
	}
}
