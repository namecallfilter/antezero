//! The blind-clear reward (`reward_final_blind` with `reward_skip_deferred`,
//! no loss partial credit, no Endless Mode): a cleared blind pays
//! `reward_blind` for itself and for each blind skipped since the last
//! clear, the win pays `reward_win`, and nothing else pays:
//! - a fresh won run pays 24 blinds and the win, whatever it skipped;
//! - a skip is paid with the next clear (+0.5 after one skip, +0.75 after
//!   two) and never by itself, so a run lost after a skip gets nothing for
//!   it;
//! - an episode from a start point is paid only for the blinds after it;
//! - without `reward_final_blind` the blind that wins the run is not paid.

#![allow(clippy::float_cmp, reason = "rewards are exact sums of quarters")]

use std::fs;
use std::path::Path;
use std::sync::Arc;

use sim::balatro::{
	ACT_END_SHOP, ACT_PLAY, ACT_SELECT_BLIND, ACT_SKIP_BLIND, ACT_SKIP_PACK, BalConfig, BalEnv,
	BalStepInfo, load_starts,
};
use sim::game::State;

const BLIND: f32 = 0.25;
const WIN: f32 = 6.0;

fn config() -> BalConfig {
	BalConfig {
		max_steps: 5000,
		reward_blind: BLIND,
		reward_win: WIN,
		reward_win_log: false,
		endless_ante: 0,
		reward_lose_partial: false,
		reward_skip_deferred: true,
		reward_final_blind: true,
		..BalConfig::default()
	}
}

/// How an episode plays its blinds: `skip(ante, blind)` (blind 0 small, 1
/// big) skips that blind where the game allows it, and the blind numbered
/// `lose_at` (counting cleared and skipped blinds from the run's start) is
/// lost.
struct Plan<F: Fn(u32, u32) -> bool> {
	skip: F,
	lose_at: Option<u32>,
}

/// The rewards of every step of the episode `env` is at the start of, and
/// its last step.
fn play<F: Fn(u32, u32) -> bool>(env: &mut BalEnv, plan: &Plan<F>) -> (Vec<f32>, BalStepInfo) {
	let infos = play_steps(env, plan);
	let last = *infos.last().expect("an episode has a step");
	(infos.iter().map(|i| i.reward).collect(), last)
}

/// What every step of the episode `env` is at the start of did.
fn play_steps<F: Fn(u32, u32) -> bool>(env: &mut BalEnv, plan: &Plan<F>) -> Vec<BalStepInfo> {
	let mut infos = Vec::new();
	for _ in 0..2000 {
		let done = env.game().run.blinds_cleared;
		let info = match env.game().flow.state {
			State::BlindSelect => {
				let mask = env.action_mask();
				let a = if (plan.skip)(done / 3 + 1, done % 3) && mask[ACT_SKIP_BLIND] != 0 {
					ACT_SKIP_BLIND
				} else {
					ACT_SELECT_BLIND
				};
				step(env, a, &[])
			}
			State::SelectingHand => {
				let g = env.game_mut();
				if plan.lose_at == Some(done) {
					g.blind.chips = 1e300;
					g.round.hands_left = 1.0;
				} else {
					g.round.chips = g.blind.chips;
				}
				env.refresh();
				play_one_card(env)
			}
			State::Shop => step(env, ACT_END_SHOP, &[]),
			State::TarotPack
			| State::PlanetPack
			| State::SpectralPack
			| State::StandardPack
			| State::BuffoonPack => step(env, ACT_SKIP_PACK, &[]),
			s => panic!("no plan for state {s:?}"),
		};
		infos.push(info);
		if info.terminated || info.truncated {
			return infos;
		}
	}
	panic!("the episode did not end in 2000 steps");
}

fn step(env: &mut BalEnv, a: usize, cards: &[i32]) -> BalStepInfo {
	let info = env.step_select(i32::try_from(a).expect("an action id fits i32"), cards);
	assert!(!info.illegal, "action {a} {cards:?} is legal");
	info
}

/// Plays a hand the game allows: one card if it can (the first such),
/// otherwise the first five or four cards (The Psychic, a forced card).
fn play_one_card(env: &mut BalEnv) -> BalStepInfo {
	let play = i32::try_from(ACT_PLAY).expect("an action id fits i32");
	let n = i32::try_from(env.game().areas.hand.cards.len()).expect("a hand fits i32");
	let singles = (0..n).map(|i| vec![i]);
	for cards in singles.chain([vec![0, 1, 2, 3, 4], vec![0, 1, 2, 3]]) {
		let info = env.step_select(play, &cards);
		if !info.illegal {
			return info;
		}
	}
	panic!("no hand can be played");
}

fn fresh_env(seed: u64, cfg: BalConfig) -> BalEnv {
	let mut env = BalEnv::try_new(cfg).expect("a valid config");
	env.reset_index(seed);
	env
}

#[test]
fn a_fresh_win_pays_twelve_whatever_it_skips() {
	let plans: [&dyn Fn(u32, u32) -> bool; 3] =
		[&|_, _| false, &|ante, _| ante % 2 == 0, &|_, _| true];
	for seed in 0..4 {
		for skip in plans {
			let mut env = fresh_env(seed, config());
			let (rewards, last) = play(&mut env, &Plan {
				skip,
				lose_at: None,
			});
			assert!(
				last.won && last.terminated,
				"seed {seed}: the run is won and ends"
			);
			assert_eq!(rewards.iter().sum::<f32>(), 12.0, "seed {seed}");
			// The winning boss pays itself, the ante's skipped blinds and the win.
			let last_ante_skips = (0..2).filter(|&b| skip(8, b)).count();
			let skips = f32::from(u8::try_from(last_ante_skips).expect("at most 2 skips"));
			assert_eq!(
				*rewards.last().expect("steps"),
				BLIND * (1.0 + skips) + WIN,
				"seed {seed}"
			);
		}
	}
}

#[test]
fn a_skip_is_paid_with_the_next_clear() {
	// Skip the small blind, clear the big one: +0.5 at the big blind's clear.
	let mut env = fresh_env(1, config());
	let (rewards, _) = play(&mut env, &Plan {
		skip: |ante, blind| ante == 1 && blind == 0,
		lose_at: Some(3),
	});
	let paid: Vec<f32> = rewards.into_iter().filter(|&r| r != 0.0).collect();
	assert_eq!(
		paid,
		[0.5, 0.25],
		"big blind +0.5 (with the skip), boss +0.25"
	);

	// Skip small and big, clear the boss: +0.75.
	let mut env = fresh_env(2, config());
	let (rewards, _) = play(&mut env, &Plan {
		skip: |ante, _| ante == 1,
		lose_at: Some(3),
	});
	let paid: Vec<f32> = rewards.into_iter().filter(|&r| r != 0.0).collect();
	assert_eq!(paid, [0.75]);
}

#[test]
fn a_skip_then_a_loss_pays_nothing() {
	for seed in 0..4 {
		let mut env = fresh_env(seed, config());
		let (rewards, last) = play(&mut env, &Plan {
			skip: |ante, blind| ante == 1 && blind == 0,
			lose_at: Some(1),
		});
		assert!(last.terminated && !last.won);
		assert!(
			rewards.iter().all(|&r| r == 0.0),
			"seed {seed}: {rewards:?}"
		);
	}
	// No partial credit: a lost blind with chips scored pays nothing either.
	let mut env = fresh_env(5, config());
	let (rewards, _) = play(&mut env, &Plan {
		skip: |_, _| false,
		lose_at: Some(2),
	});
	assert_eq!(rewards.iter().sum::<f32>(), 0.5);
}

#[test]
fn a_start_point_is_paid_only_for_the_blinds_after_it() {
	// A start at the big blind after a skipped small blind: the skip came
	// before the episode, so the big blind's clear pays only itself.
	let points = load_starts("seed SKIPSTRT deck b_red stake 1\nskip\n", &[1]).expect("a script");
	let mut env = BalEnv::try_new(config()).expect("a valid config");
	env.set_start(
		Some(Arc::new(points.into_iter().next().expect("one point"))),
		true,
	);
	env.reset_index(7);
	assert_eq!(env.game().run.blinds_cleared, 1);
	let (rewards, last) = play(&mut env, &Plan {
		skip: |_, _| false,
		lose_at: None,
	});
	assert!(last.won);
	assert_eq!(rewards.iter().sum::<f32>(), WIN + BLIND * 23.0);
	assert_eq!(rewards.iter().copied().find(|&r| r != 0.0), Some(BLIND));

	// A recorded Gold Stake run at the ante 4 blind selection: the blinds
	// left and the win.
	let pool = Path::new(env!("CARGO_MANIFEST_DIR")).join("../agent/pools/human_gold_v2_ante6");
	let script = fs::read_to_string(pool.join("recordings/20261111-140429_U8154MX5_b_red_s8.bal"))
		.expect("the pool's recording");
	let point = load_starts(&script, &[104])
		.expect("a start point")
		.remove(0);
	assert_eq!(point.game.run.ante, 4);
	let before = point.game.run.blinds_cleared;
	assert!(before >= 9, "three antes cleared before the start");
	let mut env = BalEnv::try_new(config()).expect("a valid config");
	env.set_start(Some(Arc::new(point)), true);
	env.reset_index(8);
	let (rewards, last) = play(&mut env, &Plan {
		skip: |_, _| false,
		lose_at: None,
	});
	assert!(last.won);
	let left = f32::from(u16::try_from(24 - before).expect("at most 24 blinds"));
	assert_eq!(rewards.iter().sum::<f32>(), WIN + BLIND * left);
}

#[test]
fn without_reward_final_blind_the_winning_blind_is_not_paid() {
	let cfg = BalConfig {
		reward_final_blind: false,
		..config()
	};
	let mut env = fresh_env(0, cfg);
	let (rewards, last) = play(&mut env, &Plan {
		skip: |_, _| false,
		lose_at: None,
	});
	assert!(last.won);
	assert_eq!(rewards.iter().sum::<f32>(), WIN + BLIND * 23.0);
	assert_eq!(*rewards.last().expect("steps"), WIN);
}

#[test]
fn won_now_marks_the_winning_step_once() {
	let plan = Plan {
		skip: |_, _| false,
		lose_at: None,
	};
	// Without Endless Mode: the terminal win step.
	let infos = play_steps(&mut fresh_env(3, config()), &plan);
	let wins: Vec<usize> = (0..infos.len()).filter(|&k| infos[k].won_now).collect();
	assert_eq!(wins, [infos.len() - 1], "only the last step");
	assert!(infos[infos.len() - 1].won);

	// In Endless Mode up to ante 9: the step that beat the ante-8 boss, and
	// not the step that ends the episode past it.
	let endless = BalConfig {
		endless_ante: 9,
		..config()
	};
	let infos = play_steps(&mut fresh_env(3, endless), &plan);
	let wins: Vec<usize> = (0..infos.len()).filter(|&k| infos[k].won_now).collect();
	assert_eq!(wins.len(), 1, "one winning step");
	let k = wins[0];
	assert!(k + 1 < infos.len(), "the episode goes on after the win");
	assert!(!infos[k].terminated && infos[k].ante > 8);
	assert_eq!(infos[k - 1].ante, 8);
	let end = infos[infos.len() - 1];
	assert!(end.terminated && end.won && !end.won_now);

	// A lost run never sets it.
	let lost_run = play_steps(&mut fresh_env(4, config()), &Plan {
		skip: |_, _| false,
		lose_at: Some(5),
	});
	assert!(lost_run.iter().all(|i| !i.won_now));
}
