//! The best-score scale and the win bonuses:
//! - `reward_best_score_scale` multiplies every best-score payment, so a
//!   game's best-score return is the scale times `log10` of its best hand;
//! - `reward_win_bonus` is paid once, at the step that wins the run, in
//!   every mode, whether the episode ends there or goes on in Endless Mode;
//! - `reward_endless_bonus` is paid once, at the step that beats the boss of
//!   `endless_ante`, and never by a lost Endless Mode episode;
//! - a start point before the win gets the win bonus, one past it does not;
//! - with the deck-fixing reward on, the bonuses stay out of the deck-fixing
//!   part (`reward_deckfix` x `deck_drop`) of a step's reward.

use std::sync::Arc;

use sim::balatro::{
	ACT_END_SHOP, ACT_SELECT_BLIND, ACT_SKIP_PACK, BalConfig, BalEnv, BalStepInfo, ConfigError,
	StartPoint,
};
use sim::data::Suit;
use sim::game::{Game, State};

mod common;

use common::{play_one_card, step};

const SCALE: f32 = 0.1;
const WIN_BONUS: f32 = 3.0;
const ENDLESS_BONUS: f32 = 5.0;
const ENDLESS_ANTE: i32 = 10;

fn best_score(endless_ante: i32) -> BalConfig {
	BalConfig {
		max_steps: 5000,
		reward_best_score: true,
		endless_ante,
		..BalConfig::default()
	}
}

fn with_bonuses(cfg: BalConfig) -> BalConfig {
	BalConfig {
		reward_win_bonus: WIN_BONUS,
		reward_endless_bonus: ENDLESS_BONUS,
		..cfg
	}
}

/// How an episode is played: every blind is beaten with one card, except
/// the one numbered `lose_at` (counting the blinds cleared since the run's
/// start), which is lost; `edit` changes the game at each shop before it is
/// left.
struct Plan<E: FnMut(&mut Game)> {
	lose_at: Option<u32>,
	edit: E,
}

/// Every step of the episode `env` is at the start of, until it ends or
/// `stop` holds of the game before a step.
fn play<E: FnMut(&mut Game)>(
	env: &mut BalEnv, plan: &mut Plan<E>, stop: impl Fn(&Game) -> bool,
) -> Vec<BalStepInfo> {
	let mut infos = Vec::new();
	for _ in 0..3000 {
		if stop(env.game()) {
			return infos;
		}
		let info = match env.game().flow.state {
			State::BlindSelect => step(env, ACT_SELECT_BLIND, &[]),
			State::SelectingHand => {
				let lose = plan.lose_at == Some(env.game().run.blinds_cleared);
				let g = env.game_mut();
				if lose {
					g.blind.chips = 1e300;
					g.round.hands_left = 1.0;
				} else {
					g.round.chips = g.blind.chips;
				}
				env.refresh();
				play_one_card(env)
			}
			State::Shop => {
				(plan.edit)(env.game_mut());
				env.refresh();
				step(env, ACT_END_SHOP, &[])
			}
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
	panic!("the episode did not end in 3000 steps");
}

/// The steps of a whole episode of a fresh run on `seed`.
fn episode(cfg: BalConfig, seed: u64, lose_at: Option<u32>) -> Vec<BalStepInfo> {
	let mut env = BalEnv::try_new(cfg).expect("a valid config");
	env.reset_index(seed);
	play(
		&mut env,
		&mut Plan {
			lose_at,
			edit: |_| {},
		},
		|_| false,
	)
}

/// What `with` paid on each step over `without`, the same episode played
/// under other rewards. The two must have taken the same steps.
fn extra(with: &[BalStepInfo], without: &[BalStepInfo]) -> Vec<f32> {
	assert_eq!(with.len(), without.len(), "the same episode");
	with.iter()
		.zip(without)
		.map(|(a, b)| {
			assert_eq!(
				(a.ante, a.round, a.hand_score),
				(b.ante, b.round, b.hand_score)
			);
			a.reward - b.reward
		})
		.collect()
}

/// The steps that paid something extra, with what they paid to 4
/// decimals: `(r + bonus) - r` is the bonus only up to rounding when the
/// step's own reward `r` is not 0. The other steps' rewards are computed
/// alike, so they differ by exactly 0.
fn paid(extra: &[f32]) -> Vec<(usize, f32)> {
	extra
		.iter()
		.enumerate()
		.filter(|&(_, &x)| x != 0.0)
		.map(|(k, &x)| (k, (x * 1e4).round() / 1e4))
		.collect()
}

/// The index of the step that won the run.
fn win_step(infos: &[BalStepInfo]) -> usize {
	let wins: Vec<usize> = infos
		.iter()
		.enumerate()
		.filter(|(_, i)| i.won_now)
		.map(|(k, _)| k)
		.collect();
	assert_eq!(wins.len(), 1, "one winning step");
	wins[0]
}

fn best_hand(infos: &[BalStepInfo]) -> f64 {
	infos.iter().map(|i| i.hand_score).fold(1.0, f64::max)
}

fn sum(infos: &[BalStepInfo]) -> f64 {
	infos.iter().map(|i| f64::from(i.reward)).sum()
}

#[test]
fn the_scale_multiplies_each_best_score_payment() {
	for (seed, endless_ante) in [(0, 0), (1, 0), (2, ENDLESS_ANTE)] {
		let plain = episode(best_score(endless_ante), seed, None);
		let scaled = BalConfig {
			reward_best_score_scale: SCALE,
			..best_score(endless_ante)
		};
		let scaled = episode(scaled, seed, None);
		assert_eq!(plain.len(), scaled.len());
		for (a, b) in scaled.iter().zip(&plain) {
			assert!(
				(a.reward - SCALE * b.reward).abs() < 1e-6,
				"seed {seed}: {} vs {SCALE} x {}",
				a.reward,
				b.reward
			);
		}
		let best = best_hand(&plain);
		assert!(best > 1.0, "seed {seed}: a hand scored");
		assert!((sum(&plain) - best.log10()).abs() < 1e-5);
		assert!((sum(&scaled) - f64::from(SCALE) * best.log10()).abs() < 1e-5);
	}
}

#[test]
fn the_win_bonus_is_paid_once_at_the_winning_step() {
	let modes = [
		best_score(0),
		best_score(ENDLESS_ANTE),
		BalConfig {
			reward_win_log: true,
			..BalConfig::default()
		},
		BalConfig {
			endless_ante: ENDLESS_ANTE,
			..BalConfig::default()
		},
	];
	for (k, cfg) in modes.into_iter().enumerate() {
		let seed = u64::try_from(k).expect("a small index");
		let without = episode(cfg.clone(), seed, None);
		let with = episode(
			BalConfig {
				reward_win_bonus: WIN_BONUS,
				..cfg.clone()
			},
			seed,
			None,
		);
		let win = win_step(&with);
		assert_eq!(paid(&extra(&with, &without)), [(win, WIN_BONUS)], "{cfg:?}");
		let last = with.last().expect("steps");
		assert!(last.terminated && last.won);
		// Without Endless Mode the win ends the episode; in it, play goes on.
		assert_eq!(win + 1 == with.len(), cfg.endless_ante == 0);
	}
}

#[test]
fn the_endless_bonus_is_paid_once_at_the_endless_ante_boss() {
	for seed in 0..3 {
		let cfg = best_score(ENDLESS_ANTE);
		let without = episode(cfg.clone(), seed, None);
		let with = episode(with_bonuses(cfg), seed, None);
		let win = win_step(&with);
		let end = with.len() - 1;
		assert_eq!(
			paid(&extra(&with, &without)),
			[(win, WIN_BONUS), (end, ENDLESS_BONUS)],
			"seed {seed}"
		);
		assert!(with[end].terminated && with[end].won);
		assert_eq!(
			with[end].ante,
			ENDLESS_ANTE + 1,
			"past the endless_ante boss"
		);
		assert_eq!(with[end - 1].ante, ENDLESS_ANTE);
	}
}

#[test]
fn a_lost_run_pays_no_bonus() {
	// Lost before the win: nothing; lost in Endless Mode (at the ante-9 big
	// blind, the 26th blind, or at the boss of `endless_ante`, the 30th):
	// the win bonus only.
	for (cfg, lose_at, bonus) in [
		(best_score(0), 5, None),
		(best_score(ENDLESS_ANTE), 5, None),
		(best_score(ENDLESS_ANTE), 25, Some((9, WIN_BONUS))),
		(
			best_score(ENDLESS_ANTE),
			29,
			Some((ENDLESS_ANTE, WIN_BONUS)),
		),
	] {
		let without = episode(cfg.clone(), 0, Some(lose_at));
		let with = episode(with_bonuses(cfg), 0, Some(lose_at));
		let last = with.last().expect("steps");
		assert!(last.terminated);
		let extra = extra(&with, &without);
		match bonus {
			None => {
				assert!(!last.won);
				assert_eq!(paid(&extra), []);
			}
			Some((ante, b)) => {
				assert!(last.ante == ante && last.won, "an Endless Mode loss");
				assert_eq!(paid(&extra), [(win_step(&with), b)]);
			}
		}
	}
}

/// A start point at the game that a fresh run on `seed` reaches first where
/// `at` holds.
fn start_at(cfg: BalConfig, seed: u64, at: impl Fn(&Game) -> bool) -> StartPoint {
	let mut env = BalEnv::try_new(cfg).expect("a valid config");
	env.reset_index(seed);
	play(
		&mut env,
		&mut Plan {
			lose_at: None,
			edit: |_| {},
		},
		&at,
	);
	assert!(at(env.game()), "the run reaches the start point");
	StartPoint {
		game: env.game().clone(),
		script: String::new(),
		id: None,
	}
}

/// The steps of an episode from `point`.
fn episode_from(cfg: BalConfig, point: &Arc<StartPoint>) -> Vec<BalStepInfo> {
	let mut env = BalEnv::try_new(cfg).expect("a valid config");
	env.set_start(Some(Arc::clone(point)), false);
	env.reset_index(0);
	play(
		&mut env,
		&mut Plan {
			lose_at: None,
			edit: |_| {},
		},
		|_| false,
	)
}

#[test]
fn a_start_point_past_the_win_gets_no_win_bonus() {
	let cfg = best_score(ENDLESS_ANTE);
	let blind_select =
		|ante: i32| move |g: &Game| g.run.ante == ante && g.flow.state == State::BlindSelect;
	// At the ante-8 blind selection: the win and the second win.
	let before = Arc::new(start_at(cfg.clone(), 4, blind_select(8)));
	let without = episode_from(cfg.clone(), &before);
	let with = episode_from(with_bonuses(cfg.clone()), &before);
	let end = with.len() - 1;
	assert_eq!(paid(&extra(&with, &without)), [
		(win_step(&with), WIN_BONUS),
		(end, ENDLESS_BONUS)
	]);

	// At the ante-9 blind selection, in Endless Mode: the second win only.
	let past = Arc::new(start_at(cfg.clone(), 4, blind_select(9)));
	assert!(past.game.run_won());
	let without = episode_from(cfg.clone(), &past);
	let with = episode_from(with_bonuses(cfg), &past);
	assert!(with.iter().all(|i| !i.won_now));
	let end = with.len() - 1;
	assert!(with[end].terminated && with[end].won);
	assert_eq!(paid(&extra(&with, &without)), [(end, ENDLESS_BONUS)]);

	// The same point without Endless Mode: the first blind beaten ends the
	// episode as a won run, which pays no win bonus.
	let without = episode_from(best_score(0), &past);
	let with = episode_from(with_bonuses(best_score(0)), &past);
	let last = with.last().expect("steps");
	assert!(last.terminated && last.won && last.blinds == 1);
	assert_eq!(paid(&extra(&with, &without)), []);
}

#[test]
fn the_bonuses_stay_out_of_the_deck_fixing_part() {
	const DECKFIX: f32 = 2.0;
	let cfg = BalConfig {
		reward_deckfix: DECKFIX,
		reward_best_score_scale: SCALE,
		..best_score(ENDLESS_ANTE)
	};
	// Drop the Hearts from the draw pile at the ante-3 shops and the Spades
	// at the ante-8 shops: the next round starts pay the deck-fixing reward.
	let run = |cfg: BalConfig| {
		let mut env = BalEnv::try_new(cfg).expect("a valid config");
		env.reset_index(5);
		play(
			&mut env,
			&mut Plan {
				lose_at: None,
				edit: |g: &mut Game| {
					let suit = match g.run.ante {
						3 => Suit::Hearts,
						8 => Suit::Spades,
						_ => return,
					};
					g.areas.deck.retain(|c| c.suit != suit);
				},
			},
			|_| false,
		)
	};
	let without = run(cfg.clone());
	let with = run(with_bonuses(cfg));
	let fixed = with.iter().filter(|i| i.deck_drop > 0.0).count();
	assert_eq!(fixed, 2, "two deck-fixing round starts");
	// The source part (the reward minus the deck-fixing part) carries the
	// bonuses; the deck-fixing part is the same.
	let src = |i: &BalStepInfo| i.reward - DECKFIX * i.deck_drop;
	let mut src_extra = Vec::new();
	for (a, b) in with.iter().zip(&without) {
		assert_eq!(a.deck_drop.to_bits(), b.deck_drop.to_bits());
		src_extra.push(src(a) - src(b));
	}
	let win = win_step(&with);
	let end = with.len() - 1;
	assert_eq!(paid(&src_extra), [(win, WIN_BONUS), (end, ENDLESS_BONUS)]);
	let drops: f64 = with.iter().map(|i| f64::from(i.deck_drop)).sum();
	let expect = f64::from(SCALE) * best_hand(&with).log10()
		+ f64::from(WIN_BONUS + ENDLESS_BONUS)
		+ f64::from(DECKFIX) * drops;
	assert!(
		(sum(&with) - expect).abs() < 1e-4,
		"{} vs {expect}",
		sum(&with)
	);
}

#[test]
fn bad_values_are_refused() {
	let refused = |cfg: BalConfig| BalEnv::try_new(cfg).err();
	for x in [0.0, -1.0, f32::NAN, f32::INFINITY] {
		let cfg = BalConfig {
			reward_best_score_scale: x,
			..best_score(0)
		};
		assert!(
			matches!(refused(cfg), Some(ConfigError::BestScoreScale(_))),
			"scale {x}"
		);
	}
	for x in [-1.0, f32::NAN, f32::INFINITY] {
		let win = BalConfig {
			reward_win_bonus: x,
			..BalConfig::default()
		};
		let endless = BalConfig {
			reward_endless_bonus: x,
			..BalConfig::default()
		};
		assert!(matches!(refused(win), Some(ConfigError::WinBonus(_))));
		assert!(matches!(
			refused(endless),
			Some(ConfigError::EndlessBonus(_))
		));
	}
	let defaults = BalConfig::default();
	assert_eq!(
		(
			defaults.reward_best_score_scale,
			defaults.reward_win_bonus,
			defaults.reward_endless_bonus
		),
		(1.0, 0.0, 0.0)
	);
}
