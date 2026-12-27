//! The boss gauntlet (`boss_gauntlet`): from the winning ante's boss blind
//! select, a fight against each other final boss in an order drawn from the
//! seed, then the game's own boss; each fight from the same game, each won
//! fight paying its share of the run's win; after the last fight the
//! episode goes on as without the gauntlet.

use std::sync::Arc;

use sim::balatro::{
	ACT_END_SHOP, ACT_REROLL_BOSS, ACT_SELECT_BLIND, ACT_SKIP_PACK, BalConfig, BalEnv, BalStepInfo,
	ConfigError, FIGHT_F, N_ACTIONS, N_SEL_VERBS, OBS_SIZE, SEL_F, SPEC_WIDTH, StartPoint,
};
use sim::data::Voucher;
use sim::game::{FinalBoss, Game, State, at_final_boss_select};
use sim::{Challenge, Stake};

mod common;

use common::{play_one_card, step};

const WIN: f32 = 10.0;
const WIN_BONUS: f32 = 3.0;
const EACH: f32 = 0.2;
const COMBO: f32 = 0.5;
const TOTAL: f32 = 5.0 * EACH + COMBO;
const ENDLESS_ANTE: i32 = 10;

/// Blinds rewards with a flat win reward and a win bonus.
fn blinds(endless_ante: i32) -> BalConfig {
	BalConfig {
		max_steps: 5000,
		reward_win: WIN,
		reward_win_bonus: WIN_BONUS,
		endless_ante,
		..BalConfig::default()
	}
}

fn gauntlet(cfg: BalConfig) -> BalConfig {
	BalConfig {
		boss_gauntlet: true,
		gauntlet_each: EACH,
		gauntlet_combo: COMBO,
		..cfg
	}
}

fn weight(boss: FinalBoss) -> f32 {
	if boss == FinalBoss::Combo {
		COMBO
	} else {
		EACH
	}
}

/// The arrays `write_all_obs` writes, and the fight features.
#[derive(Clone, PartialEq, Debug)]
struct View {
	obs: Vec<f32>,
	sel: Vec<f32>,
	mask: Vec<u8>,
	specs: Vec<i32>,
	hctx: Vec<i32>,
	fight: Vec<f32>,
}

fn view(env: &mut BalEnv) -> View {
	let mut v = View {
		obs: vec![0.0; OBS_SIZE],
		sel: vec![0.0; SEL_F],
		mask: vec![0; N_ACTIONS],
		specs: vec![0; N_SEL_VERBS * SPEC_WIDTH],
		hctx: vec![0; env.hand_ctx_len()],
		fight: vec![0.0; FIGHT_F],
	};
	env.write_all_obs(
		&mut v.obs,
		&mut v.sel,
		&mut v.mask,
		&mut v.specs,
		&mut v.hctx,
	);
	env.write_fight_obs(&mut v.fight);
	v
}

/// The boss being fought in a round of the winning ante, from the fight
/// features (a lifted Leaf leaves the blind's own boss unknown).
fn fight_boss(v: &View) -> Option<FinalBoss> {
	let k = v.fight[..FIGHT_F - 1].iter().position(|&x| x == 1.0)?;
	Some(FinalBoss::ALL[k])
}

/// A step of a played episode, with the view before it.
struct Played {
	before: View,
	info: BalStepInfo,
}

/// One step of the plan: each blind beaten with one card, but a boss blind
/// of the winning ante whose boss (from the fight features) `lose` holds,
/// which is lost.
fn one_step(env: &mut BalEnv, lose: impl Fn(FinalBoss) -> bool) -> Played {
	let before = view(env);
	let info = match env.game().flow.state {
		State::BlindSelect => step(env, ACT_SELECT_BLIND, &[]),
		State::SelectingHand => {
			let losing = fight_boss(&before).is_some_and(&lose);
			let g = env.game_mut();
			if losing {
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
	Played { before, info }
}

/// Every step of the episode `env` is at the start of, by [`one_step`],
/// until it ends or `stop` holds before a step.
fn play(
	env: &mut BalEnv, lose: impl Fn(FinalBoss) -> bool, stop: impl Fn(&Game) -> bool,
) -> Vec<Played> {
	let mut out = Vec::new();
	for _ in 0..4000 {
		if stop(env.game()) {
			return out;
		}
		let p = one_step(env, &lose);
		let over = p.info.terminated || p.info.truncated;
		out.push(p);
		if over {
			return out;
		}
	}
	panic!("the episode did not end in 4000 steps");
}

fn new_env(cfg: BalConfig, seed: u64) -> BalEnv {
	let mut env = BalEnv::try_new(cfg).expect("a valid config");
	env.reset_index(seed);
	env
}

fn sum(steps: &[Played]) -> f64 {
	steps.iter().map(|p| f64::from(p.info.reward)).sum()
}

/// The fights' bosses and results, in order, from the steps that end them.
fn fights(steps: &[Played]) -> Vec<(FinalBoss, bool)> {
	steps
		.iter()
		.filter_map(|p| p.info.fight_boss.map(|b| (b, p.info.fight_won)))
		.collect()
}

#[test]
fn six_fights_every_boss_once_the_games_own_last() {
	for seed in 0..6 {
		let mut plain = new_env(blinds(0), seed);
		let without = play(&mut plain, |_| false, |_| false);
		let mut env = new_env(gauntlet(blinds(0)), seed);
		let with = play(&mut env, |_| false, |_| false);
		let fought = fights(&with);
		assert_eq!(fought.len(), 6, "seed {seed}");
		let mut bosses: Vec<FinalBoss> = fought.iter().map(|&(b, _)| b).collect();
		let natural = *bosses.last().expect("six fights");
		assert_ne!(natural, FinalBoss::Combo);
		bosses.sort_by_key(|b| FinalBoss::ALL.iter().position(|x| x == b));
		assert_eq!(bosses, FinalBoss::ALL.to_vec());
		assert!(fought.iter().all(|&(_, won)| won));
		// The game's own boss is the one it plays without the gauntlet.
		let own = without
			.iter()
			.find_map(|p| fight_boss(&p.before))
			.expect("the plain run fights its boss");
		assert_eq!(own, natural, "seed {seed}");
		// Only the trial fights' ends cut the episode.
		let cuts: Vec<usize> = (0..with.len())
			.filter(|&k| with[k].info.fight_end)
			.collect();
		assert_eq!(cuts.len(), 5);
		for &k in &cuts {
			assert!(with[k].info.fight_boss.is_some() && !with[k].info.terminated);
		}
	}
}

#[test]
fn the_order_comes_from_the_seed_not_the_game() {
	let orders: Vec<Vec<FinalBoss>> = (0..12)
		.map(|seed| {
			let mut env = new_env(gauntlet(blinds(0)), seed);
			fights(&play(&mut env, |_| false, |_| false))
				.iter()
				.map(|&(b, _)| b)
				.collect()
		})
		.collect();
	let firsts: Vec<FinalBoss> = orders.iter().map(|o| o[0]).collect();
	assert!(firsts.iter().any(|b| *b != firsts[0]), "the order varies");

	// The same game reached under another seed string (a start point at the
	// boss blind select, reset with two seeds) plays another order.
	let base = base_point(3);
	let order_of = |seed: &str| {
		let mut env = BalEnv::try_new(gauntlet(blinds(0))).expect("a valid config");
		env.set_start(Some(Arc::clone(&base)), false);
		env.reset(seed);
		fights(&play(&mut env, |_| false, |_| false))
			.iter()
			.map(|&(b, _)| b)
			.collect::<Vec<_>>()
	};
	let a = order_of("SEEDA");
	assert_eq!(a, order_of("SEEDA"));
	assert!(
		["SEEDB", "SEEDC", "SEEDD", "SEEDE"]
			.iter()
			.any(|s| order_of(s) != a),
		"the order follows the episode's seed"
	);
}

/// A start point at the winning ante's boss blind select of a fresh run on
/// `seed` (the env's boss fork: no decision waits there when the boss cannot
/// be rerolled).
fn base_point(seed: u64) -> Arc<StartPoint> {
	let cfg = BalConfig {
		boss_forks: true,
		..blinds(0)
	};
	let mut env = new_env(cfg, seed);
	play(
		&mut env,
		|_| false,
		|g| g.run.ante == 8 && g.blind.is_boss(),
	);
	let game = env
		.boss_fork()
		.expect("the run reached the boss blind select");
	assert!(at_final_boss_select(game));
	Arc::new(StartPoint {
		game: game.clone(),
		script: String::new(),
		id: None,
	})
}

#[test]
fn each_fight_starts_from_the_same_game() {
	for seed in [4, 5] {
		let base = base_point(seed);
		let mut env = BalEnv::try_new(gauntlet(blinds(0))).expect("a valid config");
		env.set_start(Some(Arc::clone(&base)), false);
		env.reset_index(seed);
		// Lose every other fight: a loss and a win both lead to the next.
		let steps = play(
			&mut env,
			|b| matches!(b, FinalBoss::Bell | FinalBoss::Combo),
			|_| false,
		);
		let mut starts = vec![0];
		starts.extend(
			(0..steps.len())
				.filter(|&k| steps[k].info.fight_end)
				.map(|k| k + 1),
		);
		assert_eq!(starts.len(), 6);
		for (k, &s) in starts.iter().enumerate() {
			let at = &steps[s].before;
			let boss = fight_boss(at).expect("a fight starts in its round");
			let left = f32::from(5 - u8::try_from(k).expect("six fights")) / 5.0;
			assert_eq!(at.fight[FIGHT_F - 1], left, "fight {k}");
			// A copy of the base with that boss set, as boss_forks plays it.
			let mut copy = BalEnv::try_new(blinds(0)).expect("a valid config");
			copy.start_boss_fork(&base.game, boss)
				.expect("the base is at the boss blind select");
			let fresh = view(&mut copy);
			let same = View {
				fight: at.fight.clone(),
				..fresh
			};
			assert_eq!(&same, at, "seed {seed}, fight {k} ({boss:?})");
		}
	}
}

#[test]
fn the_fights_pay_their_shares_of_the_win() {
	// (lose: which bosses lose; a lost own boss ends the run.)
	let cases: [fn(FinalBoss) -> bool; 4] = [
		|_| false,
		|b| b == FinalBoss::Combo,
		|b| b != FinalBoss::Combo,
		|_| true,
	];
	for (seed, lose) in cases.into_iter().enumerate() {
		let seed = u64::try_from(seed).expect("a small index");
		let mut plain = new_env(blinds(0), seed);
		let without = play(&mut plain, |_| false, |_| false);
		let mut env = new_env(gauntlet(blinds(0)), seed);
		let with = play(&mut env, lose, |_| false);
		let fought = fights(&with);
		let own = fought.last().expect("six fights").0;
		let mut shares = 0.0;
		for p in &with {
			if let Some(boss) = p.info.fight_boss {
				let share = if p.info.fight_won {
					weight(boss) / TOTAL
				} else {
					0.0
				};
				assert!((p.info.win01 - share).abs() < 1e-6, "{boss:?}");
				shares += f64::from(share);
				if p.info.fight_end {
					let pay = share * (WIN + WIN_BONUS);
					assert!((p.info.reward - pay).abs() < 1e-5, "{boss:?}");
				}
			} else {
				assert_eq!(p.info.win01, 0.0);
			}
		}
		let last = with.last().expect("steps").info;
		assert!(last.terminated);
		assert_eq!(last.won, !lose(own), "won: the game's own boss");
		let score: f32 = fought.iter().filter(|f| f.1).map(|&(b, _)| weight(b)).sum();
		assert!((last.gauntlet_score - score).abs() < 1e-6);
		assert!(last.gauntlet_steps > 0);
		// Before the gauntlet the steps are the plain run's.
		let gate = with
			.iter()
			.position(|p| fight_boss(&p.before).is_some())
			.expect("the gauntlet starts");
		for (a, b) in with[..gate].iter().zip(&without) {
			assert_eq!(a.info.reward.to_bits(), b.info.reward.to_bits());
			assert_eq!(a.before, b.before);
		}
		if lose(own) {
			assert_eq!(last.win01, 0.0);
			continue;
		}
		// Won: the plain run's win is paid only as the fights' shares, every
		// other reward as in the plain run.
		assert!(without.last().expect("steps").info.won);
		let others = sum(&without) - f64::from(WIN + WIN_BONUS);
		let expect = others + shares * f64::from(WIN + WIN_BONUS);
		assert!(
			(sum(&with) - expect).abs() < 1e-3,
			"seed {seed}: {} vs {expect}",
			sum(&with)
		);
	}
}

#[test]
fn a_won_gauntlet_goes_on_into_endless_mode() {
	for seed in 0..3 {
		let mut env = new_env(gauntlet(blinds(ENDLESS_ANTE)), seed);
		let steps = play(&mut env, |b| b == FinalBoss::Combo, |_| false);
		let win = steps
			.iter()
			.position(|p| p.info.won_now)
			.expect("the own boss is won");
		assert_eq!(steps.iter().filter(|p| p.info.won_now).count(), 1);
		assert_eq!(
			steps[win].info.fight_boss,
			fights(&steps).last().map(|f| f.0)
		);
		assert!(steps[win].info.gauntlet_score > 0.0 && !steps[win].info.terminated);
		let last = steps.last().expect("steps").info;
		assert!(last.terminated && last.won && last.ante == ENDLESS_ANTE + 1);
		// Past the win: no fight features, Endless Mode's own rewards.
		for p in &steps[win + 1..] {
			assert!(p.before.fight.iter().all(|&x| x == 0.0));
			assert!(p.info.fight_boss.is_none() && p.info.win01 == 0.0);
		}
		assert_eq!(
			last.reward,
			WIN + 1.0,
			"the endless boss pays the win reward and its blind"
		);
	}
}

#[test]
fn the_fight_features_show_the_boss_and_the_fights_left() {
	let mut env = new_env(gauntlet(blinds(0)), 2);
	let steps = play(&mut env, |_| false, |_| false);
	let mut seen = Vec::new();
	for p in &steps {
		let g_round = fight_boss(&p.before);
		if g_round.is_none() {
			assert!(p.before.fight.iter().all(|&x| x == 0.0));
			continue;
		}
		let left = p.before.fight[FIGHT_F - 1];
		if seen.last() != Some(&left) {
			seen.push(left);
		}
	}
	assert_eq!(seen, [1.0, 0.8, 0.6, 0.4, 0.2, 0.0]);

	// Without the gauntlet: the own boss, 0 fights left.
	let mut plain = new_env(blinds(0), 2);
	let without = play(&mut plain, |_| false, |_| false);
	let own = fights(&steps).last().expect("six fights").0;
	let in_round: Vec<&Played> = without
		.iter()
		.filter(|p| fight_boss(&p.before).is_some())
		.collect();
	assert!(!in_round.is_empty());
	for p in in_round {
		assert_eq!(fight_boss(&p.before), Some(own));
		assert_eq!(p.before.fight[FIGHT_F - 1], 0.0);
	}
}

#[test]
fn starts_challenges_and_the_option_off() {
	// A start point at the boss blind select plays the gauntlet from its
	// reset; one past it does not.
	let at = base_point(7);
	let mut env = BalEnv::try_new(gauntlet(blinds(0))).expect("a valid config");
	env.set_start(Some(Arc::clone(&at)), false);
	env.reset_index(0);
	assert_eq!(fights(&play(&mut env, |_| false, |_| false)).len(), 6);

	let mut walk = new_env(blinds(0), 7);
	play(
		&mut walk,
		|_| false,
		|g| g.run.ante == 8 && g.blind.is_boss(),
	);
	let past = Arc::new(StartPoint {
		game: walk.game().clone(),
		script: String::new(),
		id: None,
	});
	let mut env = BalEnv::try_new(gauntlet(blinds(0))).expect("a valid config");
	env.set_start(Some(past), false);
	env.reset_index(0);
	let steps = play(&mut env, |_| false, |_| false);
	assert_eq!(fights(&steps), []);
	assert_eq!(steps.last().expect("steps").info.win01, 1.0);

	// A challenge run plays none.
	let jokerless = BalConfig {
		challenge: Some(Challenge::Jokerless),
		stake: Stake::White,
		..gauntlet(blinds(0))
	};
	let steps = play(&mut new_env(jokerless, 8), |_| false, |_| false);
	assert!(steps.iter().all(|p| p.info.challenge));
	assert_eq!(fights(&steps), []);
	let last = steps.last().expect("steps").info;
	assert!(last.won && last.win01 == 1.0);

	// Off: the gauntlet's fields stay at their defaults, win01 is won_now.
	for p in play(&mut new_env(blinds(ENDLESS_ANTE), 1), |_| false, |_| false) {
		let i = p.info;
		assert_eq!(i.win01, if i.won_now { 1.0 } else { 0.0 });
		assert!(!i.fight_end && i.fight_boss.is_none() && i.gauntlet_score == 0.0);
	}
}

#[test]
fn the_weights_must_be_valid() {
	for (each, combo) in [
		(-0.1, 0.5),
		(0.0, 0.0),
		(f32::NAN, 0.5),
		(0.2, f32::INFINITY),
	] {
		let cfg = BalConfig {
			gauntlet_each: each,
			gauntlet_combo: combo,
			..gauntlet(blinds(0))
		};
		assert!(matches!(
			BalEnv::try_new(cfg).err(),
			Some(ConfigError::GauntletWeights(..))
		));
	}
}

#[test]
fn best_score_and_deckfix_rewards_are_paid_once() {
	// The rewards of a best-score run with deck fixing: the gauntlet's steps
	// change only the win's payment (none here, so the sums are equal).
	let cfg = |endless_ante| BalConfig {
		max_steps: 5000,
		reward_best_score: true,
		reward_deckfix: 2.0,
		endless_ante,
		..BalConfig::default()
	};
	for seed in 0..4 {
		for endless_ante in [0, ENDLESS_ANTE] {
			let without = play(&mut new_env(cfg(endless_ante), seed), |_| false, |_| false);
			let with = play(
				&mut new_env(gauntlet(cfg(endless_ante)), seed),
				|b| b == FinalBoss::Combo,
				|_| false,
			);
			assert_eq!(fights(&with).len(), 6);
			assert!(
				(sum(&with) - sum(&without)).abs() < 1e-3,
				"seed {seed}, endless {endless_ante}: {} vs {}",
				sum(&with),
				sum(&without)
			);
		}
	}
}

#[test]
fn a_start_at_the_boss_select_pays_deckfix_from_its_own_deck() {
	// The previous episode's deck counts must not reach the gauntlet's base.
	let cfg = BalConfig {
		max_steps: 5000,
		reward_best_score: true,
		reward_deckfix: 2.0,
		endless_ante: ENDLESS_ANTE,
		..BalConfig::default()
	};
	for seed in [2, 6] {
		let at = base_point(seed);
		let run = |cfg: BalConfig| {
			let mut env = BalEnv::try_new(cfg).expect("a valid config");
			// (another game first, so the env holds other deck counts)
			env.reset_index(seed + 100);
			play(&mut env, |_| false, |g| g.run.ante == 3);
			env.set_start(Some(Arc::clone(&at)), false);
			env.reset_index(seed);
			play(&mut env, |b| b == FinalBoss::Combo, |_| false)
		};
		let without = run(cfg.clone());
		let with = run(gauntlet(cfg.clone()));
		assert_eq!(fights(&with).len(), 6);
		let drops = |s: &[Played]| -> f64 { s.iter().map(|p| f64::from(p.info.deck_drop)).sum() };
		assert!((drops(&with) - drops(&without)).abs() < 1e-4, "seed {seed}");
		assert!((sum(&with) - sum(&without)).abs() < 1e-3, "seed {seed}");
	}
}

#[test]
fn reroll_is_allowed_at_the_boss_select_and_sets_the_natural_boss() {
	// With Director's Cut and money, REROLL_BOSS is blocked before the ante-8
	// boss select (hide_final_boss), legal at the select, and the post-reroll
	// boss becomes the gauntlet's last (natural) fight while trial fights stay
	// locked.
	let cfg = BalConfig {
		hide_final_boss: true,
		..gauntlet(blinds(0))
	};
	let mut env = new_env(cfg, 4);
	// Give Director's Cut and plenty of dollars before reaching ante 8.
	env.game_mut()
		.history
		.used_vouchers
		.insert(Voucher::DirectorsCut);
	env.game_mut().run.dollars = 50.0;
	env.refresh();

	// Play up to ante-8 boss blind select; REROLL_BOSS stays masked before it.
	for _ in 0..4000 {
		if at_final_boss_select(env.game()) {
			break;
		}
		if env.game().run.ante == 8 {
			assert_eq!(env.action_mask()[ACT_REROLL_BOSS], 0);
		}
		let info = one_step(&mut env, |_| false).info;
		assert!(!info.terminated && !info.truncated);
	}
	assert!(at_final_boss_select(env.game()));
	assert_eq!(env.action_mask()[ACT_REROLL_BOSS], 1);
	let before_boss = FinalBoss::of(env.game().blind_select.boss).expect("showdown boss");

	// Reroll once (Director's Cut allows one reroll per ante, so auto_advance
	// then selects the blind and enters fight 0).
	let reroll = step(&mut env, ACT_REROLL_BOSS, &[]);
	assert!(!reroll.illegal);
	assert_eq!(env.game().flow.state, State::SelectingHand);
	assert_eq!(env.action_mask()[ACT_REROLL_BOSS], 0);

	// Finish all 6 fights; the last fight's boss must be the post-reroll boss
	// (different from before_boss) and all 6 bosses must appear once.
	let steps = play(&mut env, |_| false, |_| false);
	let played = fights(&steps);
	assert_eq!(played.len(), 6);
	let natural = played.last().expect("six fights").0;
	assert_ne!(natural, before_boss);
	let mut seen: Vec<_> = played.iter().map(|&(b, _)| b).collect();
	seen.sort_by_key(|b| FinalBoss::ALL.iter().position(|x| x == b));
	assert_eq!(seen, FinalBoss::ALL.to_vec());
}

#[test]
fn immediate_loss_on_select_blind_still_finishes_the_gauntlet() {
	// An empty deck loses immediately on SelectBlind; the gauntlet must advance
	// through all trial fights and finish cleanly at the last fight.
	let at = base_point(2);
	let mut env = BalEnv::try_new(gauntlet(blinds(0))).expect("a valid config");
	env.set_start(Some(Arc::clone(&at)), false);
	env.reset_index(2);
	// Reset to the base point with Retcon so the env stops at the boss select,
	// empty the deck, then select the blind.
	let mut game = at.game.clone();
	game.history.used_vouchers.insert(Voucher::Retcon);
	game.run.dollars = 50.0;
	game.areas.deck.clear();
	let empty = Arc::new(StartPoint {
		game,
		id: None,
		script: String::new(),
	});
	env.set_start(Some(empty), false);
	env.reset_index(2);
	assert!(at_final_boss_select(env.game()));
	let info = step(&mut env, ACT_SELECT_BLIND, &[]);
	assert!(info.terminated);
	assert!(!info.won);
	assert!(info.fight_boss.is_some());
}
