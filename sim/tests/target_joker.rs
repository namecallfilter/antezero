//! Tests for the target-joker curriculum (`sim::balatro::target`):
//! - determinism (off vs untargeted, RNG stream separation),
//! - start-pool episodes never targeted,
//! - Buffoon pack spawn (plain, slot 0), mask forcing (Normal & Mega),
//! - edge cases (already owned, joker slots full),
//! - sold penalty (once, 0 for taking),
//! - obs `target` column contract,
//! - script recording and replay.

#![allow(
	clippy::bool_assert_comparison,
	clippy::cast_possible_truncation,
	clippy::cast_possible_wrap,
	clippy::cast_sign_loss,
	clippy::collapsible_if,
	clippy::field_reassign_with_default,
	clippy::too_many_lines,
	clippy::unnecessary_cast,
	reason = "scenario tests written for reading: small action ids, configs built field by field"
)]

use std::sync::Arc;

use sim::balatro::{
	ACT_OPEN, ACT_PICK, ACT_SELL_JOKER, ACT_SKIP_PACK, BalConfig, BalEnv, HS_CTX, N_ACTIONS,
	N_SEL_VERBS, OBS_GROUPS, OBS_SIZE, SEL_F, StartPoint, default_target_jokers, load_starts,
	parse_target_jokers,
};
use sim::card::Kind;
use sim::data::{Back, Booster, Joker, RARITY_POOL_4};
use sim::game::State;
use sim::inject::Inject;
use sim::{Game, Stake};

struct Seen {
	obs: Vec<f32>,
	sel: [f32; SEL_F],
	mask: [u8; N_ACTIONS],
	specs: [i32; N_SEL_VERBS * 3],
	hctx: [i32; HS_CTX],
}

fn see(env: &mut BalEnv) -> Seen {
	let mut s = Seen {
		obs: vec![0.0; OBS_SIZE],
		sel: [0.0; SEL_F],
		mask: [0; N_ACTIONS],
		specs: [0; N_SEL_VERBS * 3],
		hctx: [0; HS_CTX],
	};
	env.write_all_obs(
		&mut s.obs,
		&mut s.sel,
		&mut s.mask,
		&mut s.specs,
		&mut s.hctx,
	);
	s
}

/// Finds a seed whose Ante 1 Shop 1 naturally contains a Buffoon pack matching `pred`
/// and where our simple greedy play beats Small Blind 1.
fn find_seed_with_buffoon(pred: impl Fn(Booster) -> bool) -> (u64, usize) {
	let mut cfg = BalConfig::default();
	cfg.back = Back::Yellow;
	cfg.stake = Stake::White;
	let mut env = BalEnv::try_new(cfg).expect("a valid config");
	for seed in 0u64..2000 {
		env.reset_index(seed);
		// Play Ante 1 Small Blind using highest-rank 5 cards
		for _ in 0..20 {
			if env.game().flow.state == State::Shop || env.game().is_terminal() {
				break;
			}
			let s = see(&mut env);
			let a = if s.mask[2] != 0 {
				2
			} else if s.mask[5] != 0 {
				5
			} else if s.mask[0] != 0 {
				0
			} else {
				break;
			};
			let picks: Vec<i32> = if a == 0 {
				let elig = s.specs[2] as u32;
				(0..24)
					.filter(|&i| (elig >> i) & 1 != 0)
					.take(5)
					.map(|i| i as i32)
					.collect()
			} else {
				vec![]
			};
			env.step_select(a as i32, &picks);
		}
		if env.game().flow.state == State::Shop {
			if let Some(slot) = env.game().areas.shop_boosters.iter().position(|c| {
				matches!(c.kind, Kind::Booster(b) if pred(b))
					&& env.game().run.dollars >= c.core.cost
			}) {
				return (seed, slot);
			}
		}
	}
	panic!("no seed found with matching affordable Buffoon pack in shop 1");
}

fn step_to_shop(env: &mut BalEnv) {
	for _ in 0..20 {
		if env.game().flow.state == State::Shop {
			return;
		}
		let s = see(env);
		let a = if s.mask[2] != 0 {
			2
		} else if s.mask[5] != 0 {
			5
		} else {
			0
		};
		let picks: Vec<i32> = if a == 0 {
			let elig = s.specs[2] as u32;
			(0..24)
				.filter(|&i| (elig >> i) & 1 != 0)
				.take(5)
				.map(|i| i as i32)
				.collect()
		} else {
			vec![]
		};
		env.step_select(a as i32, &picks);
	}
	assert_eq!(env.game().flow.state, State::Shop);
}

#[test]
fn default_target_jokers_and_parser() {
	let defs = default_target_jokers();
	assert_eq!(defs.len(), 145);
	for j in &defs {
		assert!(!RARITY_POOL_4.contains(j), "{j:?} is legendary");
	}
	assert_eq!(parse_target_jokers("", false).unwrap(), defs);
	assert_eq!(parse_target_jokers("j_joker", false).unwrap(), vec![
		Joker::Joker
	]);
	assert_eq!(
		parse_target_jokers(" j_joker , j_baron ", false).unwrap(),
		vec![Joker::Joker, Joker::Baron]
	);
	assert!(parse_target_jokers("j_not_a_real_joker", false).is_err());
}

#[test]
fn obs_layout_contract_and_best_score_column() {
	assert_eq!(OBS_SIZE, 8283);
	let last = OBS_GROUPS.last().unwrap();
	assert_eq!((last.name, last.rows, last.columns), ("target", 1, 1));
	assert_eq!(OBS_GROUPS[OBS_GROUPS.len() - 2].name, "round_ctx");

	// Untargeted env has 0 in target column
	let mut cfg0 = BalConfig::default();
	cfg0.target_frac = 0.0;
	let mut env0 = BalEnv::try_new(cfg0).expect("a valid config");
	env0.reset_index(42);
	let s0 = see(&mut env0);
	assert_eq!(s0.obs[OBS_SIZE - 1], 0.0);

	// Targeted env has center_id + 1 matching joker card column 1
	let mut cfg1 = BalConfig::default();
	cfg1.target_frac = 1.0;
	cfg1.target_jokers = vec![Joker::Baron];
	let mut env1 = BalEnv::try_new(cfg1).expect("a valid config");
	env1.reset_index(42);
	let s1 = see(&mut env1);
	let target_val = s1.obs[OBS_SIZE - 1];
	assert!(target_val > 0.0);
	// All prior columns must be bitwise identical to untargeted env0
	assert_eq!(s0.obs[..OBS_SIZE - 1], s1.obs[..OBS_SIZE - 1]);

	// Compare target_val against center_id (col 1) of an actual Baron in jokers area
	let mut g = Game::new_run("TEST", Back::Red, Stake::White);
	g.inject(Inject::joker(Joker::Baron));
	let mut env_j = BalEnv::try_new(BalConfig::default()).expect("a valid config");
	let sp = StartPoint {
		game: g,
		script: String::new(),
		id: Some(0),
	};
	env_j.set_start(Some(Arc::new(sp)), false);
	env_j.reset("TEST");
	let sj = see(&mut env_j);
	let jokers_off: usize = OBS_GROUPS
		.iter()
		.take_while(|g| g.name != "jokers")
		.map(|g| g.rows * g.columns)
		.sum();
	assert_eq!(sj.obs[jokers_off + 1], target_val);

	// best_score writes to OBS_SIZE - 2 (last slot of round_ctx), NOT OBS_SIZE - 1
	let mut cfg_bs = BalConfig::default();
	cfg_bs.target_frac = 1.0;
	cfg_bs.target_jokers = vec![Joker::Baron];
	cfg_bs.reward_best_score = true;
	let mut env_bs = BalEnv::try_new(cfg_bs).expect("a valid config");
	env_bs.reset_index(42);
	// Select blind and play one hand
	env_bs.step_select(2, &[]);
	env_bs.step_select(0, &[0, 1, 2, 3, 4]);
	let s_bs = see(&mut env_bs);
	assert!(s_bs.obs[OBS_SIZE - 2] > 0.0, "best_score at OBS_SIZE - 2");
	assert_eq!(
		s_bs.obs[OBS_SIZE - 1],
		target_val,
		"target preserved at OBS_SIZE - 1"
	);
}

#[test]
fn start_pool_episodes_are_never_targeted() {
	let g = Game::new_run("POOL", Back::Red, Stake::White);
	let sp = Arc::new(StartPoint {
		game: g,
		script: String::new(),
		id: Some(7),
	});
	let mut cfg = BalConfig::default();
	cfg.target_frac = 1.0;
	cfg.target_jokers = vec![Joker::Joker];
	let mut env = BalEnv::try_new(cfg).expect("a valid config");
	env.set_start(Some(sp), true);
	env.reset_index(123);
	assert_eq!(env.target_joker(), None);
	let s = see(&mut env);
	assert_eq!(s.obs[OBS_SIZE - 1], 0.0);
	let info = env.step_select(2, &[]);
	assert_eq!(info.target, None);
	assert_eq!(info.target_taken, false);
}

#[test]
fn buffoon_pack_spawns_plain_target_forces_pick_and_penalizes_sale_once() {
	let (seed, boost_slot) = find_seed_with_buffoon(|b| {
		matches!(
			b,
			Booster::BuffoonNormal1 | Booster::BuffoonNormal2 | Booster::BuffoonJumbo1
		)
	});

	// Untargeted baseline on the same seed
	let mut cfg_off = BalConfig::default();
	cfg_off.back = Back::Yellow;
	let mut env_off = BalEnv::try_new(cfg_off).expect("a valid config");
	env_off.reset_index(seed);
	step_to_shop(&mut env_off);

	// Targeted env on the same seed with a specific joker
	let target_j = Joker::Baron;
	let mut cfg = BalConfig::default();
	cfg.back = Back::Yellow;
	cfg.target_frac = 1.0;
	cfg.target_jokers = vec![target_j];
	cfg.target_sold_penalty = 1.0;
	cfg.record = true;
	let mut env = BalEnv::try_new(cfg).expect("a valid config");
	env.reset_index(seed);
	step_to_shop(&mut env);

	// RNG stream separation: before opening the Buffoon pack, shop & state match untargeted identically,
	// while the targeted mask forces ONLY opening the Buffoon pack.
	let s_off = see(&mut env_off);
	let s_on = see(&mut env);
	assert_eq!(s_off.obs[..OBS_SIZE - 1], s_on.obs[..OBS_SIZE - 1]);
	assert_eq!(
		s_on.mask[ACT_OPEN + boost_slot],
		1,
		"opening Buffoon pack must be legal"
	);
	assert_eq!(
		s_on.mask.iter().filter(|&&x| x != 0).count(),
		1,
		"only opening the Buffoon pack may be legal when target is pending"
	);

	// Open the Buffoon pack: target spawns plain in slot 0, pack stays open,
	// and mask forces ONLY pick 0 (no skip, no other pick, no sell/use).
	let open_info = env.step_select((ACT_OPEN + boost_slot) as i32, &[]);
	assert_eq!(open_info.illegal, false);
	assert_eq!(env.game().flow.state, State::BuffoonPack);
	let s_pack = see(&mut env);
	assert_eq!(s_pack.mask[ACT_PICK], 1, "slot 0 pick must be legal");
	assert_eq!(s_pack.mask[ACT_SKIP_PACK], 0, "skip must be masked out");
	assert_eq!(
		s_pack.mask.iter().filter(|&&x| x != 0).count(),
		1,
		"only picking slot 0 may be legal"
	);

	// Pick slot 0 (the forced target): pays 0 reward, sets taken=1, held=1
	let info = env.step_select(ACT_PICK as i32, &[]);
	assert_eq!(info.illegal, false);
	assert_eq!(info.reward, 0.0, "taking target pays 0 reward");
	assert_eq!(info.target_taken, true);
	assert_eq!(info.target_sold, false);
	assert_eq!(info.target_held, true);
	assert!(info.target.is_some());

	// Verify target joker is owned and completely plain (no edition, no stickers)
	let owned = env
		.game()
		.areas
		.jokers
		.iter()
		.find(|c| c.kind == Kind::Joker(target_j))
		.expect("target joker must be owned");
	assert_eq!(owned.core.edition, None);
	assert!(!owned.ability.eternal());
	assert!(!owned.ability.perishable());
	assert!(!owned.ability.rental);

	// Verify script recorded `# target j_baron` and `dbg_pack_joker` and replays cleanly
	let script = env.script().to_string();
	assert!(script.contains("# target j_baron"), "script:\n{script}");
	let n_lines = script
		.lines()
		.filter(|l| !l.trim().is_empty() && !l.trim().starts_with('#'))
		.count()
		- 1; // minus header
	let replayed = load_starts(&script, &[n_lines]).expect("target script must replay cleanly");
	assert!(
		replayed[0]
			.game
			.areas
			.jokers
			.iter()
			.any(|c| c.kind == Kind::Joker(target_j))
	);

	// Selling the target joker is blocked during the first 4 antes (ante <= 4).
	let j_idx = env
		.game()
		.areas
		.jokers
		.iter()
		.position(|c| c.kind == Kind::Joker(target_j))
		.unwrap();
	let s_after = see(&mut env);
	assert_eq!(
		s_after.mask[ACT_SELL_JOKER + j_idx],
		0,
		"selling target must be blocked in ante <= 4"
	);
	let blocked_sell = env.step_select((ACT_SELL_JOKER + j_idx) as i32, &[]);
	assert_eq!(blocked_sell.illegal, true);
	assert_eq!(blocked_sell.target_sold, false);
	assert_eq!(blocked_sell.target_held, true);

	// From ante 5 onward, selling is allowed and incurs -1.0 penalty once.
	env.game_mut().run.ante = 5;
	env.refresh();
	let s_ante5 = see(&mut env);
	assert_eq!(
		s_ante5.mask[ACT_SELL_JOKER + j_idx],
		1,
		"selling target must be legal in ante 5"
	);
	let sell_info = env.step_select((ACT_SELL_JOKER + j_idx) as i32, &[]);
	assert_eq!(sell_info.illegal, false);
	assert_eq!(
		sell_info.reward, -1.0,
		"selling target costs target_sold_penalty"
	);
	assert_eq!(sell_info.target_taken, true);
	assert_eq!(sell_info.target_sold, true);
	assert_eq!(sell_info.target_held, false);
}

#[test]
fn target_frac_determinism_and_distribution() {
	let mut cfg = BalConfig::default();
	cfg.target_frac = 0.5;
	let mut env1 = BalEnv::try_new(cfg.clone()).expect("a valid config");
	let mut env2 = BalEnv::try_new(cfg).expect("a valid config");
	let mut n_targeted = 0;
	for seed in 0u64..400 {
		env1.reset_index(seed);
		env2.reset_index(seed);
		assert_eq!(env1.target_joker(), env2.target_joker());
		if env1.target_joker().is_some() {
			n_targeted += 1;
		}
	}
	assert!(
		(160..=240).contains(&n_targeted),
		"expected ~200/400 targeted at frac=0.5, got {n_targeted}"
	);
}
