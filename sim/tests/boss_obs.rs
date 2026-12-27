//! Tests for the 28-boss cycle-status observation (`BalEnv::write_boss_obs`):
//! alignment with boss ids, `min_ante` & showdown locking, Director's Cut /
//! Retcon rerolls, Endless cycle resets, and `hide_final_boss` masking.

use sim::balatro::{
	ACT_CASH_OUT, ACT_END_SHOP, ACT_PLAY, ACT_REROLL_BOSS, ACT_SKIP_BLIND, BOSS_BLINDS, BOSS_OBS_F,
	BOSS_SLOT_F, BalConfig, BalEnv, N_ACTIONS, N_BOSSES, N_SEL_VERBS, OBS_SIZE, SEL_F, SPEC_WIDTH,
	boss_ids,
};
use sim::data::{BlindKind, Boss, TagKind, Voucher};
use sim::game::{at_final_boss_select, final_boss_ahead};
use sim::inject::Inject;

fn boss_obs(env: &BalEnv) -> [[f32; BOSS_SLOT_F]; N_BOSSES] {
	let mut buf = [0.0f32; BOSS_OBS_F];
	env.write_boss_obs(&mut buf);
	let mut out = [[0.0f32; BOSS_SLOT_F]; N_BOSSES];
	for (i, chunk) in buf.as_chunks::<BOSS_SLOT_F>().0.iter().enumerate() {
		out[i] = *chunk;
	}
	out
}

fn slot_of(b: BlindKind) -> usize {
	BOSS_BLINDS
		.iter()
		.position(|&x| x == b)
		.expect("boss blind in BOSS_BLINDS")
}

#[test]
fn boss_ids_aligned_and_sorted() {
	assert_eq!(N_BOSSES, 28);
	assert_eq!(BOSS_OBS_F, 112);
	let ids = boss_ids();
	for w in ids.windows(2) {
		assert!(w[0] < w[1], "boss_ids must be strictly increasing");
	}
	assert!(!BOSS_BLINDS.contains(&BlindKind::Small));
	assert!(!BOSS_BLINDS.contains(&BlindKind::Big));

	let mut env = BalEnv::try_new(BalConfig::default()).unwrap();
	env.reset_index(42);
	let cur = env.game().blind_select.boss;
	let idx = slot_of(cur);
	let mut obs = vec![0.0f32; OBS_SIZE];
	let mut sel = vec![0.0f32; SEL_F];
	let mut mask = vec![0u8; N_ACTIONS];
	let mut specs = vec![0i32; N_SEL_VERBS * SPEC_WIDTH];
	let mut hctx = vec![0i32; env.hand_ctx_len()];
	env.write_all_obs(&mut obs, &mut sel, &mut mask, &mut specs, &mut hctx);
	// Scalar 27 is blind_id(boss) + 1, which must equal boss_ids()[idx].
	assert_eq!(obs[27], f32::from(u16::try_from(ids[idx]).unwrap()));
}

#[test]
fn min_ante_and_showdown_locking() {
	let mut env = BalEnv::try_new(BalConfig::default()).unwrap();
	env.reset_index(7);
	let cur = env.game().blind_select.boss;
	let bo = boss_obs(&env);

	for (i, &b) in BOSS_BLINDS.iter().enumerate() {
		let [live, spent, current, locked] = bo[i];
		match b.boss().unwrap() {
			Boss::Regular { min_ante } if min_ante <= 1 => {
				assert_eq!(locked, 0.0, "{b:?} should be unlocked on ante 1");
				if b == cur {
					assert_eq!([live, spent, current], [0.0, 1.0, 1.0]);
				} else {
					assert_eq!([live, spent, current], [1.0, 0.0, 0.0]);
				}
			}
			Boss::Regular { .. } | Boss::Showdown => {
				assert_eq!(
					[live, spent, current, locked],
					[0.0, 0.0, 0.0, 1.0],
					"{b:?} should be locked on ante 1"
				);
			}
		}
	}

	// On ante 4 (non-showdown), regular bosses with min_ante <= 4 unlock (e.g. The Plant, min_ante 4),
	// while min_ante 5/6 (Serpent, Tooth, Flint) and showdown bosses remain locked.
	env.game_mut().run.ante = 4;
	let bo4 = boss_obs(&env);
	assert_eq!(bo4[slot_of(BlindKind::Plant)][3], 0.0);
	assert_eq!(bo4[slot_of(BlindKind::Plant)][0], 1.0);
	assert_eq!(bo4[slot_of(BlindKind::Serpent)][3], 1.0);
	assert_eq!(bo4[slot_of(BlindKind::FinalAcorn)][3], 1.0);

	// On ante 8 (showdown), showdown bosses unlock and all regular bosses are locked for this ante's roll.
	env.game_mut().run.ante = 8;
	let bo8 = boss_obs(&env);
	for (i, &b) in BOSS_BLINDS.iter().enumerate() {
		match b.boss().unwrap() {
			Boss::Regular { .. } => {
				assert_eq!(bo8[i][0], 0.0, "regular boss not live on showdown ante");
				assert_eq!(bo8[i][3], 1.0, "regular boss locked on showdown ante");
			}
			Boss::Showdown => {
				assert_eq!(bo8[i][3], 0.0, "showdown boss unlocked on ante 8");
				assert_eq!(bo8[i][0], 1.0, "unseen showdown boss live on ante 8");
			}
		}
	}
}

#[test]
fn reroll_boss_marks_old_boss_spent_this_cycle() {
	let mut env = BalEnv::try_new(BalConfig::default()).unwrap();
	env.reset_index(123);
	let first_boss = env.game().blind_select.boss;
	env.game_mut().inject(Inject::Voucher(Voucher::Retcon));
	env.game_mut().inject(Inject::Dollars(100.0));
	env.refresh();

	let info = env.step_select(i32::try_from(ACT_REROLL_BOSS).unwrap(), &[]);
	assert!(!info.illegal, "Retcon reroll should be legal");
	let second_boss = env.game().blind_select.boss;
	assert_ne!(first_boss, second_boss);

	let bo = boss_obs(&env);
	// Old boss: spent_this_cycle=1, live_in_pool=0, current_boss=0, locked=0.
	assert_eq!(bo[slot_of(first_boss)], [0.0, 1.0, 0.0, 0.0]);
	// New boss: spent_this_cycle=1, live_in_pool=0, current_boss=1, locked=0.
	assert_eq!(bo[slot_of(second_boss)], [0.0, 1.0, 1.0, 0.0]);
}

#[test]
fn normal_boss_progression_marks_spent() {
	let mut env = BalEnv::try_new(BalConfig::default()).unwrap();
	env.reset_index(55);
	let ante1_boss = env.game().blind_select.boss;
	{
		let g = env.game_mut();
		g.blind_select.skip_tags.small = Some(TagKind::Economy);
		g.blind_select.skip_tags.big = Some(TagKind::Economy);
	}
	env.refresh();
	let skip = i32::try_from(ACT_SKIP_BLIND).unwrap();
	assert!(!env.step_select(skip, &[]).illegal);
	assert!(!env.step_select(skip, &[]).illegal);
	// Make the ante 1 boss trivial to beat in one hand (Play card 0).
	env.game_mut().blind.chips = 1.0;
	env.refresh();
	let play = i32::try_from(ACT_PLAY).unwrap();
	assert!(!env.step_select(play, &[0]).illegal);
	let cash_out = i32::try_from(ACT_CASH_OUT).unwrap();
	let end_shop = i32::try_from(ACT_END_SHOP).unwrap();
	let _ = env.step_select(cash_out, &[]);
	assert!(!env.step_select(end_shop, &[]).illegal);

	assert_eq!(env.game().run.ante, 2);
	let ante2_boss = env.game().blind_select.boss;
	assert_ne!(ante1_boss, ante2_boss);
	let bo = boss_obs(&env);
	assert_eq!(bo[slot_of(ante1_boss)], [0.0, 1.0, 0.0, 0.0]);
	assert_eq!(bo[slot_of(ante2_boss)], [0.0, 1.0, 1.0, 0.0]);
}

#[test]
fn endless_cycle_reset_for_regular_and_showdown() {
	let mut env = BalEnv::try_new(BalConfig::default()).unwrap();
	env.reset_index(99);
	// Put game on ante 9 (Endless regular ante, all 23 regular bosses unlocked).
	{
		let g = env.game_mut();
		g.run.ante = 9;
		for &b in &BOSS_BLINDS {
			if matches!(b.boss(), Some(Boss::Regular { .. })) {
				g.blind_select.bosses_used[b] = 1;
			}
		}
		g.blind_select.boss = BlindKind::Hook;
	}

	// All 23 regular bosses have count == 1 == reg_min_use -> full cycle reset!
	let bo = boss_obs(&env);
	for (i, &b) in BOSS_BLINDS.iter().enumerate() {
		if matches!(b.boss(), Some(Boss::Regular { .. })) {
			assert_eq!(bo[i][0], 1.0, "{b:?} should be live after cycle reset");
			assert_eq!(bo[i][1], 0.0, "{b:?} should not be spent after cycle reset");
			assert_eq!(bo[i][2], f32::from(b == BlindKind::Hook));
			assert_eq!(bo[i][3], 0.0);
		}
	}

	// Rolling one more regular boss bumps its count to 2 > reg_min_use (1): only it is spent.
	env.game_mut().blind_select.bosses_used[BlindKind::Wall] = 2;
	env.game_mut().blind_select.boss = BlindKind::Wall;
	let bo2 = boss_obs(&env);
	assert_eq!(bo2[slot_of(BlindKind::Wall)], [0.0, 1.0, 1.0, 0.0]);
	assert_eq!(bo2[slot_of(BlindKind::Hook)], [1.0, 0.0, 0.0, 0.0]);

	// Showdown cycle reset on ante 16: all 5 showdown bosses used once -> all 5 live again.
	{
		let g = env.game_mut();
		g.run.ante = 16;
		for &b in &BOSS_BLINDS {
			if matches!(b.boss(), Some(Boss::Showdown)) {
				g.blind_select.bosses_used[b] = 1;
			}
		}
		g.blind_select.boss = BlindKind::FinalLeaf;
	}
	let bo16 = boss_obs(&env);
	for (i, &b) in BOSS_BLINDS.iter().enumerate() {
		if matches!(b.boss(), Some(Boss::Showdown)) {
			assert_eq!(bo16[i][0], 1.0);
			assert_eq!(bo16[i][1], 0.0);
			assert_eq!(bo16[i][2], f32::from(b == BlindKind::FinalLeaf));
			assert_eq!(bo16[i][3], 0.0);
		}
	}
}

#[test]
fn hide_final_boss_does_not_leak() {
	let cfg = BalConfig {
		hide_final_boss: true,
		..BalConfig::default()
	};
	let make_ante8 = |boss: BlindKind| {
		let mut env = BalEnv::try_new(cfg.clone()).unwrap();
		env.reset_index(11);
		let g = env.game_mut();
		g.run.ante = g.setup.win_ante;
		g.blind_select.boss = boss;
		// Simulate roll_boss having incremented bosses_used[boss] from 0 to 1.
		g.blind_select.bosses_used[boss] = 1;
		// Use non-pack skip tags and give Retcon + $100 so skipping Small and Big stops at Boss select.
		g.blind_select.skip_tags.small = Some(TagKind::Economy);
		g.blind_select.skip_tags.big = Some(TagKind::Economy);
		g.inject(Inject::Voucher(Voucher::Retcon));
		g.inject(Inject::Dollars(100.0));
		env.refresh();
		assert!(final_boss_ahead(env.game()));
		env
	};

	let mut env_a = make_ante8(BlindKind::FinalAcorn);
	let env_b = make_ante8(BlindKind::FinalVessel);
	let bo_a = boss_obs(&env_a);
	let bo_b = boss_obs(&env_b);
	assert_eq!(
		bo_a, bo_b,
		"boss_obs must be bit-identical across different hidden final bosses"
	);
	for (i, &b) in BOSS_BLINDS.iter().enumerate() {
		if matches!(b.boss(), Some(Boss::Showdown)) {
			assert_eq!(
				bo_a[i],
				[1.0, 0.0, 0.0, 0.0],
				"hidden showdown boss {b:?} must look unrolled and unshown"
			);
		} else {
			assert_eq!(bo_a[i][2], 0.0, "no regular boss is current on ante 8");
		}
	}

	// Skip Small and Big blind to reach the final boss blind select -> boss is now revealed.
	let skip = i32::try_from(ACT_SKIP_BLIND).unwrap();
	assert!(!env_a.step_select(skip, &[]).illegal);
	assert!(!env_a.step_select(skip, &[]).illegal);
	assert!(at_final_boss_select(env_a.game()));
	assert!(!final_boss_ahead(env_a.game()));
	let bo_rev = boss_obs(&env_a);
	assert_eq!(bo_rev[slot_of(BlindKind::FinalAcorn)], [0.0, 1.0, 1.0, 0.0]);
	assert_eq!(
		bo_rev[slot_of(BlindKind::FinalVessel)],
		[1.0, 0.0, 0.0, 0.0]
	);
}
