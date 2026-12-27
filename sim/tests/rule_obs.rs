//! Tests for the 13-slot semantic live game-rules observation (`BalEnv::write_rule_obs`).

use sim::balatro::{BalConfig, BalEnv, N_RULES, RULE_OBS_F, RULE_SLOT_F};
use sim::data::Back;
use sim::Stake;

fn rules(back: Back, stake: Stake) -> [[f32; RULE_SLOT_F]; N_RULES] {
	let cfg = BalConfig {
		back,
		stake,
		..BalConfig::default()
	};
	let mut env = BalEnv::try_new(cfg).expect("env");
	env.reset("RULETEST");
	let mut buf = [0.0f32; RULE_OBS_F];
	env.write_rule_obs(&mut buf);
	let mut out = [[0.0f32; RULE_SLOT_F]; N_RULES];
	for i in 0..N_RULES {
		out[i].copy_from_slice(&buf[i * RULE_SLOT_F..(i + 1) * RULE_SLOT_F]);
	}
	out
}

#[test]
fn white_stake_red_deck_rules() {
	let r = rules(Back::Red, Stake::White);
	assert_eq!(r.iter().filter(|s| s[0] > 0.5).count(), 7);
	assert_eq!(r[0], [1.0, 4.0, 0.0, 4.0, 0.0]); // round_budget: 4 hands, 0 bonus, 4 discards
	assert_eq!(r[1], [1.0, 8.0, 5.0, 2.0, 2.0]); // slots: 8 hand, 5 joker, 2 cons, 2 shop
	assert_eq!(r[2], [1.0, 1.0, 25.0, 1.0, 0.0]); // interest on, cap 25, amt 1
	assert_eq!(r[3], [1.0, 1.0, 0.0, 1.0, 0.0]); // $1/hand, $0/discard, small reward on
	assert_eq!(r[6], [1.0, 1.0, 0.0, 0.0, 0.0]); // ante_scaling=1, Base(0)
	for i in 7..N_RULES {
		assert_eq!(r[i][0], 0.0, "slot {i} inactive on Red White");
	}
}

#[test]
fn plasma_green_ghost_nebula_zodiac_gold_rules() {
	let plasma = rules(Back::Plasma, Stake::Gold);
	assert_eq!(plasma.iter().filter(|s| s[0] > 0.5).count(), 9);
	assert_eq!(plasma[0][3], 2.0); // Gold stake -1 discard -> 2
	assert_eq!(plasma[3][3], 0.0); // no small blind reward
	assert_eq!(plasma[6], [1.0, 2.0, 2.0, 0.0, 0.0]); // ante_scaling=2, Fastest(2)
	assert_eq!(plasma[7], [1.0, 1.0, 0.0, 0.0, 0.0]); // plasma_scoring active
	assert_eq!(plasma[12], [1.0, 1.0, 1.0, 1.0, 0.0]); // eternal/perishable/rental active

	let green = rules(Back::Green, Stake::Gold);
	assert_eq!(green[2][1], 0.0); // no_interest -> interest_on = 0
	assert_eq!(green[3], [1.0, 2.0, 1.0, 0.0, 0.0]); // $2/hand, $1/discard, no small reward

	let ghost = rules(Back::Ghost, Stake::Gold);
	assert_eq!(ghost[5][3], 2.0); // spectral_rate = 2.0

	let nebula = rules(Back::Nebula, Stake::Gold);
	assert_eq!(nebula[1][3], 1.0); // consumable_slots = 1
	assert_eq!(nebula[9], [1.0, 1.0, 0.0, 0.0, 0.0]); // planet_vouchers: telescope=1, observatory=0

	let zodiac = rules(Back::Zodiac, Stake::Gold);
	assert_eq!(zodiac[1][4], 3.0); // Overstock -> shop_slots = 3
	assert!((zodiac[5][1] - 9.6).abs() < 1e-4); // Tarot Merchant
	assert!((zodiac[5][2] - 9.6).abs() < 1e-4); // Planet Merchant
}
