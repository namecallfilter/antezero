//! Tests for specialist / expert training hooks: joker banning
//! (`ban_jokers`, `ban_jokers_frac`) and build-aligned deck-fixing
//! (`deck_target`, `reward_deck_target`).

use sim::balatro::{
	ACT_SELECT_BLIND, BalConfig, BalEnv, DeckTarget, ExpertSchedule, deck_target_score,
};
use sim::data::{Back, Center, Enhancement, Joker, Rank};
use sim::{Game, Stake};

#[test]
fn ban_jokers_blocks_banned_pool_entries_and_respects_frac() {
	let banned = vec![Joker::Supernova, Joker::HangingChad, Joker::BlueJoker];

	// With ban_jokers_frac = 1.0, every fresh episode bans all listed jokers.
	let cfg = BalConfig {
		ban_jokers: banned.clone(),
		ban_jokers_frac: 1.0,
		..BalConfig::default()
	};
	let mut env = BalEnv::try_new(cfg).expect("valid config");
	for i in 0..8 {
		let seed = format!("BAN{i}");
		env.reset(&seed);
		for &j in &banned {
			assert!(
				env.game().history.bans.cards.contains(Center::Joker(j)),
				"seed {seed} should ban {j:?}"
			);
		}
	}

	// With ban_jokers_frac = 0.0, bans are never applied.
	let cfg0 = BalConfig {
		ban_jokers: banned.clone(),
		ban_jokers_frac: 0.0,
		..BalConfig::default()
	};
	let mut env0 = BalEnv::try_new(cfg0).expect("valid config");
	for i in 0..8 {
		env0.reset(&format!("NOBAN{i}"));
		for &j in &banned {
			assert!(!env0.game().history.bans.cards.contains(Center::Joker(j)));
		}
	}

	// With ban_jokers_frac = 0.5, roughly half of seeds get bans (deterministic per seed).
	let cfg_half = BalConfig {
		ban_jokers: banned,
		ban_jokers_frac: 0.5,
		..BalConfig::default()
	};
	let mut env_half = BalEnv::try_new(cfg_half).expect("valid config");
	let mut active = 0usize;
	for i in 0..100 {
		let seed = format!("HALF{i}");
		env_half.reset(&seed);
		let has_ban = env_half
			.game()
			.history
			.bans
			.cards
			.contains(Center::Joker(Joker::Supernova));
		// Re-resetting the same seed must give the identical ban decision.
		env_half.reset(&seed);
		assert_eq!(
			has_ban,
			env_half
				.game()
				.history
				.bans
				.cards
				.contains(Center::Joker(Joker::Supernova))
		);
		if has_ban {
			active += 1;
		}
	}
	assert!(
		(30..=70).contains(&active),
		"expected ~50% active bans, got {active}/100"
	);
}

#[test]
fn deck_target_scores_respond_monotonically_to_build_fixes() {
	// 1. LowRanks: Abandoned deck (no face cards, 40 cards) has higher 2..5 share than Red (52 cards).
	let red = Game::new_run("DT1", Back::Red, Stake::White);
	let abandoned = Game::new_run("DT1", Back::Abandoned, Stake::White);
	assert_eq!(deck_target_score(&red, DeckTarget::None), 0.0);
	let s_red = deck_target_score(&red, DeckTarget::LowRanks);
	let s_ab = deck_target_score(&abandoned, DeckTarget::LowRanks);
	assert!(
		s_ab > s_red,
		"Abandoned ({s_ab}) should score higher than Red ({s_red}) for LowRanks"
	);

	// 2. Suit: Checkered deck (26 Spades + 26 Hearts) has lower suit entropy than Red.
	let checkered = Game::new_run("DT2", Back::Checkered, Stake::White);
	let suit_red = deck_target_score(&red, DeckTarget::Suit);
	let suit_chk = deck_target_score(&checkered, DeckTarget::Suit);
	assert!(
		suit_chk > suit_red + 0.2,
		"Checkered ({suit_chk}) should beat Red ({suit_red}) for Suit"
	);

	// 3. KingsSteel: turning cards into Steel Kings raises score.
	let mut kings = Game::new_run("DT3", Back::Red, Stake::White);
	let k0 = deck_target_score(&kings, DeckTarget::KingsSteel);
	for card in kings.areas.deck.iter_mut().take(10) {
		card.rank = Rank::King;
		card.enhancement = Enhancement::Steel;
	}
	let k1 = deck_target_score(&kings, DeckTarget::KingsSteel);
	assert!(k1 > k0, "Steel Kings ({k1}) should beat base ({k0})");

	// 4. FourKind: converting 12 cards to Aces lowers rank entropy -> raises score.
	let mut fourk = Game::new_run("DT4", Back::Red, Stake::White);
	let f0 = deck_target_score(&fourk, DeckTarget::FourKind);
	for card in fourk.areas.deck.iter_mut().take(12) {
		card.rank = Rank::Ace;
	}
	let f1 = deck_target_score(&fourk, DeckTarget::FourKind);
	assert!(f1 > f0, "Aces ({f1}) should beat base ({f0})");

	// 5. Straight: keeping only 6..10 concentrates cards into a consecutive window.
	let mut straight = Game::new_run("DT5", Back::Red, Stake::White);
	let st0 = deck_target_score(&straight, DeckTarget::Straight);
	straight.areas.deck.retain(|c| {
		matches!(
			c.rank,
			Rank::Six | Rank::Seven | Rank::Eight | Rank::Nine | Rank::Ten
		)
	});
	let st1 = deck_target_score(&straight, DeckTarget::Straight);
	assert!(
		st1 > st0 + 0.3,
		"Focused 6..10 deck ({st1}) should beat base ({st0})"
	);

	// 6. Enhanced: adding enhancements raises score.
	let mut enh = Game::new_run("DT6", Back::Red, Stake::White);
	let e0 = deck_target_score(&enh, DeckTarget::Enhanced);
	assert_eq!(e0, 0.0);
	for card in enh.areas.deck.iter_mut().take(13) {
		card.enhancement = Enhancement::Lucky;
	}
	let e1 = deck_target_score(&enh, DeckTarget::Enhanced);
	assert!(
		(e1 - 0.25).abs() < 1e-6,
		"13/52 Lucky cards should give 0.25, got {e1}"
	);
}

#[test]
fn deck_target_reward_is_potential_based_and_off_by_default() {
	// Default config is bit-identical to explicit DeckTarget::None.
	let mut env_default = BalEnv::try_new(BalConfig::default()).expect("default");
	let mut env_explicit = BalEnv::try_new(BalConfig {
		deck_target: DeckTarget::None,
		reward_deck_target: 0.0,
		..BalConfig::default()
	})
	.expect("explicit");
	env_default.reset("BITID");
	env_explicit.reset("BITID");
	let select = i32::try_from(ACT_SELECT_BLIND).expect("fits in i32");
	let r0 = env_default.step_select(select, &[]);
	let r1 = env_explicit.step_select(select, &[]);
	assert_eq!(r0.reward, r1.reward);

	// Config validation rejects invalid values.
	assert!(
		BalEnv::try_new(BalConfig {
			ban_jokers_frac: 1.5,
			..BalConfig::default()
		})
		.is_err()
	);
	assert!(
		BalEnv::try_new(BalConfig {
			reward_deck_target: -0.1,
			..BalConfig::default()
		})
		.is_err()
	);
	assert!(DeckTarget::parse("not_a_target").is_err());
}

#[test]
fn shop_tilt_sets_softban_boost_and_updates_via_schedule() {
	let cfg = BalConfig {
		stake: Stake::Gold,
		ban_jokers: vec![Joker::Supernova, Joker::GreenJoker],
		ban_jokers_frac: 1.0,
		ban_jokers_keep_prob: 0.2,
		ban_jokers_perishable_prob: 0.85,
		boost_jokers: vec![Joker::Baron, Joker::Mime],
		boost_jokers_mult: 2.5,
		boost_jokers_perishable_prob: 0.15,
		other_jokers_perishable_mult: 1.5,
		..BalConfig::default()
	};
	let mut env = BalEnv::try_new(cfg).expect("valid soft-ban config");
	env.reset("TILT1");
	let hist = &env.game().history;
	// Soft-banned jokers are NOT hard-banned in history.bans.cards.
	assert!(!hist.bans.cards.contains(Center::Joker(Joker::Supernova)));
	assert!(
		hist.shop_tilt
			.soft_ban
			.contains(Center::Joker(Joker::Supernova))
	);
	assert!(hist.shop_tilt.boost.contains(Center::Joker(Joker::Baron)));
	assert!((hist.shop_tilt.ban_keep_prob - 0.2).abs() < 1e-6);
	assert!((hist.shop_tilt.ban_perishable_prob - 0.85).abs() < 1e-6);
	assert!((hist.shop_tilt.boost_mult - 2.5).abs() < 1e-6);
	assert!((hist.shop_tilt.boost_perishable_prob - 0.15).abs() < 1e-6);
	assert!((hist.shop_tilt.other_perishable_mult - 1.5).abs() < 1e-6);

	// Updating via set_expert_schedule takes effect on the next reset.
	env.set_expert_schedule(ExpertSchedule {
		ban_jokers_frac: 1.0,
		target_frac: 0.25,
		ban_keep_prob: 0.7,
		ban_perishable_prob: 0.45,
		boost_mult: 1.4,
		boost_perishable_prob: 0.25,
		other_perishable_mult: 1.15,
	});
	env.reset("TILT2");
	let tilt = &env.game().history.shop_tilt;
	assert!((tilt.ban_keep_prob - 0.7).abs() < 1e-6);
	assert!((tilt.boost_mult - 1.4).abs() < 1e-6);
	assert!((tilt.other_perishable_mult - 1.15).abs() < 1e-6);
}

#[test]
fn step_info_shop_tilt_flags_the_tilted_new_runs() {
	let banned = vec![Joker::Supernova, Joker::BlueJoker];
	let cfg = BalConfig {
		ban_jokers: banned,
		ban_jokers_frac: 0.5,
		..BalConfig::default()
	};
	let mut env = BalEnv::try_new(cfg).expect("valid config");
	let select = i32::try_from(ACT_SELECT_BLIND).expect("fits in i32");
	let (mut tilted, mut plain) = (0, 0);
	for i in 0..40 {
		env.reset(&format!("TILT{i}"));
		let banned_now = env
			.game()
			.history
			.bans
			.cards
			.contains(Center::Joker(Joker::Supernova));
		let info = env.step_select(select, &[]);
		assert_eq!(info.shop_tilt, banned_now, "seed TILT{i}");
		if banned_now {
			tilted += 1;
		} else {
			plain += 1;
		}
	}
	assert!(tilted > 0 && plain > 0, "{tilted} tilted, {plain} plain");
}
