//! Tests for specialist / expert training hooks: joker banning
//! (`ban_jokers`, `ban_jokers_frac`) and build-aligned deck-fixing
//! (`deck_target`, `reward_deck_target`).

use sim::balatro::{
	ACT_SELECT_BLIND, BalConfig, BalEnv, BaseRound, DeckTarget, ExpertSchedule, WinHandTarget,
	base_round, deck_target_score, deck_target_vanilla,
};
use sim::data::{Back, Center, Enhancement, HandType, Joker, Rank, Seal, Suit};
use sim::inject::Inject;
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
fn boost_jokers_rare_mult_propagates_to_shop_tilt() {
	let cfg = BalConfig {
		boost_jokers: vec![Joker::Family, Joker::Dna],
		boost_jokers_mult: 2.0,
		boost_jokers_rare_mult: 4.0,
		ban_jokers_frac: 1.0,
		..BalConfig::default()
	};
	let mut env = BalEnv::try_new(cfg).expect("valid config");
	env.reset("RAREBOOST");
	let tilt = &env.game().history.shop_tilt;
	assert!(tilt.has_weight_tilt());
	assert!((tilt.boost_mult - 2.0).abs() < 1e-6);
	assert!((tilt.boost_rare_mult - 4.0).abs() < 1e-6);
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

fn score(g: &Game, t: DeckTarget) -> f64 {
	deck_target_score(g, t)
}

#[test]
fn win_kept_shaping_targets_score_a_standard_deck_as_documented() {
	let g = Game::new_run("PHI", Back::Yellow, Stake::Gold);
	assert!((score(&g, DeckTarget::LowCards) - 24.0 / 52.0).abs() < 1e-12);
	assert!((score(&g, DeckTarget::FaceCards) - 12.0 / 52.0).abs() < 1e-12);
	assert!((score(&g, DeckTarget::SuitShare) - 0.25).abs() < 1e-12);
	assert!((score(&g, DeckTarget::HeldMult) - 4.0 / 52.0).abs() < 1e-12);
	assert!(score(&g, DeckTarget::Concentration).abs() < 1e-12);
	let quads = score(&g, DeckTarget::FourKindReach);
	let quads_dig = score(&g, DeckTarget::FourKindDig);
	let straight = score(&g, DeckTarget::StraightReach);
	assert!(
		0.0 < quads_dig && quads_dig < quads && quads < straight && straight < 1.0,
		"{quads_dig} {quads} {straight}"
	);
	for name in [
		"four_kind_reach",
		"four_kind_dig",
		"straight_reach",
		"straight_count",
		"flush_count",
		"suit_share",
		"low_cards",
		"held_mult",
		"face_cards",
		"concentration",
	] {
		assert!(DeckTarget::parse(name).is_ok(), "{name}");
	}
}

#[test]
fn the_reach_targets_draw_the_decks_base_gold_round_whatever_the_run() {
	let round = |back, stake| base_round(&Game::new_run("BASE", back, stake));
	let base = |draw, hands| BaseRound { draw, hands };
	assert_eq!(round(Back::Yellow, Stake::Gold), base(18, 4));
	assert_eq!(round(Back::Red, Stake::Gold), base(23, 4));
	assert_eq!(round(Back::Painted, Stake::Gold), base(20, 4));
	assert_eq!(round(Back::Blue, Stake::Gold), base(18, 5));
	assert_eq!(round(Back::Black, Stake::Gold), base(18, 3));
	// The run's own stake, discards and hand size do not count.
	assert_eq!(round(Back::Yellow, Stake::White), base(18, 4));
	let mut g = Game::new_run("BASE", Back::Yellow, Stake::Gold);
	let reach = score(&g, DeckTarget::FourKindReach);
	let count = score(&g, DeckTarget::StraightCount);
	let fcount = score(&g, DeckTarget::FlushCount);
	g.round.base_discards += 3.0;
	g.round.base_hands += 2.0;
	g.areas.hand.limit.limit += 4.0;
	assert_eq!(
		score(&g, DeckTarget::FourKindReach).to_bits(),
		reach.to_bits()
	);
	assert_eq!(
		score(&g, DeckTarget::StraightCount).to_bits(),
		count.to_bits()
	);
	assert_eq!(
		score(&g, DeckTarget::FlushCount).to_bits(),
		fcount.to_bits()
	);
	// A Red deck's 23 cards reach a Four of a Kind more often.
	let red = Game::new_run("BASE", Back::Red, Stake::Gold);
	assert!(score(&red, DeckTarget::FourKindReach) > reach);
}

#[test]
fn vanilla_is_a_fresh_deck_of_the_runs_kind() {
	let mut g = Game::new_run("VAN", Back::Red, Stake::White);
	g.areas.deck.retain(|c| c.rank != Rank::Queen);
	let fresh = Game::new_run("VAN", Back::Red, Stake::Gold);
	for t in [
		DeckTarget::FourKindReach,
		DeckTarget::FourKindDig,
		DeckTarget::StraightCount,
		DeckTarget::FlushCount,
		DeckTarget::LowCards,
	] {
		assert_eq!(
			deck_target_vanilla(&g, t).to_bits(),
			score(&fresh, t).to_bits()
		);
	}
	let abandoned = Game::new_run("VAN", Back::Abandoned, Stake::Gold);
	assert_eq!(deck_target_vanilla(&abandoned, DeckTarget::FaceCards), 0.0);
	// An Erratic deck's vanilla is its own starting deck.
	let erratic = Game::new_run("VAN", Back::Erratic, Stake::Gold);
	let low = score(&erratic, DeckTarget::LowCards);
	assert_eq!(
		deck_target_vanilla(&erratic, DeckTarget::LowCards).to_bits(),
		low.to_bits()
	);
}

#[test]
fn straight_count_grows_with_straight_ranks_and_caps_at_the_hands() {
	let g = Game::new_run("CNT", Back::Yellow, Stake::Gold);
	let vanilla = score(&g, DeckTarget::StraightCount);
	assert!(vanilla > 1.0 && vanilla < 2.0, "{vanilla}");
	// Only 2..6 left (20 cards): every 18-card draw holds three Straights.
	let mut run = Game::new_run("CNT", Back::Yellow, Stake::Gold);
	run.areas.deck.retain(|c| {
		matches!(
			c.rank,
			Rank::Two | Rank::Three | Rank::Four | Rank::Five | Rank::Six
		)
	});
	let packed = score(&run, DeckTarget::StraightCount);
	assert!(packed > 2.5 && packed <= 3.0, "{packed}");
}

#[test]
fn flush_count_grows_monotonically_with_suit_fixing_and_respects_jokers() {
	let mut g = Game::new_run("FLC", Back::Yellow, Stake::Gold);
	let vanilla = score(&g, DeckTarget::FlushCount);
	assert!((vanilla - 1.152_994).abs() < 1e-4, "{vanilla}");

	// Converting 1, 3, then all cards to Hearts strictly increases expected Flushes up to 4.0.
	let mut prev = vanilla;
	let mut converted = 0usize;
	for i in 0..g.areas.deck.len() {
		if g.areas.deck[i].suit != Suit::Hearts {
			g.areas.deck[i].suit = Suit::Hearts;
			converted += 1;
			if matches!(converted, 1 | 3 | 13 | 25 | 39) {
				let cur = score(&g, DeckTarget::FlushCount);
				assert!(cur >= prev, "converted={converted}: {prev} -> {cur}");
				if converted <= 25 {
					assert!(cur > prev, "converted={converted}: {prev} -> {cur}");
				}
				prev = cur;
			}
		}
	}
	assert!((prev - 4.0).abs() < 1e-12, "mono-suit hits 4/4 hands: {prev}");

	// Four Fingers & Smeared increase vanilla FlushCount; Bloodstone targets Hearts specifically.
	let mut j = Game::new_run("FLC", Back::Yellow, Stake::Gold);
	j.inject(Inject::joker(Joker::FourFingers));
	assert!(score(&j, DeckTarget::FlushCount) > vanilla);
	let mut sm = Game::new_run("FLC", Back::Yellow, Stake::Gold);
	sm.inject(Inject::joker(Joker::Smeared));
	assert!((score(&sm, DeckTarget::FlushCount) - 2.826_009).abs() < 1e-4);
	let mut bs = Game::new_run("FLC", Back::Yellow, Stake::Gold);
	bs.areas.deck.retain(|c| c.suit != Suit::Hearts);
	bs.inject(Inject::joker(Joker::Bloodstone));
	assert!(score(&bs, DeckTarget::FlushCount).abs() < 1e-12);
}

#[test]
fn suit_share_follows_the_held_suit_jokers() {
	let mut g = Game::new_run("PHI", Back::Yellow, Stake::Gold);
	// 13 Hearts become Spades: Spades 26/52, Hearts 0.
	for c in &mut g.areas.deck {
		if c.suit == Suit::Hearts {
			c.suit = Suit::Spades;
		}
	}
	assert!((score(&g, DeckTarget::SuitShare) - 0.5).abs() < 1e-12);
	g.inject(Inject::joker(Joker::Bloodstone));
	assert!(
		score(&g, DeckTarget::SuitShare).abs() < 1e-12,
		"Bloodstone pays Hearts only"
	);
	g.inject(Inject::joker(Joker::Blackboard));
	assert!(
		(score(&g, DeckTarget::SuitShare) - 0.75).abs() < 1e-12,
		"the best held share"
	);
	g.inject(Inject::joker(Joker::Smeared));
	assert!((score(&g, DeckTarget::SuitShare) - 0.75).abs() < 1e-12);

	let mut a = Game::new_run("PHI", Back::Yellow, Stake::Gold);
	a.inject(Inject::joker(Joker::Bloodstone));
	a.inject(Inject::joker(Joker::Ancient));
	a.areas
		.deck
		.retain(|c| c.suit != Suit::Clubs || c.rank != Rank::Two);
	assert!(
		(score(&a, DeckTarget::SuitShare) - 13.0 / 51.0).abs() < 1e-12,
		"Ancient: top suit"
	);
}

#[test]
fn held_mult_counts_steel_kings_queens_red_seals_and_mime() {
	let mut g = Game::new_run("PHI", Back::Yellow, Stake::Gold);
	for c in &mut g.areas.deck {
		if c.rank == Rank::King && c.suit == Suit::Spades {
			c.enhancement = Enhancement::Steel;
			c.seal = Some(Seal::Red);
		}
	}
	// 3 Kings x1, the Steel King of Spades 2 factors doubled by its Red Seal.
	let base = (3.0 + 4.0) / 52.0;
	assert!((score(&g, DeckTarget::HeldMult) - base).abs() < 1e-12);
	g.inject(Inject::joker(Joker::ShootTheMoon));
	// Queens count, Kings do not (no Baron): 4 Queens + the Steel King's 1 x 2.
	assert!((score(&g, DeckTarget::HeldMult) - 6.0 / 52.0).abs() < 1e-12);
	g.inject(Inject::joker(Joker::Baron));
	g.inject(Inject::joker(Joker::Mime));
	assert!((score(&g, DeckTarget::HeldMult) - 2.0 * (4.0 + base * 52.0) / 52.0).abs() < 1e-12);
}

#[test]
fn counterfactual_hand_attribution_covers_low_cards_face_cards_and_in_hand() {
	use sim::balatro::WinHandTarget;
	use sim::card::CardMask;
	use sim::data::HandType;
	use sim::{Action, State};

	for name in ["low_cards", "face_cards", "in_hand"] {
		assert!(WinHandTarget::parse(name).is_ok(), "{name}");
	}

	let play_from = |setup: fn(&mut Game)| {
		let mut g = Game::new_run("ATTR", Back::Yellow, Stake::Gold);
		g.step(Action::SelectBlind).expect("select blind");
		assert_eq!(g.flow.state, State::SelectingHand);
		setup(&mut g);
		let n = g.areas.hand.cards.len();
		(g, n)
	};
	let mask = |idxs: &[usize]| -> CardMask {
		let mut m = CardMask::EMPTY;
		for &i in idxs {
			m.insert(i);
		}
		m
	};

	// 1. 4oaK of 2s + Cavendish + The Family -> >=4 scoring low cards, so base hand + 2s count (100%).
	let (mut g1, _) = play_from(|g| {
		g.inject(Inject::joker(Joker::Cavendish));
		g.inject(Inject::joker(Joker::Family));
		for i in 0..4 {
			g.areas.hand.cards[i].rank = Rank::Two;
			g.areas.hand.cards[i].enhancement = Enhancement::Base;
		}
	});
	g1.step(Action::Play(mask(&[0, 1, 2, 3]))).expect("play");
	assert_eq!(g1.history.last_hand_played, Some(HandType::FourOfAKind));
	assert!(
		g1.run.last_hand_attrib.low > 0.99,
		"4oaK 2s + xMult should qualify: {:?}",
		g1.run.last_hand_attrib
	);

	// 2. Plain Pair of 2s + Cavendish -> only 2 scoring low cards, base hand excluded -> blocked (<50%).
	let (mut g2, _) = play_from(|g| {
		g.inject(Inject::joker(Joker::Cavendish));
		g.hands[HandType::Pair].level = 5.0;
		g.hands[HandType::Pair].chips = 70.0;
		g.hands[HandType::Pair].mult = 6.0;
		for i in 0..2 {
			g.areas.hand.cards[i].rank = Rank::Two;
			g.areas.hand.cards[i].enhancement = Enhancement::Base;
			g.areas.hand.cards[i].core.edition = None;
		}
	});
	g2.step(Action::Play(mask(&[0, 1]))).expect("play");
	assert!(
		g2.run.last_hand_attrib.low < 0.15,
		"plain Pair of 2s + xMult should be blocked: {:?}",
		g2.run.last_hand_attrib
	);

	// 3. Pair of Glass 2s + Hack -> Phase-2 triggers alone >50% -> qualifies!
	let (mut g3, _) = play_from(|g| {
		g.inject(Inject::joker(Joker::Hack));
		for i in 0..2 {
			g.areas.hand.cards[i].rank = Rank::Two;
			g.areas.hand.cards[i].enhancement = Enhancement::Glass;
		}
	});
	g3.step(Action::Play(mask(&[0, 1]))).expect("play");
	assert!(
		g3.run.last_hand_attrib.low > 0.9,
		"Glass 2s + Hack should qualify: {:?}",
		g3.run.last_hand_attrib
	);

	// 4. Photochad + 2 Steel cards held + Cavendish -> held_share = 1 - 1/2.25 = 55.6% (>50%) and face_share > 50%!
	let (mut g4, n4) = play_from(|g| {
		g.inject(Inject::joker(Joker::Photograph));
		g.inject(Inject::joker(Joker::HangingChad));
		g.inject(Inject::joker(Joker::Cavendish));
		g.areas.hand.cards[0].rank = Rank::King;
		g.areas.hand.cards[0].enhancement = Enhancement::Base;
		for i in 1..g.areas.hand.cards.len() {
			g.areas.hand.cards[i].enhancement = if i <= 2 {
				Enhancement::Steel
			} else {
				Enhancement::Base
			};
		}
	});
	assert!(n4 >= 3);
	g4.step(Action::Play(mask(&[0]))).expect("play");
	let a4 = g4.run.last_hand_attrib;
	assert!(
		(a4.held - (1.0 - 1.0 / 2.25)).abs() < 0.02,
		"2 Steel + Photochad + xMult should give ~55.6% held_share: {a4:?}"
	);
	assert!(
		a4.face > 0.85,
		"Photochad should give >85% face_share: {a4:?}"
	);
}

#[test]
fn win_hand_target_big_hand_matches_non_two_pair_big_hands() {
	let t = WinHandTarget::parse("big_hand").expect("parse big_hand");
	assert_eq!(t, WinHandTarget::BigHand);
	for h in [
		HandType::Straight,
		HandType::Flush,
		HandType::FullHouse,
		HandType::FourOfAKind,
		HandType::StraightFlush,
		HandType::FiveOfAKind,
		HandType::FlushHouse,
		HandType::FlushFive,
	] {
		assert!(t.matches(h), "{h:?} should match BigHand");
	}
	for h in [
		HandType::HighCard,
		HandType::Pair,
		HandType::TwoPair,
		HandType::ThreeOfAKind,
	] {
		assert!(!t.matches(h), "{h:?} must not match BigHand");
	}
}

#[test]
fn deck_target_big_hand_tracks_max_of_flush_four_kind_and_straight() {
	assert_eq!(
		DeckTarget::parse("big_hand").expect("parse big_hand"),
		DeckTarget::BigHand
	);
	let g = Game::new_run("BIGH", Back::Yellow, Stake::Gold);
	assert_eq!(deck_target_vanilla(&g, DeckTarget::BigHand), 0.0);
	assert_eq!(score(&g, DeckTarget::BigHand), 0.0);

	// 1. Suit-fixing (all Hearts) drives BigHand to 1.0 via flush_count.
	let mut flush_g = Game::new_run("BIGH", Back::Yellow, Stake::Gold);
	for c in &mut flush_g.areas.deck {
		c.suit = Suit::Hearts;
	}
	assert!((score(&flush_g, DeckTarget::BigHand) - 1.0).abs() < 1e-6);

	// 2. Rank-fixing (all Kings) drives BigHand to 1.0 via four_kind_dig.
	let mut four_g = Game::new_run("BIGH", Back::Yellow, Stake::Gold);
	for c in &mut four_g.areas.deck {
		c.rank = Rank::King;
	}
	assert!((score(&four_g, DeckTarget::BigHand) - 1.0).abs() < 1e-6);

	// 3. Straight-window fixing (keep only 5..=10) raises BigHand via straight branch.
	let mut str_g = Game::new_run("BIGH", Back::Yellow, Stake::Gold);
	str_g.areas.deck.retain(|c| {
		matches!(
			c.rank,
			Rank::Five | Rank::Six | Rank::Seven | Rank::Eight | Rank::Nine | Rank::Ten
		)
	});
	assert!(score(&str_g, DeckTarget::BigHand) > 0.9);
}

#[test]
fn deck_target_thin_tracks_card_removal_without_penalizing_additions() {
	assert_eq!(
		DeckTarget::parse("thin").expect("parse thin"),
		DeckTarget::Thin
	);
	for (back, start_cards) in [(Back::Red, 52usize), (Back::Abandoned, 40usize)] {
		let mut g = Game::new_run("THIN", back, Stake::Gold);
		assert_eq!(g.areas.playing_card_count(), start_cards);
		assert_eq!(deck_target_vanilla(&g, DeckTarget::Thin), 0.0);
		assert_eq!(score(&g, DeckTarget::Thin), 0.0);

		// Adding cards (e.g. DNA / Hologram) stays clamped at 0.0 (never penalized).
		let extra = g.areas.deck[0];
		for _ in 0..4 {
			g.areas.deck.push(extra);
		}
		assert_eq!(g.areas.playing_card_count(), start_cards + 4);
		assert_eq!(score(&g, DeckTarget::Thin), 0.0);

		// Removing 6 cards below vanilla gives 0.5.
		g.areas.deck.truncate(start_cards - 6);
		assert!((score(&g, DeckTarget::Thin) - 0.5).abs() < 1e-12);

		// Removing 12 cards below vanilla gives 1.0.
		g.areas.deck.truncate(start_cards - 12);
		assert!((score(&g, DeckTarget::Thin) - 1.0).abs() < 1e-12);

		// Removing more than 12 cards stays clamped at 1.0.
		g.areas.deck.truncate(start_cards - 16);
		assert!((score(&g, DeckTarget::Thin) - 1.0).abs() < 1e-12);
	}
}
