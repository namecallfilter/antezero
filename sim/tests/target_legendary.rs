//! Legendary targets (`target_legendary`, see `sim::balatro::target`):
//! - The Soul forced into slot 0 of the first Arcana pack makes exactly the
//!   target, plain, with nothing drawn from the game's streams;
//! - owned / no free slot / Mega pack cases;
//! - Buffoon packs untouched for a legendary target;
//! - legendaries in the draw only with the option, refused without it;
//! - the `dbg_pack_card` script line replays.

#![allow(
	clippy::cast_possible_truncation,
	clippy::cast_possible_wrap,
	clippy::cast_sign_loss,
	reason = "small action ids and card positions"
)]

use sim::balatro::{
	ACT_OPEN, ACT_PICK, ACT_SKIP_PACK, BalConfig, BalEnv, ConfigError, HS_CTX, N_ACTIONS,
	N_SEL_VERBS, OBS_SIZE, SEL_F, default_target_jokers, is_legendary, load_starts,
	parse_target_jokers, target_pool,
};
use sim::card::{CardLike, Kind};
use sim::data::{Back, Booster, Joker, PackKind, RARITY_POOL_4, Spectral};
use sim::game::State;
use sim::inject::Inject;
use sim::{Game, Stake, canon};

const LEGENDARIES: [Joker; 5] = [
	Joker::Caino,
	Joker::Triboulet,
	Joker::Yorick,
	Joker::Chicot,
	Joker::Perkeo,
];

struct Seen {
	obs: Vec<f32>,
	mask: [u8; N_ACTIONS],
	specs: [i32; N_SEL_VERBS * 3],
}

fn see(env: &mut BalEnv) -> Seen {
	let mut s = Seen {
		obs: vec![0.0; OBS_SIZE],
		mask: [0; N_ACTIONS],
		specs: [0; N_SEL_VERBS * 3],
	};
	let mut sel = [0.0; SEL_F];
	let mut hctx = [0; HS_CTX];
	env.write_all_obs(&mut s.obs, &mut sel, &mut s.mask, &mut s.specs, &mut hctx);
	s
}

fn n_legal(s: &Seen) -> usize {
	s.mask.iter().filter(|&&x| x != 0).count()
}

/// Plays the first blind greedily (select, play the first five cards)
/// until the shop.
fn step_to_shop(env: &mut BalEnv) -> bool {
	for _ in 0..20 {
		if env.game().flow.state == State::Shop {
			return true;
		}
		if env.game().is_terminal() {
			return false;
		}
		let s = see(env);
		let a = if s.mask[2] != 0 {
			2
		} else if s.mask[5] != 0 {
			5
		} else if s.mask[0] != 0 {
			0
		} else {
			return false;
		};
		let picks: Vec<i32> = if a == 0 {
			let elig = s.specs[2] as u32;
			(0..24).filter(|&i| (elig >> i) & 1 != 0).take(5).collect()
		} else {
			vec![]
		};
		env.step_select(a, &picks);
	}
	env.game().flow.state == State::Shop
}

fn cfg(target: Option<Joker>) -> BalConfig {
	BalConfig {
		back: Back::Yellow,
		stake: Stake::White,
		target_frac: f32::from(u8::from(target.is_some())),
		target_jokers: target.map_or_else(default_target_jokers, |j| vec![j]),
		target_legendary: target.is_some_and(is_legendary),
		record: true,
		..BalConfig::default()
	}
}

fn env_at_shop(seed: u64, target: Option<Joker>) -> BalEnv {
	let mut env = BalEnv::try_new(cfg(target)).expect("a valid config");
	env.reset_index(seed);
	assert!(step_to_shop(&mut env));
	env
}

/// The first booster of shop 1 that `pred` takes and the player can pay.
fn booster_slot(g: &Game, pred: &impl Fn(Booster) -> bool) -> Option<usize> {
	g.areas
		.shop_boosters
		.iter()
		.position(|c| matches!(c.kind, Kind::Booster(b) if pred(b)) && g.run.dollars >= c.core.cost)
}

/// A seed whose first shop holds an affordable booster that `pred` takes,
/// and that slot.
fn find_seed(pred: impl Fn(Booster) -> bool) -> (u64, usize) {
	find_seed_where(pred, |_| true)
}

/// [`find_seed`] whose first shop also passes `shop`.
fn find_seed_where(pred: impl Fn(Booster) -> bool, shop: impl Fn(&Game) -> bool) -> (u64, usize) {
	let mut env = BalEnv::try_new(cfg(None)).expect("a valid config");
	for seed in 0u64..3000 {
		env.reset_index(seed);
		if step_to_shop(&mut env)
			&& shop(env.game())
			&& let Some(slot) = booster_slot(env.game(), &pred)
		{
			return (seed, slot);
		}
	}
	panic!("no seed with such a pack in shop 1");
}

fn arcana(b: Booster) -> bool {
	b.def().kind == PackKind::Arcana
}

fn rng_state(g: &Game) -> (u64, Vec<(String, u64)>) {
	let mut v: Vec<(String, u64)> = g
		.rng
		.named_streams()
		.map(|(n, x)| (n, x.to_bits()))
		.collect();
	v.sort();
	(g.rng.draws(), v)
}

fn kind_at(g: &Game, slot: usize) -> Option<Kind> {
	g.areas
		.pack_cards
		.get(slot)
		.and_then(CardLike::as_card)
		.map(|c| c.kind)
}

#[test]
fn a_legendary_target_forces_the_soul_in_the_first_arcana_pack_and_it_makes_exactly_the_target() {
	let (seed, slot) = find_seed(arcana);
	let mut off = env_at_shop(seed, None);
	off.step_select((ACT_OPEN + slot) as i32, &[]);
	assert_eq!(off.game().flow.state, State::TarotPack);

	for j in LEGENDARIES {
		let mut env = env_at_shop(seed, Some(j));
		let s = see(&mut env);
		assert_eq!(
			s.obs[..OBS_SIZE - 1],
			see(&mut env_at_shop(seed, None)).obs[..OBS_SIZE - 1],
			"the game is the untargeted game until the spawn"
		);
		assert_eq!(s.mask[ACT_OPEN + slot], 1);
		assert_eq!(
			n_legal(&s),
			1,
			"the shop allows only opening the Arcana pack"
		);

		let info = env.step_select((ACT_OPEN + slot) as i32, &[]);
		assert!(!info.illegal);
		let g = env.game();
		assert_eq!(g.flow.state, State::TarotPack);
		assert_eq!(kind_at(g, 0), Some(Kind::Spectral(Spectral::Soul)));
		// Only slot 0 changed; its id, the card ids and the streams are the
		// untargeted game's.
		let og = off.game();
		assert_eq!(g.areas.pack_cards.len(), og.areas.pack_cards.len());
		assert_eq!(
			g.areas.pack_cards[0].core().id,
			og.areas.pack_cards[0].core().id
		);
		for i in 1..g.areas.pack_cards.len() {
			assert_eq!(kind_at(g, i), kind_at(og, i));
		}
		assert_eq!(g.areas.last_id, og.areas.last_id);
		assert_eq!(rng_state(g), rng_state(og), "the spawn draws nothing");
		assert_eq!(g.areas.hand.cards.len(), og.areas.hand.cards.len());

		let s = see(&mut env);
		assert_eq!(s.mask[ACT_PICK], 1);
		assert_eq!(s.mask[ACT_SKIP_PACK], 0);
		assert_eq!(n_legal(&s), 1, "only The Soul may be picked");

		let before = rng_state(env.game());
		let n_jokers = env.game().areas.jokers.len();
		let info = env.step_select(ACT_PICK as i32, &[]);
		assert!(!info.illegal);
		assert!(info.target_taken && info.target_held && !info.target_sold);
		assert_eq!(info.reward, 0.0);
		let g = env.game();
		assert_eq!(g.areas.jokers.len(), n_jokers + 1);
		let made = g.areas.jokers.last().expect("The Soul made a joker");
		assert_eq!(made.kind, Kind::Joker(j), "exactly the target");
		assert_eq!(made.core.edition, None);
		assert!(!made.ability.eternal() && !made.ability.perishable() && !made.ability.rental);
		assert_eq!(rng_state(g).1, before.1, "using it draws nothing");
		assert!(g.watch.soul.is_none());

		// The script replays the spawn and the forced legendary.
		let script = env.script().to_string();
		assert!(
			script.contains(&format!("dbg_pack_card 0 c_soul {}", j.key())),
			"{script}"
		);
		let n = script
			.lines()
			.filter(|l| !l.trim().is_empty() && !l.trim().starts_with('#'))
			.count()
			- 1;
		let replayed = load_starts(&script, &[n]).expect("the script replays");
		let rg = &replayed[0].game;
		assert_eq!(canon::from_sim(rg), canon::from_sim(env.game()), "{j:?}");
	}
}

#[test]
fn an_owned_legendary_is_neither_spawned_nor_forced() {
	let (seed, slot) = find_seed(arcana);
	let mut off = env_at_shop(seed, None);
	off.step_select((ACT_OPEN + slot) as i32, &[]);

	let j = Joker::Perkeo;
	let mut env = BalEnv::try_new(cfg(Some(j))).expect("a valid config");
	env.reset_index(seed);
	env.game_mut().inject(Inject::joker(j));
	env.refresh();
	assert!(step_to_shop(&mut env));
	assert!(n_legal(&see(&mut env)) > 1, "no forced open");
	let info = env.step_select((ACT_OPEN + slot) as i32, &[]);
	assert!(info.target_taken);
	for i in 0..off.game().areas.pack_cards.len() {
		assert_eq!(kind_at(env.game(), i), kind_at(off.game(), i));
	}
	assert!(n_legal(&see(&mut env)) > 1, "no forced pick");
	assert!(!env.script().contains("dbg_pack_card"));
}

#[test]
fn an_arcana_pack_opened_without_a_free_joker_slot_is_left_alone() {
	let (seed, _) = find_seed(arcana);
	let mut env = BalEnv::try_new(cfg(Some(Joker::Yorick))).expect("a valid config");
	env.reset_index(seed);
	for _ in 0..5 {
		env.game_mut().inject(Inject::joker(Joker::Joker));
	}
	env.refresh();
	assert!(!env.game().areas.joker_room());
	assert!(step_to_shop(&mut env));
	assert!(!env.game().areas.joker_room());
	assert!(n_legal(&see(&mut env)) > 1, "no forced open without a slot");
	let slot = booster_slot(env.game(), &arcana).expect("the same shop");
	env.step_select((ACT_OPEN + slot) as i32, &[]);
	assert_eq!(env.game().flow.state, State::TarotPack);
	assert_ne!(kind_at(env.game(), 0), Some(Kind::Spectral(Spectral::Soul)));
	assert!(env.game().watch.soul.is_none());
	assert_eq!(see(&mut env).mask[ACT_SKIP_PACK], 1, "nothing forced");
	assert!(!env.script().contains("dbg_pack_card"));
}

#[test]
fn a_mega_arcana_pack_forces_only_its_first_pick() {
	let (seed, slot) = find_seed(|b| matches!(b, Booster::ArcanaMega1 | Booster::ArcanaMega2));
	let mut env = env_at_shop(seed, Some(Joker::Triboulet));
	env.step_select((ACT_OPEN + slot) as i32, &[]);
	assert_eq!(env.game().pack.choices, Some(2), "a Mega pack: two picks");
	let s = see(&mut env);
	assert_eq!((s.mask[ACT_PICK], n_legal(&s)), (1, 1));
	let info = env.step_select(ACT_PICK as i32, &[]);
	assert!(info.target_taken);
	assert_eq!(env.game().flow.state, State::TarotPack, "a pick is left");
	let s = see(&mut env);
	assert!(n_legal(&s) > 1, "the second pick is free");
	assert_eq!(s.mask[ACT_SKIP_PACK], 1);
}

#[test]
fn buffoon_packs_are_untouched_for_a_legendary_target() {
	let no_arcana = |g: &Game| {
		!g.areas
			.shop_boosters
			.iter()
			.any(|c| matches!(c.kind, Kind::Booster(b) if arcana(b)))
	};
	let (seed, slot) = find_seed_where(|b| b.def().kind == PackKind::Buffoon, no_arcana);
	let mut off = env_at_shop(seed, None);
	let mut env = env_at_shop(seed, Some(Joker::Chicot));
	assert!(n_legal(&see(&mut env)) > 1, "no Buffoon pack forced");
	off.step_select((ACT_OPEN + slot) as i32, &[]);
	env.step_select((ACT_OPEN + slot) as i32, &[]);
	assert_eq!(env.game().flow.state, State::BuffoonPack);
	for i in 0..off.game().areas.pack_cards.len() {
		assert_eq!(kind_at(env.game(), i), kind_at(off.game(), i));
	}
	assert_eq!(see(&mut env).mask[ACT_SKIP_PACK], 1);
	assert!(!env.script().contains("dbg_pack"));
}

#[test]
fn legendaries_are_drawn_only_with_the_option() {
	assert_eq!(target_pool(false), default_target_jokers());
	let all = target_pool(true);
	assert_eq!(all.len(), 150);
	assert_eq!(all.iter().filter(|j| is_legendary(**j)).count(), 5);
	for j in RARITY_POOL_4 {
		assert!(LEGENDARIES.contains(&j));
	}
	assert_eq!(parse_target_jokers("", true).unwrap(), all);
	assert_eq!(parse_target_jokers("j_perkeo", true).unwrap(), vec![
		Joker::Perkeo
	]);
	assert!(parse_target_jokers("j_perkeo", false).is_err());
	assert!(parse_target_jokers("j_joker,j_caino", false).is_err());

	let refused = BalEnv::try_new(BalConfig {
		target_jokers: vec![Joker::Caino],
		..BalConfig::default()
	});
	assert_eq!(
		refused.err(),
		Some(ConfigError::TargetLegendary(Joker::Caino))
	);

	let count = |c: BalConfig| {
		let mut env = BalEnv::try_new(c).expect("a valid config");
		let mut n = 0;
		for seed in 0..3000 {
			env.reset_index(seed);
			n += usize::from(env.target_joker().is_some_and(is_legendary));
		}
		n
	};
	let base = BalConfig {
		target_frac: 1.0,
		..BalConfig::default()
	};
	assert_eq!(count(base.clone()), 0);
	assert_eq!(
		count(BalConfig {
			target_legendary: true,
			..base.clone()
		}),
		0,
		"the option alone keeps the given pool"
	);
	assert!(
		count(BalConfig {
			target_legendary: true,
			target_jokers: target_pool(true),
			..base
		}) > 0
	);
}

#[expect(clippy::fn_params_excessive_bools, reason = "test helper flags")]
fn open_pack_and_pick_target(
	target: Joker, stake: Stake, seed: u64, slot: usize, sell_value_one: bool, eternal: bool,
) -> (f64, bool) {
	let mut env = BalEnv::try_new(BalConfig {
		back: Back::Yellow,
		stake,
		target_frac: 1.0,
		target_jokers: vec![target],
		target_legendary: is_legendary(target),
		target_sell_value_one: sell_value_one,
		target_eternal: eternal,
		..BalConfig::default()
	})
	.expect("valid config");
	env.reset_index(seed);
	assert!(step_to_shop(&mut env), "reached shop for seed {seed}");
	env.game_mut().run.dollars = 50.0;
	env.refresh();
	let open = env.step_select((ACT_OPEN + slot) as i32, &[]);
	assert!(!open.illegal, "opening forced pack at slot {slot}");
	let pick = env.step_select(ACT_PICK as i32, &[]);
	assert!(!pick.illegal, "picking forced target");
	let card = env
		.game()
		.areas
		.jokers
		.iter()
		.find(|c| c.kind == Kind::Joker(target))
		.expect("target acquired");
	(card.core.sell_cost, card.ability.eternal())
}

#[test]
fn target_sell_value_one_clamps_buffoon_and_soul_targets() {
	// First shop always has a Buffoon pack at slot 0; Baron normally sells for $4.
	let (b_seed, b_slot) = find_seed(|b| b.def().kind == PackKind::Buffoon);
	let (baron_def, _) =
		open_pack_and_pick_target(Joker::Baron, Stake::Gold, b_seed, b_slot, false, false);
	assert_eq!(baron_def, 4.0);
	let (baron_one, _) =
		open_pack_and_pick_target(Joker::Baron, Stake::Gold, b_seed, b_slot, true, false);
	assert_eq!(baron_one, 1.0);

	// Caino (Soul legendary) normally sells for $10.
	let (a_seed, a_slot) = find_seed(arcana);
	let (caino_def, _) =
		open_pack_and_pick_target(Joker::Caino, Stake::Gold, a_seed, a_slot, false, false);
	assert_eq!(caino_def, 10.0);
	let (caino_one, _) =
		open_pack_and_pick_target(Joker::Caino, Stake::Gold, a_seed, a_slot, true, false);
	assert_eq!(caino_one, 1.0);
}

#[test]
fn target_eternal_rolls_30_percent_on_black_plus_respecting_compat() {
	let mut n_gold_baron = 0;
	let mut n_gold_inv = 0;
	let mut n_white_baron = 0;
	let mut n_gold_off = 0;
	let mut tested = 0;
	for seed in 1..=600 {
		let mut probe = BalEnv::try_new(BalConfig {
			back: Back::Yellow,
			stake: Stake::Gold,
			..BalConfig::default()
		})
		.expect("valid config");
		probe.reset_index(seed);
		if !step_to_shop(&mut probe) {
			continue;
		}
		let Some(slot) = probe
			.game()
			.areas
			.shop_boosters
			.iter()
			.position(|c| matches!(c.kind, Kind::Booster(b) if b.def().kind == PackKind::Buffoon))
		else {
			continue;
		};
		let (_, et_b) =
			open_pack_and_pick_target(Joker::Baron, Stake::Gold, seed, slot, true, true);
		n_gold_baron += usize::from(et_b);
		let (_, et_i) =
			open_pack_and_pick_target(Joker::Invisible, Stake::Gold, seed, slot, true, true);
		n_gold_inv += usize::from(et_i);
		let (_, et_w) =
			open_pack_and_pick_target(Joker::Baron, Stake::White, seed, slot, true, true);
		n_white_baron += usize::from(et_w);
		let (_, et_o) =
			open_pack_and_pick_target(Joker::Baron, Stake::Gold, seed, slot, true, false);
		n_gold_off += usize::from(et_o);
		tested += 1;
		if tested == 50 {
			break;
		}
	}
	assert_eq!(tested, 50);
	assert!(
		(6..=26).contains(&n_gold_baron),
		"expected ~30% eternal on Gold Baron, got {n_gold_baron}/50"
	);
	assert_eq!(n_gold_inv, 0, "Invisible Joker is not eternal_compat");
	assert_eq!(n_white_baron, 0, "White stake has no eternals");
	assert_eq!(n_gold_off, 0, "target_eternal=false gives no eternals");
}
