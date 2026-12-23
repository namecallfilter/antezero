//! The Jokerless challenge in the environment: off (no challenge, or a
//! challenge for a share 0 of the runs) the games are bitwise the ones
//! fc18ccc (the commit before challenges) gives; on, every run follows the
//! challenge's rules and restrictions. That the challenge's games are the
//! real game's is the oracle's to check (`difftest ... c_jokerless_1`).

mod rollout;

use rollout::rollout_digest;
use sim::balatro::{BalConfig, BalEnv, OBS_GROUPS};
use sim::data::{ALL_BACKS, Back, Booster, Center, Spectral, Tarot, Voucher};
use sim::game::Bans;
use sim::{AnyCard, Challenge, Game, Kind, Stake};

const GAMES: u64 = 300;

/// fc18ccc's digests of [`GAMES`] rollouts without a challenge.
const UNCHANGED: [(Back, Stake, u64); 3] = [
	(Back::Red, Stake::Gold, 0x24cb_7d13_2637_9250),
	(Back::Ghost, Stake::Gold, 0xc3f7_5034_a9b9_521f),
	(Back::Erratic, Stake::Purple, 0xf0f0_b49f_fdce_c133),
];

fn cfg(back: Back, stake: Stake) -> BalConfig {
	BalConfig {
		back,
		stake,
		max_steps: 600,
		..BalConfig::default()
	}
}

#[test]
fn without_a_challenge_the_games_are_fc18ccc_s() {
	for (back, stake, digest) in UNCHANGED {
		assert_eq!(
			rollout_digest(&cfg(back, stake), GAMES, |_, _, _| {}),
			digest,
			"{} stake {}",
			back.key(),
			u8::from(stake)
		);
		let never = BalConfig {
			challenge: Some(Challenge::Jokerless),
			challenge_frac: 0.0,
			..cfg(back, stake)
		};
		let mut challenged = 0;
		let d = rollout_digest(&never, GAMES, |_, info, _| {
			challenged += u32::from(info.challenge);
		});
		assert_eq!(
			(d, challenged),
			(digest, 0),
			"challenge_frac 0: {} stake {}",
			back.key(),
			u8::from(stake)
		);
	}
}

/// The observation's offset of the group `name`.
fn group_offset(name: &str) -> (usize, usize) {
	let mut at = 0;
	for g in OBS_GROUPS {
		if g.name == name {
			return (at, g.rows * g.columns);
		}
		at += g.rows * g.columns;
	}
	panic!("no observation group {name}")
}

/// The observation's deck number of the Challenge Deck: 1 + its place
/// among the decks by key (`RLBalatro`'s ids).
fn challenge_deck_feature() -> f32 {
	let mut keys: Vec<&str> = ALL_BACKS.iter().map(|b| b.key()).collect();
	keys.sort_unstable();
	let rank = keys
		.iter()
		.position(|&k| k == "b_challenge")
		.expect("the Challenge Deck is a deck");
	f32::from(u8::try_from(rank + 1).expect("a few decks"))
}

/// Whether the card `kind` is one the Jokerless challenge keeps out of the
/// run: a joker, a banned card, or Black Hole (which only the banned
/// Soul's roll makes).
fn kept_out(kind: Kind) -> bool {
	let bans = Challenge::Jokerless.bans();
	matches!(kind, Kind::Joker(_) | Kind::Spectral(Spectral::BlackHole))
		|| bans.cards.contains(kind.center())
}

fn any_kind(c: &AnyCard) -> Option<Kind> {
	match c {
		AnyCard::Card(c) => Some(c.kind),
		AnyCard::Playing(_) => None,
	}
}

/// What of the challenge's restrictions `g` breaks, if any.
fn broken_rule(g: &Game) -> Option<String> {
	let bans = Challenge::Jokerless.bans();
	let a = &g.areas;
	let kinds = a
		.consumables
		.iter()
		.chain(&a.shop_vouchers)
		.chain(&a.shop_boosters)
		.map(|c| c.kind)
		.chain(a.shop_jokers.iter().filter_map(any_kind))
		.chain(a.pack_cards.iter().filter_map(any_kind));
	for k in kinds {
		if kept_out(k) {
			return Some(format!("{k:?} in the run"));
		}
	}
	let tags = [g.blind_select.skip_tags.small, g.blind_select.skip_tags.big];
	if let Some(t) = tags
		.into_iter()
		.flatten()
		.chain(g.tags.held.iter().map(|t| t.kind))
		.find(|&t| bans.tags.contains(t))
	{
		return Some(format!("tag {t:?}"));
	}
	if bans.bosses.contains(g.blind_select.boss) {
		return Some(format!("boss {:?}", g.blind_select.boss));
	}
	if !a.jokers.is_empty() || a.limits.jokers.limit != 0.0 || g.shop.joker_rate != 0.0 {
		return Some("a joker slot or a shop joker".to_owned());
	}
	None
}

/// Plays Jokerless rollouts at `stake` and checks every step. Returns the
/// digest, the highest ante and the shops seen.
fn jokerless_rollouts(stake: Stake) -> (u64, i32, u32) {
	let (scalars, _) = group_offset("scalars");
	let (jokers, joker_len) = group_offset("jokers");
	let deck = challenge_deck_feature();
	let (mut top_ante, mut shops) = (0, 0);
	let c = BalConfig {
		challenge: Some(Challenge::Jokerless),
		target_frac: 0.5,
		..cfg(Back::Blue, stake)
	};
	let d = rollout_digest(&c, 4 * GAMES, |env: &BalEnv, info, obs| {
		let g = env.game();
		assert!(info.challenge && g.setup.challenge == Some(Challenge::Jokerless));
		assert_eq!((g.setup.back, g.setup.stake), (Back::Challenge, stake));
		assert!(info.target.is_none(), "a challenge run has no target");
		if let Some(rule) = broken_rule(g) {
			panic!("{rule} (seed {}, ante {})", g.rng.seed(), g.run.ante);
		}
		assert_eq!(obs[scalars + 38], deck, "the deck feature");
		assert_eq!(obs[scalars + 21], 0.0, "the joker slots feature");
		assert!(obs[jokers..jokers + joker_len].iter().all(|&x| x == 0.0));
		top_ante = top_ante.max(info.ante);
		shops += u32::from(!g.areas.shop_boosters.is_empty());
	});
	(d, top_ante, shops)
}

#[test]
fn jokerless_runs_keep_the_challenge_s_rules_at_white_and_gold_stake() {
	for stake in [Stake::White, Stake::Gold] {
		let (d, top_ante, shop_steps) = jokerless_rollouts(stake);
		println!(
			"stake {}: digest {d:#018x}, top ante {top_ante}, shop steps {shop_steps}",
			u8::from(stake)
		);
		assert!(
			top_ante >= 2 && shop_steps > 1000,
			"the rollouts reach shops"
		);
	}
}

#[test]
fn challenge_frac_makes_a_share_of_the_runs_challenges() {
	let c = BalConfig {
		challenge: Some(Challenge::Jokerless),
		challenge_frac: 0.5,
		..cfg(Back::Red, Stake::Gold)
	};
	let (mut challenges, mut games) = (0, 0);
	rollout_digest(&c, GAMES, |env, info, _| {
		let g = env.game();
		let back = if info.challenge {
			Back::Challenge
		} else {
			Back::Red
		};
		assert_eq!(g.setup.back, back);
		if info.terminated || info.truncated {
			games += 1;
			challenges += u32::from(info.challenge);
		}
	});
	assert!(
		(games * 2 / 5..=games * 3 / 5).contains(&challenges),
		"{challenges} of {games}"
	);
}

#[test]
fn a_jokerless_run_starts_as_the_game_starts_it() {
	let g = Game::new_challenge_run("JOKERLESS", Challenge::Jokerless, Stake::Gold);
	assert_eq!(g.setup.back, Back::Challenge);
	assert_eq!(g.areas.limits.jokers.limit, 0.0);
	assert_eq!(g.shop.joker_rate, 0.0);
	// The Challenge Deck has no bonus: the standard 52 cards, 4 hands, 3
	// discards (Blue Stake and above: 2), $4, hand size 8.
	assert_eq!(g.areas.playing_card_count(), 52);
	assert_eq!((g.round.base_hands, g.round.base_discards), (4.0, 2.0));
	assert_eq!((g.run.dollars, g.areas.hand.limit.limit), (4.0, 8.0));
	let bans = g.history.bans;
	assert!(bans.cards.contains(Center::Tarot(Tarot::Judgement)));
	assert!(bans.cards.contains(Center::Voucher(Voucher::Antimatter)));
	assert!(bans.cards.contains(Center::Booster(Booster::BuffoonMega1)));
	assert_eq!(g.to_dump()["challenge"], "c_jokerless_1");
	let normal = Game::new_run("JOKERLESS", Back::Red, Stake::Gold);
	assert_eq!(normal.history.bans, Bans::default());
	assert_eq!(normal.to_dump()["challenge"], serde_json::Value::Null);
}
