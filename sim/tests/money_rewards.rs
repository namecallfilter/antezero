//! The money reward over the ante (`reward_money` with `money_per_ante`):
//! each step pays the dollars it earned over `money_per_reward` times the
//! ante it ends at (at least 1), and with no win reward and no loss partial
//! credit that is the whole return.

#![allow(
	clippy::float_cmp,
	reason = "both sides are the same f32 sum or quotient"
)]

use sim::balatro::{
	ACT_END_SHOP, ACT_PLAY, ACT_SELECT_BLIND, ACT_SKIP_PACK, BalConfig, BalEnv, BalStepInfo,
};
use sim::game::State;

const PER_REWARD: f32 = 4.0;

fn config(money_per_ante: bool) -> BalConfig {
	BalConfig {
		max_steps: 5000,
		reward_win: 0.0,
		reward_win_log: false,
		endless_ante: 0,
		reward_lose_partial: false,
		reward_money: true,
		money_per_reward: PER_REWARD,
		money_per_ante,
		..BalConfig::default()
	}
}

/// Every step of a run on `seed` that beats each blind with one card and
/// buys nothing, until the run ends (won) or `stop` says so.
fn play(cfg: BalConfig, seed: u64, stop: impl Fn(&BalStepInfo) -> bool) -> Vec<BalStepInfo> {
	let mut env = BalEnv::try_new(cfg).expect("a valid config");
	env.reset_index(seed);
	let mut infos = Vec::new();
	for _ in 0..2000 {
		let info = match env.game().flow.state {
			State::BlindSelect => step(&mut env, ACT_SELECT_BLIND, &[]),
			State::SelectingHand => {
				let g = env.game_mut();
				g.round.chips = g.blind.chips;
				env.refresh();
				play_one_card(&mut env)
			}
			State::Shop => step(&mut env, ACT_END_SHOP, &[]),
			State::TarotPack
			| State::PlanetPack
			| State::SpectralPack
			| State::StandardPack
			| State::BuffoonPack => step(&mut env, ACT_SKIP_PACK, &[]),
			s => panic!("no plan for state {s:?}"),
		};
		infos.push(info);
		if info.terminated || info.truncated || stop(&info) {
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

/// Plays a hand the game allows: one card if it can, otherwise the first
/// five or four cards.
fn play_one_card(env: &mut BalEnv) -> BalStepInfo {
	let play = i32::try_from(ACT_PLAY).expect("an action id fits i32");
	let n = i32::try_from(env.game().areas.hand.cards.len()).expect("a hand fits i32");
	for cards in (0..n)
		.map(|i| vec![i])
		.chain([vec![0, 1, 2, 3, 4], vec![0, 1, 2, 3]])
	{
		let info = env.step_select(play, &cards);
		if !info.illegal {
			return info;
		}
	}
	panic!("no hand can be played");
}

fn ante_f32(ante: i32) -> f32 {
	f32::from(i16::try_from(ante.max(1)).expect("a small ante"))
}

#[test]
fn each_step_pays_its_money_over_the_ante_it_ends_at() {
	for seed in 0..3 {
		let infos = play(config(true), seed, |_| false);
		let last = infos.last().expect("steps");
		assert!(last.won && last.terminated, "seed {seed}: the run is won");
		for (k, i) in infos.iter().enumerate() {
			let want = i.earned / (PER_REWARD * ante_f32(i.ante));
			assert_eq!(i.reward, want, "seed {seed} step {k} (ante {})", i.ante);
		}
		assert!(
			infos.iter().any(|i| i.earned > 0.0 && i.ante >= 2),
			"seed {seed}: money is earned past ante 1, so the division is tested"
		);
		let total: f32 = infos.iter().map(|i| i.reward).sum();
		assert!(total > 0.0, "seed {seed}: a won run earns money");
	}
}

#[test]
fn without_money_per_ante_the_same_steps_pay_ante_times_more() {
	let by_ante = play(config(true), 1, |_| false);
	let flat = play(config(false), 1, |_| false);
	assert_eq!(by_ante.len(), flat.len(), "the same run");
	for (a, f) in by_ante.iter().zip(&flat) {
		assert_eq!((a.earned, a.ante), (f.earned, f.ante));
		assert_eq!(f.reward, f.earned / PER_REWARD);
		assert_eq!(a.reward, f.reward / ante_f32(a.ante));
	}
}

#[test]
fn an_ante_below_one_divides_by_one() {
	let mut env = BalEnv::try_new(config(true)).expect("a valid config");
	env.reset_index(0);
	step(&mut env, ACT_SELECT_BLIND, &[]);
	let g = env.game_mut();
	g.run.ante = 0;
	g.round.chips = g.blind.chips;
	env.refresh();
	// The hand beats the blind, and the step goes on through its cash-out.
	let info = play_one_card(&mut env);
	assert!(info.ante <= 0 && info.earned > 0.0, "{info:?}");
	assert_eq!(info.reward, info.earned / PER_REWARD);
}
