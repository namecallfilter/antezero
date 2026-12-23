//! The `won_now` step flag: it marks the step that wins the run, once,
//! whether or not the episode goes on in Endless Mode, and never a lost run.

use sim::balatro::{
	ACT_END_SHOP, ACT_PLAY, ACT_SELECT_BLIND, ACT_SKIP_BLIND, ACT_SKIP_PACK, BalConfig, BalEnv,
	BalStepInfo,
};
use sim::game::State;

fn config() -> BalConfig {
	BalConfig {
		max_steps: 5000,
		endless_ante: 0,
		..BalConfig::default()
	}
}

/// How an episode plays its blinds: `skip(ante, blind)` (blind 0 small, 1
/// big) skips that blind where the game allows it, and the blind numbered
/// `lose_at` (counting cleared and skipped blinds from the run's start) is
/// lost.
struct Plan<F: Fn(u32, u32) -> bool> {
	skip: F,
	lose_at: Option<u32>,
}

/// What every step of the episode `env` is at the start of did.
fn play_steps<F: Fn(u32, u32) -> bool>(env: &mut BalEnv, plan: &Plan<F>) -> Vec<BalStepInfo> {
	let mut infos = Vec::new();
	for _ in 0..2000 {
		let done = env.game().run.blinds_cleared;
		let info = match env.game().flow.state {
			State::BlindSelect => {
				let mask = env.action_mask();
				let a = if (plan.skip)(done / 3 + 1, done % 3) && mask[ACT_SKIP_BLIND] != 0 {
					ACT_SKIP_BLIND
				} else {
					ACT_SELECT_BLIND
				};
				step(env, a, &[])
			}
			State::SelectingHand => {
				let g = env.game_mut();
				if plan.lose_at == Some(done) {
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
		infos.push(info);
		if info.terminated || info.truncated {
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

/// Plays a hand the game allows: one card if it can (the first such),
/// otherwise the first five or four cards (The Psychic, a forced card).
fn play_one_card(env: &mut BalEnv) -> BalStepInfo {
	let play = i32::try_from(ACT_PLAY).expect("an action id fits i32");
	let n = i32::try_from(env.game().areas.hand.cards.len()).expect("a hand fits i32");
	let singles = (0..n).map(|i| vec![i]);
	for cards in singles.chain([vec![0, 1, 2, 3, 4], vec![0, 1, 2, 3]]) {
		let info = env.step_select(play, &cards);
		if !info.illegal {
			return info;
		}
	}
	panic!("no hand can be played");
}

fn fresh_env(seed: u64, cfg: BalConfig) -> BalEnv {
	let mut env = BalEnv::try_new(cfg).expect("a valid config");
	env.reset_index(seed);
	env
}

#[test]
fn won_now_marks_the_winning_step_once() {
	let plan = Plan {
		skip: |_, _| false,
		lose_at: None,
	};
	// Without Endless Mode: the terminal win step.
	let infos = play_steps(&mut fresh_env(3, config()), &plan);
	let wins: Vec<usize> = (0..infos.len()).filter(|&k| infos[k].won_now).collect();
	assert_eq!(wins, [infos.len() - 1], "only the last step");
	assert!(infos[infos.len() - 1].won);

	// In Endless Mode up to ante 9: the step that beat the ante-8 boss, and
	// not the step that ends the episode past it.
	let endless = BalConfig {
		endless_ante: 9,
		..config()
	};
	let infos = play_steps(&mut fresh_env(3, endless), &plan);
	let wins: Vec<usize> = (0..infos.len()).filter(|&k| infos[k].won_now).collect();
	assert_eq!(wins.len(), 1, "one winning step");
	let k = wins[0];
	assert!(k + 1 < infos.len(), "the episode goes on after the win");
	assert!(!infos[k].terminated && infos[k].ante > 8);
	assert_eq!(infos[k - 1].ante, 8);
	let end = infos[infos.len() - 1];
	assert!(end.terminated && end.won && !end.won_now);

	// A lost run never sets it.
	let lost_run = play_steps(&mut fresh_env(4, config()), &Plan {
		skip: |_, _| false,
		lose_at: Some(5),
	});
	assert!(lost_run.iter().all(|i| !i.won_now));
}
