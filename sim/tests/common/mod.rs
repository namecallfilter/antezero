//! Steps shared by the reward tests.

use sim::balatro::{ACT_PLAY, BalEnv, BalStepInfo};

/// Takes the action `a` with `cards`, which must be legal.
pub fn step(env: &mut BalEnv, a: usize, cards: &[i32]) -> BalStepInfo {
	let info = env.step_select(i32::try_from(a).expect("an action id fits i32"), cards);
	assert!(!info.illegal, "action {a} {cards:?} is legal");
	info
}

/// Plays a hand the game allows: one card if it can (the first such),
/// otherwise the first five or four cards (The Psychic, a forced card).
pub fn play_one_card(env: &mut BalEnv) -> BalStepInfo {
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
