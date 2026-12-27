//! The critic's privileged observation (`BalEnv::write_privileged`): the
//! draw-pile rows are the cards in the order they are drawn, shown only
//! while a blind is played, and the next ante's boss is always shown.

use sim::balatro::{
	ACT_DISCARD, ACT_SELECT_BLIND, BalConfig, BalEnv, PRIV_DRAW, PRIV_SCALAR_F, PRIV_SIZE,
};

const CARD_F: usize = (PRIV_SIZE - PRIV_SCALAR_F) / PRIV_DRAW;

fn privileged(env: &mut BalEnv) -> Vec<f32> {
	let mut out = vec![0.0; PRIV_SIZE];
	env.write_privileged(&mut out);
	out
}

fn row(p: &[f32], i: usize) -> &[f32] {
	&p[i * CARD_F..(i + 1) * CARD_F]
}

fn act(a: usize) -> i32 {
	i32::try_from(a).expect("an action id fits an i32")
}

#[test]
fn draw_rows_follow_the_draw_order() {
	let mut env = BalEnv::try_new(BalConfig::default()).expect("the default config is valid");
	env.reset("PRIVTEST");
	let before = privileged(&mut env);
	let draw = PRIV_DRAW * CARD_F;
	assert!(
		before[..draw].iter().all(|&x| x == 0.0),
		"no pile before the blind"
	);
	assert_eq!(before[draw], 0.0);
	assert!(before[draw + 1] > 0.0, "the next boss is always shown");

	let info = env.step_select(act(ACT_SELECT_BLIND), &[]);
	assert!(!info.illegal);
	let p0 = privileged(&mut env);
	assert_eq!(p0[draw], 1.0);
	assert!((0..PRIV_DRAW).all(|i| row(&p0, i)[0] == 1.0));

	// Discarding two cards draws the pile's next two: the rows move up by two.
	let info = env.step_select(act(ACT_DISCARD), &[0, 1]);
	assert!(!info.illegal);
	let p1 = privileged(&mut env);
	for i in 0..PRIV_DRAW - 2 {
		assert_eq!(row(&p1, i), row(&p0, i + 2), "row {i}");
	}
	assert_eq!(
		p1[draw + 1],
		p0[draw + 1],
		"the next boss is not rerolled by a draw"
	);
}
