//! The target-joker options added after 7cf66ff (trigger reward, weighted
//! draw, sell reward modes) leave their defaults bitwise identical to it:
//! random-policy rollouts with `target_frac` 0 and 0.5 give the digests that
//! 7cf66ff gives (its rewards, step info, observations and masks).
//!
//! The digests are 7cf66ff's. A deliberate change of the simulator's games
//! or rewards changes them too: check it against the commit before it, then
//! update them.

mod rollout;

use std::cell::RefCell;

use rollout::rollout_digest;
use sim::balatro::{BalConfig, BalStepInfo};

thread_local! {
	/// Targeted games, games that took the target, the highest ante: to see
	/// that the rollouts reach the curriculum.
	static STATS: RefCell<(u64, u64, i32)> = const { RefCell::new((0, 0, 0)) };
}

/// Counts an episode's end into [`STATS`].
fn count(info: &BalStepInfo) {
	if info.terminated || info.truncated {
		STATS.with(|st| {
			let mut st = st.borrow_mut();
			st.0 += u64::from(info.target.is_some());
			st.1 += u64::from(info.target_taken);
			st.2 = st.2.max(info.ante);
		});
	}
}

fn cfg(target_frac: f32) -> BalConfig {
	BalConfig {
		max_steps: 600,
		target_frac,
		..BalConfig::default()
	}
}

const GAMES: u64 = 400;

#[test]
fn untargeted_rollouts_match_7cf66ff() {
	let d = rollout_digest(&cfg(0.0), GAMES, |_, _, _| {});
	println!("digest frac 0: {d:#018x}");
	assert_eq!(d, DIGEST_OFF);
}

#[test]
fn targeted_rollouts_with_default_options_match_7cf66ff() {
	let d = rollout_digest(&cfg(0.5), GAMES, |_, info, _| count(info));
	println!("digest frac 0.5: {d:#018x}");
	STATS.with(|st| println!("targeted, taken, top ante: {:?}", st.borrow()));
	assert_eq!(d, DIGEST_HALF);
}

#[test]
fn joker_activation_stats_change_no_game() {
	let d = rollout_digest(
		&BalConfig {
			joker_activation_stats: true,
			..cfg(0.5)
		},
		GAMES,
		|_, _, _| {},
	);
	assert_eq!(d, DIGEST_HALF);
}

const DIGEST_OFF: u64 = 0xc45d_28db_196c_5a0d;
const DIGEST_HALF: u64 = 0x89d7_959b_7718_e19f;
