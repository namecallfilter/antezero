//! The target-joker options added after 7cf66ff (trigger reward, weighted
//! draw, sell reward modes) leave their defaults bitwise identical to it:
//! random-policy rollouts with `target_frac` 0 and 0.5 give the digests that
//! 7cf66ff gives (its rewards, step info, observations and masks).
//!
//! The digests are 7cf66ff's. A deliberate change of the simulator's games
//! or rewards changes them too: check it against the commit before it, then
//! update them.

#![allow(
	clippy::cast_possible_truncation,
	clippy::cast_possible_wrap,
	clippy::cast_sign_loss,
	reason = "small action ids and card positions"
)]

use std::cell::RefCell;

use sim::balatro::{BalConfig, BalEnv, HS_CTX, N_ACTIONS, N_SEL_VERBS, OBS_SIZE, SEL_F, SelSpec};

struct Fnv(u64);

impl Fnv {
	fn bytes(&mut self, b: &[u8]) {
		for &x in b {
			self.0 ^= u64::from(x);
			self.0 = self.0.wrapping_mul(0x100_0000_01b3);
		}
	}

	fn u32(&mut self, x: u32) {
		self.bytes(&x.to_le_bytes());
	}
}

thread_local! {
	/// Targeted games, games that took the target, the highest ante: to see
	/// that the rollouts reach the curriculum.
	static STATS: RefCell<(u64, u64, i32)> = const { RefCell::new((0, 0, 0)) };
}

/// The selection verb of action `a`, if it takes cards.
fn verb(a: usize) -> Option<usize> {
	match a {
		0 | 1 => Some(a),
		71..=80 => Some(a - 71 + 2),
		32..=39 => Some(a - 32 + 12),
		140 => Some(20),
		141..=151 => Some(a - 141 + 21),
		_ => None,
	}
}

/// Plays `games` episodes (seed indices from 0) with a seeded random legal
/// policy and digests every step.
fn rollout_digest(cfg: &BalConfig, games: u64) -> u64 {
	let mut env = BalEnv::try_new(cfg.clone()).expect("a valid config");
	let mut h = Fnv(0xcbf2_9ce4_8422_2325);
	let mut rng: u64 = 0x9e37_79b9_7f4a_7c15;
	let mut next = || {
		rng ^= rng << 13;
		rng ^= rng >> 7;
		rng ^= rng << 17;
		rng
	};
	let mut obs = vec![0.0f32; OBS_SIZE];
	let mut sel = [0.0f32; SEL_F];
	let mut mask = [0u8; N_ACTIONS];
	let mut specs = [0i32; N_SEL_VERBS * 3];
	let mut hctx = [0i32; HS_CTX];
	for seed in 0..games {
		env.reset_index(seed);
		loop {
			env.write_all_obs(&mut obs, &mut sel, &mut mask, &mut specs, &mut hctx);
			for x in &obs {
				h.u32(x.to_bits());
			}
			h.bytes(&mask);
			let legal: Vec<usize> = (0..N_ACTIONS).filter(|&a| mask[a] != 0).collect();
			if legal.is_empty() {
				break;
			}
			// Mostly the best declared poker hand when one can be played (the
			// hands list the best first), else any legal action.
			let declared = legal.iter().copied().find(|&a| a >= 141);
			let a = match declared {
				Some(d) if next() % 10 < 8 => d,
				_ => legal[(next() % legal.len() as u64) as usize],
			};
			let mut picks = Vec::new();
			if let Some(v) = verb(a) {
				let spec = SelSpec {
					lo: usize::try_from(specs[v * 3]).unwrap_or(0),
					hi: usize::try_from(specs[v * 3 + 1]).unwrap_or(0),
					eligible: specs[v * 3 + 2] as u32,
				};
				let mut prefix = 0u32;
				loop {
					let rule = env.pick_rule(v, &spec, prefix, picks.len());
					let bits: Vec<i32> = (0..24).filter(|i| (rule.cards >> i) & 1 != 0).collect();
					if bits.is_empty() || (rule.can_stop && next() % 4 == 0) {
						break;
					}
					let c = bits[(next() % bits.len() as u64) as usize];
					picks.push(c);
					prefix |= 1 << c;
				}
			}
			let info = env.step_select(a as i32, &picks);
			h.u32(info.reward.to_bits());
			h.bytes(&[
				u8::from(info.terminated),
				u8::from(info.truncated),
				u8::from(info.illegal),
				u8::from(info.won),
				u8::from(info.target_taken),
				u8::from(info.target_sold),
				u8::from(info.target_held),
			]);
			h.u32(info.ante as u32);
			h.u32(info.dollars as u32);
			h.u32(info.target.map_or(u32::MAX, |t| t as u32));
			if info.terminated || info.truncated {
				STATS.with(|st| {
					let mut st = st.borrow_mut();
					st.0 += u64::from(info.target.is_some());
					st.1 += u64::from(info.target_taken);
					st.2 = st.2.max(info.ante);
				});
				break;
			}
		}
	}
	h.0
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
	let d = rollout_digest(&cfg(0.0), GAMES);
	println!("digest frac 0: {d:#018x}");
	assert_eq!(d, DIGEST_OFF);
}

#[test]
fn targeted_rollouts_with_default_options_match_7cf66ff() {
	let d = rollout_digest(&cfg(0.5), GAMES);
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
	);
	assert_eq!(d, DIGEST_HALF);
}

const DIGEST_OFF: u64 = 0xc45d_28db_196c_5a0d;
const DIGEST_HALF: u64 = 0x89d7_959b_7718_e19f;
