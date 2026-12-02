//! The reward `VecEnv` pays: the true objective with potential shaping, or
//! blinds beaten.

use sim::game::{BlindSlot, BlindStatus, Game as SimGame, Phase};
use sim::num;

/// The shaping potential `w_blind * progress + w_score * fraction of the
/// current blind's chips scored`, with progress = the run position in blinds
/// (the blinds of every finished ante plus this ante's defeated ones). The
/// lost blind's fraction is kept at game over: if losing dropped it,
/// delaying a loss would pay (stalling).
// Counting blinds cleared instead would pay for skipping blinds and for
// Hieroglyph/Petroglyph (which add an ante of blinds to beat), and policies
// exploit both.
pub(crate) fn potential(g: &SimGame, w_blind: f32, w_score: f32) -> f32 {
	let in_round = matches!(g.flow.phase, Phase::Round | Phase::GameOver);
	let round = if in_round && g.blind.chips > 0.0 {
		num::feat((g.round.chips / g.blind.chips).min(1.0))
	} else {
		0.0
	};
	let defeated = num::id(
		g.blind_select
			.states
			.iter()
			.filter(|&&s| s == BlindStatus::Defeated)
			.count(),
	);
	let progress = num::id(BlindSlot::ALL.len()) * (g.run.ante - 1).max(0) + defeated;
	w_blind * num::feat(f64::from(progress)) + w_score * round
}

/// The reward. The true objective is `r_win` for winning the run (plus
/// `r_endless` per blind cleared after the win, for endless training, and
/// `-r_loss` for losing). Progress is rewarded through the shaping
/// `F = gamma * Phi(s') - Phi(s)` ([`potential`]). `Phi` is *not* zeroed at
/// terminal states: with `Phi(terminal) = 0` a lost game would hand back all
/// its progress, every loss would return the same, and a policy that never
/// wins would get no learning signal. So the episode return is the true
/// return plus `gamma^T * Phi(s_T)`, the discounted shaping potential of the
/// final state. With `terminal_phi = false` Phi *is* zeroed there (classic
/// shaping: exactly P(win)).
///
/// With [`RewardMode::Blinds`], there is no shaping potential: each blind
/// beaten pays 1 (skipped blinds are paid with the next beaten one), a win
/// pays `log10` of the final round's chips, and a loss pays the fraction of
/// the lost blind's chips scored.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Reward {
	pub(crate) mode: RewardMode,
	pub(crate) gamma: f32,
	pub(crate) r_win: f32,
	pub(crate) r_endless: f32,
	pub(crate) r_loss: f32,
	pub(crate) w_blind: f32,
	pub(crate) w_score: f32,
	pub(crate) terminal_phi: bool,
}

/// Which reward [`Reward`] pays.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RewardMode {
	/// The true objective plus potential shaping.
	Shaping,
	/// Blinds beaten, with no shaping.
	Blinds,
}

/// The run counters a step's reward compares against, taken before the
/// step.
#[derive(Clone, Copy)]
pub(crate) struct Before {
	blinds_cleared: u32,
	skips: f64,
	won: bool,
}

impl Before {
	pub(crate) fn of(g: &SimGame) -> Before {
		Before {
			blinds_cleared: g.run.blinds_cleared,
			skips: g.run.skips,
			won: g.run_won(),
		}
	}
}

impl Reward {
	pub(crate) fn potential(&self, g: &SimGame) -> f32 {
		match self.mode {
			RewardMode::Shaping => potential(g, self.w_blind, self.w_score),
			RewardMode::Blinds => 0.0,
		}
	}

	/// The unshaped reward of the step from `before` to `g`.
	/// `deferred_skips` holds the skipped blinds not yet paid
	/// ([`RewardMode::Blinds`]).
	pub(crate) fn step_reward(&self, before: Before, deferred_skips: &mut u32, g: &SimGame) -> f32 {
		match self.mode {
			RewardMode::Shaping => self.true_reward(before, g),
			RewardMode::Blinds => blinds_reward(before, deferred_skips, g),
		}
	}

	fn true_reward(&self, before: Before, g: &SimGame) -> f32 {
		let mut r = 0.0;
		if g.run_won() && !before.won {
			r += self.r_win;
		} else if before.won {
			r += self.r_endless
				* num::feat(f64::from(
					g.run.blinds_cleared.saturating_sub(before.blinds_cleared),
				));
		}
		if g.flow.phase == Phase::GameOver || g.is_stuck() {
			r -= self.r_loss;
		}
		r
	}
}

fn blinds_reward(before: Before, deferred_skips: &mut u32, g: &SimGame) -> f32 {
	let delta_cleared = g
		.run
		.blinds_cleared
		.checked_sub(before.blinds_cleared)
		.expect("the count of cleared blinds only grows");
	let delta_skips = num::whole(g.run.skips - before.skips)
		.and_then(|skips| u32::try_from(skips).ok())
		.expect("the count of skipped blinds is whole and only grows");
	let delta_beaten = delta_cleared
		.checked_sub(delta_skips)
		.expect("a skipped blind counts as cleared");
	let mut r = 0.0f32;
	if delta_skips > 0 {
		*deferred_skips += delta_skips;
	}
	if delta_beaten > 0 {
		r += num::feat(f64::from(delta_beaten + *deferred_skips));
		*deferred_skips = 0;
	}
	if g.run_won() && !before.won {
		r += num::feat(g.round.chips.max(1.0).log10());
	}
	if (g.flow.phase == Phase::GameOver || g.is_stuck()) && g.blind.chips > 0.0 {
		r += num::feat((g.round.chips / g.blind.chips).clamp(0.0, 1.0));
	}
	r
}
