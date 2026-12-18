//! The rewards of an episode, and what they count across its steps.

use super::bal_config::BalConfig;
use super::bal_step_info::BalStepInfo;
use super::deck_metrics::{DeckTarget, deck_metrics, deck_target_score};
use super::script::Step;
use crate::actions::Action;
use crate::data::Seal;
use crate::game::{Areas, Blind, Game, Round, Run, State};
use crate::num;

/// The money that an environment's steps earned and the pack skips that only
/// [`BalConfig::disable_softlocks`] allowed, added up over every episode: a
/// step reports the difference.
#[derive(Clone, Copy, Debug)]
pub(super) struct Tally {
	earned: f64,
	softlocks: i32,
}

/// What the rewards of an episode count across its steps.
#[derive(Clone, Copy, Debug)]
pub(super) struct Rewards {
	/// The chips of the round that won the run, once it goes on in Endless
	/// Mode.
	win_score: f64,
	/// The episode's best hand score so far (`reward_best_score`).
	best_score: f64,
	/// The episode started past the win (a start point), so a win it ends
	/// with pays no [`BalConfig::reward_win_bonus`].
	won_at_start: bool,
	/// The deck's lowest card entropy at a round start this episode (from its
	/// deck at reset), and the round it was last measured at.
	deck_ent_min: f64,
	/// The deck's highest alignment with [`BalConfig::deck_target`] at a round
	/// start this episode.
	deck_target_max: f64,
	deck_round: i32,
	skips_pending: i32,
	blue_seals: i32,
	tally: Tally,
}

impl Rewards {
	pub(super) fn new() -> Rewards {
		Rewards {
			win_score: 0.0,
			best_score: 0.0,
			won_at_start: false,
			deck_ent_min: 0.0,
			deck_target_max: 0.0,
			deck_round: -1,
			skips_pending: 0,
			blue_seals: 0,
			tally: Tally {
				earned: 0.0,
				softlocks: 0,
			},
		}
	}

	/// Starts the counts of an episode at `g`, before the environment takes
	/// the steps that need no decision.
	pub(super) fn start(&mut self, g: &Game) {
		self.win_score = 0.0;
		self.best_score = 0.0;
		self.won_at_start = g.run_won();
		self.blue_seals = count_blue_seals(&g.areas);
		self.skips_pending = 0;
	}

	/// Measures the deck the episode starts with, once the environment took
	/// the steps that need no decision.
	pub(super) fn start_deck(&mut self, cfg: &BalConfig, g: &Game) {
		self.deck_ent_min = deck_metrics(g).idol_entropy;
		self.deck_target_max = deck_target_score(g, cfg.deck_target);
		self.deck_round = if g.flow.state == State::SelectingHand {
			g.run.round
		} else {
			-1
		};
	}

	/// The card entropy of `g`'s deck now, and its lowest at a round start
	/// this episode.
	pub(super) fn deck_entropy(&self, g: &Game) -> (f64, f64) {
		(deck_metrics(g).idol_entropy, self.deck_ent_min)
	}

	/// The episode's best hand score so far, if `cfg` pays for beating it.
	pub(super) fn best_score(&self, cfg: &BalConfig) -> Option<f64> {
		cfg.reward_best_score.then_some(self.best_score)
	}

	/// What the steps have added up to so far.
	pub(super) fn tally(&self) -> Tally {
		self.tally
	}

	/// Applies `step`, which takes `act`, to `g`, and counts the blind it
	/// skipped, the pack skip only [`BalConfig::disable_softlocks`] allows
	/// and the money it earned. Spending does not count, and a sale counts
	/// only what the card's sell value had gained.
	pub(super) fn apply(&mut self, g: &mut Game, act: Action, step: Step<'_>) -> bool {
		let sold = match act {
			Action::SellJoker(i) => g.areas.jokers.get(usize::from(i)),
			Action::SellConsumable(i) => g.areas.consumables.get(usize::from(i)),
			_ => None,
		};
		let base_sale = sold.map_or(0.0, |c| (c.core.sell_cost - c.ability.extra_value).max(0.0));
		let before = g.run.earned;
		let ok = step.apply(g).is_ok();
		if ok && act == Action::SkipBlind {
			self.skips_pending += 1;
		}
		if ok && matches!(step, Step::ForcedSkip) {
			self.tally.softlocks += 1;
		}
		let gain = g.run.earned - before;
		self.tally.earned += gain - gain.min(base_sale);
		ok
	}

	/// Pays [`BalConfig::reward_best_score`] (times
	/// [`BalConfig::reward_best_score_scale`]) for the hand the step played,
	/// whose score `info` holds.
	pub(super) fn hand_scored(&mut self, cfg: &BalConfig, info: &mut BalStepInfo) {
		if cfg.reward_best_score {
			let sc = if info.hand_score.is_finite() {
				info.hand_score
			} else {
				1e308
			};
			if sc > self.best_score {
				let gain = sc.max(1.0).log10() - self.best_score.max(1.0).log10();
				info.reward += num::feat(gain * f64::from(cfg.reward_best_score_scale));
				self.best_score = sc;
			}
		}
	}

	/// Puts back the counts of `base` (taken earlier in the episode); the
	/// tally, which adds up across episodes, stays.
	pub(super) fn restore(&mut self, base: &Rewards) {
		let tally = self.tally;
		*self = *base;
		self.tally = tally;
	}

	/// Pays the win of a run that goes on in Endless Mode, which won with
	/// `chips` in its last round (see [`won`](Self::won)).
	pub(super) fn endless_started(
		&mut self, cfg: &BalConfig, chips: f64, share: Option<f32>, info: &mut BalStepInfo,
	) {
		self.win_score = chips;
		self.won(cfg, chips, share, info);
	}

	/// Pays the win of a run, with `chips` in its last round: [`win_reward`]
	/// and, unless the episode started past the win,
	/// [`BalConfig::reward_win_bonus`]; with a `share`, that share of them.
	pub(super) fn won(
		&self, cfg: &BalConfig, chips: f64, share: Option<f32>, info: &mut BalStepInfo,
	) {
		if let Some(share) = share {
			info.reward += share * self.win_payment(cfg, chips);
			return;
		}
		info.reward += win_reward(cfg, chips);
		if !self.won_at_start {
			pay_bonus(cfg.reward_win_bonus, info);
		}
	}

	/// What [`won`](Self::won) pays in full for a win with `chips` in the
	/// last round.
	pub(super) fn win_payment(&self, cfg: &BalConfig, chips: f64) -> f32 {
		let bonus = if self.won_at_start {
			0.0
		} else {
			cfg.reward_win_bonus
		};
		win_reward(cfg, chips) + bonus
	}

	/// Scores the end of an Endless Mode episode whose last round is `round`
	/// against `blind`: `beat` if it beat the boss of
	/// [`BalConfig::endless_ante`], which pays the win again and
	/// [`BalConfig::reward_endless_bonus`].
	pub(super) fn endless_over(
		&self, cfg: &BalConfig, round: &Round, blind: &Blind, beat: bool, info: &mut BalStepInfo,
	) {
		info.score = if beat { round.chips } else { self.win_score };
		if beat {
			info.reward += win_reward(cfg, round.chips);
			pay_bonus(cfg.reward_endless_bonus, info);
		} else if cfg.reward_lose_partial && blind.chips > 0.0 {
			info.reward += lose_partial(cfg, round, blind);
		}
	}

	/// Writes what the step since `before` earned to `info`, with the Blue
	/// Seals in `g`'s deck, and pays the Blue Seal, money and deck rewards
	/// (the money over the ante with [`BalConfig::money_per_ante`]).
	pub(super) fn end_step(
		&mut self, cfg: &BalConfig, g: &Game, before: Tally, info: &mut BalStepInfo,
	) {
		info.earned = num::feat(self.tally.earned - before.earned);
		info.softlocks_avoided = self.tally.softlocks - before.softlocks;
		let blue = count_blue_seals(&g.areas);
		if cfg.reward_blue_seal != 0.0 {
			info.reward += cfg.reward_blue_seal * num::feat(f64::from(blue - self.blue_seals));
		}
		self.blue_seals = blue;
		info.blue_seals = blue;
		if cfg.reward_money {
			let per_ante = if cfg.money_per_ante {
				num::feat(f64::from(g.run.ante.max(1)))
			} else {
				1.0
			};
			info.reward += info.earned / (cfg.money_per_reward * per_ante);
		}
		self.deckfix_round_start(cfg, g, info);
	}

	/// At a round start (the first hand drawn), writes the deck's metrics to
	/// `info` and pays [`BalConfig::reward_deckfix`] per bit its card entropy
	/// fell below the episode's lowest, which then moves down.
	fn deckfix_round_start(&mut self, cfg: &BalConfig, g: &Game, info: &mut BalStepInfo) {
		if info.terminated || g.flow.state != State::SelectingHand || g.run.round == self.deck_round
		{
			return;
		}
		self.deck_round = g.run.round;
		let m = deck_metrics(g);
		info.deck_metrics = Some(m);
		if m.idol_entropy < self.deck_ent_min - 1e-9 {
			let drop = num::feat(self.deck_ent_min - m.idol_entropy);
			info.deck_drop = drop;
			if cfg.reward_deckfix != 0.0 {
				info.reward += cfg.reward_deckfix * drop;
			}
			self.deck_ent_min = m.idol_entropy;
		}
		if cfg.deck_target != DeckTarget::None && cfg.reward_deck_target != 0.0 {
			let score = deck_target_score(g, cfg.deck_target);
			if score > self.deck_target_max + 1e-9 {
				let gain = num::feat(score - self.deck_target_max);
				info.reward += cfg.reward_deck_target * gain;
				self.deck_target_max = score;
			}
		}
	}

	pub(super) fn blind_beaten(
		&mut self, cfg: &BalConfig, run: &Run, endless: bool, info: &mut BalStepInfo,
	) {
		info.blinds += 1;
		let extra_skips = if cfg.reward_skip_deferred {
			self.skips_pending
		} else {
			0
		};
		let final_win = run.win_notified && !endless;
		let own = !final_win || cfg.reward_final_blind;
		let paid = cfg.reward_blind * num::feat(f64::from(i32::from(own) + extra_skips));
		self.skips_pending = 0;
		if !cfg.reward_money && !cfg.reward_best_score {
			info.reward += paid;
		}
	}
}

fn count_blue_seals(areas: &Areas) -> i32 {
	num::id(
		areas
			.playing_cards()
			.filter(|c| c.seal == Some(Seal::Blue))
			.count(),
	)
}

/// Adds the flat `bonus` to `info`'s reward; 0 leaves the reward's bits as
/// they are (a `-0.0` reward stays `-0.0`).
fn pay_bonus(bonus: f32, info: &mut BalStepInfo) {
	if bonus != 0.0 {
		info.reward += bonus;
	}
}

/// The reward for winning a run with `chips` in its last round.
fn win_reward(cfg: &BalConfig, chips: f64) -> f32 {
	if cfg.reward_best_score {
		return 0.0;
	}
	if cfg.reward_win_log {
		num::feat(chips.max(1.0).log10())
	} else {
		cfg.reward_win
	}
}

/// [`BalConfig::reward_lose_partial`] for a run lost with `round`'s chips
/// against `blind`.
pub(super) fn lose_partial(cfg: &BalConfig, round: &Round, blind: &Blind) -> f32 {
	if cfg.reward_best_score {
		return 0.0;
	}
	let f = num::feat((round.chips / blind.chips).clamp(0.0, 1.0));
	if cfg.reward_money {
		f * num::feat(blind.dollars) / cfg.money_per_reward
	} else {
		f * cfg.reward_blind
	}
}

/// Pays [`BalConfig::reward_chips`] for a play that took the round's chips
/// from `prev_chips` to `round`'s, against `blind`.
pub(super) fn pay_chips(
	cfg: &BalConfig, round: &Round, blind: &Blind, prev_chips: f64, info: &mut BalStepInfo,
) {
	if cfg.reward_chips != 0.0 && blind.chips > 0.0 {
		info.reward +=
			cfg.reward_chips * num::feat((round.chips - prev_chips) / blind.chips.max(1.0));
	}
}
