//! The rewards of an episode, and what they count across its steps.

use super::bal_config::BalConfig;
use super::bal_step_info::BalStepInfo;
use super::deck_metrics::{
	DeckTarget, big_hand_score_with_vanilla, big_hand_vanilla, deck_metrics, deck_target_score,
	deck_target_vanilla,
};
use super::script::Step;
use crate::actions::Action;
use crate::data::Seal;
use crate::game::{Areas, Blind, Game, Round, Run, State};
use crate::num;
use crate::run::HandAttrib;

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
	/// The episode pays [`BalConfig::reward_deck_beta`]'s shaping: it is on
	/// and the episode did not start past the win.
	deck_shaping: bool,
	/// The target's score on a fresh deck of the episode's kind
	/// ([`deck_target_vanilla`]), where `Φ̂` counts from.
	deck_vanilla: f64,
	/// Cached fresh-deck branch baselines `[flush_count, four_kind_dig, straight]`
	/// for [`DeckTarget::BigHand`], computed once at episode start.
	big_hand_van: [f64; 3],
	/// `Φ̂` at the last round start (from the starting deck), and `Φ̂_0`.
	deck_phi: f64,
	deck_phi0: f64,
	deck_round: i32,
	/// Round of `round_total_chips` / `round_target_chips` for [`BalConfig::win_hand_target`].
	hand_round: i32,
	round_total_chips: f64,
	round_target_chips: f64,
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
			deck_shaping: false,
			deck_vanilla: 0.0,
			big_hand_van: [0.0; 3],
			deck_phi: 0.0,
			deck_phi0: 0.0,
			deck_round: -1,
			hand_round: -1,
			round_total_chips: 0.0,
			round_target_chips: 0.0,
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
		self.hand_round = -1;
		self.round_total_chips = 0.0;
		self.round_target_chips = 0.0;
		self.blue_seals = count_blue_seals(&g.areas);
		self.skips_pending = 0;
	}

	/// Measures the deck the episode starts with, once the environment took
	/// the steps that need no decision.
	pub(super) fn start_deck(&mut self, cfg: &BalConfig, g: &Game) {
		self.deck_ent_min = deck_metrics(g).idol_entropy;
		self.deck_shaping = cfg.deck_shaping() && !self.won_at_start;
		self.big_hand_van = if cfg.deck_target == DeckTarget::BigHand
			&& (cfg.reward_deck_target != 0.0 || self.deck_shaping)
		{
			big_hand_vanilla(g)
		} else {
			[0.0; 3]
		};
		self.deck_target_max = if cfg.deck_target != DeckTarget::None && cfg.reward_deck_target != 0.0
		{
			self.target_score(cfg, g)
		} else {
			0.0
		};
		self.deck_phi = if self.deck_shaping {
			self.deck_vanilla = deck_target_vanilla(g, cfg.deck_target);
			self.phi_hat(cfg, g)
		} else {
			0.0
		};
		self.deck_phi0 = self.deck_phi;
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
	/// whose score `info` holds, and tracks the round's chip share for
	/// [`BalConfig::win_hand_target`].
	pub(super) fn hand_scored(
		&mut self, cfg: &BalConfig, round: i32, attrib: HandAttrib, info: &mut BalStepInfo,
	) {
		let sc = if info.hand_score.is_finite() {
			info.hand_score.max(0.0)
		} else {
			1e308
		};
		if self.hand_round != round {
			self.hand_round = round;
			self.round_total_chips = 0.0;
			self.round_target_chips = 0.0;
		}
		self.round_total_chips += sc;
		if let Some(hand) = info.hand_played {
			self.round_target_chips += sc * cfg.win_hand_target.score_share(hand, attrib);
		}
		if cfg.reward_best_score && sc > self.best_score {
			let gain = sc.max(1.0).log10() - self.best_score.max(1.0).log10();
			info.reward += num::feat(gain * f64::from(cfg.reward_best_score_scale));
			self.best_score = sc;
		}
	}

	/// Whether the current round has strictly more than half of its scored
	/// hand points from [`BalConfig::win_hand_target`] (and the episode did
	/// not start past the win).
	pub(super) fn win_hand_hit(&self, cfg: &BalConfig) -> bool {
		!self.won_at_start
			&& cfg.win_hand_target != super::bal_config::WinHandTarget::None
			&& self.round_total_chips > 0.0
			&& self.round_target_chips > 0.5 * self.round_total_chips
	}

	/// The [`BalConfig::reward_win_hand`] bonus earned by the current round,
	/// or `0.0`.
	pub(super) fn win_hand_pay(&self, cfg: &BalConfig) -> f32 {
		if cfg.reward_win_hand > 0.0 && self.win_hand_hit(cfg) {
			cfg.reward_win_hand
		} else {
			0.0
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
		info.win_hand_hit = self.win_hand_hit(cfg);
		let hand_pay = share.unwrap_or(1.0) * self.win_hand_pay(cfg);
		if hand_pay != 0.0 {
			info.win_hand_bonus = hand_pay;
			info.reward += hand_pay;
		}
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
	/// (the money over the ante with [`BalConfig::money_per_ante`]), and
	/// the deck shaping's correction on the last step of an episode that did
	/// not win the run (see [`BalConfig::reward_deck_beta`]).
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
		if self.deck_shaping && (info.terminated || info.truncated) && !g.run_won() {
			pay_deck_shaping(cfg, -self.deck_phi, info);
		}
		info.deck_phi = num::feat(self.deck_phi);
		info.deck_phi0 = num::feat(self.deck_phi0);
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
			let score = self.target_score(cfg, g);
			if score > self.deck_target_max + 1e-9 {
				let gain = num::feat(score - self.deck_target_max);
				info.reward += cfg.reward_deck_target * gain;
				self.deck_target_max = score;
			}
		}
		if self.deck_shaping && !g.run_won() {
			let phi = self.phi_hat(cfg, g);
			pay_deck_shaping(cfg, phi - self.deck_phi, info);
			self.deck_phi = phi;
		}
	}

	fn target_score(&self, cfg: &BalConfig, g: &Game) -> f64 {
		if cfg.deck_target == DeckTarget::BigHand {
			big_hand_score_with_vanilla(g, self.big_hand_van)
		} else {
			deck_target_score(g, cfg.deck_target)
		}
	}

	/// The normalised deck potential `Φ̂` of `g` from the score `self.deck_vanilla`
	/// of a fresh deck of its kind (see [`BalConfig::reward_deck_beta`]); 0 when
	/// that deck already reaches [`BalConfig::deck_phi_good`].
	fn phi_hat(&self, cfg: &BalConfig, g: &Game) -> f64 {
		if cfg.deck_phi_good <= self.deck_vanilla {
			return 0.0;
		}
		let score = self.target_score(cfg, g);
		((score - self.deck_vanilla) / (cfg.deck_phi_good - self.deck_vanilla)).clamp(0.0, 1.0)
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

/// Pays `β · change` of [`BalConfig::reward_deck_beta`]'s shaping into
/// `info`'s reward and its [`deck_shaping`](BalStepInfo::deck_shaping).
fn pay_deck_shaping(cfg: &BalConfig, change: f64, info: &mut BalStepInfo) {
	let pay = num::feat(f64::from(cfg.reward_deck_beta) * change);
	info.deck_shaping += pay;
	info.reward += pay;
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

#[cfg(test)]
mod tests {
	use super::*;
	use crate::data::{Back, Rank};
	use crate::run::Stake;

	const BETA: f32 = 0.15;
	/// The low-card share of a fresh deck: 24 of 52.
	const VANILLA: f64 = 24.0 / 52.0;
	const GOOD: f64 = 0.8;

	fn cfg() -> BalConfig {
		BalConfig {
			deck_target: DeckTarget::LowCards,
			reward_deck_beta: BETA,
			deck_phi_good: GOOD,
			..BalConfig::default()
		}
	}

	/// `Φ̂` of `g` for [`cfg`], counted here from the deck.
	fn expected_phi(g: &Game) -> f64 {
		let low = [
			Rank::Ace,
			Rank::Two,
			Rank::Three,
			Rank::Four,
			Rank::Five,
			Rank::Eight,
		];
		let n = g.areas.playing_card_count();
		let k = g
			.areas
			.playing_cards()
			.filter(|c| low.contains(&c.rank))
			.count();
		let score = num::float(k) / num::float(n);
		((score - VANILLA) / (GOOD - VANILLA)).clamp(0.0, 1.0)
	}

	/// An episode on a Gold run that starts without its Queens and whose
	/// deck goes through `edits`, one per round start, then ends as `end`
	/// says; returns each step's shaping and the episode's `Φ̂_0`.
	fn episode(edits: &[fn(&mut Game)], end: End) -> (Vec<f64>, f64, Vec<f64>) {
		let cfg = cfg();
		let mut g = Game::new_run("PBRS", Back::Yellow, Stake::Gold);
		g.areas.deck.retain(|c| c.rank != Rank::Queen);
		let mut rw = Rewards::new();
		rw.start(&g);
		rw.start_deck(&cfg, &g);
		let phi0 = rw.deck_phi;
		let mut paid = Vec::new();
		let mut round_phi = Vec::new();
		let mut step = |g: &mut Game, rw: &mut Rewards, terminated: bool, truncated: bool| {
			let mut info = BalStepInfo {
				terminated,
				truncated,
				..BalStepInfo::default()
			};
			let before = rw.tally();
			rw.end_step(&cfg, g, before, &mut info);
			assert_eq!(info.reward.to_bits(), info.deck_shaping.to_bits());
			paid.push(f64::from(info.deck_shaping));
		};
		for (round, edit) in (1..).zip(edits) {
			edit(&mut g);
			g.flow.state = State::SelectingHand;
			g.run.round = round;
			round_phi.push(expected_phi(&g));
			step(&mut g, &mut rw, false, false);
			// A step inside the round pays nothing.
			step(&mut g, &mut rw, false, false);
		}
		match end {
			End::Loss => step(&mut g, &mut rw, true, false),
			End::Truncation => step(&mut g, &mut rw, false, true),
			End::Win => {
				g.run.win_notified = true;
				// The won run's next round start (Endless Mode) pays nothing.
				g.areas.deck.retain(|c| c.rank != Rank::Ace);
				g.run.round += 1;
				step(&mut g, &mut rw, false, false);
				step(&mut g, &mut rw, true, false);
			}
		}
		(paid, phi0, round_phi)
	}

	#[derive(Clone, Copy)]
	enum End {
		Loss,
		Truncation,
		Win,
	}

	fn drop_faces(g: &mut Game) {
		g.areas.deck.retain(|c| !c.rank.is_face());
	}

	fn add_kings(g: &mut Game) {
		let kings: Vec<_> = g
			.areas
			.deck
			.iter()
			.filter(|c| c.rank == Rank::Two)
			.copied()
			.collect();
		for mut c in kings {
			c.rank = Rank::King;
			g.areas.deck.push(c);
		}
	}

	fn keep_low(g: &mut Game) {
		let low = [
			Rank::Ace,
			Rank::Two,
			Rank::Three,
			Rank::Four,
			Rank::Five,
			Rank::Eight,
		];
		g.areas.deck.retain(|c| low.contains(&c.rank));
	}

	const EDITS: [fn(&mut Game); 3] = [drop_faces, add_kings, keep_low];
	const TOL: f64 = 1e-6;

	#[test]
	fn each_round_start_pays_beta_times_the_change_in_phi() {
		let (paid, phi0, round_phi) = episode(&EDITS, End::Loss);
		let beta = f64::from(BETA);
		let hat = |share: f64| (share - VANILLA) / (GOOD - VANILLA);
		// 24/48 without the Queens, against a fresh deck's 24/52.
		assert!((phi0 - hat(0.5)).abs() < 1e-12, "Φ̂_0 = {phi0}");
		assert!((phi0 - 0.113_636).abs() < 1e-5, "Φ̂_0 = {phi0}");
		// 24/40, then 24/44 (four Kings added), then all low.
		assert!((round_phi[0] - hat(0.6)).abs() < 1e-12);
		assert!((round_phi[1] - hat(24.0 / 44.0)).abs() < 1e-12);
		assert_eq!(round_phi[2], 1.0);
		let mut prev = phi0;
		for (i, &phi) in round_phi.iter().enumerate() {
			assert!(
				(paid[2 * i] - beta * (phi - prev)).abs() < TOL,
				"round {i}: {}",
				paid[2 * i]
			);
			assert_eq!(paid[2 * i + 1], 0.0);
			prev = phi;
		}
		assert!(paid[1] == 0.0 && paid[2] < 0.0, "a drop is paid too");
	}

	#[test]
	fn a_loss_or_truncation_nets_minus_beta_phi0() {
		for end in [End::Loss, End::Truncation] {
			let (paid, phi0, round_phi) = episode(&EDITS, end);
			let last = *paid.last().unwrap();
			assert!((last + f64::from(BETA) * round_phi[2]).abs() < TOL);
			let total: f64 = paid.iter().sum();
			assert!((total + f64::from(BETA) * phi0).abs() < TOL, "{total}");
		}
		// A loss with no round start nets the same.
		let (paid, phi0, _) = episode(&[], End::Loss);
		assert!((paid.iter().sum::<f64>() + f64::from(BETA) * phi0).abs() < TOL);
	}

	#[test]
	fn a_win_keeps_beta_times_the_final_gain() {
		let (paid, phi0, round_phi) = episode(&EDITS, End::Win);
		let total: f64 = paid.iter().sum();
		assert!(
			(total - f64::from(BETA) * (round_phi[2] - phi0)).abs() < TOL,
			"{total}"
		);
		assert!(paid[paid.len() - 2..].iter().all(|&p| p == 0.0));
	}

	#[test]
	fn the_shaping_is_off_at_beta_zero_and_past_the_win() {
		let off = BalConfig {
			reward_deck_beta: 0.0,
			..cfg()
		};
		let mut g = Game::new_run("PBRS", Back::Yellow, Stake::Gold);
		let mut rw = Rewards::new();
		rw.start(&g);
		rw.start_deck(&off, &g);
		keep_low(&mut g);
		g.flow.state = State::SelectingHand;
		g.run.round = 1;
		let mut info = BalStepInfo::default();
		rw.end_step(&off, &g, rw.tally(), &mut info);
		assert_eq!(
			(info.reward, info.deck_shaping, info.deck_phi),
			(0.0, 0.0, 0.0)
		);

		g.run.win_notified = true;
		rw.start(&g);
		rw.start_deck(&cfg(), &g);
		g.run.round = 2;
		let mut info = BalStepInfo {
			terminated: true,
			..BalStepInfo::default()
		};
		g.run.win_notified = false;
		rw.end_step(&cfg(), &g, rw.tally(), &mut info);
		assert_eq!(
			info.deck_shaping, 0.0,
			"an episode that starts won pays nothing"
		);
	}

	#[test]
	fn win_hand_bonus_requires_strict_majority_of_winning_round_points() {
		use super::super::bal_config::WinHandTarget;
		use crate::data::HandType;

		let cfg = BalConfig {
			win_hand_target: WinHandTarget::FourKind,
			reward_win_hand: 0.05,
			reward_best_score: true,
			..BalConfig::default()
		};
		let g = Game::new_run("WINHAND", Back::Yellow, Stake::Gold);
		let mut rw = Rewards::new();
		rw.start(&g);

		// Round 1: big 4oaK (should be cleared when Round 2 starts).
		let mut i1 = BalStepInfo {
			hand_played: Some(HandType::FourOfAKind),
			hand_score: 1000.0,
			..BalStepInfo::default()
		};
		rw.hand_scored(&cfg, 1, HandAttrib::default(), &mut i1);

		// Round 2: 600 Pair + 400 Five of a Kind -> 40% target (no bonus).
		let mut i2 = BalStepInfo {
			hand_played: Some(HandType::Pair),
			hand_score: 600.0,
			..BalStepInfo::default()
		};
		rw.hand_scored(&cfg, 2, HandAttrib::default(), &mut i2);
		let mut i3 = BalStepInfo {
			hand_played: Some(HandType::FiveOfAKind),
			hand_score: 400.0,
			..BalStepInfo::default()
		};
		rw.hand_scored(&cfg, 2, HandAttrib::default(), &mut i3);
		let mut win_no = BalStepInfo::default();
		rw.won(&cfg, 1000.0, None, &mut win_no);
		assert!(!win_no.win_hand_hit && win_no.win_hand_bonus == 0.0);

		// Add a 300 Flush Five -> 700 / 1300 > 50% (pays bonus).
		let mut i4 = BalStepInfo {
			hand_played: Some(HandType::FlushFive),
			hand_score: 300.0,
			..BalStepInfo::default()
		};
		rw.hand_scored(&cfg, 2, HandAttrib::default(), &mut i4);
		let mut win_yes = BalStepInfo::default();
		rw.won(&cfg, 1300.0, None, &mut win_yes);
		assert!(win_yes.win_hand_hit);
		assert!((win_yes.win_hand_bonus - 0.05).abs() < 1e-6);
		assert!((win_yes.reward - 0.05).abs() < 1e-6);
	}
}
