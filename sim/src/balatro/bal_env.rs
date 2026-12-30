//! The environment: a game, and the episode and the rewards around it.

use std::mem;
use std::sync::Arc;

use super::action_ids::{
	ACT_CASH_OUT, ACT_PLAY, ACT_REORDER_JOKERS, ACT_REROLL_BOSS, ACT_SELECT_BLIND, ACT_SKIP_BLIND,
	MAX_PICKS, N_ACTIONS, N_SEL_VERBS, SEL_VERB_DISCARD, SEL_VERB_PICK, SEL_VERB_USE_CONS,
	SPEC_WIDTH, decode_non_select_action, hand_verb_target, sel_verb_index, simple_action,
	trigger_joker_slot, verb_card,
};
use super::activation::{Activation, ActivationCounts};
use super::bal_config::{BalConfig, ConfigError, ExpertSchedule};
use super::bal_step_info::BalStepInfo;
use super::gauntlet::{self, FIGHT_F, FIGHTS, Gauntlet};
use super::hand_eval::{CoreCtx, HS_CTX, MAX_HAND, Picks, core_ctx};
#[cfg(test)]
use super::joker_filter::PickSet;
use super::joker_filter::{self, Ctx, FilterEval};
use super::legal::{Legal, SelSpec};
use super::obs::{
	COL_IN_FILTER, COL_TRIGGERABLE, DeckRows, Hidden, MAX_JOKERS, OBS_SIZE, joker_row_offset,
	write_boss_obs, write_deck_rank_obs, write_hand_ctx, write_obs, write_obs_selection,
	write_rule_obs,
};
use super::order_mask::order_may_matter;
use super::privileged::write_privileged;
use super::rewards::{Rewards, Tally, lose_partial, pay_chips};
use super::script::{Header, Recorder, StartPoint, Step, skip_refused};
use super::target::{
	Target, draw, draw_eternal, is_legendary, put_pack_joker, put_pack_soul, target_feature,
};
use crate::actions::Action;
use crate::card::{AnyCard, CardLike, CardMask, Kind, PlayingCard};
use crate::data::{Back, Center, Joker, Tarot};
use crate::game::{
	FinalBoss, Game, NotAtFinalBossSelect, Phase, State, Watch, at_final_boss_select,
	final_boss_ahead, set_final_boss,
};
use crate::rng::PseudoRandom;
use crate::{SEED_CHARS, Stake, num};

/// Whether `REROLL_BOSS` is masked whatever the game allows: the boss is
/// hidden ([`BalConfig::hide_final_boss`]) or `boss_locked` (a set boss).
fn boss_reroll_blocked(cfg: &BalConfig, g: &Game, boss_locked: bool) -> bool {
	boss_locked || (cfg.hide_final_boss && final_boss_ahead(g))
}

fn seed_from_index(i: u64) -> String {
	let mut x = i
		.wrapping_mul(0x9e37_79b9_7f4a_7c15)
		.wrapping_add(0x632b_e59b_d9b4_e019);
	let mut s = String::with_capacity(8);
	for _ in 0..8 {
		x ^= x >> 29;
		x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
		s.push(char::from(SEED_CHARS[num::pick(x >> 32, SEED_CHARS.len())]));
	}
	s
}

/// One environment: a game, and the rewards and the episode around it.
#[derive(Debug)]
pub struct BalEnv {
	cfg: BalConfig,
	g: Game,
	steps: i32,
	endless: bool,
	/// The jokers were reordered since the last other action: one reorder
	/// per decision.
	jokers_reordered: bool,
	start: Option<Start>,
	episode_start: Option<i32>,
	core_cache: Option<CoreCtx>,
	/// The legal actions of the game as it is (all 0 once the episode is
	/// over).
	legal: [u8; N_ACTIONS],
	/// [`Legal::live_mask`] of the game as it is, where
	/// [`auto_advance`](Self::auto_advance) left it; `None` once the game may
	/// have changed since.
	live: Option<[u8; N_ACTIONS]>,
	deck_rows: DeckRows,
	/// Scratch generator for [`write_privileged`](Self::write_privileged).
	peek_rng: PseudoRandom,
	rewards: Rewards,
	recorder: Recorder,
	/// The episode's target joker (see the `target` module).
	target: Target,
	/// The target's rewards (its sale, its triggers) not yet added to a
	/// step's reward.
	target_reward: f32,
	/// The joker activation metrics (see the `activation` module).
	activation: Activation,
	/// The joker-trigger filter: the joker slots the next action must
	/// trigger (see the `joker_filter` module).
	filter: u32,
	/// What the filter search found for the decision.
	jf: FilterEval,
	/// The episode has reached the winning ante's boss blind select (with
	/// [`BalConfig::boss_forks`]), or plays a set boss.
	final_boss_reached: bool,
	/// The game as the episode first reached the winning ante's boss blind
	/// select (with [`BalConfig::boss_forks`]), until
	/// [`drop_boss_fork`](BalEnv::drop_boss_fork).
	boss_fork: Option<Box<Game>>,
	/// The episode plays a set boss
	/// ([`start_boss_fork`](BalEnv::start_boss_fork)): `REROLL_BOSS` is
	/// masked.
	boss_locked: bool,
	/// The winning ante's boss the episode played, as its blind was set
	/// (with [`BalConfig::boss_forks`]).
	final_boss_faced: Option<FinalBoss>,
	/// The episode's boss gauntlet ([`BalConfig::boss_gauntlet`]), once it
	/// reached the winning ante's boss blind select.
	gauntlet: Option<Box<Gauntlet>>,
	/// The hash of the episode's seed that orders its gauntlet's fights.
	gauntlet_hash: u64,
	/// The episode is a new run with the shop tilt on (the step info's
	/// `shop_tilt`).
	shop_tilt: bool,
}

/// How an episode starts.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Origin {
	/// A new run.
	NewRun,
	/// A copy of the start point's game (see [`BalEnv::set_start`]).
	StartPoint,
	/// A copy of a game at the winning ante's boss blind select with its
	/// boss set (see [`BalEnv::start_boss_fork`]).
	BossFork,
}

/// Where resets start, see [`BalEnv::set_start`].
#[derive(Debug)]
struct Start {
	point: Arc<StartPoint>,
	reseed: bool,
}

/// A selection: its verb, and its cards in pick order after the forced ones.
#[derive(Clone, Copy)]
struct Selection<'a> {
	verb: usize,
	order: &'a [usize],
}

/// A step's action, as [`BalEnv::step_select`] checked it.
#[derive(Clone, Copy)]
enum Move<'a> {
	/// The action or its cards are not allowed.
	Illegal,
	/// An action that takes no cards.
	Plain(usize),
	/// [`ACT_REORDER_JOKERS`] with the jokers to move to the front.
	ReorderJokers(&'a [usize]),
	/// A selection verb with its cards.
	Select {
		action: usize,
		selection: Selection<'a>,
	},
	/// [`ACT_TRIGGER_JOKER`] for joker slot `.0`.
	Filter(usize),
}

impl BalEnv {
	/// An environment with the options `cfg`. Its game is a placeholder
	/// until the first [`reset`](Self::reset).
	///
	/// # Errors
	///
	/// Returns the first option, in [`ConfigError`]'s order, that would
	/// break the episode or its rewards.
	pub fn try_new(cfg: BalConfig) -> Result<BalEnv, ConfigError> {
		cfg.check()?;
		let mut g = Game::new_run("11111111", cfg.back, cfg.stake);
		g.set_tracing(false);
		g.setup.endless = cfg.endless();
		let recorder = Recorder::new(cfg.record);
		let mut env = BalEnv {
			cfg,
			g,
			steps: 0,
			endless: false,
			jokers_reordered: false,
			start: None,
			episode_start: None,
			core_cache: None,
			legal: [0; N_ACTIONS],
			live: None,
			deck_rows: DeckRows::default(),
			peek_rng: PseudoRandom::new_untraced("11111111"),
			rewards: Rewards::new(),
			recorder,
			target: Target::default(),
			target_reward: 0.0,
			activation: Activation::default(),
			filter: 0,
			jf: FilterEval::default(),
			final_boss_reached: false,
			boss_fork: None,
			boss_locked: false,
			final_boss_faced: None,
			gauntlet: None,
			gauntlet_hash: 0,
			shop_tilt: false,
		};
		env.refresh_core();
		env.legal = env.legality().mask();
		env.apply_filters();
		Ok(env)
	}

	/// [`reset`](Self::reset) with the seed that `RLBalatro` derives from
	/// `seed_index`: eight seed characters.
	pub fn reset_index(&mut self, seed_index: u64) {
		self.reset(&seed_from_index(seed_index));
	}

	/// Starts an episode: a new run of the configured deck and stake with
	/// the seed `seed` (a run of [`BalConfig::challenge`] on its deck for a
	/// share [`BalConfig::challenge_frac`] of the seeds), or a copy of the start point's game (see
	/// [`set_start`](Self::set_start)). The environment then takes the steps
	/// that need no decision.
	///
	/// # Panics
	///
	/// Panics if the game takes `seed` and it is longer than
	/// [`MAX_SEED_LEN`](crate::MAX_SEED_LEN) bytes.
	pub fn reset(&mut self, seed: &str) {
		let origin = if let Some(start) = &self.start {
			self.g.clone_from(&start.point.game);
			if start.reseed {
				self.g.rng.reseed(seed);
			}
			self.episode_start = start.point.id;
			Origin::StartPoint
		} else {
			self.g = match self.cfg.challenge_for(seed) {
				Some(c) => Game::new_challenge_run(seed, c, self.cfg.stake),
				None => Game::new_run(seed, self.cfg.back, self.cfg.stake),
			};
			self.episode_start = None;
			Origin::NewRun
		};
		self.begin_episode(seed, origin);
	}

	/// Starts an episode on a copy of `game`, which waits at the winning
	/// ante's boss blind select (a [`boss_fork`](Self::boss_fork)), with
	/// `boss` as its boss. The boss cannot be rerolled (`REROLL_BOSS` stays
	/// masked), and the episode ends when the boss's blind does: beaten, it
	/// wins the run (with [`BalConfig::endless_ante`] at most 8), lost, it
	/// loses it. The episode starts as from a start point that is not
	/// reseeded (no target joker, no activation counts, an empty script),
	/// and keeps no boss fork of its own.
	///
	/// # Errors
	///
	/// Returns [`NotAtFinalBossSelect`], and changes nothing, if `game` does
	/// not wait at the winning ante's boss blind select.
	pub fn start_boss_fork(
		&mut self, game: &Game, boss: FinalBoss,
	) -> Result<(), NotAtFinalBossSelect> {
		if !at_final_boss_select(game) {
			return Err(NotAtFinalBossSelect);
		}
		self.g.clone_from(game);
		set_final_boss(&mut self.g, boss)?;
		self.episode_start = None;
		self.begin_episode("", Origin::BossFork);
		// (Not left to the first step: it may lift a stacked Leaf or end the
		// round.)
		self.final_boss_faced = Some(boss);
		Ok(())
	}

	/// The game as the episode first reached the winning ante's boss blind
	/// select, before any action there (with [`BalConfig::boss_forks`]; it
	/// is kept across resets until [`drop_boss_fork`](Self::drop_boss_fork),
	/// or until a later episode reaches that select and replaces it).
	#[must_use]
	pub fn boss_fork(&self) -> Option<&Game> {
		self.boss_fork.as_deref()
	}

	/// Drops the [`boss_fork`](Self::boss_fork).
	pub fn drop_boss_fork(&mut self) {
		self.boss_fork = None;
	}

	/// The first time the episode is at the winning ante's boss blind
	/// select: keeps a [`boss_fork`](Self::boss_fork) (with
	/// [`BalConfig::boss_forks`]).
	fn note_final_boss_select(&mut self) {
		if self.final_boss_reached || !self.cfg.boss_forks || !at_final_boss_select(&self.g) {
			return;
		}
		self.final_boss_reached = true;
		match &mut self.boss_fork {
			Some(fork) => fork.as_mut().clone_from(&self.g),
			None => self.boss_fork = Some(Box::new(self.g.clone())),
		}
	}

	/// Starts the gauntlet when the winning ante's boss blind is selected:
	/// keeps the base (after any rerolls) and sets the first fight's boss. A
	/// game whose boss there is not a showdown boss (an edited one) plays none.
	fn start_gauntlet(&mut self) {
		let Some(natural) = FinalBoss::of(self.g.blind_select.boss) else {
			return;
		};
		let order = gauntlet::fight_order(natural, self.gauntlet_hash);
		self.gauntlet = Some(Box::new(Gauntlet {
			base: self.g.clone(),
			rewards: self.rewards,
			target: self.target,
			order,
			fight: 0,
			score: 0.0,
			trial_steps: 0,
			trial_pay: 0.0,
		}));
		self.boss_locked = true;
		self.set_fight_boss(order[0]);
	}

	/// Sets `boss` as the boss of the game, which waits at the winning ante's
	/// boss blind select, and records it.
	fn set_fight_boss(&mut self, boss: FinalBoss) {
		self.live = None;
		set_final_boss(&mut self.g, boss)
			.expect("a gauntlet fight starts at the boss blind select");
		self.recorder.push(Step::Fight(boss));
		self.refresh_core();
	}

	/// The share of the run's win that the step winning it pays: with a
	/// gauntlet in its last fight, that fight's weight over the total.
	fn win_share(&self) -> Option<f32> {
		let gt = self.gauntlet.as_deref().filter(|gt| gt.in_last())?;
		let boss = gt.boss().expect("the last fight is in play");
		Some(gauntlet::weight(&self.cfg, boss) / gauntlet::total_weight(&self.cfg))
	}

	/// Advances the gauntlet to the next fight from its base and enters it.
	fn enter_next_fight(&mut self, info: &mut BalStepInfo) {
		let (next, natural_next) = {
			let gt = self.gauntlet.as_deref_mut().expect("a gauntlet in play");
			gt.fight += 1;
			let next = gt.boss().expect("a trial fight is followed by another");
			self.g.clone_from(&gt.base);
			self.rewards.restore(&gt.rewards);
			self.target = gt.target;
			(next, gt.in_last())
		};
		self.target_reward = 0.0;
		self.jokers_reordered = false;
		self.filter = 0;
		if natural_next {
			// (The episode's own boss: what it played is recorded from here.)
			self.final_boss_faced = None;
		}
		self.set_fight_boss(next);
		self.auto_advance(info);
		self.show_forced_cards();
	}

	/// Ends the gauntlet's trial fight in play if its blind is over (won, or
	/// lost: the game over or stuck), paying its share of the win if won
	/// (into the gauntlet's `trial_pay` and `info.win01`), and starts the
	/// next fight from the base. If entering a subsequent trial fight loses
	/// immediately (e.g. an empty deck), advances past it to the next fight.
	fn end_trial_fight(&mut self, info: &mut BalStepInfo) {
		if !self.gauntlet.as_deref().is_some_and(Gauntlet::in_trial) {
			return;
		}
		let won = self.g.run_won() && self.g.flow.state == State::RoundEval;
		let lost = !won && {
			let rules = self.legality();
			rules.is_env_terminal() || rules.dead_end(&rules.live_mask())
		};
		if !(won || lost) {
			return;
		}
		let total = gauntlet::total_weight(&self.cfg);
		let full_pay = self.rewards.win_payment(&self.cfg, self.g.round.chips);
		let full_hand_hit = self.rewards.win_hand_hit(&self.cfg);
		let full_hand_pay = self.rewards.win_hand_pay(&self.cfg);
		let gt = self.gauntlet.as_deref_mut().expect("checked above");
		let boss = gt.boss().expect("a trial fight is in play");
		info.fight_end = true;
		info.fight_boss = Some(boss);
		info.fight_won = won;
		if won {
			let w = gauntlet::weight(&self.cfg, boss);
			gt.score += w;
			let share = w / total;
			info.win01 = share;
			info.win_hand_hit = full_hand_hit;
			info.win_hand_bonus = share * full_hand_pay;
			gt.trial_pay = share * (full_pay + full_hand_pay);
		}
		self.enter_next_fight(info);
		while self.gauntlet.as_deref().is_some_and(Gauntlet::in_trial) {
			let rules = self.legality();
			if !(rules.is_env_terminal() || rules.dead_end(&rules.live_mask())) {
				break;
			}
			self.enter_next_fight(info);
		}
	}

	/// Writes the gauntlet's end to the step that ends its last fight (won:
	/// the step that wins the run; lost: the terminal step).
	fn end_last_fight(&mut self, info: &mut BalStepInfo) {
		let Some(gt) = self.gauntlet.as_deref_mut().filter(|gt| gt.in_last()) else {
			return;
		};
		if !(info.won_now || info.terminated) {
			return;
		}
		let boss = gt.boss().expect("the last fight is in play");
		if info.won_now {
			gt.score += gauntlet::weight(&self.cfg, boss);
		}
		info.fight_boss = Some(boss);
		info.fight_won = info.won_now;
		info.gauntlet_score = gt.score;
		info.gauntlet_steps = gt.trial_steps;
		gt.fight = FIGHTS;
		// (Past the gauntlet, Endless Mode's bosses can be rerolled again.)
		self.boss_locked = false;
	}

	/// Writes the boss-fight features of the observation to `out`
	/// ([`FIGHT_F`] columns): in a round against the winning ante's boss, that
	/// boss one-hot over [`FinalBoss::ALL`] (a gauntlet's fight boss, a set
	/// boss, or the blind's own) and the gauntlet's fights left after it over
	/// 5; all 0 elsewhere.
	///
	/// # Panics
	///
	/// Panics if `out` is not [`FIGHT_F`] long.
	pub fn write_fight_obs(&self, out: &mut [f32]) {
		assert_eq!(out.len(), FIGHT_F, "the fight features' width");
		out.fill(0.0);
		let g = &self.g;
		if g.flow.state != State::SelectingHand
			|| g.run.ante != g.setup.win_ante
			|| !g.blind.is_boss()
		{
			return;
		}
		let (boss, left) = match self.gauntlet.as_deref() {
			Some(gt) if gt.fight < FIGHTS => (gt.boss(), gt.left()),
			_ => (
				self.final_boss_faced
					.or_else(|| FinalBoss::of_blind(&g.blind)),
				0,
			),
		};
		if let Some(b) = boss {
			let k = FinalBoss::ALL
				.iter()
				.position(|&x| x == b)
				.expect("every final boss is in ALL");
			out[k] = 1.0;
		}
		let left = u8::try_from(left).expect("at most five fights left");
		out[FIGHT_F - 1] = f32::from(left) / 5.0;
	}

	/// Writes the 28-boss cycle-status features of the observation to `out`
	/// ([`BOSS_OBS_F`](super::BOSS_OBS_F) floats: 28 bosses x 4 floats
	/// `[live_in_pool, spent_this_cycle, current_boss, locked_by_min_ante]`).
	/// Respects [`BalConfig::hide_final_boss`].
	///
	/// # Panics
	///
	/// Panics if `out` is not [`BOSS_OBS_F`](super::BOSS_OBS_F) long.
	pub fn write_boss_obs(&self, out: &mut [f32]) {
		let hide_boss = self.cfg.hide_final_boss && final_boss_ahead(&self.g);
		write_boss_obs(&self.g, hide_boss, out);
	}

	/// Writes the 20-slot live game-rules features of the observation to `out`
	/// ([`RULE_OBS_F`](super::RULE_OBS_F) floats: 20 rules x 4 floats
	/// `[present, val0, val1, val2]`).
	///
	/// # Panics
	///
	/// Panics if `out` is not [`RULE_OBS_F`](super::RULE_OBS_F) long.
	pub fn write_rule_obs(&self, out: &mut [f32]) {
		write_rule_obs(&self.g, out);
	}

	/// Writes the pre-aggregated 13-rank draw-pile summary to `out`
	/// ([`DECK_RANK_OBS_F`](super::DECK_RANK_OBS_F) floats: 13 ranks x 24 floats).
	///
	/// # Panics
	///
	/// Panics if `out` is not [`DECK_RANK_OBS_F`](super::DECK_RANK_OBS_F) long.
	pub fn write_deck_rank_obs(&self, out: &mut [f32]) {
		write_deck_rank_obs(&self.g, self.cfg.hide_face_down, out);
	}

	/// Updates the specialist / expert schedule parameters for subsequent
	/// fresh episodes (takes effect on the next `reset`).
	pub fn set_expert_schedule(&mut self, s: ExpertSchedule) {
		self.cfg.ban_jokers_frac = s.ban_jokers_frac.clamp(0.0, 1.0);
		self.cfg.target_frac = s.target_frac.clamp(0.0, 1.0);
		self.cfg.ban_jokers_keep_prob = s.ban_keep_prob.clamp(0.0, 1.0);
		self.cfg.ban_jokers_perishable_prob = s.ban_perishable_prob.clamp(0.0, 1.0);
		self.cfg.boost_jokers_mult = s.boost_mult.max(1.0);
		self.cfg.boost_jokers_perishable_prob = s.boost_perishable_prob.clamp(0.0, 0.7);
		self.cfg.other_jokers_perishable_mult = s.other_perishable_mult.max(0.0);
	}

	/// The rest of a reset once the game is in place.
	fn begin_episode(&mut self, seed: &str, origin: Origin) {
		self.g.set_tracing(false);
		self.g.setup.endless = self.cfg.endless();
		self.shop_tilt = origin == Origin::NewRun && self.cfg.shop_tilt_active(seed);
		if self.shop_tilt {
			if self.cfg.ban_jokers_keep_prob == 0.0 {
				for &j in &self.cfg.ban_jokers {
					self.g.history.bans.cards.insert(Center::Joker(j));
				}
			} else {
				for &j in &self.cfg.ban_jokers {
					self.g.history.shop_tilt.soft_ban.insert(Center::Joker(j));
				}
				self.g.history.shop_tilt.ban_keep_prob = self.cfg.ban_jokers_keep_prob;
				self.g.history.shop_tilt.ban_perishable_prob = self.cfg.ban_jokers_perishable_prob;
			}
			for &j in &self.cfg.boost_jokers {
				self.g.history.shop_tilt.boost.insert(Center::Joker(j));
			}
			self.g.history.shop_tilt.boost_mult = self.cfg.boost_jokers_mult;
			self.g.history.shop_tilt.boost_rare_mult = self.cfg.boost_jokers_rare_mult;
			self.g.history.shop_tilt.boost_perishable_prob = self.cfg.boost_jokers_perishable_prob;
			self.g.history.shop_tilt.other_perishable_mult = self.cfg.other_jokers_perishable_mult;
		}
		self.boss_locked = origin == Origin::BossFork;
		self.final_boss_reached = origin == Origin::BossFork;
		self.final_boss_faced = None;
		self.gauntlet = None;
		if self.cfg.boss_gauntlet {
			self.gauntlet_hash = gauntlet::order_hash(seed);
		}
		// A challenge run has no target: it may have no joker slots.
		let fresh = origin == Origin::NewRun && self.g.setup.challenge.is_none();
		self.target = Target::new(
			if fresh { draw(seed, &self.cfg) } else { None },
			self.g.run.ante,
			fresh && draw_eternal(seed, &self.cfg),
		);
		// A start point inside a pack keeps its forced Soul.
		self.g.watch = Watch {
			soul: self.g.watch.soul,
			..Watch::new(self.target.joker)
		};
		let counted = self.cfg.joker_activation_stats && origin == Origin::NewRun;
		self.activation.start(&mut self.g, counted);
		self.target_reward = 0.0;
		self.steps = 0;
		self.endless = origin != Origin::NewRun && self.g.run_won() && self.cfg.endless();
		self.jokers_reordered = false;
		self.rewards.start(&self.g);
		match (origin, &self.start) {
			(Origin::StartPoint, Some(start)) => {
				self.recorder.start_from(&start.point.script);
				if start.reseed {
					self.recorder.push(Step::Reseed(seed));
				}
			}
			(Origin::NewRun, _) => {
				self.recorder.start_run(&Header {
					seed,
					back: self.g.setup.back,
					stake: self.cfg.stake,
					challenge: self.g.setup.challenge,
				});
				if let Some(j) = self.target.joker {
					self.recorder.note_target(j);
				}
			}
			(Origin::BossFork | Origin::StartPoint, _) => self.recorder.start_from(""),
		}
		let mut unused = BalStepInfo::default();
		self.auto_advance(&mut unused);
		self.show_forced_cards();
		self.rewards.start_deck(&self.cfg, &self.g);
		if let Some(gt) = self.gauntlet.as_deref_mut() {
			// (A start point at the boss blind select starts the gauntlet in
			// the advance above: its base takes this episode's deck counts.)
			gt.rewards = self.rewards;
		}
		self.refresh_core();
		self.filter = 0;
		self.legal = self.legality().mask();
		self.apply_filters();
	}

	/// The legal actions of a game whose episode is not over.
	fn live_mask(&self) -> [u8; N_ACTIONS] {
		self.live.unwrap_or_else(|| self.legality().live_mask())
	}

	fn refresh_core(&mut self) {
		self.core_cache = core_ctx(&self.g, self.cfg.hide_face_down);
	}

	pub(super) fn legality(&self) -> Legal<'_> {
		Legal {
			g: &self.g,
			core: self.core_cache.as_ref(),
			cfg: &self.cfg,
			jokers_reordered: self.jokers_reordered,
			target: &self.target,
			boss_reroll_blocked: boss_reroll_blocked(&self.cfg, &self.g, self.boss_locked),
		}
	}

	/// The deck and the stake of the new runs that later resets start.
	pub fn set_deck(&mut self, back: Back, stake: Stake) {
		self.cfg.back = back;
		self.cfg.stake = stake;
	}

	/// The deck's card entropy now, and its lowest at a round start this
	/// episode (see [`BalConfig::reward_deckfix`]).
	#[must_use]
	pub fn deck_entropy(&self) -> (f64, f64) {
		self.rewards.deck_entropy(&self.g)
	}

	/// Makes later resets start from a copy of `start`'s game, which keeps
	/// its own deck and stake; `None` goes back to new runs.
	///
	/// With `reseed`, a reset then restarts the game's random streams from
	/// its seed. Nothing already dealt is dealt again: a start point inside
	/// a round keeps its hand and the order of its draw pile, so the cards
	/// drawn until the round ends are the recorded ones under every seed.
	/// Without `reseed`, the episode replays the recorded run's randomness.
	pub fn set_start(&mut self, start: Option<Arc<StartPoint>>, reseed: bool) {
		self.start = start.map(|point| Start { point, reseed });
	}

	/// The [`StartPoint::id`] of the point the episode started from; `None`
	/// for a new run.
	#[must_use]
	pub fn episode_start(&self) -> Option<i32> {
		self.episode_start
	}

	/// The script of the episode so far if [`BalConfig::record`] is set, and
	/// the empty string otherwise: [`load_starts`](super::load_starts) replays it to this game.
	#[must_use]
	pub fn script(&self) -> &str {
		self.recorder.as_str()
	}

	/// Whether the order of the jokers may change what the next action does:
	/// where it cannot, [`BalConfig::reorder_mask`] masks
	/// [`ACT_REORDER_JOKERS`].
	#[must_use]
	pub fn reorder_may_matter(&self) -> bool {
		order_may_matter(&self.g)
	}

	/// The game being played.
	#[must_use]
	pub fn game(&self) -> &Game {
		&self.g
	}

	/// Mutable access to the game being played (for tests and tooling).
	/// Call [`refresh`](Self::refresh) after changing it.
	#[must_use]
	pub fn game_mut(&mut self) -> &mut Game {
		&mut self.g
	}

	/// Recomputes what the environment caches of the game (its hand context
	/// and legal actions), after a change through
	/// [`game_mut`](Self::game_mut).
	pub fn refresh(&mut self) {
		self.live = None;
		self.refresh_core();
		self.legal = self.legality().mask();
		self.apply_filters();
	}

	/// The legal actions (all 0 once the episode is over), as
	/// [`write_all_obs`](Self::write_all_obs) writes them.
	#[must_use]
	pub fn action_mask(&self) -> [u8; N_ACTIONS] {
		self.legal
	}

	/// The length of the hand context [`write_all_obs`](Self::write_all_obs)
	/// writes (see [`BalConfig::hand_ctx_len`]).
	#[must_use]
	pub fn hand_ctx_len(&self) -> usize {
		self.cfg.hand_ctx_len()
	}

	/// The joker-trigger filter: the joker slots the next action must
	/// trigger (always 0 without [`BalConfig::joker_filters`]).
	#[must_use]
	pub fn joker_filter(&self) -> u32 {
		self.filter
	}

	/// The joker slots that some legal action triggers now (with
	/// [`BalConfig::joker_filters`]; 0 otherwise).
	#[must_use]
	pub fn triggerable_jokers(&self) -> u32 {
		self.jf.triggerable()
	}

	/// The pick sets the filter allows; empty without a filter.
	#[cfg(test)]
	#[must_use]
	pub(super) fn filter_selections(&self) -> &[PickSet] {
		self.jf.selections()
	}

	/// The joker-trigger filter's search for the decision and its mask
	/// (with [`BalConfig::joker_filters`]): the triggerable jokers, the
	/// jokers that can join the filter and, while it holds jokers, the
	/// actions and picks that trigger them all. A filter that no action
	/// satisfies any more (the game changed through
	/// [`game_mut`](Self::game_mut)) is dropped.
	fn apply_filters(&mut self) {
		if !self.cfg.joker_filters {
			return;
		}
		if self.g.areas.jokers.is_empty() || self.legal.iter().all(|&x| x == 0) {
			self.filter = 0;
			self.jf.clear();
			return;
		}
		// The joker values derived from the deck and the other jokers, which
		// the game refreshes every frame, as the rules read them.
		let derived = self.g.areas.jokers.iter().any(|c| {
			matches!(
				c.kind,
				Kind::Joker(
					Joker::Throwback
						| Joker::DriversLicense
						| Joker::SteelJoker
						| Joker::Stone
						| Joker::Stencil
						| Joker::Swashbuckler
						| Joker::Blueprint
						| Joker::Brainstorm
				)
			)
		});
		if derived {
			self.g.update_derived();
		}
		loop {
			let Self {
				g,
				core_cache,
				cfg,
				jokers_reordered,
				target,
				legal,
				jf,
				filter,
				boss_locked,
				..
			} = self;
			let rules = Legal {
				g,
				core: core_cache.as_ref(),
				cfg,
				jokers_reordered: *jokers_reordered,
				target,
				boss_reroll_blocked: boss_reroll_blocked(cfg, g, *boss_locked),
			};
			joker_filter::evaluate(
				&Ctx::new(g, cfg.hide_face_down),
				&rules,
				legal,
				*filter,
				cfg.joker_filter_sels,
				jf,
			);
			let mut m = self.legal;
			self.jf.apply(&mut m, self.filter);
			let other = m
				.iter()
				.enumerate()
				.any(|(a, &x)| x != 0 && trigger_joker_slot(a).is_none());
			if self.filter != 0 && !other {
				self.filter = 0;
				continue;
			}
			self.legal = m;
			return;
		}
	}

	/// The joker activation counts of the new-run episodes since the last
	/// take ([`BalConfig::joker_activation_stats`], see the `activation`
	/// module): per joker kind, by [`Joker::index`](crate::data::Joker::index),
	/// the antes held and the antes triggered; and starts them over. All 0
	/// with the option off.
	pub fn take_joker_activation(&mut self) -> ActivationCounts {
		self.activation.take()
	}

	/// The target joker of the current episode, or `None` if untargeted.
	#[must_use]
	pub fn target_joker(&self) -> Option<Joker> {
		self.target.joker
	}

	/// The rule that [`step_select`](Self::step_select) checks every pick
	/// of selection verb `v` with.
	///
	/// `spec` is the verb's row of the selection specs (see
	/// [`write_all_obs`](Self::write_all_obs)), `prefix` is the bit set of
	/// the forced cards and the cards picked so far, and `npicks` is the
	/// number of cards picked so far.
	#[must_use]
	pub fn pick_rule(&self, v: usize, spec: &SelSpec, prefix: u32, npicks: usize) -> Picks {
		let mut r = if let Some(ht) = hand_verb_target(v) {
			self.legality().hand_picks(ht, prefix)
		} else {
			Picks {
				cards: if npicks < spec.hi {
					spec.eligible & !prefix
				} else {
					0
				},
				can_stop: npicks >= spec.lo,
			}
		};
		if self.filter != 0 {
			let (cards, stop) = joker_filter::list_picks(
				self.jf.selections(),
				v,
				prefix & !self.legality().forced_bits(),
			);
			r.cards &= cards;
			r.can_stop &= stop;
		}
		r
	}

	/// Writes what a policy reads of the game:
	///
	/// - `obs_out`: the observation, [`OBS_SIZE`](super::OBS_SIZE) floats in the groups of
	///   [`OBS_GROUPS`](super::OBS_GROUPS);
	/// - `sel_out`: the selection observation, [`SEL_F`](super::SEL_F) floats;
	/// - `mask_out`: for each of the [`N_ACTIONS`] actions, 1 if it is legal
	///   and 0 if not (all 0 once the episode is over);
	/// - `specs_out`: three ints for each of the [`N_SEL_VERBS`](super::N_SEL_VERBS) selection
	///   verbs (see [`sel_verb_index`]): the fewest and the most cards to
	///   pick, and the bit set of the cards that can be picked first (hand
	///   positions, or joker positions for [`ACT_REORDER_JOKERS`]). The most
	///   is `-1` for a verb that is not legal or takes no cards. Forced
	///   cards are always part of a selection and are not picked;
	/// - `hctx_out`: the hand context, [`HS_CTX`](super::HS_CTX) ints.
	///
	/// # Panics
	///
	/// Panics if a slice is shorter than that.
	pub fn write_all_obs(
		&mut self, obs_out: &mut [f32], sel_out: &mut [f32], mask_out: &mut [u8],
		specs_out: &mut [i32], hctx_out: &mut [i32],
	) {
		let hidden = Hidden {
			face_down: self.cfg.hide_face_down,
			boss: self.cfg.hide_final_boss && final_boss_ahead(&self.g),
		};
		write_obs(
			&mut self.g,
			hidden,
			self.rewards.best_score(&self.cfg),
			&mut self.deck_rows,
			obs_out,
		);
		write_obs_selection(&self.g.blind, &self.g.round, sel_out);
		mask_out[..N_ACTIONS].copy_from_slice(&self.legal);
		self.legality().sel_specs(&self.legal, specs_out);
		write_hand_ctx(self.core_cache.as_ref(), hctx_out);
		obs_out[OBS_SIZE - 1] = target_feature(self.target.joker);
		if self.cfg.joker_filters {
			self.write_filter_obs(obs_out, specs_out, hctx_out);
		}
	}

	/// Writes the critic's privileged observation of the game as it is now
	/// (see [`PRIV_SIZE`](super::PRIV_SIZE)) to the first `PRIV_SIZE` floats
	/// of `out`.
	///
	/// # Panics
	///
	/// Panics if `out` is shorter than that.
	pub fn write_privileged(&mut self, out: &mut [f32]) {
		write_privileged(&self.g, &mut self.peek_rng, out);
	}

	/// The joker-trigger filter's part of the arrays of
	/// [`write_all_obs`](Self::write_all_obs): columns 20 (triggerable) and 21
	/// (in the filter) of the joker rows, the specs of the verbs under the
	/// filter, and the hand context past [`HS_CTX`].
	fn write_filter_obs(&self, obs_out: &mut [f32], specs_out: &mut [i32], hctx_out: &mut [i32]) {
		let nj = self.g.areas.jokers.len().min(MAX_JOKERS);
		for i in 0..nj {
			let row = joker_row_offset(i);
			obs_out[row + COL_TRIGGERABLE] =
				f32::from(u8::from(self.jf.triggerable() >> i & 1 != 0));
			obs_out[row + COL_IN_FILTER] = f32::from(u8::from(self.filter >> i & 1 != 0));
		}
		if self.filter != 0 {
			for v in 0..N_SEL_VERBS {
				let row = &mut specs_out[v * SPEC_WIDTH..(v + 1) * SPEC_WIDTH];
				if row[1] < 0 {
					continue;
				}
				if let Some(ls) = joker_filter::list_spec(self.jf.selections(), v) {
					row[0] = row[0].max(num::id(ls.lo));
					row[1] = row[1].min(num::id(ls.hi));
					row[2] &= ls.eligible.cast_signed();
				}
			}
		}
		self.jf.write_ctx(
			&mut hctx_out[HS_CTX..self.cfg.hand_ctx_len()],
			self.filter,
			self.cfg.joker_filter_sels,
		);
	}

	fn exec_action(&mut self, act: Action) -> bool {
		let ok = self.exec_unrefreshed(act);
		if ok {
			self.refresh_core();
		}
		ok
	}

	/// [`exec_action`](Self::exec_action) that leaves the hand context
	/// behind: the caller calls [`refresh_core`](Self::refresh_core) before
	/// anything reads it.
	fn exec_unrefreshed(&mut self, act: Action) -> bool {
		self.live = None;
		let sells_target = match act {
			Action::SellJoker(i) => self.target.joker.is_some_and(|j| {
				self.g
					.areas
					.jokers
					.get(usize::from(i))
					.is_some_and(|c| c.kind == Kind::Joker(j))
			}),
			_ => false,
		};
		let forced = act == Action::SkipPack && self.cfg.disable_softlocks && skip_refused(&self.g);
		let step = if forced {
			Step::ForcedSkip
		} else {
			Step::Act(act)
		};
		self.g.watch.sell_fired = false;
		if act == Action::SelectBlind
			&& self.cfg.boss_gauntlet
			&& self.gauntlet.is_none()
			&& self.g.setup.challenge.is_none()
			&& at_final_boss_select(&self.g)
		{
			self.start_gauntlet();
		}
		let ok = self.rewards.apply(&mut self.g, act, step);
		if ok {
			self.recorder.push(step);
			if self.target.joker.is_some() {
				self.target_after_action(sells_target);
			}
		}
		ok
	}

	/// The target's bookkeeping after an action: its sale, its spawn into a
	/// Buffoon pack (The Soul into an Arcana pack, for a legendary) that
	/// just opened, and whether it is owned.
	fn target_after_action(&mut self, sold_it: bool) {
		if sold_it && !self.target.sold {
			self.target.sold = true;
			self.target.sold_fired = self.g.watch.sell_fired;
			self.target.sold_ante = self.g.run.ante;
			self.target_reward += Target::sale_reward(&self.cfg, self.g.watch.sell_fired);
		}
		let was_taken = self.target.taken;
		let slot = self.target.after_action(&self.g);
		if !was_taken
			&& self.target.taken
			&& self.cfg.target_sell_value_one
			&& self.target.forced_spawn
			&& let Some(j) = self.target.joker
			&& let Some(c) = self
				.g
				.areas
				.jokers
				.iter_mut()
				.rev()
				.find(|c| c.kind == Kind::Joker(j))
		{
			c.core.base_cost = 1.0;
			c.core.cost = 1.0;
			c.core.sell_cost = 1.0;
		}
		let Some(slot) = slot else {
			return;
		};
		let j = self.target.joker.expect("a spawn needs a target");
		if is_legendary(j) {
			if put_pack_soul(&mut self.g, slot, j) {
				self.target.forced_spawn = true;
				self.recorder.push(Step::PackSoul { slot, joker: j });
			}
			return;
		}
		let there = self.g.areas.pack_cards[slot]
			.as_card()
			.is_some_and(|c| c.kind == Kind::Joker(j));
		if !there && put_pack_joker(&mut self.g, slot, j) {
			self.target.forced_spawn = true;
			self.recorder.push(Step::PackJoker { slot, joker: j });
			if self.target.eternal_roll
				&& self.g.setup.modifiers.enable_eternals_in_shop
				&& let AnyCard::Card(c) = &mut self.g.areas.pack_cards[slot]
			{
				c.make_eternal();
			}
		}
		if self.cfg.target_sell_value_one
			&& let AnyCard::Card(c) = &mut self.g.areas.pack_cards[slot]
			&& c.kind == Kind::Joker(j)
		{
			c.core.base_cost = 1.0;
			c.core.cost = 1.0;
			c.core.sell_cost = 1.0;
		}
	}

	fn auto_advance(&mut self, info: &mut BalStepInfo) {
		self.live = None;
		for _ in 0..64 {
			if self.legality().is_env_terminal() {
				return;
			}
			self.note_final_boss_select();
			if self.g.run_won() && self.g.flow.state == State::RoundEval && !self.endless {
				return;
			}
			let m = self.legality().live_mask();
			let next_act = if self.g.flow.state == State::RoundEval && m[ACT_CASH_OUT] != 0 {
				Some(Action::CashOut)
			} else if self.g.flow.state == State::BlindSelect
				&& m[ACT_SELECT_BLIND] != 0
				&& m[ACT_SKIP_BLIND] == 0
				&& m[ACT_REROLL_BOSS] == 0
			{
				Some(Action::SelectBlind)
			} else {
				let mut only = None;
				let mut n = 0usize;
				for (a, &ok) in m.iter().enumerate() {
					if ok != 0 {
						only = Some(a);
						n += 1;
					}
				}
				if n == 1
					&& let Some(a) = only
					&& sel_verb_index(a).is_none()
				{
					simple_action(a)
				} else {
					None
				}
			};
			let Some(act) = next_act else {
				self.live = Some(m);
				return;
			};
			let prev_state = self.g.flow.state;
			if !self.exec_action(act) {
				info.illegal = true;
				return;
			}
			self.jokers_reordered = false;
			if self.g.flow.state == State::RoundEval && prev_state != State::RoundEval {
				self.rewards
					.blind_beaten(&self.cfg, &self.g.run, self.endless, info);
			}
		}
	}

	/// Takes `action` and then the steps that need no decision.
	///
	/// A selection verb (see [`sel_verb_index`]) takes `cards`: hand
	/// positions in pick order, or joker positions for
	/// [`ACT_REORDER_JOKERS`], each allowed by
	/// [`pick_rule`](Self::pick_rule) after the ones before it. The forced
	/// cards are always included and are not listed. Any other action
	/// ignores `cards`.
	///
	/// An action that the mask does not allow, or cards that the rule does
	/// not allow, change nothing but the step count: the step is `illegal`.
	/// After a step that ends the episode, call [`reset`](Self::reset).
	pub fn step_select(&mut self, action: i32, cards: &[i32]) -> BalStepInfo {
		let Some(a) = usize::try_from(action)
			.ok()
			.filter(|&a| a < N_ACTIONS && self.legal[a] != 0)
		else {
			return self.finish_step(Move::Illegal);
		};
		if let Some(slot) = trigger_joker_slot(a) {
			return self.finish_step(Move::Filter(slot));
		}
		let Some(v) = sel_verb_index(a) else {
			return self.finish_step(Move::Plain(a));
		};
		let Some(spec) = self.legality().select_spec(v, &self.legal) else {
			return self.finish_step(Move::Plain(a));
		};
		let mut order = [0usize; MAX_HAND];
		let mut len = 0;
		if a != ACT_REORDER_JOKERS {
			for (i, pc) in self.g.areas.hand.cards.iter().take(MAX_HAND).enumerate() {
				if pc.forced.is_locked() {
					order[len] = i;
					len += 1;
				}
			}
		}
		let forced: CardMask = order[..len].iter().copied().collect();
		let mut prefix = forced.bits();
		let mut ok = cards.len() <= MAX_PICKS;
		for (k, &c_i32) in cards.iter().enumerate() {
			if !ok {
				break;
			}
			let picks = self.pick_rule(v, &spec, prefix, k);
			if let Ok(c) = usize::try_from(c_i32)
				&& c < MAX_HAND
				&& ((picks.cards >> c) & 1) != 0
			{
				order[len] = c;
				len += 1;
				prefix |= 1u32 << c;
			} else {
				ok = false;
			}
		}
		if ok {
			ok &= self.pick_rule(v, &spec, prefix, cards.len()).can_stop;
		}
		if !ok {
			return self.finish_step(Move::Illegal);
		}
		let order = &order[..len];
		let mv = if a == ACT_REORDER_JOKERS {
			Move::ReorderJokers(order)
		} else {
			Move::Select {
				action: a,
				selection: Selection { verb: v, order },
			}
		};
		self.finish_step(mv)
	}

	/// The position in the hand of the card `id`, which the hand holds.
	fn hand_position(&self, id: u32) -> usize {
		let hand = &self.g.areas.hand.cards;
		hand.iter()
			.position(|c| c.core.id == id)
			.expect("moving hand cards keeps every card in the hand")
	}

	/// Takes a move between two cards the environment has just found, which
	/// the game always allows. The hand context is left behind (see
	/// [`exec_unrefreshed`](Self::exec_unrefreshed)).
	fn reorder(&mut self, act: Action) {
		assert!(
			self.exec_unrefreshed(act),
			"the game refused {act:?} between two cards it holds"
		);
	}

	/// Moves the forced cards past the first [`MAX_HAND`] hand cards to the
	/// front of the hand. Every selection must hold the forced cards, and
	/// the observation and the pick rules only cover those first cards.
	fn show_forced_cards(&mut self) {
		if self.g.flow.phase != Phase::Round {
			return;
		}
		let unseen = |hand: &[PlayingCard]| {
			let mut past = hand.iter().skip(MAX_HAND);
			Some(MAX_HAND + past.position(|card| card.forced.is_locked())?)
		};
		let mut moved = false;
		while let Some(from) = unseen(&self.g.areas.hand.cards) {
			self.reorder(Action::MoveHand {
				from: num::byte(from),
				to: 0,
			});
			moved = true;
		}
		if moved {
			self.refresh_core();
		}
	}

	fn hs_order_play(&mut self, order: &[usize]) -> CardMask {
		let mut ids = [0u32; MAX_HAND];
		let ids = &mut ids[..order.len()];
		for (id, &i) in ids.iter_mut().zip(order) {
			*id = self.g.areas.hand.cards[i].core.id;
		}
		for pair in ids.windows(2) {
			let (p, q) = (self.hand_position(pair[1]), self.hand_position(pair[0]));
			if p < q {
				self.reorder(Action::MoveHand {
					from: num::byte(p),
					to: num::byte(q),
				});
			}
		}
		ids.iter().map(|&id| self.hand_position(id)).collect()
	}

	/// Moves the jokers at the positions `order` to the front, in that order.
	/// Each move takes one joker from further right, so the other jokers
	/// keep their order behind them.
	fn reorder_jokers(&mut self, order: &[usize]) {
		for (k, &picked) in order.iter().enumerate() {
			// Every earlier pick from its right has moved this joker one place right.
			let from = picked
				+ order[..k]
					.iter()
					.filter(|&&earlier| earlier > picked)
					.count();
			if from != k {
				self.reorder(Action::MoveJoker {
					from: num::byte(from),
					to: num::byte(k),
				});
			}
		}
		self.refresh_core();
	}

	fn apply_death_reorder(&mut self, order: &[usize]) -> CardMask {
		if order.len() == 2 && order[0] < order[1] {
			let (src, dst) = (order[0], order[1]);
			for k in (src..dst).rev() {
				self.reorder(Action::MoveHand {
					from: num::byte(k),
					to: num::byte(k + 1),
				});
			}
			let mut mask = CardMask::EMPTY;
			mask.insert(src);
			mask.insert(src + 1);
			mask
		} else {
			order.iter().copied().collect()
		}
	}

	/// Counts a step and takes its move.
	fn finish_step(&mut self, mv: Move<'_>) -> BalStepInfo {
		let mut info = BalStepInfo {
			shop_tilt: self.shop_tilt,
			..BalStepInfo::default()
		};
		self.live = None;
		let before = self.rewards.tally();
		let trial = self.gauntlet.as_deref().is_some_and(Gauntlet::in_trial);
		self.steps += 1;
		info.reward -= self.cfg.step_cost;
		if !matches!(mv, Move::Illegal | Move::Filter(_)) {
			self.filter = 0;
		}
		match mv {
			Move::Illegal => info.illegal = true,
			Move::Filter(i) => self.filter |= 1 << i,
			Move::Plain(a) => self.step_valid_action(a, None, &mut info),
			Move::ReorderJokers(order) => {
				self.jokers_reordered = true;
				info.reorder_unneeded = !order_may_matter(&self.g);
				info.reward -= self.cfg.toggle_cost;
				self.reorder_jokers(order);
				self.auto_advance(&mut info);
			}
			Move::Select { action, selection } => {
				self.step_valid_action(action, Some(selection), &mut info);
			}
		}
		self.show_forced_cards();
		self.finalize_step_info(before, &mut info);
		if trial {
			// A trial fight's step pays its fight's share of the win only.
			let gt = self.gauntlet.as_deref_mut().expect("a gauntlet in play");
			gt.trial_steps += 1;
			info.reward = mem::take(&mut gt.trial_pay);
			info.deck_drop = 0.0;
			info.deck_shaping = 0.0;
			// (A trial fight's blind is not one more blind of the run.)
			info.blinds = 0;
		}
		info
	}

	fn step_valid_action(
		&mut self, a: usize, selection: Option<Selection<'_>>, info: &mut BalStepInfo,
	) {
		let prev_state = self.g.flow.state;
		let prev_chips = self.g.round.chips;
		let hands0 = self.g.run.hands_played;
		let mut is_hand_play = false;

		let sim_act = if let Some(Selection { verb: v, order }) = selection {
			if let Some(ht) = hand_verb_target(v) {
				is_hand_play = true;
				let mask = self.hs_order_play(order);
				if self.g.flow.state == State::SelectingHand {
					info.record_play(&self.g.areas, mask, ht);
				}
				Some(Action::Play(mask))
			} else if v == SEL_VERB_DISCARD {
				Some(Action::Discard(order.iter().copied().collect()))
			} else {
				let is_death = verb_card(&self.g.areas, v)
					.is_some_and(|c| c.kind == Kind::Tarot(Tarot::Death));
				let targets = if is_death {
					self.apply_death_reorder(order)
				} else {
					order.iter().copied().collect()
				};
				Some(if v < SEL_VERB_PICK {
					Action::UseConsumable {
						index: num::byte(v - SEL_VERB_USE_CONS),
						targets,
					}
				} else {
					Action::PickPackCard {
						index: num::byte(v - SEL_VERB_PICK),
						targets,
					}
				})
			}
		} else {
			decode_non_select_action(a)
		};

		if sim_act.is_some_and(|act| self.exec_action(act)) {
			self.jokers_reordered = false;
		} else {
			// (The cards may have been put in order for it.)
			self.refresh_core();
			info.illegal = true;
		}

		if (self.g.run.hands_played - hands0).abs() > f64::EPSILON {
			let hand = self.g.history.last_hand_played;
			info.hand_played = Some(hand.expect("the game names a played hand"));
			info.hand_score = self.g.run.last_hand_score.floor();
			self.rewards.hand_scored(
				&self.cfg,
				self.g.run.round,
				self.g.run.last_hand_attrib,
				info,
			);
		}
		if self.g.flow.state == State::RoundEval && prev_state != State::RoundEval {
			self.rewards
				.blind_beaten(&self.cfg, &self.g.run, self.endless, info);
		}
		if a == ACT_PLAY || is_hand_play {
			pay_chips(&self.cfg, &self.g.round, &self.g.blind, prev_chips, info);
		}
		self.auto_advance(info);
	}

	fn finalize_step_info(&mut self, before: Tally, info: &mut BalStepInfo) {
		self.end_trial_fight(info);
		if self.cfg.endless()
			&& !self.endless
			&& self.g.run_won()
			&& self.g.flow.state == State::RoundEval
		{
			self.endless = true;
			info.won_now = true;
			let share = self.win_share();
			info.win01 = share.unwrap_or(1.0);
			self.rewards
				.endless_started(&self.cfg, self.g.round.chips, share, info);
			self.recorder.push(Step::Endless);
			self.auto_advance(info);
		}

		if self.cfg.boss_forks
			&& self.final_boss_faced.is_none()
			&& self.g.run.ante == self.g.setup.win_ante
			&& self.g.blind.is_boss()
		{
			self.final_boss_faced = FinalBoss::of_blind(&self.g.blind);
		}
		let terminal = self.legality().is_env_terminal();
		self.legal = if terminal {
			[0; N_ACTIONS]
		} else {
			self.live_mask()
		};
		if terminal {
			self.filter = 0;
		}
		self.apply_filters();
		if self.endless && (terminal || self.g.run.ante > self.cfg.endless_ante) {
			info.terminated = true;
			info.won = true;
			let beat = self.g.flow.state != State::GameOver && !terminal;
			self.rewards
				.endless_over(&self.cfg, &self.g.round, &self.g.blind, beat, info);
		} else if terminal {
			info.terminated = true;
			let won = self.g.run_won() && self.g.flow.state != State::GameOver;
			info.won = won;
			info.won_now = won;
			info.score = self.g.round.chips;
			if won {
				let share = self.win_share();
				info.win01 = share.unwrap_or(1.0);
				self.rewards.won(&self.cfg, self.g.round.chips, share, info);
			} else {
				info.reward += self.cfg.reward_lose;
				if self.cfg.reward_lose_partial && self.g.blind.chips > 0.0 {
					info.reward += lose_partial(&self.cfg, &self.g.round, &self.g.blind);
				}
			}
		} else if self.legality().dead_end(&self.legal) {
			info.terminated = true;
			info.dead_end = true;
			info.score = self.g.round.chips;
			info.reward += self.cfg.reward_lose;
		} else if self.steps >= self.cfg.max_steps {
			info.truncated = true;
		}

		self.end_last_fight(info);
		self.rewards.end_step(&self.cfg, &self.g, before, info);
		let over = info.terminated || info.truncated;
		if over {
			info.final_boss = self.final_boss_faced;
		}
		self.activation.after_step(&mut self.g, over);
		if self.target.joker.is_some() {
			let closed = self.target.after_step(&mut self.g, over);
			if closed.triggered > 0 && self.cfg.target_trigger_reward != 0.0 {
				self.target_reward += self.cfg.target_trigger_reward;
			}
			if closed.reset > 0 && self.cfg.target_reset_penalty != 0.0 {
				self.target_reward -= self.cfg.target_reset_penalty;
			}
		}
		info.reward += mem::take(&mut self.target_reward);
		if let Some(index) = self.target.index() {
			info.target = Some(index);
			info.target_trigger_antes = self.target.trigger_antes;
			info.target_reset_antes = self.target.reset_antes;
			info.target_held_antes = self.target.held_antes;
			info.target_taken = self.target.taken;
			info.target_sold = self.target.sold;
			info.target_sold_trig = self.target.sold_fired;
			info.target_sold_ante = self.target.sold_ante;
			info.target_held = self.target.held(&self.g);
		}
		info.ante = self.g.run.ante;
		info.round = self.g.run.round;
		info.challenge = self.g.setup.challenge.is_some();
		#[expect(
			clippy::cast_possible_truncation,
			reason = "the game's money is a whole number of dollars; a balance beyond an i32 saturates"
		)]
		let dollars = self.g.run.dollars as i32;
		info.dollars = dollars;
		info.steps = self.steps;
	}
}

#[cfg(test)]
mod target_tests {
	use super::super::action_ids::{ACT_OPEN, ACT_PICK, ACT_SELL_JOKER, ACT_SKIP_PACK};
	use super::*;
	use crate::Stake;
	use crate::data::Booster;
	use crate::flow::make_card;
	use crate::game::Phase;

	fn act(a: usize) -> i32 {
		i32::try_from(a).expect("an action id fits an i32")
	}
	use crate::inject::Inject;

	fn shop_env_with_booster(target: Joker, booster: Booster, stake: Stake) -> (BalEnv, usize) {
		let cfg = BalConfig {
			stake,
			target_frac: 1.0,
			target_jokers: vec![target],
			target_sold_penalty: 1.0,
			..BalConfig::default()
		};
		let mut env = BalEnv::try_new(cfg).expect("a valid config");
		env.reset("MASKTEST");
		// Move to Shop with $100 and the requested booster in slot 0
		env.g.flow.state = State::Shop;
		env.g.flow.phase = Phase::Shop;
		env.g.run.dollars = 100.0;
		env.g.areas.shop_boosters.clear();
		let bcard = make_card(&mut env.g, Kind::Booster(booster));
		env.g.areas.shop_boosters.push(bcard);
		env.refresh_core();
		env.legal = env.legality().mask();
		(env, 0)
	}

	#[test]
	fn mask_forces_only_slot_0_and_plain_spawn_on_gold_stake() {
		let (mut env, slot) =
			shop_env_with_booster(Joker::Baron, Booster::BuffoonNormal1, Stake::Gold);
		// Open the Buffoon pack without auto_advance so we inspect the raw mask
		assert!(!env.step_select(act(ACT_OPEN + slot), &[]).illegal);
		assert_eq!(env.g.flow.state, State::BuffoonPack);
		assert_eq!(env.target.force, Some(0));

		// Slot 0 is plain Baron (no edition, no stickers even on Gold stake)
		let c0 = env.g.areas.pack_cards[0].as_card().unwrap();
		assert_eq!(c0.kind, Kind::Joker(Joker::Baron));
		assert_eq!(c0.core.edition, None);
		assert!(!c0.ability.eternal());
		assert!(!c0.ability.perishable());
		assert!(!c0.ability.rental);

		// Action mask allows ONLY ACT_PICK + 0 (no skip, no other pick, no sell/use)
		let m = env.legality().mask();
		assert_eq!(m[ACT_PICK], 1);
		assert_eq!(m[ACT_SKIP_PACK], 0);
		assert_eq!(m.iter().filter(|&&x| x != 0).count(), 1);
	}

	#[test]
	fn no_forcing_when_already_owned() {
		let (mut env, slot) =
			shop_env_with_booster(Joker::Baron, Booster::BuffoonNormal1, Stake::White);
		env.g.inject(Inject::joker(Joker::Baron));
		env.target.after_action(&env.g);
		assert!(env.target.taken);
		assert!(!env.target.pending);

		assert!(!env.step_select(act(ACT_OPEN + slot), &[]).illegal);
		assert_eq!(env.g.flow.state, State::BuffoonPack);
		assert_eq!(env.target.force, None);
		let m = env.legality().mask();
		assert_eq!(
			m[ACT_SKIP_PACK], 1,
			"skip must be allowed when already owned"
		);
		assert!(m.iter().filter(|&&x| x != 0).count() > 1);
	}

	#[test]
	fn no_forcing_when_joker_slots_full() {
		let (mut env, slot) =
			shop_env_with_booster(Joker::Baron, Booster::BuffoonNormal1, Stake::White);
		for _ in 0..5 {
			env.g.inject(Inject::joker(Joker::Joker));
		}
		assert!(!env.g.areas.joker_room());

		assert!(!env.step_select(act(ACT_OPEN + slot), &[]).illegal);
		assert_eq!(env.g.flow.state, State::BuffoonPack);
		assert_eq!(env.target.force, None);
		assert!(
			env.target.pending,
			"target stays pending when slots were full"
		);
		let m = env.legality().mask();
		assert_eq!(
			m[ACT_SKIP_PACK], 1,
			"skip must be allowed when joker slots full"
		);
	}

	#[test]
	fn sold_penalty_applies_only_once() {
		let (mut env, _) =
			shop_env_with_booster(Joker::Baron, Booster::BuffoonNormal1, Stake::White);
		env.g.inject(Inject::joker(Joker::Baron));
		env.g.inject(Inject::joker(Joker::Baron));
		env.target.after_action(&env.g);
		env.refresh_core();
		env.legal = env.legality().mask();

		// Blocked while ante <= 4
		let blocked = env.step_select(act(ACT_SELL_JOKER), &[]);
		assert!(blocked.illegal);
		assert!(!blocked.target_sold);

		// Allowed from ante 5 onward; penalty applies once
		env.g.run.ante = 5;
		env.legal = env.legality().mask();
		let info1 = env.step_select(act(ACT_SELL_JOKER), &[]);
		assert!(!info1.illegal);
		assert_eq!(info1.reward, -1.0);
		assert!(info1.target_sold);

		let info2 = env.step_select(act(ACT_SELL_JOKER), &[]);
		assert!(!info2.illegal);
		assert_eq!(info2.reward, 0.0, "second sale must not penalize again");
		assert!(info2.target_sold);
	}

	#[test]
	fn mega_buffoon_pack_forces_first_pick_only_and_keeps_other_slots() {
		// Untargeted Mega pack on same seed
		let cfg_off = BalConfig::default();
		let mut env_off = BalEnv::try_new(cfg_off).expect("a valid config");
		env_off.reset("MEGATEST");
		env_off.g.flow.state = State::Shop;
		env_off.g.flow.phase = Phase::Shop;
		env_off.g.run.dollars = 100.0;
		env_off.g.areas.shop_boosters.clear();
		let b0 = make_card(&mut env_off.g, Kind::Booster(Booster::BuffoonMega1));
		env_off.g.areas.shop_boosters.push(b0);
		env_off.refresh_core();
		env_off.legal = env_off.legality().mask();
		env_off.step_select(act(ACT_OPEN), &[]);
		assert_eq!(env_off.g.flow.state, State::BuffoonPack);
		let other_kinds: Vec<Kind> = env_off.g.areas.pack_cards[1..]
			.iter()
			.filter_map(|c| c.as_card().map(|c| c.kind))
			.collect();
		assert_eq!(other_kinds.len(), 3);

		// Targeted Mega pack on same seed
		let cfg = BalConfig {
			target_frac: 1.0,
			target_jokers: vec![Joker::Baron],
			..BalConfig::default()
		};
		let mut env = BalEnv::try_new(cfg).expect("a valid config");
		env.reset("MEGATEST");
		env.g.flow.state = State::Shop;
		env.g.flow.phase = Phase::Shop;
		env.g.run.dollars = 100.0;
		env.g.areas.shop_boosters.clear();
		let b1 = make_card(&mut env.g, Kind::Booster(Booster::BuffoonMega1));
		env.g.areas.shop_boosters.push(b1);
		env.refresh_core();
		env.legal = env.legality().mask();

		env.step_select(act(ACT_OPEN), &[]);
		assert_eq!(env.g.flow.state, State::BuffoonPack);
		let m1 = env.legality().mask();
		assert_eq!(m1[ACT_PICK], 1);
		assert_eq!(m1[ACT_SKIP_PACK], 0);
		assert_eq!(m1.iter().filter(|&&x| x != 0).count(), 1);

		// Take 1st pick (forced Baron) -> pack stays open, 2nd pick is free
		let info = env.step_select(act(ACT_PICK), &[]);
		assert!(info.target_taken);
		assert!(info.target_held);
		assert_eq!(env.g.flow.state, State::BuffoonPack);
		let rem_kinds: Vec<Kind> = env
			.g
			.areas
			.pack_cards
			.iter()
			.filter_map(|c| c.as_card().map(|c| c.kind))
			.collect();
		if !other_kinds.contains(&Kind::Joker(Joker::Baron)) {
			assert_eq!(
				rem_kinds, other_kinds,
				"other Mega pack slots match untargeted seed"
			);
		}
		let m2 = env.legality().mask();
		assert_eq!(m2[ACT_SKIP_PACK], 1, "skip allowed on Mega 2nd pick");
		assert_eq!(m2[ACT_PICK], 1);
		assert_eq!(m2[ACT_PICK + 1], 1);
		assert_eq!(m2[ACT_PICK + 2], 1);
	}
}
