//! The environment: a game, and the episode and the rewards around it.

use std::sync::Arc;

use super::action_ids::{
	ACT_BUY, ACT_BUY_USE, ACT_CASH_OUT, ACT_DISCARD, ACT_END_SHOP, ACT_OPEN, ACT_PICK, ACT_PLAY,
	ACT_REORDER_JOKERS, ACT_REROLL, ACT_REROLL_BOSS, ACT_SELECT_BLIND, ACT_SELL_CONS,
	ACT_SELL_JOKER, ACT_SKIP_BLIND, ACT_USE_CONS, MAX_PICKS, N_ACTIONS, SEL_VERB_DISCARD,
	SEL_VERB_PICK, SEL_VERB_USE_CONS, decode_non_select_action, hand_verb_target, sel_verb_index,
	simple_action, verb_card,
};
use super::bal_config::BalConfig;
use super::bal_step_info::BalStepInfo;
use super::hand_eval::{CoreCtx, MAX_HAND, Picks, core_ctx};
use super::legal::{Legal, SelSpec};
use super::obs::{
	DeckRows, MAX_BOOST, MAX_CONS, MAX_JOKERS, MAX_PACK, MAX_SHOP, write_hand_ctx, write_obs,
	write_obs_selection,
};
use super::rewards::{RewardError, Rewards, Tally, lose_partial, pay_chips, win_reward};
use super::script::{Header, Recorder, StartPoint, Step, skip_refused};
use crate::actions::Action;
use crate::card::{CardMask, Kind, PlayingCard};
use crate::data::{Back, Tarot};
use crate::game::{Game, Phase, State};
use crate::{SEED_CHARS, Stake, num};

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
	joker_ordered_in_phase: bool,
	start: Option<Start>,
	episode_start: Option<i32>,
	core_cache: Option<CoreCtx>,
	/// The legal actions of the game as it is (all 0 once the episode is
	/// over).
	legal: [u8; N_ACTIONS],
	deck_rows: DeckRows,
	rewards: Rewards,
	recorder: Recorder,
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
}

impl BalEnv {
	/// An environment with the options `cfg`. Its game is a placeholder
	/// until the first [`reset`](Self::reset).
	#[must_use]
	pub fn new(cfg: BalConfig) -> BalEnv {
		let mut g = Game::new_run("11111111", cfg.back, cfg.stake);
		g.set_tracing(false);
		g.setup.endless = cfg.endless();
		let recorder = Recorder::new(cfg.record);
		let mut env = BalEnv {
			cfg,
			g,
			steps: 0,
			endless: false,
			joker_ordered_in_phase: false,
			start: None,
			episode_start: None,
			core_cache: None,
			legal: [0; N_ACTIONS],
			deck_rows: DeckRows::default(),
			rewards: Rewards::new(),
			recorder,
		};
		env.refresh_core();
		env.legal = env.legality().mask();
		env
	}

	/// [`reset`](Self::reset) with the seed that `RLBalatro` derives from
	/// `seed_index`: eight seed characters.
	pub fn reset_index(&mut self, seed_index: u64) {
		self.reset(&seed_from_index(seed_index));
	}

	/// Starts an episode: a new run of the configured deck and stake with
	/// the seed `seed`, or a copy of the start point's game (see
	/// [`set_start`](Self::set_start)). The environment then takes the steps
	/// that need no decision.
	///
	/// # Panics
	///
	/// Panics if the game takes `seed` and it is longer than
	/// [`MAX_SEED_LEN`](crate::MAX_SEED_LEN) bytes.
	pub fn reset(&mut self, seed: &str) {
		if let Some(start) = &self.start {
			self.g.clone_from(&start.point.game);
			if start.reseed {
				self.g.rng.reseed(seed);
			}
			self.episode_start = start.point.id;
		} else {
			self.g = Game::new_run(seed, self.cfg.back, self.cfg.stake);
			self.episode_start = None;
		}
		self.g.set_tracing(false);
		self.g.setup.endless = self.cfg.endless();
		self.steps = 0;
		self.endless = self.start.is_some() && self.g.run_won() && self.cfg.endless();
		self.joker_ordered_in_phase = false;
		self.rewards.start(&self.g.areas);
		if let Some(start) = &self.start {
			self.recorder.start_from(&start.point.script);
			if start.reseed {
				self.recorder.push(Step::Reseed(seed));
			}
		} else {
			self.recorder.start_run(&Header {
				seed,
				back: self.cfg.back,
				stake: self.cfg.stake,
			});
		}
		let mut unused = BalStepInfo::default();
		self.auto_advance(&mut unused);
		self.show_forced_cards();
		self.rewards.start_deck(&self.g);
		self.refresh_core();
		self.legal = self.legality().mask();
	}

	fn refresh_core(&mut self) {
		self.core_cache = core_ctx(&self.g, self.cfg.hide_face_down);
	}

	fn legality(&self) -> Legal<'_> {
		Legal {
			g: &self.g,
			core: self.core_cache.as_ref(),
			cfg: &self.cfg,
			jokers_ordered: self.joker_ordered_in_phase,
		}
	}

	/// The deck and the stake of the new runs that later resets start.
	pub fn set_deck(&mut self, back: Back, stake: Stake) {
		self.cfg.back = back;
		self.cfg.stake = stake;
	}

	/// Sets [`BalConfig::reward_deckfix`] for later steps.
	///
	/// # Errors
	///
	/// Fails, and changes nothing, for a negative or non-finite reward.
	pub fn set_reward_deckfix(&mut self, per_bit: f32) -> Result<(), RewardError> {
		if !(per_bit.is_finite() && per_bit >= 0.0) {
			return Err(RewardError::DeckfixNotFinite);
		}
		self.cfg.reward_deckfix = per_bit;
		Ok(())
	}

	/// The deck's card entropy now, and its lowest at a round start this
	/// episode (see [`BalConfig::reward_deckfix`]).
	#[must_use]
	pub fn deck_entropy(&self) -> (f64, f64) {
		self.rewards.deck_entropy(&self.g)
	}

	/// Sets [`BalConfig::reward_best_score`] for later steps.
	///
	/// # Errors
	///
	/// Fails, and changes nothing, when turning it on with `reward_money`
	/// set.
	pub fn set_reward_best_score(&mut self, on: bool) -> Result<(), RewardError> {
		if on && self.cfg.reward_money {
			return Err(RewardError::BestScoreWithMoney);
		}
		self.cfg.reward_best_score = on;
		Ok(())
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

	/// The game being played.
	#[must_use]
	pub fn game(&self) -> &Game {
		&self.g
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
		if let Some(ht) = hand_verb_target(v) {
			return self.legality().hand_picks(ht, prefix);
		}
		Picks {
			cards: if npicks < spec.hi {
				spec.eligible & !prefix
			} else {
				0
			},
			can_stop: npicks >= spec.lo,
		}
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
		write_obs(
			&mut self.g,
			self.cfg.hide_face_down,
			self.rewards.best_score(&self.cfg),
			&mut self.deck_rows,
			obs_out,
		);
		write_obs_selection(&self.g.blind, &self.g.round, sel_out);
		mask_out[..N_ACTIONS].copy_from_slice(&self.legal);
		self.legality().sel_specs(&self.legal, specs_out);
		write_hand_ctx(self.core_cache.as_ref(), hctx_out);
	}

	fn exec_action(&mut self, act: Action) -> bool {
		let forced = act == Action::SkipPack && self.cfg.disable_softlocks && skip_refused(&self.g);
		let step = if forced {
			Step::ForcedSkip
		} else {
			Step::Act(act)
		};
		let ok = self.rewards.apply(&mut self.g, act, step);
		if ok {
			self.recorder.push(step);
			self.refresh_core();
		}
		ok
	}

	fn auto_advance(&mut self, info: &mut BalStepInfo) {
		for _ in 0..64 {
			if self.legality().is_env_terminal() {
				return;
			}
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
				return;
			};
			let prev_state = self.g.flow.state;
			if !self.exec_action(act) {
				info.illegal = true;
				return;
			}
			if self.g.flow.state != prev_state {
				self.joker_ordered_in_phase = false;
			}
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
	/// the game always allows.
	fn reorder(&mut self, act: Action) {
		assert!(
			self.exec_action(act),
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
		while let Some(from) = unseen(&self.g.areas.hand.cards) {
			self.reorder(Action::MoveHand {
				from: num::byte(from),
				to: 0,
			});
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
		let mut ids = [0u32; MAX_PICKS];
		let ids = &mut ids[..order.len()];
		for (id, &idx) in ids.iter_mut().zip(order) {
			*id = self.g.areas.jokers[idx].core.id;
		}
		for (k, &id) in ids.iter().enumerate() {
			if self.g.areas.jokers[k].core.id == id {
				continue;
			}
			let offset = self.g.areas.jokers[k + 1..]
				.iter()
				.position(|c| c.core.id == id)
				.expect("a joker that is not in place yet is further right");
			self.reorder(Action::MoveJoker {
				from: num::byte(k + 1 + offset),
				to: num::byte(k),
			});
		}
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
		let mut info = BalStepInfo::default();
		let before = self.rewards.tally();
		self.steps += 1;
		info.reward -= self.cfg.step_cost;
		match mv {
			Move::Illegal => info.illegal = true,
			Move::Plain(a) => self.step_valid_action(a, None, &mut info),
			Move::ReorderJokers(order) => {
				self.joker_ordered_in_phase = true;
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

		if let Some(act) = sim_act {
			if !self.exec_action(act) {
				info.illegal = true;
			}
		} else {
			info.illegal = true;
		}

		if (self.g.run.hands_played - hands0).abs() > f64::EPSILON {
			let hand = self.g.history.last_hand_played;
			info.hand_played = Some(hand.expect("the game names a played hand"));
			info.hand_score = self.g.run.last_hand_score.floor();
			self.rewards.hand_scored(&self.cfg, info);
		}
		if self.g.flow.state == State::RoundEval && prev_state != State::RoundEval {
			self.rewards
				.blind_beaten(&self.cfg, &self.g.run, self.endless, info);
		}
		if a == ACT_PLAY || is_hand_play {
			pay_chips(&self.cfg, &self.g.round, &self.g.blind, prev_chips, info);
		}
		self.update_phase_order_gate(prev_state, a, is_hand_play);
		self.auto_advance(info);
	}

	fn update_phase_order_gate(&mut self, prev_state: State, a: usize, hand_play: bool) {
		if self.g.flow.state != prev_state {
			self.joker_ordered_in_phase = false;
		} else if prev_state == State::SelectingHand {
			if a == ACT_PLAY
				|| hand_play
				|| a == ACT_DISCARD
				|| (ACT_USE_CONS..ACT_USE_CONS + MAX_CONS).contains(&a)
			{
				self.joker_ordered_in_phase = false;
			}
		} else if prev_state == State::Shop {
			if (ACT_BUY..ACT_BUY_USE + MAX_SHOP).contains(&a)
				|| (ACT_SELL_JOKER..ACT_SELL_JOKER + MAX_JOKERS).contains(&a)
				|| (ACT_SELL_CONS..ACT_SELL_CONS + MAX_CONS).contains(&a)
				|| (ACT_OPEN..ACT_OPEN + MAX_BOOST).contains(&a)
				|| a == ACT_REROLL
				|| a == ACT_END_SHOP
			{
				self.joker_ordered_in_phase = false;
			}
		} else if (self.g.flow.state.is_pack() || prev_state.is_pack())
			&& (ACT_PICK..ACT_PICK + MAX_PACK).contains(&a)
		{
			self.joker_ordered_in_phase = false;
		}
	}

	fn finalize_step_info(&mut self, before: Tally, info: &mut BalStepInfo) {
		if self.cfg.endless()
			&& !self.endless
			&& self.g.run_won()
			&& self.g.flow.state == State::RoundEval
		{
			self.endless = true;
			self.rewards
				.endless_started(&self.cfg, self.g.round.chips, info);
			self.recorder.push(Step::Endless);
			self.auto_advance(info);
		}

		let terminal = self.legality().is_env_terminal();
		self.legal = if terminal {
			[0; N_ACTIONS]
		} else {
			self.legality().live_mask()
		};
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
			info.score = self.g.round.chips;
			if won {
				info.reward += win_reward(&self.cfg, self.g.round.chips);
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

		self.rewards.end_step(&self.cfg, &self.g, before, info);
		info.ante = self.g.run.ante;
		info.round = self.g.run.round;
		#[expect(
			clippy::cast_possible_truncation,
			reason = "the game's money is a whole number of dollars; a balance beyond an i32 saturates"
		)]
		let dollars = self.g.run.dollars as i32;
		info.dollars = dollars;
		info.steps = self.steps;
	}
}
