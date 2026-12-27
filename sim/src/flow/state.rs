//! Where the run is ([`Flow`]: the decision point and `G.STATE`), the
//! per-state update handlers (`Game:update_*`), and [`FlowEvent`] execution.

use super::actions::{FlowEvent, hook_discard, new_round};
use super::cards::{draw_from_deck_to_hand, shuffle_area};
use crate::areas::Pile;
use crate::card::PlayingCard;
use crate::data::{BlindKind, BlindSet, PackKind};
use crate::event::{Blocks, Draw, Event, EventQueue, Trigger};
use crate::game::{Areas, BlindSelect, BlindSlot, BlindStatus, Game};
use crate::joker::LifecycleCtx;
use crate::rng::Key;
use crate::round::Round;
use crate::run::{Run, Tags};
use crate::shop::Shop;
use crate::{joker, pools, round, run};

/// Decision points exposed to the agent.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Phase {
	BlindSelect,
	Round,
	Shop,
	Pack,
	RoundEval,
	GameOver,
}

impl Phase {
	/// Every phase, in the order above.
	pub const ALL: [Phase; 6] = [
		Phase::BlindSelect,
		Phase::Round,
		Phase::Shop,
		Phase::Pack,
		Phase::RoundEval,
		Phase::GameOver,
	];

	/// The phase's name, as the Python bindings show it.
	#[must_use]
	pub fn name(self) -> &'static str {
		match self {
			Phase::BlindSelect => "blind_select",
			Phase::Round => "round",
			Phase::Shop => "shop",
			Phase::Pack => "pack",
			Phase::RoundEval => "round_eval",
			Phase::GameOver => "game_over",
		}
	}
}

/// `G.STATE`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum State {
	SelectingHand,
	HandPlayed,
	DrawToHand,
	GameOver,
	Shop,
	PlayTarot,
	BlindSelect,
	RoundEval,
	TarotPack,
	PlanetPack,
	SpectralPack,
	StandardPack,
	BuffoonPack,
	NewRound,
}

impl State {
	/// Every state, in the order above.
	pub const ALL: [State; 14] = [
		State::SelectingHand,
		State::HandPlayed,
		State::DrawToHand,
		State::GameOver,
		State::Shop,
		State::PlayTarot,
		State::BlindSelect,
		State::RoundEval,
		State::TarotPack,
		State::PlanetPack,
		State::SpectralPack,
		State::StandardPack,
		State::BuffoonPack,
		State::NewRound,
	];

	/// Whether a booster pack is open (one of the `*_PACK` states).
	#[must_use]
	pub fn is_pack(self) -> bool {
		self.pack_kind().is_some()
	}

	/// The kind of the open booster pack, in one of the `*_PACK` states.
	pub(crate) fn pack_kind(self) -> Option<PackKind> {
		match self {
			State::TarotPack => Some(PackKind::Arcana),
			State::PlanetPack => Some(PackKind::Celestial),
			State::SpectralPack => Some(PackKind::Spectral),
			State::StandardPack => Some(PackKind::Standard),
			State::BuffoonPack => Some(PackKind::Buffoon),
			State::SelectingHand
			| State::HandPlayed
			| State::DrawToHand
			| State::GameOver
			| State::Shop
			| State::PlayTarot
			| State::BlindSelect
			| State::RoundEval
			| State::NewRound => None,
		}
	}

	/// The state while a booster pack of `kind` is open.
	pub(crate) fn of_pack(kind: PackKind) -> State {
		match kind {
			PackKind::Arcana => State::TarotPack,
			PackKind::Celestial => State::PlanetPack,
			PackKind::Spectral => State::SpectralPack,
			PackKind::Standard => State::StandardPack,
			PackKind::Buffoon => State::BuffoonPack,
		}
	}

	/// The decision point the state is, or `None` for a state the game only
	/// passes through.
	pub(crate) fn phase(self) -> Option<Phase> {
		match self {
			State::SelectingHand => Some(Phase::Round),
			State::Shop => Some(Phase::Shop),
			State::BlindSelect => Some(Phase::BlindSelect),
			State::RoundEval => Some(Phase::RoundEval),
			State::GameOver => Some(Phase::GameOver),
			State::TarotPack
			| State::PlanetPack
			| State::SpectralPack
			| State::StandardPack
			| State::BuffoonPack => Some(Phase::Pack),
			State::HandPlayed | State::DrawToHand | State::NewRound | State::PlayTarot => None,
		}
	}

	/// The state's key in `G.STATES`, as dumps and the bindings spell it.
	#[must_use]
	pub fn name(self) -> &'static str {
		match self {
			State::SelectingHand => "SELECTING_HAND",
			State::HandPlayed => "HAND_PLAYED",
			State::DrawToHand => "DRAW_TO_HAND",
			State::GameOver => "GAME_OVER",
			State::Shop => "SHOP",
			State::PlayTarot => "PLAY_TAROT",
			State::BlindSelect => "BLIND_SELECT",
			State::RoundEval => "ROUND_EVAL",
			State::TarotPack => "TAROT_PACK",
			State::PlanetPack => "PLANET_PACK",
			State::SpectralPack => "SPECTRAL_PACK",
			State::StandardPack => "STANDARD_PACK",
			State::BuffoonPack => "BUFFOON_PACK",
			State::NewRound => "NEW_ROUND",
		}
	}
}

/// Where the run is: the decision point, `G.STATE`, and flags that last for
/// one action.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Flow {
	pub phase: Phase,
	pub state: State,
	/// `G.STATE_COMPLETE`.
	pub state_complete: bool,
	/// Set by `evaluate_play` (used by `preview_play` to stop early).
	pub(crate) scored: bool,
	/// The hand-name text was cleared since the cards were selected (The
	/// Hook's discard), so scoring re-announces the hand.
	pub(crate) hand_text_cleared: bool,
	pub(crate) end_round_pending: bool,
	/// Free reorders (hand moves / sorts, joker moves) since the last other
	/// action (observation only): [`crate::obs`] stops offering them at a
	/// cap, else a policy can stall a game forever.
	pub rearranges: u8,
}

impl Default for Flow {
	fn default() -> Flow {
		Flow {
			phase: Phase::BlindSelect,
			state: State::BlindSelect,
			state_complete: false,
			scored: false,
			hand_text_cleared: false,
			end_round_pending: false,
			rearranges: 0,
		}
	}
}

impl Flow {
	/// Derives the agent-facing phase from `G.STATE` once the queue is empty.
	///
	/// # Panics
	///
	/// Panics if the state is one the game only passes through (a simulator
	/// bug).
	pub(crate) fn sync_phase(&mut self) {
		self.phase = self
			.state
			.phase()
			.unwrap_or_else(|| panic!("queue drained in transient state {:?}", self.state));
	}
}

/// `Game:update_selecting_hand`. With hand, deck and play all empty the
/// Lua calls `end_round()` on every frame until its first event resolves,
/// queueing several end-of-round passes; the simulator queues one. The
/// extra passes only matter after the run is lost (or saved by Mr. Bones).
pub(crate) fn update_selecting_hand(flow: &mut Flow, areas: &Areas, events: &mut EventQueue) {
	let out = areas.hand.cards.is_empty() && areas.deck.is_empty();
	if out && areas.play.is_empty() && !flow.end_round_pending {
		flow.end_round_pending = true;
		events.push_after(0.2, Event::Flow(FlowEvent::EndRound));
	}
	if !flow.state_complete {
		flow.state_complete = true;
		if out && !flow.end_round_pending {
			flow.end_round_pending = true;
			events.push_after(0.2, Event::Flow(FlowEvent::EndRound));
		}
	}
}

pub(crate) fn update_hand_played(flow: &mut Flow, events: &mut EventQueue) {
	if !flow.state_complete {
		flow.state_complete = true;
		events.push(Event::Flow(FlowEvent::HandPlayedCheck));
	}
}

pub(crate) fn update_draw_to_hand(
	flow: &mut Flow, round: &mut Round, tags: &mut Tags, events: &mut EventQueue,
) {
	if !flow.state_complete {
		flow.state_complete = true;
		run::apply_round_start_bonus(round, tags, events);
		events.push(Event::Flow(FlowEvent::DrawToHand));
	}
}

pub(crate) fn update_new_round(flow: &mut Flow, events: &mut EventQueue) {
	if !flow.state_complete {
		flow.state_complete = true;
		events.push_after(0.2, Event::Flow(FlowEvent::EndRound));
	}
}

pub(crate) fn update_blind_select(flow: &mut Flow, events: &mut EventQueue) {
	if !flow.state_complete {
		flow.state_complete = true;
		// save_run
		events.push(Event::Wait);
		events.push(Event::Flow(FlowEvent::BlindSelectInit));
	}
}

pub(crate) fn update_round_eval(flow: &mut Flow, events: &mut EventQueue) {
	if !flow.state_complete {
		flow.state_complete = true;
		events.push(Event::Flow(FlowEvent::RoundEvalInit));
	}
}

pub(crate) fn run_event(g: &mut Game, e: FlowEvent) {
	use FlowEvent as F;
	match e {
		F::BlindSelectInit => g.events.push(Event::Flow(F::BlindSelectUi)),
		F::BlindSelectUi => blind_select_ui(g),
		F::SelectBlind { blind } => select_blind(&mut g.blind_select, &mut g.events, blind),
		// new_round()
		F::NewRound => {
			g.events.delay(0.4);
			g.events.push(Event::Flow(F::NewRoundBody));
		}
		F::NewRoundBody => new_round(g),
		F::BlindSetHud => g.events.barrier(Trigger::After(0.15)),
		F::NewRoundDraw => {
			g.flow.state = State::DrawToHand;
			let key = g.run.key_ante("nr");
			shuffle_area(&mut g.areas.deck, &mut g.rng, &key);
			g.flow.state_complete = false;
		}
		F::DrawToHand => draw_to_hand(g),
		F::EnterSelecting => {
			g.flow.state = State::SelectingHand;
			g.flow.state_complete = false;
			round::drawn_to_hand(g);
		}
		F::PlayStart => {
			g.flow.state = State::HandPlayed;
			g.flow.state_complete = true;
		}
		F::PlayChain => {
			g.events.push(Event::Flow(F::EvaluatePlay));
			g.events.push_after(0.1, Event::Flow(F::AfterPlay));
			g.events.push(Event::Flow(F::StateCompleteFalse));
		}
		F::EvaluatePlay => round::evaluate_play(g),
		F::AfterPlay => after_play(&g.areas.play, &mut g.run, &mut g.round, &mut g.events),
		F::StateCompleteFalse => g.flow.state_complete = false,
		F::HandPlayedCheck => {
			g.flow.state = if g.round.beats(g.blind.chips) || g.round.hands_left < 1.0 {
				State::NewRound
			} else {
				State::DrawToHand
			};
			g.flow.state_complete = false;
		}
		F::HookDiscard => hook_discard(g),
		F::ToothOuter => {
			for _ in 0..g.areas.play.len() {
				g.events.push(Event::Wait);
				g.events.push(Event::EaseDollars(-1.0));
				g.events.delay(0.23);
			}
		}
		F::EndRound => round::end_round(g),
		F::EndRoundFinal => round::end_round_final(g),
		F::DiscardToDeck => {
			for _ in 0..g.areas.discard.len() {
				g.events.draw(Draw::next(Pile::Discard, Pile::Deck), 0.005);
			}
		}
		F::BlueSealPlanet => round::blue_seal_planet(g),
		F::RoundEvalInit => {
			g.round.facing_blind = false;
			// Polls until the round-eval UI has slid in.
			g.events.push_event(
				Event::Flow(F::RoundEvalRun),
				Trigger::Frames(21),
				Blocks::InOrder,
			);
		}
		F::RoundEvalRun => {
			g.events.delay(0.1);
			round::evaluate_round(g);
		}
		F::BlindDefeat => round::defeat(&mut g.areas.jokers, &g.blind, &mut g.events),
		F::CashOutFinish => enter_shop(&mut g.flow, &mut g.round, &mut g.shop),
		F::BlindDisableCheck => {
			if g.blind.is_boss() && g.round.beats(g.blind.chips) {
				g.flow.state = State::NewRound;
				g.flow.state_complete = false;
			}
		}
		F::AcornOuter => {
			g.events.push(Event::Flow(F::AcornShuffle));
			g.events.delay(0.15);
			g.events.push(Event::Flow(F::AcornShuffle));
			g.events.delay(0.15);
			g.events.push(Event::Flow(F::AcornShuffle));
			g.events.delay(0.5);
		}
		F::AcornShuffle => shuffle_area(&mut g.areas.jokers, &mut g.rng, &Key::new_with("aajk")),
		F::SkipBlindRun => skip_blind_run(g),
		F::RerollBossRun => reroll_boss_run(g),
	}
}

/// The on-deck blind becoming the current one.
fn select_blind(blind_select: &mut BlindSelect, events: &mut EventQueue, blind: BlindKind) {
	events.push(Event::EaseRound);
	blind_select.selected = Some(blind);
	if let Some(s) = blind_select.on_deck {
		blind_select.states[s] = BlindStatus::Current;
	}
	events.delay(0.2);
}

/// The end of cashing out: hands and discards reset, on to the shop.
fn enter_shop(flow: &mut Flow, round: &mut Round, shop: &mut Shop) {
	round.reset_hands_and_discards();
	flow.state = State::Shop;
	shop.free = false;
	shop.d6ed = false;
	flow.state_complete = false;
}

/// A new boss for the ante, with its Orbital hand and the waiting tags.
fn reroll_boss_run(g: &mut Game) {
	g.blind_select.boss = pools::roll_boss(
		g.setup.win_ante,
		g.run.ante,
		g.history.bans.bosses,
		&mut g.blind_select,
		&mut g.rng,
	);
	g.blind_select.stacked = BlindSet::default();
	if let Some(s) = g.blind_select.on_deck {
		g.blind_select.states[s] = BlindStatus::Select;
	}
	g.tags
		.ensure_orbital(g.run.ante, BlindSlot::Boss, &g.hands, &mut g.rng);
	run::apply_new_blind_choice(&mut g.tags, &mut g.events);
}

/// The hand drawn at the start of a round or after a play or discard.
fn draw_to_hand(g: &mut Game) {
	if draw_from_deck_to_hand(
		&mut g.flow,
		&g.areas,
		&g.round,
		&g.blind,
		&mut g.events,
		None,
	) {
		return;
	}
	if g.round.hands_played == 0.0 && g.round.discards_used == 0.0 && g.round.facing_blind {
		joker::calc_jokers(g, LifecycleCtx::FirstHandDrawn);
	}
	g.events.push(Event::Flow(FlowEvent::EnterSelecting));
}

/// The played cards going to the discard pile, and the hand counters.
fn after_play(play: &[PlayingCard], run: &mut Run, round: &mut Round, events: &mut EventQueue) {
	for c in play {
		if !c.shattered && !c.destroyed {
			events.draw(Draw::card(Pile::Play, Pile::Discard, c.core.id), 0.1);
		}
	}
	run.hands_played += 1.0;
	round.hands_played += 1.0;
}

/// The jokers and tags reacting to a skipped blind.
fn skip_blind_run(g: &mut Game) {
	g.events.delay(0.3);
	joker::calc_jokers(g, LifecycleCtx::SkipBlind);
	run::apply_immediate(&g.run, &mut g.hands, &mut g.tags, &mut g.events);
	run::apply_new_blind_choice(&mut g.tags, &mut g.events);
	// The blind-choice UI notices the new on-deck blind this frame
	// (blind_choice_handler) and queues a focus event.
	g.events.push(Event::Wait);
}

/// `create_UIBox_blind_select` + the tag passes of `update_blind_select`.
fn blind_select_ui(g: &mut Game) {
	let on_deck = g.blind_select.next_slot();
	g.blind_select.on_deck = Some(on_deck);
	g.blind_select.states[on_deck] = BlindStatus::Select;
	for slot in BlindSlot::ALL {
		g.tags
			.ensure_orbital(g.run.ante, slot, &g.hands, &mut g.rng);
	}
	run::apply_immediate(&g.run, &mut g.hands, &mut g.tags, &mut g.events);
	run::apply_new_blind_choice(&mut g.tags, &mut g.events);
}
