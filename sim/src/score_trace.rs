//! The scoring trace: which card or joker added chips, mult, ×mult or money
//! while a hand was scored, in the order the game shows it.
//!
//! The steps are recorded only in builds with the `score-trace` feature and
//! only while [`Game::record_scoring`](crate::Game::record_scoring) is on.
//! Without the feature the recorder is an empty type whose methods do
//! nothing, so scoring runs exactly as without it.

#[cfg(feature = "score-trace")]
use std::mem;

use crate::data::HandType;

/// What a scoring step comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScoreSource {
	/// The played poker hand (its base chips and mult, its final score).
	Hand(HandType),
	/// The played card at this position of the play area.
	Played(usize),
	/// The card held at this position of the hand.
	Held(usize),
	/// The joker in this slot.
	Joker(usize),
	/// The consumable in this slot (Observatory's planets).
	Consumable(usize),
	/// The deck (Plasma Deck's balancing).
	Deck,
}

/// What a scoring step does.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ScoreEffect {
	/// `+chips`.
	Chips(f64),
	/// `+mult`.
	Mult(f64),
	/// `×mult`.
	XMult(f64),
	/// `+$`.
	Dollars(f64),
	/// Chips and mult both set to this value (Plasma Deck).
	Balance(f64),
	/// A status message without a number (a joker reacting).
	Message,
	/// The card starts scoring (its first pass).
	Scoring,
	/// The card scores again ("Again!").
	Retrigger,
	/// The card is debuffed and does not score.
	Debuffed,
	/// The hand's level goes up.
	LevelUp,
	/// The blind does not allow the hand ("Not Allowed!").
	NotAllowed,
	/// The hand's final score, `floor(chips × mult)`.
	Score(f64),
}

/// One step of the scoring trace.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScoreEvent {
	pub source: ScoreSource,
	pub effect: ScoreEffect,
}

/// The scoring steps since they were last taken (`score-trace` builds).
#[cfg(feature = "score-trace")]
#[derive(Clone, Debug, Default)]
pub(crate) struct ScoreTrace {
	on: bool,
	events: Vec<ScoreEvent>,
}

#[cfg(feature = "score-trace")]
impl ScoreTrace {
	/// Records a step, if recording is on.
	#[inline]
	pub(crate) fn push(&mut self, source: ScoreSource, effect: ScoreEffect) {
		if self.on {
			self.events.push(ScoreEvent { source, effect });
		}
	}

	/// Turns recording on or off; off also drops the recorded steps.
	pub(crate) fn set_enabled(&mut self, on: bool) {
		self.on = on;
		if !on {
			self.events = Vec::new();
		}
	}

	/// The recorded steps, which it then forgets.
	pub(crate) fn take(&mut self) -> Vec<ScoreEvent> {
		mem::take(&mut self.events)
	}
}

/// Without `score-trace` nothing is recorded: an empty stand-in whose
/// method does nothing.
#[cfg(not(feature = "score-trace"))]
#[derive(Clone, Debug, Default)]
pub(crate) struct ScoreTrace {}

#[cfg(not(feature = "score-trace"))]
#[expect(
	clippy::unused_self,
	reason = "the stand-in records nothing, so its method has nothing in `self` to use"
)]
impl ScoreTrace {
	#[inline]
	pub(crate) fn push(&mut self, _source: ScoreSource, _effect: ScoreEffect) {}
}

#[cfg(test)]
mod tests {
	use crate::data::Back;
	use crate::rng::Xorshift;
	use crate::{Action, Game, Stake, canon};

	/// The number of trace steps recorded since the last call.
	#[cfg(feature = "score-trace")]
	fn taken(g: &mut Game) -> usize {
		g.take_scoring().len()
	}

	#[cfg(not(feature = "score-trace"))]
	fn taken(_g: &mut Game) -> usize {
		0
	}

	/// The canonical state after every step of a seeded random game, with the
	/// scoring trace recorded or not (recording needs `score-trace`).
	fn states(record: bool) -> Vec<canon::Canon> {
		let mut g = Game::new_run("TRACE1", Back::Red, Stake::White);
		#[cfg(feature = "score-trace")]
		g.record_scoring(record);
		#[cfg(not(feature = "score-trace"))]
		let _ = record;
		let mut x = Xorshift::new(7);
		let mut buf: Vec<Action> = Vec::new();
		let mut out = vec![canon::from_sim(&g)];
		let mut traced = 0;
		for _ in 0..600 {
			if g.is_terminal() {
				break;
			}
			g.legal_actions(&mut buf);
			// Play more than anything else so that hands get scored.
			let plays: Vec<Action> = buf
				.iter()
				.copied()
				.filter(|a| matches!(a, Action::Play(_)))
				.collect();
			let a = if !plays.is_empty() && x.below(3) > 0 {
				plays[x.below(plays.len())]
			} else {
				buf[x.below(buf.len())]
			};
			g.step(a).expect("a legal action steps");
			traced += taken(&mut g);
			out.push(canon::from_sim(&g));
		}
		assert_eq!(
			traced > 0,
			record && cfg!(feature = "score-trace"),
			"the trace records only when on"
		);
		out
	}

	/// Recording the trace changes nothing in the game: the same seeded game
	/// steps through the same states with it on and off. Run with and without
	/// `--features score-trace`; without the feature the recorder compiles to
	/// nothing.
	#[test]
	fn recording_the_scoring_trace_leaves_the_game_unchanged() {
		assert_eq!(states(true), states(false));
	}
}
