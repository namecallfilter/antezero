//! Joker activation metrics ([`BalConfig::joker_activation_stats`]): for
//! every joker kind, over the new-run episodes, the antes it was held in
//! and the antes it triggered in, by the target curriculum's trigger rule
//! (`joker::trigger`) applied to every held joker at once. Metric only: no
//! reward, nothing drawn from the game's streams.
//!
//! - **Held ante**: the kind was among the jokers after some step of the
//!   ante, or triggered in it.
//! - **Triggered ante**: a card of the kind had a real effect in the ante
//!   (acting for itself: a Blueprint or Brainstorm copying it does not
//!   count for it; scale-ups count, decay does not), or, for a
//!   [`PASSIVE_JOKERS`](crate::balatro::PASSIVE_JOKERS) kind, it is held at
//!   the ante's end.
//!
//! An ante is closed, as for the target, when the ante number changes (the
//! step that changes it belongs to the ante that ends) or the episode ends.
//! Several cards of one kind count once. The counts are kept per env in a
//! fixed array and taken with [`BalEnv::take_joker_activation`].
//!
//! [`BalConfig::joker_activation_stats`]: super::BalConfig::joker_activation_stats
//! [`BalEnv::take_joker_activation`]: super::BalEnv::take_joker_activation

use std::mem;

use crate::card::{Card, Kind};
use crate::data::ALL_JOKERS;
use crate::game::Game;
use crate::joker::{JokerBits, is_passive};

/// The number of joker kinds.
pub const N_JOKERS: usize = ALL_JOKERS.len();

/// Antes held and antes triggered per joker kind, by
/// [`Joker::index`](crate::data::Joker::index).
pub type ActivationCounts = [[u32; 2]; N_JOKERS];

/// The activation metrics of one env.
#[derive(Clone, Debug)]
pub(super) struct Activation {
	/// Counting this episode: the option is on and it is a new run.
	on: bool,
	/// The ante being counted.
	ante: i32,
	/// The kinds held after some step of [`ante`](Self::ante).
	held: JokerBits,
	/// The counts of the closed antes since the last take.
	counts: ActivationCounts,
}

impl Default for Activation {
	fn default() -> Activation {
		Activation {
			on: false,
			ante: 0,
			held: JokerBits::default(),
			counts: [[0; 2]; N_JOKERS],
		}
	}
}

/// The joker kinds of `jokers`.
fn kinds(jokers: &[Card]) -> JokerBits {
	let mut b = JokerBits::default();
	for c in jokers {
		if let Kind::Joker(j) = c.kind {
			b.insert(j);
		}
	}
	b
}

impl Activation {
	/// A new episode of `g`, counted if `on`: turns the game's watch of
	/// every kind on or off.
	pub(super) fn start(&mut self, g: &mut Game, on: bool) {
		self.on = on;
		self.ante = g.run.ante;
		self.held = JokerBits::default();
		g.watch.all = on;
		g.watch.fired_kinds = JokerBits::default();
	}

	/// After a step: notes the kinds held, and closes the ante if the
	/// game's ante changed or `over` (the episode ended).
	pub(super) fn after_step(&mut self, g: &mut Game, over: bool) {
		if !self.on {
			return;
		}
		let now = kinds(&g.areas.jokers);
		self.held = self.held.union(now);
		if g.run.ante == self.ante && !over {
			return;
		}
		let fired = mem::take(&mut g.watch.fired_kinds);
		for j in self.held.union(fired).iter() {
			let c = &mut self.counts[j.index()];
			c[0] += 1;
			if fired.contains(j) || (is_passive(j) && now.contains(j)) {
				c[1] += 1;
			}
		}
		self.held = JokerBits::default();
		self.ante = g.run.ante;
		if over {
			self.on = false;
		}
	}

	/// The counts since the last take, and starts them over.
	pub(super) fn take(&mut self) -> ActivationCounts {
		mem::replace(&mut self.counts, [[0; 2]; N_JOKERS])
	}
}
