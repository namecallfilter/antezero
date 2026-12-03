//! Whether one watched joker had a real effect: the trigger signal of the
//! target-joker curriculum (`balatro::target`).
//!
//! The game carries a [`Watch`] of one joker kind (none outside targeted
//! episodes, and then nothing here runs). A joker *triggers* when a card of
//! that kind, acting for itself, has a **real effect**: one that changes
//!
//! - the score: chips, mult, ×mult other than ×1, held-in-hand mult, or
//!   retriggers (an [`Effect`] with such a field, see [`is_real`]);
//! - money: dollars paid at once (including Mail-In Rebate's and Faceless
//!   Joker's, which their tables do not show), at the end of the round (Golden Joker,
//!   Cloud 9, Rocket, Satellite, Delayed Gratification), or as sell value
//!   (Egg, Gift Card);
//! - cards, consumables, tags or hands: a card, consumable, joker or tag
//!   created or a card destroyed, enhanced or given chips (DNA, Marble,
//!   Certificate, Riff-Raff, Cartomancer, Perkeo, Hallucination, 8 Ball,
//!   Vagabond, Superposition, Séance, Sixth Sense, Trading Card, Midas Mask,
//!   Hiker, Diet Cola), the hands and discards of the round (Burglar), the
//!   boss blind (Luchador, Chicot), or the game saved (Mr. Bones);
//! - hand levels (Space Joker, Burnt Joker).
//!
//! Bookkeeping is not an effect: a scaling joker's counter going up (Green
//! Joker, Ride the Bus, Runner, Square, Wee, Lucky Cat, Hologram,
//! Constellation, Glass, Campfire, Caino, Hit the Road, Yorick, Madness,
//! Red Card, Flash, Vampire's ×mult; Ceremonial Dagger's slice), a decaying
//! joker running down (Ice Cream, Seltzer, Popcorn, Ramen, Turtle Bean,
//! Invisible Joker's round count), a reset (Obelisk, Campfire, Hit the Road,
//! Ride the Bus), To Do List's new hand, or a Gros Michel / Cavendish roll.
//! Those jokers trigger when the value they keep scores (their joker-pass
//! effect). An [`Effect`] with only `extra` set is such bookkeeping; the
//! jokers whose `extra` hides a real effect call [`note`] where they act.
//!
//! *For itself*: a Blueprint or Brainstorm that copies the watched joker
//! does not make it trigger; a watched Blueprint or Brainstorm triggers when
//! what it copies has a real effect. The scoring paths credit the joker
//! whose `calculate_joker` call it is (the copier, through a copy chain),
//! and [`note`] the acting joker (`copier`, else the joker itself).
//!
//! Jokers whose effect is passive, a rule of the game while they are held,
//! never return an effect: [`PASSIVE`] lists them, and the curriculum counts
//! them as triggered for every ante they are held at the end of.

use super::effect::Effect;
use crate::card::{Card, Kind};
use crate::data::Joker;
use crate::game::Game;

/// The jokers whose effect is a standing rule of the game while they are
/// held, which never reach a trigger path in the simulator (no
/// `calculate_joker` or dollar-bonus effect): hand rules (Four Fingers,
/// Shortcut, Smeared Joker, Pareidolia, Splash), hand size, hands and
/// discards (Juggler, Drunkard, Troubadour, Merry Andy, Turtle Bean, whose
/// only trigger path runs it down), money rules (Credit Card, To the Moon,
/// Astronomer), the pools and odds (Showman, Oops! All 6s), free rerolls
/// (Chaos the Clown). Also two whose trigger is a standing protection, in
/// the user's list of passive jokers: Chicot (disables every boss blind;
/// its trigger path runs once per boss) and Mr. Bones (insurance; its rare
/// save also triggers it). Blueprint and Brainstorm are not passive: they
/// trigger through what they copy.
pub const PASSIVE: &[Joker] = &[
	Joker::FourFingers,
	Joker::CreditCard,
	Joker::Chaos,
	Joker::Pareidolia,
	Joker::Splash,
	Joker::Shortcut,
	Joker::ToTheMoon,
	Joker::Juggler,
	Joker::Drunkard,
	Joker::Troubadour,
	Joker::Smeared,
	Joker::RingMaster,
	Joker::MerryAndy,
	Joker::Oops,
	Joker::Astronomer,
	Joker::TurtleBean,
	Joker::Chicot,
	Joker::MrBones,
];

/// Whether `j` is in [`PASSIVE`].
#[must_use]
pub fn is_passive(j: Joker) -> bool {
	PASSIVE.contains(&j)
}

/// The joker kind being watched and whether it has triggered.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Watch {
	/// The watched joker; `None` watches nothing.
	pub joker: Option<Joker>,
	/// A watched joker had a real effect since the flag was cleared.
	pub fired: bool,
	/// A watched joker's sale fired its sell ability (Luchador disabling
	/// the boss, Diet Cola's tag, Invisible Joker's copy) since the flag was
	/// cleared.
	pub sell_fired: bool,
}

impl Watch {
	/// A watch of `joker`, nothing fired.
	#[must_use]
	pub fn new(joker: Option<Joker>) -> Watch {
		Watch {
			joker,
			..Watch::default()
		}
	}

	/// Whether `c` is a card of the watched kind.
	#[inline]
	pub(crate) fn watches(self, c: &Card) -> bool {
		self.joker.is_some_and(|j| c.kind == Kind::Joker(j))
	}
}

/// Whether the effect table `e` changes the score, money, cards or hand
/// levels by itself (see the module docs): a non-zero chips or mult, a
/// ×mult other than 1, dollars, retriggers, a level-up, a save, a card
/// destroyed or created, an 8 Ball tarot. `extra` alone is bookkeeping.
#[inline]
pub(crate) fn is_real(e: &Effect) -> bool {
	let nz = |x: Option<f64>| x.is_some_and(|v| v != 0.0);
	let not_one = |x: Option<f64>| x.is_some_and(|v| v != 1.0);
	nz(e.chips)
		|| nz(e.mult)
		|| nz(e.h_mult)
		|| nz(e.chip_mod)
		|| nz(e.mult_mod)
		|| nz(e.dollars)
		|| not_one(e.x_mult)
		|| not_one(e.xmult_mod)
		|| e.repetitions > 0
		|| e.level_up
		|| e.saved
		|| e.remove
		|| e.eight_ball
		|| e.playing_cards_created
}

/// The joker at `actor` had a real effect that its returned table does not
/// show: fires the watch if it is the watched kind.
#[inline]
pub(crate) fn note(g: &mut Game, actor: usize) {
	if g.watch.joker.is_some() && g.watch.watches(&g.areas.jokers[actor]) {
		g.watch.fired = true;
	}
}

/// After the `calculate_joker` call of the joker at `ji` (the top of a copy
/// chain) returned `r`: fires the watch if that joker is watched (`watched`,
/// read before the call) and `r` is a real effect.
#[inline]
pub(crate) fn after_call(g: &mut Game, watched: bool, r: Option<&Effect>) {
	if watched && r.is_some_and(is_real) {
		g.watch.fired = true;
	}
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::card::CardMask;
	use crate::data::{Back, HandType};
	use crate::hand_eval::PokerHands;
	use crate::inject::Inject;
	use crate::joker::{Scoring, ScoringCtx, calc_scoring};
	use crate::run::Stake;

	#[test]
	fn a_blueprint_copying_the_watched_joker_does_not_trigger_it() {
		let mut g = Game::new_run("TRIGGER", Back::Red, Stake::White);
		g.inject(Inject::joker(Joker::Blueprint));
		g.inject(Inject::joker(Joker::Joker));
		g.watch = Watch::new(Some(Joker::Joker));
		let sc = Scoring {
			name: HandType::HighCard,
			hands: PokerHands::default(),
			cards: CardMask::EMPTY,
		};
		let copied = calc_scoring(&mut g, 0, ScoringCtx::Main, &sc);
		assert_eq!(
			copied.and_then(|e| e.mult_mod),
			Some(4.0),
			"Blueprint copies +4 mult"
		);
		assert!(!g.watch.fired);
		calc_scoring(&mut g, 1, ScoringCtx::Main, &sc);
		assert!(g.watch.fired);
	}

	#[test]
	fn bookkeeping_is_not_a_real_effect() {
		assert!(!is_real(&Effect::EXTRA));
		assert!(!is_real(&Effect::NONE));
		assert!(!is_real(&Effect::chip_mod(0.0)));
		assert!(!is_real(&Effect::xmult_mod(1.0)));
		assert!(is_real(&Effect::xmult_mod(3.0)));
		assert!(is_real(&Effect::mult(4.0)));
		assert!(is_real(&Effect {
			repetitions: 1,
			..Effect::NONE
		}));
	}
}
