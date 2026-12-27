//! Dominance edits: small changes to a game at a decision point that cannot
//! make the state worse for the player, for building "twin" states that a
//! value function must not rank below the original.
//!
//! An edit changes only the stored value it names; every value the game
//! derives from it (interest at cash out, Bull, Bootstraps, a joker's
//! effect when it scores) is computed from the stored value when it is
//! needed, so the edited game stays consistent.
//!
//! [`scaling`] lists the jokers whose stored counter has a better direction,
//! from their implementation in `joker`:
//! - grows when the joker triggers, more is better: Square, Runner, Wee
//!   and Castle (`ability.chips`); Spare Trousers, Ride the Bus, Green
//!   Joker, Flash Card, Red Card and Ceremonial Dagger (`ability.mult`);
//!   Lucky Cat, Hologram, Constellation, Vampire, Obelisk, Glass Joker,
//!   Madness, Campfire and Yorick (`ability.x_mult`); Canio
//!   (`ability.caino_xmult`); Rocket's payout (`ability.dollars`); Egg's
//!   sell value (`ability.extra_value`); Invisible Joker's rounds held, up
//!   to the 2 that make it sellable for a copy (`ability.invis_rounds`);
//! - runs down, more remaining is better, up to the value the joker starts
//!   with: Ice Cream (`chips`, 100), Popcorn (`mult`, 20), Ramen (`x_mult`,
//!   2) and Seltzer (`extra`, hands left, 10).
//!
//! Not listed: Hit the Road (its ×mult resets at every round's end, so it
//! is 1 at every shop and blind select), Turtle Bean (its counter is hand
//! size already applied to the hand limit), Throwback, Fortune Teller,
//! Steel Joker, Stone Joker, Swashbuckler and the other values derived from
//! the game state, and Loyalty Card (a cycle with no better direction).

use std::{error, fmt};

use crate::card::{Ability, Card};
use crate::data::{HandType, Joker};
use crate::flow::Pricing;
use crate::game::{Area, Game};

/// A dominance edit (see the module docs).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum StateEdit {
	/// `dollars` more money, above 0.
	Money { dollars: f64 },
	/// The joker in joker slot `slot` (from 0) `steps` of its [`scaling`]
	/// steps further in its better direction.
	Scaling { slot: usize, steps: u32 },
	/// One more level of `hand`, as a planet card gives.
	HandLevel { hand: HandType },
}

/// The ability field that holds a scaling joker's counter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScalingField {
	Chips,
	Mult,
	XMult,
	CainoXMult,
	Dollars,
	ExtraValue,
	InvisRounds,
	/// Seltzer's hands left.
	Extra,
}

impl ScalingField {
	/// The field's name in the game's `ability` table.
	#[must_use]
	pub fn name(self) -> &'static str {
		match self {
			ScalingField::Chips => "chips",
			ScalingField::Mult => "mult",
			ScalingField::XMult => "x_mult",
			ScalingField::CainoXMult => "caino_xmult",
			ScalingField::Dollars => "dollars",
			ScalingField::ExtraValue => "extra_value",
			ScalingField::InvisRounds => "invis_rounds",
			ScalingField::Extra => "extra",
		}
	}

	fn get(self, ab: &Ability) -> f64 {
		match self {
			ScalingField::Chips => ab.chips,
			ScalingField::Mult => ab.mult,
			ScalingField::XMult => ab.x_mult,
			ScalingField::CainoXMult => ab.caino_xmult,
			ScalingField::Dollars => ab.dollars,
			ScalingField::ExtraValue => ab.extra_value,
			ScalingField::InvisRounds => ab.invis_rounds,
			ScalingField::Extra => ab.extra,
		}
	}

	fn get_mut(self, ab: &mut Ability) -> &mut f64 {
		match self {
			ScalingField::Chips => &mut ab.chips,
			ScalingField::Mult => &mut ab.mult,
			ScalingField::XMult => &mut ab.x_mult,
			ScalingField::CainoXMult => &mut ab.caino_xmult,
			ScalingField::Dollars => &mut ab.dollars,
			ScalingField::ExtraValue => &mut ab.extra_value,
			ScalingField::InvisRounds => &mut ab.invis_rounds,
			ScalingField::Extra => &mut ab.extra,
		}
	}
}

/// How a joker's counter moves in its better direction: `step` per
/// trigger (or per round), never above `cap`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Scaling {
	pub field: ScalingField,
	pub step: f64,
	pub cap: Option<f64>,
}

/// Every joker [`scaling`] lists, in a stable order.
pub const SCALING_JOKERS: [Joker; 27] = [
	Joker::Square,
	Joker::Runner,
	Joker::Wee,
	Joker::Castle,
	Joker::Trousers,
	Joker::RideTheBus,
	Joker::GreenJoker,
	Joker::Flash,
	Joker::RedCard,
	Joker::Ceremonial,
	Joker::LuckyCat,
	Joker::Hologram,
	Joker::Constellation,
	Joker::Vampire,
	Joker::Obelisk,
	Joker::Glass,
	Joker::Madness,
	Joker::Campfire,
	Joker::Yorick,
	Joker::Caino,
	Joker::Rocket,
	Joker::Egg,
	Joker::Invisible,
	Joker::IceCream,
	Joker::Popcorn,
	Joker::Ramen,
	Joker::Selzer,
];

/// The better direction of `j`'s counter, for the jokers the module docs
/// list; `None` for every other joker.
#[must_use]
pub fn scaling(j: Joker) -> Option<Scaling> {
	use Joker as J;
	use ScalingField as F;
	let up = |field, step| Scaling {
		field,
		step,
		cap: None,
	};
	let capped = |field, step, cap| Scaling {
		field,
		step,
		cap: Some(cap),
	};
	Some(match j {
		J::Square => up(F::Chips, 4.0),
		J::Runner => up(F::Chips, 15.0),
		J::Wee => up(F::Chips, 8.0),
		J::Castle => up(F::Chips, 3.0),
		// (Ceremonial Dagger gains twice the sell value it destroys: $1 at least.)
		J::Trousers | J::Flash | J::Ceremonial => up(F::Mult, 2.0),
		J::RideTheBus | J::GreenJoker => up(F::Mult, 1.0),
		J::RedCard => up(F::Mult, 3.0),
		J::LuckyCat | J::Hologram | J::Campfire => up(F::XMult, 0.25),
		J::Constellation | J::Vampire => up(F::XMult, 0.1),
		J::Obelisk => up(F::XMult, 0.2),
		J::Glass => up(F::XMult, 0.75),
		J::Madness => up(F::XMult, 0.5),
		J::Yorick => up(F::XMult, 1.0),
		J::Caino => up(F::CainoXMult, 1.0),
		J::Rocket => up(F::Dollars, 2.0),
		J::Egg => up(F::ExtraValue, 3.0),
		J::Invisible => capped(F::InvisRounds, 1.0, 2.0),
		J::IceCream => capped(F::Chips, 5.0, 100.0),
		J::Popcorn => capped(F::Mult, 4.0, 20.0),
		J::Ramen => capped(F::XMult, 0.01, 2.0),
		J::Selzer => capped(F::Extra, 1.0, 10.0),
		_ => return None,
	})
}

/// Why an edit does not apply. The game is then unchanged.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum EditError {
	/// A money edit of no more than $0, or not finite.
	NotPositive,
	/// No joker in the slot.
	NoJoker { slot: usize },
	/// The slot's card has no better direction (see [`scaling`]).
	NotScaling { slot: usize },
	/// A scaling edit of 0 steps.
	NoSteps,
	/// The steps would take the counter past the value the joker starts
	/// with.
	PastCap { slot: usize },
}

impl fmt::Display for EditError {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		match *self {
			EditError::NotPositive => write!(f, "a money edit must add a finite amount above $0"),
			EditError::NoJoker { slot } => write!(f, "no joker in slot {slot}"),
			EditError::NotScaling { slot } => {
				write!(f, "the joker in slot {slot} has no better direction")
			}
			EditError::NoSteps => write!(f, "a scaling edit needs at least one step"),
			EditError::PastCap { slot } => {
				write!(f, "the joker in slot {slot} would pass its starting value")
			}
		}
	}
}

impl error::Error for EditError {}

/// Applies `e` to `g` (see [`StateEdit`]).
///
/// # Errors
///
/// Returns why the edit does not apply; `g` is then unchanged.
pub fn apply(g: &mut Game, e: StateEdit) -> Result<(), EditError> {
	match e {
		StateEdit::Money { dollars } => {
			if !dollars.is_finite() || dollars <= 0.0 {
				return Err(EditError::NotPositive);
			}
			g.run.dollars += dollars;
		}
		StateEdit::Scaling { slot, steps } => {
			let discount = g.shop.discount_percent;
			let jokers = &mut g.areas.jokers;
			let card = jokers.get(slot).ok_or(EditError::NoJoker { slot })?;
			let s = card
				.joker()
				.and_then(scaling)
				.ok_or(EditError::NotScaling { slot })?;
			let value = scaled(card, s, steps).map_err(|e| match e {
				Scaled::NoSteps => EditError::NoSteps,
				Scaled::PastCap => EditError::PastCap { slot },
			})?;
			*s.field.get_mut(&mut jokers[slot].ability) = value;
			if s.field == ScalingField::ExtraValue {
				// The sell value follows `extra_value`, as at Egg's round end.
				let pricing = Pricing::new(discount, jokers);
				pricing.set_cost(&mut jokers[slot], Some(Area::Jokers));
			}
		}
		StateEdit::HandLevel { hand } => g.hands.level_up(hand, 1.0),
	}
	Ok(())
}

/// Why [`scaled`] refuses.
enum Scaled {
	NoSteps,
	PastCap,
}

/// The counter of `card` after `steps` steps of `s`.
fn scaled(card: &Card, s: Scaling, steps: u32) -> Result<f64, Scaled> {
	if steps == 0 {
		return Err(Scaled::NoSteps);
	}
	let value = s.field.get(&card.ability) + s.step * f64::from(steps);
	// (Ramen's 0.01 steps leave float noise; 1e-9 keeps 1.99 + 0.01 legal.)
	if s.cap.is_some_and(|cap| value > cap + 1e-9) {
		return Err(Scaled::PastCap);
	}
	Ok(s.cap.map_or(value, |cap| value.min(cap)))
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::Stake;
	use crate::data::{ALL_JOKERS, Back};
	use crate::inject::Inject;

	fn game_with(jokers: &[Joker]) -> Game {
		let mut g = Game::new_run("EDITTEST", Back::Red, Stake::White);
		for &j in jokers {
			g.inject(Inject::joker(j));
		}
		g
	}

	#[test]
	fn money_adds_dollars_only() {
		let mut g = game_with(&[]);
		let before = g.run;
		apply(&mut g, StateEdit::Money { dollars: 5.0 }).expect("$5 is a money edit");
		assert_eq!(g.run.dollars, before.dollars + 5.0);
		assert_eq!(g.run.interest_cap, before.interest_cap);
		assert_eq!(
			apply(&mut g, StateEdit::Money { dollars: 0.0 }),
			Err(EditError::NotPositive)
		);
	}

	#[test]
	fn scaling_moves_the_listed_field() {
		let mut g = game_with(&[Joker::Runner, Joker::Hologram, Joker::Joker]);
		apply(&mut g, StateEdit::Scaling { slot: 0, steps: 2 }).expect("Runner scales");
		assert_eq!(g.areas.jokers[0].ability.chips, 30.0);
		apply(&mut g, StateEdit::Scaling { slot: 1, steps: 1 }).expect("Hologram scales");
		assert_eq!(g.areas.jokers[1].ability.x_mult, 1.25);
		assert_eq!(
			apply(&mut g, StateEdit::Scaling { slot: 2, steps: 1 }),
			Err(EditError::NotScaling { slot: 2 })
		);
		assert_eq!(
			apply(&mut g, StateEdit::Scaling { slot: 7, steps: 1 }),
			Err(EditError::NoJoker { slot: 7 })
		);
	}

	#[test]
	fn decaying_jokers_stop_at_their_start() {
		let mut g = game_with(&[Joker::IceCream, Joker::Ramen]);
		assert_eq!(
			apply(&mut g, StateEdit::Scaling { slot: 0, steps: 1 }),
			Err(EditError::PastCap { slot: 0 })
		);
		g.areas.jokers[0].ability.chips = 90.0;
		apply(&mut g, StateEdit::Scaling { slot: 0, steps: 2 }).expect("90 + 2 x 5 = 100");
		assert_eq!(g.areas.jokers[0].ability.chips, 100.0);
		g.areas.jokers[1].ability.x_mult = 1.9;
		apply(&mut g, StateEdit::Scaling { slot: 1, steps: 10 }).expect("1.9 + 10 x 0.01 = 2");
		assert_eq!(g.areas.jokers[1].ability.x_mult, 2.0);
	}

	#[test]
	fn egg_sell_value_follows_extra_value() {
		let mut g = game_with(&[Joker::Egg]);
		let sell = g.areas.jokers[0].core.sell_cost;
		apply(&mut g, StateEdit::Scaling { slot: 0, steps: 1 }).expect("Egg scales");
		assert_eq!(g.areas.jokers[0].core.sell_cost, sell + 3.0);
	}

	#[test]
	fn hand_level_matches_a_planet() {
		let mut g = game_with(&[]);
		let mut planet = g.hands;
		planet.level_up(HandType::Flush, 1.0);
		apply(&mut g, StateEdit::HandLevel {
			hand: HandType::Flush,
		})
		.expect("levels apply");
		assert_eq!(g.hands, planet);
		assert_eq!(g.hands[HandType::Flush].level, 2.0);
	}

	#[test]
	fn the_list_and_the_table_agree() {
		for j in ALL_JOKERS {
			assert_eq!(scaling(j).is_some(), SCALING_JOKERS.contains(&j), "{j:?}");
		}
		assert!(scaling(Joker::HitTheRoad).is_none());
		assert!(scaling(Joker::TurtleBean).is_none());
	}
}
