//! Whether the order of the jokers can change anything before the
//! environment next offers a joker reorder: the rule behind
//! [`BalConfig::reorder_mask`](super::BalConfig::reorder_mask).
//!
//! The rule errs toward "may matter". A reorder it leaves open only costs a
//! step; one it masks where the order matters would take a strategy away.
//! Since every action but a reorder reopens the reorder, the rule only has to
//! cover what the next action does, up to the next decision. What each joker
//! does that depends on places is in [`order_role`].
//!
//! Random picks among the jokers (Madness, Hex, Ankh, Crimson Heart, ...)
//! sort the candidates by card id first, as the game does, so they do not
//! depend on the order unless two jokers share an id.
//!
//! The rule takes the game's chip and mult bonuses as whole numbers whose
//! sums are exact in any order, which they are in every game played from a
//! new run: far below 2^53. A state made by hand with larger or fractional
//! values is outside the rule.

use super::MAX_PICKS;
use crate::card::{Card, PlayingCard};
use crate::data::{Edition, Enhancement, Joker, Rarity};
use crate::game::{Game, State};
use crate::joker::{BlindAct, Money, Op, OrderRole, Pass, Special, order_role};
use crate::num;
use crate::run::Tags;

/// The most jokers one reorder can put in every order: it picks up to
/// [`MAX_PICKS`] of them and keeps the rest after those, in place.
const FULL_REACH: usize = MAX_PICKS + 1;

/// Whether the order of `g`'s jokers may change what the next action does,
/// in a state where a reorder can be offered.
pub(super) fn order_may_matter(g: &Game) -> bool {
	let jokers = &g.areas.jokers;
	if order_matters_anywhere(jokers, g.areas.limits.jokers.limit) {
		return true;
	}
	let st = g.flow.state;
	match st {
		State::SelectingHand => order_matters_in_play(&g.areas.hand.cards, jokers),
		// The shop can lead straight into a boss blind that is selected
		// without a decision.
		State::Shop => order_matters_at_blind(jokers),
		State::BlindSelect => order_matters_at_blind(jokers) || brainstorm_could_copy(jokers),
		_ if st.is_pack() => {
			let open = g.pack.open.expect("a pack state has an open pack");
			brainstorm_could_copy_at_next_pack(&g.tags, jokers)
				|| (open.interrupted != State::Shop
					&& (order_matters_at_blind(jokers) || brainstorm_could_copy(jokers)))
		}
		_ => true,
	}
}

fn role_of(c: &Card) -> OrderRole {
	order_role(joker_of(c))
}

fn joker_of(c: &Card) -> Joker {
	c.joker().expect("the joker area holds only jokers")
}

fn has_special(jokers: &[Card], special: Special) -> bool {
	jokers.iter().any(|c| role_of(c).special == Some(special))
}

/// The cases where the order may matter whatever the next action is: a
/// copy joker, two of one joker or two jokers with one id (positions then
/// pick between them), a face down joker, or as many jokers, or room for
/// them, as one action and one reorder no longer put in every order.
fn order_matters_anywhere(jokers: &[Card], limit: f64) -> bool {
	if jokers.len() >= FULL_REACH || limit > num::float(FULL_REACH) {
		return true;
	}
	jokers.iter().enumerate().any(|(i, c)| {
		let j = joker_of(c);
		c.core.face_down
			|| order_role(j).special == Some(Special::Copies)
			|| jokers[i + 1..]
				.iter()
				.any(|other| joker_of(other) == j || other.core.id == c.core.id)
	})
}

/// Setting a blind: the Ceremonial Dagger slices its right neighbour, and
/// two jokers that act then may change each other's effect (Madness can
/// slice a Burglar or a Cartomancer before it acts).
fn order_matters_at_blind(jokers: &[Card]) -> bool {
	let mut acting = 0;
	for c in jokers {
		match role_of(c).at_blind {
			Some(BlindAct::SlicesRight) => return true,
			Some(BlindAct::Acts | BlindAct::ActsWhenCopied) => acting += 1,
			None => {}
		}
	}
	acting >= 2
}

/// A joker the next action creates (a pack pick, Wraith, Judgement) lands
/// rightmost. A Brainstorm then copies the leftmost joker's effect when a
/// boss blind is selected right after, without a decision: as the blind
/// is set, and as its first hand is drawn.
fn brainstorm_could_copy(jokers: &[Card]) -> bool {
	jokers.iter().any(|c| {
		let role = role_of(c);
		role.at_blind == Some(BlindAct::ActsWhenCopied)
			|| role.special == Some(Special::ActsAtFirstDraw)
	})
}

/// Closing a pack opens the next one a held tag gives, without a decision,
/// and a Brainstorm the last pick created copies the leftmost joker's
/// effect there.
fn brainstorm_could_copy_at_next_pack(tags: &Tags, jokers: &[Card]) -> bool {
	tags.blind_choice_pending() && has_special(jokers, Special::ActsAtPackOpen)
}

/// The mult operations of one scoring pass.
#[derive(Clone, Copy, Default)]
struct PassOps {
	add: u32,
	mul: u32,
}

impl PassOps {
	fn count(&mut self, op: Op) {
		match op {
			Op::Add => self.add += 1,
			Op::Mul => self.mul += 1,
		}
	}

	/// `scaled`: something may have multiplied the mult by the time these
	/// operations happen. Until then it is a whole number and additions are
	/// exact in any order; after, two of them can round differently.
	fn order_matters(self, scaled: bool) -> bool {
		(self.add > 0 && self.mul > 0) || self.mul >= 2 || (scaled && self.add >= 2)
	}
}

/// Playing cards of `hand`: mult operations of one pass that do not commute,
/// jokers that change the played cards one after another or before another
/// reads them, a payout the joker pass reads, consumables competing for the
/// room, or odds that change between two jokers of the round's end. Discards,
/// consumables and sales leave nothing that depends on the order.
fn order_matters_in_play(hand: &[PlayingCard], jokers: &[Card]) -> bool {
	let baseball = has_special(jokers, Special::BoostsUncommon);
	let [mut played, mut held, mut main] = [PassOps::default(); 3];
	let (mut edits, mut creators, mut pays, mut reads) = (0, 0, false, false);
	for c in jokers {
		let j = joker_of(c);
		let r = order_role(j);
		if let Some((pass, op)) = r.mult {
			let ops: &mut PassOps = match pass {
				Pass::Played => &mut played,
				Pass::Held => &mut held,
				Pass::Main => &mut main,
			};
			ops.count(op);
		}
		match c.core.edition {
			Some(Edition::Holo) => main.count(Op::Add),
			Some(Edition::Polychrome) => main.count(Op::Mul),
			Some(Edition::Foil | Edition::Negative) | None => {}
		}
		// The joker pass multiplies by any joker's grown x_mult.
		if c.ability.x_mult > 1.0 && r.mult != Some((Pass::Main, Op::Mul)) {
			main.count(Op::Mul);
		}
		if baseball && j.rarity() == Rarity::Uncommon {
			main.count(Op::Mul);
		}
		edits += u32::from(r.special == Some(Special::EditsPlayed));
		creators += u32::from(r.special == Some(Special::CreatesConsumable));
		pays |= r.money == Some(Money::Pays);
		reads |= r.money == Some(Money::Reads);
	}
	// The cards multiply the mult too: a Glass or Polychrome card when it
	// scores, a Steel card held in hand. A face down card may be any of them.
	let scaled_played = hand.iter().any(|c| {
		c.core.face_down
			|| c.enhancement == Enhancement::Glass
			|| c.core.edition == Some(Edition::Polychrome)
	});
	let scaled_held =
		scaled_played || played.mul > 0 || hand.iter().any(|c| c.enhancement == Enhancement::Steel);
	let scaled_main = scaled_held || held.mul > 0;
	played.order_matters(scaled_played)
		|| held.order_matters(scaled_held)
		|| main.order_matters(scaled_main)
		|| edits >= 2
		|| (edits >= 1 && has_special(jokers, Special::ReadsPlayed))
		|| creators >= 2
		|| (pays && reads)
		|| (has_special(jokers, Special::DoublesOdds)
			&& has_special(jokers, Special::RollsAtRoundEnd))
}
