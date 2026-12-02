//! Building blocks of the scenarios played against Cerulean Bell (the Final
//! Bell boss), which holds one hand card.

use sim::actions::Action;
use sim::data::{Edition, TagKind};
use sim::inject::{Consumable, Inject};
use sim::{Forced, PlayingCard, num};

use crate::command::Command;

/// The commands that bring a new run to its first boss round: `consumables`
/// as Negative cards in this order, then the skips of the first two blinds
/// and the boss's selection. The caller sets the boss and injects any joker
/// first.
#[must_use]
pub fn approach(consumables: &[Consumable]) -> Vec<Command> {
	let injections = consumables.iter().map(|&card| {
		Command::Inject(Inject::Consumable {
			card,
			edition: Some(Edition::Negative),
		})
	});
	let actions = [Action::SkipBlind, Action::SkipBlind, Action::SelectBlind].map(Command::Act);
	injections.chain(actions).collect()
}

/// Using the first consumable on the hand cards `targets`.
#[must_use]
pub fn use_first(targets: &[usize]) -> Action {
	Action::UseConsumable {
		index: 0,
		targets: targets.iter().copied().collect(),
	}
}

/// Moving the hand card `from` to the position `to`.
///
/// # Panics
///
/// If a position does not fit an action's byte.
#[must_use]
pub fn move_hand(from: usize, to: usize) -> Action {
	let [from, to] = [from, to].map(num::byte);
	Action::MoveHand { from, to }
}

/// The positions of the cards of `hand` that are held in a given way.
pub fn held(hand: &[PlayingCard], how: impl Fn(Forced) -> bool) -> Vec<usize> {
	let held = hand.iter().enumerate().filter(|(_, c)| how(c.forced));
	held.map(|(i, _)| i).collect()
}

/// Whether skipping a run's first two blinds, which give the tags `small`
/// and `big`, only gives tags that leave the game at the next blind.
#[must_use]
pub fn quiet_skips(small: Option<TagKind>, big: Option<TagKind>) -> bool {
	let quiet = |tag| {
		matches!(
			tag,
			Some(TagKind::Economy | TagKind::Handy | TagKind::Garbage | TagKind::Skip)
		)
	};
	quiet(small) && quiet(big)
}
