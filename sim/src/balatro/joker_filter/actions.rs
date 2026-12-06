//! The trigger rules of the actions other than plays: discards (also The
//! Hook's), consumable uses, sales and added playing cards.

use super::context::{Actor, Ctx, count};
use crate::card::{Card, Kind};
use crate::data::{Joker, Spectral, Tarot};
use crate::num;

/// Whether discarding the hand cards `s` triggers the joker in `slot`.
pub(super) fn discard_fires(cx: &Ctx<'_>, slot: usize, s: u64) -> bool {
	let Some(a) = cx.actor(slot) else {
		return false;
	};
	// Burnt Joker levels up the first discard's hand (not The Hook's).
	if a.kind == Joker::Burnt && cx.g.round.discards_used <= 0.0 && s != 0 {
		return true;
	}
	discard_card_rules(cx, a, s)
}

/// Whether the joker `a` could trigger on some discard: a necessary
/// condition.
pub(super) fn discard_possible(cx: &Ctx<'_>, a: Actor) -> bool {
	use Joker as J;
	let first = cx.g.round.discards_used <= 0.0;
	match a.kind {
		J::Burnt => first,
		J::Trading => !a.bp && first,
		J::Caino => !a.bp && first && cx.has_trading && cx.m.face != 0,
		J::Glass => !a.bp && first && cx.has_trading && cx.m.glass != 0,
		J::Castle => !a.bp && cx.castle != 0,
		J::Mail => cx.mail != 0,
		J::HitTheRoad => !a.bp && cx.m.rank[11] & !cx.debuff != 0,
		J::Faceless => count(cx.m.face) >= 3,
		J::Yorick => {
			let cards = num::float(count(cx.all).min(5));
			!a.bp && cards >= cx.ability(a).yorick_discards.max(1.0)
		}
		_ => false,
	}
}

/// The `context.discard` rules for the discarded cards `s` (by the player or
/// by The Hook), and the cards Trading Card destroys (Canio's faces, Glass
/// Joker's glass).
pub(super) fn discard_card_rules(cx: &Ctx<'_>, a: Actor, s: u64) -> bool {
	use Joker as J;
	let n = count(s);
	let first = cx.g.round.discards_used <= 0.0;
	let trading = cx.has_trading && first && n == 1;
	match a.kind {
		J::Trading if !a.bp => first && n == 1,
		J::Castle if !a.bp => s & cx.castle != 0,
		J::Mail => s & cx.mail != 0,
		J::HitTheRoad if !a.bp => s & cx.m.rank[11] & !cx.debuff != 0,
		J::Faceless => count(s & cx.m.face) >= 3,
		J::Yorick if !a.bp => num::float(n) >= cx.ability(a).yorick_discards.max(1.0),
		J::Caino if !a.bp => trading && s & cx.m.face != 0,
		J::Glass if !a.bp => trading && s & cx.m.glass != 0,
		_ => false,
	}
}

/// Whether using `card` (a consumable) with the hand cards `targets`
/// triggers the joker in `slot`.
pub(super) fn use_fires(cx: &Ctx<'_>, slot: usize, card: &Card, targets: u64) -> bool {
	use Joker as J;
	let Some(a) = cx.actor(slot) else {
		return false;
	};
	let hanged = card.kind == Kind::Tarot(Tarot::HangedMan);
	let creator = matches!(
		card.kind,
		Kind::Spectral(Spectral::Familiar | Spectral::Grim | Spectral::Incantation)
	);
	let destroyer = creator || card.kind == Kind::Spectral(Spectral::Immolate);
	match a.kind {
		J::Constellation if !a.bp => matches!(card.kind, Kind::Planet(_)),
		J::Glass if !a.bp => hanged && targets & cx.m.glass != 0,
		J::Caino if !a.bp => (hanged && targets & cx.m.face != 0) || (destroyer && cx.m.face != 0),
		J::Hologram if !a.bp && !cx.sliced(a) => {
			card.kind == Kind::Spectral(Spectral::Cryptid) || creator
		}
		J::Oops => !a.bp && cx.oops_held && card.kind == Kind::Tarot(Tarot::WheelOfFortune),
		_ => false,
	}
}

/// Whether the joker `a` reacts to some consumable use at all.
pub(super) fn use_possible(cx: &Ctx<'_>, a: Actor) -> bool {
	match a.kind {
		Joker::Constellation | Joker::Glass | Joker::Caino | Joker::Hologram => !a.bp,
		Joker::Oops => !a.bp && cx.oops_held,
		_ => false,
	}
}

/// Whether the use of a consumable with the hand cards as targets can
/// trigger a joker: The Hanged Man (Canio, Glass Joker), Cryptid (Hologram).
pub(super) fn targets_matter(card: &Card) -> bool {
	matches!(
		card.kind,
		Kind::Tarot(Tarot::HangedMan) | Kind::Spectral(Spectral::Cryptid)
	)
}

/// Whether selling the joker in slot `sold` triggers the joker in `slot`.
pub(super) fn sell_joker_fires(cx: &Ctx<'_>, slot: usize, sold: usize) -> bool {
	use Joker as J;
	if slot != sold {
		return sell_other_fires(cx, slot);
	}
	let g = cx.g;
	let Some(a) = cx.actor(slot) else {
		return false;
	};
	match a.kind {
		J::Luchador => !g.blind.disabled && g.blind.is_boss(),
		J::DietCola => true,
		J::Invisible => {
			!a.bp
				&& cx.ability(a).invis_rounds >= 2.0
				&& num::float(g.areas.jokers.len()) <= g.areas.limits.jokers.limit
				&& g.areas.jokers.len() > 1
		}
		_ => false,
	}
}

/// Whether selling a card other than the joker in `slot` triggers it:
/// Campfire.
pub(super) fn sell_other_fires(cx: &Ctx<'_>, slot: usize) -> bool {
	cx.actor(slot)
		.is_some_and(|a| a.kind == Joker::Campfire && !a.bp)
}

/// Whether the joker `a` may trigger on a sale: Luchador, Diet Cola and
/// Invisible Joker (selling themselves), Campfire.
pub(super) fn sell_possible(a: Actor) -> bool {
	matches!(
		a.kind,
		Joker::Luchador | Joker::DietCola | Joker::Invisible | Joker::Campfire
	)
}

/// Whether adding a playing card to the deck (a Standard pack pick, a shop
/// playing card) triggers the joker in `slot`: Hologram.
pub(super) fn add_card_fires(cx: &Ctx<'_>, slot: usize) -> bool {
	cx.actor(slot)
		.is_some_and(|a| a.kind == Joker::Hologram && !a.bp && !cx.sliced(a))
}
