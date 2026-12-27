//! The events joker effects queue, and what each does when it runs.

use super::trigger;
use crate::data::{Edition, Enhancement, Seal};
use crate::event::{Blocks, EditionTiming, Event, EventQueue, Trigger};
use crate::flow::Pricing;
use crate::game::{CardSet, Game};
use crate::pools::{NewCard, OwnedArea, RarityRoll};
use crate::rng::Key;
use crate::round::CardDebuff;
use crate::{areas, flow, pools, round};

/// The events joker effects queue. An `...Outer` event is one whose body
/// queues the next event (its `...Inner` one, or the effect itself), as the
/// game's nested `add_event` calls do.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum JokerEvent {
	ChicotOuter,
	ChicotDisable,
	Burglar,
	RiffRaff {
		n: u32,
	},
	CartomancerOuter,
	DaggerSlice {
		dagger: u32,
		victim: u32,
	},
	MarbleStone,
	CertificateCard,
	GlassJokerOuter {
		id: u32,
		n: u32,
	},
	GlassJokerInner {
		id: u32,
		n: u32,
	},
	PerkeoCopy,
	/// A joker eating or melting itself: an event that queues the removal.
	EatenOuter {
		id: u32,
	},
	RemoveJokerLater {
		id: u32,
	},
	/// An event whose body calls `start_dissolve` on a joker.
	DissolveJoker {
		id: u32,
		time_factor: f64,
	},
	/// Vampire's juice event, which clears the card's `vampired` mark.
	Unvampire {
		id: u32,
	},
}

/// Schedules the "eaten/melted" self-destruction of the joker `id`
/// (`G.jokers:remove_card(self); self:remove()` in nested events).
pub(super) fn schedule_self_destruct(events: &mut EventQueue, id: u32) {
	events.push(Event::Joker(JokerEvent::EatenOuter { id }));
}

pub(crate) fn run_event(g: &mut Game, e: JokerEvent) {
	use JokerEvent as E;
	match e {
		E::ChicotOuter => {
			g.events.push(Event::Joker(E::ChicotDisable));
			g.events.status_extra();
		}
		E::ChicotDisable => {
			round::disable_blind(g);
			g.events.delay(0.4);
		}
		E::Burglar => {
			let d = g.round.discards_left;
			g.events.push(Event::EaseDiscard(-d));
			g.events.push(Event::EaseHands(3.0));
			g.events.status_extra();
		}
		E::RiffRaff { n } => {
			for _ in 0..n {
				pools::create_owned(
					g,
					NewCard::joker(RarityRoll::Fixed(0.0), OwnedArea::Jokers, "rif"),
				);
				g.events.materialize(1.0);
				g.areas.joker_buffer = 0.0;
			}
		}
		E::CartomancerOuter => {
			g.events.push(Event::Create(NewCard::new(
				CardSet::Tarot,
				OwnedArea::Consumables,
				"car",
			)));
			g.events.status_extra();
		}
		E::DaggerSlice { dagger, victim } => {
			g.areas.joker_buffer = 0.0;
			let value = g
				.areas
				.jokers
				.iter()
				.find(|c| c.core.id == victim)
				.expect("the sliced joker stays until this event dissolves it")
				.core
				.sell_cost;
			if let Some(d) = g.areas.jokers.iter_mut().find(|c| c.core.id == dagger) {
				d.ability.mult += value * 2.0;
				if value > 0.0 {
					trigger::note_card(&mut g.watch, d);
				}
			}
			g.events.start_dissolve_scaled(victim, 1.6);
		}
		E::MarbleStone => {
			let (suit, rank) = pools::random_front(&mut g.rng, &Key::new_with("marb_fr"));
			let c = flow::make_playing_card(
				&mut g.areas,
				g.run.hands_played,
				g.shop.discount_percent,
				suit,
				rank,
				Enhancement::Stone,
			);
			g.events.materialize(1.0);
			g.areas.play.push(c);
		}
		E::CertificateCard => certificate_card(g),
		E::GlassJokerOuter { id, n } => g.events.push(Event::Joker(E::GlassJokerInner { id, n })),
		E::GlassJokerInner { id, n } => {
			if let Some(c) = g.areas.jokers.iter_mut().find(|c| c.core.id == id) {
				c.ability.x_mult += 0.75 * f64::from(n);
				if n > 0 {
					trigger::note_card(&mut g.watch, c);
				}
			}
		}
		E::PerkeoCopy => perkeo_copy(g),
		E::EatenOuter { id } => g.events.push_event(
			Event::Joker(E::RemoveJokerLater { id }),
			Trigger::After(0.3),
			Blocks::Barrier,
		),
		E::RemoveJokerLater { id } => {
			if let Some(i) = areas::position_of(&g.areas.jokers, id) {
				let c = g.areas.jokers.remove(i);
				flow::remove_owned(g, c);
			}
		}
		E::DissolveJoker { id, time_factor } => g.events.start_dissolve_scaled(id, time_factor),
		E::Unvampire { id } => {
			if let Some(c) = g.areas.playing_cards_mut().find(|c| c.core.id == id) {
				c.vampired = false;
			}
		}
	}
}

/// Body of Perkeo's ending-shop event.
fn perkeo_copy(g: &mut Game) {
	let Some(pick) = areas::pick_card(&mut g.rng, "perkeo", &g.areas.consumables, |_, _| true)
	else {
		return;
	};
	let original = g.areas.consumables[pick];
	let mut c = flow::copy_card(
		&mut g.areas,
		&mut g.history,
		g.shop.discount_percent,
		&g.hands,
		&mut g.rng,
		original,
		// strip_edition=
		false,
	);
	flow::set_edition(
		&mut c,
		Some(Edition::Negative),
		None,
		Pricing::new(g.shop.discount_percent, &g.areas.jokers),
		&mut g.areas.limits,
	);
	g.events
		.edition_fx(Some(Edition::Negative), EditionTiming::Immediate);
	flow::add_to_deck(g, &mut c);
	g.areas.consumables.push(c);
}

/// Certificate: a random playing card with a random seal, into the hand.
fn certificate_card(g: &mut Game) {
	let (suit, rank) = pools::random_front(&mut g.rng, &Key::new_with("cert_fr"));
	let mut c = flow::make_playing_card(
		&mut g.areas,
		g.run.hands_played,
		g.shop.discount_percent,
		suit,
		rank,
		Enhancement::Base,
	);
	let key = Key::new_with("certsl");
	let st = g.rng.random(&key);
	c.seal = Some(if st > 0.75 {
		Seal::Red
	} else if st > 0.5 {
		Seal::Blue
	} else if st > 0.25 {
		Seal::Gold
	} else {
		Seal::Purple
	});
	Pricing::new(g.shop.discount_percent, &g.areas.jokers).set_cost(&mut c, None);
	g.events.materialize(1.0);
	CardDebuff::new(&g.blind, &g.areas.jokers).apply(&mut c);
	g.areas.hand.cards.push(c);
	g.areas.hand.sort();
}
