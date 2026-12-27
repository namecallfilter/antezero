//! Joker contexts outside hand scoring: shop, packs, selling, blind setup,
//! discards and the end of the round.
//!
//! A joker reacts to a context in one `match` arm, as in [`super::scoring`].
//! What a joker does when it is gained or lost (`add_to_deck` /
//! `remove_from_deck`) is in `flow`.

use super::calculate::calc_jokers;
use super::effect::{Discarded, Effect, LifecycleCtx, queue_consumable};
use super::event::{JokerEvent, schedule_self_destruct};
use super::trigger::{note, note_roll};
use crate::areas::Pile;
use crate::card::{Card, Kind, SuitTest};
use crate::data::{Edition, Joker, Rank, TagKind, Tarot};
use crate::event::{Draw, Event, EventQueue};
use crate::flow::{Pricing, YORICK_DISCARDS};
use crate::game::{Area, Areas, CardSet, Game};
use crate::rng::Key;
use crate::round::Round;
use crate::run::TagEvent;
use crate::{areas, flow, num, round};

/// `Card:calculate_joker` for the contexts outside hand scoring; returns
/// the effect to show, if any. `copier` is the Blueprint or Brainstorm the
/// joker's logic runs for, if it is being copied.
pub(super) fn calculate(
	g: &mut Game, ji: usize, j: Joker, ctx: LifecycleCtx, copier: Option<usize>,
) -> Option<Effect> {
	use Joker as J;
	let blueprinted = copier.is_some();
	// The joker acting: a copier acts for the joker it copies.
	let actor = copier.unwrap_or(ji);
	match (ctx, j) {
		(LifecycleCtx::OpenBooster, J::Hallucination) if g.areas.consumable_room_after_queued() => {
			let key = g.run.key_ante("halu");
			if g.rng.random(&key) < g.run.probabilities / 2.0 {
				queue_consumable(&mut g.areas, &mut g.events, CardSet::Tarot, "hal");
				g.events.status_extra();
				note_roll(g, actor);
			}
		}
		(LifecycleCtx::SellingSelf, _) => sell_self(g, ji, j, copier),
		(LifecycleCtx::SellingCard, J::Campfire) if !blueprinted => {
			g.areas.jokers[ji].ability.x_mult += 0.25;
			g.events.push(Event::StatusLater(0.75));
		}
		(LifecycleCtx::RerollShop, J::Flash) if !blueprinted => {
			g.areas.jokers[ji].ability.mult += 2.0;
			g.events.push(Event::StatusLater(0.75));
		}
		(LifecycleCtx::EndingShop, J::Perkeo) if !g.areas.consumables.is_empty() => {
			g.events.push(Event::Joker(JokerEvent::PerkeoCopy));
			g.events.status_extra();
			note(g, actor);
		}
		(LifecycleCtx::SkipBlind, J::Throwback) if !blueprinted => {
			g.events.push(Event::StatusLater(0.75));
			note(g, ji);
		}
		(LifecycleCtx::SkippingBooster, J::RedCard) if !blueprinted => {
			g.areas.jokers[ji].ability.mult += 3.0;
			g.events.push(Event::StatusLater(0.45));
		}
		(LifecycleCtx::PlayingCardAdded { n }, J::Hologram)
			if !g.areas.jokers[ji].getting_sliced && !blueprinted && n > 0 =>
		{
			g.areas.jokers[ji].ability.x_mult += num::float(n) * 0.25;
			g.events.status_extra();
		}
		(LifecycleCtx::FirstHandDrawn, J::Certificate) => {
			g.events.push(Event::Joker(JokerEvent::CertificateCard));
			calc_jokers(g, LifecycleCtx::PlayingCardAdded { n: 1 });
			note(g, actor);
		}
		(LifecycleCtx::SettingBlind { boss }, _) if !g.areas.jokers[ji].getting_sliced => {
			setting_blind(g, ji, j, boss, copier);
		}
		(LifecycleCtx::RemovePlayingCards { faces, .. }, J::Caino) if !blueprinted && faces > 0 => {
			g.areas.jokers[ji].ability.caino_xmult += num::float(faces) * 1.0;
			g.events.push(Event::StatusLater(0.75));
		}
		(LifecycleCtx::RemovePlayingCards { glass, .. }, J::Glass) if !blueprinted && glass > 0 => {
			g.events.push(Event::Joker(JokerEvent::GlassJokerOuter {
				id: g.areas.jokers[ji].core.id,
				n: num::index32(glass),
			}));
		}
		(LifecycleCtx::UsingConsumeable { kind, hanged_glass }, _) if !blueprinted => {
			using_consumable(
				&mut g.areas.jokers,
				&mut g.events,
				ji,
				j,
				kind,
				hanged_glass,
			);
		}
		(
			LifecycleCtx::PreDiscard {
				hook: false,
				burnt_hand: Some(hand),
			},
			J::Burnt,
		) if g.round.discards_used <= 0.0 => {
			g.events.status_extra();
			g.events.hand_text(0.3);
			flow::level_up_hand(&mut g.hands, &mut g.events, hand, 1.0);
			g.events.hand_text(0.0);
			note(g, actor);
		}
		(LifecycleCtx::Discard(d), _) => {
			let (r, paid) = discard(&mut g.areas, &g.round, &mut g.events, ji, j, blueprinted, d);
			if paid {
				note(g, actor);
			}
			return r;
		}
		(LifecycleCtx::EndOfRound { game_over }, _) if !blueprinted => {
			return end_of_round(g, ji, j, game_over);
		}
		(LifecycleCtx::EndOfRoundRepetition { effects: true }, J::Mime) => {
			return Some(Effect {
				repetitions: 1,
				..Effect::NONE
			});
		}
		// No other joker reacts in these contexts.
		_ => {}
	}
	None
}

/// `context.selling_self`, and the watch's note of a sell ability that
/// fired.
fn sell_self(g: &mut Game, ji: usize, j: Joker, copier: Option<usize>) {
	if selling_self(g, ji, j, copier.is_some()) {
		let actor = copier.unwrap_or(ji);
		note(g, actor);
		if g.watch.watches(&g.areas.jokers[actor]) {
			g.watch.sell_fired = true;
		}
	}
}

/// `context.selling_self`; returns whether the sale fired the joker's sell
/// ability: Luchador disabled a boss blind, Diet Cola made a Double Tag,
/// Invisible Joker copied a joker.
fn selling_self(g: &mut Game, ji: usize, j: Joker, blueprinted: bool) -> bool {
	match j {
		Joker::Luchador if !g.blind.disabled && g.blind.is_boss() => {
			g.events.status_extra();
			round::disable_blind(g);
			true
		}
		Joker::DietCola => {
			g.events.push(Event::Tag(TagEvent::Add {
				kind: TagKind::Double,
				orbital: None,
			}));
			true
		}
		Joker::Invisible if g.areas.jokers[ji].ability.invis_rounds >= 2.0 && !blueprinted => {
			g.events.status_extra();
			let others = |i, _: &Card| i != ji;
			if num::float(g.areas.jokers.len()) <= g.areas.limits.jokers.limit
				&& let Some(pick) =
					areas::pick_card(&mut g.rng, "invisible", &g.areas.jokers, others)
			{
				let strip = g.areas.jokers[pick].core.edition == Some(Edition::Negative);
				let original = g.areas.jokers[pick];
				let mut c = flow::copy_card(
					&mut g.areas,
					&mut g.history,
					g.shop.discount_percent,
					&g.hands,
					&mut g.rng,
					original,
					strip,
				);
				if c.is_joker(Joker::Invisible) {
					c.ability.invis_rounds = 0.0;
				}
				flow::add_to_deck(g, &mut c);
				g.areas.jokers.push(c);
				return true;
			}
			false
		}
		_ => false,
	}
}

/// `context.setting_blind` for a joker that is not being sliced. Most
/// effects also need the acting joker (`copier`, else the joker itself) to
/// be intact.
fn setting_blind(g: &mut Game, ji: usize, j: Joker, boss: bool, copier: Option<usize>) {
	use Joker as J;
	let blueprinted = copier.is_some();
	let actor = copier.unwrap_or(ji);
	let actor_intact = !g.areas.jokers[actor].getting_sliced;
	match j {
		J::Chicot if !blueprinted && boss => {
			g.events.push(Event::Joker(JokerEvent::ChicotOuter));
			note(g, actor);
		}
		J::Madness if !blueprinted && !boss => {
			g.areas.jokers[ji].ability.x_mult += 0.5;
			let victims = |i, c: &Card| i != ji && !c.ability.eternal() && !c.getting_sliced;
			// The victim is drawn even when the Madness is being sliced itself.
			if let Some(pick) = areas::pick_card(&mut g.rng, "madness", &g.areas.jokers, victims)
				&& actor_intact
			{
				g.areas.jokers[pick].getting_sliced = true;
				let id = g.areas.jokers[pick].core.id;
				g.events.push(Event::Joker(JokerEvent::DissolveJoker {
					id,
					time_factor: 1.6,
				}));
			}
			if actor_intact {
				g.events.status_extra();
			}
		}
		J::Burglar if actor_intact => {
			g.events.push(Event::Joker(JokerEvent::Burglar));
			note(g, actor);
		}
		J::RiffRaff
			if actor_intact
				&& (num::float(g.areas.jokers.len()) + g.areas.joker_buffer)
					< g.areas.limits.jokers.limit =>
		{
			let n = 2f64.min(
				g.areas.limits.jokers.limit
					- (num::float(g.areas.jokers.len()) + g.areas.joker_buffer),
			);
			g.areas.joker_buffer += n;
			g.events.push(Event::Joker(JokerEvent::RiffRaff {
				n: num::index32(num::trunc(n)),
			}));
			g.events.status_extra();
			note(g, actor);
		}
		J::Cartomancer if actor_intact && g.areas.consumable_room_after_queued() => {
			g.areas.consumable_buffer += 1.0;
			g.events.push(Event::Joker(JokerEvent::CartomancerOuter));
			note(g, actor);
		}
		J::Ceremonial
			if !blueprinted
				&& ji + 1 < g.areas.jokers.len()
				&& !g.areas.jokers[ji + 1].ability.eternal()
				&& !g.areas.jokers[ji + 1].getting_sliced =>
		{
			g.areas.jokers[ji + 1].getting_sliced = true;
			g.areas.joker_buffer -= 1.0;
			let me = g.areas.jokers[ji].core.id;
			let victim = g.areas.jokers[ji + 1].core.id;
			g.events
				.push(Event::Joker(JokerEvent::DaggerSlice { dagger: me, victim }));
			g.events.status_extra();
		}
		J::Marble if actor_intact => {
			g.events.push(Event::Joker(JokerEvent::MarbleStone));
			g.events.status_extra();
			// G.deck.config.card_limit + 1 (no game effect here)
			g.events.push(Event::Wait);
			g.events.draw(Draw::next(Pile::Play, Pile::Deck), 0.1);
			calc_jokers(g, LifecycleCtx::PlayingCardAdded { n: 1 });
			note(g, actor);
		}
		_ => {}
	}
}

/// `context.using_consumeable` for a joker acting for itself.
fn using_consumable(
	jokers: &mut [Card], events: &mut EventQueue, ji: usize, j: Joker, kind: Kind,
	hanged_glass: usize,
) {
	match j {
		Joker::Glass if kind == Kind::Tarot(Tarot::HangedMan) && hanged_glass > 0 => {
			jokers[ji].ability.x_mult += 0.75 * num::float(hanged_glass);
			events.push(Event::StatusLater(0.75));
		}
		Joker::FortuneTeller if matches!(kind, Kind::Tarot(_)) => {
			events.push(Event::StatusLater(0.75));
		}
		Joker::Constellation if matches!(kind, Kind::Planet(_)) => {
			jokers[ji].ability.x_mult += 0.1;
			events.push(Event::StatusLater(0.75));
		}
		_ => {}
	}
}

/// `context.discard`, once per discarded card. The flag: the joker paid
/// money that its returned table does not show (Mail-In Rebate, Faceless
/// Joker).
fn discard(
	areas: &mut Areas, round: &Round, events: &mut EventQueue, ji: usize, j: Joker,
	blueprinted: bool, d: Discarded,
) -> (Option<Effect>, bool) {
	let faceless = j == Joker::Faceless && d.other == d.last && d.full_faces >= 3;
	let r = discard_effect(areas, round, events, ji, j, blueprinted, d);
	let paid = faceless || (j == Joker::Mail && r.is_some());
	(r, paid)
}

/// [`discard`]'s effect table.
fn discard_effect(
	areas: &mut Areas, round: &Round, events: &mut EventQueue, ji: usize, j: Joker,
	blueprinted: bool, d: Discarded,
) -> Option<Effect> {
	use Joker as J;
	let ab = areas.jokers[ji].ability;
	let oc = &areas.hand.cards[d.other];
	match j {
		J::Ramen if !blueprinted => {
			if ab.x_mult - 0.01 <= 1.0 {
				schedule_self_destruct(events, areas.jokers[ji].core.id);
				Some(Effect::EXTRA)
			} else {
				areas.jokers[ji].ability.x_mult -= 0.01;
				Some(Effect {
					extra: true,
					delay: Some(0.2),
					..Effect::NONE
				})
			}
		}
		J::Yorick if !blueprinted => {
			let yorick = &mut areas.jokers[ji].ability;
			if yorick.yorick_discards <= 1.0 {
				yorick.yorick_discards = YORICK_DISCARDS;
				yorick.x_mult += 1.0;
				Some(Effect {
					extra: true,
					delay: Some(0.2),
					..Effect::NONE
				})
			} else {
				yorick.yorick_discards -= 1.0;
				None
			}
		}
		J::Trading if !blueprinted && round.discards_used <= 0.0 && d.n_full == 1 => {
			events.push(Event::EaseDollars(3.0));
			Some(Effect {
				remove: true,
				delay: Some(0.45),
				..Effect::NONE
			})
		}
		J::Castle
			if !oc.core.debuff
				&& oc.is_suit(round.castle_suit, SuitTest::Scoring, areas.smeared())
				&& !blueprinted =>
		{
			areas.jokers[ji].ability.chips += 3.0;
			Some(Effect::EXTRA)
		}
		J::Mail if !oc.core.debuff && oc.effective_rank() == Some(round.mail_rank.rank) => {
			// It eases its dollars itself: the table it returns pays none.
			events.push(Event::EaseDollars(5.0));
			Some(Effect::NONE)
		}
		J::HitTheRoad if !oc.core.debuff && oc.has_rank(Rank::Jack) && !blueprinted => {
			areas.jokers[ji].ability.x_mult += 0.5;
			Some(Effect {
				extra: true,
				delay: Some(0.45),
				..Effect::NONE
			})
		}
		J::GreenJoker if !blueprinted && d.other == d.last => {
			let m = (ab.mult - 1.0).max(0.0);
			areas.jokers[ji].ability.mult = m;
			(m != ab.mult).then_some(Effect::EXTRA)
		}
		J::Faceless if d.other == d.last && d.full_faces >= 3 => {
			events.push(Event::DollarsStatus {
				dollars: 5.0,
				delay: 0.45,
			});
			None
		}
		_ => None,
	}
}

/// `context.end_of_round` for a joker acting for itself.
fn end_of_round(g: &mut Game, ji: usize, j: Joker, game_over: bool) -> Option<Effect> {
	use Joker as J;
	let ab = g.areas.jokers[ji].ability;
	let boss = g.blind.is_boss();
	match j {
		J::Campfire if boss && ab.x_mult > 1.0 => g.areas.jokers[ji].ability.x_mult = 1.0,
		J::Rocket if boss => g.areas.jokers[ji].ability.dollars += 2.0,
		J::TurtleBean => {
			if ab.extra - 1.0 <= 0.0 {
				schedule_self_destruct(&mut g.events, g.areas.jokers[ji].core.id);
			} else {
				g.areas.jokers[ji].ability.extra -= 1.0;
				flow::change_hand_size(&mut g.events, -1.0);
			}
		}
		J::Invisible => g.areas.jokers[ji].ability.invis_rounds += 1.0,
		J::Popcorn => {
			if ab.mult - 4.0 <= 0.0 {
				schedule_self_destruct(&mut g.events, g.areas.jokers[ji].core.id);
			} else {
				g.areas.jokers[ji].ability.mult -= 4.0;
			}
		}
		J::TodoList => {
			let hand = g.hands.random_visible(&mut g.rng, "to_do", ab.to_do);
			g.areas.jokers[ji].ability.to_do = Some(hand);
		}
		J::Egg => {
			g.areas.jokers[ji].ability.extra_value += 3.0;
			Pricing::new(g.shop.discount_percent, &g.areas.jokers)
				.set_cost(&mut g.areas.jokers[ji], Some(Area::Jokers));
			note(g, ji);
		}
		J::Gift => {
			let pricing = Pricing::new(g.shop.discount_percent, &g.areas.jokers);
			for (cards, area) in [
				(&mut g.areas.jokers, Area::Jokers),
				(&mut g.areas.consumables, Area::Consumables),
			] {
				for c in cards {
					c.ability.extra_value += 1.0;
					pricing.set_cost(c, Some(area));
				}
			}
			note(g, ji);
		}
		J::HitTheRoad if ab.x_mult > 1.0 => g.areas.jokers[ji].ability.x_mult = 1.0,
		J::GrosMichel | J::Cavendish => {
			let (key, odds) = if j == J::Cavendish {
				("cavendish", 1000.0)
			} else {
				("gros_michel", 6.0)
			};
			let key = Key::new_with(key);
			if g.rng.random(&key) < g.run.probabilities / odds {
				schedule_self_destruct(&mut g.events, g.areas.jokers[ji].core.id);
				if j == J::GrosMichel {
					g.history.gros_michel_extinct = true;
				}
			}
		}
		J::MrBones if game_over && g.round.chips / g.blind.chips >= 0.25 => {
			let id = g.areas.jokers[ji].core.id;
			g.events.push(Event::Joker(JokerEvent::DissolveJoker {
				id,
				time_factor: 1.0,
			}));
			return Some(Effect {
				saved: true,
				..Effect::NONE
			});
		}
		_ => return None,
	}
	Some(Effect::EXTRA)
}
