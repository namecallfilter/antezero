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
//! - hand levels (Space Joker, Burnt Joker);
//! - **a scale-up**: the value a scaling joker keeps on itself going up
//!   (see [`stored`] for the list), whether or not it scores this ante;
//! - **a lucky roll, for Oops! All 6s**: see [`oops_roll`].
//!
//! Losses, resets and decay are not triggers: Ice Cream, Seltzer, Popcorn,
//! Ramen and Turtle Bean running down, Green Joker's discard loss, the
//! resets of Ride the Bus, Obelisk, Campfire and Hit the Road, Invisible
//! Joker's round count and Loyalty Card's countdown, To Do List's new hand,
//! a Gros Michel / Cavendish roll. An [`Effect`] with only `extra` set is
//! such bookkeeping; the jokers whose `extra` hides a real effect call
//! [`note`] where they act. A scale-up is read off the joker's [`stored`]
//! value before and after each of its own `calculate_joker` calls, plus
//! three hooks for scale-ups that land outside one: Ceremonial Dagger's
//! slice and Glass Joker's shattered glass (both events), and Throwback's
//! skip (its ×mult is derived from the skip count).
//!
//! **Resets** (for `target_reset_penalty`): the watched joker losing the
//! value it built because of what the player chose to do, in
//! [`resets_on_choice`]: Ride the Bus (a face card scored), Obelisk (the
//! most played hand played), and Green Joker when a discard takes its +mult
//! from positive to 0 (one discard costs 1 mult, so only the loss of the
//! last point of a built value counts as its reset). Not resets: the
//! round's or boss's own resets (Hit the Road, Campfire, To Do List), which
//! the player cannot avoid, decay, and a Green Joker discard that leaves
//! mult above 0. A reset is counted for the joker itself, never through a
//! Blueprint or Brainstorm (copies do not scale or reset).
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
use crate::data::{ALL_JOKERS, HandType, Joker, Joker as J};
use crate::game::Game;
use crate::hand_eval::PokerHands;

/// The jokers whose effect is a standing rule of the game while they are
/// held, which never reach a trigger path in the simulator (no
/// `calculate_joker` or dollar-bonus effect): hand rules (Smeared Joker,
/// Pareidolia, Splash), hand size, hands and discards (Juggler, Drunkard,
/// Troubadour, Merry Andy, Turtle Bean, whose only trigger path runs it
/// down), money rules (Credit Card, To the Moon, Astronomer), the pools
/// (Showman), free rerolls (Chaos the Clown). Also two whose trigger is a
/// standing protection, in the user's list of passive jokers: Chicot
/// (disables every boss blind; its trigger path runs once per boss) and
/// Mr. Bones (insurance; its rare save also triggers it). Blueprint and
/// Brainstorm are not passive: they trigger through what they copy.
/// Oops! All 6s is not passive either: it triggers on the lucky rolls it
/// helps ([`oops_roll`]). Shortcut and Four Fingers are not passive either:
/// they trigger on Straight / Straight-or-Flush plays ([`hand_rule_trigger`]).
pub const PASSIVE: &[Joker] = &[
	Joker::CreditCard,
	Joker::Chaos,
	Joker::Pareidolia,
	Joker::Splash,
	Joker::ToTheMoon,
	Joker::Juggler,
	Joker::Drunkard,
	Joker::Troubadour,
	Joker::Smeared,
	Joker::RingMaster,
	Joker::MerryAndy,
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

/// A set of joker kinds, by [`Joker::index`]: a fixed bit set, no
/// allocation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct JokerBits([u64; 3]);

impl JokerBits {
	/// Adds `j`.
	#[inline]
	pub fn insert(&mut self, j: Joker) {
		let i = j.index();
		self.0[i / 64] |= 1 << (i % 64);
	}

	/// Whether `j` is in the set.
	#[inline]
	#[must_use]
	pub fn contains(self, j: Joker) -> bool {
		let i = j.index();
		self.0[i / 64] & (1 << (i % 64)) != 0
	}

	/// Whether the set is empty.
	#[inline]
	#[must_use]
	pub fn is_empty(self) -> bool {
		self.0 == [0; 3]
	}

	/// The union of the two sets.
	#[inline]
	#[must_use]
	pub fn union(self, other: JokerBits) -> JokerBits {
		JokerBits([
			self.0[0] | other.0[0],
			self.0[1] | other.0[1],
			self.0[2] | other.0[2],
		])
	}

	/// The kinds in the set, by [`Joker::index`].
	pub fn iter(self) -> impl Iterator<Item = Joker> {
		ALL_JOKERS.into_iter().filter(move |&j| self.contains(j))
	}
}

/// The joker kind being watched and whether it has triggered.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Watch {
	/// The watched joker; `None` watches nothing.
	pub joker: Option<Joker>,
	/// A watched joker had a real effect since the flag was cleared.
	pub fired: bool,
	/// A watched joker's built value was reset by the player's choice
	/// ([`resets_on_choice`]) since the flag was cleared.
	pub reset: bool,
	/// A watched joker's sale fired its sell ability (Luchador disabling
	/// the boss, Diet Cola's tag, Invisible Joker's copy) since the flag was
	/// cleared.
	pub sell_fired: bool,
	/// The Soul with card id `.0` makes the legendary `.1`, plain, drawing
	/// nothing from the game's streams: the curriculum's spawn of a
	/// legendary target (`balatro::target`). Taken when that card is used.
	pub soul: Option<(u32, Joker)>,
	/// Every joker kind is watched as well, for the activation metrics
	/// (`BalConfig::joker_activation_stats`): the same rule as for
	/// [`joker`](Self::joker), metric only.
	pub all: bool,
	/// With [`all`](Self::all), the joker kinds that had a real effect
	/// since the set was cleared.
	pub fired_kinds: JokerBits,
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

	/// Whether any joker is watched, the target's kind or every kind.
	#[inline]
	pub(crate) fn active(self) -> bool {
		self.joker.is_some() || self.all
	}

	/// Whether `c` is a card of the watched kind.
	#[inline]
	pub(crate) fn watches(self, c: &Card) -> bool {
		self.joker.is_some_and(|j| c.kind == Kind::Joker(j))
	}

	/// The joker kind `j` had a real effect.
	#[inline]
	pub(crate) fn fire_kind(&mut self, j: Joker) {
		if self.joker == Some(j) {
			self.fired = true;
		}
		if self.all {
			self.fired_kinds.insert(j);
		}
	}

	/// The joker card `c` had a real effect.
	#[inline]
	pub(crate) fn fire(&mut self, c: &Card) {
		if let Kind::Joker(j) = c.kind {
			self.fire_kind(j);
		}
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
	if g.watch.active() {
		g.watch.fire(&g.areas.jokers[actor]);
	}
}

/// The scale-up value a scaling joker keeps on itself, if `j` is one:
///
/// - `ability.chips`: Square Joker, Runner, Wee Joker, Castle;
/// - `ability.mult`: Spare Trousers, Ride the Bus, Green Joker, Flash
///   Card, Red Card, Ceremonial Dagger (its slice lands in an event, see
///   [`note_card`]);
/// - `ability.x_mult`: Lucky Cat, Hologram, Constellation, Vampire,
///   Obelisk, Glass Joker (Hanged Man here, shattered glass in an event),
///   Madness, Campfire, Yorick, Hit the Road;
/// - `ability.caino_xmult`: Canio;
/// - `ability.dollars`: Rocket.
///
/// Throwback (×mult derived from the skips) is noted where it sees a skip,
/// Hiker (chips on the card) through `extra_is_real`. Not listed: the
/// decaying jokers (Ice Cream, Seltzer, Popcorn, Ramen, Turtle Bean, which
/// only go down), Invisible Joker's and Loyalty Card's counters, Egg's sell
/// value (already a money effect), and the values derived from the game
/// state every frame (Stencil, Swashbuckler, Steel Joker, Stone Joker,
/// Driver's License, Cloud 9), which do not grow by the joker's own event.
#[must_use]
pub fn stored(j: Joker, c: &Card) -> Option<f64> {
	let ab = &c.ability;
	Some(match j {
		J::Square | J::Runner | J::Wee | J::Castle => ab.chips,
		J::Trousers | J::RideTheBus | J::GreenJoker | J::Flash | J::RedCard | J::Ceremonial => {
			ab.mult
		}
		J::LuckyCat
		| J::Hologram
		| J::Constellation
		| J::Vampire
		| J::Obelisk
		| J::Glass
		| J::Madness
		| J::Campfire
		| J::Yorick
		| J::HitTheRoad => ab.x_mult,
		J::Caino => ab.caino_xmult,
		J::Rocket => ab.dollars,
		_ => return None,
	})
}

/// Whether `j` losing its [`stored`] value from `before` to `after` is a
/// reset by the player's choice (see the module docs): any loss for Ride
/// the Bus and Obelisk (their only loss is that reset), a loss to 0 for
/// Green Joker.
#[must_use]
pub fn resets_on_choice(j: Joker, before: f64, after: f64) -> bool {
	after < before
		&& match j {
			J::RideTheBus | J::Obelisk => true,
			J::GreenJoker => after <= 0.0,
			_ => false,
		}
}

/// What [`after_call`] needs from before a `calculate_joker` call.
#[derive(Clone, Copy)]
pub(crate) struct Before {
	/// The called joker's kind, if it is watched (as the target, or by
	/// [`Watch::all`]).
	watched: Option<Joker>,
	/// It is the target's kind (resets count for it only).
	target: bool,
	/// Its kind, id and [`stored`] value, if it is a watched scaling joker.
	stored: Option<(Joker, u32, f64)>,
}

/// Reads [`Before`] for a call of the joker at `ji`.
#[inline]
pub(crate) fn before_call(g: &Game, ji: usize) -> Before {
	let c = &g.areas.jokers[ji];
	let target = g.watch.watches(c);
	let watched = match c.kind {
		Kind::Joker(j) if target || g.watch.all => Some(j),
		_ => None,
	};
	let stored = watched.and_then(|j| stored(j, c).map(|v| (j, c.core.id, v)));
	Before {
		watched,
		target,
		stored,
	}
}

/// The joker at `actor` had a real effect by a successful probability roll
/// that its returned table does not show (Hallucination's Tarot): [`note`]
/// and [`oops_roll`].
#[inline]
pub(crate) fn note_roll(g: &mut Game, actor: usize) {
	note(g, actor);
	oops_roll(&mut g.watch, &g.areas.jokers);
}

/// After the `calculate_joker` call of the joker at `ji` (the top of a copy
/// chain) returned `r`: fires the watch if that joker is watched and `r` is
/// a real effect or its [`stored`] value went up, and marks a reset if that
/// value fell by [`resets_on_choice`].
#[inline]
pub(crate) fn after_call(g: &mut Game, ji: usize, b: Before, r: Option<&Effect>) {
	if let Some(j) = b.watched
		&& r.is_some_and(is_real)
	{
		g.watch.fire_kind(j);
	}
	if let Some((j, id, before)) = b.stored
		&& let Some(c) = g.areas.jokers.get(ji)
		&& c.core.id == id
		&& let Some(after) = stored(j, c)
	{
		if after > before {
			g.watch.fire_kind(j);
		} else if b.target && resets_on_choice(j, before, after) {
			g.watch.reset = true;
		}
	}
}

/// The joker `c` scaled up outside its own `calculate_joker` call
/// (Ceremonial Dagger's slice, Glass Joker's shattered glass): fires
/// `watch` if `c` is watched.
#[inline]
pub(crate) fn note_card(watch: &mut Watch, c: &Card) {
	if watch.active() {
		watch.fire(c);
	}
}

/// A probability roll that helps the player succeeded: fires `watch` if it
/// watches Oops! All 6s and one is held and not debuffed (it doubles every
/// such roll's odds). The rolls: a Lucky card's +20 mult and its $20,
/// Bloodstone's ×1.5, 8 Ball's Tarot, Space Joker's level, Business Card's
/// $2, Reserved Parking's $1 (for a held card that is not debuffed),
/// Hallucination's Tarot, Wheel of Fortune's edition. The rolls that hurt
/// the player do not count: a Glass card shattering, Gros Michel or
/// Cavendish going extinct, The Wheel flipping a card face down.
#[inline]
pub(crate) fn oops_roll(watch: &mut Watch, jokers: &[Card]) {
	if (watch.joker == Some(J::Oops) || watch.all)
		&& jokers.iter().any(|c| c.is_joker(J::Oops) && !c.core.debuff)
	{
		watch.fire_kind(J::Oops);
	}
}

/// Whether the joker `j` returning `r` is one of the [`oops_roll`]
/// successes: Bloodstone, 8 Ball, Space Joker, Business Card and Reserved
/// Parking return a real effect only when their roll succeeds.
#[inline]
pub(crate) fn rolled_lucky(j: Joker, r: Option<&Effect>) -> bool {
	matches!(
		j,
		J::Bloodstone | J::J8Ball | J::Space | J::Business | J::ReservedParking
	) && r.is_some_and(is_real)
}

/// A non-debuffed hand scored: fires `watch` for Shortcut on any play
/// containing a Straight, and for Four Fingers on any play containing a
/// Straight or Flush, if held and not debuffed.
#[inline]
pub(crate) fn hand_rule_trigger(watch: &mut Watch, jokers: &[Card], hands: &PokerHands) {
	if !watch.active() {
		return;
	}
	let straight = hands.has(HandType::Straight);
	let flush = hands.has(HandType::Flush);
	if !straight && !flush {
		return;
	}
	if straight
		&& (watch.joker == Some(J::Shortcut) || watch.all)
		&& jokers.iter().any(|c| c.is_joker(J::Shortcut) && !c.core.debuff)
	{
		watch.fire_kind(J::Shortcut);
	}
	if (watch.joker == Some(J::FourFingers) || watch.all)
		&& jokers
			.iter()
			.any(|c| c.is_joker(J::FourFingers) && !c.core.debuff)
	{
		watch.fire_kind(J::FourFingers);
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

	/// A game watching `watched`, holding `jokers`, with `n_play` cards of
	/// the deck in the play area, and the scoring of a high card.
	fn scaling_game(watched: Joker, jokers: &[Joker], n_play: usize) -> (Game, Scoring) {
		let mut g = Game::new_run("SCALE", Back::Red, Stake::White);
		for &j in jokers {
			g.inject(Inject::joker(j));
		}
		g.watch = Watch::new(Some(watched));
		for _ in 0..n_play {
			let c = g.areas.deck.pop().expect("a full deck");
			g.areas.play.push(c);
		}
		let sc = Scoring {
			name: HandType::HighCard,
			hands: PokerHands::default(),
			cards: CardMask::EMPTY,
		};
		(g, sc)
	}

	#[test]
	fn a_scale_up_triggers_without_scoring() {
		// Square Joker: +4 chips before a 4-card hand scores.
		let (mut g, sc) = scaling_game(Joker::Square, &[Joker::Square], 4);
		let r = calc_scoring(&mut g, 0, ScoringCtx::Before, &sc);
		assert!(
			!r.as_ref().is_some_and(is_real),
			"only bookkeeping returned"
		);
		assert_eq!(g.areas.jokers[0].ability.chips, 4.0);
		assert!(g.watch.fired, "the scale-up triggers");
		assert!(!g.watch.reset);
		// A 3-card hand: no scale-up.
		let (mut g, sc) = scaling_game(Joker::Square, &[Joker::Square], 3);
		calc_scoring(&mut g, 0, ScoringCtx::Before, &sc);
		assert!(!g.watch.fired);

		// Green Joker: +1 mult on play.
		let (mut g, sc) = scaling_game(Joker::GreenJoker, &[Joker::GreenJoker], 1);
		calc_scoring(&mut g, 0, ScoringCtx::Before, &sc);
		assert_eq!(g.areas.jokers[0].ability.mult, 1.0);
		assert!(g.watch.fired);

		// A Blueprint copying Square does not scale it: no trigger for either.
		for watched in [Joker::Square, Joker::Blueprint] {
			let (mut g, sc) = scaling_game(watched, &[Joker::Blueprint, Joker::Square], 4);
			calc_scoring(&mut g, 0, ScoringCtx::Before, &sc);
			assert_eq!(g.areas.jokers[1].ability.chips, 0.0);
			assert!(!g.watch.fired, "{watched:?}");
		}
	}

	#[test]
	fn the_legendaries_trigger_by_their_own_rules() {
		use crate::card::Consumable;
		use crate::data::Tarot;
		use crate::joker::{LifecycleCtx, calc_joker};

		// Canio: a destroyed face card scales its ×mult up.
		let (mut g, _) = scaling_game(Joker::Caino, &[Joker::Caino], 0);
		calc_joker(&mut g, 0, LifecycleCtx::RemovePlayingCards {
			faces: 0,
			glass: 0,
		});
		assert!(!g.watch.fired);
		calc_joker(&mut g, 0, LifecycleCtx::RemovePlayingCards {
			faces: 1,
			glass: 0,
		});
		assert_eq!(g.areas.jokers[0].ability.caino_xmult, 2.0);
		assert!(g.watch.fired && !g.watch.reset);
		// Yorick and Canio keep the value that scales.
		let (g, _) = scaling_game(Joker::Yorick, &[Joker::Yorick], 0);
		assert_eq!(stored(Joker::Yorick, &g.areas.jokers[0]), Some(1.0));

		// Perkeo: the negative copy at the end of the shop, with a consumable.
		let (mut g, _) = scaling_game(Joker::Perkeo, &[Joker::Perkeo], 0);
		calc_joker(&mut g, 0, LifecycleCtx::EndingShop);
		assert!(!g.watch.fired, "nothing to copy");
		g.inject(Inject::Consumable {
			card: Consumable::Tarot(Tarot::Fool),
			edition: None,
		});
		calc_joker(&mut g, 0, LifecycleCtx::EndingShop);
		assert!(g.watch.fired);

		// Chicot is passive; the other four are not.
		assert!(is_passive(Joker::Chicot));
		for j in [Joker::Caino, Joker::Triboulet, Joker::Yorick, Joker::Perkeo] {
			assert!(!is_passive(j), "{j:?}");
		}
	}

	#[test]
	fn decay_does_not_trigger() {
		let (mut g, sc) = scaling_game(Joker::IceCream, &[Joker::IceCream], 1);
		let before = g.areas.jokers[0].ability.chips;
		calc_scoring(&mut g, 0, ScoringCtx::After, &sc);
		assert!(g.areas.jokers[0].ability.chips < before, "it ran down");
		assert!(!g.watch.fired);
		assert!(!g.watch.reset, "decay is no reset");
	}

	#[test]
	fn resets_on_choice_are_the_players_resets_only() {
		assert!(resets_on_choice(Joker::RideTheBus, 3.0, 0.0));
		assert!(resets_on_choice(Joker::Obelisk, 1.6, 1.0));
		assert!(resets_on_choice(Joker::GreenJoker, 1.0, 0.0));
		assert!(!resets_on_choice(Joker::GreenJoker, 3.0, 2.0));
		assert!(!resets_on_choice(Joker::RideTheBus, 0.0, 0.0));
		for j in [
			Joker::HitTheRoad,
			Joker::Campfire,
			Joker::IceCream,
			Joker::Ramen,
		] {
			assert!(!resets_on_choice(j, 2.0, 1.0), "{j:?}");
		}
		assert!(!is_passive(Joker::Oops));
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
