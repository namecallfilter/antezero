//! The trigger rules of a play: whether playing the hand cards `S` makes a
//! held joker trigger, with a non-zero chance.
//!
//! A play is evaluated as the game scores it (`round::scoring`): The Hook's
//! discards, the boss's debuff of the hand, the jokers' `before` effects in
//! joker order (Midas Mask and Vampire change the scoring cards'
//! enhancements, which the later effects see), each non-debuffed scoring
//! card, each held card, the retriggers, the joker pass, Baseball Card and
//! the destroyed cards. The poker hands and the scoring cards come from the
//! game's own evaluator (Four Fingers, Shortcut and Smeared Joker
//! included).

use super::actions::discard_card_rules;
use super::context::{Actor, Bits, CardMasks, Ctx, Retouch, bit, count};
use crate::card::{PlayingCard, SuitTest};
use crate::data::{BlindKind, Enhancement, HandSet, HandType, Joker, Rank, Rarity, Suit};
use crate::hand_eval::{self, MAX_EVAL_CARDS};
use crate::num;
use crate::rng::lua_mod;
use crate::round::debuffs_play;

/// The most cards a play holds.
const MAX_PLAY: usize = 5;

/// A held-card outcome of a play: the cards still held when the hand is
/// scored, and those The Hook discarded before.
#[derive(Clone, Copy, Debug)]
pub(super) struct Held {
	held: u64,
	hook: u64,
}

/// The evaluation of a play: the hands it contains, its top hand, its
/// scoring cards and whether the boss debuffs it.
#[derive(Clone, Copy, Debug)]
struct PlayEval {
	present: HandSet,
	top: HandType,
	/// The scoring cards, as hand positions (debuffed ones included).
	scoring: u64,
	/// The boss debuffs the hand (The Psychic, The Eye, The Mouth).
	debuffed: bool,
}

/// The scoring cards as the per-card effects see them, after the `before`
/// retouches (up to some joker slot).
#[derive(Clone, Copy, Debug)]
struct Scored {
	/// The scoring cards that are not debuffed.
	live: u64,
	/// Their tests.
	m: CardMasks,
	/// The scoring cards, in play order, as retouched.
	cards: [PlayingCard; MAX_PLAY],
	n: usize,
	/// The cards each retouch drained (Vampire's count).
	drained: [u32; 4],
}

/// A play candidate: the played cards, and what the rules worked out of it.
#[derive(Clone, Copy, Debug)]
pub(super) struct Play {
	s: u64,
	eval: Option<PlayEval>,
	scored: Option<Scored>,
}

impl Play {
	/// A play of the hand cards `s` (forced cards included).
	pub(super) fn new(s: u64) -> Play {
		Play {
			s,
			eval: None,
			scored: None,
		}
	}

	fn n(&self) -> usize {
		count(self.s)
	}

	fn eval(&mut self, cx: &Ctx<'_>) -> PlayEval {
		if let Some(ev) = self.eval {
			return ev;
		}
		let hand = &cx.g.areas.hand.cards;
		let first = &hand[num_first(self.s)];
		let mut refs = [first; MAX_EVAL_CARDS];
		let mut pos = [0usize; MAX_EVAL_CARDS];
		let mut n = 0;
		for i in Bits(self.s).take(MAX_EVAL_CARDS) {
			refs[n] = &hand[i];
			pos[n] = i;
			n += 1;
		}
		let ph = hand_eval::evaluate(&refs[..n], cx.flags);
		let top = ph.top.expect("a play of at least one card is a hand");
		let mut scoring = 0u64;
		for (k, &p) in pos.iter().enumerate().take(n) {
			if (top.mask >> k) & 1 != 0 {
				scoring |= bit(p);
			}
		}
		if cx.splash {
			scoring = self.s;
		} else {
			scoring |= self.s & cx.m.stone;
		}
		let ev = PlayEval {
			present: ph.present,
			top: top.hand,
			scoring,
			debuffed: debuffs_play(&cx.g.blind, n, top.hand),
		};
		self.eval = Some(ev);
		ev
	}

	/// Whether the boss debuffs the play, without evaluating it where the
	/// boss does not look at the hand.
	fn debuffed(&mut self, cx: &Ctx<'_>) -> bool {
		let b = &cx.g.blind;
		if b.disabled {
			return false;
		}
		match b.kind {
			Some(BlindKind::Psychic) => self.n() < 5,
			Some(BlindKind::Eye | BlindKind::Mouth) => self.eval(cx).debuffed,
			_ => false,
		}
	}

	/// The scoring cards after the retouches of the jokers before slot
	/// `upto` (all of them for `None`).
	fn retouched(&mut self, cx: &Ctx<'_>, upto: Option<usize>) -> Scored {
		if upto.is_none()
			&& let Some(s) = self.scored
		{
			return s;
		}
		let scoring = self.eval(cx).scoring;
		let mut s = Scored {
			live: scoring & !cx.debuff,
			m: CardMasks::default(),
			cards: [*cx.card(num_first(self.s)); MAX_PLAY],
			n: 0,
			drained: [0; 4],
		};
		let mut pos = [0usize; MAX_PLAY];
		for i in Bits(scoring).take(MAX_PLAY) {
			pos[s.n] = i;
			s.cards[s.n] = *cx.card(i);
			s.n += 1;
		}
		let par = cx.g.areas.pareidolia();
		for (k, &(slot, r)) in cx.retouches().iter().enumerate() {
			if upto.is_some_and(|u| slot >= u) {
				break;
			}
			for c in &mut s.cards[..s.n] {
				match r {
					Retouch::Midas if c.is_face(par) => c.enhancement = Enhancement::Gold,
					Retouch::Vampire
						if c.enhancement != Enhancement::Base && !c.core.debuff && !c.vampired =>
					{
						c.enhancement = Enhancement::Base;
						c.vampired = true;
						s.drained[k] += 1;
					}
					_ => {}
				}
			}
		}
		if cx.retouches().is_empty() {
			s.m = cx.m;
		} else {
			for (k, c) in s.cards[..s.n].iter().enumerate() {
				cx.tests.add(&mut s.m, pos[k], c);
			}
		}
		if upto.is_none() {
			self.scored = Some(s);
		}
		s
	}

	/// The held-card outcomes of the play into `out`: one, or one per pair
	/// of cards The Hook may discard.
	pub(super) fn outcomes(&self, cx: &Ctx<'_>, out: &mut Vec<Held>) {
		out.clear();
		let held = cx.all & !self.s;
		if !cx.hook || held == 0 {
			out.push(Held { held, hook: 0 });
			return;
		}
		if count(held) <= 2 {
			out.push(Held {
				held: 0,
				hook: held,
			});
			return;
		}
		for a in Bits(held) {
			for b in Bits(held & !(bit(a + 1) - 1)) {
				let d = bit(a) | bit(b);
				out.push(Held {
					held: held & !d,
					hook: d,
				});
			}
		}
	}

	/// Whether the play triggers the joker in `slot` in one of the outcomes
	/// `held` (see [`outcomes`](Self::outcomes)).
	pub(super) fn fires(&mut self, cx: &Ctx<'_>, slot: usize, held: &[Held]) -> bool {
		let Some(a) = cx.actor(slot) else {
			return false;
		};
		held.iter().any(|&outcome| self.fires_with(cx, a, outcome))
	}

	fn fires_with(&mut self, cx: &Ctx<'_>, a: Actor, outcome: Held) -> bool {
		use Joker as J;
		let g = cx.g;
		// The Hook's discards, before the hand is scored.
		if outcome.hook != 0 && discard_card_rules(cx, a, outcome.hook) {
			return true;
		}
		if a.kind == J::Oops {
			return !a.bp && self.oops(cx, outcome);
		}
		if self.debuffed(cx) {
			// Only Matador reacts to a debuffed hand: the debuff triggers
			// the blind.
			return a.kind == J::Matador;
		}
		let n = self.n();
		let bp = a.bp;
		let first_hand = g.round.hands_played == 0.0;
		let dna_n = if first_hand && n == 1 { cx.dna } else { 0 };
		// The cards the jokers see as held: the held cards, then DNA's copies.
		let copy = if dna_n > 0 { self.s } else { 0 };
		match a.kind {
			J::Trousers if !bp => {
				let ev = self.eval(cx);
				if ev.present.contains(HandType::TwoPair)
					|| ev.present.contains(HandType::FullHouse)
				{
					return true;
				}
			}
			J::Space => return true,
			J::Square if !bp && n == 4 => return true,
			J::Runner if !bp && self.eval(cx).present.contains(HandType::Straight) => return true,
			J::MidasMask if !bp => {
				let r = self.retouched(cx, Some(a.slot));
				return r.live & r.m.face != 0;
			}
			J::Vampire if !bp && self.vampire_drained(cx, a.slot) > 0 => return true,
			J::TodoList => return Some(self.eval(cx).top) == cx.ability(a).to_do,
			J::Dna => return dna_n > 0,
			J::RideTheBus if !bp => {
				let r = self.retouched(cx, Some(a.slot));
				return self.eval(cx).scoring & r.m.face == 0;
			}
			J::Obelisk if !bp => return !played_most(cx, self.eval(cx).top),
			J::GreenJoker if !bp => return true,
			J::Hologram if !bp && dna_n > 0 && !cx.sliced(a) => return true,
			J::SixthSense if !bp && first_hand && n == 1 && self.s & cx.m.rank[6] != 0 => {
				return true;
			}
			_ => {}
		}
		if self.individual_played(cx, a)
			|| individual_held(cx, a, outcome.held, copy)
			|| self.repetition(cx, a, outcome.held, copy)
			|| self.main(cx, a, outcome, copy, dna_n)
		{
			return true;
		}
		match a.kind {
			// Baseball Card: another joker that is Uncommon.
			J::Baseball => g.areas.jokers.iter().enumerate().any(|(o, c)| {
				o != a.target && c.joker().is_some_and(|oj| oj.rarity() == Rarity::Uncommon)
			}),
			// The destroyed cards: Sixth Sense's six, the Glass cards that
			// shatter.
			J::Caino | J::Glass if !bp => {
				let r = self.retouched(cx, None);
				let sixth = if cx.has_sixth && first_hand && n == 1 && self.s & cx.m.rank[6] != 0 {
					self.s
				} else {
					0
				};
				// A Sixth Sense six keeps its own enhancement for the glass count.
				let glass = (r.live & r.m.glass) | (sixth & cx.m.glass);
				let destroyed = sixth | (r.live & r.m.glass);
				if a.kind == J::Caino {
					destroyed & (r.m.face | (sixth & cx.m.face)) != 0
				} else {
					glass != 0
				}
			}
			_ => false,
		}
	}

	/// The cards the Vampire at `slot` drains.
	fn vampire_drained(&mut self, cx: &Ctx<'_>, slot: usize) -> u32 {
		let r = self.retouched(cx, None);
		cx.retouches()
			.iter()
			.position(|&(s, k)| s == slot && k == Retouch::Vampire)
			.map_or(0, |k| r.drained[k])
	}

	/// Oops! All 6s: a lucky roll may succeed.
	fn oops(&mut self, cx: &Ctx<'_>, outcome: Held) -> bool {
		if !cx.oops_held || self.debuffed(cx) {
			return false;
		}
		let r = self.retouched(cx, None);
		let (live, m) = (r.live, r.m);
		live & m.lucky != 0
			|| cx.has_space
			|| (cx.has_bloodstone && live & m.suit[1] != 0)
			|| (cx.has_8ball && cx.rooms > 0.0 && live & m.rank[8] != 0)
			|| (cx.has_business && live & m.face != 0)
			|| (cx.has_parking && outcome.held & cx.m.face != 0)
	}

	/// `context.individual` for the played cards: a non-debuffed scoring
	/// card that the joker pays for.
	fn individual_played(&mut self, cx: &Ctx<'_>, a: Actor) -> bool {
		use Joker as J;
		let room = cx.rooms > 0.0;
		let pick = |m: &CardMasks| -> Option<u64> {
			Some(match a.kind {
				J::Hiker => u64::MAX,
				J::LuckyCat if !a.bp => m.lucky,
				J::Wee if !a.bp => m.rank[2],
				J::Photograph | J::ScaryFace | J::Smiley | J::Business => m.face,
				J::J8Ball if room => m.rank[8],
				J::Idol => m.idol,
				J::Ticket => m.gold,
				J::Scholar => m.rank[14],
				J::WalkieTalkie => m.rank[10] | m.rank[4],
				J::Fibonacci => m.rank[2] | m.rank[3] | m.rank[5] | m.rank[8] | m.rank[14],
				J::EvenSteven => m.rank[2] | m.rank[4] | m.rank[6] | m.rank[8] | m.rank[10],
				J::OddTodd => m.rank[3] | m.rank[5] | m.rank[7] | m.rank[9] | m.rank[14],
				J::Triboulet => m.rank[12] | m.rank[13],
				J::GreedyJoker | J::RoughGem => m.suit[3],
				J::LustyJoker | J::Bloodstone => m.suit[1],
				J::WrathfulJoker | J::Arrowhead => m.suit[0],
				J::GluttenousJoker | J::OnyxAgate => m.suit[2],
				J::Ancient => m.ancient,
				_ => return None,
			})
		};
		if pick(&cx.m).is_none() {
			return false;
		}
		let r = self.retouched(cx, None);
		pick(&r.m).is_some_and(|mask| r.live & mask != 0)
	}

	/// The retriggers of the played and the held cards.
	fn repetition(&mut self, cx: &Ctx<'_>, a: Actor, held: u64, copy: u64) -> bool {
		use Joker as J;
		let low = |m: &CardMasks| m.rank[2] | m.rank[3] | m.rank[4] | m.rank[5];
		match a.kind {
			J::SockAndBuskin => {
				let r = self.retouched(cx, None);
				r.live & r.m.face != 0
			}
			// (The first scoring card in play order must not be debuffed;
			// the pick order is the play order, so ask for none debuffed.)
			J::HangingChad => {
				let sc = self.eval(cx).scoring;
				sc != 0 && sc & cx.debuff == 0
			}
			J::Dusk => cx.g.round.hands_left == 1.0 && self.eval(cx).scoring & !cx.debuff != 0,
			J::Selzer => self.eval(cx).scoring & !cx.debuff != 0,
			J::Hack => {
				let r = self.retouched(cx, None);
				r.live & low(&r.m) != 0
			}
			J::Mime => held_effects(cx, held, copy),
			_ => false,
		}
	}

	/// `context.joker_main` for a hand the boss does not debuff.
	fn main(&mut self, cx: &Ctx<'_>, a: Actor, outcome: Held, copy: u64, dna_n: u32) -> bool {
		use Joker as J;
		let g = cx.g;
		let n = self.n();
		if a.kind == J::LoyaltyCard {
			let every = 5.0;
			let created = g.areas.jokers[a.target].core.hands_played_at_create;
			let rem = lua_mod(every - 1.0 - (g.run.hands_played - created), every + 1.0);
			if rem == every {
				return true;
			}
		}
		let needs = hand_joker(a.kind);
		let has_type = match needs {
			Some((h, _)) => self.eval(cx).present.contains(h),
			None => true,
		};
		let xm = self.post_x_mult(cx, a, dna_n, outcome.hook);
		if a.kind != J::SeeingDouble && xm > 1.0 && has_type {
			return true;
		}
		if let Some((_, pays)) = needs {
			return has_type && pays;
		}
		match a.kind {
			J::Half => n <= 3,
			J::Abstract
			| J::Misprint
			| J::Stuntman
			| J::Supernova
			| J::GrosMichel
			| J::Cavendish => true,
			J::Acrobat => g.round.hands_left == 1.0,
			J::MysticSummit => g.round.discards_left == 0.0,
			J::Banner => g.round.discards_left > 0.0,
			J::Matador => self.blind_triggered(cx),
			J::Vagabond | J::Superposition | J::Seance => {
				self.creates(cx, a, outcome) && self.room_at(cx, a.slot, outcome)
			}
			J::FlowerPot => {
				let r = self.retouched(cx, None);
				all_suits_scored(cx, &r.cards[..r.n])
			}
			J::SeeingDouble => {
				let r = self.retouched(cx, None);
				club_and_other_scored(cx, &r.cards[..r.n])
			}
			J::BlueJoker => !g.areas.deck.is_empty(),
			J::Erosion => {
				let cards = num::float(g.areas.playing_card_count()) + f64::from(dna_n);
				g.run.starting_deck_size - cards > 0.0
			}
			J::Bull => self.money_at_main(cx, outcome, a.slot) > 0.0,
			J::Blackboard => (outcome.held | copy) & !cx.black == 0,
			J::Stencil => g.areas.joker_room() && xm != 1.0,
			J::FortuneTeller => g.history.consumable_usage_tarot > 0.0,
			J::CardSharp => g.hands[self.eval(cx).top].played_this_round > 0.0,
			J::Bootstraps => (self.money_at_main(cx, outcome, a.slot) / 5.0).floor() >= 1.0,
			_ => self.stored(cx, a, outcome.hook),
		}
	}

	/// Whether the consumable creator `a` (Vagabond, Superposition, Séance)
	/// meets its own test in this play.
	fn creates(&mut self, cx: &Ctx<'_>, a: Actor, outcome: Held) -> bool {
		match a.kind {
			Joker::Vagabond => self.dollars_at_main(cx, outcome) <= 4.0,
			Joker::Superposition => {
				let ev = self.eval(cx);
				let r = self.retouched(cx, None);
				ev.scoring & r.m.rank[14] != 0 && ev.present.contains(HandType::Straight)
			}
			Joker::Seance => self.eval(cx).present.contains(HandType::StraightFlush),
			_ => false,
		}
	}

	/// Whether a consumable slot is still free for the creator at `slot`:
	/// the creators before it in the joker pass take theirs first.
	fn room_at(&mut self, cx: &Ctx<'_>, slot: usize, outcome: Held) -> bool {
		let mut taken = 0.0;
		for b in cx.actors() {
			if b.slot < slot
				&& matches!(
					b.kind,
					Joker::Vagabond | Joker::Superposition | Joker::Seance
				)
				&& self.creates(cx, b, outcome)
			{
				taken += 1.0;
			}
		}
		cx.rooms - taken > 0.0
	}

	/// The most money Bull and Bootstraps may read in the joker pass: the
	/// dollars, the buffer, and what the scored and held cards may pay
	/// before (every helpful roll succeeding).
	///
	/// A Matador before `slot` in the joker pass pays its $8 first.
	fn money_at_main(&mut self, cx: &Ctx<'_>, outcome: Held, slot: usize) -> f64 {
		let matadors = cx
			.actors()
			.filter(|m| m.kind == Joker::Matador && m.slot < slot)
			.count();
		let matador = if matadors > 0 && self.blind_triggered(cx) {
			8.0 * num::float(matadors)
		} else {
			0.0
		};
		self.dollars_at_main(cx, outcome)
			+ cx.g.run.dollar_buffer.unwrap_or(0.0)
			+ self.scoring_pay(cx, outcome)
			+ matador
	}

	/// The dollars in the joker pass: with what The Hook's discards paid
	/// (Mail-In Rebate, Trading Card), less The Tooth's $1 per card played,
	/// and none if The Ox takes them for the most played hand.
	fn dollars_at_main(&mut self, cx: &Ctx<'_>, outcome: Held) -> f64 {
		let g = cx.g;
		if g.blind.active(BlindKind::Ox) && self.eval(cx).top == g.round.most_played_hand {
			return 0.0;
		}
		let mut d = g.run.dollars;
		if outcome.hook != 0 {
			let mail = f64::from(cx.n_acting(Joker::Mail));
			d += 5.0 * mail * num::float(count(outcome.hook & cx.mail));
			let first = g.round.discards_used <= 0.0;
			if cx.has_trading && first && count(outcome.hook) == 1 {
				d += 3.0;
			}
		}
		if g.blind.active(BlindKind::Tooth) {
			d -= num::float(self.n());
		}
		d
	}

	/// The most the scored and the held cards may pay before the joker pass
	/// (into the dollar buffer): Gold Seals, Lucky cards, Rough Gem, Golden
	/// Ticket, Business Card, Reserved Parking and To Do List, each scored
	/// card as often as it may be retriggered.
	fn scoring_pay(&mut self, cx: &Ctx<'_>, outcome: Held) -> f64 {
		let top = self.eval(cx).top;
		let r = self.retouched(cx, None);
		let m = &r.m;
		// Hanging Chad's card: the first scoring card, if not debuffed.
		let lowest = self.eval(cx).scoring.isolate_lowest_one();
		let first = lowest & !cx.debuff;
		let n = |k: Joker| f64::from(cx.n_acting(k));
		let last_hand = cx.g.round.hands_left == 1.0;
		let mut pay = 0.0;
		for i in Bits(r.live) {
			let b = bit(i);
			let mut reps = 1.0 + f64::from(u8::from(cx.red_seal & b != 0)) + n(Joker::Selzer);
			if last_hand {
				reps += n(Joker::Dusk);
			}
			if m.face & b != 0 {
				reps += n(Joker::SockAndBuskin);
			}
			if (m.rank[2] | m.rank[3] | m.rank[4] | m.rank[5]) & b != 0 {
				reps += n(Joker::Hack);
			}
			if first & b != 0 {
				reps += 2.0 * n(Joker::HangingChad);
			}
			let mut each = 0.0;
			if cx.gold_seal & b != 0 {
				each += 3.0;
			}
			if m.lucky & b != 0 {
				each += 20.0;
			}
			if m.suit[3] & b != 0 {
				each += n(Joker::RoughGem);
			}
			if m.gold & b != 0 {
				each += 4.0 * n(Joker::Ticket);
			}
			if m.face & b != 0 {
				each += 2.0 * n(Joker::Business);
			}
			pay += reps * each;
		}
		pay += n(Joker::ReservedParking) * num::float(count(outcome.held & cx.m.face));
		let todo = cx
			.actors()
			.filter(|a| a.kind == Joker::TodoList && cx.ability(*a).to_do == Some(top))
			.count();
		pay + 4.0 * num::float(todo)
	}

	/// The blind's `triggered` flag in the joker pass.
	fn blind_triggered(&mut self, cx: &Ctx<'_>) -> bool {
		let g = cx.g;
		let b = &g.blind;
		let ev = self.eval(cx);
		if ev.scoring & cx.debuff != 0 {
			return true;
		}
		if b.disabled {
			return false;
		}
		match b.kind {
			Some(BlindKind::Flint) => true,
			Some(BlindKind::Arm) => g.hands[ev.top].level > 1.0,
			Some(BlindKind::Ox) => ev.top == g.round.most_played_hand,
			_ => false,
		}
	}

	/// The ×mult the joker `a` reads in the joker pass, after its own
	/// scaling by The Hook's discards `hook` (Hit the Road, Yorick), its
	/// `before` and its per-card scaling (Obelisk, Vampire, Hologram, Lucky
	/// Cat).
	fn post_x_mult(&mut self, cx: &Ctx<'_>, a: Actor, dna_n: u32, hook: u64) -> f64 {
		use Joker as J;
		let x = cx.ability(a).x_mult;
		match a.kind {
			J::Obelisk => {
				if !played_most(cx, self.eval(cx).top) {
					x + 0.2
				} else if x > 1.0 {
					1.0
				} else {
					x
				}
			}
			J::Vampire => x + 0.1 * f64::from(self.vampire_drained(cx, a.target)),
			J::Hologram if !cx.sliced(a) => x + 0.25 * f64::from(dna_n),
			J::LuckyCat => {
				// A lucky roll of a scoring Lucky card scales it first.
				let r = self.retouched(cx, None);
				if r.live & r.m.lucky != 0 { x + 0.25 } else { x }
			}
			J::HitTheRoad => x + 0.5 * num::float(count(hook & cx.m.rank[11] & !cx.debuff)),
			J::Yorick
				if hook != 0
					&& num::float(count(hook)) >= cx.ability(a).yorick_discards.max(1.0) =>
			{
				x + 1.0
			}
			_ => x,
		}
	}

	/// The jokers whose joker-pass effect is the value kept on the card, as
	/// it is after The Hook's discards `hook`, the hand's `before` and its
	/// per-card scaling.
	fn stored(&mut self, cx: &Ctx<'_>, a: Actor, hook: u64) -> bool {
		use Joker as J;
		let ab = cx.ability(a);
		match a.kind {
			J::Square => ab.chips != 0.0 || self.n() == 4,
			J::Runner => ab.chips != 0.0 || self.eval(cx).present.contains(HandType::Straight),
			J::Wee => {
				let r = self.retouched(cx, None);
				ab.chips != 0.0 || r.live & r.m.rank[2] != 0
			}
			J::IceCream => ab.chips != 0.0,
			// (The Hook's discards scale Castle first.)
			J::Castle => ab.chips > 0.0 || hook & cx.castle != 0,
			J::Stone => ab.stone_tally > 0.0,
			J::SteelJoker => ab.steel_tally > 0.0,
			J::DriversLicense => ab.driver_tally >= 16.0,
			J::Joker => ab.mult != 0.0,
			J::Trousers => {
				let ev = self.eval(cx);
				ab.mult > 0.0
					|| ev.present.contains(HandType::TwoPair)
					|| ev.present.contains(HandType::FullHouse)
			}
			J::RideTheBus => {
				let r = self.retouched(cx, Some(a.target));
				self.eval(cx).scoring & r.m.face == 0
			}
			J::GreenJoker => ab.mult + 1.0 > 0.0,
			J::Ceremonial | J::Swashbuckler | J::Flash | J::Popcorn | J::RedCard => ab.mult > 0.0,
			J::Caino => ab.caino_xmult > 1.0,
			_ => false,
		}
	}
}

/// The position of the lowest set bit of a non-empty `s`.
fn num_first(s: u64) -> usize {
	num::index(s.trailing_zeros())
}

/// Obelisk's reset test, after the play counts the hand `name`.
fn played_most(cx: &Ctx<'_>, name: HandType) -> bool {
	let hands = &cx.g.hands;
	let more_than = hands[name].played + 1.0;
	HandType::PAIRS_ORDER.into_iter().all(|h| {
		let hl = &hands[h];
		h == name || hl.played < more_than || !hl.visible
	})
}

/// The held card the Raised Fist pays for: the lowest non-Stone held card,
/// the last of equal ones (DNA's copies come last).
fn fist_card(cx: &Ctx<'_>, held: u64, copy: u64) -> Option<usize> {
	let mut lowest: Option<(usize, Rank)> = None;
	for i in Bits(held).chain(Bits(copy)) {
		let c = cx.card(i);
		if !c.is_stone() && lowest.is_none_or(|(_, low)| low >= c.rank) {
			lowest = Some((i, c.rank));
		}
	}
	lowest.map(|(i, _)| i)
}

/// `context.individual` for the held cards.
fn individual_held(cx: &Ctx<'_>, a: Actor, held: u64, copy: u64) -> bool {
	use Joker as J;
	let cards = held | copy;
	match a.kind {
		J::ShootTheMoon => cards & cx.m.rank[12] & !cx.debuff != 0,
		J::Baron => cards & cx.m.rank[13] & !cx.debuff != 0,
		J::ReservedParking => cards & cx.m.face != 0,
		J::RaisedFist => fist_card(cx, held, copy).is_some_and(|i| cx.debuff & bit(i) == 0),
		_ => false,
	}
}

/// Whether a held card has an effect for Mime to repeat.
fn held_effects(cx: &Ctx<'_>, held: u64, copy: u64) -> bool {
	let cards = held | copy;
	cards & cx.m.steel & !cx.debuff != 0
		|| (cx.has_baron && cards & cx.m.rank[13] != 0)
		|| (cx.has_moon && cards & cx.m.rank[12] != 0)
		|| (cx.has_parking && cards & cx.m.face != 0)
		|| (cx.has_fist && fist_card(cx, held, copy).is_some())
}

/// Flower Pot's test on the scoring cards.
fn all_suits_scored(cx: &Ctx<'_>, scoring: &[PlayingCard]) -> bool {
	let smeared = cx.g.areas.smeared();
	let order = [Suit::Hearts, Suit::Diamonds, Suit::Spades, Suit::Clubs];
	let mut seen = [false; 4];
	for wild in [false, true] {
		let test = if wild {
			SuitTest::Scoring
		} else {
			SuitTest::IgnoreDebuff
		};
		for c in scoring {
			if (c.enhancement == Enhancement::Wild) == wild
				&& let Some(k) = (0..4).find(|&k| c.is_suit(order[k], test, smeared) && !seen[k])
			{
				seen[k] = true;
			}
		}
	}
	seen.iter().all(|&s| s)
}

/// Seeing Double's test on the scoring cards.
fn club_and_other_scored(cx: &Ctx<'_>, scoring: &[PlayingCard]) -> bool {
	let smeared = cx.g.areas.smeared();
	let mut seen = [false; 4];
	for c in scoring
		.iter()
		.filter(|c| c.enhancement != Enhancement::Wild)
	{
		for (q, s) in Suit::ALL.into_iter().enumerate() {
			if c.is_suit(s, SuitTest::Scoring, smeared) {
				seen[q] = true;
			}
		}
	}
	for c in scoring
		.iter()
		.filter(|c| c.enhancement == Enhancement::Wild)
	{
		let open = [Suit::Clubs, Suit::Diamonds, Suit::Spades, Suit::Hearts]
			.into_iter()
			.find(|&s| c.is_suit(s, SuitTest::Scoring, smeared) && !seen[s.index()]);
		if let Some(s) = open {
			seen[s.index()] = true;
		}
	}
	seen[Suit::Clubs.index()]
		&& [Suit::Hearts, Suit::Diamonds, Suit::Spades]
			.into_iter()
			.any(|s| seen[s.index()])
}

/// The poker hand a hand-type joker needs, and whether it pays by itself
/// (`t_mult` / `t_chips`) rather than by its ×mult.
fn hand_joker(j: Joker) -> Option<(HandType, bool)> {
	use HandType as H;
	use Joker as J;
	Some(match j {
		J::Jolly | J::Sly => (H::Pair, true),
		J::Duo => (H::Pair, false),
		J::Zany | J::Wily => (H::ThreeOfAKind, true),
		J::Trio => (H::ThreeOfAKind, false),
		J::Mad | J::Clever => (H::TwoPair, true),
		J::Crazy | J::Devious => (H::Straight, true),
		J::Order => (H::Straight, false),
		J::Droll | J::Crafty => (H::Flush, true),
		J::Tribe => (H::Flush, false),
		J::Family => (H::FourOfAKind, false),
		_ => return None,
	})
}

/// Whether the joker `a` could trigger on some play: a necessary condition
/// (true when unsure), to skip searching the plays for it.
pub(super) fn possible(cx: &Ctx<'_>, a: Actor) -> bool {
	use Joker as J;
	if any_play(cx, a) {
		return true;
	}
	if cx.hook
		&& matches!(
			a.kind,
			J::Mail | J::Castle | J::HitTheRoad | J::Yorick | J::Trading
		) {
		return true;
	}
	if let Some(ok) = card_possible(cx, a).or_else(|| hand_possible(cx, a)) {
		return ok;
	}
	let masks = &cx.m;
	let game = cx.g;
	let live = cx.all & !cx.debuff;
	let acting = |kind: Joker| cx.n_acting(kind) > 0;
	// Money that may be paid before the joker pass (Bull, Bootstraps).
	let money = game.run.dollars + game.run.dollar_buffer.unwrap_or(0.0);
	let earns = || {
		!cx.retouches().is_empty()
			|| cx.gold_seal | masks.lucky != 0
			|| (acting(J::RoughGem) && masks.suit[3] != 0)
			|| (acting(J::Ticket) && masks.gold != 0)
			|| ((acting(J::Business) || acting(J::ReservedParking)) && masks.face != 0)
			|| acting(J::TodoList)
			|| acting(J::Matador)
			|| (cx.hook && acting(J::Mail))
	};
	match a.kind {
		J::Vampire => cx.drain != 0,
		J::Baron => masks.rank[13] & !cx.debuff != 0,
		J::ShootTheMoon => masks.rank[12] & !cx.debuff != 0,
		J::ReservedParking => masks.face != 0,
		J::Hiker | J::Selzer | J::HangingChad => live != 0,
		J::Dusk => game.round.hands_left == 1.0 && live != 0,
		J::Dna => game.round.hands_played == 0.0,
		J::SixthSense => game.round.hands_played == 0.0 && masks.rank[6] != 0,
		J::Square => count(cx.all) >= 4,
		J::Vagabond => {
			cx.rooms > 0.0 && (game.run.dollars <= 4.0 || game.blind.active(BlindKind::Ox))
		}
		J::Hologram => cx.dna > 0,
		J::Caino => {
			masks.face != 0 && (masks.glass != 0 || cx.has_sixth || !cx.retouches().is_empty())
		}
		J::Glass => masks.glass & live != 0 || !cx.retouches().is_empty(),
		J::Oops => {
			!a.bp
				&& cx.oops_held
				&& (masks.lucky & live != 0
					|| cx.has_space
					|| cx.has_bloodstone
					|| cx.has_8ball
					|| cx.has_business
					|| cx.has_parking)
		}
		J::Acrobat => game.round.hands_left == 1.0,
		J::Blackboard => count(cx.all & !cx.black) <= if cx.hook { 7 } else { 5 },
		J::Mime => {
			let held = cx.all;
			held & masks.steel & !cx.debuff != 0
				|| (cx.has_baron && held & masks.rank[13] != 0)
				|| (cx.has_moon && held & masks.rank[12] != 0)
				|| (cx.has_parking && masks.face != 0)
				|| (cx.has_fist && held & !masks.stone != 0)
		}
		J::Baseball => game.areas.jokers.iter().enumerate().any(|(other, c)| {
			other != a.target && c.joker().is_some_and(|oj| oj.rarity() == Rarity::Uncommon)
		}),
		J::Matador => {
			let blind = &game.blind;
			let boss_triggers = matches!(
				blind.kind,
				Some(
					BlindKind::Flint
						| BlindKind::Arm
						| BlindKind::Ox
						| BlindKind::Psychic
						| BlindKind::Eye
						| BlindKind::Mouth
				)
			);
			cx.debuff != 0 || (!blind.disabled && boss_triggers)
		}
		J::LoyaltyCard => {
			let every = 5.0;
			let created = game.areas.jokers[a.target].core.hands_played_at_create;
			lua_mod(every - 1.0 - (game.run.hands_played - created), every + 1.0) == every
		}
		J::Bull => money > 0.0 || earns(),
		J::Bootstraps => money >= 5.0 || earns(),
		// (A single card that is not a face card scores as a high card.)
		J::RideTheBus => cx.all & !masks.face != 0 || has_vampire(cx),
		J::Half => !game.blind.active(BlindKind::Psychic),
		J::RaisedFist | J::GreenJoker | J::Space => true,
		_ => false,
	}
}

/// Whether a Vampire drains the scoring cards before they score.
fn has_vampire(cx: &Ctx<'_>) -> bool {
	cx.retouches().iter().any(|&(_, r)| r == Retouch::Vampire)
}

/// [`possible`] for the jokers that pay for a scoring card: some card of the
/// hand passes the joker's test (any card may, once Vampire drains them).
/// `None` for the other jokers.
fn card_possible(cx: &Ctx<'_>, a: Actor) -> Option<bool> {
	use Joker as J;
	let masks = &cx.m;
	let live = cx.all & !cx.debuff;
	let rank = |id: usize| masks.rank[id] & !cx.debuff;
	let vampire = has_vampire(cx);
	let midas = cx.retouches().iter().any(|&(_, r)| r == Retouch::Midas);
	let mask = match a.kind {
		J::GreedyJoker | J::RoughGem => masks.suit[3],
		J::LustyJoker | J::Bloodstone => masks.suit[1],
		J::WrathfulJoker | J::Arrowhead => masks.suit[0],
		J::GluttenousJoker | J::OnyxAgate => masks.suit[2],
		J::Ancient => masks.ancient,
		J::Scholar => rank(14),
		J::WalkieTalkie => rank(10) | rank(4),
		J::Fibonacci => rank(2) | rank(3) | rank(5) | rank(8) | rank(14),
		J::EvenSteven => rank(2) | rank(4) | rank(6) | rank(8) | rank(10),
		J::OddTodd => rank(3) | rank(5) | rank(7) | rank(9) | rank(14),
		J::Triboulet => rank(12) | rank(13),
		J::Hack => rank(2) | rank(3) | rank(4) | rank(5),
		J::Wee => rank(2),
		J::J8Ball => rank(8),
		J::Idol => masks.idol,
		J::Ticket if midas => masks.gold & live | masks.face,
		J::Ticket => masks.gold & live,
		J::LuckyCat => masks.lucky & live,
		J::ScaryFace | J::Smiley | J::Photograph | J::Business | J::SockAndBuskin => masks.face,
		J::MidasMask => return Some(masks.face != 0 || (vampire && masks.stone != 0)),
		_ => return None,
	};
	// (8 Ball's Tarot needs a free consumable slot.)
	let room = a.kind != J::J8Ball || cx.rooms > 0.0;
	Some(room && (mask != 0 || vampire))
}

/// [`possible`] for the jokers that need a poker hand (or the scoring cards
/// of one) in the play: the hand can be made of the hand's cards. `None` for
/// the other jokers.
fn hand_possible(cx: &Ctx<'_>, a: Actor) -> Option<bool> {
	use Joker as J;
	let masks = &cx.m;
	let can = |hand: HandType| cx.hands.contains(hand);
	let vampire = has_vampire(cx);
	Some(match a.kind {
		J::Superposition => cx.rooms > 0.0 && can(HandType::Straight) && masks.rank[14] != 0,
		J::Seance => cx.rooms > 0.0 && can(HandType::StraightFlush),
		J::Trousers => can(HandType::TwoPair),
		J::Runner => can(HandType::Straight),
		J::TodoList => cx.ability(a).to_do.is_some_and(can),
		J::CardSharp => {
			let hands = &cx.g.hands;
			HandType::ALL
				.into_iter()
				.any(|hand| hands[hand].played_this_round > 0.0 && can(hand))
		}
		// (Four scoring cards: two pair, four of a kind, a straight, a flush.)
		J::FlowerPot => {
			// (Its suits count debuffed cards.)
			let any = &cx.suit_any;
			let wild = count(any[0] & any[1] & any[2] & any[3]);
			let suits = any.iter().filter(|&&s| s != 0).count();
			let four = cx.splash
				|| can(HandType::TwoPair)
				|| can(HandType::FourOfAKind)
				|| can(HandType::Straight)
				|| can(HandType::Flush);
			(suits + wild >= 4 && four) || vampire
		}
		// (Two scoring cards: a pair, a straight, a flush.)
		J::SeeingDouble => {
			let two =
				cx.splash || can(HandType::Pair) || can(HandType::Straight) || can(HandType::Flush);
			let clubs = masks.suit[2];
			let suits = clubs != 0 && (masks.suit[0] | masks.suit[1] | masks.suit[3]) & !clubs != 0
				|| count(clubs) >= 2;
			(suits && two) || vampire
		}
		J::Obelisk => HandType::ALL
			.into_iter()
			.any(|hand| can(hand) && !played_most(cx, hand)),
		_ => return hand_joker(a.kind).map(|(hand, _)| can(hand)),
	})
}

/// Whether the joker-pass effect of `a` is real for any hand the boss does
/// not debuff, whatever the cards (a state test only).
fn any_play(cx: &Ctx<'_>, a: Actor) -> bool {
	use Joker as J;
	let g = cx.g;
	let ab = cx.ability(a);
	if a.kind != J::SeeingDouble
		&& a.kind != J::Obelisk
		&& hand_joker(a.kind).is_none()
		&& ab.x_mult > 1.0
	{
		return true;
	}
	match a.kind {
		J::Abstract
		| J::Misprint
		| J::Stuntman
		| J::Supernova
		| J::GrosMichel
		| J::Cavendish
		| J::GreenJoker => true,
		J::MysticSummit => g.round.discards_left == 0.0,
		J::Banner => g.round.discards_left > 0.0,
		J::BlueJoker => !g.areas.deck.is_empty(),
		J::Erosion => g.run.starting_deck_size - num::float(g.areas.playing_card_count()) > 0.0,
		J::FortuneTeller => g.history.consumable_usage_tarot > 0.0,
		J::Stencil => ab.x_mult != 1.0,
		J::Wee | J::Square | J::Runner | J::IceCream => ab.chips != 0.0,
		J::Castle => ab.chips > 0.0,
		J::Stone => ab.stone_tally > 0.0,
		J::SteelJoker => ab.steel_tally > 0.0,
		J::DriversLicense => ab.driver_tally >= 16.0,
		J::Joker => ab.mult != 0.0,
		J::Ceremonial | J::Swashbuckler | J::Trousers | J::Flash | J::Popcorn | J::RedCard => {
			ab.mult > 0.0
		}
		J::Caino => ab.caino_xmult > 1.0,
		_ => false,
	}
}
