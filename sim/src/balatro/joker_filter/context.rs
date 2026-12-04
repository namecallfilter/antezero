//! What the trigger rules read of a decision: the jokers each slot acts as,
//! and the hand cards as bit sets of hand positions.

use crate::balatro::hand_eval::straight_lut;
use crate::card::{Ability, Card, Kind, PlayingCard, SuitTest};
use crate::data::{
	BlindKind, Enhancement, HandSet, HandType, JOKER_COUNT, Joker, Rank, Seal, Suit,
};
use crate::game::Game;
use crate::hand_eval::EvalFlags;
use crate::num;

/// The most hand cards the rules look at (bits of a `u64`).
const MAX_RULE_HAND: usize = 64;
/// The most jokers the rules look at.
pub(super) const MAX_RULE_JOKERS: usize = 32;

/// The positions of the set bits of a bit set, lowest first.
#[derive(Clone, Debug)]
pub(super) struct Bits(pub(super) u64);

impl Iterator for Bits {
	type Item = usize;

	fn next(&mut self) -> Option<usize> {
		if self.0 == 0 {
			return None;
		}
		let i = num::index(self.0.trailing_zeros());
		self.0 &= self.0 - 1;
		Some(i)
	}
}

/// The bit of position `i`.
pub(super) fn bit(i: usize) -> u64 {
	1u64 << i
}

/// The number of set bits of `m`.
pub(super) fn count(m: u64) -> usize {
	num::index(m.count_ones())
}

/// A joker acting: the slot it is called for (`slot`, whose place in the
/// joker order it takes), the card whose logic runs (`target`, a copier's
/// copied joker) and whether it runs for a copier (`bp`, "blueprinted").
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Actor {
	pub(super) slot: usize,
	pub(super) target: usize,
	pub(super) kind: Joker,
	pub(super) bp: bool,
}

/// The joker slot `slot` acts as (`calc_joker_copy`): itself, or what a
/// Blueprint or Brainstorm copies down its chain. `None` for a debuffed
/// joker, a copier of nothing (or of a debuffed joker, or a loop), and a
/// slot that holds no joker.
fn resolve(jokers: &[Card], slot: usize) -> Option<Actor> {
	let mut cur = slot;
	let mut depth = 0usize;
	loop {
		let c = jokers.get(cur)?;
		if c.core.debuff {
			return None;
		}
		let Kind::Joker(j) = c.kind else {
			return None;
		};
		if !matches!(j, Joker::Blueprint | Joker::Brainstorm) {
			return Some(Actor {
				slot,
				target: cur,
				kind: j,
				bp: cur != slot,
			});
		}
		let next = if j == Joker::Blueprint { cur + 1 } else { 0 };
		if next >= jokers.len() || next == cur {
			return None;
		}
		depth += 1;
		if depth > jokers.len() + 1 {
			return None;
		}
		cur = next;
	}
}

/// Card tests as bit sets of hand positions.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct CardMasks {
	/// `is_face` (Pareidolia; never a debuffed card).
	pub(super) face: u64,
	/// `is_suit(s, Scoring)` for [`Suit::ALL`] (never a debuffed card).
	pub(super) suit: [u64; 4],
	/// The cards of each effective rank id (`get_id`; a Stone card has none).
	pub(super) rank: [u64; 15],
	pub(super) stone: u64,
	pub(super) glass: u64,
	pub(super) lucky: u64,
	pub(super) gold: u64,
	pub(super) steel: u64,
	/// The Idol's card, scoring.
	pub(super) idol: u64,
	/// Ancient Joker's suit, scoring.
	pub(super) ancient: u64,
}

/// What the card tests read of the game besides the card.
#[derive(Clone, Copy, Debug)]
pub(super) struct CardTests {
	pareidolia: bool,
	smeared: bool,
	idol: (Rank, Suit),
	ancient: Suit,
}

impl CardTests {
	/// Adds hand card `i`, `c`, to `m`.
	pub(super) fn add(self, m: &mut CardMasks, i: usize, c: &PlayingCard) {
		let b = bit(i);
		if c.is_face(self.pareidolia) {
			m.face |= b;
		}
		for (q, s) in Suit::ALL.into_iter().enumerate() {
			if c.is_suit(s, SuitTest::Scoring, self.smeared) {
				m.suit[q] |= b;
			}
		}
		if let Some(r) = c.effective_rank() {
			m.rank[usize::from(r.id())] |= b;
		}
		match c.enhancement {
			Enhancement::Stone => m.stone |= b,
			Enhancement::Glass => m.glass |= b,
			Enhancement::Lucky => m.lucky |= b,
			Enhancement::Gold => m.gold |= b,
			Enhancement::Steel => m.steel |= b,
			_ => {}
		}
		if c.effective_rank() == Some(self.idol.0)
			&& c.is_suit(self.idol.1, SuitTest::Scoring, self.smeared)
		{
			m.idol |= b;
		}
		if c.is_suit(self.ancient, SuitTest::Scoring, self.smeared) {
			m.ancient |= b;
		}
	}
}

/// The poker hands a play of at most five of the cards with the rank masks
/// of `m` and the flush-suit counts `flush` may contain: as many cards of a
/// rank as a group needs, five (four with Four Fingers) of a suit, the ranks
/// of a straight.
fn possible_hands(m: &CardMasks, flush: [usize; 4], flags: EvalFlags) -> HandSet {
	use HandType as H;
	let mut counts = [0usize; 15];
	let mut ranks = 0usize;
	for (id, n) in counts.iter_mut().enumerate().skip(2) {
		*n = count(m.rank[id]);
		if *n > 0 {
			ranks |= 1 << (id - 2);
		}
	}
	let at_least = |k: usize| counts.iter().filter(|&&n| n >= k).count();
	let need = if flags.four_fingers { 4 } else { 5 };
	let fl = flush.iter().any(|&n| n >= need);
	let mode = usize::from(flags.four_fingers) * 2 + usize::from(flags.shortcut);
	let st = straight_lut()[mode][ranks] != 0;
	let mut h = HandSet::default();
	let mut add = |hand: H, ok: bool| {
		if ok {
			h.insert(hand);
		}
	};
	add(H::HighCard, true);
	add(H::Pair, at_least(2) >= 1);
	add(H::TwoPair, at_least(2) >= 2);
	add(H::ThreeOfAKind, at_least(3) >= 1);
	add(H::FullHouse, at_least(3) >= 1 && at_least(2) >= 2);
	add(H::FourOfAKind, at_least(4) >= 1);
	add(H::FiveOfAKind, at_least(5) >= 1);
	add(H::Flush, fl);
	add(H::Straight, st);
	add(H::StraightFlush, fl && st);
	add(H::FlushHouse, fl && at_least(3) >= 1 && at_least(2) >= 2);
	add(H::FlushFive, fl && at_least(5) >= 1);
	h
}

/// A `before` effect that changes the enhancements of the scoring cards,
/// in joker order: Midas Mask gilds the faces, Vampire drains the
/// enhancements.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Retouch {
	Midas,
	Vampire,
}

/// A joker that retouches the scoring cards, and its slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Retouching {
	pub(super) slot: usize,
	pub(super) kind: Retouch,
}

/// What the rules read of the game as it is now.
pub(in crate::balatro) struct Ctx<'g> {
	pub(super) g: &'g Game,
	actors: [Option<Actor>; MAX_RULE_JOKERS],
	nj: usize,
	/// The hand cards (at most [`MAX_RULE_HAND`]).
	pub(super) all: u64,
	/// The hand cards the player cannot see (face down, with
	/// `hide_face_down`): in no other bit set, since every card test of
	/// theirs is unknown.
	pub(super) down: u64,
	pub(super) debuff: u64,
	/// Blackboard's test.
	pub(super) black: u64,
	/// `is_suit(s, IgnoreDebuff)` for [`Suit::ALL`] (Flower Pot's test).
	pub(super) suit_any: [u64; 4],
	/// Cards Vampire drains: enhanced, not debuffed, not drained before.
	pub(super) drain: u64,
	/// Castle's suit, not debuffed.
	pub(super) castle: u64,
	/// Mail-In Rebate's rank, not debuffed.
	pub(super) mail: u64,
	/// Gold Seals and Red Seals, not debuffed.
	pub(super) gold_seal: u64,
	pub(super) red_seal: u64,
	pub(super) m: CardMasks,
	pub(super) tests: CardTests,
	pub(super) flags: EvalFlags,
	pub(super) splash: bool,
	/// The jokers acting as each kind, by [`Joker::index`].
	acting: [u8; JOKER_COUNT],
	/// The jokers acting as DNA.
	pub(super) dna: u32,
	pub(super) has_baron: bool,
	pub(super) has_moon: bool,
	pub(super) has_fist: bool,
	pub(super) has_parking: bool,
	pub(super) has_bloodstone: bool,
	pub(super) has_8ball: bool,
	pub(super) has_space: bool,
	pub(super) has_business: bool,
	/// A Trading Card acting for itself.
	pub(super) has_trading: bool,
	/// A Sixth Sense acting for itself.
	pub(super) has_sixth: bool,
	/// A non-debuffed Oops! All 6s is held.
	pub(super) oops_held: bool,
	/// The consumable slots free once the queued cards arrive.
	pub(super) rooms: f64,
	pub(super) hook: bool,
	/// The jokers that change the scoring cards' enhancements before they
	/// score, by slot.
	pub(super) retouch: [Retouching; MAX_RULE_JOKERS],
	pub(super) n_retouch: usize,
	/// The poker hands some play of at most five hand cards may contain
	/// (a necessary condition from the whole hand's ranks and suits).
	pub(super) hands: HandSet,
}

impl<'g> Ctx<'g> {
	/// The rules' view of `g`. Call `g.update_derived()` first: the joker
	/// values derived from the deck (Stencil, Steel Joker, ...) are read as
	/// they are.
	///
	/// With `hide` (`hide_face_down`), the rules see what the player sees:
	/// a face-down hand card is in [`down`](Self::down) and passes no card
	/// test, and while a joker lies face down (The Amber Acorn) no slot acts
	/// as a joker (see the module docs).
	pub(in crate::balatro) fn new(g: &'g Game, hide: bool) -> Ctx<'g> {
		let jokers = &g.areas.jokers;
		let jokers_hidden = hide && jokers.iter().any(|c| c.core.face_down);
		let nj = if jokers_hidden {
			0
		} else {
			jokers.len().min(MAX_RULE_JOKERS)
		};
		let mut actors = [None; MAX_RULE_JOKERS];
		for (i, a) in actors.iter_mut().enumerate().take(nj) {
			*a = resolve(jokers, i);
		}
		let round = &g.round;
		let smeared = g.areas.smeared();
		let tests = CardTests {
			pareidolia: g.areas.pareidolia(),
			smeared,
			idol: (round.idol_card.rank, round.idol_card.suit),
			ancient: round.ancient_suit,
		};
		let limits = &g.areas.limits.consumables;
		let mut cx = Ctx {
			g,
			actors,
			nj,
			all: 0,
			down: 0,
			debuff: 0,
			black: 0,
			suit_any: [0; 4],
			drain: 0,
			castle: 0,
			mail: 0,
			gold_seal: 0,
			red_seal: 0,
			m: CardMasks::default(),
			tests,
			flags: g.areas.eval_flags(),
			acting: [0; JOKER_COUNT],
			splash: g.areas.has_joker(Joker::Splash),
			dna: 0,
			has_baron: false,
			has_moon: false,
			has_fist: false,
			has_parking: false,
			has_bloodstone: false,
			has_8ball: false,
			has_space: false,
			has_business: false,
			has_trading: false,
			has_sixth: false,
			oops_held: jokers
				.iter()
				.any(|c| c.is_joker(Joker::Oops) && !c.core.debuff),
			rooms: limits.limit
				- (num::float(g.areas.consumables.len()) + g.areas.consumable_buffer),
			hook: g.blind.active(BlindKind::Hook),
			retouch: [Retouching {
				slot: 0,
				kind: Retouch::Midas,
			}; MAX_RULE_JOKERS],
			n_retouch: 0,
			hands: HandSet::default(),
		};
		let mut flush = [0usize; 4];
		let hand = g.areas.hand.cards.iter().take(MAX_RULE_HAND);
		for (i, c) in hand.enumerate() {
			cx.all |= bit(i);
			if hide && c.core.face_down {
				cx.down |= bit(i);
			} else {
				cx.note_card(i, c, &mut flush);
			}
		}
		cx.hands = possible_hands(&cx.m, flush, cx.flags);
		for a in actors.iter().take(nj).flatten() {
			cx.note_actor(*a);
		}
		cx
	}

	/// Adds the face-up hand card `i`, `c`, to the card tests, and its
	/// flush suits to `flush`.
	fn note_card(&mut self, i: usize, c: &PlayingCard, flush: &mut [usize; 4]) {
		let b = bit(i);
		let round = &self.g.round;
		let smeared = self.tests.smeared;
		self.tests.add(&mut self.m, i, c);
		if c.core.debuff {
			self.debuff |= b;
		}
		if c.is_black(smeared) {
			self.black |= b;
		}
		for (q, s) in Suit::ALL.into_iter().enumerate() {
			flush[q] += usize::from(c.is_suit(s, SuitTest::Flush, smeared));
			if c.is_suit(s, SuitTest::IgnoreDebuff, smeared) {
				self.suit_any[q] |= b;
			}
		}
		if c.enhancement != Enhancement::Base && !c.core.debuff && !c.vampired {
			self.drain |= b;
		}
		if !c.core.debuff && c.is_suit(round.castle_suit, SuitTest::Scoring, smeared) {
			self.castle |= b;
		}
		if !c.core.debuff && c.effective_rank() == Some(round.mail_rank.rank) {
			self.mail |= b;
		}
		if !c.core.debuff && c.seal == Some(Seal::Gold) {
			self.gold_seal |= b;
		}
		if !c.core.debuff && c.seal == Some(Seal::Red) {
			self.red_seal |= b;
		}
	}

	/// Counts the joker `actor` in the cross-joker facts.
	fn note_actor(&mut self, actor: Actor) {
		self.acting[actor.kind.index()] += 1;
		match actor.kind {
			Joker::Dna => self.dna += 1,
			Joker::Baron => self.has_baron = true,
			Joker::ShootTheMoon => self.has_moon = true,
			Joker::RaisedFist => self.has_fist = true,
			Joker::ReservedParking => self.has_parking = true,
			Joker::Bloodstone => self.has_bloodstone = true,
			Joker::J8Ball => self.has_8ball = true,
			Joker::Space => self.has_space = true,
			Joker::Business => self.has_business = true,
			Joker::Trading if !actor.bp => self.has_trading = true,
			Joker::SixthSense if !actor.bp => self.has_sixth = true,
			// (At most one per actor: the array has a place for each.)
			Joker::MidasMask | Joker::Vampire if !actor.bp => {
				let kind = if actor.kind == Joker::MidasMask {
					Retouch::Midas
				} else {
					Retouch::Vampire
				};
				self.retouch[self.n_retouch] = Retouching {
					slot: actor.slot,
					kind,
				};
				self.n_retouch += 1;
			}
			_ => {}
		}
	}

	/// The joker slot `slot` acts as, if any.
	pub(super) fn actor(&self, slot: usize) -> Option<Actor> {
		self.actors.get(slot).copied().flatten()
	}

	/// The joker slots (at most [`MAX_RULE_JOKERS`]) whose actors the rules
	/// know.
	pub(super) fn n_jokers(&self) -> usize {
		self.nj
	}

	/// The number of jokers acting as `kind`.
	pub(super) fn n_acting(&self, kind: Joker) -> u32 {
		u32::from(self.acting[kind.index()])
	}

	/// The actors of every slot.
	pub(super) fn actors(&self) -> impl Iterator<Item = Actor> + '_ {
		self.actors.iter().take(self.nj).flatten().copied()
	}

	pub(super) fn card(&self, i: usize) -> &PlayingCard {
		&self.g.areas.hand.cards[i]
	}

	pub(super) fn ability(&self, a: Actor) -> &Ability {
		&self.g.areas.jokers[a.target].ability
	}

	/// The `before` retouches of the scoring cards, in joker order.
	pub(super) fn retouches(&self) -> &[Retouching] {
		&self.retouch[..self.n_retouch]
	}

	/// Whether the joker `a` is being sliced (Ceremonial Dagger), which
	/// stops Hologram.
	pub(super) fn sliced(&self, a: Actor) -> bool {
		self.g.areas.jokers[a.target].getting_sliced
	}
}
