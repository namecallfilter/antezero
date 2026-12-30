//! The search over a decision's candidates: which jokers some legal action
//! triggers, and, under a filter, which actions and pick sets trigger all
//! of the filter's jokers.

use super::actions::{
	add_card_fires, discard_fires, discard_possible, sell_joker_fires, sell_other_fires,
	sell_possible, targets_matter, use_fires, use_possible,
};
use super::context::{Bits, Ctx, count};
use super::play::{Held, Play};
use super::possible;
use crate::balatro::action_ids::{
	ACT_BUY, ACT_BUY_USE, ACT_DISCARD, ACT_PICK, ACT_PLAY, ACT_PLAY_HAND, ACT_SELL_CONS,
	ACT_SELL_JOKER, ACT_TRIGGER_JOKER, ACT_USE_CONS, MAX_PICKS, N_ACTIONS, N_SEL_VERBS,
	SEL_VERB_DISCARD, SEL_VERB_PICK, SEL_VERB_PLAY, SEL_VERB_PLAY_HAND, SEL_VERB_USE_CONS,
	sel_verb_action,
};
use crate::balatro::hand_eval::{HS_ANY, MAX_HAND, N_HANDS};
use crate::balatro::legal::{Legal, SelSpec};
use crate::balatro::obs::{MAX_CONS, MAX_JOKERS, MAX_PACK, MAX_SHOP};
use crate::card::{AnyCard, Card, CardLike};
use crate::num;

/// The entries of the filter's part of the hand context before its pick
/// sets: the filter's joker slots, the triggerable ones, and the number of
/// pick sets listed.
pub(in crate::balatro) const FILTER_HDR: usize = 3;

/// A pick set the filter allows: its cards (forced ones left out) and the
/// selection verbs it is legal for (bit `v` for selection verb `v`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::balatro) struct PickSet {
	pub(in crate::balatro) picks: u32,
	pub(in crate::balatro) verbs: u32,
}

/// What the search found for a decision; its buffers are reused from one
/// decision to the next.
#[derive(Clone, Debug, Default)]
pub(in crate::balatro) struct FilterEval {
	/// The joker slots that some legal action triggers.
	trig: u32,
	/// The joker slots that can join the filter.
	can_add: u32,
	/// With a filter: the pick sets that satisfy it.
	list: Vec<PickSet>,
	/// With a filter: the actions without picks that satisfy it.
	plain_ok: Vec<usize>,
	/// The held-card outcomes of the play being looked at.
	held: Vec<Held>,
}

impl FilterEval {
	/// The joker slots that some legal action triggers.
	pub(in crate::balatro) fn triggerable(&self) -> u32 {
		self.trig
	}

	/// With a filter, the pick sets that satisfy it (empty otherwise).
	pub(in crate::balatro) fn selections(&self) -> &[PickSet] {
		&self.list
	}

	/// Forgets the decision: nothing is triggerable.
	pub(in crate::balatro) fn clear(&mut self) {
		self.trig = 0;
		self.can_add = 0;
		self.list.clear();
		self.plain_ok.clear();
	}

	/// Writes the filter's part of the hand context: the filter, the
	/// triggerable jokers, the number of listed pick sets, then the
	/// `max_sels` slots of the pick sets and those of their verbs. Only the
	/// listed ones are written: the slots past the count hold whatever they
	/// held (a reader masks them by the count, as `FilterMasker` does; zeroing
	/// them costs a 4 KB fill per environment and step).
	pub(in crate::balatro) fn write_ctx(&self, out: &mut [i32], filter: u32, max_sels: usize) {
		out[0] = filter.cast_signed();
		out[1] = self.trig.cast_signed();
		out[2] = i32::try_from(self.list.len()).expect("at most 65536 pick sets");
		let (picks, verbs) = out[FILTER_HDR..].split_at_mut(max_sels);
		for ((p, v), s) in picks.iter_mut().zip(verbs).zip(&self.list) {
			*p = s.picks.cast_signed();
			*v = s.verbs.cast_signed();
		}
	}

	/// The mask `m` (the legal actions without the filter) under the filter
	/// `filter`: the actions that satisfy it, and the jokers that can join
	/// it.
	pub(in crate::balatro) fn apply(&self, m: &mut [u8; N_ACTIONS], filter: u32) {
		if filter != 0 {
			let mut out = [0u8; N_ACTIONS];
			for &a in &self.plain_ok {
				out[a] = m[a];
			}
			for s in &self.list {
				for v in Bits(u64::from(s.verbs)) {
					out[sel_verb_action(v)] = 1;
				}
			}
			*m = out;
		}
		for i in 0..MAX_JOKERS {
			m[ACT_TRIGGER_JOKER + i] = u8::from(self.can_add >> i & 1 != 0);
		}
	}
}

/// The cards that may be picked for selection verb `v` under the listed
/// selections after the picks `p` (forced cards left out), and whether the
/// picks may stop.
pub(in crate::balatro) fn list_picks(list: &[PickSet], v: usize, p: u32) -> (u32, bool) {
	let mut cards = 0u32;
	let mut stop = false;
	for s in list {
		if s.verbs >> v & 1 != 0 && s.picks & p == p {
			cards |= s.picks & !p;
			stop |= s.picks == p;
		}
	}
	(cards, stop)
}

/// The spec of selection verb `v` under the listed selections: the fewest
/// and the most cards, and the cards that may be picked first.
pub(in crate::balatro) fn list_spec(list: &[PickSet], v: usize) -> Option<SelSpec> {
	let mut lo = usize::MAX;
	let mut hi = 0;
	let mut eligible = 0;
	for s in list.iter().filter(|s| s.verbs >> v & 1 != 0) {
		let k = num::index(s.picks.count_ones());
		lo = lo.min(k);
		hi = hi.max(k);
		eligible |= s.picks;
	}
	(lo <= hi).then_some(SelSpec { lo, hi, eligible })
}

/// What may be done with one pick set.
#[derive(Clone, Copy, Default)]
struct SelVerbs {
	play: bool,
	discard: bool,
	/// The selection verbs that use a consumable on the picks.
	uses: u32,
}

/// The card target-use verb `v` uses, if its targets can matter.
fn target_card<'g>(legal: &Legal<'g>, v: usize) -> Option<&'g Card> {
	let areas = &legal.g.areas;
	let c = if v < SEL_VERB_PICK {
		areas.consumables.get(v - SEL_VERB_USE_CONS)?
	} else {
		areas.pack_cards.get(v - SEL_VERB_PICK)?.as_card()?
	};
	targets_matter(c).then_some(c)
}

/// The search over a decision's candidates.
struct Search<'a, 'g> {
	cx: &'a Ctx<'g>,
	legal: &'a Legal<'a>,
	m: &'a [u8; N_ACTIONS],
	/// The joker slots covered (at most [`MAX_JOKERS`]).
	slots: u32,
	/// The slots that may trigger on a play, a discard, a use, a sale.
	may_play: u32,
	may_discard: u32,
	may_use: u32,
	may_sell: u32,
	forced: u64,
	play_spec: Option<SelSpec>,
	/// The fewest cards a play holds, forced ones included.
	play_lo: usize,
	discard_spec: Option<SelSpec>,
	/// The specs of the target-use verbs whose targets can matter.
	use_specs: [Option<SelSpec>; N_SEL_VERBS],
	/// The verbs that `use_specs` has a spec for, as a bit set.
	use_verbs: u32,
}

impl<'a, 'g> Search<'a, 'g> {
	fn new(cx: &'a Ctx<'g>, legal: &'a Legal<'a>, m: &'a [u8; N_ACTIONS]) -> Self {
		let mut s = Search {
			cx,
			legal,
			m,
			slots: 0,
			may_play: 0,
			may_discard: 0,
			may_use: 0,
			may_sell: 0,
			forced: 0,
			play_spec: None,
			play_lo: legal.core.map_or(1, |c| c.lo),
			discard_spec: None,
			use_specs: [None; N_SEL_VERBS],
			use_verbs: 0,
		};
		// (Plays and discards only while a hand is selected.)
		let hand_verbs = m[ACT_PLAY] != 0
			|| m[ACT_DISCARD] != 0
			|| (0..N_HANDS - 1).any(|h| m[ACT_PLAY_HAND + h] != 0);
		for slot in 0..cx.n_jokers().min(MAX_JOKERS) {
			let Some(a) = cx.actor(slot) else {
				continue;
			};
			let b = 1u32 << slot;
			s.slots |= b;
			if hand_verbs && possible::possible(cx, a) {
				s.may_play |= b;
			}
			if hand_verbs && discard_possible(cx, a) {
				s.may_discard |= b;
			}
			if use_possible(cx, a) {
				s.may_use |= b;
			}
			if sell_possible(a) {
				s.may_sell |= b;
			}
		}
		let hand = &legal.g.areas.hand.cards;
		if hand.is_empty() {
			return s;
		}
		s.forced = u64::from(legal.forced_bits());
		if s.may_play != 0 {
			s.play_spec = legal.select_spec(SEL_VERB_PLAY, m);
		}
		if s.may_discard != 0 {
			s.discard_spec = legal.select_spec(SEL_VERB_DISCARD, m);
		}
		if s.may_use != 0 {
			let verbs = (SEL_VERB_USE_CONS..SEL_VERB_USE_CONS + MAX_CONS)
				.chain(SEL_VERB_PICK..SEL_VERB_PICK + MAX_PACK);
			for v in verbs {
				if target_card(legal, v).is_some() {
					s.use_specs[v] = legal.select_spec(v, m);
					s.use_verbs |= u32::from(s.use_specs[v].is_some()) << v;
				}
			}
		}
		s
	}

	/// The slots that may trigger at all.
	fn reachable(&self) -> u32 {
		self.slots & (self.may_play | self.may_discard | self.may_use | self.may_sell)
	}

	/// The joker slots (among `want`) that `use` of the card `c` with no
	/// targets triggers.
	fn use_plain(&self, c: &Card, want: u32) -> u32 {
		let mut t = 0;
		for slot in Bits(u64::from(want & self.may_use)) {
			if use_fires(self.cx, slot, c, 0) {
				t |= 1 << slot;
			}
		}
		t
	}

	/// The joker slots (among `want`) that `f` says trigger.
	fn each(want: u32, f: impl Fn(usize) -> bool) -> u32 {
		let mut t = 0;
		for slot in Bits(u64::from(want)) {
			if f(slot) {
				t |= 1 << slot;
			}
		}
		t
	}

	/// The joker slots (among `want`) that the action `a`, taking no cards,
	/// triggers.
	fn plain(&self, a: usize, want: u32) -> u32 {
		let cx = self.cx;
		let areas = &self.legal.g.areas;
		let add_card = |want: u32| Self::each(want, |slot| add_card_fires(cx, slot));
		if (ACT_SELL_JOKER..ACT_SELL_JOKER + MAX_JOKERS).contains(&a) {
			let sold = a - ACT_SELL_JOKER;
			Self::each(want & self.may_sell, |slot| {
				sell_joker_fires(cx, slot, sold)
			})
		} else if (ACT_SELL_CONS..ACT_SELL_CONS + MAX_CONS).contains(&a) {
			Self::each(want & self.may_sell, |slot| sell_other_fires(cx, slot))
		} else if (ACT_USE_CONS..ACT_USE_CONS + MAX_CONS).contains(&a) {
			areas
				.consumables
				.get(a - ACT_USE_CONS)
				.map_or(0, |c| self.use_plain(c, want))
		} else if (ACT_BUY_USE..ACT_BUY_USE + MAX_SHOP).contains(&a) {
			match areas.shop_jokers.get(a - ACT_BUY_USE) {
				Some(AnyCard::Card(c)) => self.use_plain(c, want),
				_ => 0,
			}
		} else if (ACT_PICK..ACT_PICK + MAX_PACK).contains(&a) {
			match areas.pack_cards.get(a - ACT_PICK) {
				Some(AnyCard::Card(c)) if c.kind.is_consumable() => self.use_plain(c, want),
				Some(AnyCard::Playing(_)) => add_card(want),
				_ => 0,
			}
		} else if (ACT_BUY..ACT_BUY + MAX_SHOP).contains(&a) {
			match areas.shop_jokers.get(a - ACT_BUY) {
				Some(AnyCard::Playing(_)) => add_card(want),
				_ => 0,
			}
		} else {
			0
		}
	}

	/// Whether the legal action `a` takes no cards here and may trigger a
	/// joker (a selection verb without targets counts).
	fn is_plain(&self, a: usize) -> bool {
		if self.m[a] == 0 {
			return false;
		}
		let takes_cards = |v: usize| self.legal.select_spec(v, self.m).is_some();
		if (ACT_PICK..ACT_PICK + MAX_PACK).contains(&a) {
			!takes_cards(SEL_VERB_PICK + (a - ACT_PICK))
		} else if (ACT_USE_CONS..ACT_USE_CONS + MAX_CONS).contains(&a) {
			!takes_cards(SEL_VERB_USE_CONS + (a - ACT_USE_CONS))
		} else {
			(ACT_BUY..ACT_BUY + MAX_SHOP).contains(&a)
				|| (ACT_BUY_USE..ACT_BUY_USE + MAX_SHOP).contains(&a)
				|| (ACT_SELL_JOKER..ACT_SELL_JOKER + MAX_JOKERS).contains(&a)
				|| (ACT_SELL_CONS..ACT_SELL_CONS + MAX_CONS).contains(&a)
		}
	}

	/// What may be done with the pick set `p` (forced cards left out).
	fn verbs(&self, p: u32) -> SelVerbs {
		let k = num::index(p.count_ones());
		let fits =
			|s: &Option<SelSpec>| s.is_some_and(|s| s.lo <= k && k <= s.hi && p & !s.eligible == 0);
		// A play must also hold the fewest cards the boss allows (The Psychic's
		// five), as the per-pick rule asks.
		let mut v = SelVerbs {
			play: fits(&self.play_spec) && k + count(self.forced) >= self.play_lo,
			discard: fits(&self.discard_spec),
			uses: 0,
		};
		for verb in Bits(u64::from(self.use_verbs)) {
			if fits(&self.use_specs[verb]) {
				v.uses |= 1 << verb;
			}
		}
		v
	}

	/// The joker slots (among `want`) a play of the pick set `p` triggers.
	fn play(&self, p: u32, want: u32, held: &mut Vec<Held>) -> u32 {
		let want = want & self.may_play;
		if want == 0 {
			return 0;
		}
		let mut play = Play::new(u64::from(p) | self.forced);
		play.outcomes(self.cx, held);
		let mut t = 0;
		for slot in Bits(u64::from(want)) {
			if play.fires(self.cx, slot, held) {
				t |= 1 << slot;
			}
		}
		t
	}

	/// Whether a play of the pick set `p` triggers every joker of `filter` in
	/// one of its outcomes (The Hook's discards), and if so, the joker slots
	/// of `others` that trigger in such an outcome as well.
	fn play_joint(&self, p: u32, filter: u32, others: u32, held: &mut Vec<Held>) -> Option<u32> {
		if filter & !self.may_play != 0 {
			return None;
		}
		let mut play = Play::new(u64::from(p) | self.forced);
		play.outcomes(self.cx, held);
		let mut ok = false;
		let mut with = 0u32;
		for &outcome in held.iter() {
			if !Bits(u64::from(filter)).all(|slot| play.fires_in(self.cx, slot, outcome)) {
				continue;
			}
			ok = true;
			for slot in Bits(u64::from(others & self.may_play & !with)) {
				if play.fires_in(self.cx, slot, outcome) {
					with |= 1 << slot;
				}
			}
		}
		ok.then_some(with)
	}

	/// The joker slots (among `want`) a discard of the pick set `p` triggers.
	fn discard(&self, p: u32, want: u32) -> u32 {
		let s = u64::from(p) | self.forced;
		Self::each(want & self.may_discard, |slot| {
			discard_fires(self.cx, slot, s)
		})
	}

	/// The joker slots (among `want`) the target-use verb `v` triggers on the
	/// pick set `p`.
	fn use_on(&self, v: usize, p: u32, want: u32) -> u32 {
		let Some(c) = target_card(self.legal, v) else {
			return 0;
		};
		let targets = u64::from(p) | self.forced;
		Self::each(want & self.may_use, |slot| {
			use_fires(self.cx, slot, c, targets)
		})
	}

	/// The pick sets of the decision, by size (at most [`MAX_PICKS`] cards of
	/// the first [`MAX_HAND`], forced cards left out), until `f` returns
	/// false.
	fn for_each_pick_set(&self, mut f: impl FnMut(u32) -> bool) {
		let any = self.play_spec.is_some() || self.discard_spec.is_some() || self.use_verbs != 0;
		if !any {
			return;
		}
		let n = self.legal.g.areas.hand.cards.len().min(MAX_HAND);
		let mut free = [0usize; MAX_HAND];
		let mut nf = 0;
		for i in (0..n).filter(|&i| self.forced >> i & 1 == 0) {
			free[nf] = i;
			nf += 1;
		}
		let mut idx = [0usize; MAX_PICKS];
		for k in 0..=MAX_PICKS.min(nf) {
			// The k-subsets of `free`, in lexicographic order.
			for (j, x) in idx.iter_mut().enumerate().take(k) {
				*x = j;
			}
			loop {
				let mut p = 0u32;
				for &j in &idx[..k] {
					p |= 1 << free[j];
				}
				if !f(p) {
					return;
				}
				let Some(j) = (0..k).rev().find(|&j| idx[j] < nf - k + j) else {
					break;
				};
				idx[j] += 1;
				for t in j + 1..k {
					idx[t] = idx[t - 1] + 1;
				}
			}
		}
	}
}

/// Searches the decision of `legal` under the mask `m` (the legal actions
/// without the filter) and the filter `filter` into `out`, listing at most
/// `max_sels` pick sets.
pub(in crate::balatro) fn evaluate(
	cx: &Ctx<'_>, legal: &Legal<'_>, m: &[u8; N_ACTIONS], filter: u32, max_sels: usize,
	out: &mut FilterEval,
) {
	let s = Search::new(cx, legal, m);
	out.clear();
	let held = &mut out.held;
	let plain_actions = (ACT_BUY..ACT_BUY + MAX_SHOP)
		.chain(ACT_BUY_USE..ACT_BUY_USE + MAX_SHOP)
		.chain(ACT_PICK..ACT_PICK + MAX_PACK)
		.chain(ACT_SELL_JOKER..ACT_SELL_JOKER + MAX_JOKERS)
		.chain(ACT_SELL_CONS..ACT_SELL_CONS + MAX_CONS)
		.chain(ACT_USE_CONS..ACT_USE_CONS + MAX_CONS)
		.filter(|&a| s.is_plain(a));
	// Which jokers are triggerable (the observation's): stop once all are
	// found.
	let mut pending = s.reachable();
	for a in plain_actions.clone() {
		if pending == 0 {
			break;
		}
		pending &= !s.plain(a, pending);
	}
	let by_cards = s.may_play | s.may_discard | s.may_use;
	if pending & by_cards != 0 {
		s.for_each_pick_set(|p| {
			let v = s.verbs(p);
			if v.play {
				pending &= !s.play(p, pending, held);
			}
			if v.discard {
				pending &= !s.discard(p, pending);
			}
			for verb in Bits(u64::from(v.uses)) {
				pending &= !s.use_on(verb, p, pending);
			}
			pending & by_cards != 0
		});
	}
	out.trig = s.reachable() & !pending;
	if filter == 0 {
		out.can_add = out.trig;
		return;
	}
	// With a filter: the candidates that trigger all its jokers (in one
	// outcome of a play), and the jokers that trigger with them.
	let mut can_add = 0u32;
	for a in plain_actions {
		if s.plain(a, filter) == filter {
			out.plain_ok.push(a);
			can_add |= s.plain(a, s.slots & !filter & !can_add);
		}
	}
	let list = &mut out.list;
	s.for_each_pick_set(|p| {
		let v = s.verbs(p);
		let mut verbs = 0u32;
		if v.play
			&& let Some(with) = s.play_joint(p, filter, s.slots & !filter & !can_add, held)
		{
			can_add |= with;
			let picked = p | u32::try_from(s.forced).expect("forced cards are among the first 24");
			for h in (0..N_HANDS - 1).chain([HS_ANY]) {
				let (action, verb) = if h == HS_ANY {
					(ACT_PLAY, SEL_VERB_PLAY)
				} else {
					(ACT_PLAY_HAND + h, SEL_VERB_PLAY_HAND + h)
				};
				if m[action] != 0 && legal.hand_picks(h, picked).can_stop {
					verbs |= 1 << verb;
				}
			}
		}
		if v.discard && m[ACT_DISCARD] != 0 && s.discard(p, filter) == filter {
			can_add |= s.discard(p, s.slots & !filter & !can_add);
			verbs |= 1 << SEL_VERB_DISCARD;
		}
		for verb in Bits(u64::from(v.uses)) {
			if m[sel_verb_action(verb)] != 0 && s.use_on(verb, p, filter) == filter {
				can_add |= s.use_on(verb, p, s.slots & !filter & !can_add);
				verbs |= 1 << verb;
			}
		}
		if verbs != 0 && list.len() < max_sels {
			list.push(PickSet { picks: p, verbs });
		}
		true
	});
	out.can_add = can_add;
}
