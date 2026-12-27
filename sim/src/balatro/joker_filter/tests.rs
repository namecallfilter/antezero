//! The joker-trigger rules against the ground truth: clone the game, take
//! the action with its cards, and read which jokers triggered
//! (`Watch::all`). Every candidate of thousands of random states.
//!
//! With face-down cards under `hide_face_down`, the rules may miss triggers
//! but must never claim one that the true cards do not give; and states the
//! player cannot tell apart (face-down cards swapped with unseen ones) must
//! give the same observation, mask and pick sets.
//!
//! The reference makes every helpful roll succeed (`run.probabilities` huge)
//! so that "triggers with a non-zero chance" is one run; The Hook's random
//! discards (and Misprint's random mult) are retried under other seeds when
//! the rule says yes and the first run does not trigger.
//!
//! `JF_STATES=n` sets the number of states (default 3000).

use std::collections::BTreeMap;
use std::fmt::Write;
use std::{env, mem};

use super::actions::{
	add_card_fires, discard_fires, sell_joker_fires, sell_other_fires, targets_matter, use_fires,
};
use super::context::Ctx;
use super::play::Play;
use super::search::PickSet;
use crate::actions::Action;
use crate::balatro::action_ids::{
	ACT_BUY, ACT_BUY_USE, ACT_DISCARD, ACT_PICK, ACT_PLAY, ACT_REORDER_JOKERS, ACT_SELL_CONS,
	ACT_SELL_JOKER, ACT_TRIGGER_JOKER, ACT_USE_CONS, MAX_PICKS, N_ACTIONS, N_SEL_VERBS,
	SEL_VERB_DISCARD, SEL_VERB_PICK, SEL_VERB_PLAY, SEL_VERB_USE_CONS, SPEC_WIDTH, sel_verb_index,
	trigger_joker_slot,
};
use crate::balatro::bal_config::BalConfig;
use crate::balatro::bal_env::BalEnv;
use crate::balatro::hand_eval::{HS_ANY, MAX_HAND};
use crate::balatro::legal::SelSpec;
use crate::balatro::obs::{MAX_CONS, MAX_JOKERS, MAX_PACK, MAX_SHOP, OBS_SIZE, SEL_F};
use crate::card::{AnyCard, Card, CardLike, CardMask, Consumable, Forced, Kind, PlayingCard};
use crate::data::{
	ALL_JOKERS, BlindKind, Enhancement, HandType, Joker, Planet, Seal, Spectral, Tarot,
};
use crate::game::{Game, State, Watch};
use crate::inject::Inject;
use crate::joker::JokerBits;
use crate::num;
use crate::rng::Xorshift;

/// A candidate action with its cards.
#[derive(Clone, Copy, Debug)]
enum Cand {
	Play(u64),
	Discard(u64),
	Act(Action),
}

impl Cand {
	fn class(self) -> &'static str {
		match self {
			Cand::Play(_) => "play",
			Cand::Discard(_) => "discard",
			Cand::Act(Action::SellJoker(_) | Action::SellConsumable(_)) => "sell",
			Cand::Act(_) => "use/buy/pick",
		}
	}
}

/// The jokers that trigger at the end of a round (out of the rules' scope:
/// a play reaches it only by beating the blind, or losing on the last hand).
const END_OF_ROUND: [Joker; 8] = [
	Joker::Golden,
	Joker::Cloud9,
	Joker::Rocket,
	Joker::Satellite,
	Joker::DelayedGrat,
	Joker::Egg,
	Joker::Gift,
	Joker::MrBones,
];

/// The joker kinds `c` triggers in `g`, by the trigger rule (the reference).
fn reference(g: &Game, c: Cand, reseed: Option<&str>, boosted: bool) -> JokerBits {
	let mut x = g.clone();
	x.watch = Watch {
		all: true,
		..Watch::new(None)
	};
	if boosted {
		x.run.probabilities = 1e12;
	}
	if let Some(s) = reseed {
		x.rng.reseed(s);
	}
	let ok = match c {
		Cand::Play(s) => {
			// The whole play, its delayed events included; the blind cannot be
			// beaten, so the round ends only on a lost last hand.
			x.blind.chips = f64::INFINITY;
			x.step(Action::Play(CardMask::from_bits(mask32(s)))).is_ok()
		}
		Cand::Discard(s) => x
			.step(Action::Discard(CardMask::from_bits(mask32(s))))
			.is_ok(),
		Cand::Act(a) => x.step(a).is_ok(),
	};
	assert!(ok, "the reference refused the legal candidate {c:?}");
	x.watch.fired_kinds
}

fn mask32(s: u64) -> u32 {
	u32::try_from(s).expect("picks are among the first 24 hand cards")
}

/// The joker kinds (of the first [`MAX_JOKERS`] slots) the rules say `c`
/// triggers, and those slots.
fn rules_kinds(g: &Game, r: &Ctx<'_>, c: Cand) -> (JokerBits, u32) {
	let mut out = JokerBits::default();
	let mut slots = 0u32;
	let nj = g.areas.jokers.len().min(MAX_JOKERS);
	let mut play = match c {
		Cand::Play(s) => Some(Play::new(s)),
		_ => None,
	};
	let mut held = Vec::new();
	if let Some(p) = &play {
		p.outcomes(r, &mut held);
	}
	for slot in 0..nj {
		let fires = match c {
			Cand::Play(_) => play.as_mut().expect("a play").fires(r, slot, &held),
			Cand::Discard(s) => discard_fires(r, slot, s),
			Cand::Act(Action::SellJoker(i)) => sell_joker_fires(r, slot, usize::from(i)),
			Cand::Act(Action::SellConsumable(_)) => sell_other_fires(r, slot),
			Cand::Act(Action::UseConsumable { index, targets }) => use_fires(
				r,
				slot,
				&g.areas.consumables[usize::from(index)],
				u64::from(targets.bits()),
			),
			Cand::Act(Action::PickPackCard { index, targets }) => {
				match &g.areas.pack_cards[usize::from(index)] {
					AnyCard::Card(card) if card.kind.is_consumable() => {
						use_fires(r, slot, card, u64::from(targets.bits()))
					}
					AnyCard::Playing(_) => add_card_fires(r, slot),
					AnyCard::Card(_) => false,
				}
			}
			Cand::Act(Action::BuyAndUse { index, .. }) => {
				match &g.areas.shop_jokers[usize::from(index)] {
					AnyCard::Card(card) => use_fires(r, slot, card, 0),
					AnyCard::Playing(_) => false,
				}
			}
			Cand::Act(Action::BuyShopCard(index)) => {
				matches!(g.areas.shop_jokers[usize::from(index)], AnyCard::Playing(_))
					&& add_card_fires(r, slot)
			}
			Cand::Act(_) => false,
		};
		if fires && let Kind::Joker(j) = g.areas.jokers[slot].kind {
			out.insert(j);
			slots |= 1 << slot;
		}
	}
	(out, slots)
}

/// The subsets of `free` with `lo..=hi` cards that fit in `eligible`.
fn subsets(free: u32, lo: usize, hi: usize, eligible: u32, out: &mut Vec<u32>) {
	out.clear();
	let idx: Vec<usize> = (0..MAX_HAND).filter(|&i| free >> i & 1 != 0).collect();
	let n = idx.len();
	for m in 0u32..(1u32 << n.min(20)) {
		let k = m.count_ones() as usize;
		if k < lo || k > hi || k > MAX_PICKS {
			continue;
		}
		let mut p = 0u32;
		for (j, &i) in idx.iter().enumerate() {
			if m >> j & 1 != 0 {
				p |= 1 << i;
			}
		}
		if p & !eligible == 0 {
			out.push(p);
		}
	}
}

/// The hand cards that may be picked and those forced into every pick.
struct Picks {
	free: u32,
	forced: u32,
}

impl Picks {
	/// The candidates of using `card` (a consumable, or a pack card) with the
	/// targets `spec` allows (`None`: no targets) by the action `make` makes:
	/// every pick set for The Hanged Man and Cryptid, whose targets can
	/// matter, one for the others.
	fn uses(
		&self, spec: Option<SelSpec>, card: &Card, make: impl Fn(CardMask) -> Action,
		out: &mut Vec<Cand>,
	) {
		let Some(sp) = spec else {
			out.push(Cand::Act(make(CardMask::EMPTY)));
			return;
		};
		let mut sets = Vec::new();
		subsets(self.free, sp.lo, sp.hi, sp.eligible, &mut sets);
		if !targets_matter(card) {
			sets.truncate(1);
		}
		for p in sets {
			out.push(Cand::Act(make(CardMask::from_bits(p | self.forced))));
		}
	}
}

/// Every candidate of the decision of `env` (its legal actions without a
/// filter), with its cards.
fn candidates(env: &BalEnv) -> Vec<Cand> {
	let g = env.game();
	let m = env.action_mask();
	let legal = env.legality();
	let mut out = Vec::new();
	let forced = legal.forced_bits();
	let n = g.areas.hand.cards.len().min(MAX_HAND);
	let free = CardMask::first(n).bits() & !forced;
	let mut sets = Vec::new();
	let spec_of = |v: usize| -> Option<SelSpec> { legal.select_spec(v, &m) };
	if let Some(sp) = spec_of(SEL_VERB_PLAY) {
		subsets(free, sp.lo, sp.hi, sp.eligible, &mut sets);
		// (The per-pick rule also asks for The Psychic's five cards.)
		sets.retain(|&p| legal.hand_picks(HS_ANY, p | forced).can_stop);
		out.extend(sets.iter().map(|&p| Cand::Play(u64::from(p | forced))));
	}
	if let Some(sp) = spec_of(SEL_VERB_DISCARD) {
		subsets(free, sp.lo, sp.hi, sp.eligible, &mut sets);
		out.extend(sets.iter().map(|&p| Cand::Discard(u64::from(p | forced))));
	}
	let picks = Picks { free, forced };
	for i in 0..MAX_CONS {
		if m[ACT_USE_CONS + i] != 0 {
			let index = u8::try_from(i).expect("a small index");
			let make = |targets| Action::UseConsumable { index, targets };
			let card = &g.areas.consumables[i];
			picks.uses(spec_of(SEL_VERB_USE_CONS + i), card, make, &mut out);
		}
	}
	for i in 0..MAX_PACK {
		if m[ACT_PICK + i] != 0 {
			let index = u8::try_from(i).expect("a small index");
			let make = |targets| Action::PickPackCard { index, targets };
			match g.areas.pack_cards[i].as_card() {
				Some(card) => picks.uses(spec_of(SEL_VERB_PICK + i), card, make, &mut out),
				None => out.push(Cand::Act(make(CardMask::EMPTY))),
			}
		}
	}
	for i in 0..MAX_SHOP {
		let index = u8::try_from(i).expect("a small index");
		if m[ACT_BUY_USE + i] != 0 {
			out.push(Cand::Act(Action::BuyAndUse {
				index,
				targets: CardMask::EMPTY,
			}));
		}
		if m[ACT_BUY + i] != 0 {
			out.push(Cand::Act(Action::BuyShopCard(index)));
		}
	}
	for i in 0..MAX_JOKERS {
		if m[ACT_SELL_JOKER + i] != 0 {
			out.push(Cand::Act(Action::SellJoker(
				u8::try_from(i).expect("small"),
			)));
		}
	}
	for i in 0..MAX_CONS {
		if m[ACT_SELL_CONS + i] != 0 {
			out.push(Cand::Act(Action::SellConsumable(
				u8::try_from(i).expect("small"),
			)));
		}
	}
	out
}

/// The jokers the property test injects values into: the scaling ones.
fn scale_up(g: &mut Game, x: u64) {
	for c in &mut g.areas.jokers {
		let Kind::Joker(j) = c.kind else { continue };
		if !x.is_multiple_of(3) {
			continue;
		}
		if j == Joker::Yorick && x.is_multiple_of(2) {
			c.ability.yorick_discards = 2.0;
		}
		match j {
			Joker::Square | Joker::Runner | Joker::Wee | Joker::Castle => c.ability.chips += 8.0,
			Joker::Trousers
			| Joker::RideTheBus
			| Joker::GreenJoker
			| Joker::Flash
			| Joker::RedCard
			| Joker::Ceremonial => c.ability.mult += 3.0,
			Joker::LuckyCat
			| Joker::Hologram
			| Joker::Constellation
			| Joker::Vampire
			| Joker::Obelisk
			| Joker::Glass
			| Joker::Madness
			| Joker::Campfire
			| Joker::Yorick
			| Joker::HitTheRoad => c.ability.x_mult += 0.5,
			Joker::Caino => c.ability.caino_xmult += 1.0,
			Joker::Invisible => c.ability.invis_rounds = 2.0,
			_ => {}
		}
	}
}

/// A random environment state: a new run with random jokers (and Blueprint
/// / Brainstorm copies), enhanced, sealed and debuffed hand cards, some
/// money and a few consumables; `hide` sets `hide_face_down`.
fn random_env(rng: &mut Xorshift, k: u64, hide: bool) -> BalEnv {
	let cfg = BalConfig {
		joker_filters: true,
		hide_face_down: hide,
		..BalConfig::default()
	};
	let mut env = BalEnv::try_new(cfg).expect("a valid config");
	env.reset_index(k);
	let g = env.game_mut();
	let n_jokers = 2 + rng.below(4);
	for _ in 0..n_jokers {
		let j = ALL_JOKERS[rng.below(ALL_JOKERS.len())];
		g.inject(Inject::joker(j));
	}
	if rng.next_u64().is_multiple_of(3) {
		let j = if rng.next_u64().is_multiple_of(2) {
			Joker::Blueprint
		} else {
			Joker::Brainstorm
		};
		g.inject(Inject::joker(j));
		let n = g.areas.jokers.len();
		let k = rng.below(n);
		g.areas.jokers.swap(k, n - 1);
	}
	scale_up(g, rng.next_u64());
	if rng.next_u64().is_multiple_of(2) {
		g.inject(Inject::Dollars(num::float(rng.below(30))));
	}
	for _ in 0..(rng.next_u64() % 3) {
		let x = rng.next_u64();
		let card = match x % 6 {
			0 => Consumable::Tarot(Tarot::HangedMan),
			1 => Consumable::Spectral(Spectral::Cryptid),
			2 => Consumable::Tarot(Tarot::WheelOfFortune),
			3 => Consumable::Spectral(Spectral::Familiar),
			4 => Consumable::Spectral(Spectral::Immolate),
			_ => Consumable::Planet(Planet::Mercury),
		};
		g.inject(Inject::Consumable {
			card,
			edition: None,
		});
	}
	env.refresh();
	env
}

/// Random changes to the hand cards: enhancements, seals and debuffs.
fn spice_hand(g: &mut Game, rng: &mut Xorshift) {
	for c in &mut g.areas.hand.cards {
		let x = rng.next_u64();
		if x.is_multiple_of(4) {
			c.enhancement = Enhancement::ALL[num::pick(x >> 8, Enhancement::ALL.len())];
		}
		if (x >> 16).is_multiple_of(8) {
			c.seal = Some(Seal::Red);
		}
		if (x >> 24).is_multiple_of(13) {
			c.core.debuff = true;
		}
	}
}

/// Turns some hand cards face down (as The House, The Wheel, The Fish and
/// The Mark do), and rarely every joker (as The Amber Acorn does).
fn flip_hand(g: &mut Game, rng: &mut Xorshift) {
	for c in &mut g.areas.hand.cards {
		if rng.next_u64().is_multiple_of(3) {
			c.core.face_down = true;
		}
	}
	if rng.next_u64().is_multiple_of(16) {
		for c in &mut g.areas.jokers {
			c.core.face_down = true;
		}
	}
}

/// Whether the rules of `env` read a face-down card as unknown.
fn hides_something(env: &BalEnv) -> bool {
	let g = env.game();
	let hide = env.legality().cfg.hide_face_down;
	let shown = |c: &PlayingCard| !c.core.face_down;
	hide && !(g.areas.hand.cards.iter().all(shown)
		&& g.areas.jokers.iter().all(|c| !c.core.face_down))
}

/// A random boss for the hand (only its play rules, for the rules' sake).
fn random_boss(g: &mut Game, rng: &mut Xorshift) {
	let x = rng.next_u64();
	let kind = match x % 16 {
		0 => BlindKind::Hook,
		1 => BlindKind::Psychic,
		2 => BlindKind::Eye,
		3 => BlindKind::Mouth,
		4 => BlindKind::Ox,
		5 => BlindKind::Arm,
		6 => BlindKind::Flint,
		_ => return,
	};
	g.blind.kind = Some(kind);
	g.blind.disabled = false;
	if kind == BlindKind::Eye {
		g.blind.eye_hands.insert(HandType::Pair);
	}
	if kind == BlindKind::Mouth {
		g.blind.only_hand = Some(HandType::HighCard);
	}
}

/// A random legal step of `env` (no filter actions), with random picks.
fn random_step(env: &mut BalEnv, rng: &mut Xorshift) -> bool {
	let m = env.action_mask();
	let legal: Vec<usize> = (0..N_ACTIONS)
		.filter(|&a| m[a] != 0 && !(ACT_TRIGGER_JOKER..ACT_TRIGGER_JOKER + MAX_JOKERS).contains(&a))
		.collect();
	// (Rarely sell a joker: keep the jokers the test is about.)
	let keep: Vec<usize> = legal
		.iter()
		.copied()
		.filter(|&a| !(ACT_SELL_JOKER..ACT_SELL_JOKER + MAX_JOKERS).contains(&a))
		.collect();
	let legal = if keep.is_empty() || rng.next_u64().is_multiple_of(20) {
		legal
	} else {
		keep
	};
	if legal.is_empty() {
		return false;
	}
	// Plays and discards a bit more often than the rest.
	let a = if m[ACT_PLAY] != 0 && rng.next_u64().is_multiple_of(3) {
		ACT_PLAY
	} else if m[ACT_DISCARD] != 0 && rng.next_u64().is_multiple_of(4) {
		ACT_DISCARD
	} else {
		legal[rng.below(legal.len())]
	};
	let picks = random_picks(env, a, rng);
	let info = env.step_select(i32::try_from(a).expect("small"), &picks);
	assert!(!info.illegal, "a random legal step was illegal");
	!(info.terminated || info.truncated)
}

fn random_picks(env: &BalEnv, action: usize, rng: &mut Xorshift) -> Vec<i32> {
	let Some(v) = sel_verb_index(action) else {
		return Vec::new();
	};
	let mask = env.action_mask();
	let Some(spec) = env.legality().select_spec(v, &mask) else {
		return Vec::new();
	};
	let mut prefix = 0u32;
	for (i, c) in env
		.game()
		.areas
		.hand
		.cards
		.iter()
		.take(MAX_HAND)
		.enumerate()
	{
		if c.forced.is_locked() && action != ACT_REORDER_JOKERS {
			prefix |= 1 << i;
		}
	}
	let mut picks = Vec::new();
	loop {
		let r = env.pick_rule(v, &spec, prefix, picks.len());
		let stop = r.can_stop && (r.cards == 0 || rng.next_u64().is_multiple_of(3));
		if stop || r.cards == 0 {
			assert!(
				r.can_stop,
				"the picks of verb {v} (action {action}) ran into a dead end at {prefix:#b}, filter {:#b}, list {:?}",
				env.joker_filter(),
				env.filter_selections()
					.iter()
					.filter(|s| s.verbs >> v & 1 != 0)
					.map(|s| format!("{:#b}", s.picks))
					.collect::<Vec<_>>()
			);
			return picks;
		}
		let opts: Vec<usize> = (0..MAX_HAND).filter(|&i| r.cards >> i & 1 != 0).collect();
		let c = opts[rng.below(opts.len())];
		prefix |= 1 << c;
		picks.push(i32::try_from(c).expect("small"));
	}
}

#[derive(Default)]
struct Tally {
	states: usize,
	candidates: usize,
	checks: usize,
	/// Hanging Chad's documented misses.
	approx: usize,
	/// Checks where the rule / the reference said "triggers".
	rule_yes: usize,
	ref_yes: usize,
	/// States with a card the rules read as unknown, the checks in them where
	/// the rule said "triggers", and the triggers it missed there (allowed).
	hidden_states: usize,
	hidden_yes: usize,
	hidden_misses: usize,
	/// Per joker: (checks, triggers).
	per_joker: BTreeMap<String, (usize, usize)>,
	/// The count per (joker, class, "rule says yes, never triggers" / "triggers,
	/// rule says no").
	bad: BTreeMap<(String, &'static str, &'static str), usize>,
	/// First example per key.
	examples: BTreeMap<(String, &'static str, &'static str), String>,
}

/// Checks every candidate of `env`'s decision against the reference, and
/// the search's triggerable set against the candidates'.
fn check_state(env: &mut BalEnv, t: &mut Tally) {
	env.game_mut().update_derived();
	let env = &*env;
	let g = env.game();
	let rules = Ctx::new(g, env.legality().cfg.hide_face_down);
	let hidden = hides_something(env);
	let mut rule_slots = 0u32;
	t.states += 1;
	t.hidden_states += usize::from(hidden);
	let held: Vec<Joker> = g
		.areas
		.jokers
		.iter()
		.take(MAX_JOKERS)
		.filter_map(Card::joker)
		.collect();
	// The kinds acting as Hanging Chad and as Hallucination (themselves, or
	// copies of them).
	let acting_as = |kind: Joker| {
		let mut out = JokerBits::default();
		for a in rules.actors() {
			if a.kind == kind
				&& let Kind::Joker(j) = g.areas.jokers[a.slot].kind
			{
				out.insert(j);
			}
		}
		out
	};
	let chad = acting_as(Joker::HangingChad);
	let hallucination = acting_as(Joker::Hallucination);
	for c in candidates(env) {
		t.candidates += 1;
		let (rk, rs) = rules_kinds(g, &rules, c);
		rule_slots |= rs;
		let first = reference(g, c, None, true);
		for &j in &held {
			if matches!(c, Cand::Play(_)) && END_OF_ROUND.contains(&j) {
				continue;
			}
			// A pick that closes the pack may let a held tag open the next
			// one (out of the rules' scope).
			if matches!(c, Cand::Act(Action::PickPackCard { .. })) && hallucination.contains(j) {
				continue;
			}
			t.checks += 1;
			let rule = rk.contains(j);
			let got = first.contains(j) || (rule && triggers_on_retry(g, c, j));
			// Hanging Chad with a debuffed scoring card: the rule asks for none
			// (see the module docs); it must never say yes wrongly.
			if chad.contains(j) && !rule && got {
				t.approx += 1;
				continue;
			}
			// With unknown cards the rules are sound, not complete.
			if hidden && !rule && got {
				t.hidden_misses += 1;
				continue;
			}
			t.hidden_yes += usize::from(hidden && rule);
			t.rule_yes += usize::from(rule);
			t.ref_yes += usize::from(got);
			let e = t.per_joker.entry(format!("{j:?}")).or_insert((0, 0));
			e.0 += 1;
			e.1 += usize::from(got);
			if rule != got {
				let dir = if rule {
					"rule yes, no trigger"
				} else {
					"trigger, rule no"
				};
				let key = (format!("{j:?}"), c.class(), dir);
				*t.bad.entry(key.clone()).or_insert(0) += 1;
				t.examples.entry(key).or_insert_with(|| describe(g, c));
			}
		}
	}
	// The search's triggerable jokers are the candidates' (by the rules): its
	// shortcuts (the necessary tests of `possible`) drop none.
	assert_eq!(
		env.triggerable_jokers(),
		rule_slots,
		"the search's triggerable jokers differ from the candidates' in {:?} ({})",
		g.flow.state,
		describe_state(g)
	);
	if env.legality().cfg.hide_face_down && g.areas.jokers.iter().any(|c| c.core.face_down) {
		assert_eq!(rule_slots, 0, "a face-down joker hides every joker");
	}
}

/// Whether `c` triggers joker `j` under some other seed: a chance the first
/// run of the reference missed (The Hook picks 2 of up to 20 held cards:
/// many more tries).
fn triggers_on_retry(g: &Game, c: Cand, j: Joker) -> bool {
	let tries = if g.blind.active(BlindKind::Hook) {
		400
	} else if matches!(c, Cand::Act(_)) {
		100
	} else {
		16
	};
	// (Every other retry at the game's own odds: a roll that helps one joker
	// can cost another, as 8 Ball's Tarot takes the slot Vagabond needs.)
	(0..tries).any(|k| reference(g, c, Some(&format!("RETRY{k:03}")), k % 2 == 1).contains(j))
}

/// The state, for a failure report.
fn describe_state(g: &Game) -> String {
	let jokers: Vec<_> = g
		.areas
		.jokers
		.iter()
		.map(|c| {
			(
				c.kind,
				c.core.debuff,
				c.ability.x_mult,
				c.ability.mult,
				c.ability.chips,
			)
		})
		.collect();
	format!(
		"jokers {jokers:?} consumables {:?} money {} boss {:?}",
		g.areas
			.consumables
			.iter()
			.map(|c| c.kind)
			.collect::<Vec<_>>(),
		g.run.dollars,
		g.blind.kind
	)
}

/// The candidate and the state, for a failure report.
fn describe(g: &Game, c: Cand) -> String {
	let jokers: Vec<_> = g
		.areas
		.jokers
		.iter()
		.map(|c| (c.kind, c.core.debuff))
		.collect();
	let hand: Vec<_> = g
		.areas
		.hand
		.cards
		.iter()
		.map(|c| (c.rank, c.suit, c.enhancement, c.core.debuff))
		.collect();
	format!(
		"{c:?} state {:?} boss {:?} jokers {jokers:?} hand {hand:?}",
		g.flow.state, g.blind.kind
	)
}

#[test]
fn rules_match_clone_and_check() {
	let n_states: usize = env::var("JF_STATES")
		.ok()
		.and_then(|s| s.parse().ok())
		.unwrap_or(3000);
	let mut rng = Xorshift::new(0x5eed_f11e_0001);
	let mut t = Tally::default();
	let mut k = 0u64;
	while t.states < n_states {
		k += 1;
		// Half the runs hide the face-down cards; face-down cards are dealt in
		// both (read as they are without `hide_face_down`).
		let mut env = random_env(&mut rng, k, k.is_multiple_of(2));
		let easy = rng.next_u64().is_multiple_of(3);
		for _ in 0..60 {
			if env.game().flow.state == State::SelectingHand {
				let g = env.game_mut();
				if easy {
					g.blind.chips = 1.0;
				}
				spice_hand(g, &mut rng);
				random_boss(g, &mut rng);
				if rng.next_u64().is_multiple_of(2) {
					flip_hand(g, &mut rng);
				}
				env.refresh();
			}
			if rng.next_u64().is_multiple_of(2) {
				check_state(&mut env, &mut t);
				if t.states >= n_states {
					break;
				}
			}
			if !random_step(&mut env, &mut rng) {
				break;
			}
		}
	}
	let mut report = String::new();
	let mut cov = String::new();
	for (j, (n, y)) in &t.per_joker {
		let _ = write!(cov, "{j}:{y}/{n} ");
	}
	eprintln!("coverage (joker: triggers/checks): {cov}");
	for (key, n) in &t.bad {
		let _ = write!(report, "{n:6} {key:?}\n       e.g. {}\n", t.examples[key]);
	}
	eprintln!(
		"joker rules vs clone-and-check: {} states, {} candidates, {} (candidate, held joker) checks ({} rule yes, {} trigger), {} jokers seen, {} mismatches, {} Hanging Chad misses (documented); {} states with hidden cards: {} rule yes, {} triggers missed (allowed)\n{report}",
		t.states,
		t.candidates,
		t.checks,
		t.rule_yes,
		t.ref_yes,
		t.per_joker.len(),
		t.bad.values().sum::<usize>(),
		t.approx,
		t.hidden_states,
		t.hidden_yes,
		t.hidden_misses
	);
	assert!(
		t.bad.is_empty(),
		"the rules disagree with the game:\n{report}"
	);
	assert!(
		t.hidden_states * 10 >= n_states && t.hidden_yes > 1000,
		"too few checks with hidden cards: {} states, {} rule yes",
		t.hidden_states,
		t.hidden_yes
	);
}

#[test]
fn filter_list_is_consistent() {
	// Under a random filter of one or two jokers, in every state: each listed
	// play triggers all of them in one outcome and each listed discard all of
	// them; each play or discard that does is listed (the list is not full);
	// random picks under the filter never dead-end; the next action clears it.
	let mut rng = Xorshift::new(0x5eed_f11e_0002);
	let (mut n_checked, mut n_pairs) = (0, 0);
	for k in 0..600u64 {
		let hide = k.is_multiple_of(2);
		let mut env = random_env(&mut rng, 10_000 + k, hide);
		for _ in 0..20 {
			if hide && env.game().flow.state == State::SelectingHand {
				flip_hand(env.game_mut(), &mut rng);
				env.refresh();
			}
			let mut filter = 0u32;
			for _ in 0..2 {
				let m = env.action_mask();
				let can: Vec<usize> = (0..N_ACTIONS)
					.filter_map(|a| trigger_joker_slot(a).filter(|_| m[a] != 0))
					.collect();
				if can.is_empty() || (filter != 0 && rng.below(2) == 0) {
					break;
				}
				let i = can[rng.below(can.len())];
				let info =
					env.step_select(i32::try_from(ACT_TRIGGER_JOKER + i).expect("small"), &[]);
				assert!(!info.illegal, "a legal filter action was refused");
				filter |= 1 << i;
				assert_eq!(env.joker_filter(), filter);
			}
			if filter != 0 {
				n_checked += 1;
				n_pairs += usize::from(filter.count_ones() == 2);
				assert!(
					env.action_mask().iter().any(|&x| x != 0),
					"a filter left no action"
				);
				check_listed(&env, filter);
			}
			if !random_step(&mut env, &mut rng) {
				break;
			}
			assert_eq!(env.joker_filter(), 0, "an action clears the filter");
		}
	}
	assert!(
		n_checked > 200 && n_pairs > 30,
		"too few filtered decisions: {n_checked}, {n_pairs} with two jokers"
	);
}

/// The listed pick sets of `env` under `filter` against the rules: sound for
/// plays and discards, and complete unless the list is full.
fn check_listed(env: &BalEnv, filter: u32) {
	let g = env.game();
	let cx = Ctx::new(g, env.legality().cfg.hide_face_down);
	let forced = env.legality().forced_bits();
	let mut held = Vec::new();
	let joint_play = |s: u64, held: &mut Vec<_>| {
		let mut play = Play::new(s);
		play.outcomes(&cx, held);
		held.iter().any(|&o| {
			(0..MAX_JOKERS)
				.filter(|&i| filter >> i & 1 != 0)
				.all(|i| play.fires_in(&cx, i, o))
		})
	};
	let all_discard = |s: u64| {
		(0..MAX_JOKERS)
			.filter(|&i| filter >> i & 1 != 0)
			.all(|i| discard_fires(&cx, i, s))
	};
	let list = env.filter_selections();
	for sel in list {
		let s = u64::from(sel.picks | forced);
		if sel.verbs >> SEL_VERB_PLAY & 1 != 0 {
			assert!(
				joint_play(s, &mut held),
				"a listed play does not trigger every joker of {filter:#b}"
			);
		}
		if sel.verbs >> SEL_VERB_DISCARD & 1 != 0 {
			assert!(
				all_discard(s),
				"a listed discard does not trigger every joker of {filter:#b}"
			);
		}
	}
	if list.len() >= BalConfig::default().joker_filter_sels {
		return;
	}
	let listed = |picks: u32, v: usize| {
		list.iter()
			.any(|sel| sel.picks == picks && sel.verbs >> v & 1 != 0)
	};
	let m = env.action_mask();
	for c in candidates(env) {
		match c {
			Cand::Play(s) if m[ACT_PLAY] != 0 && joint_play(s, &mut held) => {
				assert!(
					listed(mask32(s) & !forced, SEL_VERB_PLAY),
					"a play that triggers {filter:#b} is not listed"
				);
			}
			Cand::Discard(s) if m[ACT_DISCARD] != 0 && all_discard(s) => {
				assert!(
					listed(mask32(s) & !forced, SEL_VERB_DISCARD),
					"a discard that triggers {filter:#b} is not listed"
				);
			}
			_ => {}
		}
	}
}

/// What the agent reads of a decision: the observation, the mask, the
/// selection specs and the hand context (the filter's pick sets included),
/// and the search's triggerable jokers and pick sets.
#[derive(Debug, PartialEq)]
struct Seen {
	obs: Vec<f32>,
	sel: Vec<f32>,
	mask: Vec<u8>,
	specs: Vec<i32>,
	hctx: Vec<i32>,
	triggerable: u32,
	picks: Vec<PickSet>,
}

fn seen(env: &mut BalEnv) -> Seen {
	env.refresh();
	let mut s = Seen {
		obs: vec![0.0; OBS_SIZE],
		sel: vec![0.0; SEL_F],
		mask: vec![0; N_ACTIONS],
		specs: vec![0; N_SEL_VERBS * SPEC_WIDTH],
		hctx: vec![0; env.hand_ctx_len()],
		triggerable: 0,
		picks: Vec::new(),
	};
	env.write_all_obs(
		&mut s.obs,
		&mut s.sel,
		&mut s.mask,
		&mut s.specs,
		&mut s.hctx,
	);
	s.triggerable = env.triggerable_jokers();
	s.picks = env.filter_selections().to_vec();
	s
}

/// What shows of a card's place: its facing and forced selection.
fn place_of(c: &PlayingCard) -> (bool, bool, Forced) {
	(c.core.face_down, c.wheel_flipped, c.forced)
}

fn set_place(c: &mut PlayingCard, (face_down, wheel, forced): (bool, bool, Forced)) {
	(c.core.face_down, c.wheel_flipped, c.forced) = (face_down, wheel, forced);
}

/// Gives the face-down hand cards other identities that the player cannot
/// tell from these: each swaps with a random card of the draw pile (the
/// unseen pool stays the same), or with another face-down hand card. The
/// cards keep what shows of their place.
fn reshuffle_hidden(g: &mut Game, rng: &mut Xorshift) {
	let areas = &mut g.areas;
	let down: Vec<usize> = (0..areas.hand.cards.len())
		.filter(|&i| areas.hand.cards[i].core.face_down)
		.collect();
	for &i in &down {
		let hand = &mut areas.hand.cards;
		let place = place_of(&hand[i]);
		if rng.next_u64().is_multiple_of(3) || areas.deck.is_empty() {
			let j = down[rng.below(down.len())];
			let other = place_of(&hand[j]);
			hand.swap(i, j);
			set_place(&mut hand[j], other);
		} else {
			let j = rng.below(areas.deck.len());
			let deck = &mut areas.deck[j];
			let other = place_of(deck);
			mem::swap(&mut hand[i], deck);
			set_place(deck, other);
		}
		set_place(&mut areas.hand.cards[i], place);
	}
}

#[test]
fn face_down_cards_leak_nothing() {
	// In random states with face-down hand cards (and sometimes a filter):
	// swapping a face-down card with an unseen one changes nothing the agent
	// reads, the filter's triggerable jokers and pick sets included.
	let mut rng = Xorshift::new(0x5eed_f11e_0003);
	let (mut n_states, mut n_trig, mut n_listed_down) = (0, 0, 0);
	for k in 0..400u64 {
		let mut env = random_env(&mut rng, 20_000 + k, true);
		for _ in 0..20 {
			if env.game().flow.state == State::SelectingHand {
				let g = env.game_mut();
				spice_hand(g, &mut rng);
				random_boss(g, &mut rng);
				flip_hand(g, &mut rng);
				env.refresh();
			}
			let down = (0..env.game().areas.hand.cards.len().min(MAX_HAND))
				.filter(|&i| env.game().areas.hand.cards[i].core.face_down)
				.fold(0u32, |m, i| m | 1 << i);
			if down != 0 {
				if rng.next_u64().is_multiple_of(2) {
					let m = env.action_mask();
					let can: Vec<usize> = (0..N_ACTIONS)
						.filter_map(|a| trigger_joker_slot(a).filter(|_| m[a] != 0))
						.collect();
					if !can.is_empty() {
						let i = can[rng.below(can.len())];
						let info = env
							.step_select(i32::try_from(ACT_TRIGGER_JOKER + i).expect("small"), &[]);
						assert!(!info.illegal, "a legal filter action was refused");
					}
				}
				let before = seen(&mut env);
				n_states += 1;
				n_trig += usize::from(before.triggerable != 0);
				n_listed_down += usize::from(before.picks.iter().any(|p| p.picks & down != 0));
				for _ in 0..3 {
					reshuffle_hidden(env.game_mut(), &mut rng);
					let after = seen(&mut env);
					assert!(
						before == after,
						"a face-down card's identity shows in {:?}: {}",
						env.game().flow.state,
						describe_state(env.game())
					);
				}
			}
			if !random_step(&mut env, &mut rng) {
				break;
			}
		}
	}
	eprintln!(
		"face-down leak test: {n_states} decisions with face-down cards, {n_trig} with a triggerable joker, {n_listed_down} listing a face-down card"
	);
	assert!(
		n_states > 300 && n_trig > 100 && n_listed_down > 20,
		"too few decisions with face-down cards: {n_states}, {n_trig} with a triggerable joker, {n_listed_down} listing a face-down card"
	);
}
