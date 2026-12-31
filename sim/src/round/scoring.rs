//! Port of `G.FUNCS.evaluate_play` (`state_events.lua`).

use super::blind;
use crate::card::{CardMask, Kind, PlayingCard};
use crate::data::{Back, BlindKind, Edition, Enhancement, Joker, Rank, Seal, Voucher};
use crate::event::{Blocks, Event, EventQueue, Trigger};
use crate::game::{Areas, CardSet, Game, HandLevels};
use crate::hand_eval::MAX_EVAL_CARDS;
use crate::joker::{CardArea, Effect, LifecycleCtx, Scoring, ScoringCtx};
use crate::pools::{NewCard, OwnedArea};
use crate::rng::{Key, PseudoRandom};
use crate::run::{HandAttrib, History, Run};
use crate::{flow, hand_eval, joker};

/// Whether a playing card counts as a low-rank card (`A, 2, 3, 4, 5, 8`,
/// matching [`DeckTarget::LowCards`]).
fn is_low_card(c: &PlayingCard) -> bool {
	!c.is_stone()
		&& matches!(
			c.rank,
			Rank::Ace | Rank::Two | Rank::Three | Rank::Four | Rank::Five | Rank::Eight
		)
}

/// The played hand's chips and mult while `evaluate_play` scores it, along
/// with three counterfactual shadow `(chips, mult)` totals (`[no_low, no_face,
/// no_held]`) that skip the corresponding scoring phase/cards.
struct HandScore {
	chips: f64,
	mult: f64,
	steamodded: bool,
	shadows: [(f64, f64); 3],
	skip: [bool; 3],
}

impl HandScore {
	fn zero(steamodded: bool) -> Self {
		Self {
			chips: 0.0,
			mult: 0.0,
			steamodded,
			shadows: [(0.0, 0.0); 3],
			skip: [false; 3],
		}
	}

	fn add_chips(&mut self, c: f64) {
		self.chips += c;
		for (i, sh) in self.shadows.iter_mut().enumerate() {
			if !self.skip[i] {
				sh.0 += c;
			}
		}
	}

	fn add_mult(&mut self, m: f64) {
		self.mult += m;
		for (i, sh) in self.shadows.iter_mut().enumerate() {
			if !self.skip[i] {
				sh.1 += m;
			}
		}
	}

	/// `mult` times `x`. Steamodded applies a ×Mult as `mult + mult * (x - 1)`,
	/// which can round one ulp away from vanilla's `mult * x` and so flip the
	/// floored score (e.g. 150 × 22 × Ramen's 1.93: 6368 vs 6369).
	fn x_mult(&mut self, x: f64) {
		let apply = |m: &mut f64| {
			if !self.steamodded {
				*m *= x;
			} else if x != 1.0 {
				*m += *m * (x - 1.0);
			}
		};
		apply(&mut self.mult);
		for (i, sh) in self.shadows.iter_mut().enumerate() {
			if !self.skip[i] {
				apply(&mut sh.1);
			}
		}
	}

	fn balance_plasma(&mut self) {
		let bal = |c: &mut f64, m: &mut f64| {
			let tot = *c + *m;
			*c = (tot / 2.0).floor();
			*m = (tot / 2.0).floor();
		};
		bal(&mut self.chips, &mut self.mult);
		for sh in &mut self.shadows {
			bal(&mut sh.0, &mut sh.1);
		}
	}

	fn attrib(&self, score: f64) -> HandAttrib {
		if score <= 0.0 {
			return HandAttrib::default();
		}
		let share = |(c, m): (f64, f64)| {
			let without = (c * m).floor().max(0.0);
			((score - without).max(0.0) / score).clamp(0.0, 1.0)
		};
		HandAttrib {
			low: share(self.shadows[0]),
			face: share(self.shadows[1]),
			held: share(self.shadows[2]),
		}
	}
}

/// A playing card's own `eval_card` result in the play area.
#[derive(Default, Clone, Copy)]
struct CardEval {
	chips: Option<f64>,
	mult: Option<f64>,
	x_mult: Option<f64>,
	p_dollars: Option<f64>,
	/// The card's edition, unless it is debuffed (`ret.edition`).
	edition: Option<Edition>,
	/// A Lucky card roll succeeded (its +mult or its dollars).
	lucky_hit: bool,
}

/// `eval_card(playing_card, {cardarea = G.play})` (RNG for Lucky cards).
fn eval_play_card(
	c: &mut PlayingCard, run: &mut Run, rng: &mut PseudoRandom, events: &mut EventQueue,
) -> CardEval {
	let prob = run.probabilities;
	let mut eval = CardEval::default();
	let chips = c.chip_bonus();
	if chips > 0.0 {
		eval.chips = Some(chips);
	}
	if c.core.debuff {
		return eval;
	}
	// get_chip_mult
	let m = if c.enhancement == Enhancement::Lucky {
		let key = Key::new_with("lucky_mult");
		if rng.random(&key) < prob / 5.0 {
			c.lucky_trigger = true;
			eval.lucky_hit = true;
			c.enhancement.mult()
		} else {
			0.0
		}
	} else {
		c.enhancement.mult()
	};
	if m > 0.0 {
		eval.mult = Some(m);
	}
	if c.enhancement.x_mult() > 1.0 {
		eval.x_mult = Some(c.enhancement.x_mult());
	}
	// get_p_dollars: Lucky is the only enhancement with `p_dollars`.
	let mut ret = 0.0;
	if c.seal == Some(Seal::Gold) {
		ret += 3.0;
	}
	if c.enhancement == Enhancement::Lucky {
		let key = Key::new_with("lucky_money");
		if rng.random(&key) < prob / 15.0 {
			c.lucky_trigger = true;
			eval.lucky_hit = true;
			ret += c.enhancement.p_dollars();
		}
	}
	if ret > 0.0 {
		joker::buffer_dollars(run, events, ret);
		eval.p_dollars = Some(ret);
	}
	eval.edition = c.core.edition;
	eval
}

/// Applies one joker effect table in `evaluate_play`'s fixed field order
/// (with its juice / hand text / status text events).
fn apply_play_effect(events: &mut EventQueue, hand: &mut HandScore, e: &Effect) {
	// Every field queues the juice of the effect's card first.
	if let Some(c) = e.chips {
		events.push(Event::Wait);
		hand.add_chips(c);
		events.hand_text(0.0);
		events.status_text(0.6);
	}
	if let Some(m) = e.mult {
		events.push(Event::Wait);
		hand.add_mult(m);
		events.hand_text(0.0);
		events.status_text(0.65);
	}
	if let Some(d) = e.dollars {
		events.push(Event::Wait);
		events.push(Event::EaseDollars(d));
		events.status_text(0.65);
	}
	if e.extra {
		events.push(Event::Wait);
		if e.eight_ball {
			events.push_before(
				0.0,
				Event::Create(NewCard::new(CardSet::Tarot, OwnedArea::Consumables, "8ba")),
			);
		}
		events.hand_text(0.0);
		joker::effect_status(events, e);
	}
	if let Some(x) = e.x_mult {
		events.push(Event::Wait);
		hand.x_mult(x);
		events.hand_text(0.0);
		events.status_text(0.65);
	}
}

/// The played hand's poker hand and scoring cards (`G.FUNCS.get_poker_hand_info`
/// and the Splash / Stone additions), with the hand's play counters bumped.
fn scoring_hand(areas: &Areas, history: &mut History, hands: &mut HandLevels) -> Scoring {
	let flags = areas.eval_flags();
	let ph = {
		let first = areas
			.play
			.first()
			.expect("Action::Play is only legal with at least one selected card");
		let mut refs = [first; MAX_EVAL_CARDS];
		for (r, c) in refs.iter_mut().zip(&areas.play) {
			*r = c;
		}
		hand_eval::evaluate(&refs[..areas.play.len()], flags)
	};
	let top = ph.top.expect("a play of at least one card is a hand");
	let text = top.hand;
	{
		let h = &mut hands[text];
		h.played += 1.0;
		h.played_this_round += 1.0;
		h.visible = true;
	}
	history.last_hand_played = Some(text);
	let mut cards = CardMask::from_bits(u32::from(top.mask));
	if areas.has_joker(Joker::Splash) {
		cards = CardMask::first(areas.play.len());
	} else {
		for (i, c) in areas.play.iter().enumerate() {
			if c.is_stone() {
				cards.insert(i);
			}
		}
	}
	Scoring {
		name: text,
		hands: ph,
		cards,
	}
}

pub(crate) fn evaluate_play(g: &mut Game) {
	g.update_derived();
	let sc = scoring_hand(&g.areas, &mut g.history, &mut g.hands);

	// The hand text shows the selection's name unless a selected card was
	// face down ('????').
	let renamed = g.flow.hand_text_cleared || g.areas.play.iter().any(|c| c.core.face_down);
	g.events.delay(0.2);
	for _ in sc.scoring() {
		g.events.highlight();
	}
	if renamed {
		g.events.delay(0.3);
	}
	g.events
		.hand_text_immediate(if renamed { 0.4 } else { 0.0 });

	let n_play = g.areas.play.len();
	let scored = if blind::debuff_hand(
		&mut g.run,
		g.round.most_played_hand,
		&mut g.blind,
		&mut g.hands,
		&mut g.events,
		n_play,
		sc.name,
	) {
		g.events.push(Event::Wait);
		// play_area_status_text("Not Allowed!")
		g.events.wait(Trigger::Before(0.6));
		for i in 0..g.areas.jokers.len() {
			if let Some(e) = joker::calc_scoring(g, i, ScoringCtx::DebuffedHand, &sc) {
				joker::effect_status(&mut g.events, &e);
			}
		}
		HandScore::zero(g.setup.steamodded)
	} else {
		joker::hand_rule_trigger(&mut g.watch, &g.areas.jokers, &sc.hands);
		score_hand(g, &sc, n_play)
	};
	let (hand_chips, mult) = (scored.chips, scored.mult);
	let score = (hand_chips * mult).floor();
	g.run.last_hand_score = score;
	g.run.last_hand_chips = hand_chips;
	g.run.last_hand_mult = mult;
	g.run.last_hand_attrib = scored.attrib(score);
	g.run.last_hand_blind = g.blind.chips;
	g.flow.scored = true;
	g.events.push_after(0.4, Event::PushHandTextImmediate);
	if hand_chips * mult > 0.0 {
		g.events.delay(0.8);
		g.events.push(Event::Wait);
	}
	let target = g.round.chips + score;
	g.events.push_event(
		Event::SetChips(target),
		Trigger::Ease(0.5),
		Blocks::Background,
	);
	g.events.wait(Trigger::Ease(0.5));
	g.events.push(Event::Wait);
	g.events.delay(0.3);
	for i in 0..g.areas.jokers.len() {
		if let Some(e) = joker::calc_scoring(g, i, ScoringCtx::After, &sc) {
			joker::effect_status(&mut g.events, &e);
		}
	}
	if g.setup.steamodded {
		// Steamodded marks the cards for The Pillar here as well as when they
		// are played, so the mark stays on a card a joker changed while
		// scoring (Vampire, Midas Mask), which clears it.
		for c in &g.areas.play {
			g.events.push(Event::MarkPlayed { id: c.core.id });
		}
	}
	g.events.push(Event::Wait);
}

/// The chips and mult of a hand the blind allows: the jokers' `before`
/// effects, the hand's level, then the played cards, the held cards and the
/// joker area, and last the scored cards that break.
fn score_hand(g: &mut Game, sc: &Scoring, n_play: usize) -> HandScore {
	let text = sc.name;
	g.events.delay(0.4);
	// before
	for i in 0..g.areas.jokers.len() {
		if let Some(e) = joker::calc_scoring(g, i, ScoringCtx::Before, sc) {
			joker::effect_status(&mut g.events, &e);
			if e.playing_cards_created {
				joker::calc_jokers(g, LifecycleCtx::PlayingCardAdded { n: 1 });
			}
			if e.level_up {
				flow::level_up_hand(&mut g.hands, &mut g.events, text, 1.0);
			}
		}
	}
	let flint = g.blind.active(BlindKind::Flint);
	let level = g.hands[text];
	let (mult, chips) = blind::modify_hand(&mut g.blind, level.mult, level.chips);
	let par = g.areas.pareidolia();
	let (mut n_low, mut n_face) = (0usize, 0usize);
	for pi in sc.scoring() {
		let c = &g.areas.play[pi];
		if !c.core.debuff {
			n_low += usize::from(is_low_card(c));
			n_face += usize::from(c.is_face(par));
		}
	}
	let mut hand = HandScore {
		chips,
		mult,
		steamodded: g.setup.steamodded,
		shadows: [
			if n_low >= 4 { (0.0, 0.0) } else { (chips, mult) },
			if n_face >= 4 { (0.0, 0.0) } else { (chips, mult) },
			(chips, mult),
		],
		skip: [false; 3],
	};
	if flint {
		g.events.hand_text(0.8);
	}

	// The joker effects on one card, collected before any is applied.
	let mut effects: Vec<Effect> = Vec::new();
	score_played_cards(g, sc, &mut effects, &mut hand);
	score_held_cards(g, sc, &mut effects, &mut hand);
	score_joker_area(g, sc, &mut hand);

	// Back:trigger_effect('final_scoring_step')
	if g.setup.back == Back::Plasma {
		hand.balance_plasma();
		g.events.hand_text(0.0);
		g.events.push(Event::Wait);
		g.events.delay(0.6);
	}

	destroy_scored_cards(g, sc, n_play);
	hand
}

/// How often a card's effects run: once, once more for an active Red Seal,
/// and once more for each repetition a joker gives (`joker(j)` is the
/// effect of the `j`-th of `n_jokers`).
pub(super) fn repetitions(
	n_jokers: usize, red_seal: bool, mut joker: impl FnMut(usize) -> Option<Effect>,
) -> u32 {
	let mut reps = 1 + u32::from(red_seal);
	for j in 0..n_jokers {
		if let Some(e) = joker(j) {
			reps += e.repetitions;
		}
	}
	reps
}

/// The scoring cards of the played hand (with repetitions): their own
/// chips / mult / money / editions, then the joker effects on each.
fn score_played_cards(g: &mut Game, sc: &Scoring, effects: &mut Vec<Effect>, hand: &mut HandScore) {
	let par = g.areas.pareidolia();
	for pi in sc.scoring() {
		if g.areas.play[pi].core.debuff {
			g.blind.triggered = true;
			g.events.push(Event::Wait);
			g.events.status_text(0.65);
			continue;
		}
		hand.skip = [
			is_low_card(&g.areas.play[pi]),
			g.areas.play[pi].is_face(par),
			false,
		];
		let red_seal = g.areas.play[pi].seal == Some(Seal::Red);
		let ctx = ScoringCtx::Repetition {
			area: CardArea::Play,
			other: pi,
			effects: false,
		};
		let reps = repetitions(g.areas.jokers.len(), red_seal, |j| {
			joker::calc_scoring(g, j, ctx, sc)
		});
		for r in 0..reps {
			if r > 0 {
				g.events.status_text(0.75);
			}
			let own = eval_play_card(&mut g.areas.play[pi], &mut g.run, &mut g.rng, &mut g.events);
			if own.lucky_hit {
				joker::oops_roll(&mut g.watch, &g.areas.jokers);
			}
			effects.clear();
			for k in 0..g.areas.jokers.len() {
				if let Some(e) = joker::calc_scoring(
					g,
					k,
					ScoringCtx::Individual {
						area: CardArea::Play,
						other: pi,
					},
					sc,
				) {
					effects.push(e);
				}
			}
			g.areas.play[pi].lucky_trigger = false;
			// effects[1]: the card itself
			if let Some(c) = own.chips {
				hand.add_chips(c);
				g.events.hand_text(0.0);
				g.events.status_text(0.6);
			}
			if let Some(m) = own.mult {
				hand.add_mult(m);
				g.events.hand_text(0.0);
				g.events.status_text(0.65);
			}
			if let Some(d) = own.p_dollars {
				g.events.push(Event::EaseDollars(d));
				g.events.status_text(0.65);
			}
			if let Some(x) = own.x_mult {
				hand.x_mult(x);
				g.events.hand_text(0.0);
				g.events.status_text(0.65);
			}
			if let Some(edition) = own.edition {
				// `or 0` / `or 1` for the values the edition does not have.
				hand.add_chips(edition.chips().unwrap_or(0.0));
				hand.add_mult(edition.mult().unwrap_or(0.0));
				hand.x_mult(edition.x_mult().unwrap_or(1.0));
				g.events.hand_text(0.0);
				g.events.status_text(0.75);
			}
			for e in effects.iter() {
				apply_play_effect(&mut g.events, hand, e);
			}
		}
	}
}

/// The cards held in hand (with repetitions): Steel, Baron, Shoot the Moon, ...
fn score_held_cards(g: &mut Game, sc: &Scoring, effects: &mut Vec<Effect>, hand: &mut HandScore) {
	hand.skip = [false, false, true];
	g.events.delay(0.3);
	for hi in 0..g.areas.hand.cards.len() {
		let mut reps = 1;
		let mut j = 0;
		while j < reps {
			if j > 0 {
				g.events.status_text(0.75);
			}
			let c = &g.areas.hand.cards[hi];
			let own_x = if !c.core.debuff && c.enhancement.h_x_mult() > 0.0 {
				Some(c.enhancement.h_x_mult())
			} else {
				None
			};
			effects.clear();
			for k in 0..g.areas.jokers.len() {
				if let Some(e) = joker::calc_scoring(
					g,
					k,
					ScoringCtx::Individual {
						area: CardArea::Hand,
						other: hi,
					},
					sc,
				) {
					effects.push(e);
				}
			}
			if j == 0 {
				let nonempty = own_x.is_some() || !effects.is_empty();
				let c = &g.areas.hand.cards[hi];
				let red_seal = !c.core.debuff && c.seal == Some(Seal::Red) && nonempty;
				let ctx = ScoringCtx::Repetition {
					area: CardArea::Hand,
					other: hi,
					effects: nonempty,
				};
				reps = repetitions(g.areas.jokers.len(), red_seal, |k| {
					joker::calc_scoring(g, k, ctx, sc)
				});
			}
			if let Some(x) = own_x {
				hand.x_mult(x);
				g.events.hand_text(0.0);
				g.events.status_text(0.65);
			}
			for e in effects.iter() {
				g.events.push(Event::Wait);
				if let Some(d) = e.dollars {
					g.events.push(Event::EaseDollars(d));
					g.events.status_text(0.65);
				}
				if let Some(h) = e.h_mult {
					hand.add_mult(h);
					g.events.hand_text(0.0);
					g.events.status_text(0.65);
				}
				if let Some(x) = e.x_mult {
					hand.x_mult(x);
					g.events.hand_text(0.0);
					g.events.status_text(0.65);
				}
				if e.extra {
					// `message` (debuffed)
					g.events.hand_text(0.0);
					joker::effect_status(&mut g.events, e);
				}
			}
			j += 1;
		}
	}
}

/// A slot of the joker area as `evaluate_play` walks it: the jokers, then
/// the consumables.
#[derive(Clone, Copy)]
enum JokerAreaSlot {
	Joker(usize),
	Consumable(usize),
}

/// The joker (and consumable) area: editions, each joker's main effect
/// and the jokers reacting to it (Baseball Card).
fn score_joker_area(g: &mut Game, sc: &Scoring, hand: &mut HandScore) {
	hand.skip = [false, false, false];
	let text = sc.name;
	let jokers = (0..g.areas.jokers.len()).map(JokerAreaSlot::Joker);
	let consumables = (0..g.areas.consumables.len()).map(JokerAreaSlot::Consumable);
	let slots = jokers.chain(consumables);
	for slot in slots {
		let c = match slot {
			JokerAreaSlot::Joker(i) => &g.areas.jokers[i],
			JokerAreaSlot::Consumable(i) => &g.areas.consumables[i],
		};
		let edition = if c.core.debuff { None } else { c.core.edition };
		if let Some(c) = edition.and_then(Edition::chips) {
			hand.add_chips(c);
			g.events.hand_text(0.0);
			g.events.status_text(0.75);
		}
		if let Some(m) = edition.and_then(Edition::mult) {
			hand.add_mult(m);
			g.events.hand_text(0.0);
			g.events.status_text(0.75);
		}
		let eff = match slot {
			JokerAreaSlot::Joker(i) => joker::calc_scoring(g, i, ScoringCtx::Main, sc),
			JokerAreaSlot::Consumable(i) => match g.areas.consumables[i].kind {
				Kind::Planet(p)
					if g.history.used_vouchers.contains(Voucher::Observatory)
						&& p.hand() == text =>
				{
					Some(Effect::xmult_mod(1.5))
				}
				_ => None,
			},
		};
		if let Some(e) = eff {
			if let Some(m) = e.mult_mod {
				hand.add_mult(m);
			}
			if let Some(c) = e.chip_mod {
				hand.add_chips(c);
			}
			if let Some(x) = e.xmult_mod {
				hand.x_mult(x);
			}
			g.events.hand_text(0.0);
			joker::effect_status(&mut g.events, &e);
		}
		let other = match slot {
			JokerAreaSlot::Joker(i) => Some(i),
			JokerAreaSlot::Consumable(_) => None,
		};
		for v in 0..g.areas.jokers.len() {
			let ctx = ScoringCtx::OtherJoker { other };
			if let Some(e) = joker::calc_scoring(g, v, ctx, sc) {
				let mut any = false;
				if let Some(m) = e.mult_mod {
					hand.add_mult(m);
					any = true;
				}
				if let Some(c) = e.chip_mod {
					hand.add_chips(c);
					any = true;
				}
				if let Some(x) = e.xmult_mod {
					hand.x_mult(x);
					any = true;
				}
				if any {
					g.events.hand_text(0.0);
					joker::effect_status(&mut g.events, &e);
				}
			}
		}
		if let Some(x) = edition.and_then(Edition::x_mult) {
			hand.x_mult(x);
			g.events.hand_text(0.0);
			g.events.status_text(0.75);
		}
	}
}

/// Scored cards destroyed by jokers (Sixth Sense) or breaking glass.
fn destroy_scored_cards(g: &mut Game, sc: &Scoring, n_play: usize) {
	let mut destroyed_ids: Vec<u32> = Vec::new();
	let mut faces = 0;
	let mut glass = 0;
	let par = g.areas.pareidolia();
	for pi in sc.scoring() {
		let mut destroyed = false;
		g.events.highlight();
		for j in 0..g.areas.jokers.len() {
			if let Some(e) = joker::calc_scoring(
				g,
				j,
				ScoringCtx::DestroyingCard {
					play_idx: pi,
					full_len: n_play,
				},
				sc,
			) && e.remove
			{
				destroyed = true;
				break;
			}
		}
		let c = &g.areas.play[pi];
		if c.enhancement == Enhancement::Glass && !c.core.debuff {
			let k = Key::new_with("glass");
			if g.rng.random(&k) < g.run.probabilities / 4.0 {
				destroyed = true;
			}
		}
		if destroyed {
			let c = &mut g.areas.play[pi];
			if c.enhancement == Enhancement::Glass {
				c.shattered = true;
				glass += 1;
			} else {
				c.destroyed = true;
			}
			if c.is_face(par) {
				faces += 1;
			}
			destroyed_ids.push(c.core.id);
		}
	}
	joker::calc_jokers(g, LifecycleCtx::RemovePlayingCards { faces, glass });
	for id in destroyed_ids {
		g.events.push(Event::DissolvePlaying { id });
	}
}
