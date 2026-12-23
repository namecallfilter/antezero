//! Targeted differential scenarios against the real game. They need the
//! game's `lua51.dll` and scripts, so they only run when asked for:
//! `cargo test -p oracle --test scenarios -- --include-ignored`. Each
//! scenario drives a specific mechanic in both engines and compares, after
//! every command, the canonical state, the timeline order and the frame of
//! every timeline entry.

use oracle::command::{Command, Start};
use oracle::difftest::{Checks, Comparison, compare};
use oracle::policy::{highest_scoring_play, unused_cards};
use oracle::{Oracle, bell, dumpcheck};
use serde_json::Value;
use sim::actions::Action;
use sim::data::{Back, BlindKind, Enhancement, Joker, Rank, Spectral, Suit, TagKind, Tarot};
use sim::game::{Game, Phase, Scratch};
use sim::inject::{Consumable, Inject};
use sim::{CardMask, Forced, PlayingCard, Stake};

struct Both {
	o: Oracle,
	g: Game,
	log: Vec<String>,
	/// The frame offset this scenario is known to have: how many frames
	/// later the game has the first offset entry of a step. `None`: every
	/// timeline entry must be on the same frame.
	known_frame_offset: Option<i64>,
	/// Steps that had the known frame offset.
	frame_offsets: usize,
	scratch: Scratch,
}

impl Both {
	fn start(start: Start<'_>) -> Both {
		let mut o = Oracle::require();
		let lua = o
			.command_json(&start.to_lua())
			.expect("the oracle starts the run");
		let mut b = Both {
			o,
			g: start.new_game(),
			log: vec![start.to_string()],
			known_frame_offset: None,
			frame_offsets: 0,
			scratch: Scratch::default(),
		};
		b.check(&lua);
		b
	}

	fn check(&mut self, j: &Value) {
		let checks = if self.known_frame_offset.is_some() {
			Checks::Timeline
		} else {
			Checks::TimelineAndFrames
		};
		let recent = self.log[self.log.len().saturating_sub(6)..].join("\n  ");
		match compare(&self.g, j, checks) {
			Comparison::Match => {}
			Comparison::FrameOffset(offset) => {
				assert_eq!(
					offset.frames(),
					self.known_frame_offset,
					"a frame offset other than the known one after:\n  {recent}\n  {offset}"
				);
				self.frame_offsets += 1;
			}
			Comparison::Diverged(mismatch) => {
				panic!("divergence after:\n  {recent}\n{mismatch}")
			}
		}
	}

	fn run(&mut self, command: Command) {
		self.log.push(command.to_string());
		command
			.apply(&mut self.g)
			.unwrap_or_else(|e| panic!("sim rejected {command:?}: {e}"));
		let lua = self
			.o
			.command_json(&command.to_lua())
			.expect("the oracle runs the command");
		self.check(&lua);
	}

	fn act(&mut self, a: Action) {
		self.run(Command::Act(a));
	}

	/// The game's state, read by the simulator from its dump.
	fn dumped(&mut self) -> Game {
		let state = self.o.command_json("H.state()");
		let state = state.expect("the game dumps its state");
		Game::from_dump(&state).expect("the simulator reads the dump")
	}

	fn inject(&mut self, i: Inject) {
		self.run(Command::Inject(i));
	}

	/// Plays the current round with the best-scoring hands (discarding the
	/// rest when the best hand cannot win); returns whether it was won.
	fn win_round(&mut self) -> bool {
		let mut acts = Vec::new();
		while self.g.flow.phase == Phase::Round {
			self.g.legal_actions(&mut acts);
			let plays = acts.iter().filter_map(|a| match *a {
				Action::Play(m) => Some(m),
				_ => None,
			});
			let Some((best, score)) = highest_scoring_play(&mut self.scratch, &self.g, plays)
				.unwrap_or_else(|m| panic!("the simulator rejected its legal play {m:?}"))
			else {
				return false;
			};
			let need = self.g.blind.chips - self.g.round.chips;
			let mut action = Action::Play(best);
			if score < need && self.g.round.discards_left > 0.0 {
				let d = unused_cards(best, self.g.areas.hand.cards.len());
				if !d.is_empty() && self.g.check(Action::Discard(d)).is_ok() {
					action = Action::Discard(d);
				}
			}
			self.act(action);
		}
		self.g.flow.phase == Phase::RoundEval
	}
}

/// First seed (from a fixed list) whose new run satisfies `ok`.
fn find_seed(ok: impl Fn(&mut Game) -> bool) -> String {
	(0..20_000)
		.map(|i| format!("SC{i:05}"))
		.find(|s| ok(&mut Game::new_run(s, Back::Red, Stake::White)))
		.expect("some seed among the first 20,000 has the wanted run")
}

fn red_white(seed: &str) -> Start<'_> {
	Start {
		seed,
		back: Back::Red,
		stake: Stake::White,
		challenge: None,
	}
}

/// A shop joker created by an Uncommon / Rare tag (`Tag:yep` callback with
/// `start_materialize`).
#[test]
#[ignore = "needs the game's lua51.dll; run with --include-ignored"]
fn tag_created_shop_joker() {
	let seed = find_seed(|g| {
		matches!(
			g.blind_select.skip_tags.small,
			Some(TagKind::Uncommon | TagKind::Rare)
		)
	});
	let mut b = Both::start(red_white(&seed));
	for _ in 0..2 {
		b.inject(Inject::joker(Joker::GrosMichel));
	}
	b.act(Action::SkipBlind);
	b.act(Action::SelectBlind);
	assert!(b.win_round(), "big blind not won");
	b.act(Action::CashOut);
	assert_eq!(b.g.flow.phase, Phase::Shop);
	assert!(
		!b.g.areas.shop_jokers.is_empty(),
		"the Uncommon or Rare tag made no shop joker"
	);
	b.act(Action::EndShop);
}

/// An edition tag applied to a tag-created shop joker (`store_joker_modify`
/// on the forced card).
#[test]
#[ignore = "needs the game's lua51.dll; run with --include-ignored"]
fn edition_tag_on_tag_created_joker() {
	use sim::CardLike;

	let seed = find_seed(|g| {
		matches!(
			g.blind_select.skip_tags.small,
			Some(TagKind::Uncommon | TagKind::Rare)
		) && matches!(
			g.blind_select.skip_tags.big,
			Some(TagKind::Foil | TagKind::Holo | TagKind::Polychrome | TagKind::Negative)
		) && matches!(
			g.blind_select.boss,
			BlindKind::Club
				| BlindKind::Goad
				| BlindKind::Head
				| BlindKind::Window
				| BlindKind::Pillar
				| BlindKind::Manacle
		)
	});
	let mut b = Both::start(red_white(&seed));
	for _ in 0..3 {
		b.inject(Inject::joker(Joker::GrosMichel));
	}
	b.act(Action::SkipBlind);
	b.act(Action::SkipBlind);
	b.act(Action::SelectBlind);
	assert!(b.win_round(), "boss blind not won");
	b.act(Action::CashOut);
	assert_eq!(b.g.flow.phase, Phase::Shop);
	assert!(
		b.g.areas
			.shop_jokers
			.iter()
			.any(|c| c.core().edition.is_some()),
		"the edition tag did not apply"
	);
}

/// Two Vampires with Midas Mask between them: a card drained by the first
/// Vampire and gilded by Midas is not drained again (`vampired`).
#[test]
#[ignore = "needs the game's lua51.dll; run with --include-ignored"]
fn vampire_midas_vampire() {
	let mut b = Both::start(red_white("VAMPIRE1"));
	// The post-scoring draws of the play land 5 frames earlier in the sim
	// than in the game (state and event order match).
	b.known_frame_offset = Some(5);
	for j in [Joker::Vampire, Joker::MidasMask, Joker::Vampire] {
		b.inject(Inject::joker(j));
	}
	for s in Suit::ALL {
		for _ in 0..6 {
			b.inject(Inject::Card {
				suit: s,
				rank: Rank::King,
				enhancement: Enhancement::Steel,
				edition: None,
				seal: None,
			});
		}
	}
	b.act(Action::SelectBlind);
	let kings: CardMask =
		b.g.areas
			.hand
			.cards
			.iter()
			.enumerate()
			.filter(|(_, c)| c.rank == Rank::King)
			.map(|(i, _)| i)
			.take(5)
			.collect();
	assert!(!kings.is_empty(), "no king drawn");
	b.act(Action::Play(kings));
	assert_eq!(
		b.frame_offsets, 1,
		"the play's draws were to be the one step 5 frames early; if they now match, drop `known_frame_offset`"
	);
	let gold =
		b.g.areas
			.discard
			.iter()
			.chain(&b.g.areas.hand.cards)
			.chain(&b.g.areas.deck)
			.filter(|c| c.enhancement == Enhancement::Gold)
			.count();
	assert!(gold > 0, "Midas Mask gilded nothing");
}

/// Whether the run's first two blinds only give tags that leave the game at
/// the next blind.
fn quiet_skips(g: &Game) -> bool {
	let tags = &g.blind_select.skip_tags;
	bell::quiet_skips(tags.small, tags.big)
}

/// A run for [`bell_round`] whose first two skips leave nothing to deal with.
fn quiet_seed() -> String {
	find_seed(|g| quiet_skips(g))
}

/// A simulator at the Final Bell boss, with a Joker and `consumables`, ready
/// for its first round.
fn bell_sim(g: &mut Game, consumables: &[Consumable]) {
	g.blind_select.boss = BlindKind::FinalBell;
	g.inject(Inject::joker(Joker::Joker));
	for command in bell::approach(consumables) {
		command.apply(g).expect("the run reaches the boss");
	}
}

/// Both engines in a first round against Cerulean Bell, which holds one
/// hand card, with `consumables` in this order and a Joker.
fn bell_round(seed: &str, consumables: &[Consumable]) -> Both {
	let mut b = Both::start(red_white(seed));
	b.g.blind_select.boss = BlindKind::FinalBell;
	b.o.exec("G.GAME.round_resets.blind_choices.Boss = 'bl_final_bell'")
		.expect("the game takes the boss");
	b.inject(Inject::joker(Joker::Joker));
	for command in bell::approach(consumables) {
		match command {
			Command::Act(action) => act_on_highlights(&mut b, action),
			Command::Inject(_) => b.run(command),
		}
	}
	assert_eq!(b.g.blind.kind, Some(BlindKind::FinalBell));
	assert_eq!(
		bell::held(&b.g.areas.hand.cards, Forced::is_locked).len(),
		1,
		"the Bell holds a card"
	);
	b
}

/// Moves the one card the Bell holds to the hand position `to`.
fn move_held_card(b: &mut Both, to: usize) {
	let bell = bell::held(&b.g.areas.hand.cards, Forced::is_locked)[0];
	if bell != to {
		act_on_highlights(b, bell::move_hand(bell, to));
	}
}

/// Cerulean Bell with copies of its forced card: the copies have the flag
/// (`copy_card` copies the ability table), but the game only keeps the
/// highlighted card in the selection. A copy is held once a consumable has
/// been used on it, and the first one is when no held card is left.
#[test]
#[ignore = "needs the game's lua51.dll; run with --include-ignored"]
fn cerulean_bell_holds_only_the_highlighted_card() {
	let mut b = bell_round(&quiet_seed(), &[
		Consumable::Spectral(Spectral::Cryptid),
		Consumable::Spectral(Spectral::Cryptid),
		Consumable::Tarot(Tarot::Magician),
		Consumable::Tarot(Tarot::HangedMan),
	]);
	let bell = bell::held(&b.g.areas.hand.cards, Forced::is_locked);

	// Two Cryptids on the held card: the second needs the copies to be free.
	act_on_highlights(&mut b, bell::use_first(&bell));
	act_on_highlights(&mut b, bell::use_first(&bell));
	assert_eq!(bell::held(&b.g.areas.hand.cards, Forced::is_locked), bell);
	let copies = bell::held(&b.g.areas.hand.cards, |f| f == Forced::Flagged);
	assert_eq!(copies.len(), 4, "the copies have the flag");

	// The Magician on the held card and a copy: the copy is held from now on.
	act_on_highlights(&mut b, bell::use_first(&[bell[0], copies[0]]));
	assert_eq!(bell::held(&b.g.areas.hand.cards, Forced::is_locked), [
		bell[0], copies[0]
	]);

	// The Hanged Man destroys the two held cards: the first copy left is held.
	act_on_highlights(&mut b, bell::use_first(&[bell[0], copies[0]]));
	let next = bell::held(&b.g.areas.hand.cards, Forced::is_locked);
	assert_eq!(next.len(), 1, "one copy is held: {next:?}");
	assert_eq!(
		bell::held(&b.g.areas.hand.cards, |f| f == Forced::Flagged).len(),
		2
	);

	// A discard of the held card alone, then the Bell holds a new card.
	act_on_highlights(&mut b, Action::Discard(next.iter().copied().collect()));
	assert_eq!(
		bell::held(&b.g.areas.hand.cards, Forced::is_locked).len(),
		1
	);
	let flagged = bell::held(&b.g.areas.hand.cards, |f| f == Forced::Flagged);
	assert!(flagged.is_empty(), "{flagged:?} have the flag");
	b.win_round();
}

/// Death under Cerulean Bell. The left card becomes the right one but keeps
/// its own forced flag (`Card:set_ability`), and takes the right card's.
#[test]
#[ignore = "needs the game's lua51.dll; run with --include-ignored"]
fn death_keeps_and_passes_on_the_bells_hold() {
	let death = Consumable::Tarot(Tarot::Death);
	let mut b = bell_round(&quiet_seed(), &[death, death]);
	move_held_card(&mut b, 3);

	// The held card becomes the free card to its right, and is still held.
	act_on_highlights(&mut b, bell::use_first(&[3, 5]));
	assert_eq!(bell::held(&b.g.areas.hand.cards, Forced::is_locked), [3]);
	let flagged = bell::held(&b.g.areas.hand.cards, |f| f == Forced::Flagged);
	assert!(flagged.is_empty(), "{flagged:?} have the flag");

	// The free card to its left becomes the held card, and is held too.
	act_on_highlights(&mut b, bell::use_first(&[0, 3]));
	assert_eq!(bell::held(&b.g.areas.hand.cards, Forced::is_locked), [0, 3]);
}

/// What is done with the last consumable in
/// [`a_copy_takes_over_when_the_highlights_run_out`].
#[derive(Clone, Copy)]
enum Next {
	SellJoker,
	SellConsumable,
	UseOnAFreeCard,
	UseOnNoCard,
}

const CRYPTID: Consumable = Consumable::Spectral(Spectral::Cryptid);
const FAMILIAR: Consumable = Consumable::Spectral(Spectral::Familiar);

/// A run for [`bell_round`] in which Familiar, used after Cryptid on the
/// card the Bell holds, destroys that card.
fn seed_in_which_familiar_destroys_the_held_card() -> String {
	find_seed(|g| {
		if !quiet_skips(g) {
			return false;
		}
		bell_sim(g, &[CRYPTID, FAMILIAR]);
		let bell = bell::held(&g.areas.hand.cards, Forced::is_locked);
		let id = g.areas.hand.cards[bell[0]].core.id;
		for cards in [&bell[..], &[]] {
			g.step(bell::use_first(cards))
				.expect("Cryptid, then Familiar");
		}
		g.areas.hand.cards.iter().all(|c| c.core.id != id)
	})
}

/// The first hand card without the forced flag.
fn free(hand: &[PlayingCard]) -> usize {
	bell::held(hand, |f| f == Forced::No)[0]
}

/// Both engines with a hand a player left with a free card highlighted
/// while the held card was destroyed: two copies have the flag and none is
/// held. `seed` is of [`seed_in_which_familiar_destroys_the_held_card`];
/// `consumables` are left.
fn round_with_free_copies(seed: &str, consumables: &[Consumable]) -> Both {
	let mut b = bell_round(seed, &[&[CRYPTID, FAMILIAR], consumables].concat());
	let bell = bell::held(&b.g.areas.hand.cards, Forced::is_locked);
	act_on_highlights(&mut b, bell::use_first(&bell));
	// The player highlights a free card and uses Familiar.
	let click = format!(
		"G.hand:add_to_highlighted(G.hand.cards[{}])
		G.FUNCS.use_card({{config = {{ref_table = G.consumeables.cards[1]}}}})
		H.settle()",
		free(&b.g.areas.hand.cards) + 1
	);
	b.o.exec(&click).expect("the game takes the clicks");
	b.g = b.dumped();
	let locked = bell::held(&b.g.areas.hand.cards, Forced::is_locked);
	assert!(locked.is_empty(), "{locked:?} are held");
	assert_eq!(
		bell::held(&b.g.areas.hand.cards, |f| f == Forced::Flagged).len(),
		2
	);
	b
}

/// A hand a player left with a free card highlighted while the held card
/// was destroyed: the copies have the flag and none is held. The game then
/// holds the first copy when its highlights run out, and not before.
#[test]
#[ignore = "needs the game's lua51.dll; run with --include-ignored"]
fn a_copy_takes_over_when_the_highlights_run_out() {
	let seed = seed_in_which_familiar_destroys_the_held_card();
	let aura = Consumable::Spectral(Spectral::Aura);
	let cases = [
		(aura, Next::SellJoker, 0),
		(aura, Next::SellConsumable, 0),
		(aura, Next::UseOnAFreeCard, 0),
		(Consumable::Tarot(Tarot::Hermit), Next::UseOnNoCard, 1),
		(Consumable::Tarot(Tarot::Magician), Next::UseOnAFreeCard, 1),
		(
			Consumable::Spectral(Spectral::Talisman),
			Next::UseOnAFreeCard,
			1,
		),
		(Consumable::Tarot(Tarot::HangedMan), Next::UseOnAFreeCard, 1),
	];
	for (last, next, held_after) in cases {
		let mut b = round_with_free_copies(&seed, &[last]);
		let action = match next {
			Next::SellJoker => Action::SellJoker(0),
			Next::SellConsumable => Action::SellConsumable(0),
			Next::UseOnAFreeCard => bell::use_first(&[free(&b.g.areas.hand.cards)]),
			Next::UseOnNoCard => bell::use_first(&[]),
		};
		act_on_highlights(&mut b, action);
		let now = bell::held(&b.g.areas.hand.cards, Forced::is_locked).len();
		assert_eq!(now, held_after, "after {last:?} and {action:?}");
	}
}

/// The hand positions of the cards the Bell holds, in the order of the
/// simulator's highlight list.
fn highlights(hand: &[PlayingCard]) -> Vec<usize> {
	let hand = hand.iter().enumerate();
	let mut held: Vec<(u8, usize)> = hand
		.filter_map(|(i, c)| match c.forced {
			Forced::Locked { place } => Some((place, i)),
			Forced::No | Forced::Flagged => None,
		})
		.collect();
	held.sort_unstable();
	held.into_iter().map(|(_, i)| i).collect()
}

/// Runs `action` in both engines. The simulator must then be what it reads
/// from the game's dump, which has every held card's place in the game's
/// highlight list.
fn act_on_highlights(b: &mut Both, action: Action) {
	b.act(action);
	let differences = dumpcheck::part_diffs(&b.dumped(), &b.g);
	assert!(differences.is_empty(), "after {action:?}: {differences:?}");
}

/// The Hanged Man destroys its cards from the end of the game's highlight
/// list. A held card is in the list before the cards an action adds, and
/// held cards stay in the order they were highlighted in, whatever the
/// order of the hand.
#[test]
#[ignore = "needs the game's lua51.dll; run with --include-ignored"]
fn the_hanged_man_destroys_its_cards_from_the_end_of_the_highlight_list() {
	let hanged_man = Consumable::Tarot(Tarot::HangedMan);
	let seed = quiet_seed();

	// The held card and a free card to its left.
	let mut b = bell_round(&seed, &[hanged_man]);
	move_held_card(&mut b, 3);
	act_on_highlights(&mut b, bell::use_first(&[0, 3]));

	// Two held cards, the later one moved to the left of the earlier one,
	// in a simulator that has the hand from the game's dump.
	let mut b = bell_round(&seed, &[
		CRYPTID,
		Consumable::Tarot(Tarot::Magician),
		hanged_man,
	]);
	let bell = bell::held(&b.g.areas.hand.cards, Forced::is_locked)[0];
	act_on_highlights(&mut b, bell::use_first(&[bell]));
	let copy = bell::held(&b.g.areas.hand.cards, |f| f == Forced::Flagged)[0];
	act_on_highlights(&mut b, bell::use_first(&[bell, copy]));
	assert!(bell < copy, "the copies are added at the end of the hand");
	act_on_highlights(&mut b, bell::move_hand(copy, bell));
	assert_eq!(highlights(&b.g.areas.hand.cards), [bell + 1, bell]);
	b.g = b.dumped();
	assert_eq!(highlights(&b.g.areas.hand.cards), [bell + 1, bell]);
	act_on_highlights(&mut b, bell::use_first(&[bell, bell + 1]));

	// The held card and the card to its left that Death gave its hold to.
	let mut b = bell_round(&seed, &[Consumable::Tarot(Tarot::Death), hanged_man]);
	move_held_card(&mut b, 3);
	act_on_highlights(&mut b, bell::use_first(&[0, 3]));
	assert_eq!(highlights(&b.g.areas.hand.cards), [3, 0]);
	act_on_highlights(&mut b, bell::use_first(&[0, 3]));
}

/// Death on a free card and a copy to its right while no card is held: the
/// action highlights both, by hand position, and the free card gets the
/// copy's flag in its place of the list.
#[test]
#[ignore = "needs the game's lua51.dll; run with --include-ignored"]
fn death_on_a_free_card_and_a_copy_holds_them_by_hand_position() {
	let seed = seed_in_which_familiar_destroys_the_held_card();
	let mut b = round_with_free_copies(&seed, &[
		Consumable::Tarot(Tarot::Death),
		Consumable::Tarot(Tarot::HangedMan),
	]);
	let (plain, copy) = (
		free(&b.g.areas.hand.cards),
		bell::held(&b.g.areas.hand.cards, |f| f == Forced::Flagged)[0],
	);
	assert!(plain < copy, "the copies are added at the end of the hand");
	act_on_highlights(&mut b, bell::use_first(&[plain, copy]));
	assert_eq!(highlights(&b.g.areas.hand.cards), [plain, copy]);

	act_on_highlights(&mut b, bell::move_hand(plain, copy));
	assert_eq!(highlights(&b.g.areas.hand.cards), [copy, copy - 1]);
	act_on_highlights(&mut b, bell::use_first(&[copy - 1, copy]));
	assert_eq!(
		highlights(&b.g.areas.hand.cards).len(),
		1,
		"the other copy took over"
	);
}

/// The game closes its highlight list up when a card leaves it: a free card
/// a tarot unhighlights, a held card that is destroyed, and the free cards
/// of a hand a player left highlighted.
#[test]
#[ignore = "needs the game's lua51.dll; run with --include-ignored"]
fn the_held_cards_close_up_when_a_card_leaves_the_highlight_list() {
	let magician = Consumable::Tarot(Tarot::Magician);

	// The Sun on a free card, the held card and a copy right of them.
	let mut b = bell_round(&quiet_seed(), &[CRYPTID, Consumable::Tarot(Tarot::Sun)]);
	move_held_card(&mut b, 3);
	act_on_highlights(&mut b, bell::use_first(&[3]));
	let copy = bell::held(&b.g.areas.hand.cards, |f| f == Forced::Flagged)[0];
	act_on_highlights(&mut b, bell::use_first(&[0, 3, copy]));
	assert_eq!(highlights(&b.g.areas.hand.cards), [3, copy]);

	// Familiar destroys the first of two held cards.
	let seed = find_seed(|g| {
		if !quiet_skips(g) {
			return false;
		}
		bell_sim(g, &[CRYPTID, magician, FAMILIAR]);
		let bell = bell::held(&g.areas.hand.cards, Forced::is_locked)[0];
		g.step(bell::use_first(&[bell])).expect("Cryptid");
		let copy = bell::held(&g.areas.hand.cards, |f| f == Forced::Flagged)[0];
		let ids = [bell, copy].map(|i| g.areas.hand.cards[i].core.id);
		for cards in [&[bell, copy][..], &[]] {
			g.step(bell::use_first(cards))
				.expect("The Magician, then Familiar");
		}
		let left = |id| g.areas.hand.cards.iter().any(|c| c.core.id == id);
		!left(ids[0]) && left(ids[1])
	});
	let mut b = bell_round(&seed, &[CRYPTID, magician, FAMILIAR]);
	let bell = bell::held(&b.g.areas.hand.cards, Forced::is_locked)[0];
	act_on_highlights(&mut b, bell::use_first(&[bell]));
	let copy = bell::held(&b.g.areas.hand.cards, |f| f == Forced::Flagged)[0];
	act_on_highlights(&mut b, bell::use_first(&[bell, copy]));
	act_on_highlights(&mut b, bell::use_first(&[]));
	assert_eq!(
		highlights(&b.g.areas.hand.cards).len(),
		1,
		"the copy is still held"
	);

	// A player highlights a free card, a copy, a free card and the other
	// copy; then The Hermit is used, which takes no cards.
	let seed = seed_in_which_familiar_destroys_the_held_card();
	let mut b = round_with_free_copies(&seed, &[Consumable::Tarot(Tarot::Hermit)]);
	let copies = bell::held(&b.g.areas.hand.cards, |f| f == Forced::Flagged);
	let other_free = bell::held(&b.g.areas.hand.cards, |f| f == Forced::No)[1];
	let clicks: Vec<String> = [copies[0], other_free, copies[1]]
		.iter()
		.map(|i| format!("G.hand:add_to_highlighted(G.hand.cards[{}])", i + 1))
		.collect();
	b.o.exec(&clicks.join("\n"))
		.expect("the game takes the clicks");
	b.g = b.dumped();
	assert_eq!(highlights(&b.g.areas.hand.cards), copies);
	act_on_highlights(&mut b, bell::use_first(&[]));
	assert_eq!(highlights(&b.g.areas.hand.cards), copies);
}
