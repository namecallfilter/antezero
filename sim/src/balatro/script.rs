//! The `.bal` script format: what a recording [`BalEnv`](super::BalEnv)
//! writes and what [`load_starts`] replays.
//!
//! A script is the header line `seed S deck D stake N` followed by one line
//! per action. Cards of the hand are listed by position (`play 0 3 4`,
//! `use 1 2`). Text after a `#` is a comment, and blank lines do not count.

use std::error::Error;
use std::fmt::{self, Write as _};
use std::str::SplitWhitespace;

use crate::actions::{self, Action, ActionError};
use crate::card::{AnyCard, CardLike, CardMask, HandSort};
use crate::data::{Back, Joker};
use crate::game::{Areas, FinalBoss, Game, State, at_final_boss_select, set_final_boss};
use crate::{Challenge, MAX_SEED_LEN, Stake, consumables};

/// A mid-run state that episodes can start from, see [`load_starts`].
#[derive(Clone, Debug)]
pub struct StartPoint {
	/// The game at the start point.
	pub game: Game,
	/// The script that leads here: the header and the action lines. The
	/// recording of an episode that starts here begins with it.
	pub script: String,
	/// The caller's number for the point, if it gave one.
	pub id: Option<i32>,
}

/// Why a script does not replay.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ScriptError {
	/// The script has no line.
	Empty,
	/// The first line is not `seed S deck D stake N [challenge C]`.
	Header(String),
	/// The header's challenge is not one the simulator plays.
	Challenge(String),
	/// The header's seed is longer than [`MAX_SEED_LEN`] bytes.
	Seed(String),
	/// The header's deck is unknown, needs rules that are not simulated, or
	/// is not the header's challenge's deck.
	Deck(String),
	/// The header's stake is not the number of a stake.
	Stake(String),
	/// Action line `line` (counted from 1 after the header) is not a line
	/// of the format.
	Unparseable { line: usize, text: String },
	/// Action line `line` is not legal in the game the lines before it lead
	/// to.
	Illegal {
		line: usize,
		text: String,
		cause: Refusal,
	},
	/// A requested step is past the script's last action line, which is
	/// line `lines`.
	TooShort { lines: usize },
	/// The run is over after action line `line`, so no episode starts
	/// there.
	Over { line: usize },
}

impl fmt::Display for ScriptError {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		match self {
			ScriptError::Empty => f.write_str("empty script"),
			ScriptError::Header(line) => {
				write!(
					f,
					"header '{line}' is not 'seed S deck D stake N [challenge C]'"
				)
			}
			ScriptError::Challenge(c) => write!(f, "unsupported challenge {c}"),
			ScriptError::Seed(seed) => {
				write!(f, "seed {seed} is longer than {MAX_SEED_LEN} bytes")
			}
			ScriptError::Deck(deck) => write!(f, "unsupported deck {deck}"),
			ScriptError::Stake(stake) => write!(f, "invalid stake {stake}"),
			ScriptError::Unparseable { line, text } => {
				write!(f, "line {line} '{text}' unparseable")
			}
			ScriptError::Illegal { line, text, cause } => {
				write!(f, "line {line} '{text}' failed: {cause}")
			}
			ScriptError::TooShort { lines } => write!(f, "script has only {lines} action lines"),
			ScriptError::Over { line } => write!(f, "the run is over after line {line}"),
		}
	}
}

impl Error for ScriptError {}

/// Why a script line does not apply to the game it is replayed in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refusal {
	/// The game does not allow the action.
	Action(ActionError),
	/// `endless` away from the win screen of a run that is not endless yet.
	NoWinScreen,
	/// `dbg_skip_pack` where no open pack refuses its skip.
	NoStuckPack,
	/// `dbg_pack_joker` where no Buffoon pack is open with a card in the
	/// slot.
	NoPackSlot,
	/// `dbg_pack_card` where no Arcana pack is open with a card in the slot.
	NoArcanaSlot,
	/// `dbg_fight` where the game does not wait at the winning ante's boss
	/// blind select and no gauntlet base was kept earlier in the replay.
	NoBossSelect,
}

impl fmt::Display for Refusal {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		match self {
			Refusal::Action(e) => e.fmt(f),
			Refusal::NoWinScreen => {
				f.write_str("not on the win screen of a run that is not endless yet")
			}
			Refusal::NoStuckPack => f.write_str("no open pack refuses its skip"),
			Refusal::NoPackSlot => f.write_str("no open Buffoon pack has a card in that slot"),
			Refusal::NoArcanaSlot => f.write_str("no open Arcana pack has a card in that slot"),
			Refusal::NoBossSelect => {
				f.write_str("not at the winning ante's boss blind select, and no gauntlet base")
			}
		}
	}
}

impl Error for Refusal {}

/// Whether a script header can hold the seed `seed`: 1 to
/// [`MAX_SEED_LEN`] bytes, without whitespace or `#` (which starts a
/// comment).
#[must_use]
pub fn is_script_seed(seed: &str) -> bool {
	!seed.is_empty()
		&& seed.len() <= MAX_SEED_LEN
		&& !seed.contains(|c: char| c.is_whitespace() || c == '#')
}

/// The first line of a script: the run its action lines play,
/// `seed S deck D stake N`, followed by `challenge C` for a challenge run
/// (whose deck is the challenge's).
pub(super) struct Header<'a> {
	pub(super) seed: &'a str,
	pub(super) back: Back,
	pub(super) stake: Stake,
	pub(super) challenge: Option<Challenge>,
}

impl fmt::Display for Header<'_> {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		write!(
			f,
			"seed {} deck {} stake {}",
			self.seed,
			self.back.key(),
			u8::from(self.stake)
		)?;
		if let Some(c) = self.challenge {
			write!(f, " challenge {}", c.key())?;
		}
		Ok(())
	}
}

impl<'a> Header<'a> {
	fn parse(line: &'a str) -> Result<Header<'a>, ScriptError> {
		let words: Vec<&str> = line.split_whitespace().collect();
		let (seed, deck, stake, challenge) = match *words.as_slice() {
			["seed", seed, "deck", deck, "stake", stake] => (seed, deck, stake, None),
			["seed", seed, "deck", deck, "stake", stake, "challenge", c] => {
				let c =
					Challenge::from_key(c).ok_or_else(|| ScriptError::Challenge(c.to_string()))?;
				(seed, deck, stake, Some(c))
			}
			_ => return Err(ScriptError::Header(line.to_string())),
		};
		if seed.len() > MAX_SEED_LEN {
			return Err(ScriptError::Seed(seed.to_string()));
		}
		let back = Back::from_key(deck)
			.filter(|&back| match challenge {
				Some(c) => back == c.back(),
				None => back.is_simulated(),
			})
			.ok_or_else(|| ScriptError::Deck(deck.to_string()))?;
		let stake = stake
			.parse::<u8>()
			.ok()
			.and_then(|number| Stake::try_from(number).ok())
			.ok_or_else(|| ScriptError::Stake(stake.to_string()))?;
		Ok(Header {
			seed,
			back,
			stake,
			challenge,
		})
	}

	/// The run the header starts.
	pub(super) fn new_game(&self) -> Game {
		match self.challenge {
			Some(c) => Game::new_challenge_run(self.seed, c, self.stake),
			None => Game::new_run(self.seed, self.back, self.stake),
		}
	}
}

/// A line of a script after the header.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Step<'a> {
	Act(Action),
	/// Keep playing a won run (Endless Mode); legal only right after the win.
	Endless,
	/// Restart every random stream from this seed. Cards already dealt stay.
	Reseed(&'a str),
	/// Skip a pack that the game does not let the player skip, see
	/// [`skip_refused`]; legal only there.
	ForcedSkip,
	/// Put a plain `joker` in card `slot` of the open Buffoon pack, as the
	/// target-joker curriculum does (see the `target` module); legal only
	/// in a Buffoon pack that has a card `slot`.
	PackJoker {
		slot: usize,
		joker: Joker,
	},
	/// Put The Soul in card `slot` of the open Arcana pack, making the
	/// plain legendary `joker` when it is used, as the target-joker
	/// curriculum does for a legendary target; written `dbg_pack_card SLOT
	/// c_soul KEY`, legal only in an Arcana pack that has a card `slot`.
	PackSoul {
		slot: usize,
		joker: Joker,
	},
	/// A boss gauntlet fight (see the `gauntlet` module) against `boss`,
	/// written `dbg_fight KEY` (`bl_final_bell`, ..., `combo`): the game at
	/// the winning ante's boss blind select (a replay goes back to it, see
	/// [`load_starts`]) with `boss` set.
	Fight(FinalBoss),
}

/// Hand positions as a script lists them: each one after a space.
struct Positions(CardMask);

impl fmt::Display for Positions {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		self.0.indices().try_for_each(|i| write!(f, " {i}"))
	}
}

impl fmt::Display for Step<'_> {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		use Action as A;
		let act = match *self {
			Step::Act(act) => act,
			Step::Endless => return f.write_str("endless"),
			Step::Reseed(seed) => return write!(f, "dbg_reseed {seed}"),
			Step::ForcedSkip => return f.write_str("dbg_skip_pack"),
			Step::PackJoker { slot, joker } => {
				return write!(f, "dbg_pack_joker {slot} {}", joker.key());
			}
			Step::PackSoul { slot, joker } => {
				return write!(f, "dbg_pack_card {slot} c_soul {}", joker.key());
			}
			Step::Fight(boss) => return write!(f, "dbg_fight {}", boss.key()),
		};
		match act {
			A::Play(cards) => write!(f, "play{}", Positions(cards)),
			A::Discard(cards) => write!(f, "discard{}", Positions(cards)),
			A::UseConsumable { index, targets } => write!(f, "use {index}{}", Positions(targets)),
			A::BuyAndUse { index, targets } => write!(f, "buy_use {index}{}", Positions(targets)),
			A::PickPackCard { index, targets } => write!(f, "pick {index}{}", Positions(targets)),
			A::SellConsumable(i) => write!(f, "sell_cons {i}"),
			A::SortHand(HandSort::Rank) => f.write_str("sort_rank"),
			A::SortHand(HandSort::Suit) => f.write_str("sort_suit"),
			A::SelectBlind
			| A::SkipBlind
			| A::RerollBoss
			| A::SellJoker(_)
			| A::MoveJoker { .. }
			| A::MoveHand { .. }
			| A::BuyShopCard(_)
			| A::RedeemVoucher(_)
			| A::OpenBooster(_)
			| A::Reroll
			| A::EndShop
			| A::CashOut
			| A::SkipPack => act.fmt(f),
		}
	}
}

/// The operands of a line: the words after its verb.
struct Operands<'a>(SplitWhitespace<'a>);

impl<'a> Operands<'a> {
	/// The next operand, a slot number.
	fn slot(&mut self) -> Option<u8> {
		self.0.next()?.parse().ok()
	}

	/// The rest of the operands, hand positions.
	fn positions(self) -> Option<CardMask> {
		self.0
			.map(|word| {
				let i: usize = word.parse().ok()?;
				(i < CardMask::CAPACITY).then_some(i)
			})
			.collect()
	}

	/// `value` if no operand is left.
	fn end<T>(mut self, value: T) -> Option<T> {
		self.0.next().is_none().then_some(value)
	}

	/// The last operand, a seed.
	fn seed(mut self) -> Option<&'a str> {
		let seed = self.0.next().filter(|seed| seed.len() <= MAX_SEED_LEN)?;
		self.end(seed)
	}
}

impl<'a> Step<'a> {
	/// The line that [`Step`]'s `Display` writes as `line`, with any
	/// spacing and with the hand positions in any order.
	fn parse(line: &'a str) -> Option<Step<'a>> {
		use Action as A;
		let mut words = line.split_whitespace();
		let verb = words.next()?;
		let mut ops = Operands(words);
		let act = match verb {
			"play" => A::Play(ops.positions()?),
			"discard" => A::Discard(ops.positions()?),
			"use" => A::UseConsumable {
				index: ops.slot()?,
				targets: ops.positions()?,
			},
			"buy_use" => A::BuyAndUse {
				index: ops.slot()?,
				targets: ops.positions()?,
			},
			"pick" => A::PickPackCard {
				index: ops.slot()?,
				targets: ops.positions()?,
			},
			"move_joker" => {
				let (from, to) = (ops.slot()?, ops.slot()?);
				ops.end(A::MoveJoker { from, to })?
			}
			"move_hand" => {
				let (from, to) = (ops.slot()?, ops.slot()?);
				ops.end(A::MoveHand { from, to })?
			}
			"sell_joker" => {
				let slot = ops.slot()?;
				ops.end(A::SellJoker(slot))?
			}
			"sell_cons" => {
				let slot = ops.slot()?;
				ops.end(A::SellConsumable(slot))?
			}
			"buy" => {
				let slot = ops.slot()?;
				ops.end(A::BuyShopCard(slot))?
			}
			"redeem" => {
				let slot = ops.slot()?;
				ops.end(A::RedeemVoucher(slot))?
			}
			"open" => {
				let slot = ops.slot()?;
				ops.end(A::OpenBooster(slot))?
			}
			"select" => ops.end(A::SelectBlind)?,
			"skip" => ops.end(A::SkipBlind)?,
			"reroll_boss" => ops.end(A::RerollBoss)?,
			"reroll" => ops.end(A::Reroll)?,
			"end_shop" => ops.end(A::EndShop)?,
			"cash_out" => ops.end(A::CashOut)?,
			"skip_pack" => ops.end(A::SkipPack)?,
			"sort_rank" => ops.end(A::SortHand(HandSort::Rank))?,
			"sort_suit" => ops.end(A::SortHand(HandSort::Suit))?,
			"endless" => return ops.end(Step::Endless),
			"dbg_skip_pack" => return ops.end(Step::ForcedSkip),
			"dbg_reseed" => return ops.seed().map(Step::Reseed),
			"dbg_fight" => {
				let boss = FinalBoss::from_key(ops.0.next()?)?;
				return ops.end(Step::Fight(boss));
			}
			"dbg_pack_joker" => {
				let slot = usize::from(ops.slot()?);
				let joker = Joker::from_key(ops.0.next()?)?;
				return ops.end(Step::PackJoker { slot, joker });
			}
			"dbg_pack_card" => {
				let slot = usize::from(ops.slot()?);
				if ops.0.next()? != "c_soul" {
					return None;
				}
				let joker =
					Joker::from_key(ops.0.next()?).filter(|&j| super::target::is_legendary(j))?;
				return ops.end(Step::PackSoul { slot, joker });
			}
			_ => return None,
		};
		Some(Step::Act(act))
	}

	/// Applies the line to `g`.
	///
	/// # Errors
	///
	/// Why the game does not allow the line; `g` is unchanged then.
	pub(super) fn apply(self, g: &mut Game) -> Result<(), Refusal> {
		match self {
			Step::Act(act) => g
				.step(without_ignored_targets(&g.areas, act))
				.map_err(Refusal::Action),
			Step::Endless => {
				let on_win_screen =
					g.run_won() && g.flow.state == State::RoundEval && !g.setup.endless;
				if !on_win_screen {
					return Err(Refusal::NoWinScreen);
				}
				g.setup.endless = true;
				Ok(())
			}
			Step::Reseed(seed) => {
				g.rng.reseed(seed);
				Ok(())
			}
			Step::ForcedSkip => {
				if !skip_refused(g) {
					return Err(Refusal::NoStuckPack);
				}
				actions::run(g, Action::SkipPack);
				Ok(())
			}
			Step::PackJoker { slot, joker } => {
				if super::target::put_pack_joker(g, slot, joker) {
					Ok(())
				} else {
					Err(Refusal::NoPackSlot)
				}
			}
			Step::PackSoul { slot, joker } => {
				if super::target::put_pack_soul(g, slot, joker) {
					Ok(())
				} else {
					Err(Refusal::NoArcanaSlot)
				}
			}
			Step::Fight(boss) => set_final_boss(g, boss).map_err(|_| Refusal::NoBossSelect),
		}
	}

	/// Applies the line to `g` in a replay that keeps the gauntlet's `base`:
	/// the first `dbg_fight` keeps the game it applies to (at the boss blind
	/// select) as the base, and each later one starts from a copy of it.
	///
	/// # Errors
	///
	/// As [`apply`](Self::apply); `g` is unchanged then.
	fn replay(self, g: &mut Game, base: &mut Option<Game>) -> Result<(), Refusal> {
		let Step::Fight(boss) = self else {
			return self.apply(g);
		};
		if let Some(b) = base {
			let mut fight = b.clone();
			set_final_boss(&mut fight, boss).map_err(|_| Refusal::NoBossSelect)?;
			*g = fight;
			return Ok(());
		}
		if !at_final_boss_select(g) {
			return Err(Refusal::NoBossSelect);
		}
		*base = Some(g.clone());
		self.apply(g)
	}
}

/// The script of an episode, written as it is played when recording is on
/// ([`BalConfig::record`](super::BalConfig::record)), and empty otherwise.
#[derive(Debug)]
pub(super) struct Recorder {
	on: bool,
	text: String,
}

impl Recorder {
	pub(super) fn new(on: bool) -> Recorder {
		Recorder {
			on,
			text: String::new(),
		}
	}

	/// Starts the script of a new run.
	pub(super) fn start_run(&mut self, header: &Header<'_>) {
		self.text.clear();
		if self.on {
			writeln!(self.text, "{header}").expect("a String takes every write");
		}
	}

	/// Starts from `script`, the script of a start point.
	pub(super) fn start_from(&mut self, script: &str) {
		self.text.clear();
		if self.on {
			self.text.push_str(script);
		}
	}

	/// Notes the episode's target joker as a comment line, which a replay
	/// skips.
	pub(super) fn note_target(&mut self, joker: Joker) {
		if self.on {
			writeln!(self.text, "# target {}", joker.key()).expect("a String takes every write");
		}
	}

	pub(super) fn push(&mut self, step: Step<'_>) {
		if self.on {
			writeln!(self.text, "{step}").expect("a String takes every write");
		}
	}

	pub(super) fn as_str(&self) -> &str {
		&self.text
	}
}

/// Whether `g` is in an open pack that the game does not let the player
/// skip: an Arcana or Spectral pack with an empty hand.
pub(super) fn skip_refused(g: &Game) -> bool {
	g.flow.state.is_pack() && !g.areas.pack_cards.is_empty() && g.check(Action::SkipPack).is_err()
}

fn takes_targets(card: &AnyCard) -> bool {
	card.as_card()
		.is_some_and(|card| consumables::targets(card.kind).is_some())
}

/// `act` as [`Game::step`] takes it. A script lists the hand cards that were
/// highlighted when a card was used, bought and used or picked. The game
/// ignores them if the card takes no targets, where `Game::step` refuses
/// them, so the positions listed for such a card are dropped if they are
/// cards of the hand.
fn without_ignored_targets(areas: &Areas, act: Action) -> Action {
	use Action as A;
	let ignored = |takes_targets: Option<bool>, listed: CardMask| {
		takes_targets == Some(false) && listed.fits(areas.hand.cards.len())
	};
	let at = |cards: &[AnyCard], index: u8| cards.get(usize::from(index)).map(takes_targets);
	let none = CardMask::EMPTY;
	match act {
		A::UseConsumable { index, targets } => {
			let card = areas.consumables.get(usize::from(index));
			let takes = card.map(|card| consumables::targets(card.kind).is_some());
			let targets = if ignored(takes, targets) {
				none
			} else {
				targets
			};
			A::UseConsumable { index, targets }
		}
		A::BuyAndUse { index, targets } if ignored(at(&areas.shop_jokers, index), targets) => {
			A::BuyAndUse {
				index,
				targets: none,
			}
		}
		A::PickPackCard { index, targets } if ignored(at(&areas.pack_cards, index), targets) => {
			A::PickPackCard {
				index,
				targets: none,
			}
		}
		_ => act,
	}
}

/// Replays `script` and returns, for each entry of `steps`, the game after
/// that many action lines (`0`: the new run of the header). Lines after the
/// largest step are not read.
///
/// # Errors
///
/// Returns the first reason there is no start point for every step: the
/// header or a line up to the largest step is not of the format, a line is
/// not legal in the game, the script is shorter than a step, or the run is
/// over at a step. No start point is returned then.
pub fn load_starts(script: &str, steps: &[usize]) -> Result<Vec<StartPoint>, ScriptError> {
	if steps.is_empty() {
		return Ok(Vec::new());
	}
	let mut lines = script
		.lines()
		.map(|raw| raw.split_once('#').map_or(raw, |(code, _)| code).trim())
		.filter(|line| !line.is_empty());
	let header_line = lines.next().ok_or(ScriptError::Empty)?;
	let header = Header::parse(header_line)?;
	let mut game = header.new_game();
	game.set_tracing(false);
	let mut text = format!("{header_line}\n");

	let mut wanted: Vec<usize> = (0..steps.len()).collect();
	wanted.sort_unstable_by_key(|&i| steps[i]);
	let mut wanted = wanted.into_iter().peekable();
	let mut points: Vec<(usize, StartPoint)> = Vec::with_capacity(steps.len());
	let mut fight_base: Option<Game> = None;
	let mut line = 0;
	loop {
		while let Some(i) = wanted.next_if(|&i| steps[i] == line) {
			if game.is_terminal() {
				return Err(ScriptError::Over { line });
			}
			let point = StartPoint {
				game: game.clone(),
				script: text.clone(),
				id: None,
			};
			points.push((i, point));
		}
		if wanted.peek().is_none() {
			break;
		}
		let code = lines.next().ok_or(ScriptError::TooShort { lines: line })?;
		line += 1;
		let step = Step::parse(code).ok_or_else(|| ScriptError::Unparseable {
			line,
			text: code.to_string(),
		})?;
		step.replay(&mut game, &mut fight_base)
			.map_err(|cause| ScriptError::Illegal {
				line,
				text: code.to_string(),
				cause,
			})?;
		text.push_str(code);
		text.push('\n');
	}
	points.sort_unstable_by_key(|&(i, _)| i);
	Ok(points.into_iter().map(|(_, point)| point).collect())
}

/// Replays the `.bal` script line by line until `stop` holds for the game
/// (checked before the first line and after each) or the script ends, and
/// returns the game then.
///
/// # Errors
///
/// Returns an error if the header or a line is not of the format, or a line
/// is not legal in the game.
pub fn replay_until(
	script: &str, mut stop: impl FnMut(&Game) -> bool,
) -> Result<Game, ScriptError> {
	let mut lines = script
		.lines()
		.map(|raw| raw.split_once('#').map_or(raw, |(code, _)| code).trim())
		.filter(|line| !line.is_empty());
	let header = Header::parse(lines.next().ok_or(ScriptError::Empty)?)?;
	let mut game = header.new_game();
	game.set_tracing(false);
	let mut fight_base: Option<Game> = None;
	for (number, code) in (1..).zip(lines) {
		if stop(&game) {
			break;
		}
		let parsed = Step::parse(code).ok_or_else(|| ScriptError::Unparseable {
			line: number,
			text: code.to_string(),
		})?;
		parsed
			.replay(&mut game, &mut fight_base)
			.map_err(|cause| ScriptError::Illegal {
				line: number,
				text: code.to_string(),
				cause,
			})?;
	}
	Ok(game)
}

#[cfg(test)]
mod tests {
	use std::sync::Arc;

	use super::super::{ACT_SKIP_PACK, BalConfig, BalEnv};
	use super::*;
	use crate::data::Joker;
	use crate::inject::Inject;
	use crate::{canon, num};

	/// An open Mega Spectral pack with Immolate, and a hand of five (Stuntman
	/// and Merry Andy).
	fn spectral_pack() -> Game {
		let mut game = Game::new_run("H28D9", Back::Red, Stake::White);
		game.inject(Inject::joker(Joker::Stuntman));
		game.inject(Inject::joker(Joker::MerryAndy));
		play(&mut game, &["select", "play 2 3", "cash_out", "open 1"]);
		game
	}

	/// The pack of [`spectral_pack`] after Immolate has destroyed the whole
	/// hand: a pick is left and the game refuses the skip.
	fn stuck_pack() -> Game {
		let mut game = spectral_pack();
		play(&mut game, &["pick 0 0"]);
		assert!(game.areas.hand.cards.is_empty() && skip_refused(&game));
		game
	}

	fn play(game: &mut Game, lines: &[&str]) {
		for line in lines {
			let step = Step::parse(line).expect("a line of the format");
			assert_eq!(step.apply(game), Ok(()), "{line} is legal");
		}
	}

	#[test]
	fn a_forced_pack_skip_is_recorded_as_its_own_line_and_replays() {
		let stuck = stuck_pack();
		let mut env = BalEnv::try_new(BalConfig {
			disable_softlocks: true,
			record: true,
			..BalConfig::default()
		})
		.unwrap();
		let start = StartPoint {
			game: stuck.clone(),
			script: String::new(),
			id: Some(0),
		};
		env.set_start(Some(Arc::new(start)), false);
		env.reset("START");
		let info = env.step_select(num::id(ACT_SKIP_PACK), &[]);
		assert_eq!((info.illegal, info.softlocks_avoided), (false, 1));
		assert_eq!(env.script(), "dbg_skip_pack\n");

		let mut replayed = stuck.clone();
		let skip = Step::parse("dbg_skip_pack").expect("a line of the format");
		assert_eq!(skip.apply(&mut replayed), Ok(()));
		assert_eq!(canon::from_sim(&replayed), canon::from_sim(env.game()));
		assert_ne!(replayed.flow.state, stuck.flow.state, "the pack is left");
	}

	#[test]
	fn a_forced_pack_skip_is_legal_only_where_the_game_refuses_the_skip() {
		let mut stuck = stuck_pack();
		assert!(Step::Act(Action::SkipPack).apply(&mut stuck).is_err());

		let mut open = spectral_pack();
		let before = canon::from_sim(&open);
		assert_eq!(Step::ForcedSkip.apply(&mut open), Err(Refusal::NoStuckPack));
		assert_eq!(canon::from_sim(&open), before);
		assert_eq!(Step::Act(Action::SkipPack).apply(&mut open), Ok(()));
	}

	#[test]
	fn a_gauntlet_episode_replays_from_its_lines() {
		use super::super::{ACT_PLAY, ACT_SELECT_BLIND, ACT_SKIP_BLIND, ACT_SKIP_PACK, N_ACTIONS};
		use crate::data::BlindKind;

		// The winning ante's small blind select, Crimson Heart ahead: the
		// blinds are skipped to the boss, whose fights are all lost.
		let mut start = Game::new_run("GAUNT1", Back::Red, Stake::White);
		start.run.ante = start.setup.win_ante;
		start.blind_select.boss = BlindKind::FinalHeart;
		let mut env = BalEnv::try_new(BalConfig {
			boss_gauntlet: true,
			record: true,
			..BalConfig::default()
		})
		.unwrap();
		env.set_start(
			Some(Arc::new(StartPoint {
				game: start.clone(),
				script: String::new(),
				id: None,
			})),
			false,
		);
		env.reset("GAUNT1");
		let mut games = vec![canon::from_sim(env.game())];
		let mut cuts = 0;
		for _ in 0..500 {
			let mut mask = [0u8; N_ACTIONS];
			let (mut obs, mut sel) = (vec![0.0; super::super::OBS_SIZE], vec![
				0.0;
				super::super::SEL_F
			]);
			let mut specs = vec![0; super::super::N_SEL_VERBS * super::super::SPEC_WIDTH];
			let mut hctx = vec![0; env.hand_ctx_len()];
			env.write_all_obs(&mut obs, &mut sel, &mut mask, &mut specs, &mut hctx);
			let info = if mask[ACT_SKIP_PACK] != 0 {
				env.step_select(num::id(ACT_SKIP_PACK), &[])
			} else if mask[ACT_SKIP_BLIND] != 0 {
				env.step_select(num::id(ACT_SKIP_BLIND), &[])
			} else if mask[ACT_SELECT_BLIND] != 0 {
				env.step_select(num::id(ACT_SELECT_BLIND), &[])
			} else if mask[ACT_PLAY] != 0 {
				let n = num::id(env.game().areas.hand.cards.len());
				(0..n)
					.map(|i| vec![i])
					.chain([vec![0, 1, 2, 3, 4], vec![0, 1, 2, 3]])
					.map(|cards| env.step_select(num::id(ACT_PLAY), &cards))
					.find(|info| !info.illegal)
					.expect("a hand can be played")
			} else {
				let first = mask.iter().position(|&m| m != 0).expect("a legal action");
				env.step_select(num::id(first), &[])
			};
			assert!(!info.illegal);
			cuts += usize::from(info.fight_end);
			if info.terminated || info.truncated {
				break;
			}
			games.push(canon::from_sim(env.game()));
		}
		assert_eq!(cuts, 5, "five trial fights were lost");
		assert_eq!(env.script().matches("dbg_fight").count(), 6);

		// Replayed line by line from the start, it passes every decision's
		// game (a line the env took by itself has no decision after it).
		let mut game = start;
		let mut base = None;
		let mut replayed = vec![canon::from_sim(&game)];
		for line in env.script().lines() {
			let step = Step::parse(line).expect("a line of the format");
			step.replay(&mut game, &mut base).expect("the line replays");
			replayed.push(canon::from_sim(&game));
		}
		let mut at = 0;
		for (k, g) in games.iter().enumerate() {
			let found = replayed[at..].iter().position(|r| r == g);
			at += found.unwrap_or_else(|| panic!("decision {k} is replayed"));
		}
	}

	#[test]
	fn a_forced_pack_skip_ends_a_run_of_rearranges() {
		let mut stuck = stuck_pack();
		play(&mut stuck, &["move_joker 0 1"]);
		assert_eq!(stuck.flow.rearranges, 1);
		assert_eq!(Step::ForcedSkip.apply(&mut stuck), Ok(()));
		assert_eq!(stuck.flow.rearranges, 0);
	}
}
