//! The ante's blinds: their states, the boss and the skip tags
//! (`G.GAME.round_resets`).

use std::ops::{Index, IndexMut};
use std::slice;

use crate::data::{ALL_BLINDS, BlindKind, BlindSet, TagKind};
use crate::pools;
use crate::rng::PseudoRandom;

/// A blind's state on the blind select screen
/// (`G.GAME.round_resets.blind_states`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BlindStatus {
	Select,
	Upcoming,
	Current,
	Defeated,
	Skipped,
}

impl BlindStatus {
	/// Every status, in the order above.
	pub const ALL: [BlindStatus; 5] = [
		BlindStatus::Select,
		BlindStatus::Upcoming,
		BlindStatus::Current,
		BlindStatus::Defeated,
		BlindStatus::Skipped,
	];

	/// The game's own string for the state (`'Select'`, `'Upcoming'`, ...).
	#[must_use]
	pub fn name(self) -> &'static str {
		match self {
			BlindStatus::Select => "Select",
			BlindStatus::Upcoming => "Upcoming",
			BlindStatus::Current => "Current",
			BlindStatus::Defeated => "Defeated",
			BlindStatus::Skipped => "Skipped",
		}
	}

	/// Whether the blind is behind the player: defeated or skipped.
	#[must_use]
	pub fn is_done(self) -> bool {
		matches!(self, BlindStatus::Defeated | BlindStatus::Skipped)
	}
}

/// One of the ante's three blinds, as the game keys them (`Small`, `Big`,
/// `Boss`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BlindSlot {
	Small = 0,
	Big = 1,
	Boss = 2,
}

impl BlindSlot {
	/// Every slot, in the ante's order.
	pub const ALL: [BlindSlot; 3] = [BlindSlot::Small, BlindSlot::Big, BlindSlot::Boss];

	/// The slot's position in [`BlindSlot::ALL`].
	#[inline]
	#[must_use]
	pub const fn index(self) -> usize {
		self as usize
	}

	/// The slot of blind `kind`: every blind but the small and the big one
	/// is the boss.
	#[must_use]
	pub fn of(kind: BlindKind) -> BlindSlot {
		match kind {
			BlindKind::Small => BlindSlot::Small,
			BlindKind::Big => BlindSlot::Big,
			_ => BlindSlot::Boss,
		}
	}

	/// The game's own key for the slot (`'Small'`, `'Big'`, `'Boss'`).
	#[must_use]
	pub fn name(self) -> &'static str {
		match self {
			BlindSlot::Small => "Small",
			BlindSlot::Big => "Big",
			BlindSlot::Boss => "Boss",
		}
	}
}

/// One value for each blind of an ante.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct PerBlind<T>(pub(crate) [T; BlindSlot::ALL.len()]);

impl<T: Copy> PerBlind<T> {
	/// `value` for every blind.
	#[must_use]
	pub fn all(value: T) -> PerBlind<T> {
		PerBlind([value; BlindSlot::ALL.len()])
	}
}

impl<T> PerBlind<T> {
	/// The values, from the small blind to the boss.
	pub fn iter(&self) -> slice::Iter<'_, T> {
		self.0.iter()
	}
}

impl<'table, T> IntoIterator for &'table PerBlind<T> {
	type IntoIter = slice::Iter<'table, T>;
	type Item = &'table T;

	fn into_iter(self) -> slice::Iter<'table, T> {
		self.iter()
	}
}

impl<T> Index<BlindSlot> for PerBlind<T> {
	type Output = T;

	#[inline]
	fn index(&self, slot: BlindSlot) -> &T {
		&self.0[slot.index()]
	}
}

impl<T> IndexMut<BlindSlot> for PerBlind<T> {
	#[inline]
	fn index_mut(&mut self, slot: BlindSlot) -> &mut T {
		&mut self.0[slot.index()]
	}
}

/// The tags for skipping the ante's small and big blind
/// (`G.GAME.round_resets.blind_tags`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SkipTags {
	pub small: Option<TagKind>,
	pub big: Option<TagKind>,
}

impl SkipTags {
	/// The tag for skipping the blind at `slot`: the boss has none.
	#[must_use]
	pub fn of(self, slot: BlindSlot) -> Option<TagKind> {
		match slot {
			BlindSlot::Small => self.small,
			BlindSlot::Big => self.big,
			BlindSlot::Boss => None,
		}
	}
}

/// How often each blind has been the boss (`G.GAME.bosses_used`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BossesUsed([u32; ALL_BLINDS.len()]);

impl Index<BlindKind> for BossesUsed {
	type Output = u32;

	#[inline]
	fn index(&self, blind: BlindKind) -> &u32 {
		&self.0[blind.index()]
	}
}

impl IndexMut<BlindKind> for BossesUsed {
	#[inline]
	fn index_mut(&mut self, blind: BlindKind) -> &mut u32 {
		&mut self.0[blind.index()]
	}
}

/// The ante's blinds (`G.GAME.round_resets`' blind fields).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BlindSelect {
	/// Each blind's state (`G.GAME.round_resets.blind_states`).
	pub states: PerBlind<BlindStatus>,
	/// The ante's boss.
	pub boss: BlindKind,
	pub skip_tags: SkipTags,
	/// Whether the boss was rerolled this ante
	/// (`G.GAME.round_resets.boss_rerolled`).
	pub boss_rerolled: bool,
	/// The blind the player selected last (`G.GAME.round_resets.blind`).
	pub selected: Option<BlindKind>,
	/// The blind the select screen offers (`G.GAME.blind_on_deck`).
	pub on_deck: Option<BlindSlot>,
	pub bosses_used: BossesUsed,
	/// Showdown bosses (of [`STACKABLE`](super::STACKABLE)) whose effects the
	/// boss brings on top of its own when it is set (see
	/// [`Blind::stacked`](super::Blind::stacked)): empty in the game, which
	/// has one boss at a time. The next boss roll clears it.
	pub stacked: BlindSet,
}

impl Default for BlindSelect {
	fn default() -> BlindSelect {
		BlindSelect {
			states: PerBlind([
				BlindStatus::Select,
				BlindStatus::Upcoming,
				BlindStatus::Upcoming,
			]),
			boss: BlindKind::Small,
			skip_tags: SkipTags::default(),
			boss_rerolled: false,
			selected: None,
			on_deck: None,
			bosses_used: BossesUsed::default(),
			stacked: BlindSet::default(),
		}
	}
}

impl BlindSelect {
	/// The ante's blind in `slot`.
	#[must_use]
	pub fn kind(&self, slot: BlindSlot) -> BlindKind {
		match slot {
			BlindSlot::Small => BlindKind::Small,
			BlindSlot::Big => BlindKind::Big,
			BlindSlot::Boss => self.boss,
		}
	}

	/// The blind the "select" button refers to.
	#[must_use]
	pub fn on_deck_kind(&self) -> Option<BlindKind> {
		self.on_deck.map(|slot| self.kind(slot))
	}

	/// The ante's next blind: the small or the big blind if not done, else
	/// the boss.
	#[must_use]
	pub fn next_slot(&self) -> BlindSlot {
		[BlindSlot::Small, BlindSlot::Big]
			.into_iter()
			.find(|&slot| !self.states[slot].is_done())
			.unwrap_or(BlindSlot::Boss)
	}

	/// `reset_blinds()`: once the boss is defeated, the next ante's blinds
	/// and a new boss (not one of the `banned` ones).
	pub(crate) fn reset(
		&mut self, win_ante: i32, ante: i32, banned: BlindSet, rng: &mut PseudoRandom,
	) {
		if self.states[BlindSlot::Boss] == BlindStatus::Defeated {
			self.states = PerBlind::all(BlindStatus::Upcoming);
			self.on_deck = Some(BlindSlot::Small);
			self.boss = pools::roll_boss(win_ante, ante, banned, self, rng);
			self.boss_rerolled = false;
			self.stacked = BlindSet::default();
		}
	}
}
