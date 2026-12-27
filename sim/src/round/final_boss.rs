//! The run's final boss (the showdown boss of the winning ante) from outside
//! the game: whether the player has reached its blind select, whether it is
//! still ahead unseen, and putting another boss in its place.

use std::{error, fmt};

use super::Blind;
use super::blind_select::{BlindSlot, BlindStatus};
use crate::data::{BlindKind, BlindSet, Boss};
use crate::game::{Game, Phase, State};

/// A boss to face at the winning ante: one of the showdown bosses, or the
/// combo of all of them but Amber Acorn at once.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FinalBoss {
	/// Amber Acorn.
	Acorn,
	/// Cerulean Bell.
	Bell,
	/// Crimson Heart.
	Heart,
	/// Verdant Leaf.
	Leaf,
	/// Violet Vessel.
	Vessel,
	/// Violet Vessel with the effects of Cerulean Bell, Crimson Heart and
	/// Verdant Leaf stacked on it (see
	/// [`Blind::stacked`](super::Blind::stacked)). Amber Acorn is left out:
	/// it flips and shuffles the jokers, hiding what the others need seen.
	Combo,
}

impl FinalBoss {
	/// The showdown bosses, then the combo.
	pub const ALL: [FinalBoss; 6] = [
		FinalBoss::Acorn,
		FinalBoss::Bell,
		FinalBoss::Heart,
		FinalBoss::Leaf,
		FinalBoss::Vessel,
		FinalBoss::Combo,
	];
	/// The showdown bosses, each the game's own blind, in key order.
	pub const SHOWDOWNS: [FinalBoss; 5] = [
		FinalBoss::Acorn,
		FinalBoss::Bell,
		FinalBoss::Heart,
		FinalBoss::Leaf,
		FinalBoss::Vessel,
	];

	/// The showdown boss of blind `kind`, `None` for a blind that is not one.
	#[must_use]
	pub fn of(kind: BlindKind) -> Option<FinalBoss> {
		FinalBoss::SHOWDOWNS.into_iter().find(|b| b.kind() == kind)
	}

	/// The boss's blind: the one it is set as.
	#[must_use]
	pub fn kind(self) -> BlindKind {
		match self {
			FinalBoss::Acorn => BlindKind::FinalAcorn,
			FinalBoss::Bell => BlindKind::FinalBell,
			FinalBoss::Heart => BlindKind::FinalHeart,
			FinalBoss::Leaf => BlindKind::FinalLeaf,
			FinalBoss::Vessel | FinalBoss::Combo => BlindKind::FinalVessel,
		}
	}

	/// The effects stacked on [`kind`](Self::kind)'s.
	#[must_use]
	pub fn stacked(self) -> BlindSet {
		let mut set = BlindSet::default();
		if self == FinalBoss::Combo {
			for k in super::STACKABLE {
				set.insert(k);
			}
		}
		set
	}

	/// The boss's name: its blind's key (`bl_final_bell`), or `combo`.
	#[must_use]
	pub fn key(self) -> &'static str {
		match self {
			FinalBoss::Combo => "combo",
			_ => self.kind().key(),
		}
	}

	/// The boss of the blind `blind` as it was set: `None` for a blind that
	/// is none of them (Verdant Leaf lifted from a combo makes it none).
	#[must_use]
	pub fn of_blind(blind: &Blind) -> Option<FinalBoss> {
		let kind = blind.kind?;
		if blind.stacked == BlindSet::default() {
			FinalBoss::of(kind)
		} else {
			(kind == FinalBoss::Combo.kind() && blind.stacked == FinalBoss::Combo.stacked())
				.then_some(FinalBoss::Combo)
		}
	}

	/// The boss named `key` (see [`key`](Self::key)).
	#[must_use]
	pub fn from_key(key: &str) -> Option<FinalBoss> {
		FinalBoss::ALL.into_iter().find(|b| b.key() == key)
	}
}

/// Whether `g` waits at the blind select of the winning ante's boss: the
/// first moment the player sees which boss it is.
#[must_use]
pub fn at_final_boss_select(g: &Game) -> bool {
	g.flow.phase != Phase::GameOver
		&& g.flow.state == State::BlindSelect
		&& g.blind_select.on_deck == Some(BlindSlot::Boss)
		&& g.run.ante == g.setup.win_ante
}

/// Whether the ante's boss is the winning ante's showdown boss and the player
/// has not reached its blind yet: from the roll that picks it (as the ante
/// before is beaten) until its blind select.
#[must_use]
pub fn final_boss_ahead(g: &Game) -> bool {
	g.blind_select.boss.boss() == Some(Boss::Showdown)
		&& g.blind_select.states[BlindSlot::Boss] == BlindStatus::Upcoming
		&& g.run.ante <= g.setup.win_ante
}

/// [`set_final_boss`] on a game that is not at
/// [`at_final_boss_select`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NotAtFinalBossSelect;

impl fmt::Display for NotAtFinalBossSelect {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		f.write_str("the game is not at the blind select of the winning ante's boss")
	}
}

impl error::Error for NotAtFinalBossSelect {}

/// Makes `boss` the boss of `g`, which waits at the winning ante's boss blind
/// select; nothing else changes (the boss counts of the boss rolls stay).
///
/// # Errors
///
/// Returns [`NotAtFinalBossSelect`], and changes nothing, unless
/// [`at_final_boss_select`] holds.
pub fn set_final_boss(g: &mut Game, boss: FinalBoss) -> Result<(), NotAtFinalBossSelect> {
	if !at_final_boss_select(g) {
		return Err(NotAtFinalBossSelect);
	}
	g.blind_select.boss = boss.kind();
	g.blind_select.stacked = boss.stacked();
	Ok(())
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::Stake;
	use crate::data::{ALL_BLINDS, Back};

	#[test]
	fn the_showdowns_are_the_games_showdown_bosses() {
		let data: Vec<BlindKind> = ALL_BLINDS
			.into_iter()
			.filter(|b| b.boss() == Some(Boss::Showdown))
			.collect();
		let ours: Vec<BlindKind> = FinalBoss::SHOWDOWNS.map(FinalBoss::kind).to_vec();
		assert_eq!(ours, data);
		for b in FinalBoss::SHOWDOWNS {
			assert_eq!(FinalBoss::of(b.kind()), Some(b));
		}
		assert_eq!(FinalBoss::of(BlindKind::Hook), None);
	}

	#[test]
	fn keys_round_trip() {
		for b in FinalBoss::ALL {
			assert_eq!(FinalBoss::from_key(b.key()), Some(b));
		}
		assert_eq!(FinalBoss::from_key("bl_hook"), None);
	}

	#[test]
	fn a_new_run_is_not_at_the_final_boss() {
		let mut g = Game::new_run("ABCDEFGH", Back::Red, Stake::White);
		assert!(!at_final_boss_select(&g));
		assert!(!final_boss_ahead(&g));
		assert_eq!(
			set_final_boss(&mut g, FinalBoss::Bell),
			Err(NotAtFinalBossSelect)
		);
	}
}
