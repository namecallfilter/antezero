//! The target-joker curriculum: some episodes get a target joker that the
//! first Buffoon pack they open offers in its first slot, and that the
//! policy must take.
//!
//! - **Draw.** At a reset into a new run (never a start point), the episode
//!   is targeted with probability [`BalConfig::target_frac`] and its target
//!   is drawn uniformly from [`BalConfig::target_jokers`]. Both draws come
//!   from a hash of the episode's seed, never from the game's random
//!   streams, so the game is the untargeted game of the same seed until the
//!   spawn, and the same seed and settings always give the same target.
//! - **Spawn.** When the first Buffoon pack of any size opens (from the shop
//!   or a tag), its card in slot 0 is replaced by a plain copy of the target
//!   (no edition, no stickers; the replaced card's id is reused, so later
//!   card ids are unchanged), and the mask then allows only picking it: no
//!   other pick, no skip, no sale, no use. A Mega pack's second pick is free.
//!   The other slots are the seed's. Nothing is drawn from the game's random
//!   streams (To Do List's poker hand comes from a fresh copy of the run's
//!   seed's streams).
//! - **Edge cases.** A pack that already holds the target forces that slot
//!   and spawns nothing. A pack opened with no free joker slot is left as
//!   the seed made it and the target waits for the next Buffoon pack. Once
//!   the target is owned by any means (bought from the shop, say) nothing is
//!   spawned or forced any more.
//! - **Reward.** Selling the target costs [`BalConfig::target_sold_penalty`],
//!   once per episode. Taking it pays nothing.
//!
//! The spawn is recorded in the episode's script as `dbg_pack_joker SLOT
//! KEY` after the line that opened the pack, so the script replays it.

use std::mem;

use super::BalConfig;
use super::ids::{center_id, jokers_by_key};
use crate::card::{self, AnyCard, CardLike, Kind};
use crate::data::{Center, Joker, RARITY_POOL_4};
use crate::game::{Game, State};
use crate::num;
use crate::rng::{PseudoRandom, splitmix64};

/// The default target set: every joker that a Buffoon pack can hold, the
/// non-legendary ones, in the observation's (alphabetical) order.
#[must_use]
pub fn default_target_jokers() -> Vec<Joker> {
	jokers_by_key()
		.iter()
		.copied()
		.filter(|j| !RARITY_POOL_4.contains(j))
		.collect()
}

/// Parses a comma-separated list (or single key) of joker keys; empty string
/// returns [`default_target_jokers`].
///
/// # Errors
///
/// Returns an error naming the first unknown or empty key.
pub fn parse_target_jokers(spec: &str) -> Result<Vec<Joker>, String> {
	let trimmed = spec.trim();
	if trimmed.is_empty() {
		return Ok(default_target_jokers());
	}
	let mut out = Vec::new();
	for part in trimmed.split(',') {
		let key = part.trim();
		let Some(j) = Joker::from_key(key) else {
			return Err(format!("unknown target joker key {key:?}"));
		};
		out.push(j);
	}
	Ok(out)
}

/// The target of the episode with seed `seed`, if it is targeted.
pub(super) fn draw(seed: &str, cfg: &BalConfig) -> Option<Joker> {
	if cfg.target_frac <= 0.0 || cfg.target_jokers.is_empty() {
		return None;
	}
	let mut h: u64 = 0x7a72_6765_745f_6a6b; // "target" salt
	for &b in seed.as_bytes() {
		h = splitmix64(h ^ u64::from(b));
	}
	let u = splitmix64(h);
	#[expect(clippy::cast_precision_loss, reason = "53 bits fit an f64 exactly")]
	let x = (u >> 11) as f64 * (1.0 / (1u64 << 53) as f64);
	if x >= f64::from(cfg.target_frac) {
		return None;
	}
	let i = num::pick(splitmix64(u) >> 11, cfg.target_jokers.len());
	Some(cfg.target_jokers[i])
}

/// The value of the observation's `target` column for `j`: the `center_id`
/// card column of a joker card (the center id + 1), 0 for no target.
pub(super) fn target_feature(j: Option<Joker>) -> f32 {
	j.map_or(0.0, |j| f32::from(center_id(Center::Joker(j)) + 1))
}

/// Replaces card `slot` of the open Buffoon pack of `g` with a plain `j`
/// that keeps the replaced card's id. Draws nothing from the game's random
/// streams. `false`, and `g` unchanged, if no Buffoon pack is open or it
/// has no card `slot`.
pub(crate) fn put_pack_joker(g: &mut Game, slot: usize, j: Joker) -> bool {
	if g.flow.state != State::BuffoonPack {
		return false;
	}
	let Some(AnyCard::Card(old)) = g.areas.pack_cards.get(slot) else {
		return false;
	};
	let old = old.clone();
	let next_id = g.areas.next_sort_id;
	let scratch = PseudoRandom::new_untraced(g.rng.seed());
	let game_rng = mem::replace(&mut g.rng, scratch);
	let mut c = card::make_card(g, Kind::Joker(j));
	g.rng = game_rng;
	g.areas.next_sort_id = next_id;
	c.core.id = old.core.id;
	g.areas.pack_cards[slot] = AnyCard::Card(c);
	card::unmark_used(&g.areas, &mut g.history, &old);
	true
}

/// The target of an episode and how far it got.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Target {
	/// The target joker; `None` for an untargeted episode.
	pub(super) joker: Option<Joker>,
	/// No Buffoon pack has offered it yet (and it is not owned).
	pub(super) pending: bool,
	/// The pack slot that must be picked, while the forced pick is due.
	pub(super) force: Option<usize>,
	/// The largest card id of the last Buffoon pack looked at, to tell a
	/// newly opened pack from the one already seen.
	pub(super) pack_seen: u32,
	/// The target has been owned this episode.
	pub(super) taken: bool,
	/// The target has been sold this episode.
	pub(super) sold: bool,
}

impl Target {
	pub(super) fn new(joker: Option<Joker>) -> Target {
		Target {
			joker,
			pending: joker.is_some(),
			..Target::default()
		}
	}

	/// After an action changed `g`: notes the target owned, and returns the
	/// slot of a Buffoon pack that just opened and must offer the target
	/// (the caller spawns it there if it is not there yet).
	pub(super) fn after_action(&mut self, g: &Game) -> Option<usize> {
		let j = self.joker?;
		let kind = Kind::Joker(j);
		if !self.taken && g.areas.jokers.iter().any(|c| c.kind == kind) {
			self.taken = true;
			self.pending = false;
			self.force = None;
		}
		if g.flow.state != State::BuffoonPack {
			self.force = None;
			return None;
		}
		if !self.pending {
			return None;
		}
		let top = g.areas.pack_cards.iter().map(|c| c.core().id).max()?;
		if top <= self.pack_seen {
			return None;
		}
		self.pack_seen = top;
		if !g.areas.joker_room() {
			return None;
		}
		let slot = g
			.areas
			.pack_cards
			.iter()
			.position(|c| c.as_card().is_some_and(|c| c.kind == kind))
			.unwrap_or(0);
		self.pending = false;
		self.force = Some(slot);
		Some(slot)
	}

	/// Whether the target is in the joker area now.
	pub(super) fn held(&self, g: &Game) -> bool {
		self.joker
			.is_some_and(|j| g.areas.jokers.iter().any(|c| c.kind == Kind::Joker(j)))
	}

	/// The target's position in [`jokers_by_key`], `-1` for none.
	pub(super) fn index(&self) -> i32 {
		self.joker.map_or(-1, |j| {
			num::id(
				jokers_by_key()
					.iter()
					.position(|&k| k == j)
					.expect("every joker has a key"),
			)
		})
	}
}
