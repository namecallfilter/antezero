//! The target-joker curriculum: some episodes get a target joker that the
//! first Buffoon pack they open offers in its first slot (for a legendary
//! target, The Soul in the first slot of the first Arcana pack), and that
//! the policy must take.
//!
//! - **Draw.** At a reset into a new run (never a start point), the episode
//!   is targeted with probability [`BalConfig::target_frac`] and its target
//!   is drawn from [`BalConfig::target_jokers`], uniformly or in proportion
//!   to [`BalConfig::target_weights`] (see [`target_weights_for`] for a
//!   weights file's keys). Both draws come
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
//!   seed's streams). While the target waits for its pack and a joker slot
//!   is free, the shop allows only opening its first Buffoon pack.
//! - **Legendary targets** ([`BalConfig::target_legendary`]; Canio
//!   `j_caino`, Triboulet `j_triboulet`, Yorick `j_yorick`, Chicot
//!   `j_chicot`, Perkeo `j_perkeo`). No Buffoon pack can hold a legendary,
//!   so the spawn goes through The Soul: when the first **Arcana** pack of
//!   any size opens, its card in slot 0 is replaced by The Soul (the
//!   replaced card's id reused, nothing drawn from the game's streams), and
//!   the mask allows only picking (using) it. That Soul makes exactly the
//!   target, plain: the real Soul's legendary can roll an edition (its
//!   `create_card` polls `edi` + `sou`) and never gets stickers (it is not
//!   made for the shop or a pack); here the edition is forced to none, and
//!   the rarity roll, the pool draw and the edition poll are all skipped,
//!   so using it draws nothing from the game's streams
//!   ([`Watch::soul`](crate::joker::Watch::soul) carries the forced key).
//!   An Arcana pack that already holds The Soul (a natural 0.3% roll) still
//!   gets slot 0 forced and replaced: the natural Soul stays where it is,
//!   and makes a legendary of the seed's own roll if a Mega pack's second
//!   pick takes it. Buffoon packs are not touched for a legendary target,
//!   Spectral packs never spawn, and the shop forcing opens the first
//!   Arcana pack. The other rules (owned, no free slot, Mega) are the
//!   Buffoon pack's, below.
//! - **Edge cases.** A Buffoon pack that already holds the target forces
//!   that slot and spawns nothing. A pack opened with no free joker slot is
//!   left as the seed made it and the target waits for the next pack of its
//!   kind. Once the target is owned by any means (bought from the shop, say)
//!   nothing is spawned or forced any more.
//! - **Sale.** The first sale of the target, once per episode: with
//!   [`TargetSellMode::Flat`] (the default) it costs
//!   [`BalConfig::target_sold_penalty`]; with [`TargetSellMode::Trigger`]
//!   it pays [`BalConfig::target_sold_trigger_reward`] if the sale fired
//!   the joker's sell ability (Luchador disabling an active boss blind that
//!   is not disabled yet, Diet Cola's Double Tag, an Invisible Joker of two
//!   rounds or more copying a joker) and costs
//!   [`BalConfig::target_sold_penalty_notrigger`] if not. A joker that
//!   destroys itself (Gros Michel, Popcorn, ...) is not sold. Taking the
//!   target pays nothing.
//! - **Trigger.** The game watches the target's kind (`joker::trigger` has
//!   the rule: a real effect on the score, money, cards, consumables, tags
//!   or hand levels by a card of that kind acting for itself, not a
//!   Blueprint or Brainstorm copying it, and not bookkeeping such as a
//!   scaling counter or a decaying joker running down). An ante in which it
//!   triggered at least once, or, for a joker of
//!   [`PASSIVE_JOKERS`](crate::balatro::PASSIVE_JOKERS), at whose end it is
//!   held, counts as a triggered ante: it pays
//!   [`BalConfig::target_trigger_reward`] once, when the ante number changes
//!   (an effect in the step that changes it belongs to the ante that ends),
//!   and for the last ante when the episode ends. The step info counts
//!   these antes whatever the reward. The legendaries: Canio scales up
//!   (`caino_xmult`) when face cards are destroyed and scores its ×mult;
//!   Yorick scales up (`x_mult`) every 23 discards and scores its ×mult;
//!   Triboulet scores ×2 for each scoring King or Queen; Perkeo's negative
//!   copy of a consumable at the end of the shop is a real effect; Chicot
//!   is passive (held at the ante's end) and also triggers when it
//!   disables a boss blind as it is set.
//! - **Reset.** An ante in which the target's built value was reset by the
//!   player's choice (`joker::trigger` has the list: Ride the Bus scoring a
//!   face card, Obelisk's most played hand, Green Joker discarded down to
//!   0; never the round's own resets or decay) costs
//!   [`BalConfig::target_reset_penalty`] once, closed and paid like a
//!   triggered ante (an ante can be both). The step info counts these antes
//!   whatever the penalty. No legendary resets.
//!
//! The spawn is recorded in the episode's script after the line that
//! opened the pack, so the script replays it: `dbg_pack_joker SLOT KEY` for
//! a Buffoon pack, `dbg_pack_card SLOT c_soul KEY` for The Soul that makes
//! the legendary `KEY`.

use std::mem;

use super::BalConfig;
use super::bal_config::TargetSellMode;
use super::ids::{center_id, jokers_by_key};
use crate::card::{AnyCard, CardLike, Kind};
use crate::data::{Center, Joker, PackKind, RARITY_POOL_4, Spectral};
use crate::flow::{make_card, unmark_used};
use crate::game::{Game, State};
use crate::joker::is_passive;
use crate::num;
use crate::rng::{PseudoRandom, splitmix64};

/// The default target set: every joker that a Buffoon pack can hold, the
/// non-legendary ones, in the observation's (alphabetical) order.
#[must_use]
pub fn default_target_jokers() -> Vec<Joker> {
	target_pool(false)
}

/// The default target set with `legendary`
/// ([`BalConfig::target_legendary`]): [`default_target_jokers`], plus the
/// five legendaries if `legendary`, in the observation's (alphabetical)
/// order.
#[must_use]
pub fn target_pool(legendary: bool) -> Vec<Joker> {
	jokers_by_key()
		.iter()
		.copied()
		.filter(|j| legendary || !is_legendary(*j))
		.collect()
}

/// Whether `j` is one of the five legendary jokers, which only The Soul
/// makes.
#[must_use]
pub fn is_legendary(j: Joker) -> bool {
	RARITY_POOL_4.contains(&j)
}

/// Parses a comma-separated list (or single key) of joker keys; empty string
/// returns [`target_pool`]`(legendary)`. A legendary key needs `legendary`
/// ([`BalConfig::target_legendary`]): a legendary target is spawned through
/// The Soul, which the option turns on.
///
/// # Errors
///
/// Returns an error naming the first unknown or empty key, or the first
/// legendary key if not `legendary`.
pub fn parse_target_jokers(spec: &str, legendary: bool) -> Result<Vec<Joker>, String> {
	let trimmed = spec.trim();
	if trimmed.is_empty() {
		return Ok(target_pool(legendary));
	}
	let mut out = Vec::new();
	for part in trimmed.split(',') {
		let key = part.trim();
		let Some(j) = Joker::from_key(key) else {
			return Err(format!("unknown target joker key {key:?}"));
		};
		if is_legendary(j) && !legendary {
			return Err(format!(
				"target joker {key} is legendary: it needs target_legendary"
			));
		}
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
	let i = if cfg.target_weights.is_empty() {
		num::pick(splitmix64(u) >> 11, cfg.target_jokers.len())
	} else {
		#[expect(clippy::cast_precision_loss, reason = "53 bits fit an f64 exactly")]
		let y = (splitmix64(u) >> 11) as f64 * (1.0 / (1u64 << 53) as f64);
		weighted_pick(&cfg.target_weights, y)
	};
	Some(cfg.target_jokers[i])
}

/// Deterministic 30% roll for whether a forced Buffoon-pack target gets the
/// Eternal sticker (on stakes with `enable_eternals_in_shop` and for
/// `eternal_compat` jokers); draws nothing from the game's RNG streams.
pub(super) fn draw_eternal(seed: &str, cfg: &BalConfig) -> bool {
	if !cfg.target_eternal {
		return false;
	}
	let mut h: u64 = 0x6574_6572_6e61_6c31; // "eternal1" salt
	for &b in seed.as_bytes() {
		h = splitmix64(h ^ u64::from(b));
	}
	let u = splitmix64(h);
	#[expect(clippy::cast_precision_loss, reason = "53 bits fit an f64 exactly")]
	let x = (u >> 11) as f64 * (1.0 / (1u64 << 53) as f64);
	x < 0.3
}

/// The index `i` whose share of the cumulative weights holds `y` in
/// `[0, 1)`; never one of weight 0.
fn weighted_pick(weights: &[f64], y: f64) -> usize {
	let total: f64 = weights.iter().sum();
	let mut at = y * total;
	let mut last = 0;
	for (i, &w) in weights.iter().enumerate() {
		if w <= 0.0 {
			continue;
		}
		if at < w {
			return i;
		}
		at -= w;
		last = i;
	}
	last
}

/// The weights of `jokers` for [`BalConfig::target_weights`] from
/// `(key, weight)` pairs (a weights file): a joker the pairs do not name
/// gets the median of the weights they give the jokers of `jokers`, or 1
/// if they name none.
///
/// # Errors
///
/// Returns an error naming an unknown key or a weight that is negative or
/// not finite.
pub fn target_weights_for(jokers: &[Joker], pairs: &[(String, f64)]) -> Result<Vec<f64>, String> {
	let mut named = vec![None; jokers.len()];
	for (key, w) in pairs {
		let Some(j) = Joker::from_key(key) else {
			return Err(format!("unknown target weight joker key {key:?}"));
		};
		if !(w.is_finite() && *w >= 0.0) {
			return Err(format!(
				"target weight of {key} must be finite and >= 0, got {w}"
			));
		}
		if let Some(i) = jokers.iter().position(|&k| k == j) {
			named[i] = Some(*w);
		}
	}
	let mut given: Vec<f64> = named.iter().flatten().copied().collect();
	given.sort_by(f64::total_cmp);
	let median = match given.len() {
		0 => 1.0,
		n if n % 2 == 1 => given[n / 2],
		n => f64::midpoint(given[n / 2 - 1], given[n / 2]),
	};
	Ok(named.into_iter().map(|w| w.unwrap_or(median)).collect())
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
	put_pack_card(g, slot, State::BuffoonPack, Kind::Joker(j))
}

/// Replaces card `slot` of the open Arcana pack of `g` with The Soul, which
/// keeps the replaced card's id and makes a plain `legendary` when it is
/// used ([`Watch::soul`](crate::joker::Watch::soul)). Draws nothing from
/// the game's random streams. `false`, and `g` unchanged, if no Arcana pack
/// is open or it has no card `slot`.
pub(crate) fn put_pack_soul(g: &mut Game, slot: usize, legendary: Joker) -> bool {
	if !put_pack_card(g, slot, State::TarotPack, Kind::Spectral(Spectral::Soul)) {
		return false;
	}
	let id = g.areas.pack_cards[slot].core().id;
	g.watch.soul = Some((id, legendary));
	true
}

/// Replaces card `slot` of the pack open in `state` with a plain `kind`
/// that keeps the replaced card's id, drawing nothing from the game's
/// random streams.
fn put_pack_card(g: &mut Game, slot: usize, state: State, kind: Kind) -> bool {
	if g.flow.state != state {
		return false;
	}
	let Some(AnyCard::Card(old)) = g.areas.pack_cards.get(slot) else {
		return false;
	};
	let old = *old;
	let next_id = g.areas.last_id;
	let scratch = PseudoRandom::new_untraced(g.rng.seed());
	let game_rng = mem::replace(&mut g.rng, scratch);
	let mut c = make_card(g, kind);
	g.rng = game_rng;
	g.areas.last_id = next_id;
	c.core.id = old.core.id;
	g.areas.pack_cards[slot] = AnyCard::Card(c);
	unmark_used(&g.areas, &mut g.history, &old);
	true
}

/// The pack kind that spawns `j`: Arcana (through The Soul) for a
/// legendary, else Buffoon.
pub(super) fn spawn_pack(j: Joker) -> PackKind {
	if is_legendary(j) {
		PackKind::Arcana
	} else {
		PackKind::Buffoon
	}
}

/// The target of an episode and how far it got.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Target {
	/// The target joker; `None` for an untargeted episode.
	pub(super) joker: Option<Joker>,
	/// No pack of its [`spawn_pack`] kind has offered it yet (and it is not
	/// owned).
	pub(super) pending: bool,
	/// The pack slot that must be picked, while the forced pick is due.
	pub(super) force: Option<usize>,
	/// The largest card id of the last spawn pack looked at, to tell a
	/// newly opened pack from the one already seen.
	pub(super) pack_seen: u32,
	/// The target has been owned this episode.
	pub(super) taken: bool,
	/// The target has been sold this episode.
	pub(super) sold: bool,
	/// The first sale of the target fired its sell ability (metric only).
	pub(super) sold_fired: bool,
	/// The ante of the first sale of the target, 0 if unsold (metric only).
	pub(super) sold_ante: i32,
	/// The ante whose triggers are being counted.
	pub(super) ante: i32,
	/// The target triggered in [`ante`](Self::ante).
	pub(super) triggered: bool,
	/// The antes counted as triggered this episode.
	pub(super) trigger_antes: i32,
	/// The target's built value was reset by the player's choice in
	/// [`ante`](Self::ante).
	pub(super) reset: bool,
	/// The antes counted as reset this episode.
	pub(super) reset_antes: i32,
	/// The target was held after some step of [`ante`](Self::ante).
	pub(super) held_in_ante: bool,
	/// The antes in which the target was held or triggered this episode.
	pub(super) held_antes: i32,
	/// Deterministic 30% eternal roll for a forced Buffoon-pack target.
	pub(super) eternal_roll: bool,
	/// The target was spawned by the curriculum (Buffoon pack or forced Soul).
	pub(super) forced_spawn: bool,
}

/// The antes [`Target::after_step`] closed: as triggered, as reset (0 or 1
/// each).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct Closed {
	pub(super) triggered: i32,
	pub(super) reset: i32,
}

impl Target {
	pub(super) fn new(joker: Option<Joker>, ante: i32, eternal_roll: bool) -> Target {
		Target {
			joker,
			pending: joker.is_some(),
			ante,
			eternal_roll,
			..Target::default()
		}
	}

	/// The reward of the first sale of the target, `fired` if it fired its
	/// sell ability.
	pub(super) fn sale_reward(cfg: &BalConfig, fired: bool) -> f32 {
		match cfg.target_sell_reward_mode {
			TargetSellMode::Flat => -cfg.target_sold_penalty,
			TargetSellMode::Trigger if fired => cfg.target_sold_trigger_reward,
			TargetSellMode::Trigger => -cfg.target_sold_penalty_notrigger,
		}
	}

	/// After a step: takes the game's trigger and reset flags into the
	/// current ante, and closes the ante if the game's ante changed or
	/// `over` (the episode ended). Returns the antes it closed as triggered
	/// and as reset.
	pub(super) fn after_step(&mut self, g: &mut Game, over: bool) -> Closed {
		if mem::take(&mut g.watch.fired) {
			self.triggered = true;
		}
		if mem::take(&mut g.watch.reset) {
			self.reset = true;
		}
		let held = self.held(g);
		self.held_in_ante |= held;
		let ante = g.run.ante;
		if ante == self.ante && !over {
			return Closed::default();
		}
		self.ante = ante;
		let passive = self.joker.is_some_and(is_passive) && held;
		let closed = Closed {
			triggered: i32::from(mem::take(&mut self.triggered) || passive),
			reset: i32::from(mem::take(&mut self.reset)),
		};
		self.held_antes += i32::from(mem::take(&mut self.held_in_ante) || closed.triggered > 0);
		self.trigger_antes += closed.triggered;
		self.reset_antes += closed.reset;
		closed
	}

	/// After an action changed `g`: notes the target owned, and returns the
	/// slot of a pack of the target's [`spawn_pack`] kind that just opened
	/// and must offer the target (the caller spawns it, or The Soul for a
	/// legendary, there if it is not there yet).
	pub(super) fn after_action(&mut self, g: &Game) -> Option<usize> {
		let j = self.joker?;
		let kind = Kind::Joker(j);
		if !self.taken && g.areas.jokers.iter().any(|c| c.kind == kind) {
			self.taken = true;
			self.pending = false;
			self.force = None;
		}
		if g.flow.state != State::of_pack(spawn_pack(j)) {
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
		// A legendary always takes slot 0, even from a natural Soul.
		let slot = if is_legendary(j) {
			0
		} else {
			g.areas
				.pack_cards
				.iter()
				.position(|c| c.as_card().is_some_and(|c| c.kind == kind))
				.unwrap_or(0)
		};
		self.pending = false;
		self.force = Some(slot);
		Some(slot)
	}

	/// Whether the target is in the joker area now.
	pub(super) fn held(&self, g: &Game) -> bool {
		self.joker
			.is_some_and(|j| g.areas.jokers.iter().any(|c| c.kind == Kind::Joker(j)))
	}

	/// The target's position in [`jokers_by_key`], `None` for none.
	pub(super) fn index(&self) -> Option<usize> {
		let j = self.joker?;
		Some(
			jokers_by_key()
				.iter()
				.position(|&k| k == j)
				.expect("every joker has a key"),
		)
	}
}
