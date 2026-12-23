//! The critic's privileged observation: hidden state the player cannot see,
//! for a value function that is trained with it and never acts on it.
//!
//! [`PRIV_SIZE`] floats: [`PRIV_DRAW`] card rows of the observation's card
//! features ([`CARD_F`] floats each), the next cards of the draw pile in the
//! order they will be drawn (row 0 first), written only while a blind is
//! being played (before that the pile is not shuffled yet) and zero past the
//! pile's end; then [`PRIV_SCALAR_F`] floats: whether a blind is being played
//! and the boss of the next ante (`blind id + 1`, as the observation's boss).

use super::ids::{JokerLive, blind_id};
use super::obs::{CARD_F, PlayingZone, obs_ctx, playing_card_features};
use crate::game::Game;
use crate::pools;
use crate::rng::PseudoRandom;

/// The draw-pile cards of the privileged observation.
pub const PRIV_DRAW: usize = 16;
/// The floats after the draw-pile rows.
pub const PRIV_SCALAR_F: usize = 2;
/// The length of the privileged observation.
pub const PRIV_SIZE: usize = PRIV_DRAW * CARD_F + PRIV_SCALAR_F;

/// Writes `g`'s privileged observation to the first [`PRIV_SIZE`] floats of
/// `out`. `peek` is scratch space for the next boss's roll: it is
/// overwritten with a copy of `g`'s generator, so the game's own streams are
/// left as they are.
///
/// # Panics
///
/// Panics if `out` is shorter than [`PRIV_SIZE`].
pub(super) fn write_privileged(g: &Game, peek: &mut PseudoRandom, out: &mut [f32]) {
	let out = &mut out[..PRIV_SIZE];
	out.fill(0.0);
	let (rows, scalars) = out.split_at_mut(PRIV_DRAW * CARD_F);
	let in_blind = g.round.facing_blind;
	if in_blind {
		let live = JokerLive::new(&g.run, &g.history, &g.areas, &g.round);
		let ox = obs_ctx(&g.areas.jokers, &g.round, live, false);
		// The pile is drawn from its end.
		for (c, f) in g
			.areas
			.deck
			.iter()
			.rev()
			.zip(rows.as_chunks_mut::<CARD_F>().0)
		{
			playing_card_features(c, f, &ox, PlayingZone::Deck);
		}
	}
	scalars[0] = f32::from(in_blind);
	peek.clone_from(&g.rng);
	let mut blinds = g.blind_select;
	let next = pools::roll_boss(
		g.setup.win_ante,
		g.run.ante + 1,
		g.history.bans.bosses,
		&mut blinds,
		peek,
	);
	scalars[1] = f32::from(blind_id(next) + 1);
}
