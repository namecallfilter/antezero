//! Determinization: resampling what a player cannot know (used by search,
//! candidate scoring and snapshot restarts).

use super::setup::{History, Run};
use crate::areas::redeal_unseen;
use crate::card::{Card, PlayingCard, canon_key};
use crate::game::Areas;
use crate::pools;
use crate::pools::VoucherRoll;
use crate::rng::{Key, PseudoRandom, shuffle};
use crate::shop::Shop;

/// See [`Game::resample_hidden`](crate::Game::resample_hidden).
pub(crate) fn resample(
	areas: &mut Areas, run: &Run, history: &History, shop: &mut Shop, rng: &mut PseudoRandom,
	seed: &str,
) {
	rng.reseed(seed);
	let order = |c: &PlayingCard| (canon_key(c), c.core.id);
	redeal_unseen(areas, order, |pool| {
		shuffle(pool, rng.seed_for(&Key::new_with("resample_hand")));
	});
	areas.deck.sort_by_key(order);
	let s = rng.seed_for(&Key::new_with("resample"));
	shuffle(&mut areas.deck, s);
	permute_face_down_jokers(&mut areas.jokers, |down| {
		shuffle(down, rng.seed_for(&Key::new_with("resample_jokers")));
	});
	if !shop.voucher_seen && shop.voucher.is_some() && !shop.open {
		shop.voucher = Some(pools::roll_voucher(
			areas,
			run,
			history,
			rng,
			VoucherRoll::Ante,
		));
	}
}

/// Shuffles the face-down jokers among their slots (in id order first).
pub(crate) fn permute_face_down_jokers(
	jokers: &mut [Card], shuffle_down: impl FnOnce(&mut [Card]),
) {
	let n_down = jokers.iter().filter(|c| c.core.face_down).count();
	if n_down < 2 {
		return;
	}
	let mut down: Vec<Card> = jokers
		.iter()
		.filter(|c| c.core.face_down)
		.copied()
		.collect();
	down.sort_by_key(|c| c.core.id);
	shuffle_down(&mut down);
	// A face-down slot's sell legality is observable even when its Joker
	// identity is not. Shuffle within the two sellability classes, preserving
	// the uniform conditional distribution and the old random stream.
	let mut eternal = down.iter().filter(|c| c.ability.eternal()).copied();
	let mut sellable = down.iter().filter(|c| !c.ability.eternal()).copied();
	for slot in jokers.iter_mut().filter(|c| c.core.face_down) {
		*slot = if slot.ability.eternal() {
			eternal.next()
		} else {
			sellable.next()
		}
		.expect("each face-down slot retains its sellability class");
	}
}
