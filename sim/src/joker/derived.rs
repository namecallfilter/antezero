//! The joker values `Card:update` refreshes every frame: the deck tallies,
//! Throwback, Stencil, Swashbuckler, and Temperance's money.

use crate::card::{AnyCard, Card, CardLike, Kind};
use crate::data::{Enhancement, Joker, Rank, Tarot};
use crate::game::Areas;
use crate::num;

/// Inputs to `Card:update`'s per-frame joker values.
#[derive(Default)]
struct Derived {
	steel: f64,
	stone: f64,
	driver: f64,
	nine: f64,
	n_jokers: f64,
	stencils: f64,
	limit: f64,
	skips: f64,
}

impl Derived {
	/// Every derived value except Swashbuckler's, which needs the other
	/// jokers' sell values.
	fn apply(&self, c: &mut Card) {
		match c.kind {
			Kind::Joker(Joker::Throwback) => c.ability.x_mult = 1.0 + self.skips * 0.25,
			Kind::Joker(Joker::DriversLicense) => c.ability.driver_tally = self.driver,
			Kind::Joker(Joker::SteelJoker) => c.ability.steel_tally = self.steel,
			Kind::Joker(Joker::Cloud9) => c.ability.nine_tally = self.nine,
			Kind::Joker(Joker::Stone) => c.ability.stone_tally = self.stone,
			Kind::Joker(Joker::Stencil) => {
				c.ability.x_mult = (self.limit - self.n_jokers) + self.stencils;
			}
			_ => {}
		}
	}
}

/// See [`Game::update_derived`](crate::game::Game::update_derived).
pub(crate) fn update_derived(areas: &mut Areas, skips: f64) {
	let mut d = Derived::default();
	for c in areas.playing_cards() {
		match c.enhancement {
			Enhancement::Steel => d.steel += 1.0,
			Enhancement::Stone => d.stone += 1.0,
			_ => {}
		}
		if c.enhancement != Enhancement::Base {
			d.driver += 1.0;
		}
		if c.has_rank(Rank::Nine) {
			d.nine += 1.0;
		}
	}
	d.n_jokers = num::float(areas.jokers.len());
	d.stencils = num::float(
		areas
			.jokers
			.iter()
			.filter(|c| c.is_joker(Joker::Stencil))
			.count(),
	);
	d.limit = areas.limits.jokers.limit;
	d.skips = skips;
	let sell_total = areas.joker_sell_total();
	for c in &mut areas.jokers {
		if c.is_joker(Joker::Swashbuckler) {
			// Swashbuckler's mult is the other jokers' sell value. Sell values
			// are whole numbers, so the difference is exactly their sum.
			c.ability.mult = sell_total - c.core.sell_cost;
		} else {
			d.apply(c);
		}
	}
	let offered = areas
		.shop_jokers
		.iter_mut()
		.chain(areas.pack_cards.iter_mut())
		.filter_map(AnyCard::as_card_mut);
	for c in offered {
		if c.is_joker(Joker::Swashbuckler) {
			c.ability.mult = sell_total;
		} else {
			d.apply(c);
		}
	}
	let offered = areas
		.shop_jokers
		.iter_mut()
		.chain(areas.pack_cards.iter_mut())
		.filter_map(AnyCard::as_card_mut);
	for c in areas.consumables.iter_mut().chain(offered) {
		if c.kind == Kind::Tarot(Tarot::Temperance) {
			c.ability.money = sell_total.min(50.0);
		}
	}
}
