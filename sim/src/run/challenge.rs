//! Challenge runs (`challenges.lua`) and what `Game:start_run` does with a
//! challenge's rules and restrictions (`game.lua` 2063-2149).

use std::error::Error;
use std::fmt;
use std::str::FromStr;

use crate::data::{
	Back, BlindKind, BlindSet, Booster, Center, CenterSet, Spectral, TagKind, TagSet, Tarot,
	Voucher,
};

/// A challenge the simulator plays.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Challenge {
	/// "Jokerless" (`c_jokerless_1`, `challenges.lua` 691-737): no joker
	/// slots, no jokers in the shop, the Challenge Deck, and the cards, tags
	/// and showdown bosses that would give or need jokers banned.
	Jokerless,
}

impl Challenge {
	/// Every challenge the simulator plays.
	pub const ALL: [Challenge; 1] = [Challenge::Jokerless];

	/// The challenge's id in `challenges.lua` (`G.GAME.challenge`).
	#[must_use]
	pub fn key(self) -> &'static str {
		match self {
			Challenge::Jokerless => "c_jokerless_1",
		}
	}

	/// The challenge with the id `key`.
	#[must_use]
	pub fn from_key(key: &str) -> Option<Challenge> {
		Challenge::ALL.into_iter().find(|c| c.key() == key)
	}

	/// The deck the challenge is played on (`deck.type`), which replaces the
	/// selected one.
	#[must_use]
	pub fn back(self) -> Back {
		match self {
			Challenge::Jokerless => Back::Challenge,
		}
	}

	/// The joker slots the challenge's `rules.modifiers` set.
	pub(crate) fn joker_slots(self) -> f64 {
		match self {
			Challenge::Jokerless => 0.0,
		}
	}

	/// Whether `rules.custom` holds `no_shop_jokers` (`G.GAME.joker_rate =
	/// 0`).
	pub(crate) fn no_shop_jokers(self) -> bool {
		match self {
			Challenge::Jokerless => true,
		}
	}

	/// The challenge's `restrictions`, as `G.GAME.banned_keys`.
	#[must_use]
	pub fn bans(self) -> Bans {
		let mut bans = Bans::default();
		match self {
			Challenge::Jokerless => {
				for c in [
					Center::Tarot(Tarot::Judgement),
					Center::Spectral(Spectral::Wraith),
					Center::Spectral(Spectral::Soul),
					Center::Voucher(Voucher::Antimatter),
					Center::Booster(Booster::BuffoonNormal1),
					Center::Booster(Booster::BuffoonNormal2),
					Center::Booster(Booster::BuffoonJumbo1),
					Center::Booster(Booster::BuffoonMega1),
				] {
					bans.cards.insert(c);
				}
				for t in [
					TagKind::Rare,
					TagKind::Uncommon,
					TagKind::Holo,
					TagKind::Polychrome,
					TagKind::Negative,
					TagKind::Foil,
					TagKind::Buffoon,
					TagKind::TopUp,
				] {
					bans.tags.insert(t);
				}
				for b in [
					BlindKind::FinalAcorn,
					BlindKind::FinalHeart,
					BlindKind::FinalLeaf,
				] {
					bans.bosses.insert(b);
				}
			}
		}
		bans
	}
}

impl fmt::Display for Challenge {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		f.write_str(self.key())
	}
}

/// A name that is no challenge the simulator plays.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnknownChallenge(pub String);

impl fmt::Display for UnknownChallenge {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		write!(
			f,
			"unknown challenge {:?} (known: jokerless / c_jokerless_1)",
			self.0
		)
	}
}

impl Error for UnknownChallenge {}

impl FromStr for Challenge {
	type Err = UnknownChallenge;

	/// The challenge with the id `s` (`c_jokerless_1`) or its short name
	/// (`jokerless`).
	fn from_str(s: &str) -> Result<Challenge, UnknownChallenge> {
		match s {
			"jokerless" => Ok(Challenge::Jokerless),
			_ => Challenge::from_key(s).ok_or_else(|| UnknownChallenge(s.to_owned())),
		}
	}
}

/// What a challenge keeps out of the run (`G.GAME.banned_keys`), by key
/// space. `get_current_pool` marks a banned card or tag unavailable (it
/// keeps its slot, so drawing it resamples), `get_pack` and `get_new_boss`
/// leave banned boosters and bosses out, and `create_card` skips the soul
/// roll while The Soul is banned.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Bans {
	/// Consumables, vouchers and boosters (`banned_cards`).
	pub cards: CenterSet,
	/// Skip tags (`banned_tags`).
	pub tags: TagSet,
	/// Boss blinds (`banned_other` of type `blind`).
	pub bosses: BlindSet,
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::data::{ALL_BLINDS, ALL_TAGS};

	/// The ids of `challenges.lua` 691-737, in the file's order.
	const JOKERLESS_CARDS: [&str; 8] = [
		"c_judgement",
		"c_wraith",
		"c_soul",
		"v_antimatter",
		"p_buffoon_normal_1",
		"p_buffoon_normal_2",
		"p_buffoon_jumbo_1",
		"p_buffoon_mega_1",
	];
	const JOKERLESS_TAGS: [&str; 8] = [
		"tag_rare",
		"tag_uncommon",
		"tag_holo",
		"tag_polychrome",
		"tag_negative",
		"tag_foil",
		"tag_buffoon",
		"tag_top_up",
	];
	const JOKERLESS_BOSSES: [&str; 3] = ["bl_final_acorn", "bl_final_heart", "bl_final_leaf"];

	#[test]
	fn the_jokerless_bans_are_the_ids_of_challenges_lua() {
		let bans = Challenge::Jokerless.bans();
		let mut cards: Vec<&str> = Center::all_cards()
			.filter(|&c| bans.cards.contains(c))
			.map(Center::key)
			.collect();
		cards.sort_unstable();
		let mut want = JOKERLESS_CARDS;
		want.sort_unstable();
		assert_eq!(cards, want);
		let mut tags: Vec<&str> = ALL_TAGS
			.into_iter()
			.filter(|&t| bans.tags.contains(t))
			.map(TagKind::key)
			.collect();
		tags.sort_unstable();
		let mut want = JOKERLESS_TAGS;
		want.sort_unstable();
		assert_eq!(tags, want);
		let mut bosses: Vec<&str> = ALL_BLINDS
			.into_iter()
			.filter(|&b| bans.bosses.contains(b))
			.map(BlindKind::key)
			.collect();
		bosses.sort_unstable();
		assert_eq!(bosses, JOKERLESS_BOSSES);
	}

	#[test]
	fn challenges_parse_by_id_and_short_name() {
		assert_eq!("jokerless".parse(), Ok(Challenge::Jokerless));
		assert_eq!("c_jokerless_1".parse(), Ok(Challenge::Jokerless));
		assert!("none".parse::<Challenge>().is_err());
		assert_eq!(Challenge::Jokerless.back().key(), "b_challenge");
	}
}
