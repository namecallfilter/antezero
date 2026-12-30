//! `RLBalatro`'s observation (`OBS_SIZE = 8283` floats, `SEL_F = 44` floats,
//! `HS_CTX = 32` ints).

use std::cmp::Ordering;
use std::mem;

use super::hand_eval::{CoreCtx, HS_CTX, MAX_HAND};
use super::ids::{
	CARD_BACK_CENTER_F, JokerLive, N_JOKER_KEYS, N_VOUCHER_KEYS, back_id, blind_id, card_extras,
	center_id, joker_live, tag_id, voucher_alpha,
};
use crate::card::{AnyCard, Card, Kind, PlayingCard, SuitTest};
use crate::data::{
	ALL_BLINDS, ALL_VOUCHERS, Back, BlindKind, Boss, Center, Edition, Enhancement, HandType, Joker,
	Seal, Suit, Voucher,
};
use crate::game::{Areas, Blind, BlindSlot, Game, PackState, Round, Shop, State};
use crate::num;
use crate::obs::unseen_pool;
use crate::round::{BlindScaling, blind_amount};

pub(super) const MAX_JOKERS: usize = 20;
pub(super) const MAX_CONS: usize = 10;
pub(super) const MAX_SHOP: usize = 8;
/// The bit of a hand-context entry that marks a card the selection must
/// include.
pub const HCTX_FORCED: i32 = 1 << 9;

pub(super) const MAX_VOUCH: usize = 4;
pub(super) const MAX_BOOST: usize = 4;
pub(super) const MAX_PACK: usize = 8;
const MAX_DECK: usize = 120;
/// The boss id columns' value for a final boss not seen yet
/// ([`BalConfig::hide_final_boss`](super::BalConfig::hide_final_boss)):
/// past every blind's `blind_id + 1`.
const UNKNOWN_BOSS: f32 = 31.0;
const _: () = assert!(ALL_BLINDS.len() + 1 == 31);
const MAX_TAGS: usize = 12;

const SCALAR_F: usize = 48;
const HAND_LEVEL_F: usize = 5;
pub(super) const CARD_F: usize = 39;
const TAG_F: usize = 2;
const HAND_TARGET_F: usize = 14;
const BOUNTY_F: usize = 19;
const TARGET_F: usize = N_JOKER_KEYS + 3;
/// The round context: the last hand (its score, chips and mult as
/// `ln(1 + x)`, its score over the blind's chips as `ln(1 + score) -
/// ln(chips)`, and its poker hand), the hands played and forbidden, the
/// blinds, the vouchers, then the episode's best hand score so far,
/// `ln(1 + best)`, which only `reward_best_score` writes (0 otherwise).
const ROUND_CTX_F: usize = 46 + N_VOUCHER_KEYS + 1;
/// The length of the selection observation: `RLBalatro`'s preview of the
/// hand cards toggled into the selection.
///
/// This environment takes the cards together with the action, so no card is
/// ever selected and only entry 7 is written: the chips the blind still
/// needs. The other entries are always 0.
pub const SEL_F: usize = 8 + 12 + MAX_HAND;

/// The number of boss blinds (23 regular + 5 showdown).
pub const N_BOSSES: usize = 28;
/// Per-boss cycle-status features:
/// `[live_in_pool, spent_this_cycle, current_boss, locked_by_min_ante]`.
pub const BOSS_SLOT_F: usize = 4;
/// Total floats written by [`BalEnv::write_boss_obs`](super::BalEnv::write_boss_obs):
/// `N_BOSSES * BOSS_SLOT_F` (112).
pub const BOSS_OBS_F: usize = N_BOSSES * BOSS_SLOT_F;

/// The number of live game-rule token slots (7 always-present semantic numeric
/// rules + 6 packed active-rule slots).
pub const N_RULES: usize = 13;
/// Per-rule features: `[present, val0, val1, val2, val3]`.
pub const RULE_SLOT_F: usize = 5;
/// Total floats written by [`BalEnv::write_rule_obs`](super::BalEnv::write_rule_obs):
/// `N_RULES * RULE_SLOT_F` (65).
pub const RULE_OBS_F: usize = N_RULES * RULE_SLOT_F;

/// The number of draw-pile rank slots (ranks 2..Ace).
pub const N_DECK_RANKS: usize = 13;
/// Per-rank draw-pile summary features (24 floats):
/// `[count, count/n, is_empty, suits(4)/n, enhs(8)/n, eds(3)/n, seals(4)/n, debuff/n, chips_sum/n]`.
pub const DECK_RANK_F: usize = 24;
/// Total floats written by [`BalEnv::write_deck_rank_obs`](super::BalEnv::write_deck_rank_obs):
/// `N_DECK_RANKS * DECK_RANK_F` (312).
pub const DECK_RANK_OBS_F: usize = N_DECK_RANKS * DECK_RANK_F;

/// The 28 boss blinds in alphabetical key order (the order of [`blind_id`]).
pub const BOSS_BLINDS: [BlindKind; N_BOSSES] = {
	let mut out = [BlindKind::Arm; N_BOSSES];
	let mut i = 0;
	let mut k = 0;
	while i < ALL_BLINDS.len() {
		if !matches!(ALL_BLINDS[i], BlindKind::Small | BlindKind::Big) {
			out[k] = ALL_BLINDS[i];
			k += 1;
		}
		i += 1;
	}
	assert!(k == N_BOSSES);
	out
};

/// The 28 boss blinds' observation feature ids (`blind_id(b) + 1`), matching
/// the policy's `self.boss` embedding table.
#[must_use]
pub fn boss_ids() -> [usize; N_BOSSES] {
	let mut out = [0usize; N_BOSSES];
	let mut i = 0;
	while i < N_BOSSES {
		out[i] = usize::from(blind_id(BOSS_BLINDS[i]) + 1);
		i += 1;
	}
	out
}

/// The column of a joker's card row that shows whether it is triggerable
/// (joker-trigger filters; always 0 otherwise).
pub(super) const COL_TRIGGERABLE: usize = 20;
/// The column of a joker's card row that shows whether it is in the
/// joker-trigger filter (always 0 otherwise).
pub(super) const COL_IN_FILTER: usize = 21;

/// The observation offset of joker `i`'s card row.
pub(super) const fn joker_row_offset(i: usize) -> usize {
	SCALAR_F + 12 * HAND_LEVEL_F + MAX_HAND * CARD_F + i * CARD_F
}

/// A group of the observation: `rows * columns` floats, row after row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ObsGroup {
	pub name: &'static str,
	pub rows: usize,
	pub columns: usize,
}

/// The groups of the observation in order.
///
/// The layout is `RLBalatro`'s, so that a policy made for it reads this
/// observation, with one column appended. Four groups belong to training
/// curricula of that environment that this one does not have, and are always
/// 0: `stickers` (jokers marked from outside the game), `hand_target` (a
/// poker hand to build for), `bounty` (a kind of card to collect) and
/// `target_rlb` (a joker to use; `RLBalatro` calls it `target`). For the
/// same reason columns 20 (stickered) and 21 (the target joker) of a
/// card row are always 0. Column 8 of a card row (selected) and scalar 25
/// (cards selected) are 0 because no card is ever selected, see [`SEL_F`];
/// scalar 32 (play blocked) is only set between the events of a draw, and
/// scalar 46 (inflation) only in challenge runs, which are not simulated.
///
/// The last group, `target`, is this environment's own: one column, the
/// episode's target joker (the target-joker curriculum) in the encoding of
/// the `center_id` column (column 1) of a joker's card row, its center id + 1,
/// and 0 for an untargeted episode.
pub const OBS_GROUPS: [ObsGroup; 19] = [
	ObsGroup {
		name: "scalars",
		rows: 1,
		columns: SCALAR_F,
	},
	ObsGroup {
		name: "hand_levels",
		rows: 12,
		columns: HAND_LEVEL_F,
	},
	ObsGroup {
		name: "hand",
		rows: MAX_HAND,
		columns: CARD_F,
	},
	ObsGroup {
		name: "jokers",
		rows: MAX_JOKERS,
		columns: CARD_F,
	},
	ObsGroup {
		name: "consumables",
		rows: MAX_CONS,
		columns: CARD_F,
	},
	ObsGroup {
		name: "shop",
		rows: MAX_SHOP,
		columns: CARD_F,
	},
	ObsGroup {
		name: "vouchers",
		rows: MAX_VOUCH,
		columns: CARD_F,
	},
	ObsGroup {
		name: "boosters",
		rows: MAX_BOOST,
		columns: CARD_F,
	},
	ObsGroup {
		name: "pack",
		rows: MAX_PACK,
		columns: CARD_F,
	},
	ObsGroup {
		name: "deck",
		rows: MAX_DECK,
		columns: CARD_F,
	},
	ObsGroup {
		name: "tags",
		rows: MAX_TAGS,
		columns: TAG_F,
	},
	ObsGroup {
		name: "counts",
		rows: 1,
		columns: 10,
	},
	ObsGroup {
		name: "blind_tags",
		rows: 1,
		columns: 3,
	},
	ObsGroup {
		name: "stickers",
		rows: 1,
		columns: N_JOKER_KEYS,
	},
	ObsGroup {
		name: "hand_target",
		rows: 1,
		columns: HAND_TARGET_F,
	},
	ObsGroup {
		name: "bounty",
		rows: 1,
		columns: BOUNTY_F,
	},
	ObsGroup {
		name: "target_rlb",
		rows: 1,
		columns: TARGET_F,
	},
	ObsGroup {
		name: "round_ctx",
		rows: 1,
		columns: ROUND_CTX_F,
	},
	ObsGroup {
		name: "target",
		rows: 1,
		columns: 1,
	},
];

/// The length of the observation: the sum of [`OBS_GROUPS`].
pub const OBS_SIZE: usize = {
	let mut total = 0;
	let mut i = 0;
	while i < OBS_GROUPS.len() {
		total += OBS_GROUPS[i].rows * OBS_GROUPS[i].columns;
		i += 1;
	}
	total
};
const _: () = assert!(OBS_SIZE == 8283);

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum PlayingZone {
	HandOrShop,
	Deck,
	Pack,
}

#[derive(Clone, Copy)]
pub(super) struct ObsCtx {
	hide: bool,
	pareidolia: bool,
	smeared: bool,
	idol: bool,
	mail: bool,
	ancient: bool,
	castle: bool,
	idol_id: u8,
	idol_suit: Suit,
	mail_id: u8,
	ancient_suit: Suit,
	castle_suit: Suit,
	live: JokerLive,
}

/// What the card rows read of the jokers and the run. With `hide`, a
/// face-down joker only counts if it is a Smeared Joker or a Pareidolia that
/// is not debuffed: the game's deck view counts the cards of each suit and
/// the face cards with them whichever side the joker lies on.
pub(super) fn obs_ctx(jokers: &[Card], round: &Round, live: JokerLive, hide: bool) -> ObsCtx {
	let (mut pareidolia, mut smeared, mut idol, mut mail, mut ancient, mut castle) =
		(false, false, false, false, false, false);
	let shown = |c: &&Card| {
		!(hide && c.core.face_down)
			|| c.is_active_joker(Joker::Smeared)
			|| c.is_active_joker(Joker::Pareidolia)
	};
	for c in jokers.iter().filter(shown) {
		match c.kind {
			Kind::Joker(Joker::Pareidolia) => pareidolia = true,
			Kind::Joker(Joker::Smeared) => smeared = true,
			Kind::Joker(Joker::Idol) => idol = true,
			Kind::Joker(Joker::Mail) => mail = true,
			Kind::Joker(Joker::Ancient) => ancient = true,
			Kind::Joker(Joker::Castle) => castle = true,
			_ => {}
		}
	}
	ObsCtx {
		hide,
		pareidolia,
		smeared,
		idol,
		mail,
		ancient,
		castle,
		idol_id: round.idol_card.id.unwrap_or(round.idol_card.rank).id(),
		idol_suit: round.idol_card.suit,
		mail_id: round.mail_rank.id.unwrap_or(round.mail_rank.rank).id(),
		ancient_suit: round.ancient_suit,
		castle_suit: round.castle_suit,
		live,
	}
}

/// `RLBalatro`'s suit number, 1 to 4 in `Suit::ALL` order.
fn suit_id(suit: Suit) -> u8 {
	num::byte(suit.index()) + 1
}

/// The first column of a deck row that [`write_deck`]'s sort key leaves out.
const FIRST_UNKEYED: usize = 7;

/// Space for [`write_deck`] to sort the deck in: every card's row, and the
/// cards' sort keys with the positions of their rows.
#[derive(Debug, Default)]
pub(super) struct DeckRows {
	rows: Vec<[f32; CARD_F]>,
	order: Vec<(u64, usize)>,
}

/// The floats of the observation after the groups written so far.
struct Unwritten<'a>(&'a mut [f32]);

impl<'a> Unwritten<'a> {
	/// The next `n` floats.
	fn take(&mut self, n: usize) -> &'a mut [f32] {
		let (head, rest) = mem::take(&mut self.0).split_at_mut(n);
		self.0 = rest;
		head
	}

	/// The next `n` card rows.
	fn rows(&mut self, n: usize) -> &'a mut [[f32; CARD_F]] {
		self.take(n * CARD_F).as_chunks_mut().0
	}
}

pub(super) fn playing_card_features(
	c: &PlayingCard, f: &mut [f32; CARD_F], x: &ObsCtx, zone: PlayingZone,
) {
	let is_deck = zone == PlayingZone::Deck;
	let pack_area = zone == PlayingZone::Pack;
	if x.hide && c.core.face_down && !is_deck {
		f[0] = 1.0;
		f[1] = CARD_BACK_CENTER_F;
		f[7] = 1.0;
		return;
	}
	let cid = center_id(c.center());
	f[0] = 1.0;
	f[1] = f32::from(cid + 1);
	f[2] = f32::from(c.rank.id());
	f[3] = f32::from(suit_id(c.suit));
	f[4] = f32::from(Edition::id(c.core.edition));
	f[5] = f32::from(Seal::id(c.seal));
	f[6] = f32::from(c.core.debuff && !pack_area);
	f[7] = f32::from(c.core.face_down && !is_deck);
	f[9] = if is_deck { 1.0 } else { num::feat(c.core.cost) };
	f[10] = if is_deck {
		1.0
	} else {
		num::feat(c.core.sell_cost)
	};
	f[14] = num::feat(c.enhancement.mult());
	f[15] = num::feat(c.enhancement.x_mult());
	f[16] = num::feat(c.rank.nominal() + c.enhancement.bonus() + c.perma_bonus);
	if c.enhancement == Enhancement::Glass {
		f[17] = 4.0;
	}
	f[19] = num::feat(f64::from(c.times_played));
	let stone = c.is_stone();
	let ranked = !stone || c.vampired;
	let id = if ranked { c.rank.id() } else { 0 };
	f[24] = f32::from(!c.core.debuff && (matches!(id, 11..=13) || x.pareidolia));
	let mut su = [false; 4];
	for (q, s) in Suit::ALL.into_iter().enumerate() {
		su[q] = c.is_suit(s, SuitTest::Scoring, x.smeared);
		f[25 + q] = f32::from(su[q]);
	}
	f[29] = f32::from(ranked);
	f[30] = f32::from(c.forced.is_locked());
	f[31] = f32::from(matches!(id, 14 | 2 | 3 | 5 | 8));
	f[32] = f32::from((2..=10).contains(&id) && id % 2 == 0);
	f[33] = f32::from(id == 14 || ((3..=9).contains(&id) && id % 2 == 1));
	f[34] = f32::from((2..=5).contains(&id));
	f[35] = f32::from(x.idol && id == x.idol_id && su[x.idol_suit.index()]);
	f[36] = f32::from(x.mail && id == x.mail_id);
	f[37] = f32::from(x.ancient && su[x.ancient_suit.index()]);
	f[38] = f32::from(x.castle && su[x.castle_suit.index()]);
}

fn non_playing_card_features(c: &Card, f: &mut [f32; CARD_F], x: &ObsCtx) {
	if x.hide && c.core.face_down {
		f[0] = 1.0;
		f[1] = CARD_BACK_CENTER_F;
		f[7] = 1.0;
		return;
	}
	let cid = center_id(c.center());
	f[0] = 1.0;
	f[1] = f32::from(cid + 1);
	f[4] = f32::from(Edition::id(c.core.edition));
	f[6] = f32::from(c.core.debuff);
	f[7] = f32::from(c.core.face_down);
	f[9] = num::feat(c.core.cost);
	f[10] = num::feat(c.core.sell_cost);
	f[11] = f32::from(c.ability.eternal());
	f[12] = if c.ability.perishable() {
		num::feat(c.ability.perish_tally() + 1.0)
	} else {
		0.0
	};
	f[13] = f32::from(c.ability.rental);
	f[14] = finite_feat(c.ability.mult);
	f[15] = finite_feat(c.ability.x_mult);
	let (e0, e1) = card_extras(c);
	f[17] = e0;
	f[18] = e1;
	if let Kind::Joker(j) = c.kind {
		match j {
			Joker::Mail => f[2] = f32::from(x.mail_id),
			Joker::Idol => {
				f[2] = f32::from(x.idol_id);
				f[3] = f32::from(suit_id(x.idol_suit));
			}
			Joker::Ancient => f[3] = f32::from(suit_id(x.ancient_suit)),
			Joker::Castle => f[3] = f32::from(suit_id(x.castle_suit)),
			_ => {}
		}
		let (jv, jc) = joker_live(c, &x.live);
		f[22] = jv;
		f[23] = jc;
	}
}

/// The boss id column's value: `blind_id + 1`, or [`UNKNOWN_BOSS`] while it
/// is hidden.
fn boss_feature(g: &Game, hide_boss: bool) -> f32 {
	if hide_boss {
		UNKNOWN_BOSS
	} else {
		f32::from(blind_id(g.blind_select.boss) + 1)
	}
}

fn write_scalars(g: &Game, hide_boss: bool, s: &mut [f32]) {
	const STATES: [State; 10] = [
		State::BlindSelect,
		State::SelectingHand,
		State::RoundEval,
		State::Shop,
		State::TarotPack,
		State::PlanetPack,
		State::SpectralPack,
		State::StandardPack,
		State::BuffoonPack,
		State::GameOver,
	];
	for (i, &st) in STATES.iter().enumerate() {
		s[i] = f32::from(g.flow.state == st);
	}
	s[10] = num::feat(f64::from(g.run.ante));
	s[11] = num::feat(f64::from(g.run.round));
	s[12] = num::feat(g.run.dollars);
	s[13] = num::feat(g.round.hands_left);
	s[14] = num::feat(g.round.discards_left);
	s[15] = finite_feat(g.round.chips);
	s[16] = finite_feat(g.blind.chips);
	s[17] = g.blind.kind.map_or(0.0, |k| f32::from(blind_id(k) + 1));
	s[18] = f32::from(g.blind.is_boss());
	s[19] = f32::from(g.blind.disabled);
	s[20] = num::feat(g.areas.hand.limit.limit);
	s[21] = num::feat(g.areas.limits.jokers.limit);
	s[22] = num::feat(g.areas.limits.consumables.limit);
	s[23] = num::feat(g.shop.reroll_cost);
	s[24] = num::feat(g.run.interest_cap);
	s[25] = 0.0;
	s[26] = g
		.blind_select
		.on_deck
		.map_or(0.0, |b| f32::from(num::byte(b.index()) + 1));
	s[27] = boss_feature(g, hide_boss);
	s[28] = num::feat(num::float(g.areas.deck.len()));
	s[29] = num::feat(num::float(g.areas.playing_card_count()));
	s[30] = g.pack.choices.map_or(0.0, f32::from);
	s[31] = num::feat(g.run.bankrupt_at);
	s[32] = 0.0;
	s[33] = num::feat(g.run.skips);
	s[34] = num::feat(g.round.hands_played);
	s[35] = num::feat(g.round.discards_used);
	s[36] = num::feat(g.run.probabilities);
	s[37] = f32::from(u8::from(g.setup.stake));
	s[38] = f32::from(back_id(g.setup.back) + 1);
	s[39] = num::feat(g.shop.free_rerolls);
	s[40] = num::feat(g.shop.discount_percent);
	s[41] = num::feat(g.run.interest_amount);
	s[42] = f32::from(num::byte(g.round.most_played_hand.index()));
	s[43] = g
		.shop
		.voucher
		.map_or(0.0, |v| f32::from(center_id(Center::Voucher(v)) + 1));
	s[44] = num::feat(g.run.hands_played);
	s[45] = f32::from(g.run.won);
	s[46] = 0.0;
	s[47] = num::feat(g.blind.mult);
}

/// `x` clamped to `[0, f64::MAX]`, NaN as 0.
/// Clamps a raw observation quantity into finite `f32` range (`0.0` for NaN,
/// `±f32::MAX` past `3.4e38`) so values in `e39..=naneinf` stay finite before
/// the policy applies `symlog`. Bit-identical for every value within `f32`.
fn finite_feat(x: f64) -> f32 {
	if x.is_nan() {
		0.0
	} else {
		num::feat(x.clamp(-f64::from(f32::MAX), f64::from(f32::MAX)))
	}
}

fn finite(x: f64) -> f64 {
	if x.is_nan() {
		0.0
	} else {
		x.clamp(0.0, f64::MAX)
	}
}

fn write_round_ctx(g: &Game, hide_boss: bool, p: &mut [f32]) {
	if let Some(lh) = g.history.last_hand_played {
		// A score past f64 is infinite (the game's "naneinf"); it shows as the
		// largest f64, so the log features stay finite (ln(f64::MAX) = 709.8).
		let score = finite(g.run.last_hand_score.floor());
		p[0] = num::feat(score.ln_1p());
		p[1] = num::feat(finite(g.run.last_hand_chips).ln_1p());
		p[2] = num::feat(finite(g.run.last_hand_mult).ln_1p());
		let den = if g.blind.chips > 0.0 {
			g.blind.chips
		} else {
			g.run.last_hand_blind
		};
		// The last hand's score against the blind's chips as a log ratio,
		// ln(1 + score) - ln(chips): 0 near a hand that just reaches the blind,
		// negative below it. A plain ratio overflows f32 in endless games, and an
		// infinite feature breaks the policy's sampling.
		if den > 0.0 {
			p[3] = num::feat((score + 1.0).ln() - finite(den).ln());
		}
		p[4 + lh.index()] = 1.0;
	}
	let eye = g.blind.active(BlindKind::Eye);
	let mouth = g.blind.active(BlindKind::Mouth);
	for h in HandType::ALL {
		let k = h.index();
		p[16 + k] = num::feat(g.hands[h].played_this_round);
		let forbid = (eye && g.blind.eye_hands.contains(h))
			|| (mouth && g.blind.only_hand.is_some_and(|only| only != h));
		p[28 + k] = f32::from(forbid);
	}
	let base = blind_amount(g.run.ante, g.setup.modifiers.scaling);
	let scale = g.setup.starting_params.ante_scaling;
	for (t, slot) in BlindSlot::ALL.into_iter().enumerate() {
		let bk = g.blind_select.kind(slot);
		let bd = bk.def();
		p[40 + t] = if hide_boss && slot == BlindSlot::Boss {
			0.0
		} else {
			num::feat(finite(base * bd.mult * scale).ln_1p())
		};
		p[43 + t] = if g.setup.modifiers.no_blind_reward[slot] {
			0.0
		} else {
			num::feat(f64::from(bd.dollars))
		};
	}
	for v in ALL_VOUCHERS {
		if g.history.used_vouchers.contains(v) {
			p[46 + voucher_alpha(v)] = 1.0;
		}
	}
}

/// What the observation leaves out.
#[derive(Clone, Copy, Debug)]
pub(super) struct Hidden {
	/// A card that lies face down in the hand or among the jokers shows only
	/// that it is there.
	pub(super) face_down: bool,
	/// The ante's boss shows as an unknown one (see
	/// [`BalConfig::hide_final_boss`](super::BalConfig::hide_final_boss)).
	pub(super) boss: bool,
}

/// Writes the observation of `g`, without what `hidden` leaves out, to the
/// first [`OBS_SIZE`] floats of `out`.
/// `best_score` is the episode's best hand score, written as the last float
/// of `round_ctx` with `reward_best_score` and left at 0 without. The
/// `target` group is left at 0 for the caller to write.
pub(super) fn write_obs(
	g: &mut Game, hidden: Hidden, best_score: Option<f64>, deck_rows: &mut DeckRows,
	out: &mut [f32],
) {
	let Hidden {
		face_down: hide_face_down,
		boss: hide_boss,
	} = hidden;
	g.update_derived();
	let obs = &mut out[..OBS_SIZE];
	obs.fill(0.0);
	let mut rest = Unwritten(&mut *obs);
	write_scalars(g, hide_boss, rest.take(SCALAR_F));

	let live = JokerLive::new(&g.run, &g.history, &g.areas, &g.round);
	let ox = obs_ctx(&g.areas.jokers, &g.round, live, hide_face_down);
	let mut ox_open = ox;
	ox_open.hide = false;

	let levels = rest.take(HandType::ALL.len() * HAND_LEVEL_F);
	let levels = levels.as_chunks_mut::<HAND_LEVEL_F>().0;
	for (h, p) in HandType::ALL.into_iter().zip(levels) {
		let hl = &g.hands[h];
		p[0] = num::feat(hl.level);
		p[1] = num::feat(hl.chips);
		p[2] = num::feat(hl.mult);
		p[3] = num::feat(hl.played);
		p[4] = f32::from(hl.visible);
	}

	let mut counts = [0usize; 10];
	write_active_areas(
		&g.areas,
		&g.shop,
		g.pack,
		&ox,
		&ox_open,
		&mut counts,
		&mut rest,
	);
	counts[7] = write_deck(&g.areas, &ox, &ox_open, deck_rows, rest.rows(MAX_DECK));
	write_tail(g, hide_boss, &mut counts, rest);
	if let Some(best) = best_score {
		obs[OBS_SIZE - 2] = num::feat(finite(best).ln_1p());
	}
}

fn write_active_areas(
	areas: &Areas, shop: &Shop, pack: PackState, ox: &ObsCtx, ox_open: &ObsCtx,
	counts: &mut [usize; 10], out: &mut Unwritten<'_>,
) {
	counts[0] = areas.hand.cards.len().min(MAX_HAND);
	for (c, f) in areas.hand.cards.iter().zip(out.rows(MAX_HAND)) {
		playing_card_features(c, f, ox, PlayingZone::HandOrShop);
	}

	counts[1] = areas.jokers.len().min(MAX_JOKERS);
	for (c, f) in areas.jokers.iter().zip(out.rows(MAX_JOKERS)) {
		non_playing_card_features(c, f, ox);
	}

	counts[2] = areas.consumables.len().min(MAX_CONS);
	for (c, f) in areas.consumables.iter().zip(out.rows(MAX_CONS)) {
		non_playing_card_features(c, f, ox_open);
	}

	counts[3] = if shop.open {
		areas.shop_jokers.len().min(MAX_SHOP)
	} else {
		0
	};
	let shop_jokers = areas.shop_jokers.iter().take(counts[3]);
	for (c, f) in shop_jokers.zip(out.rows(MAX_SHOP)) {
		match c {
			AnyCard::Playing(pc) => playing_card_features(pc, f, ox_open, PlayingZone::HandOrShop),
			AnyCard::Card(cc) => non_playing_card_features(cc, f, ox_open),
		}
	}

	counts[4] = if shop.open {
		areas.shop_vouchers.len().min(MAX_VOUCH)
	} else {
		0
	};
	let vouchers = areas.shop_vouchers.iter().take(counts[4]);
	for (c, f) in vouchers.zip(out.rows(MAX_VOUCH)) {
		non_playing_card_features(c, f, ox_open);
	}

	counts[5] = if shop.open {
		areas.shop_boosters.len().min(MAX_BOOST)
	} else {
		0
	};
	let boosters = areas.shop_boosters.iter().take(counts[5]);
	for (c, f) in boosters.zip(out.rows(MAX_BOOST)) {
		non_playing_card_features(c, f, ox_open);
	}

	counts[6] = if pack.open.is_some() {
		areas.pack_cards.len().min(MAX_PACK)
	} else {
		0
	};
	let pack_cards = areas.pack_cards.iter().take(counts[6]);
	for (c, f) in pack_cards.zip(out.rows(MAX_PACK)) {
		match c {
			AnyCard::Playing(pc) => playing_card_features(pc, f, ox_open, PlayingZone::Pack),
			AnyCard::Card(cc) => non_playing_card_features(cc, f, ox_open),
		}
	}
}

/// Writes the deck rows, sorted by rank, suit and center so that they show
/// nothing of the draw order, and returns their number.
///
/// With face-down cards hidden, the rows are the cards the player has not
/// seen placed (the game's "remaining" deck view): the draw pile, the hand
/// cards that lie face down and the cards discarded face down. Cards that
/// sort alike are then ordered by the rest of their row, so that the rows do
/// not depend on which of those cards are where.
fn write_deck(
	areas: &Areas, ox: &ObsCtx, ox_open: &ObsCtx, deck_rows: &mut DeckRows,
	out: &mut [[f32; CARD_F]],
) -> usize {
	let DeckRows { rows, order } = deck_rows;
	rows.clear();
	order.clear();
	let mut push = |c: &PlayingCard| {
		// The row's columns 1 to 6 in the order they are compared in: with
		// them equal, few rows differ further on.
		let key = (u64::from(c.rank.id() + 1) << 56)
			| (u64::from(suit_id(c.suit)) << 48)
			| (u64::from(center_id(c.center()) + 1) << 32)
			| if ox.hide {
				(u64::from(Edition::id(c.core.edition)) << 16)
					| (u64::from(Seal::id(c.seal)) << 8)
					| u64::from(c.core.debuff)
			} else {
				0
			};
		let mut row = [0.0; CARD_F];
		playing_card_features(c, &mut row, ox_open, PlayingZone::Deck);
		order.push((key, rows.len()));
		rows.push(row);
	};
	if ox.hide {
		for c in unseen_pool(areas) {
			push(c);
		}
	} else {
		for c in &areas.deck {
			push(c);
		}
	}
	// (Unstable, with the position as the last key: the order of a stable
	// sort by the others.)
	order.sort_unstable_by(|a, b| {
		let by_key = a.0.cmp(&b.0);
		if by_key.is_ne() || !ox.hide {
			return by_key.then(a.1.cmp(&b.1));
		}
		rows[a.1][FIRST_UNKEYED..]
			.iter()
			.zip(&rows[b.1][FIRST_UNKEYED..])
			.map(|(x, y)| x.total_cmp(y))
			.find(|order| order.is_ne())
			.unwrap_or(Ordering::Equal)
			.then(a.1.cmp(&b.1))
	});
	for (&(_, i), f) in order.iter().zip(out) {
		*f = rows[i];
	}
	order.len().min(MAX_DECK)
}

fn write_tail(g: &Game, hide_boss: bool, counts: &mut [usize; 10], mut out: Unwritten<'_>) {
	counts[8] = g.tags.held.len().min(MAX_TAGS);
	let tags = out.take(MAX_TAGS * TAG_F).as_chunks_mut::<TAG_F>().0;
	for (tg, t) in g.tags.held.iter().zip(tags) {
		t[0] = f32::from(tag_id(tg.kind) + 1);
		t[1] = tg.orbital_hand.map_or(0.0, |h| f32::from(h.order()));
	}

	counts[9] = g.areas.discard.len();
	for (&c, f) in counts.iter().zip(out.take(counts.len())) {
		*f = num::feat(num::float(c));
	}

	let blind_tags = out.take(3);
	blind_tags[0] = g
		.blind_select
		.skip_tags
		.small
		.map_or(0.0, |t| f32::from(tag_id(t) + 1));
	blind_tags[1] = g
		.blind_select
		.skip_tags
		.big
		.map_or(0.0, |t| f32::from(tag_id(t) + 1));
	blind_tags[2] = boss_feature(g, hide_boss);

	out.take(N_JOKER_KEYS + HAND_TARGET_F + BOUNTY_F + TARGET_F);
	write_round_ctx(g, hide_boss, out.take(ROUND_CTX_F));
}

/// Writes the selection observation of the blind and the round to the first
/// [`SEL_F`] floats of `out`.
pub(super) fn write_obs_selection(blind: &Blind, round: &Round, out: &mut [f32]) {
	out[..SEL_F].fill(0.0);
	out[7] = finite_feat((blind.chips - round.chips).max(0.0));
}

/// Writes the 28-boss cycle-status observation to `out` ([`BOSS_OBS_F`] floats:
/// 28 slots x 4 floats `[live_in_pool, spent_this_cycle, current_boss, locked_by_min_ante]`).
///
/// Respects `hide_boss` ([`BalConfig::hide_final_boss`](super::BalConfig::hide_final_boss)):
/// when true, `current_boss` is 0 for all bosses and the hidden boss's current-ante
/// `bosses_used` increment is subtracted so no information about the hidden final boss leaks.
pub(super) fn write_boss_obs(g: &Game, hide_boss: bool, out: &mut [f32]) {
	assert_eq!(out.len(), BOSS_OBS_F, "the boss-history features' width");
	out.fill(0.0);
	let win_ante = g.setup.win_ante;
	let ante = g.run.ante;
	let clamped_ante = ante.max(1);
	let banned = g.history.bans.bosses;
	let is_showdown_ante = ante % win_ante == 0 && ante >= 2;
	let used = &g.blind_select.bosses_used;
	let cur = g.blind_select.boss;
	let eff_used = |b: BlindKind| -> u32 {
		if hide_boss && b == cur {
			used[b].saturating_sub(1)
		} else {
			used[b]
		}
	};
	let mut reg_min_use = u32::MAX;
	let mut show_min_use = u32::MAX;
	for b in BOSS_BLINDS {
		if banned.contains(b) {
			continue;
		}
		match b.boss() {
			Some(Boss::Regular { min_ante }) if min_ante <= clamped_ante => {
				reg_min_use = reg_min_use.min(eff_used(b));
			}
			Some(Boss::Showdown) => {
				show_min_use = show_min_use.min(eff_used(b));
			}
			_ => {}
		}
	}
	if reg_min_use == u32::MAX {
		reg_min_use = 0;
	}
	if show_min_use == u32::MAX {
		show_min_use = 0;
	}
	for (i, b) in BOSS_BLINDS.into_iter().enumerate() {
		let (ante_allows, min_use) = match b.boss() {
			Some(Boss::Regular { min_ante }) => {
				(min_ante <= clamped_ante && !is_showdown_ante, reg_min_use)
			}
			Some(Boss::Showdown) => (is_showdown_ante, show_min_use),
			None => unreachable!("BOSS_BLINDS only holds bosses"),
		};
		let eligible = !banned.contains(b) && ante_allows;
		let u = eff_used(b);
		let live_in_pool = eligible && u <= min_use;
		let spent_this_cycle = u > min_use;
		let current_boss = !hide_boss && cur == b;
		let locked_by_min_ante = !ante_allows;
		let slot = &mut out[i * BOSS_SLOT_F..(i + 1) * BOSS_SLOT_F];
		slot[0] = f32::from(live_in_pool);
		slot[1] = f32::from(spent_this_cycle);
		slot[2] = f32::from(current_boss);
		slot[3] = f32::from(locked_by_min_ante);
	}
}

/// Writes the 13-slot live game-rules observation to `out` ([`RULE_OBS_F`] floats:
/// 13 slots x 5 floats `[present, val0, val1, val2, val3]`).
///
/// Slots `0..7` are always present (`present = 1.0`) and carry semantic numeric
/// rules: `round_budget`, `slots`, `interest_econ`, `round_end_money`,
/// `shop_pricing`, `shop_rates`, `blind_scaling`.
/// Slots `7..13` are packed active-rule slots (`present = 1.0` iff active):
/// `plasma_scoring`, `omen_globe`, `planet_vouchers` (Telescope + Observatory),
/// `illusion`, `boss_reroll` (Director's Cut / Retcon), and `stake_stickers`.
pub(super) fn write_rule_obs(g: &Game, out: &mut [f32]) {
	assert_eq!(out.len(), RULE_OBS_F, "the rule-token features' width");
	out.fill(0.0);
	let mut set = |idx: usize, present: bool, v0: f32, v1: f32, v2: f32, v3: f32| {
		let s = &mut out[idx * RULE_SLOT_F..(idx + 1) * RULE_SLOT_F];
		if present {
			s[0] = 1.0;
			s[1] = v0;
			s[2] = v1;
			s[3] = v2;
			s[4] = v3;
		}
	};
	let mods = &g.setup.modifiers;
	let sp = &g.setup.starting_params;
	let used = &g.history.used_vouchers;
	let scaling = match mods.scaling {
		BlindScaling::Base => 0.0,
		BlindScaling::Faster => 1.0,
		BlindScaling::Fastest => 2.0,
	};

	// 0..7: always-present semantic numeric rules
	set(
		0,
		true,
		num::feat(g.round.base_hands),
		num::feat(g.round.bonus_next_hands),
		num::feat(g.round.base_discards),
		0.0,
	);
	set(
		1,
		true,
		num::feat(g.areas.hand.limit.limit + g.round.temp_handsize.unwrap_or(0.0)),
		num::feat(g.areas.limits.jokers.limit),
		num::feat(g.areas.limits.consumables.limit),
		num::feat(g.shop.joker_max),
	);
	set(
		2,
		true,
		f32::from(!mods.no_interest),
		num::feat(g.run.interest_cap),
		num::feat(g.run.interest_amount),
		0.0,
	);
	set(
		3,
		true,
		num::feat(mods.money_per_hand.unwrap_or(1.0)),
		num::feat(mods.money_per_discard.unwrap_or(0.0)),
		f32::from(!mods.no_blind_reward[BlindSlot::Small]),
		0.0,
	);
	set(
		4,
		true,
		num::feat(g.shop.discount_percent),
		num::feat(g.shop.base_reroll_cost),
		num::feat(g.shop.free_rerolls),
		num::feat(g.shop.edition_rate),
	);
	set(
		5,
		true,
		num::feat(g.shop.tarot_rate),
		num::feat(g.shop.planet_rate),
		num::feat(g.shop.spectral_rate),
		num::feat(g.shop.playing_card_rate),
	);
	set(6, true, num::feat(sp.ante_scaling), scaling, 0.0, 0.0);

	// 7..13: packed active-rule slots
	set(7, g.setup.back == Back::Plasma, 1.0, 0.0, 0.0, 0.0);
	set(8, used.contains(Voucher::OmenGlobe), 1.0, 0.0, 0.0, 0.0);
	let has_tele = used.contains(Voucher::Telescope);
	let has_obs = used.contains(Voucher::Observatory);
	set(
		9,
		has_tele || has_obs,
		f32::from(has_tele),
		f32::from(has_obs),
		0.0,
		0.0,
	);
	set(10, used.contains(Voucher::Illusion), 1.0, 0.0, 0.0, 0.0);
	let has_retcon = used.contains(Voucher::Retcon);
	let has_dcut = used.contains(Voucher::DirectorsCut);
	let can_reroll = has_retcon || (has_dcut && !g.blind_select.boss_rerolled);
	set(
		11,
		has_dcut || has_retcon,
		f32::from(has_retcon),
		f32::from(can_reroll),
		0.0,
		0.0,
	);
	let any_sticker = mods.enable_eternals_in_shop
		|| mods.enable_perishables_in_shop
		|| mods.enable_rentals_in_shop;
	set(
		12,
		any_sticker,
		f32::from(mods.enable_eternals_in_shop),
		f32::from(mods.enable_perishables_in_shop),
		f32::from(mods.enable_rentals_in_shop),
		0.0,
	);
}

/// Writes the hand context `core` to the first [`HS_CTX`] ints of `out`, all
/// 0 if no hand is being selected.
pub(super) fn write_hand_ctx(core: Option<&CoreCtx>, out: &mut [i32]) {
	out[..HS_CTX].fill(0);
	let Some(core) = core else {
		return;
	};
	for (i, slot) in out.iter_mut().enumerate().take(core.nh) {
		let rank = if core.rank[i] >= 0 {
			i32::from(core.rank[i]) + 2
		} else {
			0
		};
		let stone = i32::from(core.rank[i] < 0);
		let forced = if (core.forced >> i) & 1 != 0 {
			HCTX_FORCED
		} else {
			0
		};
		*slot = rank | (i32::from(core.suit[i]) << 4) | (stone << 8) | forced | (1 << 10);
	}
	out[24] = num::id(core.nh);
	out[25] = i32::from(core.jokers.four_fingers) | (i32::from(core.jokers.shortcut) << 1);
	out[28] = num::id(core.lo);
	out[29] = num::id(core.hi);
}

/// Writes the pre-aggregated 13-rank draw-pile summary to `out` ([`DECK_RANK_OBS_F`] floats:
/// `13` ranks `2..Ace` x `24` features `[count, count/n, is_empty, suits(4)/n, enhs(8)/n,
/// eds(3)/n, seals(4)/n, debuff/n, chips_sum/n]`). Matches `DeckRankEncoder`'s draw-pile source
/// (`unseen_pool` when `hide`, else `areas.deck`) without emitting 120 raw card embeddings on GPU.
pub(super) fn write_deck_rank_obs(g: &Game, hide: bool, out: &mut [f32]) {
	assert_eq!(out.len(), DECK_RANK_OBS_F, "the deck-rank features' width");
	out.fill(0.0);
	let mut deck_len = 0u32;
	let mut acc = |c: &PlayingCard| {
		deck_len += 1;
		let ranked = !c.is_stone() || c.vampired;
		let rid = c.rank.id();
		if !ranked || !(2..=14).contains(&rid) {
			return;
		}
		let r = usize::from(rid - 2);
		let row = &mut out[r * DECK_RANK_F..(r + 1) * DECK_RANK_F];
		row[0] += 1.0;
		let s = suit_id(c.suit);
		if (1..=4).contains(&s) {
			row[3 + usize::from(s - 1)] += 1.0;
		}
		let enh = c.enhancement as usize;
		if (1..=8).contains(&enh) {
			row[7 + (enh - 1)] += 1.0;
		}
		let ed = Edition::id(c.core.edition);
		if (1..=3).contains(&ed) {
			row[15 + usize::from(ed - 1)] += 1.0;
		}
		let seal = Seal::id(c.seal);
		if (1..=4).contains(&seal) {
			row[18 + usize::from(seal - 1)] += 1.0;
		}
		if c.core.debuff {
			row[22] += 1.0;
		}
		row[23] += num::feat(c.rank.nominal() + c.enhancement.bonus() + c.perma_bonus);
	};
	if hide {
		for c in unseen_pool(&g.areas) {
			acc(c);
		}
	} else {
		for c in &g.areas.deck {
			acc(c);
		}
	}
	let inv_n = 1.0 / f32::from(deck_len.max(1) as u16);
	for r in 0..N_DECK_RANKS {
		let row = &mut out[r * DECK_RANK_F..(r + 1) * DECK_RANK_F];
		let cnt = row[0];
		row[1] = cnt * inv_n;
		row[2] = if cnt == 0.0 { 1.0 } else { 0.0 };
		for v in &mut row[3..DECK_RANK_F] {
			*v *= inv_n;
		}
	}
}
