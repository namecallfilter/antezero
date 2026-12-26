//! `RLBalatro`'s observation (`OBS_SIZE = 8282` floats, `SEL_F = 44` floats,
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
	ALL_VOUCHERS, BlindKind, Center, Edition, Enhancement, HandType, Joker, Seal, Suit,
};
use crate::game::{Areas, Blind, BlindSlot, Game, PackState, Round, Shop, State};
use crate::num;
use crate::obs::unseen_pool;
use crate::round::blind_amount;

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
const MAX_TAGS: usize = 12;

const SCALAR_F: usize = 48;
const HAND_LEVEL_F: usize = 5;
const CARD_F: usize = 39;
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
/// observation. Four groups belong to training curricula of that environment
/// that this one does not have, and are always 0: `stickers` (jokers marked
/// from outside the game), `hand_target` (a poker hand to build for),
/// `bounty` (a kind of card to collect) and `target` (a joker to use). For
/// the same reason columns 20 (stickered) and 21 (the target joker) of a
/// card row are always 0. Column 8 of a card row (selected) and scalar 25
/// (cards selected) are 0 because no card is ever selected, see [`SEL_F`];
/// scalar 32 (play blocked) is only set between the events of a draw, and
/// scalar 46 (inflation) only in challenge runs, which are not simulated.
pub const OBS_GROUPS: [ObsGroup; 18] = [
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
		name: "target",
		rows: 1,
		columns: TARGET_F,
	},
	ObsGroup {
		name: "round_ctx",
		rows: 1,
		columns: ROUND_CTX_F,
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
const _: () = assert!(OBS_SIZE == 8282);

#[derive(Clone, Copy, PartialEq, Eq)]
enum PlayingZone {
	HandOrShop,
	Deck,
	Pack,
}

#[derive(Clone, Copy)]
struct ObsCtx {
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
fn obs_ctx(jokers: &[Card], round: &Round, live: JokerLive, hide: bool) -> ObsCtx {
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

/// Exact observable features and sort key inputs for one deck row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DeckInput {
	rank: u8,
	suit: Suit,
	enhancement: Enhancement,
	edition: Option<Edition>,
	seal: Option<Seal>,
	debuff: bool,
	vampired: bool,
	locked: bool,
	perma_bonus: u64,
	times_played: u32,
}

impl From<&PlayingCard> for DeckInput {
	fn from(c: &PlayingCard) -> Self {
		Self {
			rank: c.rank.id(),
			suit: c.suit,
			enhancement: c.enhancement,
			edition: c.core.edition,
			seal: c.seal,
			debuff: c.core.debuff,
			vampired: c.vampired,
			locked: c.forced.is_locked(),
			perma_bonus: c.perma_bonus.to_bits(),
			times_played: c.times_played,
		}
	}
}

/// All context used by `playing_card_features` for Deck rows and their order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DeckContext {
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
}

impl DeckContext {
	fn new(hide: bool, x: &ObsCtx) -> Self {
		Self {
			hide,
			pareidolia: x.pareidolia,
			smeared: x.smeared,
			idol: x.idol,
			mail: x.mail,
			ancient: x.ancient,
			castle: x.castle,
			idol_id: x.idol_id,
			idol_suit: x.idol_suit,
			mail_id: x.mail_id,
			ancient_suit: x.ancient_suit,
			castle_suit: x.castle_suit,
		}
	}
}

/// Space for [`write_deck`] to sort the deck in: every card's row, and the
/// cards' sort keys with the positions of their rows.
#[derive(Debug, Default)]
pub(super) struct DeckRows {
	rows: Vec<[f32; CARD_F]>,
	order: Vec<(u32, usize)>,
	inputs: Vec<DeckInput>,
	current: Vec<DeckInput>,
	ctx: Option<DeckContext>,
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

fn playing_card_features(c: &PlayingCard, f: &mut [f32; CARD_F], x: &ObsCtx, zone: PlayingZone) {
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
	f[14] = num::feat(c.ability.mult);
	f[15] = num::feat(c.ability.x_mult);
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

fn write_scalars(g: &Game, s: &mut [f32]) {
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
	s[15] = num::feat(g.round.chips);
	s[16] = num::feat(g.blind.chips);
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
	s[27] = f32::from(blind_id(g.blind_select.boss) + 1);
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
fn finite(x: f64) -> f64 {
	if x.is_nan() {
		0.0
	} else {
		x.clamp(0.0, f64::MAX)
	}
}

fn write_round_ctx(g: &Game, p: &mut [f32]) {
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
		p[40 + t] = num::feat((base * bd.mult * scale).max(0.0).ln_1p());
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

/// Writes the observation of `g` to the first [`OBS_SIZE`] floats of `out`.
/// With `hide_face_down`, a card that lies face down in the hand or among the
/// jokers shows only that it is there.
/// `best_score` is the episode's best hand score, written as the last float
/// with `reward_best_score` and left at 0 without.
pub(super) fn write_obs(
	g: &mut Game, hide_face_down: bool, best_score: Option<f64>, deck_rows: &mut DeckRows,
	out: &mut [f32],
) {
	g.update_derived();
	let obs = &mut out[..OBS_SIZE];
	obs.fill(0.0);
	let mut rest = Unwritten(&mut *obs);
	write_scalars(g, rest.take(SCALAR_F));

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
	write_tail(g, &mut counts, rest);
	if let Some(best) = best_score {
		obs[OBS_SIZE - 1] = num::feat(best.max(0.0).ln_1p());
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
	let ctx = DeckContext::new(ox.hide, ox_open);
	deck_rows.current.clear();
	if ox.hide {
		deck_rows
			.current
			.extend(unseen_pool(areas).map(DeckInput::from));
	} else {
		deck_rows
			.current
			.extend(areas.deck.iter().map(DeckInput::from));
	}
	if deck_rows.ctx == Some(ctx) && deck_rows.current == deck_rows.inputs {
		for (&(_, i), f) in deck_rows.order.iter().zip(out) {
			*f = deck_rows.rows[i];
		}
		return deck_rows.order.len().min(MAX_DECK);
	}
	mem::swap(&mut deck_rows.inputs, &mut deck_rows.current);
	deck_rows.ctx = Some(ctx);
	let DeckRows { rows, order, .. } = deck_rows;
	rows.clear();
	order.clear();
	let mut push = |c: &PlayingCard| {
		let key = (u32::from(c.rank.id() + 1) << 24)
			| (u32::from(suit_id(c.suit)) << 16)
			| u32::from(center_id(c.center()) + 1);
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
	order.sort_by(|a, b| {
		let by_key = a.0.cmp(&b.0);
		if by_key.is_ne() || !ox.hide {
			return by_key;
		}
		rows[a.1]
			.iter()
			.zip(&rows[b.1])
			.map(|(x, y)| x.total_cmp(y))
			.find(|order| order.is_ne())
			.unwrap_or(Ordering::Equal)
	});
	for (&(_, i), f) in order.iter().zip(out) {
		*f = rows[i];
	}
	order.len().min(MAX_DECK)
}

fn write_tail(g: &Game, counts: &mut [usize; 10], mut out: Unwritten<'_>) {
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
	blind_tags[2] = f32::from(blind_id(g.blind_select.boss) + 1);

	out.take(N_JOKER_KEYS + HAND_TARGET_F + BOUNTY_F + TARGET_F);
	write_round_ctx(g, out.take(ROUND_CTX_F));
}

/// Writes the selection observation of the blind and the round to the first
/// [`SEL_F`] floats of `out`.
pub(super) fn write_obs_selection(blind: &Blind, round: &Round, out: &mut [f32]) {
	out[..SEL_F].fill(0.0);
	out[7] = num::feat((blind.chips - round.chips).max(0.0));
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

#[cfg(test)]
mod cache_tests {
	use super::*;
	use crate::card::Forced;
	use crate::data::{Back, Rank};
	use crate::inject::Inject;
	use crate::{Action, Stake};

	fn assert_same(game: &mut Game, hide: bool, cache: &mut DeckRows) {
		let mut cached = vec![0.0; OBS_SIZE];
		let mut fresh = vec![0.0; OBS_SIZE];
		write_obs(game, hide, None, cache, &mut cached);
		write_obs(game, hide, None, &mut DeckRows::default(), &mut fresh);
		assert!(
			cached
				.iter()
				.zip(fresh)
				.all(|(a, b)| a.to_bits() == b.to_bits())
		);
	}

	#[test]
	fn deck_rows_cache_invalidates_for_card_and_context_changes() {
		let mut game = Game::new_run("CACHE", Back::Red, Stake::White);
		game.step(Action::SelectBlind).expect("first blind");
		let mut cache = DeckRows::default();
		for hide in [true, false, true] {
			assert_same(&mut game, hide, &mut cache);
			assert_same(&mut game, hide, &mut cache);
		}
		// Mutate each card feature read by the cache key, one at a time.
		game.areas.deck[0].rank = Rank::King;
		assert_same(&mut game, true, &mut cache);
		game.areas.deck[0].suit = Suit::Clubs;
		assert_same(&mut game, true, &mut cache);
		game.areas.deck[0].enhancement = Enhancement::Stone;
		assert_same(&mut game, true, &mut cache);
		game.areas.deck[0].core.edition = Some(Edition::Foil);
		assert_same(&mut game, true, &mut cache);
		game.areas.deck[0].seal = Some(Seal::Red);
		assert_same(&mut game, true, &mut cache);
		game.areas.deck[0].core.debuff = true;
		assert_same(&mut game, true, &mut cache);
		game.areas.deck[0].vampired = true;
		assert_same(&mut game, true, &mut cache);
		game.areas.deck[0].forced = Forced::Locked { place: 0 };
		assert_same(&mut game, true, &mut cache);
		game.areas.deck[0].perma_bonus += 7.0;
		assert_same(&mut game, true, &mut cache);
		game.areas.deck[0].times_played += 1;
		assert_same(&mut game, true, &mut cache);
		for joker in [
			Joker::Smeared,
			Joker::Pareidolia,
			Joker::Idol,
			Joker::Mail,
			Joker::Ancient,
			Joker::Castle,
		] {
			game.inject(Inject::joker(joker));
			assert_same(&mut game, true, &mut cache);
		}
		// A hidden hand card enters the unseen pool; an unseen discard remains there.
		game.areas.hand.cards[0].core.face_down = true;
		assert_same(&mut game, true, &mut cache);
		let card = game.areas.hand.cards.remove(0);
		game.areas.discard.push(card);
		assert_same(&mut game, true, &mut cache);
		assert_same(&mut game, false, &mut cache);
		game.areas.deck.reverse();
		assert_same(&mut game, false, &mut cache);
		game.areas.deck.clear();
		assert_same(&mut game, false, &mut cache);
	}
}
