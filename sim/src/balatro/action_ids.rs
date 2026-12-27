//! The ids of the actions and of the selection verbs, and the game actions they stand for.

use super::hand_eval::{HS_ANY, N_HANDS};
use super::obs::{MAX_BOOST, MAX_CONS, MAX_JOKERS, MAX_PACK, MAX_SHOP, MAX_VOUCH};
use crate::actions::Action;
use crate::card::{AnyCard, Card, CardLike, CardMask};
use crate::game::Areas;
use crate::num;

/// The number of actions: the length of the mask that
/// [`BalEnv::write_all_obs`](super::BalEnv::write_all_obs) writes.
pub const N_ACTIONS: usize = 152;
/// The number of selection verbs, the actions that take cards (see
/// [`sel_verb_index`]).
pub const N_SEL_VERBS: usize = 32;
/// The ints in a verb's row of the selection specs: the fewest and the most
/// cards to pick, and the cards that can be picked first as a bit set.
pub const SPEC_WIDTH: usize = 3;
/// The most cards an action takes.
pub const MAX_PICKS: usize = 5;

/// Play the picked hand cards, whatever hand they make.
pub const ACT_PLAY: usize = 0;
/// Discard the picked hand cards.
pub const ACT_DISCARD: usize = 1;
/// Play the blind on offer.
pub const ACT_SELECT_BLIND: usize = 2;
/// Skip the blind on offer for its tag.
pub const ACT_SKIP_BLIND: usize = 3;
/// Reroll the boss blind.
pub const ACT_REROLL_BOSS: usize = 4;
/// Leave the round evaluation with its payout. The environment takes this
/// action itself, so it is never left to the caller.
pub const ACT_CASH_OUT: usize = 5;
/// Leave the shop.
pub const ACT_END_SHOP: usize = 6;
/// Reroll the shop.
pub const ACT_REROLL: usize = 7;
/// `ACT_BUY + i` buys shop card `i`.
pub const ACT_BUY: usize = 8;
/// `ACT_BUY_USE + i` buys shop card `i`, a consumable, and uses it at once.
pub const ACT_BUY_USE: usize = ACT_BUY + MAX_SHOP;
/// `ACT_REDEEM + i` redeems shop voucher `i`.
pub const ACT_REDEEM: usize = ACT_BUY_USE + MAX_SHOP;
/// `ACT_OPEN + i` opens shop booster pack `i`.
pub const ACT_OPEN: usize = ACT_REDEEM + MAX_VOUCH;
/// `ACT_PICK + i` takes card `i` of the open pack; a card that acts on hand
/// cards takes the picked ones.
pub const ACT_PICK: usize = ACT_OPEN + MAX_BOOST;
/// Skip the rest of the open pack.
pub const ACT_SKIP_PACK: usize = ACT_PICK + MAX_PACK;
/// `ACT_SELL_JOKER + i` sells joker `i`.
pub const ACT_SELL_JOKER: usize = ACT_SKIP_PACK + 1;
/// `ACT_SELL_CONS + i` sells consumable `i`.
pub const ACT_SELL_CONS: usize = ACT_SELL_JOKER + MAX_JOKERS;
/// `ACT_USE_CONS + i` uses consumable `i`; one that acts on hand cards takes
/// the picked ones.
pub const ACT_USE_CONS: usize = ACT_SELL_CONS + MAX_CONS;
/// 19 ids that are never legal. In `RLBalatro` they swap joker `i` with its
/// right neighbour, but only in its mode with one action per card toggle;
/// its lean-actions mode, the one implemented here, orders jokers with
/// [`ACT_REORDER_JOKERS`]. The ids stay so that the later ones keep their
/// numbers, which trained checkpoints depend on.
pub const ACT_JOKER_RIGHT: usize = ACT_USE_CONS + MAX_CONS;
/// `ACT_TRIGGER_JOKER + i` adds held joker `i` to the joker-trigger filter
/// (see the `joker_filter` module): the next other action must trigger it.
/// Legal only with [`BalConfig::joker_filters`](super::BalConfig::joker_filters),
/// and then only where some legal action triggers it together with the
/// jokers already in the filter. `RLBalatro` names these 20 ids for moving
/// joker `i` to the front, which no mode of it here takes.
pub const ACT_TRIGGER_JOKER: usize = ACT_JOKER_RIGHT + MAX_JOKERS - 1;
/// 20 ids that are never legal, here as in `RLBalatro`, which names them for
/// moving joker `i` to the back. Kept like [`ACT_JOKER_RIGHT`].
pub const ACT_JOKER_BACK: usize = ACT_TRIGGER_JOKER + MAX_JOKERS;
/// Move the picked jokers to the front, in pick order. Legal with two jokers
/// or more, once until another action is taken; with
/// [`BalConfig::reorder_mask`](super::BalConfig::reorder_mask), only where
/// the order of the jokers can change what the next action does.
pub const ACT_REORDER_JOKERS: usize = ACT_JOKER_BACK + MAX_JOKERS;
/// `ACT_PLAY_HAND + h` plays the picked hand cards as poker hand `h`, counted
/// in `HandType::ALL` order from Flush Five to Pair (High Card has no id:
/// [`ACT_PLAY`] plays any cards). A card can be picked only while the picks
/// can still be completed to that hand, and the picks can stop once they
/// hold it; cards picked after that are free.
pub const ACT_PLAY_HAND: usize = ACT_REORDER_JOKERS + 1;
const _: () = assert!(ACT_PLAY_HAND + (N_HANDS - 1) == N_ACTIONS);

pub(super) const SEL_VERB_PLAY: usize = 0;
pub(super) const SEL_VERB_DISCARD: usize = 1;
pub(super) const SEL_VERB_USE_CONS: usize = 2;
pub(super) const SEL_VERB_PICK: usize = SEL_VERB_USE_CONS + MAX_CONS;
pub(super) const SEL_VERB_REORDER_JOKERS: usize = SEL_VERB_PICK + MAX_PACK;
pub(super) const SEL_VERB_PLAY_HAND: usize = SEL_VERB_REORDER_JOKERS + 1;
const _: () = assert!(SEL_VERB_PLAY_HAND + (N_HANDS - 1) == N_SEL_VERBS);

/// The joker slot of action `a` if it is an [`ACT_TRIGGER_JOKER`] action.
#[inline]
#[must_use]
pub fn trigger_joker_slot(a: usize) -> Option<usize> {
	(ACT_TRIGGER_JOKER..ACT_TRIGGER_JOKER + MAX_JOKERS)
		.contains(&a)
		.then(|| a - ACT_TRIGGER_JOKER)
}

/// The number of action `a` among the selection verbs, the actions that take
/// cards: [`ACT_PLAY`], [`ACT_DISCARD`], the ten [`ACT_USE_CONS`] and the
/// eight [`ACT_PICK`] actions, [`ACT_REORDER_JOKERS`] and the eleven
/// [`ACT_PLAY_HAND`] actions, in this order. `None` for any other action.
#[inline]
#[must_use]
pub fn sel_verb_index(a: usize) -> Option<usize> {
	if a == ACT_PLAY {
		Some(SEL_VERB_PLAY)
	} else if a == ACT_DISCARD {
		Some(SEL_VERB_DISCARD)
	} else if (ACT_USE_CONS..ACT_USE_CONS + MAX_CONS).contains(&a) {
		Some(SEL_VERB_USE_CONS + (a - ACT_USE_CONS))
	} else if (ACT_PICK..ACT_PICK + MAX_PACK).contains(&a) {
		Some(SEL_VERB_PICK + (a - ACT_PICK))
	} else if a == ACT_REORDER_JOKERS {
		Some(SEL_VERB_REORDER_JOKERS)
	} else if (ACT_PLAY_HAND..ACT_PLAY_HAND + N_HANDS - 1).contains(&a) {
		Some(SEL_VERB_PLAY_HAND + (a - ACT_PLAY_HAND))
	} else {
		None
	}
}

#[inline]
pub(super) fn sel_verb_action(v: usize) -> usize {
	if v == SEL_VERB_PLAY {
		ACT_PLAY
	} else if v == SEL_VERB_DISCARD {
		ACT_DISCARD
	} else if (SEL_VERB_USE_CONS..SEL_VERB_USE_CONS + MAX_CONS).contains(&v) {
		ACT_USE_CONS + (v - SEL_VERB_USE_CONS)
	} else if (SEL_VERB_PICK..SEL_VERB_PICK + MAX_PACK).contains(&v) {
		ACT_PICK + (v - SEL_VERB_PICK)
	} else if v == SEL_VERB_REORDER_JOKERS {
		ACT_REORDER_JOKERS
	} else {
		ACT_PLAY_HAND + (v - SEL_VERB_PLAY_HAND)
	}
}

/// The hand that selection verb `v` declares, if it is a play.
#[inline]
pub(super) fn hand_verb_target(v: usize) -> Option<usize> {
	if v == SEL_VERB_PLAY {
		Some(HS_ANY)
	} else if (SEL_VERB_PLAY_HAND..SEL_VERB_PLAY_HAND + N_HANDS - 1).contains(&v) {
		Some(v - SEL_VERB_PLAY_HAND)
	} else {
		None
	}
}

/// The card that selection verb `v` uses (a consumable) or picks (a pack
/// card).
pub(super) fn verb_card(areas: &Areas, v: usize) -> Option<&Card> {
	if v < SEL_VERB_PICK {
		areas.consumables.get(v - SEL_VERB_USE_CONS)
	} else {
		areas
			.pack_cards
			.get(v - SEL_VERB_PICK)
			.and_then(AnyCard::as_card)
	}
}

pub(super) fn simple_action(a: usize) -> Option<Action> {
	match a {
		ACT_SELECT_BLIND => Some(Action::SelectBlind),
		ACT_SKIP_BLIND => Some(Action::SkipBlind),
		ACT_REROLL_BOSS => Some(Action::RerollBoss),
		ACT_CASH_OUT => Some(Action::CashOut),
		ACT_END_SHOP => Some(Action::EndShop),
		ACT_REROLL => Some(Action::Reroll),
		ACT_SKIP_PACK => Some(Action::SkipPack),
		_ => None,
	}
}

pub(super) fn decode_non_select_action(a: usize) -> Option<Action> {
	if let Some(act) = simple_action(a) {
		return Some(act);
	}
	if (ACT_BUY..ACT_BUY + MAX_SHOP).contains(&a) {
		Some(Action::BuyShopCard(num::byte(a - ACT_BUY)))
	} else if (ACT_BUY_USE..ACT_BUY_USE + MAX_SHOP).contains(&a) {
		Some(Action::BuyAndUse {
			index: num::byte(a - ACT_BUY_USE),
			targets: CardMask::EMPTY,
		})
	} else if (ACT_REDEEM..ACT_REDEEM + MAX_VOUCH).contains(&a) {
		Some(Action::RedeemVoucher(num::byte(a - ACT_REDEEM)))
	} else if (ACT_OPEN..ACT_OPEN + MAX_BOOST).contains(&a) {
		Some(Action::OpenBooster(num::byte(a - ACT_OPEN)))
	} else if (ACT_PICK..ACT_PICK + MAX_PACK).contains(&a) {
		Some(Action::PickPackCard {
			index: num::byte(a - ACT_PICK),
			targets: CardMask::EMPTY,
		})
	} else if (ACT_SELL_JOKER..ACT_SELL_JOKER + MAX_JOKERS).contains(&a) {
		Some(Action::SellJoker(num::byte(a - ACT_SELL_JOKER)))
	} else if (ACT_SELL_CONS..ACT_SELL_CONS + MAX_CONS).contains(&a) {
		Some(Action::SellConsumable(num::byte(a - ACT_SELL_CONS)))
	} else if (ACT_USE_CONS..ACT_USE_CONS + MAX_CONS).contains(&a) {
		Some(Action::UseConsumable {
			index: num::byte(a - ACT_USE_CONS),
			targets: CardMask::EMPTY,
		})
	} else {
		None
	}
}
