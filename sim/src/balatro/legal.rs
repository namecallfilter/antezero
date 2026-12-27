//! What an environment allows: the legal actions, the cards each selection
//! verb can pick, and the end of an episode.

use super::action_ids::{
	ACT_BUY, ACT_BUY_USE, ACT_CASH_OUT, ACT_DISCARD, ACT_END_SHOP, ACT_OPEN, ACT_PICK, ACT_PLAY,
	ACT_PLAY_HAND, ACT_REDEEM, ACT_REORDER_JOKERS, ACT_REROLL, ACT_REROLL_BOSS, ACT_SELECT_BLIND,
	ACT_SELL_CONS, ACT_SELL_JOKER, ACT_SKIP_BLIND, ACT_SKIP_PACK, ACT_USE_CONS, MAX_PICKS,
	N_ACTIONS, N_SEL_VERBS, SEL_VERB_PICK, SEL_VERB_REORDER_JOKERS, SEL_VERB_USE_CONS, SPEC_WIDTH,
	hand_verb_target, sel_verb_action, verb_card,
};
use super::bal_config::BalConfig;
use super::hand_eval::{CoreCtx, HS_ANY, MAX_HAND, N_HANDS, Picks, core_rule};
use super::obs::{MAX_BOOST, MAX_CONS, MAX_JOKERS, MAX_PACK, MAX_SHOP, MAX_VOUCH};
use super::order_mask::order_may_matter;
use super::script::skip_refused;
use super::target::{Target, spawn_pack};
use crate::actions::Action;
use crate::card::{AnyCard, Card, CardMask, Kind, PlayingCard};
use crate::data::{Edition, Spectral};
use crate::game::{Area, BlindSlot, Game, Phase, State};
use crate::{consumables, num};

/// The picks a selection verb allows: its row of the selection specs, see
/// [`BalEnv::write_all_obs`](super::BalEnv::write_all_obs).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SelSpec {
	/// The fewest cards to pick.
	pub lo: usize,
	/// The most cards to pick.
	pub hi: usize,
	/// The cards that can be picked first, as a bit set.
	pub eligible: u32,
}

/// The parts of an environment that decide what it allows.
pub(super) struct Legal<'a> {
	pub(super) g: &'a Game,
	pub(super) core: Option<&'a CoreCtx>,
	pub(super) cfg: &'a BalConfig,
	/// The jokers were reordered since the last other action.
	pub(super) jokers_reordered: bool,
	/// The episode's target joker (see the `target` module).
	pub(super) target: &'a Target,
	/// `REROLL_BOSS` is masked: the boss is hidden
	/// ([`BalConfig::hide_final_boss`]) or the episode plays a set boss
	/// ([`BalEnv::start_boss_fork`](super::BalEnv::start_boss_fork)).
	pub(super) boss_reroll_blocked: bool,
}

fn needs_target(card: &Card) -> bool {
	card.kind.is_consumable() && consumables::targets(card.kind).is_some()
}

/// Whether `card` can take the hand card `target`: Aura only takes a card
/// without an edition.
fn target_ok(card: &Card, target: &PlayingCard) -> bool {
	card.kind != Kind::Spectral(Spectral::Aura) || target.core.edition.is_none()
}

impl Legal<'_> {
	/// The declared hands that a play can make: bit `h` for each
	/// [`ACT_PLAY_HAND`] `h`, and bit [`HS_ANY`] for [`ACT_PLAY`].
	fn hands_available(&self) -> u32 {
		let Some(core) = self.core else {
			return 0;
		};
		let declarable = (0..N_HANDS - 1).chain([HS_ANY]);
		let mut av = 0u32;
		for h in declarable {
			let picks = core_rule(core, h, core.forced);
			if picks.cards != 0 || picks.can_stop {
				av |= 1u32 << h;
			}
		}
		av
	}

	/// The hand cards (of the first [`MAX_HAND`]) that every selection
	/// includes, as a bit set.
	pub(super) fn forced_bits(&self) -> u32 {
		let mut forced = 0u32;
		for (i, c) in self.g.areas.hand.cards.iter().take(MAX_HAND).enumerate() {
			if c.forced.is_locked() {
				forced |= 1 << i;
			}
		}
		forced
	}

	/// [`core_rule`] for the hand being selected; nothing to pick if none is.
	pub(super) fn hand_picks(&self, hand: usize, prefix: u32) -> Picks {
		self.core
			.map_or(Picks::default(), |core| core_rule(core, hand, prefix))
	}

	/// The legal actions: none once the episode is over.
	pub(super) fn mask(&self) -> [u8; N_ACTIONS] {
		if self.is_env_terminal() {
			[0; N_ACTIONS]
		} else {
			self.live_mask()
		}
	}

	/// The legal actions of a game whose episode is not over.
	pub(super) fn live_mask(&self) -> [u8; N_ACTIONS] {
		let mut m = [0u8; N_ACTIONS];
		let st = self.g.flow.state;
		let nh = self.g.areas.hand.cards.len().min(MAX_HAND);
		let hand_state = st == State::SelectingHand || st.is_pack();
		if st == State::SelectingHand {
			let av = if nh > 0 { self.hands_available() } else { 0 };
			m[ACT_PLAY] = u8::from((av >> HS_ANY) & 1 != 0);
			for h in 0..N_HANDS - 1 {
				m[ACT_PLAY_HAND + h] = u8::from((av >> h) & 1 != 0);
			}
			m[ACT_DISCARD] = u8::from(nh > 0 && self.g.round.discards_left > 0.0);
		}
		if st == State::BlindSelect {
			m[ACT_SELECT_BLIND] = 1;
			let can_skip = matches!(
				self.g.blind_select.on_deck,
				Some(BlindSlot::Small | BlindSlot::Big)
			) && self
				.g
				.blind_select
				.on_deck
				.and_then(|s| self.g.blind_select.skip_tags.of(s))
				.is_some();
			m[ACT_SKIP_BLIND] = u8::from(can_skip);
			m[ACT_REROLL_BOSS] =
				u8::from(!self.boss_reroll_blocked && self.g.check(Action::RerollBoss).is_ok());
		}
		if st == State::RoundEval {
			m[ACT_CASH_OUT] = u8::from(self.g.check(Action::CashOut).is_ok());
		}
		if st == State::Shop {
			self.mask_shop(&mut m);
		}
		if st.is_pack() {
			self.mask_pack(st, &mut m);
		}
		let nj = self.g.areas.jokers.len().min(MAX_JOKERS);
		for i in 0..nj {
			let blocked = self.g.run.ante <= 4
				&& self
					.target
					.joker
					.is_some_and(|j| self.g.areas.jokers[i].kind == Kind::Joker(j));
			m[ACT_SELL_JOKER + i] =
				u8::from(!blocked && self.g.check(Action::SellJoker(num::byte(i))).is_ok());
		}
		let can_reorder_state =
			matches!(st, State::SelectingHand | State::Shop | State::BlindSelect) || st.is_pack();
		m[ACT_REORDER_JOKERS] = u8::from(
			!self.jokers_reordered
				&& nj >= 2
				&& can_reorder_state
				&& (!self.cfg.reorder_mask || order_may_matter(self.g)),
		);
		for (i, c) in self.g.areas.consumables.iter().take(MAX_CONS).enumerate() {
			m[ACT_SELL_CONS + i] =
				u8::from(self.g.check(Action::SellConsumable(num::byte(i))).is_ok());
			let usable = if hand_state && needs_target(c) {
				self.target_feasible(c)
			} else {
				self.g
					.check(Action::UseConsumable {
						index: num::byte(i),
						targets: CardMask::EMPTY,
					})
					.is_ok()
			};
			m[ACT_USE_CONS + i] = u8::from(usable);
		}
		if self.target.joker.is_some() {
			self.force_target(st, &mut m);
		}
		m
	}

	/// The target-joker curriculum's forced moves: while the target waits
	/// for its pack (Buffoon, or Arcana for a legendary) and a joker slot is
	/// free, the shop allows only opening its first pack of that kind that
	/// can be opened; in the pack that offers the target (or The Soul),
	/// only picking it.
	fn force_target(&self, st: State, m: &mut [u8; N_ACTIONS]) {
		let Some(j) = self.target.joker else {
			return;
		};
		let kind = spawn_pack(j);
		if self.target.pending
			&& st == State::Shop
			&& self.g.areas.joker_room()
			&& let Some(i) = self
				.g
				.areas
				.shop_boosters
				.iter()
				.take(MAX_BOOST)
				.enumerate()
				.find_map(|(i, c)| {
					matches!(c.kind, Kind::Booster(b) if b.def().kind == kind)
						.then_some(i)
						.filter(|&i| m[ACT_OPEN + i] != 0)
				}) {
			m.fill(0);
			m[ACT_OPEN + i] = 1;
		}
		if let Some(slot) = self.target.force
			&& st == State::of_pack(kind)
			&& m[ACT_PICK + slot] != 0
		{
			m.fill(0);
			m[ACT_PICK + slot] = 1;
		}
	}

	fn mask_shop(&self, m: &mut [u8]) {
		m[ACT_END_SHOP] = 1;
		m[ACT_REROLL] = u8::from(self.g.check(Action::Reroll).is_ok());
		for i in 0..self.g.areas.shop_jokers.len().min(MAX_SHOP) {
			let idx = num::byte(i);
			m[ACT_BUY + i] = u8::from(self.g.check(Action::BuyShopCard(idx)).is_ok());
			m[ACT_BUY_USE + i] = u8::from(
				self.g
					.check(Action::BuyAndUse {
						index: idx,
						targets: CardMask::EMPTY,
					})
					.is_ok(),
			);
		}
		for i in 0..self.g.areas.shop_vouchers.len().min(MAX_VOUCH) {
			m[ACT_REDEEM + i] = u8::from(self.g.check(Action::RedeemVoucher(num::byte(i))).is_ok());
		}
		for i in 0..self.g.areas.shop_boosters.len().min(MAX_BOOST) {
			m[ACT_OPEN + i] = u8::from(self.g.check(Action::OpenBooster(num::byte(i))).is_ok());
		}
	}

	fn mask_pack(&self, st: State, m: &mut [u8]) {
		for (i, c) in self.g.areas.pack_cards.iter().take(MAX_PACK).enumerate() {
			let ok = match c {
				AnyCard::Card(cc) if needs_target(cc) => self.target_feasible(cc),
				AnyCard::Card(cc) if cc.kind.is_consumable() => {
					consumables::can_use_consumable(
						st,
						&self.g.areas,
						&self.g.history,
						cc.kind,
						Area::PackCards,
						CardMask::EMPTY,
					) && (cc.kind != Kind::Spectral(Spectral::Ankh) || self.g.areas.joker_room())
				}
				AnyCard::Card(Card {
					kind: Kind::Joker(_),
					core,
					..
				}) => core.edition == Some(Edition::Negative) || self.g.areas.joker_room(),
				AnyCard::Card(_) | AnyCard::Playing(_) => true,
			};
			m[ACT_PICK + i] = u8::from(ok);
		}
		let can_skip = self.g.check(Action::SkipPack).is_ok()
			|| (self.cfg.disable_softlocks && skip_refused(self.g));
		m[ACT_SKIP_PACK] = u8::from(can_skip);
	}

	fn target_feasible(&self, card: &Card) -> bool {
		let Some(hl) = consumables::targets(card.kind) else {
			return false;
		};
		let (lo, hi) = (hl.min, hl.max);
		let (mut ok, mut forced) = (0usize, 0usize);
		for pc in self.g.areas.hand.cards.iter().take(MAX_HAND) {
			let fits = target_ok(card, pc);
			let locked = pc.forced.is_locked();
			if locked && !fits {
				return false;
			}
			forced += usize::from(locked);
			ok += usize::from(fits);
		}
		ok >= lo && forced <= hi && lo <= hi
	}

	/// For selection verb `v` under the mask `m`: the fewest and the most
	/// cards to pick and the cards that can be picked first, or `None` if
	/// the verb is not legal or takes no cards.
	pub(super) fn select_spec(&self, v: usize, m: &[u8; N_ACTIONS]) -> Option<SelSpec> {
		if v >= N_SEL_VERBS || m[sel_verb_action(v)] == 0 {
			return None;
		}
		if v == SEL_VERB_REORDER_JOKERS {
			let nj = self.g.areas.jokers.len().min(MAX_JOKERS);
			let k = nj.min(MAX_PICKS);
			return Some(SelSpec {
				lo: k,
				hi: k,
				eligible: CardMask::first(nj).bits(),
			});
		}
		let hc = &self.g.areas.hand.cards;
		let nh = hc.len().min(MAX_HAND);
		let target_card = if (SEL_VERB_USE_CONS..SEL_VERB_PICK + MAX_PACK).contains(&v) {
			Some(verb_card(&self.g.areas, v)?)
		} else {
			None
		};
		let (lo, hi) = match target_card {
			Some(c) => {
				let hl = consumables::targets(c.kind)?;
				(hl.min, hl.max)
			}
			None => (1, nh.min(MAX_PICKS)),
		};
		let mut forced = 0usize;
		let mut fbits = 0u32;
		let mut eligible = 0u32;
		for (i, pc) in hc.iter().take(nh).enumerate() {
			if pc.forced.is_locked() {
				forced += 1;
				fbits |= 1u32 << i;
			} else if target_card.is_none_or(|c| target_ok(c, pc)) {
				eligible |= 1u32 << i;
			}
		}
		if let Some(ht) = hand_verb_target(v) {
			eligible = self.hand_picks(ht, fbits).cards;
		}
		let lo = lo.saturating_sub(forced);
		let hi = hi
			.checked_sub(forced)?
			.min(num::index(eligible.count_ones()));
		(lo <= hi).then_some(SelSpec { lo, hi, eligible })
	}

	pub(super) fn sel_specs(&self, m: &[u8; N_ACTIONS], out: &mut [i32]) {
		for v in 0..N_SEL_VERBS {
			let row = match self.select_spec(v, m) {
				Some(spec) => [
					num::id(spec.lo),
					num::id(spec.hi),
					spec.eligible.cast_signed(),
				],
				None => [0, -1, 0],
			};
			out[v * SPEC_WIDTH..(v + 1) * SPEC_WIDTH].copy_from_slice(&row);
		}
	}

	#[must_use]
	pub(super) fn is_env_terminal(&self) -> bool {
		if self.g.flow.phase == Phase::GameOver {
			return true;
		}
		if self.g.run_won() && self.g.flow.state == State::RoundEval && !self.cfg.endless() {
			return true;
		}
		if !self.cfg.disable_softlocks && self.g.is_stuck() {
			return true;
		}
		false
	}

	/// Whether the mask `m` of a game whose episode is not over leaves no
	/// action, or none that leaves an open pack.
	pub(super) fn dead_end(&self, m: &[u8; N_ACTIONS]) -> bool {
		let any = m.iter().any(|&x| x != 0);
		let pick = m[ACT_PICK..ACT_PICK + MAX_PACK].iter().any(|&x| x != 0);
		!any || (self.g.flow.state.is_pack() && !pick && m[ACT_SKIP_PACK] == 0)
	}
}
