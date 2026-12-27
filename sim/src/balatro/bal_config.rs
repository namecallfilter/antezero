//! The options of an environment.

use std::error::Error;
use std::fmt;

use super::deck_metrics::DeckTarget;
use crate::data::{Back, HandType, Joker};
use crate::run::HandAttrib;
use crate::{Challenge, Stake};

/// The options of a [`BalEnv`](super::BalEnv).
#[derive(Clone, Debug, PartialEq)]
pub struct BalConfig {
	/// The deck of a new run.
	pub back: Back,
	/// The stake of a new run.
	pub stake: Stake,
	/// The challenge of a new run, for a share
	/// [`challenge_frac`](Self::challenge_frac) of them: its deck replaces
	/// [`back`](Self::back), the stake stays. Such a run gets no target
	/// joker.
	pub challenge: Option<Challenge>,
	/// The share of new runs that are [`challenge`](Self::challenge) runs,
	/// in `[0, 1]`, drawn from each run's seed (independently of the target
	/// draw).
	pub challenge_frac: f32,
	/// The number of steps after which an episode is truncated, at least 1.
	pub max_steps: i32,
	/// The reward for a blind beaten. Not paid with `reward_money`.
	pub reward_blind: f32,
	/// The reward for winning the run.
	pub reward_win: f32,
	/// Pay `log10` of the chips scored in the winning round in place of
	/// `reward_win`.
	pub reward_win_log: bool,
	/// Above 8, a won run goes on in Endless Mode and the episode ends when
	/// the boss of this ante is beaten, which pays the win reward again.
	/// Otherwise the episode ends with the win.
	pub endless_ante: i32,
	/// Added to the reward of a lost run.
	pub reward_lose: f32,
	/// On a loss, also pay the share of the failed blind's chips that was
	/// scored.
	pub reward_lose_partial: bool,
	/// Pay the dollars a step earns, divided by `money_per_reward`, in place
	/// of `reward_blind`. The partial credit of a loss is then multiplied by
	/// the failed blind's payout over `money_per_reward`.
	pub reward_money: bool,
	/// The dollars that pay a reward of 1 with `reward_money`, which needs it
	/// positive and finite.
	pub money_per_reward: f32,
	/// With `reward_money`, divide each step's money reward by the ante
	/// (at least 1) the step ends at, so early money pays the most.
	pub money_per_ante: bool,
	/// Pay the episode's return as `log10` of its best hand score
	/// (`floor(chips x mult)`), as it improves: each hand that beats the best
	/// so far pays `log10(new best) - log10(old best)`, counting from the
	/// episode's own start. Replaces the blind, win, loss partial credit and
	/// money rewards. Exclusive with `reward_money`.
	pub reward_best_score: bool,
	/// Multiplies each `reward_best_score` payment, so that the episode's
	/// return is this times `log10` of its best hand score (0.1: 1 per
	/// factor `1e10`). Positive and finite.
	pub reward_best_score_scale: f32,
	/// Paid once, on top of the other rewards in every mode, at the step that
	/// wins the run (beats the ante-8 boss), whether the episode then ends or
	/// goes on in Endless Mode. An episode from a start point past the win
	/// does not get it. Finite and never negative.
	pub reward_win_bonus: f32,
	/// Paid once, on top of the other rewards in every mode, at the step that
	/// ends an Endless Mode episode by beating the boss of
	/// [`endless_ante`](Self::endless_ante) (the second win); not when it
	/// loses. Finite and never negative.
	pub reward_endless_bonus: f32,
	/// The deck-fixing reward per bit, on top of the other rewards: at each
	/// round start (the first hand drawn), the fall of the deck's card
	/// entropy ([`DeckMetrics::idol_entropy`](super::DeckMetrics::idol_entropy)) below its lowest this episode
	/// is paid times this, and the lowest moves down. The lowest starts at
	/// the deck the episode began with, a start point's included, so adding
	/// cards back costs nothing but pays nothing again until the deck is
	/// fixed further than before. 0 turns it off; it is finite and never
	/// negative.
	pub reward_deckfix: f32,
	/// Pay this times the share of the blind's chips that a played hand
	/// scores, unless the hand beats the blind.
	pub reward_chips: f32,
	/// Paid for each Blue Seal the deck gains in a step, and taken back for
	/// each one it loses.
	pub reward_blue_seal: f32,
	/// Pay the reward of a skipped blind when the next blind is beaten.
	pub reward_skip_deferred: bool,
	/// Pay `reward_blind` for the blind that wins the run too (otherwise the
	/// win reward replaces it), so that with `reward_skip_deferred` a won run
	/// pays `reward_blind` for each of its 24 blinds.
	pub reward_final_blind: bool,
	/// Subtracted from the reward of every step.
	pub step_cost: f32,
	/// Subtracted from the reward of a joker reorder.
	pub toggle_cost: f32,
	/// Mask [`ACT_REORDER_JOKERS`](super::ACT_REORDER_JOKERS) where the order
	/// of the jokers cannot change what the next action does (see
	/// `order_mask`).
	pub reorder_mask: bool,
	/// Let a pack be skipped where the game refuses the skip (an Arcana or
	/// Spectral pack with an empty hand), which can leave no action at all:
	/// a softlock in the real game. Without it, a run that gets stuck there
	/// ends as a loss.
	pub disable_softlocks: bool,
	/// Show nothing of the cards that lie face down in the hand or among the
	/// jokers but that they are there, and treat such hand cards as having
	/// no rank and no suit in the rule for declared hands. The deck rows of
	/// the observation then hold the draw pile together with the face-down
	/// hand cards and the cards discarded face down.
	///
	/// A face-down joker still takes effect, and these effects stay visible:
	///
	/// - The suits of a Smeared Joker and the face cards of a Pareidolia in
	///   the card rows, unless the joker is debuffed. The game's deck view
	///   counts them.
	/// - Four Fingers, Shortcut and Smeared Joker in the rule for declared
	///   hands and in the hand context, from which the pick masks are
	///   computed. The game names the hand of the selected cards with them,
	///   so it only tells them when a selection differs by them; the hand
	///   context always does.
	/// - The numbers of the run that a joker changed when it was bought. The
	///   observation copies them from the game: the hand size, the hands,
	///   the discards and the joker slots, which the game shows during a
	///   round, and the odds, the debt limit, the interest, the free rerolls,
	///   the reroll cost and the price of a held Planet under Astronomer,
	///   which it does not.
	/// - What a face-up joker's own row counts of the other jokers (Joker
	///   Stencil, Swashbuckler), as on its card in the game.
	/// - In the mask, what the game's buttons tell: whether a face-down
	///   joker can be sold, whether a face-down hand card can take Aura,
	///   whether a joker is left without an edition (The Wheel of Fortune,
	///   Ectoplasm, Hex) and whether a joker slot is free.
	///
	/// A face-down hand card still sorts into the hand by its rank or suit,
	/// as in the game.
	pub hide_face_down: bool,
	/// Hide the winning ante's boss until its blind select: from the roll
	/// that picks it (as the ante before is beaten) until the player reaches
	/// its blind select (after the last shop, or by skipping the big blind),
	/// the observation shows an unknown showdown boss in its place (boss id
	/// columns 31, its chips in the round context 0) and `REROLL_BOSS` is
	/// masked. From the blind select on, it shows and can be rerolled as
	/// without the option. Only the policy's observation hides it: the
	/// critic's privileged features still show the next ante's boss.
	pub hide_final_boss: bool,
	/// Keep a copy of the game each time an episode first reaches the
	/// winning ante's boss blind select (before the blind is selected), for
	/// [`BalEnv::start_boss_fork`](super::BalEnv::start_boss_fork) to play
	/// against other bosses; see [`BalEnv::boss_fork`](super::BalEnv::boss_fork).
	/// A fork episode's script cannot replay its game (the boss it plays is
	/// set, not dealt), and a dump of a combo game loses the stacked bosses.
	pub boss_forks: bool,
	/// The boss gauntlet (see the `gauntlet` module): an episode that
	/// reaches the winning ante's boss blind select plays, from the game
	/// there, a fight against each of the four other showdown bosses and the
	/// combo (in an order drawn from a hash of its seed), then against its own
	/// boss, each to the end of its blind, rerolls blocked. A won fight pays
	/// its share of the run's win (its weight over the weights' total, see
	/// [`gauntlet_each`](Self::gauntlet_each)), the last fight's on the step
	/// that wins the run; the step that ends one of the first five fights pays
	/// nothing else, and the next fight starts there. After the last fight
	/// the episode goes on as without the gauntlet. Challenge runs and start
	/// points past the boss blind select play none.
	pub boss_gauntlet: bool,
	/// The weight of each showdown boss beaten in the gauntlet (finite, at
	/// least 0).
	pub gauntlet_each: f32,
	/// The weight of the combo beaten in the gauntlet (finite, at least 0;
	/// the weights' total is positive).
	pub gauntlet_combo: f32,
	/// Keep the script of the episode, see [`BalEnv::script`](super::BalEnv::script).
	pub record: bool,
	/// The share of new-run episodes that get a target joker (the
	/// target-joker curriculum, see the `target` module), in `[0, 1]`. 0
	/// turns it off.
	pub target_frac: f32,
	/// The jokers a target is drawn from: uniformly, or by
	/// [`target_weights`](Self::target_weights). A legendary needs
	/// [`target_legendary`](Self::target_legendary). The default is
	/// [`default_target_jokers`](super::default_target_jokers), without
	/// legendaries: with `target_legendary`, give
	/// [`target_pool`](super::target_pool)`(true)` (or parse the list with
	/// [`parse_target_jokers`](super::parse_target_jokers), as the Python
	/// options do) for the default pool with the legendaries.
	pub target_jokers: Vec<Joker>,
	/// Legendary jokers can be targets: spawned through The Soul in the
	/// first Arcana pack (see the `target` module). Off by default, and off
	/// a legendary in [`target_jokers`](Self::target_jokers) is refused.
	pub target_legendary: bool,
	/// The weight of each of [`target_jokers`](Self::target_jokers) in the
	/// target draw, in its order; empty (the default) draws uniformly.
	/// Finite, never negative, not all 0.
	pub target_weights: Vec<f64>,
	/// With [`TargetSellMode::Flat`], taken from the reward the first time
	/// the target is sold; finite and never negative.
	pub target_sold_penalty: f32,
	/// How the first sale of the target is rewarded.
	pub target_sell_reward_mode: TargetSellMode,
	/// With [`TargetSellMode::Trigger`], taken from the reward when the
	/// first sale of the target does not fire its sell ability; finite and
	/// never negative.
	pub target_sold_penalty_notrigger: f32,
	/// With [`TargetSellMode::Trigger`], paid when the first sale of the
	/// target fires its sell ability (Luchador disabling a boss blind, Diet
	/// Cola's tag, Invisible Joker's copy); finite.
	pub target_sold_trigger_reward: f32,
	/// Paid once for each ante in which the target triggered (had a real
	/// effect, see the `target` module); 0, the default, pays nothing.
	/// Finite.
	pub target_trigger_reward: f32,
	/// Taken once for each ante in which the target's built value was reset
	/// by the player's choice (see the `target` module); 0, the default,
	/// takes nothing. Finite and never negative.
	pub target_reset_penalty: f32,
	/// Forced target jokers (from a Buffoon pack or forced Soul) get a $1
	/// sell value (`base_cost = 1`, `cost = 1`, `sell_cost = 1`), so the
	/// agent cannot profit from immediately selling a high-value target.
	pub target_sell_value_one: bool,
	/// Forced target jokers spawned into a Buffoon pack roll the regular
	/// 30% Eternal sticker chance on stakes with Eternal enabled (Black+),
	/// respecting each joker's `eternal_compat` flag.
	pub target_eternal: bool,
	/// Count every held joker's activation (antes held, antes triggered by
	/// the target's trigger rule) in new-run episodes, for
	/// [`BalEnv::take_joker_activation`](super::BalEnv::take_joker_activation);
	/// metric only, see the `activation` module.
	pub joker_activation_stats: bool,
	/// The joker-trigger filters (see the `joker_filter` module):
	/// [`ACT_TRIGGER_JOKER`](super::ACT_TRIGGER_JOKER) `+ i` adds joker `i`
	/// to a filter that the next other action must trigger all of; joker card
	/// rows show whether each joker is triggerable (column 20) and in the
	/// filter (column 21); the hand context grows by
	/// [`hand_ctx_len`](Self::hand_ctx_len) for the filter's pick sets. Off,
	/// the environment is the one without them. With `hide_face_down`, the
	/// filters read only what the player sees of the face-down cards.
	pub joker_filters: bool,
	/// With `joker_filters`, the most pick sets the filter lists for the pick
	/// masks (see the `joker_filter` module), at least 1.
	pub joker_filter_sels: usize,
	/// Jokers banned or soft-banned from the shop/pack pools in new-run episodes
	/// (for specialist training), applied to a share [`ban_jokers_frac`](Self::ban_jokers_frac)
	/// of seeds. Empty by default.
	pub ban_jokers: Vec<Joker>,
	/// Share of new-run episodes in which shop tilt (`ban_jokers` / `boost_jokers` /
	/// perishable tilt) is active, in `[0, 1]`.
	pub ban_jokers_frac: f32,
	/// Relative shop/pack pool weight of [`ban_jokers`](Self::ban_jokers): `0.0`
	/// = hard ban (default), `(0, 1]` = soft-ban weight.
	pub ban_jokers_keep_prob: f32,
	/// Perishable probability for soft-banned jokers in shops/packs (`0.0..=1.0`,
	/// default `0.30`). Suppresses Eternal on soft-banned jokers.
	pub ban_jokers_perishable_prob: f32,
	/// Favorite / synergy jokers to boost in shops/packs. Empty by default.
	pub boost_jokers: Vec<Joker>,
	/// Relative shop/pack pool weight of [`boost_jokers`](Self::boost_jokers)
	/// (`>= 1.0`, default `1.0`).
	pub boost_jokers_mult: f32,
	/// Optional relative pool weight override for Rare jokers in
	/// [`boost_jokers`](Self::boost_jokers) (`0.0` = use `boost_jokers_mult`;
	/// `>= 1.0` = override for Rares, e.g. `4.0`).
	pub boost_jokers_rare_mult: f32,
	/// Perishable probability for [`boost_jokers`](Self::boost_jokers) in
	/// shops/packs (`0.0..=0.7`, default `0.30`; e.g. `0.15` = half).
	pub boost_jokers_perishable_prob: f32,
	/// Multiplier on vanilla perishable probability (`0.30`) for neutral jokers
	/// (`>= 0.0`, default `1.0`; e.g. `1.5` -> `0.45`).
	pub other_jokers_perishable_mult: f32,
	/// Optional build-aligned deck-shaping target (see [`DeckTarget`]), paid on
	/// new episode highs at round start times [`reward_deck_target`](Self::reward_deck_target).
	pub deck_target: DeckTarget,
	/// Reward multiplier for [`deck_target`](Self::deck_target) improvements
	/// (finite, at least 0; 0 pays nothing).
	pub reward_deck_target: f32,
	/// β of the win-kept deck shaping (finite, at least 0; 0, the default,
	/// is off). With a [`deck_target`](Self::deck_target), each round start
	/// pays `β (Φ̂_t - Φ̂_{t-1})`, drops included, where `Φ̂ = clip((score -
	/// vanilla) / (deck_phi_good - vanilla), 0, 1)`, `vanilla` the score of
	/// a fresh deck of the run's kind at Gold stake (0 when that reaches
	/// `deck_phi_good`), and
	/// `Φ̂_0` is the episode's starting deck; an episode that ends without the
	/// run won (a loss, dead end or truncation) pays `-β Φ̂_last` on its last
	/// step, so its shaping nets `-β Φ̂_0`, and a won run keeps `β (Φ̂_final -
	/// Φ̂_0)`. Nothing is paid once the run is won, nor in an episode that
	/// starts past the win.
	pub reward_deck_beta: f32,
	/// The [`deck_target`](Self::deck_target) score that `Φ̂` maps to 1
	/// (finite when [`reward_deck_beta`](Self::reward_deck_beta) is on).
	pub deck_phi_good: f64,
	/// Optional target poker-hand family for [`reward_win_hand`](Self::reward_win_hand):
	/// paid once on the step that wins the run if strictly more than half of
	/// the winning round's scored hand points came from matching hands.
	pub win_hand_target: WinHandTarget,
	/// Bonus paid on winning the run when majority of the final boss round's
	/// scored points came from [`win_hand_target`](Self::win_hand_target)
	/// (finite, at least 0; 0 is off).
	pub reward_win_hand: f32,
}

/// Target poker-hand family for [`BalConfig::win_hand_target`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum WinHandTarget {
	/// Off (default).
	#[default]
	None,
	/// Four of a Kind, Five of a Kind, or Flush Five.
	FourKind,
	/// Straight or Straight Flush.
	Straight,
	/// Flush, Straight Flush, Flush House, or Flush Five.
	Flush,
	/// Played low-rank (`A, 2, 3, 4, 5, 8`) card scoring (plus base hand level
	/// when ≥ 4 scoring cards are low), measured by counterfactual score share.
	LowCards,
	/// Played face-card scoring (plus base hand level when ≥ 4 scoring cards
	/// are face cards), measured by counterfactual score share.
	FaceCards,
	/// Held-in-hand scoring phase (Steel, Baron, Shoot the Moon, Raised Fist,
	/// Mime retriggers), measured by counterfactual score share.
	InHand,
	/// Any 4- or 5-card poker hand except Two Pair: Straight, Flush, Full
	/// House, Four of a Kind, Straight Flush, Five of a Kind, Flush House, or
	/// Flush Five.
	BigHand,
}

impl WinHandTarget {
	/// Parses a `win_hand_target` option name.
	///
	/// # Errors
	///
	/// Returns an error naming `s` if it is not a known target.
	pub fn parse(s: &str) -> Result<WinHandTarget, String> {
		match s {
			"" | "none" => Ok(WinHandTarget::None),
			"four_kind" => Ok(WinHandTarget::FourKind),
			"straight" => Ok(WinHandTarget::Straight),
			"flush" => Ok(WinHandTarget::Flush),
			"low_cards" => Ok(WinHandTarget::LowCards),
			"face_cards" => Ok(WinHandTarget::FaceCards),
			"in_hand" => Ok(WinHandTarget::InHand),
			"big_hand" => Ok(WinHandTarget::BigHand),
			_ => Err(format!(
				"win_hand_target must be none|four_kind|straight|flush|low_cards|face_cards|in_hand|big_hand, got {s:?}"
			)),
		}
	}

	/// Whether `hand` belongs to this target family (for hand-type targets).
	#[must_use]
	pub fn matches(self, hand: HandType) -> bool {
		match self {
			WinHandTarget::None
			| WinHandTarget::LowCards
			| WinHandTarget::FaceCards
			| WinHandTarget::InHand => false,
			WinHandTarget::FourKind => matches!(
				hand,
				HandType::FourOfAKind | HandType::FiveOfAKind | HandType::FlushFive
			),
			WinHandTarget::Straight => matches!(hand, HandType::Straight | HandType::StraightFlush),
			WinHandTarget::Flush => matches!(
				hand,
				HandType::Flush
					| HandType::StraightFlush
					| HandType::FlushHouse
					| HandType::FlushFive
			),
			WinHandTarget::BigHand => matches!(
				hand,
				HandType::Straight
					| HandType::Flush
					| HandType::FullHouse
					| HandType::FourOfAKind
					| HandType::StraightFlush
					| HandType::FiveOfAKind
					| HandType::FlushHouse
					| HandType::FlushFive
			),
		}
	}

	/// Fraction in `[0.0, 1.0]` of a scored hand's points attributable to this
	/// target (1.0/0.0 for hand-type targets; counterfactual share for
	/// `LowCards`, `FaceCards`, and `InHand`).
	#[must_use]
	pub fn score_share(self, hand: HandType, attrib: HandAttrib) -> f64 {
		match self {
			WinHandTarget::LowCards => attrib.low,
			WinHandTarget::FaceCards => attrib.face,
			WinHandTarget::InHand => attrib.held,
			_ => {
				if self.matches(hand) {
					1.0
				} else {
					0.0
				}
			}
		}
	}
}

/// Runtime-updatable specialist / expert schedule values (passed to
/// [`BalEnv::set_expert_schedule`](super::BalEnv::set_expert_schedule)).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ExpertSchedule {
	pub ban_jokers_frac: f32,
	pub target_frac: f32,
	pub ban_keep_prob: f32,
	pub ban_perishable_prob: f32,
	pub boost_mult: f32,
	pub boost_perishable_prob: f32,
	pub other_perishable_mult: f32,
}

/// How [`BalEnv`](super::BalEnv) rewards the first sale of the target.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TargetSellMode {
	/// Take [`BalConfig::target_sold_penalty`].
	#[default]
	Flat,
	/// Pay [`BalConfig::target_sold_trigger_reward`] if the sale fired the
	/// target's sell ability, else take
	/// [`BalConfig::target_sold_penalty_notrigger`].
	Trigger,
}

impl TargetSellMode {
	/// The mode named `s`: `"flat"` or `"trigger"`.
	///
	/// # Errors
	///
	/// Returns an error naming `s` if it is neither.
	pub fn parse(s: &str) -> Result<TargetSellMode, String> {
		match s {
			"flat" => Ok(TargetSellMode::Flat),
			"trigger" => Ok(TargetSellMode::Trigger),
			_ => Err(format!(
				"target_sell_reward_mode must be \"flat\" or \"trigger\", got {s:?}"
			)),
		}
	}
}

impl Default for BalConfig {
	fn default() -> Self {
		BalConfig {
			back: Back::Red,
			stake: Stake::White,
			max_steps: 5000,
			reward_blind: 1.0,
			reward_win: 10.0,
			reward_win_log: false,
			endless_ante: 0,
			reward_lose: 0.0,
			reward_lose_partial: true,
			reward_money: false,
			money_per_reward: 15.0,
			money_per_ante: false,
			reward_best_score: false,
			reward_best_score_scale: 1.0,
			reward_win_bonus: 0.0,
			reward_endless_bonus: 0.0,
			reward_deckfix: 0.0,
			reward_chips: 0.0,
			reward_blue_seal: 0.0,
			reward_skip_deferred: false,
			reward_final_blind: false,
			step_cost: 0.0,
			toggle_cost: 0.0,
			reorder_mask: false,
			disable_softlocks: false,
			hide_face_down: false,
			hide_final_boss: false,
			boss_forks: false,
			boss_gauntlet: false,
			gauntlet_each: 0.2,
			gauntlet_combo: 0.5,
			record: false,
			challenge: None,
			challenge_frac: 1.0,
			target_frac: 0.0,
			target_jokers: super::default_target_jokers(),
			target_legendary: false,
			target_weights: Vec::new(),
			target_sold_penalty: 1.0,
			target_sell_reward_mode: TargetSellMode::Flat,
			target_sold_penalty_notrigger: 2.0,
			target_sold_trigger_reward: 1.0,
			target_trigger_reward: 0.0,
			target_reset_penalty: 0.0,
			target_sell_value_one: false,
			target_eternal: false,
			joker_activation_stats: false,
			joker_filters: false,
			joker_filter_sels: 512,
			ban_jokers: Vec::new(),
			ban_jokers_frac: 1.0,
			ban_jokers_keep_prob: 0.0,
			ban_jokers_perishable_prob: 0.3,
			boost_jokers: Vec::new(),
			boost_jokers_mult: 1.0,
			boost_jokers_rare_mult: 0.0,
			boost_jokers_perishable_prob: 0.3,
			other_jokers_perishable_mult: 1.0,
			deck_target: DeckTarget::None,
			reward_deck_target: 0.0,
			reward_deck_beta: 0.0,
			deck_phi_good: 1.0,
			win_hand_target: WinHandTarget::None,
			reward_win_hand: 0.0,
		}
	}
}

impl BalConfig {
	/// Whether the win-kept deck shaping is on: a
	/// [`deck_target`](Self::deck_target) and a positive
	/// [`reward_deck_beta`](Self::reward_deck_beta).
	#[must_use]
	pub fn deck_shaping(&self) -> bool {
		self.deck_target != DeckTarget::None && self.reward_deck_beta > 0.0
	}

	/// Whether the winning-hand bonus is on: a
	/// [`win_hand_target`](Self::win_hand_target) and a positive
	/// [`reward_win_hand`](Self::reward_win_hand).
	#[must_use]
	pub fn win_hand(&self) -> bool {
		self.win_hand_target != WinHandTarget::None && self.reward_win_hand > 0.0
	}

	/// Whether a won run goes on in Endless Mode: [`endless_ante`] is past
	/// the final ante, 8.
	///
	/// [`endless_ante`]: Self::endless_ante
	pub(super) fn endless(&self) -> bool {
		self.endless_ante > 8
	}

	/// The challenge of the new run with seed `seed`:
	/// [`challenge`](Self::challenge) for a share
	/// [`challenge_frac`](Self::challenge_frac) of the seeds.
	pub(super) fn challenge_for(&self, seed: &str) -> Option<Challenge> {
		// "challnge" salt
		self.challenge.filter(|_| {
			super::target::unit(super::target::seed_hash(seed, 0x6368_616c_6c6e_6765))
				< f64::from(self.challenge_frac)
		})
	}

	/// Whether any shop tilt (bans, boosts, or perishable odds) is configured.
	pub(super) fn has_shop_tilt(&self) -> bool {
		!self.ban_jokers.is_empty()
			|| !self.boost_jokers.is_empty()
			|| (self.other_jokers_perishable_mult - 1.0).abs() > f32::EPSILON
	}

	/// Whether shop tilt applies to the new run with seed `seed`.
	pub(super) fn shop_tilt_active(&self, seed: &str) -> bool {
		// "banjoker" salt
		self.has_shop_tilt()
			&& super::target::unit(super::target::seed_hash(seed, 0x6261_6e6a_6f6b_6572))
				< f64::from(self.ban_jokers_frac)
	}

	/// The length of the hand context: [`HS_CTX`](super::HS_CTX), and with
	/// `joker_filters` the filter's part after it (the filter, the
	/// triggerable jokers, then `joker_filter_sels` pick sets and as many verb
	/// sets).
	#[must_use]
	pub fn hand_ctx_len(&self) -> usize {
		super::HS_CTX
			+ if self.joker_filters {
				super::joker_filter::FILTER_HDR + 2 * self.joker_filter_sels
			} else {
				0
			}
	}

	/// The first option, in [`ConfigError`]'s order, that breaks the
	/// episode or its rewards.
	pub(super) fn check(&self) -> Result<(), ConfigError> {
		if self.max_steps <= 0 {
			return Err(ConfigError::MaxSteps(self.max_steps));
		}
		if self.joker_filters && !(1..=1 << 16).contains(&self.joker_filter_sels) {
			return Err(ConfigError::JokerFilterSels(self.joker_filter_sels));
		}
		if self.reward_money && !(self.money_per_reward.is_finite() && self.money_per_reward > 0.0)
		{
			return Err(ConfigError::MoneyPerReward(self.money_per_reward));
		}
		if self.reward_best_score && self.reward_money {
			return Err(ConfigError::BestScoreWithMoney);
		}
		if !(self.reward_deckfix.is_finite() && self.reward_deckfix >= 0.0) {
			return Err(ConfigError::Deckfix(self.reward_deckfix));
		}
		if !(self.reward_best_score_scale.is_finite() && self.reward_best_score_scale > 0.0) {
			return Err(ConfigError::BestScoreScale(self.reward_best_score_scale));
		}
		if !(self.reward_win_bonus.is_finite() && self.reward_win_bonus >= 0.0) {
			return Err(ConfigError::WinBonus(self.reward_win_bonus));
		}
		if !(self.reward_endless_bonus.is_finite() && self.reward_endless_bonus >= 0.0) {
			return Err(ConfigError::EndlessBonus(self.reward_endless_bonus));
		}
		if self.boss_gauntlet
			&& !(self.gauntlet_each.is_finite()
				&& self.gauntlet_combo.is_finite()
				&& self.gauntlet_each >= 0.0
				&& self.gauntlet_combo >= 0.0
				&& self.gauntlet_each + self.gauntlet_combo > 0.0)
		{
			return Err(ConfigError::GauntletWeights(
				self.gauntlet_each,
				self.gauntlet_combo,
			));
		}
		if !(self.target_frac.is_finite() && (0.0..=1.0).contains(&self.target_frac)) {
			return Err(ConfigError::TargetFrac(self.target_frac));
		}
		if !(self.challenge_frac.is_finite() && (0.0..=1.0).contains(&self.challenge_frac)) {
			return Err(ConfigError::ChallengeFrac(self.challenge_frac));
		}
		self.check_shop_tilt()?;
		if !(self.reward_deck_target.is_finite() && self.reward_deck_target >= 0.0) {
			return Err(ConfigError::DeckTargetReward(self.reward_deck_target));
		}
		if !(self.reward_deck_beta.is_finite() && self.reward_deck_beta >= 0.0) {
			return Err(ConfigError::DeckBeta(self.reward_deck_beta));
		}
		if self.reward_deck_beta > 0.0 && !self.deck_phi_good.is_finite() {
			return Err(ConfigError::DeckPhiGood(self.deck_phi_good));
		}
		if !(self.reward_win_hand.is_finite() && self.reward_win_hand >= 0.0) {
			return Err(ConfigError::WinHandReward(self.reward_win_hand));
		}
		if !(self.target_sold_penalty.is_finite() && self.target_sold_penalty >= 0.0) {
			return Err(ConfigError::TargetSoldPenalty(self.target_sold_penalty));
		}
		if !self.target_legendary
			&& let Some(&j) = self.target_jokers.iter().find(|&&j| super::is_legendary(j))
		{
			return Err(ConfigError::TargetLegendary(j));
		}
		if !self.target_weights.is_empty()
			&& (self.target_weights.len() != self.target_jokers.len()
				|| !self
					.target_weights
					.iter()
					.all(|w| w.is_finite() && *w >= 0.0)
				|| self.target_weights.iter().sum::<f64>() <= 0.0)
		{
			return Err(ConfigError::TargetWeights);
		}
		for (name, x, signed) in [
			(
				"target_sold_penalty_notrigger",
				self.target_sold_penalty_notrigger,
				false,
			),
			(
				"target_sold_trigger_reward",
				self.target_sold_trigger_reward,
				true,
			),
			("target_trigger_reward", self.target_trigger_reward, true),
			("target_reset_penalty", self.target_reset_penalty, false),
		] {
			if !(x.is_finite() && (signed || x >= 0.0)) {
				return Err(ConfigError::TargetReward(name, x));
			}
		}
		Ok(())
	}

	fn check_shop_tilt(&self) -> Result<(), ConfigError> {
		if !(self.ban_jokers_frac.is_finite() && (0.0..=1.0).contains(&self.ban_jokers_frac)) {
			return Err(ConfigError::BanJokersFrac(self.ban_jokers_frac));
		}
		for (name, val, lo, hi) in [
			("ban_jokers_keep_prob", self.ban_jokers_keep_prob, 0.0, 1.0),
			(
				"ban_jokers_perishable_prob",
				self.ban_jokers_perishable_prob,
				0.0,
				1.0,
			),
			("boost_jokers_mult", self.boost_jokers_mult, 1.0, f32::MAX),
			(
				"boost_jokers_perishable_prob",
				self.boost_jokers_perishable_prob,
				0.0,
				0.7,
			),
			(
				"other_jokers_perishable_mult",
				self.other_jokers_perishable_mult,
				0.0,
				f32::MAX,
			),
		] {
			if !(val.is_finite() && (lo..=hi).contains(&val)) {
				return Err(ConfigError::ShopTilt(name, val));
			}
		}
		if !(self.boost_jokers_rare_mult.is_finite()
			&& (self.boost_jokers_rare_mult == 0.0 || self.boost_jokers_rare_mult >= 1.0))
		{
			return Err(ConfigError::ShopTilt(
				"boost_jokers_rare_mult",
				self.boost_jokers_rare_mult,
			));
		}
		Ok(())
	}
}

/// Why a [`BalConfig`] was refused.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ConfigError {
	/// [`BalConfig::max_steps`] is below 1.
	MaxSteps(i32),
	/// [`BalConfig::reward_money`] is on with a
	/// [`BalConfig::money_per_reward`] that is not positive and finite.
	MoneyPerReward(f32),
	/// [`BalConfig::reward_best_score`] and [`BalConfig::reward_money`] are
	/// both on.
	BestScoreWithMoney,
	/// [`BalConfig::reward_deckfix`] is negative or not finite.
	Deckfix(f32),
	/// [`BalConfig::reward_best_score_scale`] is not positive and finite.
	BestScoreScale(f32),
	/// [`BalConfig::reward_win_bonus`] is negative or not finite.
	WinBonus(f32),
	/// [`BalConfig::reward_endless_bonus`] is negative or not finite.
	EndlessBonus(f32),
	/// [`BalConfig::target_frac`] is outside `[0, 1]` or not finite.
	TargetFrac(f32),
	/// [`BalConfig::challenge_frac`] is outside `[0, 1]` or not finite.
	ChallengeFrac(f32),
	/// [`BalConfig::target_sold_penalty`] is negative or not finite.
	TargetSoldPenalty(f32),
	/// [`BalConfig::target_weights`] is not empty and not one finite,
	/// non-negative weight per target joker with a positive sum.
	TargetWeights,
	/// [`BalConfig::target_jokers`] holds this legendary without
	/// [`BalConfig::target_legendary`].
	TargetLegendary(Joker),
	/// A target reward option (named) is not finite, or a penalty is
	/// negative.
	TargetReward(&'static str, f32),
	/// A `joker_filters` list size out of `1..=65536`.
	JokerFilterSels(usize),
	/// With [`BalConfig::boss_gauntlet`], its weights (each, combo) are not
	/// finite and at least 0 with a positive total.
	GauntletWeights(f32, f32),
	/// [`BalConfig::ban_jokers_frac`] is outside `[0, 1]` or not finite.
	BanJokersFrac(f32),
	/// A shop-tilt parameter is out of range or not finite.
	ShopTilt(&'static str, f32),
	/// [`BalConfig::reward_deck_target`] is negative or not finite.
	DeckTargetReward(f32),
	/// [`BalConfig::reward_deck_beta`] is negative or not finite.
	DeckBeta(f32),
	/// With [`BalConfig::reward_deck_beta`] on, [`BalConfig::deck_phi_good`]
	/// is not finite.
	DeckPhiGood(f64),
	/// [`BalConfig::reward_win_hand`] is negative or not finite.
	WinHandReward(f32),
}

impl fmt::Display for ConfigError {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		match self {
			ConfigError::MaxSteps(n) => write!(f, "max_steps must be positive, got {n}"),
			ConfigError::MoneyPerReward(x) => write!(
				f,
				"reward_money needs a positive, finite money_per_reward, got {x}"
			),
			ConfigError::BestScoreWithMoney => {
				f.write_str("reward_best_score and reward_money are exclusive")
			}
			ConfigError::Deckfix(x) => {
				write!(f, "reward_deckfix must be finite and >= 0, got {x}")
			}
			ConfigError::BestScoreScale(x) => {
				write!(f, "reward_best_score_scale must be finite and > 0, got {x}")
			}
			ConfigError::WinBonus(x) => {
				write!(f, "reward_win_bonus must be finite and >= 0, got {x}")
			}
			ConfigError::EndlessBonus(x) => {
				write!(f, "reward_endless_bonus must be finite and >= 0, got {x}")
			}
			ConfigError::TargetFrac(x) => write!(f, "target_frac must be in [0, 1], got {x}"),
			ConfigError::ChallengeFrac(x) => {
				write!(f, "challenge_frac must be in [0, 1], got {x}")
			}
			ConfigError::TargetSoldPenalty(x) => {
				write!(f, "target_sold_penalty must be finite and >= 0, got {x}")
			}
			ConfigError::TargetWeights => f.write_str(
				"target_weights must be empty or one finite weight >= 0 per target joker, not all 0",
			),
			ConfigError::TargetLegendary(j) => write!(
				f,
				"target joker {} is legendary: it needs target_legendary",
				j.key()
			),
			ConfigError::TargetReward(name, x) => {
				write!(f, "{name} must be finite (and >= 0 for a penalty), got {x}")
			}
			ConfigError::JokerFilterSels(n) => {
				write!(f, "joker_filter_sels must be in 1..=65536, got {n}")
			}
			ConfigError::GauntletWeights(each, combo) => write!(
				f,
				"gauntlet_each and gauntlet_combo must be finite and >= 0 with a positive total, got {each} and {combo}"
			),
			ConfigError::BanJokersFrac(x) => {
				write!(f, "ban_jokers_frac must be in [0, 1], got {x}")
			}
			ConfigError::ShopTilt(name, x) => {
				write!(f, "{name} is out of range or not finite, got {x}")
			}
			ConfigError::DeckTargetReward(x) => {
				write!(f, "reward_deck_target must be finite and >= 0, got {x}")
			}
			ConfigError::DeckBeta(x) => {
				write!(f, "reward_deck_beta must be finite and >= 0, got {x}")
			}
			ConfigError::DeckPhiGood(x) => {
				write!(f, "deck_phi_good must be finite, got {x}")
			}
			ConfigError::WinHandReward(x) => {
				write!(f, "reward_win_hand must be finite and >= 0, got {x}")
			}
		}
	}
}

impl Error for ConfigError {}
