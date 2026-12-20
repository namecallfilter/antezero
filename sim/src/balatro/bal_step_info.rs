//! What a step did.

use super::deck_metrics::DeckMetrics;
use super::hand_eval::{sel_ctx, sel_eval};
use crate::card::CardMask;
use crate::data::{HandType, Seal};
use crate::game::{Areas, FinalBoss};
use crate::num;

/// What a step did, see [`BalEnv::step_select`](super::BalEnv::step_select).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BalStepInfo {
	/// The reward of the step, as the [`BalConfig`](super::BalConfig) rewards add up.
	pub reward: f32,
	/// The episode is over: the run was won, lost or got stuck.
	pub terminated: bool,
	/// The episode reached [`BalConfig::max_steps`](super::BalConfig::max_steps) without ending.
	pub truncated: bool,
	/// The run was won (on a terminal step).
	pub won: bool,
	/// This step won the run: the terminal step that sets `won` without
	/// Endless Mode, or the step that beat the ante-8 boss and went on into
	/// Endless Mode (whose terminal step does not set it). At most one step
	/// of an episode sets it.
	pub won_now: bool,
	/// What the step pays in the run's 0/1 win: 1 on the step that sets
	/// [`won_now`](Self::won_now); with
	/// [`BalConfig::boss_gauntlet`](super::BalConfig::boss_gauntlet), the
	/// share (weight over the weights' total) of each gauntlet fight won,
	/// on the step that wins it. 0 otherwise.
	pub win01: f32,
	/// The step ended one of the gauntlet's first five fights, and the next
	/// fight starts from the base: nothing the step did reaches past it.
	pub fight_end: bool,
	/// On the step that ends a gauntlet fight (the last one too: the step
	/// that wins the run or loses it there), its boss; `None` otherwise.
	pub fight_boss: Option<FinalBoss>,
	/// Whether the fight of [`fight_boss`](Self::fight_boss) was won.
	pub fight_won: bool,
	/// On the step that ends a gauntlet's last fight: the weights of the
	/// fights it won (its build score); 0 otherwise.
	pub gauntlet_score: f32,
	/// On that step: the steps taken in the gauntlet's first five fights.
	pub gauntlet_steps: i32,
	/// The action or its cards were not allowed, and the game did not
	/// change.
	pub illegal: bool,
	/// The game is a challenge run.
	pub challenge: bool,
	/// The ante after the step.
	pub ante: i32,
	/// The round after the step.
	pub round: i32,
	/// The money after the step, in whole dollars. Negative in debt.
	pub dollars: i32,
	/// The steps of the episode so far, illegal ones included.
	pub steps: i32,
	/// On a terminal step, the chips scored in the run's last round (in the
	/// round that won it, if the run was then lost in Endless Mode); 0 on
	/// any other step.
	pub score: f64,
	/// The dollars the step earned. Spending does not count, and a sale
	/// counts only what the card's sell value had gained.
	pub earned: f32,
	/// The blinds the step beat.
	pub blinds: i32,
	/// The step reordered the jokers where their order cannot change what
	/// the next action does: a reorder
	/// [`BalConfig::reorder_mask`](super::BalConfig::reorder_mask) masks.
	pub reorder_unneeded: bool,
	/// The pack skips of the step that only
	/// [`BalConfig::disable_softlocks`](super::BalConfig::disable_softlocks) allowed.
	pub softlocks_avoided: i32,
	/// The run ended because no action was left, or none that leaves a pack.
	pub dead_end: bool,
	/// The poker hand the step played, as the game named it.
	pub hand_played: Option<HandType>,
	/// The Blue Seals in the deck after the step.
	pub blue_seals: i32,
	/// The number of cards the step played; 0 if it played no hand, like the
	/// three counts below.
	pub played_cards: i32,
	/// How many of the played cards score.
	pub played_scoring: i32,
	/// The Blue Seal cards that were in the hand before the play.
	pub blue_held: i32,
	/// How many of those were played.
	pub blue_played: i32,
	/// The hand a play declared: its position in `HandType::ALL`, or 12 for
	/// [`ACT_PLAY`](super::ACT_PLAY).
	pub hs_declared: Option<usize>,
	/// The score of the hand the step played; 0 if it played none.
	pub hand_score: f64,
	/// The bits of card entropy by which the deck fell below the episode's
	/// lowest at a round start this step, paid or not; 0 otherwise.
	pub deck_drop: f32,
	/// The deck's metrics if a round started this step (its first hand was
	/// drawn).
	pub deck_metrics: Option<DeckMetrics>,
	/// The win-kept deck shaping
	/// ([`BalConfig::reward_deck_beta`](super::BalConfig::reward_deck_beta))
	/// this step paid, part of [`reward`](Self::reward): a round start's
	/// `β ΔΦ̂`, or a lost episode's `-β Φ̂_last`.
	pub deck_shaping: f32,
	/// The episode's normalised deck potential `Φ̂` at its last round start
	/// (its starting deck's before one); 0 with the shaping off.
	pub deck_phi: f32,
	/// The episode's starting deck's `Φ̂_0`; 0 with the shaping off.
	pub deck_phi0: f32,
	/// Bonus paid on winning the run when majority of the winning round's
	/// scored points came from [`BalConfig::win_hand_target`](super::BalConfig::win_hand_target),
	/// part of [`reward`](Self::reward); 0 otherwise.
	pub win_hand_bonus: f32,
	/// Whether this step won the run (or a gauntlet fight) with strictly more
	/// than half of the winning round's scored points from
	/// [`BalConfig::win_hand_target`](super::BalConfig::win_hand_target).
	pub win_hand_hit: bool,
	/// The episode's target joker, its position in
	/// [`jokers_by_key`](super::jokers_by_key); `None` for an untargeted
	/// episode.
	pub target: Option<usize>,
	/// The target has been owned this episode.
	pub target_taken: bool,
	/// The target has been sold this episode.
	pub target_sold: bool,
	/// The target's first sale this episode fired its sell ability (the
	/// sale [`TargetSellMode::Trigger`](super::TargetSellMode::Trigger)
	/// pays), whatever the sell mode; metric only.
	pub target_sold_trig: bool,
	/// The ante of the target's first sale this episode, 0 if unsold;
	/// metric only.
	pub target_sold_ante: i32,
	/// The target is among the jokers after the step.
	pub target_held: bool,
	/// The antes of the episode so far counted as triggered by the target
	/// (see the `target` module): the antes closed, by a change of the ante
	/// or the episode's end.
	pub target_trigger_antes: i32,
	/// The antes of the episode so far counted as reset (the target's built
	/// value reset by the player's choice, see the `target` module), closed
	/// as for [`target_trigger_antes`](Self::target_trigger_antes).
	pub target_reset_antes: i32,
	/// The antes of the episode so far in which the target was held (among
	/// the jokers after some step of the ante) or triggered, closed as for
	/// [`target_trigger_antes`](Self::target_trigger_antes).
	pub target_held_antes: i32,
	/// With [`BalConfig::boss_forks`](super::BalConfig::boss_forks), on a
	/// terminal or truncated step: the winning ante's boss the episode played
	/// (after any reroll), as its blind was set; `None` if it never set it.
	pub final_boss: Option<FinalBoss>,
	/// The episode is a new run with the shop tilt (bans, boosts or
	/// perishable odds, [`BalConfig::ban_jokers_frac`](super::BalConfig::ban_jokers_frac))
	/// on; metric only.
	pub shop_tilt: bool,
}

impl BalStepInfo {
	/// Writes the counts of a play of the hand cards `mask` that declares hand
	/// `ht`, taken from `areas` before the play.
	pub(super) fn record_play(&mut self, areas: &Areas, mask: CardMask, ht: usize) {
		let x = sel_ctx(areas);
		let bits = mask.bits();
		let n_played = mask.len();
		self.played_cards = num::id(n_played);
		let scoring = sel_eval(&x, bits, n_played);
		self.played_scoring = scoring.count_ones().cast_signed();
		for (i, pc) in areas.hand.cards.iter().take(x.nh).enumerate() {
			if pc.seal == Some(Seal::Blue) {
				self.blue_held += 1;
				self.blue_played += i32::from(mask.contains(i));
			}
		}
		self.hs_declared = Some(ht);
	}
}
