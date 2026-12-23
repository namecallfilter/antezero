//! The boss gauntlet ([`BalConfig::boss_gauntlet`]): an episode that
//! reaches the winning ante's boss blind select keeps the game there (the
//! base) and plays six fights in a row, each from the base with its boss
//! set and rerolls blocked: the four showdown bosses other than the game's
//! own and the combo, in an order drawn from a hash of the episode's seed,
//! then the game's own boss last. A fight ends with its blind. Each of the
//! first five (the trial fights) is followed by the next fight from the
//! base, won or lost; the last is the game's own, after which the episode
//! goes on (Endless Mode) or ends as without the gauntlet.

use super::bal_config::BalConfig;
use super::rewards::Rewards;
use super::target::{Target, seed_hash};
use crate::game::{FinalBoss, Game};
use crate::rng::splitmix64;

/// The fights of a gauntlet.
pub(super) const FIGHTS: usize = 6;
/// The columns of [`BalEnv::write_fight_obs`](super::BalEnv::write_fight_obs):
/// the winning ante's boss being fought, one-hot over
/// [`FinalBoss::ALL`], then the fights left after it over 5.
pub const FIGHT_F: usize = FinalBoss::ALL.len() + 1;

/// The salt of the order's hash ("gauntlet").
const ORDER_SALT: u64 = 0x6761_756e_746c_6574;

/// The hash of an episode's seed that orders its gauntlet's fights.
pub(super) fn order_hash(seed: &str) -> u64 {
	seed_hash(seed, ORDER_SALT)
}

/// The order of the fights of a game whose own boss is `natural`, in an
/// episode whose seed has the [`order_hash`] `hash`: the five other final
/// bosses shuffled by it (no draw from the game's random streams), then
/// `natural`.
pub(super) fn fight_order(natural: FinalBoss, hash: u64) -> [FinalBoss; FIGHTS] {
	let mut order = [natural; FIGHTS];
	let mut k = 0;
	for boss in FinalBoss::ALL {
		if boss != natural {
			order[k] = boss;
			k += 1;
		}
	}
	assert_eq!(k, FIGHTS - 1, "the natural boss is a showdown boss");
	let mut h = hash;
	for i in (1..FIGHTS - 1).rev() {
		h = splitmix64(h);
		let n = u64::try_from(i + 1).expect("a fight count fits a u64");
		let j = usize::try_from(h % n).expect("below a fight count");
		order.swap(i, j);
	}
	order
}

/// The weight of beating `boss` in the build score:
/// [`BalConfig::gauntlet_combo`] for the combo,
/// [`BalConfig::gauntlet_each`] for a showdown boss.
pub(super) fn weight(cfg: &BalConfig, boss: FinalBoss) -> f32 {
	if boss == FinalBoss::Combo {
		cfg.gauntlet_combo
	} else {
		cfg.gauntlet_each
	}
}

/// The weights of all six fights added up (the build score of a gauntlet
/// that wins every fight).
pub(super) fn total_weight(cfg: &BalConfig) -> f32 {
	FinalBoss::ALL.iter().map(|&b| weight(cfg, b)).sum()
}

/// A gauntlet in play: its base and where it is.
#[derive(Debug)]
pub(super) struct Gauntlet {
	/// The game at the boss blind select, before any boss was set.
	pub(super) base: Game,
	/// The reward counts at the base (their tally is not restored).
	pub(super) rewards: Rewards,
	/// The target at the base.
	pub(super) target: Target,
	pub(super) order: [FinalBoss; FIGHTS],
	/// The fight in play (`FIGHTS` once the last one is over).
	pub(super) fight: usize,
	/// The weights of the fights won so far.
	pub(super) score: f32,
	/// The steps taken in the trial fights.
	pub(super) trial_steps: i32,
	/// What the source reward of the step that ends a trial fight pays:
	/// the fight's share of the run's win if it was won.
	pub(super) trial_pay: f32,
}

impl Gauntlet {
	/// The boss of the fight in play, if one is.
	pub(super) fn boss(&self) -> Option<FinalBoss> {
		self.order.get(self.fight).copied()
	}

	/// Whether the fight in play is a trial fight (not the game's own boss).
	pub(super) fn in_trial(&self) -> bool {
		self.fight < FIGHTS - 1
	}

	/// Whether the fight in play is the last one, the game's own boss.
	pub(super) fn in_last(&self) -> bool {
		self.fight == FIGHTS - 1
	}

	/// The fights left after the one in play.
	pub(super) fn left(&self) -> usize {
		(FIGHTS - 1).saturating_sub(self.fight)
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn the_order_holds_every_boss_once_with_the_natural_last() {
		for natural in FinalBoss::SHOWDOWNS {
			for seed in ["A", "B", "SEED1234", ""] {
				let order = fight_order(natural, order_hash(seed));
				assert_eq!(order[FIGHTS - 1], natural);
				let mut seen = order.to_vec();
				seen.sort_by_key(|b| FinalBoss::ALL.iter().position(|x| x == b));
				assert_eq!(seen, FinalBoss::ALL.to_vec());
				assert_eq!(
					order,
					fight_order(natural, order_hash(seed)),
					"a function of the seed"
				);
			}
		}
	}

	#[test]
	fn the_order_varies_with_the_seed() {
		let orders: Vec<_> = (0..64)
			.map(|i| fight_order(FinalBoss::Bell, order_hash(&format!("S{i}"))))
			.collect();
		for first in FinalBoss::ALL {
			if first != FinalBoss::Bell {
				assert!(
					orders.iter().any(|o| o[0] == first),
					"{first:?} comes first for some seed"
				);
			}
		}
	}
}
