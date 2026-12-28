//! A native implementation of `RLBalatro`'s lean-actions environment: 152
//! discrete actions, 32 of them selection verbs that take cards, plays that
//! declare their poker hand, steps without a decision taken by the
//! environment itself, episodes that start from recorded games, and its
//! observation of 8283 floats.

mod action_ids;
mod activation;
mod bal_config;
mod bal_env;
mod bal_step_info;
mod deck_metrics;
mod deck_potential;
mod gauntlet;
mod hand_eval;
mod ids;
mod joker_filter;
mod legal;
mod obs;
mod order_mask;
mod privileged;
mod rewards;
mod script;
pub mod state_edit;
mod target;

pub use self::action_ids::*;
pub use self::activation::{ActivationCounts, N_JOKERS};
pub use self::bal_config::{
	BalConfig, ConfigError, ExpertSchedule, TargetSellMode, WinHandTarget,
};
pub use self::bal_env::BalEnv;
pub use self::bal_step_info::BalStepInfo;
pub use self::deck_metrics::{
	BaseRound, DeckMetrics, DeckTarget, base_round, deck_metrics, deck_target_score,
	deck_target_vanilla,
};
pub use self::deck_potential::{hand_reach, top_rank_reach};
pub use self::gauntlet::FIGHT_F;
pub use self::hand_eval::{HS_CTX, Picks, straight_lut};
pub use self::ids::{jokers_by_key, vouchers_by_key};
pub use self::legal::SelSpec;
pub use self::obs::{
	BOSS_BLINDS, BOSS_OBS_F, BOSS_SLOT_F, DECK_RANK_F, DECK_RANK_OBS_F, HCTX_FORCED, N_BOSSES,
	N_DECK_RANKS, N_RULES, OBS_GROUPS, OBS_SIZE, ObsGroup, RULE_OBS_F, RULE_SLOT_F, SEL_F,
	boss_ids,
};
pub use self::privileged::{PRIV_DRAW, PRIV_SCALAR_F, PRIV_SIZE};
pub use self::script::{
	Refusal, ScriptError, StartPoint, is_script_seed, load_starts, replay_until,
};
pub use self::target::{
	default_target_jokers, is_legendary, parse_target_jokers, target_pool, target_weights_for,
};
pub use crate::joker::{PASSIVE_JOKERS, is_passive};
