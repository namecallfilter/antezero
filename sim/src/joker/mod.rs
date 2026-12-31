//! Joker calculation (`Card:calculate_joker`), Blueprint/Brainstorm copying,
//! scoring effects, and lifecycle events.

mod calculate;
mod card_scoring;
mod derived;
mod effect;
mod event;
mod lifecycle;
mod order_role;
mod scoring;
mod trigger;

pub(crate) use calculate::{calc_joker, calc_jokers, calc_scoring};
pub(crate) use derived::update_derived;
pub(crate) use effect::{
	CardArea, Discarded, Effect, LifecycleCtx, Scoring, ScoringCtx, buffer_dollars, effect_status,
	queue_consumable,
};
pub(crate) use event::{JokerEvent, run_event};
pub(crate) use order_role::{BlindAct, Money, Op, OrderRole, Pass, Special, order_role};
pub(crate) use trigger::{hand_rule_trigger, oops_roll};
pub use trigger::{JokerBits, PASSIVE as PASSIVE_JOKERS, Watch, is_passive};
