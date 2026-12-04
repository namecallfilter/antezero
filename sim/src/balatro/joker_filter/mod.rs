//! Joker-trigger filters ([`BalConfig::joker_filters`](super::BalConfig::joker_filters)).
//!
//! `ACT_TRIGGER_JOKER + i` adds held joker `i` to the episode's **filter**, a
//! set of joker slots. While the filter holds jokers, the next other action,
//! with its cards, must trigger **all** of them (by the rule of
//! `joker::trigger`, the rule behind `target_trigger_reward` and the
//! activation metrics): the mask allows only the actions that can, and a
//! selection verb only the picks that can still end in such a selection.
//! That action clears the filter. Adding joker `i` is legal only if some
//! legal action triggers it together with the jokers already in the filter
//! (a joint test), so the filter never leaves the agent without an action.
//! While the filter holds jokers the jokers cannot be reordered (that would
//! move the slots it names).
//!
//! Per held joker the observation shows whether it is **triggerable** (some
//! legal action at this decision, with some cards, triggers it, with a
//! non-zero chance for the jokers that roll) and whether it is in the
//! filter: columns 20 and 21 of the joker's card row, always 0 otherwise.
//!
//! For the pick masks, the environment lists the pick sets (forced cards
//! left out) that satisfy the filter, each with the selection verbs it is
//! legal for, in the hand context past its first [`HS_CTX`](super::HS_CTX)
//! entries ([`FilterEval::write_ctx`]): a card may be picked next if some
//! listed pick set of the verb holds it and the cards picked so far, and the
//! picks may stop on a listed pick set. The list holds at most
//! [`BalConfig::joker_filter_sels`](super::BalConfig::joker_filter_sels) pick
//! sets, smallest first; past that the filter allows only those (the mask
//! follows the list, so it never allows a verb without picks).
//!
//! The rules are templates over bit sets of hand positions (see `play` and
//! `actions`), not a replay of the action: the search runs over every
//! candidate of a decision (plays and discards of every legal pick set of at
//! most 5 of the first 24 hand cards, the uses of consumables with the
//! targets of The Hanged Man and Cryptid, the sales, the playing cards
//! bought or picked). Without a filter it stops once every held joker is
//! found triggerable. `tests` checks the rules against the game itself
//! (clone, act, read the trigger rule) on every candidate of thousands of
//! random states.
//!
//! What the rules leave out (they say "no" for these):
//!
//! - the effects of the end of the round that a play can bring about by
//!   beating the blind (Golden Joker, Cloud 9, Rocket, Satellite, Delayed
//!   Gratification, Egg, Gift Card, Mr. Bones), which depend on the score;
//! - every phase but the hand, the consumables and the sales: selecting or
//!   skipping a blind (Madness, Ceremonial Dagger, Marble, Burglar,
//!   Riff-Raff, Cartomancer, Chicot, Throwback), rerolls (Flash Card),
//!   skipped packs (Red Card), opened packs (Hallucination), the end of the
//!   shop (Perkeo), the first hand drawn (Certificate);
//! - Hanging Chad's trigger when a scoring card is debuffed (it needs the
//!   first scoring card in play order not debuffed, and the play order is
//!   the pick order, so the rule asks for none debuffed).
//!
//! For several jokers, a play must trigger all of them in one outcome of
//! The Hook's random discards. The rolls (8 Ball, Bloodstone, Glass cards,
//! ...) count as possible for each joker; they may all succeed at once.
//! Under a filter, the observation's triggerable jokers are still those of
//! the whole decision.

mod actions;
mod context;
mod play;
mod possible;
#[cfg(test)]
mod scenarios;
mod search;
#[cfg(test)]
mod tests;

pub(super) use context::Ctx;
#[cfg(test)]
pub(super) use search::PickSet;
pub(super) use search::{FILTER_HDR, FilterEval, evaluate, list_picks, list_spec};
