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
//!
//! # Face-down cards
//!
//! With [`BalConfig::hide_face_down`](super::BalConfig::hide_face_down) the
//! rules see what the player sees: a face-down hand card (The House, The
//! Wheel, The Fish, The Mark) is a card of unknown rank, suit, enhancement,
//! seal and debuff. The triggerable jokers, the legal `TRIGGER_JOKER`
//! actions, the filtered mask and the listed pick sets are then functions of
//! the visible state only (`tests` swaps face-down cards with unseen ones and
//! checks that nothing changes), and they are sound but not complete: an
//! action counts as triggering a joker only if it does so whatever the
//! face-down cards are. Precisely:
//!
//! - A face-down card passes no card test: it is in no rank, suit,
//!   enhancement, seal, face or debuff set, so it never helps an action
//!   count (Castle, Mail-In Rebate, Hit the Road, Faceless Joker, Baron,
//!   Shoot the Moon, Reserved Parking, The Hanged Man's targets, Canio's
//!   destroyed faces, ...). A count of cards still counts it (Square Joker,
//!   Half Joker, Yorick, Trading Card's single discard, Burnt Joker, The
//!   Psychic).
//! - A play holding a face-down card has no known poker hand or scoring
//!   cards: every rule that reads them says no (the hand jokers, the scoring
//!   card jokers, retriggers, Midas Mask, Vampire, Ride the Bus, Obelisk,
//!   To Do List, Card Sharp, Flower Pot, Seeing Double, Superposition,
//!   Séance), and so does every joker under The Eye or The Mouth, whose
//!   debuff depends on the hand. The rules that read only the number of
//!   played cards, the held cards or the game state still apply: the
//!   face-down card is then a kicker.
//! - A held card that is face down may be anything: Blackboard needs every
//!   held card black, so it counts only for plays that leave no face-down
//!   card held (they play it as a kicker, or The Hook discards it); Raised
//!   Fist counts only with no face-down card held (it may be the lowest,
//!   and debuffed); Baron, Shoot the Moon, Reserved Parking and Mime count
//!   only the face-up held cards.
//! - The money and ×mult bounds take the side that keeps the claim true:
//!   Bull and Bootstraps count no money from face-down or unknown scoring
//!   cards, and The Ox as taking the dollars where the hand is unknown;
//!   Vagabond counts every face-down card The Hook discards as paying
//!   Mail-In Rebate, and The Ox as not taking the dollars; a consumable
//!   creator before another takes the slot if it may create. Obelisk's,
//!   Vampire's and Lucky Cat's ×mult is the least the play may leave.
//! - The chance jokers (Oops! All 6s, 8 Ball, Bloodstone, Business Card,
//!   Reserved Parking's money) count only the face-up cards' chances.
//! - While a joker lies face down (The Amber Acorn), no joker is
//!   triggerable and none can join the filter: the jokers' order is hidden,
//!   and every rule reads it.
//!
//! The obs columns of a face-down joker (20 and 21) are then always 0.
//! Without `hide_face_down` the face-down cards are read as they are, as
//! the observation shows them.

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
