//! Exact draw probabilities of poker hands from a scan of the deck: the
//! chance that one round's draw holds a hand type (its "reach"), and the
//! expected number of Straights it holds.

mod hand_reach;
mod reach;
mod straight_count;

pub use self::hand_reach::{hand_reach, top_rank_reach};
pub use self::straight_count::straight_count;
