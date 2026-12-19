//! Exact draw probabilities of poker hands from a scan of the deck: the
//! chance that one round's draw holds a hand type (its "reach").

mod hand_reach;
mod reach;

pub use self::hand_reach::hand_reach;
