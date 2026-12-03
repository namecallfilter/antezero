//! Bit-exact reimplementation of Balatro's randomness.
//!
//! Balatro (LÖVE / `LuaJIT` 2.1) derives every random decision from named
//! streams: `pseudoseed(key)` advances a per-key float state and the result is
//! fed to `math.randomseed`, after which `math.random` draws from `LuaJIT`'s
//! Tausworthe (TW223) generator. Reproducing both layers exactly is what makes
//! seeds behave identically to the real game.
//!
//! Stream states live in one flat table, so snapshotting the RNG is a single
//! contiguous copy (see [`PseudoRandom`]).

mod hash;
mod lua;
mod stream;
mod trace;

pub(crate) use hash::splitmix_shuffle;
pub use hash::{FNV_OFFSET_BASIS, SPLITMIX_GAMMA, Xorshift, fnv1a, splitmix64};
pub use lua::{LuaRandom, lua_mod, lua_pow, pseudohash, round13, shuffle};
pub use stream::{Key, PseudoRandom};
pub(crate) use trace::trace;
