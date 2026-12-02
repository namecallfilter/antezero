//! Hashes and generators for arbitrary, repeatable choices; never the game's
//! own randomness.

use crate::num;

/// FNV-1a's 64-bit offset basis, the hash of nothing.
pub const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;

/// One FNV-1a step: `h` with `x` folded in.
#[inline]
#[must_use]
pub fn fnv1a(h: u64, x: u64) -> u64 {
	(h ^ x).wrapping_mul(0x0000_0100_0000_01b3)
}

/// `SplitMix64`'s increment, the odd integer nearest 2^64 over the golden ratio.
pub const SPLITMIX_GAMMA: u64 = 0x9e37_79b9_7f4a_7c15;

/// One `SplitMix64` output for the state `n`: a well spread hash of `n`, for
/// arbitrary, repeatable choices like [`Xorshift`]'s. Never the game's own
/// randomness.
#[must_use]
pub fn splitmix64(n: u64) -> u64 {
	let mut z = n.wrapping_add(SPLITMIX_GAMMA);
	z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
	z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
	z ^ (z >> 31)
}

/// Shuffles `v` (Fisher-Yates) with the `SplitMix64` outputs that follow
/// `seed`: an arbitrary, repeatable order, never the game's own randomness.
pub(crate) fn splitmix_shuffle<T>(v: &mut [T], mut seed: u64) {
	for i in (1..v.len()).rev() {
		let z = splitmix64(seed);
		seed = seed.wrapping_add(SPLITMIX_GAMMA);
		v.swap(i, num::pick(z, i + 1));
	}
}

/// A xorshift64 generator for arbitrary, repeatable choices: the policies
/// of tests, benchmarks and rollouts. Never the game's own randomness.
#[derive(Clone, Debug)]
pub struct Xorshift(u64);

impl Xorshift {
	/// A generator started from `seed` made odd: a zero state would stay
	/// zero, so every draw would be zero.
	#[must_use]
	pub fn new(seed: u64) -> Xorshift {
		Xorshift(seed | 1)
	}

	pub fn next_u64(&mut self) -> u64 {
		let mut x = self.0;
		x ^= x << 13;
		x ^= x >> 7;
		x ^= x << 17;
		self.0 = x;
		x
	}

	/// An index below `n`.
	///
	/// # Panics
	///
	/// If `n` is 0.
	pub fn below(&mut self, n: usize) -> usize {
		num::pick(self.next_u64(), n)
	}

	/// `true` with probability `p`.
	#[expect(
		clippy::cast_precision_loss,
		reason = "the draw is shifted below 2^53 and 2^53 is a power of two, so both casts are exact"
	)]
	pub fn chance(&mut self, p: f64) -> bool {
		((self.next_u64() >> 11) as f64 / (1u64 << 53) as f64) < p
	}
}
