//! Python arguments checked into simulator values.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use sim::data::Back;
use sim::obs::{self, OpOptions};
use sim::{Challenge, Stake, UnknownChallenge};

/// The back with the key `key`.
///
/// # Errors
///
/// Returns a `ValueError` for an unknown key or a back that needs challenge
/// rules.
pub(crate) fn parse_back(key: &str) -> PyResult<Back> {
	match Back::from_key(key) {
		Some(b) if b.is_simulated() => Ok(b),
		Some(_) => Err(PyValueError::new_err(format!(
			"{key} needs challenge rules, which are not simulated"
		))),
		None => Err(PyValueError::new_err(format!("unknown back {key:?}"))),
	}
}

/// The challenge named `name` (`"jokerless"` or its id `"c_jokerless_1"`),
/// `None` for `"none"` or `""`.
///
/// # Errors
///
/// Returns a `ValueError` for any other name.
pub(crate) fn parse_challenge(name: &str) -> PyResult<Option<Challenge>> {
	match name {
		"" | "none" => Ok(None),
		_ => name
			.parse()
			.map(Some)
			.map_err(|e: UnknownChallenge| PyValueError::new_err(e.to_string())),
	}
}

/// The stake with the number `stake`.
///
/// # Errors
///
/// Returns a `ValueError` for a number that is not a stake (1 to 8).
pub(crate) fn parse_stake(stake: u8) -> PyResult<Stake> {
	Stake::try_from(stake).map_err(|e| PyValueError::new_err(e.to_string()))
}

/// The back with the key `deck` and the stake with the number `stake`.
///
/// # Errors
///
/// Returns a `ValueError` for an unknown deck, then for an unknown stake.
pub(crate) fn parse_deck(deck: &str, stake: u8) -> PyResult<(Back, Stake)> {
	Ok((parse_back(deck)?, parse_stake(stake)?))
}

/// `options`, checked.
///
/// # Errors
///
/// Returns a `ValueError` if `candidates` is more than
/// `obs::MAX_CANDIDATES`.
pub(crate) fn op_options(options: OpOptions) -> PyResult<OpOptions> {
	if options.candidates > obs::MAX_CANDIDATES {
		return Err(PyValueError::new_err(format!(
			"play_candidates must be at most {}, got {}",
			obs::MAX_CANDIDATES,
			options.candidates
		)));
	}
	Ok(options)
}

/// Element `i` of `xs`.
///
/// # Errors
///
/// Returns a `ValueError` if `xs` has no element `i`.
pub(crate) fn at<T>(xs: &[T], i: usize) -> PyResult<&T> {
	xs.get(i)
		.ok_or_else(|| PyValueError::new_err("index out of range"))
}

/// Element `i` of `xs`, for writing.
///
/// # Errors
///
/// Returns a `ValueError` if `xs` has no element `i`.
pub(crate) fn at_mut<T>(xs: &mut [T], i: usize) -> PyResult<&mut T> {
	xs.get_mut(i)
		.ok_or_else(|| PyValueError::new_err("index out of range"))
}
