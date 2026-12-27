//! The functions that describe the layout of `BalatroCoreEnv`'s
//! observation and info.

use numpy::{PyArray1, PyArray2, PyArrayMethods};
use pyo3::prelude::*;
use sim::balatro::{self, BOSS_BLINDS, OBS_GROUPS, boss_ids, state_edit};
use sim::data::HandType;
use sim::game::FinalBoss;

/// Which sets of ranks hold a straight, as an int32 array `(4, 8192)`. The
/// row is `2 * four_fingers + shortcut`, and the column is a set of ranks
/// with bit `r - 2` for rank id `r` (2 to 14, the Ace). An entry is 0 if the
/// set holds no straight; otherwise bit 15 is set and the low 13 bits are
/// the ranks of the straight.
#[pyfunction]
pub(crate) fn balatro_straight_lut(py: Python<'_>) -> PyResult<Bound<'_, PyArray2<i32>>> {
	let lut = balatro::straight_lut();
	let entries = lut.as_flattened().iter().map(|&entry| i32::from(entry));
	PyArray1::from_iter(py, entries).reshape([lut.len(), lut[0].len()])
}

/// The keys of the final bosses, in the order of the step info's
/// `final_boss`: the five showdown bosses (`bl_final_acorn`, ...), then
/// `combo`, Violet Vessel with the effects of Cerulean Bell, Crimson Heart
/// and Verdant Leaf stacked on it (see `BalatroCoreVecEnv.fork_boss`).
#[pyfunction]
pub(crate) fn balatro_final_bosses() -> Vec<&'static str> {
	FinalBoss::ALL.map(FinalBoss::key).to_vec()
}

/// The observation feature ids (`blind_id + 1`) of the 28 boss blinds in the
/// order of `boss_obs_into` / `boss_obs_all`, matching the policy's `self.boss`
/// embedding table.
#[pyfunction]
pub(crate) fn balatro_boss_ids() -> Vec<usize> {
	boss_ids().to_vec()
}

/// The keys of the 28 boss blinds in the order of `boss_obs_into` /
/// `boss_obs_all` (alphabetical).
#[pyfunction]
pub(crate) fn balatro_boss_keys() -> Vec<&'static str> {
	BOSS_BLINDS.iter().map(|b| b.key()).collect()
}

/// The layout of the observation: `(groups, size)`, where `groups` lists
/// `(name, offset, rows, columns)` for each group in order (it holds
/// `rows * columns` floats from `offset` on) and `size` is the length of the
/// observation, 8283.
///
/// The groups `stickers`, `hand_target`, `bounty` and `target_rlb` belong to
/// training options of `RLBalatro` that are not implemented, and are always
/// 0. The last group, `target` (one column), is the episode's target joker
/// in the encoding of a card row's `center_id` column, 0 for none.
#[pyfunction]
pub(crate) fn balatro_obs_layout() -> (Vec<(&'static str, usize, usize, usize)>, usize) {
	let mut groups = Vec::with_capacity(OBS_GROUPS.len());
	let mut off = 0usize;
	for group in OBS_GROUPS {
		groups.push((group.name, off, group.rows, group.columns));
		off += group.rows * group.columns;
	}
	(groups, off)
}

/// The keys of the 150 jokers in the order the observation numbers them
/// (alphabetical).
#[pyfunction]
pub(crate) fn balatro_joker_keys() -> Vec<&'static str> {
	balatro::jokers_by_key().iter().map(|j| j.key()).collect()
}

/// The keys of the default target jokers: the 145 non-legendary jokers,
/// which Buffoon packs can hold, plus the 5 legendaries with `legendary`
/// (the pool of `target_legendary`), in alphabetical order.
#[pyfunction]
#[pyo3(signature = (legendary = false))]
pub(crate) fn balatro_default_target_jokers(legendary: bool) -> Vec<&'static str> {
	balatro::target_pool(legendary)
		.iter()
		.map(|j| j.key())
		.collect()
}

/// The keys of the 32 vouchers in the order of the owned-voucher flags of
/// the `round_ctx` group (alphabetical).
#[pyfunction]
pub(crate) fn balatro_voucher_keys() -> Vec<&'static str> {
	balatro::vouchers_by_key().iter().map(|v| v.key()).collect()
}

/// The names of the 12 poker hands, from "Flush Five" to "High Card": the
/// order of the `hand_levels` group and of the hands in a step's info.
#[pyfunction]
pub(crate) fn balatro_hands() -> Vec<&'static str> {
	HandType::ALL.iter().map(|h| h.name()).collect()
}

/// The jokers with a better direction for their counter, as `(key, ability
/// field, step, cap or None)` (see `sim::balatro::state_edit`).
#[pyfunction]
pub(crate) fn scaling_jokers() -> Vec<(&'static str, &'static str, f64, Option<f64>)> {
	state_edit::SCALING_JOKERS
		.into_iter()
		.map(|j| {
			let s = state_edit::scaling(j).expect("every SCALING_JOKERS entry has a scaling");
			(j.key(), s.field.name(), s.step, s.cap)
		})
		.collect()
}
