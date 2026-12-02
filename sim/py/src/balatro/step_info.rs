//! What a step did, as a Python dict: one env's values, or a column per
//! key for many envs.

use numpy::{PyArray1, PyArrayMethods};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use sim::balatro::BalStepInfo;
use sim::num;

/// The width of a `deck_metrics` row.
const DECK_METRICS: usize = 5;

/// The played hand's position in `balatro_hands()`, or -1.
fn hand_played_id(s: &BalStepInfo) -> i32 {
	s.hand_played.map_or(-1, |h| num::id(h.index()))
}

/// The declared hand, or -1.
fn hs_declared_id(s: &BalStepInfo) -> i32 {
	s.hs_declared.map_or(-1, num::id)
}

/// The deck's rank, suit and card entropy, its unreachable cards and its
/// size at a round start; all 0 on any other step.
fn deck_metrics_row(s: &BalStepInfo) -> [f32; DECK_METRICS] {
	s.deck_metrics.map_or([0.0; DECK_METRICS], |m| {
		[
			num::feat(m.rank_entropy),
			num::feat(m.suit_entropy),
			num::feat(m.idol_entropy),
			num::feat(m.unreachable),
			num::feat(num::float(m.cards)),
		]
	})
}

pub(super) fn step_info_to_dict<'py>(
	py: Python<'py>, s: &BalStepInfo,
) -> PyResult<Bound<'py, PyDict>> {
	let d = PyDict::new(py);
	d.set_item("reward", s.reward)?;
	d.set_item("terminated", s.terminated)?;
	d.set_item("truncated", s.truncated)?;
	d.set_item("won", s.won)?;
	d.set_item("illegal", s.illegal)?;
	d.set_item("ante", s.ante)?;
	d.set_item("round", s.round)?;
	d.set_item("dollars", s.dollars)?;
	d.set_item("steps", s.steps)?;
	d.set_item("score", s.score)?;
	d.set_item("earned", s.earned)?;
	d.set_item("blinds", s.blinds)?;
	d.set_item("softlocks_avoided", s.softlocks_avoided)?;
	d.set_item("dead_end", s.dead_end)?;
	d.set_item("hand_played", hand_played_id(s))?;
	d.set_item("blue_seals", s.blue_seals)?;
	d.set_item("played_cards", s.played_cards)?;
	d.set_item("played_scoring", s.played_scoring)?;
	d.set_item("blue_held", s.blue_held)?;
	d.set_item("blue_played", s.blue_played)?;
	d.set_item("hs_declared", hs_declared_id(s))?;
	d.set_item("hand_score", s.hand_score)?;
	d.set_item("deck_drop", s.deck_drop)?;
	d.set_item("round_start", s.deck_metrics.is_some())?;
	d.set_item("deck_metrics", deck_metrics_row(s))?;
	Ok(d)
}

pub(super) fn infos_vec_to_dict<'py>(
	py: Python<'py>, infos: &[BalStepInfo],
) -> PyResult<Bound<'py, PyDict>> {
	let d = PyDict::new(py);
	let f32_col = |f: fn(&BalStepInfo) -> f32| PyArray1::from_iter(py, infos.iter().map(f));
	let f64_col = |f: fn(&BalStepInfo) -> f64| PyArray1::from_iter(py, infos.iter().map(f));
	let i32_col = |f: fn(&BalStepInfo) -> i32| PyArray1::from_iter(py, infos.iter().map(f));
	let u8_col = |f: fn(&BalStepInfo) -> u8| PyArray1::from_iter(py, infos.iter().map(f));
	let bool_col = |f: fn(&BalStepInfo) -> bool| PyArray1::from_iter(py, infos.iter().map(f));

	d.set_item("reward", f32_col(|s| s.reward))?;
	d.set_item("terminated", bool_col(|s| s.terminated))?;
	d.set_item("truncated", bool_col(|s| s.truncated))?;
	d.set_item("won", u8_col(|s| u8::from(s.won)))?;
	d.set_item("illegal", u8_col(|s| u8::from(s.illegal)))?;
	d.set_item("ante", i32_col(|s| s.ante))?;
	d.set_item("round", i32_col(|s| s.round))?;
	d.set_item("dollars", i32_col(|s| s.dollars))?;
	d.set_item("steps", i32_col(|s| s.steps))?;
	d.set_item("score", f64_col(|s| s.score))?;
	d.set_item("earned", f32_col(|s| s.earned))?;
	d.set_item("blinds", i32_col(|s| s.blinds))?;
	d.set_item("softlocks_avoided", i32_col(|s| s.softlocks_avoided))?;
	d.set_item("dead_end", i32_col(|s| i32::from(s.dead_end)))?;
	d.set_item("hand_played", i32_col(hand_played_id))?;
	d.set_item("blue_seals", i32_col(|s| s.blue_seals))?;
	d.set_item("played_cards", i32_col(|s| s.played_cards))?;
	d.set_item("played_scoring", i32_col(|s| s.played_scoring))?;
	d.set_item("blue_held", i32_col(|s| s.blue_held))?;
	d.set_item("blue_played", i32_col(|s| s.blue_played))?;
	d.set_item("hs_declared", i32_col(hs_declared_id))?;
	d.set_item("hand_score", f64_col(|s| s.hand_score))?;
	d.set_item("deck_drop", f32_col(|s| s.deck_drop))?;
	d.set_item(
		"round_start",
		u8_col(|s| u8::from(s.deck_metrics.is_some())),
	)?;
	let metrics: Vec<f32> = infos.iter().flat_map(deck_metrics_row).collect();
	d.set_item(
		"deck_metrics",
		PyArray1::from_vec(py, metrics).reshape([infos.len(), DECK_METRICS])?,
	)?;
	Ok(d)
}
