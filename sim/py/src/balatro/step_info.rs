//! What a step did, as a Python dict: one env's values, or a column per
//! key for many envs.

use numpy::{PyArray1, PyArrayMethods};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use sim::balatro::BalStepInfo;
use sim::game::FinalBoss;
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

/// The episode's target joker's position in `balatro_joker_keys()`, or -1.
fn target_id(s: &BalStepInfo) -> i32 {
	s.target.map_or(-1, num::id)
}

/// The position of `boss` in `balatro_final_bosses()`, or -1.
fn boss_id(boss: Option<FinalBoss>) -> i32 {
	boss.map_or(-1, |b| {
		num::id(
			FinalBoss::ALL
				.iter()
				.position(|&x| x == b)
				.expect("every final boss is in FinalBoss::ALL"),
		)
	})
}

/// The final boss the episode played, or -1.
fn final_boss_id(s: &BalStepInfo) -> i32 {
	boss_id(s.final_boss)
}

/// The boss of the gauntlet fight the step ended, or -1.
fn fight_boss_id(s: &BalStepInfo) -> i32 {
	boss_id(s.fight_boss)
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

/// How a key's value is read from a step, and its type.
#[derive(Clone, Copy)]
enum Field {
	F32(fn(&BalStepInfo) -> f32),
	F64(fn(&BalStepInfo) -> f64),
	I32(fn(&BalStepInfo) -> i32),
	Bool(fn(&BalStepInfo) -> bool),
}

/// Every key but `deck_metrics`, in the order the dicts hold them.
const FIELDS: [(&str, Field); 49] = [
	("reward", Field::F32(|s| s.reward)),
	("terminated", Field::Bool(|s| s.terminated)),
	("truncated", Field::Bool(|s| s.truncated)),
	("won", Field::Bool(|s| s.won)),
	("won_now", Field::Bool(|s| s.won_now)),
	("win01", Field::F32(|s| s.win01)),
	("fight_end", Field::Bool(|s| s.fight_end)),
	("fight_boss", Field::I32(fight_boss_id)),
	("fight_won", Field::Bool(|s| s.fight_won)),
	("gauntlet_score", Field::F32(|s| s.gauntlet_score)),
	("gauntlet_steps", Field::I32(|s| s.gauntlet_steps)),
	("illegal", Field::Bool(|s| s.illegal)),
	("challenge", Field::Bool(|s| s.challenge)),
	("ante", Field::I32(|s| s.ante)),
	("round", Field::I32(|s| s.round)),
	("dollars", Field::I32(|s| s.dollars)),
	("steps", Field::I32(|s| s.steps)),
	("score", Field::F64(|s| s.score)),
	("earned", Field::F32(|s| s.earned)),
	("blinds", Field::I32(|s| s.blinds)),
	("softlocks_avoided", Field::I32(|s| s.softlocks_avoided)),
	("dead_end", Field::Bool(|s| s.dead_end)),
	("reorder_unneeded", Field::Bool(|s| s.reorder_unneeded)),
	("hand_played", Field::I32(hand_played_id)),
	("blue_seals", Field::I32(|s| s.blue_seals)),
	("played_cards", Field::I32(|s| s.played_cards)),
	("played_scoring", Field::I32(|s| s.played_scoring)),
	("blue_held", Field::I32(|s| s.blue_held)),
	("blue_played", Field::I32(|s| s.blue_played)),
	("hs_declared", Field::I32(hs_declared_id)),
	("hand_score", Field::F64(|s| s.hand_score)),
	("deck_drop", Field::F32(|s| s.deck_drop)),
	("deck_shaping", Field::F32(|s| s.deck_shaping)),
	("deck_phi", Field::F32(|s| s.deck_phi)),
	("deck_phi0", Field::F32(|s| s.deck_phi0)),
	("win_hand_bonus", Field::F32(|s| s.win_hand_bonus)),
	("win_hand_hit", Field::Bool(|s| s.win_hand_hit)),
	("round_start", Field::Bool(|s| s.deck_metrics.is_some())),
	("target", Field::I32(target_id)),
	("target_taken", Field::Bool(|s| s.target_taken)),
	("target_sold", Field::Bool(|s| s.target_sold)),
	("target_sold_trig", Field::Bool(|s| s.target_sold_trig)),
	("target_sold_ante", Field::I32(|s| s.target_sold_ante)),
	("target_held", Field::Bool(|s| s.target_held)),
	(
		"target_trigger_antes",
		Field::I32(|s| s.target_trigger_antes),
	),
	("target_reset_antes", Field::I32(|s| s.target_reset_antes)),
	("target_held_antes", Field::I32(|s| s.target_held_antes)),
	("final_boss", Field::I32(final_boss_id)),
	("shop_tilt", Field::Bool(|s| s.shop_tilt)),
];

pub(super) fn step_info_to_dict<'py>(
	py: Python<'py>, s: &BalStepInfo,
) -> PyResult<Bound<'py, PyDict>> {
	let d = PyDict::new(py);
	for (key, field) in FIELDS {
		match field {
			Field::F32(f) => d.set_item(key, f(s)),
			Field::F64(f) => d.set_item(key, f(s)),
			Field::I32(f) => d.set_item(key, f(s)),
			Field::Bool(f) => d.set_item(key, f(s)),
		}?;
	}
	d.set_item("deck_metrics", deck_metrics_row(s))?;
	Ok(d)
}

pub(super) fn infos_vec_to_dict<'py>(
	py: Python<'py>, infos: &[BalStepInfo],
) -> PyResult<Bound<'py, PyDict>> {
	let d = PyDict::new(py);
	for (key, field) in FIELDS {
		match field {
			Field::F32(f) => d.set_item(key, PyArray1::from_iter(py, infos.iter().map(f))),
			Field::F64(f) => d.set_item(key, PyArray1::from_iter(py, infos.iter().map(f))),
			Field::I32(f) => d.set_item(key, PyArray1::from_iter(py, infos.iter().map(f))),
			Field::Bool(f) => d.set_item(key, PyArray1::from_iter(py, infos.iter().map(f))),
		}?;
	}
	let metrics: Vec<f32> = infos.iter().flat_map(deck_metrics_row).collect();
	d.set_item(
		"deck_metrics",
		PyArray1::from_vec(py, metrics).reshape([infos.len(), DECK_METRICS])?,
	)?;
	Ok(d)
}
