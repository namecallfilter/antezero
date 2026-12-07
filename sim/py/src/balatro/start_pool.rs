//! `StartPool`: start points replayed from `.bal` scripts, and the deck
//! stats of a game.

use std::sync::Arc;

use numpy::{PyArray1, PyArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use sim::balatro::state_edit::{self, StateEdit};
use sim::balatro::{StartPoint, load_starts};
use sim::game::{Game, State};
use sim::{Card, HandType, num};

/// The dict of `BalatroCoreEnv.deck_stats` for `g`.
pub(super) fn deck_stats_dict<'py>(py: Python<'py>, g: &Game) -> PyResult<Bound<'py, PyDict>> {
	let a = &g.areas;
	let rows: Vec<u8> = a
		.deck
		.iter()
		.chain(&a.hand.cards)
		.chain(&a.play)
		.chain(&a.discard)
		.flat_map(|c| {
			[
				c.rank.id(),
				num::byte(c.suit.index()),
				num::byte(c.enhancement.index()),
			]
		})
		.collect();
	let n = rows.len() / 3;
	let kinds = |cs: &[Card]| {
		cs.iter()
			.map(|c| format!("{:?}", c.kind))
			.collect::<Vec<_>>()
	};
	let d = PyDict::new(py);
	d.set_item("cards", PyArray1::from_vec(py, rows).reshape([n, 3])?)?;
	d.set_item("n_deck", a.deck.len())?;
	d.set_item("n_hand", a.hand.cards.len())?;
	d.set_item("hand_size", a.hand.limit.limit)?;
	d.set_item("hands_left", g.round.hands_left)?;
	d.set_item("discards_left", g.round.discards_left)?;
	d.set_item("hands_played", g.round.hands_played)?;
	d.set_item("discards_used", g.round.discards_used)?;
	d.set_item("selecting_hand", g.flow.state == State::SelectingHand)?;
	d.set_item("ante", g.run.ante)?;
	d.set_item("round", g.run.round)?;
	d.set_item("n_consumables", a.consumables.len())?;
	d.set_item("consumables", kinds(&a.consumables))?;
	d.set_item("dollars", g.run.dollars)?;
	d.set_item("n_jokers", a.jokers.len())?;
	d.set_item("jokers", kinds(&a.jokers))?;
	Ok(d)
}

/// Start points for `BalatroCoreEnv.set_start` and
/// `BalatroCoreVecEnv.set_start`: games replayed from `.bal` scripts up to a
/// chosen action. Its ids count from 0 in the order the points were added.
#[pyclass(name = "StartPool", module = "antezero_sim")]
#[derive(Default)]
pub(crate) struct PyStartPool {
	pts: Vec<Arc<StartPoint>>,
}

#[pymethods]
impl PyStartPool {
	#[new]
	fn new() -> PyStartPool {
		PyStartPool::default()
	}

	/// The number of start points.
	fn __len__(&self) -> usize {
		self.pts.len()
	}

	/// Replays the `.bal` script and adds the game after each action count
	/// of `ks` as a start point. Returns the ids of the new points, in the
	/// order of `ks`.
	///
	/// Raises `ValueError`, and adds no point, if the script does not give a
	/// start point for every count: its header or a line is not of the
	/// format, a line is not legal in the game, it has fewer lines than a
	/// count, or the run is over at a count. A count below 0 is refused too.
	#[expect(
		clippy::needless_pass_by_value,
		reason = "PyO3 extracts a Python list argument as a Vec by value"
	)]
	fn add(&mut self, py: Python<'_>, script: &str, ks: Vec<i32>) -> PyResult<Vec<i32>> {
		let steps: Vec<usize> = ks
			.iter()
			.map(|&k| usize::try_from(k))
			.collect::<Result<_, _>>()
			.map_err(|_| PyValueError::new_err("ks must not hold a negative action count"))?;
		let points = py
			.detach(|| load_starts(script, &steps))
			.map_err(|e| PyValueError::new_err(e.to_string()))?;
		let first = self.pts.len();
		self.pts
			.extend(points.into_iter().zip(first..).map(|(mut point, id)| {
				point.id = Some(num::id(id));
				Arc::new(point)
			}));
		Ok((first..self.pts.len()).map(num::id).collect())
	}

	/// The script that leads to start point `id`: the header line and the
	/// action lines. Raises `ValueError` for an id the pool does not hold.
	fn script(&self, id: i32) -> PyResult<&str> {
		Ok(&point_of(self, id)?.script)
	}

	/// Point `id`'s deck and round counters (see `BalatroCoreEnv.deck_stats`).
	/// Raises `ValueError` for an id the pool does not hold.
	fn deck_stats<'py>(&self, py: Python<'py>, id: i32) -> PyResult<Bound<'py, PyDict>> {
		deck_stats_dict(py, &point_of(self, id)?.game)
	}

	/// The point's state as the real game would dump it (JSON, the shape of
	/// the mod's `az_state`). Raises `ValueError` for an id the pool does not
	/// hold.
	fn state_json(&self, id: i32) -> PyResult<String> {
		Ok(point_of(self, id)?.game.to_dump().to_string())
	}

	/// Adds a copy of point `id` with `dollars` more money (above 0) and
	/// returns the new point's id (see `sim::balatro::state_edit`).
	///
	/// Raises `ValueError` for an id the pool does not hold or an edit that
	/// does not apply; no point is added then.
	fn edit_money(&mut self, id: i32, dollars: f64) -> PyResult<i32> {
		add_edited(self, id, StateEdit::Money { dollars })
	}

	/// Adds a copy of point `id` whose joker in slot `slot` (from 0) is
	/// `steps` scaling steps further in its better direction, and returns
	/// the new point's id (see `scaling_jokers`).
	///
	/// Raises `ValueError` for an id the pool does not hold or an edit that
	/// does not apply; no point is added then.
	fn edit_scaling(&mut self, id: i32, slot: usize, steps: u32) -> PyResult<i32> {
		add_edited(self, id, StateEdit::Scaling { slot, steps })
	}

	/// Adds a copy of point `id` with one more level of the poker hand named
	/// `hand` (e.g. `"Flush"`) and returns the new point's id.
	///
	/// Raises `ValueError` for an id the pool does not hold, an unknown hand
	/// name, or an edit that does not apply; no point is added then.
	fn edit_hand_level(&mut self, id: i32, hand: &str) -> PyResult<i32> {
		let hand = HandType::ALL
			.into_iter()
			.find(|h| h.name() == hand)
			.ok_or_else(|| PyValueError::new_err(format!("no poker hand is named {hand:?}")))?;
		add_edited(self, id, StateEdit::HandLevel { hand })
	}
}

/// Adds a copy of `pool`'s point `id` with `edit` applied. Its script is the
/// original's with a comment line naming the edit, so a recording that starts
/// there says it does not replay.
fn add_edited(pool: &mut PyStartPool, id: i32, edit: StateEdit) -> PyResult<i32> {
	let original = point_of(pool, id)?;
	let mut game = original.game.clone();
	state_edit::apply(&mut game, edit).map_err(|e| PyValueError::new_err(e.to_string()))?;
	let new_id = num::id(pool.pts.len());
	let point = StartPoint {
		game,
		script: format!("{}\n# edited: {edit:?}", original.script),
		id: Some(new_id),
	};
	pool.pts.push(Arc::new(point));
	Ok(new_id)
}

/// The jokers with a better direction for their counter, as `(key, ability
/// field, step, cap or None)` (see `sim::balatro::state_edit`).
#[pyfunction]
pub(crate) fn scaling_jokers() -> Vec<(&'static str, &'static str, f64, Option<f64>)> {
	state_edit::SCALING_JOKERS
		.into_iter()
		.filter_map(|j| state_edit::scaling(j).map(|s| (j.key(), s.field.name(), s.step, s.cap)))
		.collect()
}

/// Point `id` of `pool`.
///
/// # Errors
///
/// Returns a `ValueError` for an id the pool does not hold.
fn point_of(pool: &PyStartPool, id: i32) -> PyResult<&Arc<StartPoint>> {
	let point = usize::try_from(id).ok().and_then(|i| pool.pts.get(i));
	point.ok_or_else(|| {
		PyValueError::new_err(format!(
			"start id {id} is not in the pool, which holds {} points",
			pool.pts.len()
		))
	})
}

/// What `set_start(pool, id, ...)` asks for: no start point (a new run) for
/// no pool or the id `-1`, and the pool's point `id` otherwise.
///
/// # Errors
///
/// Returns a `ValueError` for any other id the pool does not hold.
pub(super) fn start_point(
	pool: Option<&PyStartPool>, id: i32,
) -> PyResult<Option<Arc<StartPoint>>> {
	let Some(pool) = pool.filter(|_| id != -1) else {
		return Ok(None);
	};
	point_of(pool, id).map(|point| Some(Arc::clone(point)))
}
