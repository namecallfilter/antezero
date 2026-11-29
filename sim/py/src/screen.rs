//! What a screen of the game shows of a state: the fields of the state dump
//! that the walk of a video (`cv/antezero_bridge/reconcile.py`) compares with
//! what its classifiers read, under the dump's names and with its values.
//! The whole dump costs a hundred times a step of the game, and the walk
//! reads a state after every candidate action.

use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use sim::card::CardCore;
use sim::game::Game;
use sim::{AnyCard, Edition, PlayingCard, Seal};

fn core<'py>(py: Python<'py>, c: &CardCore, key: &str) -> PyResult<Bound<'py, PyDict>> {
	let d = PyDict::new(py);
	d.set_item("key", key)?;
	d.set_item("edition", c.edition.map(Edition::name))?;
	d.set_item("facing", if c.face_down { "back" } else { "front" })?;
	Ok(d)
}

fn playing_card<'py>(py: Python<'py>, c: &PlayingCard) -> PyResult<Bound<'py, PyDict>> {
	let d = core(py, &c.core, c.key())?;
	d.set_item("card", c.card_key())?;
	d.set_item("seal", c.seal.map(Seal::name))?;
	Ok(d)
}

fn any_card<'py>(py: Python<'py>, c: &AnyCard) -> PyResult<Bound<'py, PyDict>> {
	match c {
		AnyCard::Playing(c) => playing_card(py, c),
		AnyCard::Card(c) => core(py, &c.core, c.key()),
	}
}

fn list<'py, T>(
	py: Python<'py>, cards: &[T], card: impl Fn(Python<'py>, &T) -> PyResult<Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyList>> {
	let out = PyList::empty(py);
	for c in cards {
		out.append(card(py, c)?)?;
	}
	Ok(out)
}

/// The HUD's numbers, the state's name, the hand, the jokers, the
/// consumables, the shop's cards and the open pack's of `g`, as
/// `Game::to_dump` has them.
pub(crate) fn seen<'py>(py: Python<'py>, g: &mut Game) -> PyResult<Bound<'py, PyDict>> {
	g.update_derived();
	let a = &g.areas;
	let d = PyDict::new(py);
	d.set_item("dollars", g.run.dollars)?;
	d.set_item("chips", g.round.chips)?;
	d.set_item("hands_left", g.round.hands_left)?;
	d.set_item("discards_left", g.round.discards_left)?;
	d.set_item("ante", g.run.ante)?;
	d.set_item("round", g.run.round)?;
	d.set_item("state", g.flow.state.name())?;
	d.set_item("hand", list(py, &a.hand.cards, playing_card)?)?;
	d.set_item(
		"jokers",
		list(py, &a.jokers, |py, c| core(py, &c.core, c.key()))?,
	)?;
	d.set_item(
		"consumables",
		list(py, &a.consumables, |py, c| core(py, &c.core, c.key()))?,
	)?;
	d.set_item("shop_jokers", list(py, &a.shop_jokers, any_card)?)?;
	let pack_cards = if g.flow.state.is_pack() {
		Some(list(py, &a.pack_cards, any_card)?)
	} else {
		None
	};
	d.set_item("pack_cards", pack_cards)?;
	Ok(d)
}
