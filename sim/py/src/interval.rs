//! Finished-episode records and the per-interval statistics `VecEnv`
//! aggregates.

use std::collections::BTreeMap;
use std::iter;
use std::ops::{Index, IndexMut};

use pyo3::prelude::*;
use pyo3::types::PyDict;
use sim::card::{AnyCard, Card, Kind};
use sim::data::{ALL_JOKERS, Back, HandType, JOKER_COUNT};
use sim::game::Areas;
use sim::{Action, num};

const HAND_COUNT: usize = HandType::ALL.len();
const WORD_BITS: usize = u64::BITS as usize;
const JOKER_WORDS: usize = JOKER_COUNT.div_ceil(WORD_BITS);

#[derive(Clone, Copy, Debug)]
enum ConsEvent {
	Used = 0,
	BuyUse = 1,
	PackPick = 2,
	Bought = 3,
	Sold = 4,
}

impl ConsEvent {
	const COUNT: usize = 5;
}

#[derive(Clone, Copy, Default)]
struct ConsCounts([u64; ConsEvent::COUNT]);

impl Index<ConsEvent> for ConsCounts {
	type Output = u64;

	fn index(&self, ev: ConsEvent) -> &u64 {
		&self.0[ev as usize]
	}
}

impl IndexMut<ConsEvent> for ConsCounts {
	fn index_mut(&mut self, ev: ConsEvent) -> &mut u64 {
		&mut self.0[ev as usize]
	}
}

#[derive(Clone, Copy, Default)]
pub(crate) struct HandCounts<T>([T; HAND_COUNT]);

impl<T> Index<HandType> for HandCounts<T> {
	type Output = T;

	fn index(&self, ht: HandType) -> &T {
		&self.0[ht.index()]
	}
}

impl<T> IndexMut<HandType> for HandCounts<T> {
	fn index_mut(&mut self, ht: HandType) -> &mut T {
		&mut self.0[ht.index()]
	}
}

/// Bitset of jokers held at any point during an episode.
#[derive(Clone, Copy, Default)]
pub(crate) struct JokerSet([u64; JOKER_WORDS]);

impl JokerSet {
	pub(crate) fn mark(&mut self, jokers: &[Card]) {
		for c in jokers {
			if let Kind::Joker(j) = c.kind {
				let idx = j.index();
				self.0[idx / WORD_BITS] |= 1u64 << (idx % WORD_BITS);
			}
		}
	}

	fn indices(self) -> impl Iterator<Item = usize> {
		self.0.into_iter().enumerate().flat_map(|(w_idx, mut w)| {
			iter::from_fn(move || {
				if w == 0 {
					return None;
				}
				let bit = num::index(w.trailing_zeros());
				w &= w - 1;
				Some(w_idx * WORD_BITS + bit)
			})
		})
	}
}

/// A finished episode (`VecEnv.pop_episodes`).
#[pyclass(module = "antezero_sim", frozen)]
pub(crate) struct Episode {
	/// The env it was played in.
	#[pyo3(get)]
	pub(crate) slot: usize,
	#[pyo3(get)]
	pub(crate) seed: String,
	pub(crate) back: Back,
	#[pyo3(get)]
	pub(crate) stake: u8,
	#[pyo3(get)]
	pub(crate) ante: i32,
	/// The run was won (not the game's `won` flag, which is also set when
	/// the final boss is lost).
	#[pyo3(get)]
	pub(crate) won: bool,
	#[pyo3(get)]
	pub(crate) blinds_cleared: u32,
	#[pyo3(get)]
	pub(crate) steps: u32,
	/// The true (unshaped) return.
	#[pyo3(get)]
	pub(crate) ret: f32,
	#[pyo3(get)]
	pub(crate) truncated: bool,
	/// It started from a snapshot of an ante start.
	#[pyo3(get)]
	pub(crate) from_snapshot: bool,
	pub(crate) jokers_seen: JokerSet,
	pub(crate) hand_plays: HandCounts<u32>,
	pub(crate) best_hand_score: f64,
}

#[pymethods]
impl Episode {
	/// The deck's key, e.g. `b_red`.
	#[getter]
	fn back(&self) -> &'static str {
		self.back.key()
	}
}

/// A consumable a step used, bought, picked or sold.
#[derive(Clone, Copy)]
pub(crate) struct ConsumableUse {
	card: &'static str,
	set: &'static str,
	event: ConsEvent,
}

/// The episodes of one joker kind: those that held it at some point.
#[derive(Clone, Copy, Default)]
struct JokerTally {
	runs: u64,
	wins: u64,
	losses: u64,
	ante_sum: i64,
	blinds: u64,
}

/// One deck's best stake won and best hand score.
#[derive(Clone, Copy, Default)]
struct Best {
	stake: u8,
	score: f64,
}

pub(crate) struct IntervalStats {
	hand_plays: HandCounts<u64>,
	hand_wins: HandCounts<u64>,
	consumables: BTreeMap<(&'static str, &'static str), ConsCounts>,
	jokers: [JokerTally; JOKER_COUNT],
	best: BTreeMap<Back, Best>,
}

impl Default for IntervalStats {
	fn default() -> Self {
		Self {
			hand_plays: HandCounts::default(),
			hand_wins: HandCounts::default(),
			consumables: BTreeMap::new(),
			jokers: [JokerTally::default(); JOKER_COUNT],
			best: BTreeMap::new(),
		}
	}
}

impl IntervalStats {
	pub(crate) fn record_consumable(&mut self, used: ConsumableUse) {
		self.consumables.entry((used.card, used.set)).or_default()[used.event] += 1;
	}

	pub(crate) fn record_episode(&mut self, ep: &Episode) {
		for ht in HandType::ALL {
			let plays = u64::from(ep.hand_plays[ht]);
			self.hand_plays[ht] += plays;
			if ep.won {
				self.hand_wins[ht] += plays;
			}
		}
		for j_idx in ep.jokers_seen.indices() {
			let tally = &mut self.jokers[j_idx];
			tally.runs += 1;
			if ep.won {
				tally.wins += 1;
			} else if !ep.truncated {
				tally.losses += 1;
			}
			tally.ante_sum += i64::from(ep.ante);
			tally.blinds += u64::from(ep.blinds_cleared);
		}
		let best = self.best.entry(ep.back).or_default();
		if ep.won && ep.stake > best.stake {
			best.stake = ep.stake;
		}
		if ep.best_hand_score > best.score {
			best.score = ep.best_hand_score;
		}
	}

	pub(crate) fn into_py_dict(self, py: Python<'_>) -> PyResult<Bound<'_, PyDict>> {
		let d = PyDict::new(py);
		let hands: Vec<(&'static str, u64, u64)> = HandType::ALL
			.iter()
			.map(|&ht| (ht.name(), self.hand_plays[ht], self.hand_wins[ht]))
			.collect();
		d.set_item("hands", hands)?;
		let jokers = PyDict::new(py);
		for (j, t) in ALL_JOKERS.iter().zip(&self.jokers) {
			if t.runs > 0 {
				jokers.set_item(j.key(), (t.runs, t.wins, t.losses, t.ante_sum, t.blinds))?;
			}
		}
		d.set_item("jokers", jokers)?;
		let cons = PyDict::new(py);
		for ((card, set_name), counts) in self.consumables {
			cons.set_item((card, set_name), counts.0)?;
		}
		d.set_item("consumables", cons)?;
		let best = PyDict::new(py);
		for (back, b) in self.best {
			best.set_item(back.key(), (b.stake, b.score))?;
		}
		d.set_item("best", best)?;
		Ok(d)
	}
}

fn kind_consumable_info(kind: Kind) -> Option<(&'static str, &'static str)> {
	match kind {
		Kind::Tarot(t) => Some((t.key(), "tarot")),
		Kind::Planet(p) => Some((p.key(), "planet")),
		Kind::Spectral(s) => Some((s.key(), "spectral")),
		_ => None,
	}
}

fn any_card_consumable_info(card: &AnyCard) -> Option<(&'static str, &'static str)> {
	match card {
		AnyCard::Card(c) => kind_consumable_info(c.kind),
		AnyCard::Playing(_) => None,
	}
}

pub(crate) fn consumable_event(areas: &Areas, act: Action) -> Option<ConsumableUse> {
	let ((card, set), event) = match act {
		Action::UseConsumable { index, .. } => areas
			.consumables
			.get(usize::from(index))
			.and_then(|c| kind_consumable_info(c.kind))
			.map(|info| (info, ConsEvent::Used)),
		Action::BuyAndUse { index, .. } => areas
			.shop_jokers
			.get(usize::from(index))
			.and_then(any_card_consumable_info)
			.map(|info| (info, ConsEvent::BuyUse)),
		Action::PickPackCard { index, .. } => areas
			.pack_cards
			.get(usize::from(index))
			.and_then(any_card_consumable_info)
			.map(|info| (info, ConsEvent::PackPick)),
		Action::BuyShopCard(index) => areas
			.shop_jokers
			.get(usize::from(index))
			.and_then(any_card_consumable_info)
			.map(|info| (info, ConsEvent::Bought)),
		Action::SellConsumable(index) => areas
			.consumables
			.get(usize::from(index))
			.and_then(|c| kind_consumable_info(c.kind))
			.map(|info| (info, ConsEvent::Sold)),
		_ => None,
	}?;
	Some(ConsumableUse { card, set, event })
}
