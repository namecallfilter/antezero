//! `antezero_sim`: Python bindings for the simulator.
//!
//! Two interfaces: a text one (action / inject codes, canonical `str -> str`
//! state dicts), so histories and comparisons work the same across the
//! simulator, the headless oracle and the real-game bridge; and the numeric
//! learning one (`Game.encode` / `step_factored`, and `VecEnv`, which steps
//! many games in parallel), see `sim::obs`.

#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

mod args;
mod balatro;
mod game;
mod interval;
mod pool;
mod reward;
mod rows;
mod slot;
mod vecenv;

use pyo3::prelude::*;
use sim::balatro::{
	BOSS_OBS_F, BOSS_SLOT_F, DECK_RANK_F, DECK_RANK_OBS_F, FIGHT_F, N_BOSSES, N_DECK_RANKS,
	N_RULES, RULE_OBS_F, RULE_SLOT_F,
};
use sim::obs::{self, OpKind, Zone};

#[pymodule]
fn antezero_sim(m: &Bound<'_, PyModule>) -> PyResult<()> {
	m.add_class::<game::Game>()?;
	m.add_class::<vecenv::VecEnv>()?;
	m.add_class::<interval::Episode>()?;
	m.add_class::<balatro::PyStartPool>()?;
	m.add_class::<balatro::PyBalatroEnv>()?;
	m.add_class::<balatro::PyBalatroVecEnv>()?;
	m.add_function(wrap_pyfunction!(game::backs, m)?)?;
	m.add_function(wrap_pyfunction!(game::centers, m)?)?;
	m.add_function(wrap_pyfunction!(balatro::balatro_straight_lut, m)?)?;
	m.add_function(wrap_pyfunction!(balatro::scaling_jokers, m)?)?;
	m.add_function(wrap_pyfunction!(balatro::balatro_obs_layout, m)?)?;
	m.add_function(wrap_pyfunction!(balatro::balatro_joker_keys, m)?)?;
	m.add_function(wrap_pyfunction!(balatro::balatro_default_target_jokers, m)?)?;
	m.add_function(wrap_pyfunction!(balatro::balatro_voucher_keys, m)?)?;
	m.add_function(wrap_pyfunction!(balatro::balatro_hands, m)?)?;
	m.add_function(wrap_pyfunction!(balatro::balatro_final_bosses, m)?)?;
	m.add_function(wrap_pyfunction!(balatro::balatro_boss_ids, m)?)?;
	m.add_function(wrap_pyfunction!(balatro::balatro_boss_keys, m)?)?;
	m.add_function(wrap_pyfunction!(balatro::balatro_deck_scores, m)?)?;
	m.add("MAX_TOKENS", obs::MAX_TOKENS)?;
	m.add("FIGHT_LEN", FIGHT_F)?;
	m.add("N_BOSSES", N_BOSSES)?;
	m.add("BOSS_SLOT_F", BOSS_SLOT_F)?;
	m.add("BOSS_OBS_LEN", BOSS_OBS_F)?;
	m.add("N_RULES", N_RULES)?;
	m.add("RULE_SLOT_F", RULE_SLOT_F)?;
	m.add("RULE_OBS_LEN", RULE_OBS_F)?;
	m.add("N_DECK_RANKS", N_DECK_RANKS)?;
	m.add("DECK_RANK_F", DECK_RANK_F)?;
	m.add("DECK_RANK_OBS_LEN", DECK_RANK_OBS_F)?;
	m.add("TOK_INT", obs::TOK_INT)?;
	m.add("TOK_FLOAT", obs::TOK_FLOAT)?;
	m.add("GLOB_INT", obs::GLOB_INT)?;
	m.add("GLOB_FLOAT", obs::GLOB_FLOAT)?;
	m.add("GLOB_FLOAT_V2", obs::GLOB_FLOAT_V2)?;
	m.add("MAX_OPS", obs::MAX_OPS)?;
	m.add("OP_INT", obs::OP_INT)?;
	m.add("OP_FLOAT", obs::OP_FLOAT)?;
	m.add("OP_ORDER_GAIN", obs::OP_ORDER_GAIN)?;
	m.add("ORDER_JOKERS", obs::ORDER_JOKERS)?;
	m.add("MAX_CANDIDATES", obs::MAX_CANDIDATES)?;
	m.add("TOK_VOCAB", obs::TOK_VOCAB)?;
	m.add("GLOB_VOCAB", obs::GLOB_VOCAB)?;
	m.add("OP_PLAY_TOP", OpKind::PlayTop.id())?;
	m.add("MAX_HAND", obs::MAX_HAND)?;
	m.add("N_ZONES", Zone::COUNT)?;
	m.add("N_CENTERS", obs::center::COUNT)?;
	m.add("N_OPS_KINDS", OpKind::COUNT)?;
	m.add("OP_PLAY", OpKind::Play.id())?;
	m.add("OP_DISCARD", OpKind::Discard.id())?;
	m.add("OP_MOVE_HAND", OpKind::MoveHand.id())?;
	m.add("OP_MOVE_JOKER", OpKind::MoveJoker.id())?;
	m.add("PREVIEW_BUDGET", obs::PREVIEW_BUDGET)?;
	m.add("PREVIEW_SAMPLES", obs::PREVIEW_SAMPLES)?;
	m.add("PREVIEW_HANDS", obs::PREVIEW_HANDS)?;
	m.add("PREVIEW_PLAYS", obs::PREVIEW_PLAYS)?;
	m.add("PREVIEW_ITEM_HANDS", obs::PREVIEW_ITEM_HANDS)?;
	m.add("TOK_PREVIEW", obs::TOK_PREVIEW)?;
	m.add("PREVIEW_TOK", obs::PREVIEW_TOK)?;
	Ok(())
}
