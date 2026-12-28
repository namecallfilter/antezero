//! `BalatroCoreEnv`: one game with `RLBalatro`'s lean actions and
//! observation.

use std::collections::HashMap;

use numpy::{
	PyArray1, PyArray2, PyArrayDyn, PyArrayMethods, PyReadwriteArray1, PyUntypedArrayMethods,
};
use pyo3::conversion::FromPyObjectOwned;
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::pybacked::PyBackedStr;
use pyo3::types::PyDict;
use sim::MAX_SEED_LEN;
use sim::balatro::{
	ActivationCounts, BOSS_OBS_F, BalConfig, BalEnv, ConfigError, DeckTarget, ExpertSchedule,
	DECK_RANK_OBS_F, FIGHT_F, N_JOKERS, RULE_OBS_F, TargetSellMode, WinHandTarget, is_script_seed,
	jokers_by_key,
	parse_target_jokers, target_weights_for,
};
use sim::data::Joker;

use super::outputs::Outputs;
use super::start_pool::{PyStartPool, deck_stats_dict, start_point};
use super::step_info::step_info_to_dict;
use crate::args::{parse_back, parse_challenge, parse_deck, parse_stake};

/// The options of a `BalatroCoreEnv` given as the keyword arguments
/// `options`, [`BalConfig::default`]'s for the others.
///
/// # Errors
///
/// Returns a `TypeError` for an unknown option or a value of the wrong type,
/// Python's conversion error for a value out of the option's range (an
/// `OverflowError` for a `stake` of 300), and a `ValueError` for an unknown
/// deck or stake.
pub(super) fn config(options: Option<&Bound<'_, PyDict>>) -> PyResult<BalConfig> {
	let mut c = BalConfig::default();
	let mut weights: Option<HashMap<String, f64>> = None;
	let mut jokers: Option<PyBackedStr> = None;
	for (key, value) in options.into_iter().flatten() {
		let key: PyBackedStr = key.extract()?;
		let v = &value;
		match &*key {
			"deck" => c.back = parse_back(&option::<PyBackedStr>(&key, v)?)?,
			"stake" => c.stake = parse_stake(option(&key, v)?)?,
			"challenge" => c.challenge = parse_challenge(&option::<PyBackedStr>(&key, v)?)?,
			"challenge_frac" => c.challenge_frac = option(&key, v)?,
			"max_steps" => c.max_steps = option(&key, v)?,
			"reward_blind" => c.reward_blind = option(&key, v)?,
			"reward_win" => c.reward_win = option(&key, v)?,
			"reward_win_log" => c.reward_win_log = option(&key, v)?,
			"endless_ante" => c.endless_ante = option(&key, v)?,
			"reward_lose" => c.reward_lose = option(&key, v)?,
			"reward_lose_partial" => c.reward_lose_partial = option(&key, v)?,
			"reward_money" => c.reward_money = option(&key, v)?,
			"money_per_reward" => c.money_per_reward = option(&key, v)?,
			"money_per_ante" => c.money_per_ante = option(&key, v)?,
			"reward_best_score" => c.reward_best_score = option(&key, v)?,
			"reward_best_score_scale" => c.reward_best_score_scale = option(&key, v)?,
			"reward_win_bonus" => c.reward_win_bonus = option(&key, v)?,
			"reward_endless_bonus" => c.reward_endless_bonus = option(&key, v)?,
			"reward_deckfix" => c.reward_deckfix = option(&key, v)?,
			"reward_chips" => c.reward_chips = option(&key, v)?,
			"reward_blue_seal" => c.reward_blue_seal = option(&key, v)?,
			"reward_skip_deferred" => c.reward_skip_deferred = option(&key, v)?,
			"reward_final_blind" => c.reward_final_blind = option(&key, v)?,
			"step_cost" => c.step_cost = option(&key, v)?,
			"toggle_cost" => c.toggle_cost = option(&key, v)?,
			"reorder_mask" => c.reorder_mask = option(&key, v)?,
			"disable_softlocks" => c.disable_softlocks = option(&key, v)?,
			"obs_hide_face_down" => c.hide_face_down = option(&key, v)?,
			"hide_final_boss" => c.hide_final_boss = option(&key, v)?,
			"boss_forks" => c.boss_forks = option(&key, v)?,
			"boss_gauntlet" => c.boss_gauntlet = option(&key, v)?,
			"gauntlet_each" => c.gauntlet_each = option(&key, v)?,
			"gauntlet_combo" => c.gauntlet_combo = option(&key, v)?,
			"record" => c.record = option(&key, v)?,
			"target_frac" => c.target_frac = option(&key, v)?,
			"target_jokers" => jokers = option(&key, v)?,
			"target_legendary" => c.target_legendary = option(&key, v)?,
			"target_sold_penalty" => c.target_sold_penalty = option(&key, v)?,
			"target_weights" => weights = option(&key, v)?,
			"target_sell_reward_mode" => {
				let mode: PyBackedStr = option(&key, v)?;
				c.target_sell_reward_mode =
					TargetSellMode::parse(&mode).map_err(PyValueError::new_err)?;
			}
			"target_sold_penalty_notrigger" => c.target_sold_penalty_notrigger = option(&key, v)?,
			"target_sold_trigger_reward" => c.target_sold_trigger_reward = option(&key, v)?,
			"target_trigger_reward" => c.target_trigger_reward = option(&key, v)?,
			"target_reset_penalty" => c.target_reset_penalty = option(&key, v)?,
			"target_sell_value_one" => c.target_sell_value_one = option(&key, v)?,
			"target_eternal" => c.target_eternal = option(&key, v)?,
			"joker_activation_stats" => c.joker_activation_stats = option(&key, v)?,
			"joker_filters" => c.joker_filters = option(&key, v)?,
			"joker_filter_sels" => c.joker_filter_sels = option(&key, v)?,
			"ban_jokers" => {
				let raw: PyBackedStr = option(&key, v)?;
				c.ban_jokers =
					parse_joker_list("ban_jokers", &raw).map_err(PyValueError::new_err)?;
			}
			"ban_jokers_frac" => c.ban_jokers_frac = option(&key, v)?,
			"ban_jokers_keep_prob" => c.ban_jokers_keep_prob = option(&key, v)?,
			"ban_jokers_perishable_prob" => c.ban_jokers_perishable_prob = option(&key, v)?,
			"boost_jokers" => {
				let raw: PyBackedStr = option(&key, v)?;
				c.boost_jokers =
					parse_joker_list("boost_jokers", &raw).map_err(PyValueError::new_err)?;
			}
			"boost_jokers_mult" => c.boost_jokers_mult = option(&key, v)?,
			"boost_jokers_rare_mult" => c.boost_jokers_rare_mult = option(&key, v)?,
			"boost_jokers_perishable_prob" => c.boost_jokers_perishable_prob = option(&key, v)?,
			"other_jokers_perishable_mult" => c.other_jokers_perishable_mult = option(&key, v)?,
			"deck_target" => {
				let mode: PyBackedStr = option(&key, v)?;
				c.deck_target = DeckTarget::parse(&mode).map_err(PyValueError::new_err)?;
			}
			"reward_deck_target" => c.reward_deck_target = option(&key, v)?,
			"reward_deck_beta" => c.reward_deck_beta = option(&key, v)?,
			"deck_phi_good" => c.deck_phi_good = option(&key, v)?,
			"win_hand_target" => {
				let mode: String = option(&key, v)?;
				c.win_hand_target = WinHandTarget::parse(&mode).map_err(PyValueError::new_err)?;
			}
			"reward_win_hand" => c.reward_win_hand = option(&key, v)?,
			_ => {
				return Err(PyTypeError::new_err(format!(
					"unexpected keyword argument '{}'",
					&*key
				)));
			}
		}
	}
	// After the loop: the default pool depends on `target_legendary`,
	// whatever the order of the keywords.
	c.target_jokers = parse_target_jokers(jokers.as_deref().unwrap_or(""), c.target_legendary)
		.map_err(PyValueError::new_err)?;
	if let Some(w) = weights.filter(|w| !w.is_empty()) {
		let pairs: Vec<(String, f64)> = w.into_iter().collect();
		c.target_weights =
			target_weights_for(&c.target_jokers, &pairs).map_err(PyValueError::new_err)?;
	}
	Ok(c)
}

/// Parses a comma-separated list of joker keys (empty string = none).
fn parse_joker_list(opt: &str, raw: &str) -> Result<Vec<Joker>, String> {
	let trimmed = raw.trim();
	if trimmed.is_empty() {
		return Ok(Vec::new());
	}
	let all = jokers_by_key();
	let mut out = Vec::new();
	for part in trimmed.split(',') {
		let key = part.trim();
		if key.is_empty() {
			continue;
		}
		let Some(&j) = all.iter().find(|j| j.key() == key) else {
			return Err(format!("{opt}: unknown joker key {key:?}"));
		};
		if !out.contains(&j) {
			out.push(j);
		}
	}
	Ok(out)
}

/// The value of the option `key`. A `TypeError` names `key` and keeps the
/// original as its cause; other errors pass through.
fn option<'py, T: FromPyObjectOwned<'py>>(key: &str, value: &Bound<'py, PyAny>) -> PyResult<T> {
	let py = value.py();
	value
		.extract::<T>()
		.map_err(Into::into)
		.map_err(|e: PyErr| {
			if !e.is_instance_of::<PyTypeError>(py) {
				return e;
			}
			let named = PyTypeError::new_err(format!("{key}: {}", e.value(py)));
			named.set_cause(py, Some(e));
			named
		})
}

/// Adds the activation counts `c` (by `Joker::index`) to `sum` (in
/// `jokers_by_key` order).
pub(super) fn add_activation(sum: &mut [[i64; 2]; N_JOKERS], c: &ActivationCounts) {
	for (k, j) in jokers_by_key().iter().enumerate() {
		let [h, t] = c[j.index()];
		sum[k][0] += i64::from(h);
		sum[k][1] += i64::from(t);
	}
}

/// The `(150, 2)` array of the activation counts `sum`.
pub(super) fn activation_array<'py>(
	py: Python<'py>, sum: &[[i64; 2]; N_JOKERS],
) -> PyResult<Bound<'py, PyArray2<i64>>> {
	let flat: Vec<i64> = sum.iter().flatten().copied().collect();
	PyArray1::from_vec(py, flat).reshape([N_JOKERS, 2])
}

/// The `ValueError` of a refused [`BalConfig`].
pub(super) fn config_error(e: ConfigError) -> PyErr {
	PyValueError::new_err(e.to_string())
}

/// The seed of a new game: the seed itself, or the index it is derived from.
#[derive(Clone, Copy)]
enum Seed<'a> {
	Text(&'a str),
	Index(u64),
}

/// One game of Balatro with `RLBalatro`'s lean actions and observation.
///
/// The 152 actions: 0 play, 1 discard, 2 select the blind, 3 skip it, 4
/// reroll the boss, 5 cash out (the env does that itself), 6 leave the shop,
/// 7 reroll it, 8..15 buy shop card `i`, 16..23 buy and use it, 24..27 redeem
/// voucher `i`, 28..31 open booster `i`, 32..39 take pack card `i`, 40 skip
/// the pack, 41..60 sell joker `i`, 61..70 sell consumable `i`, 71..80 use
/// consumable `i`, 140 reorder the jokers, and 141..151 play a declared
/// poker hand (`balatro_hands()` order, without High Card). Actions 81..139
/// are never legal: they are joker moves of `RLBalatro` that its lean
/// actions do not use, kept for the numbering.
///
/// 32 of the actions are selection verbs, which take cards: play, discard,
/// the ten uses, the eight pack picks, the reorder and the eleven declared
/// hands, numbered 0 to 31 in this order. `reset_into` and `step_into` write
/// five arrays, which must be C-contiguous and have these shapes and dtypes:
///
/// - `obs`, float32 `(8283,)`: the observation (`balatro_obs_layout`);
/// - `sel`, float32 `(44,)`: all 0 but entry 7, the chips the blind still
///   needs;
/// - `mask`, uint8 `(152,)`: 1 for each legal action (all 0 once the game is
///   over);
/// - `specs`, int32 `(32, 3)`: for each selection verb the fewest and the
///   most cards to pick (the most is `-1` if the verb is not legal or takes
///   no cards) and the bit set of the cards that can be picked first;
/// - `hctx`, int32 `(32,)`: the hand a policy computes the pick masks of
///   declared hands from.
///
/// Options, all keywords: `deck` (a deck key such as `"b_red"`) and `stake`
/// (1 to 8) of new runs; `challenge` (`"none"`, or `"jokerless"`: the
/// game's Jokerless challenge on the Challenge Deck, at the run's stake)
/// for a share `challenge_frac` (default 1) of the new runs, drawn from
/// their seeds (such a run gets no target joker; the step info's
/// `challenge` flags it); `max_steps`, the steps after which an episode is
/// truncated; `reward_blind` for each blind beaten; `reward_win` for a won
/// run, or with `reward_win_log` the log10 of the chips of its last round;
/// `endless_ante` above 8 to play on after the win until that ante's boss is
/// beaten; `reward_lose` for a lost run, plus with `reward_lose_partial` the
/// share of the blind's chips that was scored; `reward_money` to pay the
/// dollars earned over `money_per_reward` in place of `reward_blind`
/// (`money_per_ante` also divides it by the ante, at least 1);
/// `reward_best_score` to pay the episode's return as `log10` of its best
/// hand score (`floor(chips x mult)`) as it improves, in place of the blind,
/// win, loss partial credit and money rewards, times
/// `reward_best_score_scale` (default 1); `reward_win_bonus`, paid once at
/// the step that wins the run (in every mode, Endless Mode or not; not in an
/// episode that starts past the win), and `reward_endless_bonus`, paid when
/// an Endless Mode episode beats the boss of `endless_ante`, both on top of
/// the other rewards; `reward_deckfix` per bit the deck's card entropy falls
/// below its lowest this episode at a round start, on top of the other
/// rewards; `reward_chips` times the share of the
/// blind's chips a played hand scores; `reward_blue_seal` for each Blue Seal
/// the deck gains; `reward_skip_deferred` to pay a skipped blind when the
/// next one is beaten; `reward_final_blind` to pay `reward_blind` for the
/// blind that wins the run too; `step_cost` taken from every step and `toggle_cost`
/// from a joker reorder; `reorder_mask` to mask joker reorders where the
/// order cannot change what the next action does; `disable_softlocks` to
/// allow skipping a pack the game would be stuck in; `obs_hide_face_down`
/// to show nothing of face-down cards; `hide_final_boss` to hide the
/// winning ante's boss (an unknown showdown boss, `REROLL_BOSS` masked) until
/// its blind select; `boss_forks` to keep a copy of the game at the winning
/// ante's boss blind select for `BalatroCoreVecEnv.fork_boss`;
/// `boss_gauntlet` to play, from the winning ante's boss blind select, a
/// fight against each other final boss and then the game's own (each won
/// fight paying its weight, `gauntlet_each` or `gauntlet_combo`, over their
/// total, of the run's win); `record` to
/// keep the game's script;
/// `target_frac`, the share of new runs that get a target joker (the
/// target-joker curriculum), drawn from `target_jokers` (comma-separated
/// joker keys, or `None` or `""` for every non-legendary joker, and the five
/// legendaries too with `target_legendary`; a legendary key needs
/// `target_legendary`, which spawns a legendary target through The Soul in
/// the first Arcana pack), uniformly
/// or by `target_weights` (a dict of joker key to weight, `None` or empty
/// for uniform; a target joker it does not name gets the median of the
/// weights it gives the target jokers); `target_sell_reward_mode` `"flat"`,
/// where the target's first sale costs `target_sold_penalty`, or
/// `"trigger"`, where it pays `target_sold_trigger_reward` if it fired the
/// joker's sell ability and costs `target_sold_penalty_notrigger` if not;
/// `target_trigger_reward` paid once per ante in which the target had a
/// real effect (or, for a passive joker, was held at the ante's end);
/// `target_reset_penalty` taken once per ante in which the target's built
/// value was reset by the player's choice; `joker_activation_stats` to count,
/// in new runs, every held joker's antes held and antes triggered (by the
/// target's trigger rule, metric only; see `take_joker_activation`).
///
/// Raises `TypeError` for an unknown option or a value of the wrong type, and
/// `ValueError` for an unknown deck, stake or challenge, a
/// `challenge_frac` outside `[0, 1]`, a `max_steps` below 1,
/// `reward_money` with a `money_per_reward` that is not positive and finite
/// or with `reward_best_score`, a `reward_best_score_scale` that is not
/// positive and finite, a `reward_win_bonus`, `reward_endless_bonus` or
/// `reward_deckfix` that is negative or not finite, a `target_frac` outside
/// `[0, 1]`, an unknown target joker key or a legendary one without
/// `target_legendary`, or
/// a `target_sold_penalty` that is negative or not finite, an unknown
/// `target_sell_reward_mode`, a bad target weight, or a target reward that
/// is not finite, or a negative `target_reset_penalty`.
#[pyclass(name = "BalatroCoreEnv", module = "antezero_sim")]
pub(crate) struct PyBalatroEnv {
	env: BalEnv,
}

#[pymethods]
impl PyBalatroEnv {
	#[new]
	#[pyo3(signature = (**options))]
	fn new(options: Option<&Bound<'_, PyDict>>) -> PyResult<PyBalatroEnv> {
		let env = BalEnv::try_new(config(options)?).map_err(config_error)?;
		Ok(PyBalatroEnv { env })
	}

	/// Starts a game and writes the five arrays: the start point set with
	/// `set_start`, or a new run. Exactly one of `seed_index` and `seed_str`
	/// is given, the other is `None`: the seed, or the index a seed is
	/// derived from. Raises `ValueError`, and starts nothing, for both or
	/// neither, for a seed that a script header cannot hold (empty, longer
	/// than 32 bytes, or with whitespace or `#`) or for an array of the wrong
	/// shape or not C-contiguous.
	#[expect(
		clippy::too_many_arguments,
		reason = "PyO3 method takes all 5 preallocated observation/mask arrays in one call"
	)]
	fn reset_into<'py>(
		&mut self, py: Python<'py>, seed_index: Option<u64>, seed_str: Option<&str>,
		obs: &Bound<'py, PyArrayDyn<f32>>, sel: &Bound<'py, PyArrayDyn<f32>>,
		mask: &Bound<'py, PyArrayDyn<u8>>, specs: &Bound<'py, PyArrayDyn<i32>>,
		hctx: &Bound<'py, PyArrayDyn<i32>>,
	) -> PyResult<()> {
		let seed = match (seed_index, seed_str) {
			(Some(index), None) => Seed::Index(index),
			(None, Some(seed)) if is_script_seed(seed) => Seed::Text(seed),
			(None, Some(_)) => {
				return Err(PyValueError::new_err(format!(
					"a seed is 1 to {MAX_SEED_LEN} bytes without whitespace or '#'"
				)));
			}
			_ => {
				return Err(PyValueError::new_err(
					"exactly one of seed_index and seed_str must be given",
				));
			}
		};
		let mut out = Outputs::borrow(
			py,
			&[],
			obs,
			sel,
			mask,
			specs,
			hctx,
			self.env.hand_ctx_len(),
		)?;
		let buffers = out.buffers()?;
		match seed {
			Seed::Text(seed) => self.env.reset(seed),
			Seed::Index(index) => self.env.reset_index(index),
		}
		buffers.write(&mut self.env);
		Ok(())
	}

	/// Takes `action` with the cards `picks` and writes the five arrays.
	///
	/// A selection verb takes `picks`: hand positions in pick order (joker
	/// positions for the joker reorder), without the cards the boss forces
	/// into the selection. Other actions ignore `picks`. An action the mask
	/// does not allow, or cards it cannot take, only count as a step.
	///
	/// Returns a dict: `reward` (float); `terminated`, `truncated`, `won`,
	/// `illegal`, `dead_end`, `reorder_unneeded` (bool); `ante`, `round`,
	/// `dollars` (negative in
	/// debt), `steps`, `blinds` (beaten this step), `softlocks_avoided`,
	/// `blue_seals` (in the deck) (int); `score` (on the last step, the
	/// chips of the last round) and `earned` (dollars this step) (float);
	/// `deck_drop` (float: the bits of card entropy the deck fell below the
	/// episode's lowest at a round start, else 0), `deck_shaping` (float: the
	/// win-kept deck shaping the step paid, part of `reward`), `deck_phi` and
	/// `deck_phi0` (float: the episode's normalised deck potential at its last
	/// round start and at its start; 0 with the shaping off), `round_start`
	/// (bool) and
	/// `deck_metrics` (5 floats: at a round start the deck's rank, suit and
	/// card entropy, its unreachable cards and its size; else 0); and for a
	/// step that played a hand `hand_played` (the hand's position in
	/// `balatro_hands()`, else `-1`), `hs_declared` (the hand declared, 12
	/// for action 0, else `-1`), `hand_score`, `played_cards`,
	/// `played_scoring`, `blue_held` and `blue_played`; `target` (the
	/// episode's target joker's position in `balatro_joker_keys()`, `-1` if
	/// untargeted) and `target_taken`, `target_sold`, `target_sold_trig`
	/// (the first sale fired the sell ability), `target_held` (bool),
	/// `target_sold_ante` (the ante of the first sale, 0 if unsold),
	/// `target_trigger_antes` (the antes the target triggered in so far) and
	/// `target_reset_antes` (the antes its built value was reset in) and
	/// `target_held_antes` (the antes it was held or triggered in); and
	/// `shop_tilt` (bool: the episode is a new run with the shop tilt on).
	///
	/// After a step that ends the game, call `reset_into`. Raises
	/// `ValueError`, and takes no step, for an array of the wrong shape or
	/// not C-contiguous.
	#[expect(
		clippy::too_many_arguments,
		clippy::needless_pass_by_value,
		reason = "one Python call passes the action, its picks and the five output arrays, and pyo3 hands `picks` over as an owned Vec"
	)]
	fn step_into<'py>(
		&mut self, py: Python<'py>, action: i32, picks: Vec<i32>,
		obs: &Bound<'py, PyArrayDyn<f32>>, sel: &Bound<'py, PyArrayDyn<f32>>,
		mask: &Bound<'py, PyArrayDyn<u8>>, specs: &Bound<'py, PyArrayDyn<i32>>,
		hctx: &Bound<'py, PyArrayDyn<i32>>,
	) -> PyResult<Bound<'py, PyDict>> {
		let mut out = Outputs::borrow(
			py,
			&[],
			obs,
			sel,
			mask,
			specs,
			hctx,
			self.env.hand_ctx_len(),
		)?;
		let buffers = out.buffers()?;
		let info = self.env.step_select(action, &picks);
		buffers.write(&mut self.env);
		step_info_to_dict(py, &info)
	}

	/// The length of the hand context (`hctx`): 32, and with `joker_filters`
	/// the filter's part after it: the filter's joker slots, the triggerable
	/// ones (bit sets), then `joker_filter_sels` pick sets the filter allows
	/// and as many sets of the selection verbs each is legal for (0 past the
	/// list).
	#[getter]
	fn hand_ctx_len(&self) -> usize {
		self.env.hand_ctx_len()
	}

	/// Writes the env's boss-fight features (`BalEnv::write_fight_obs`) to
	/// `out`, a float32 array of `FIGHT_LEN`.
	///
	/// Raises `ValueError`, and writes nothing, for an array of another shape
	/// or not C-contiguous.
	fn fight_obs_into(&self, mut out: PyReadwriteArray1<'_, f32>) -> PyResult<()> {
		if out.shape() != [FIGHT_F] {
			return Err(PyValueError::new_err(format!(
				"out has shape {:?}, expected [{FIGHT_F}]",
				out.shape()
			)));
		}
		let out = out
			.as_slice_mut()
			.map_err(|_| PyValueError::new_err("out is not C-contiguous"))?;
		self.env.write_fight_obs(out);
		Ok(())
	}

	/// Writes the env's 28-boss cycle-status features (`BalEnv::write_boss_obs`)
	/// to `out`, a float32 array of `BOSS_OBS_LEN`.
	///
	/// Raises `ValueError`, and writes nothing, for an array of another shape
	/// or not C-contiguous.
	fn boss_obs_into(&self, mut out: PyReadwriteArray1<'_, f32>) -> PyResult<()> {
		if out.shape() != [BOSS_OBS_F] {
			return Err(PyValueError::new_err(format!(
				"out has shape {:?}, expected [{BOSS_OBS_F}]",
				out.shape()
			)));
		}
		let out = out
			.as_slice_mut()
			.map_err(|_| PyValueError::new_err("out is not C-contiguous"))?;
		self.env.write_boss_obs(out);
		Ok(())
	}

	/// Writes the env's 20-slot live game-rules features (`BalEnv::write_rule_obs`)
	/// to `out`, a float32 array of `RULE_OBS_LEN`.
	///
	/// Raises `ValueError`, and writes nothing, for an array of another shape
	/// or not C-contiguous.
	fn rule_obs_into(&self, mut out: PyReadwriteArray1<'_, f32>) -> PyResult<()> {
		if out.shape() != [RULE_OBS_F] {
			return Err(PyValueError::new_err(format!(
				"out has shape {:?}, expected [{RULE_OBS_F}]",
				out.shape()
			)));
		}
		let out = out
			.as_slice_mut()
			.map_err(|_| PyValueError::new_err("out is not C-contiguous"))?;
		self.env.write_rule_obs(out);
		Ok(())
	}

	/// Writes the env's pre-aggregated 13-rank draw-pile features (`BalEnv::write_deck_rank_obs`)
	/// to `out`, a float32 array of `DECK_RANK_OBS_LEN`.
	fn deck_rank_obs_into(&self, mut out: PyReadwriteArray1<'_, f32>) -> PyResult<()> {
		if out.shape() != [DECK_RANK_OBS_F] {
			return Err(PyValueError::new_err(format!(
				"out has shape {:?}, expected [{DECK_RANK_OBS_F}]",
				out.shape()
			)));
		}
		let out = out
			.as_slice_mut()
			.map_err(|_| PyValueError::new_err("out is not C-contiguous"))?;
		self.env.write_deck_rank_obs(out);
		Ok(())
	}

	/// Sets the deck and the stake of the new runs that later resets start.
	/// Raises `ValueError`, and changes neither, if one of them is unknown.
	fn set_deck(&mut self, deck: &str, stake: u8) -> PyResult<()> {
		let (back, stake) = parse_deck(deck, stake)?;
		self.env.set_deck(back, stake);
		Ok(())
	}

	/// Updates the specialist / expert schedule values for subsequent fresh runs.
	fn set_expert_schedule(&mut self, s: (f32, f32, f32, f32, f32, f32, f32)) {
		self.env.set_expert_schedule(ExpertSchedule {
			ban_jokers_frac: s.0,
			target_frac: s.1,
			ban_keep_prob: s.2,
			ban_perishable_prob: s.3,
			boost_mult: s.4,
			boost_perishable_prob: s.5,
			other_perishable_mult: s.6,
		});
	}

	/// Makes later resets start from point `id` of `pool`, which keeps its
	/// own deck and stake. A `pool` of `None` or an `id` of `-1` goes back
	/// to new runs. Raises `ValueError` for any other id the pool does not
	/// hold.
	///
	/// With `reseed`, a reset restarts the game's random streams from its
	/// seed. Cards already dealt are not dealt again: a point inside a round
	/// keeps its hand and the order of its draw pile, so the cards drawn
	/// until the round ends are the same under every seed. Without it the
	/// game replays the randomness of the recorded run.
	fn set_start(&mut self, pool: Option<&PyStartPool>, id: i32, reseed: bool) -> PyResult<()> {
		self.env.set_start(start_point(pool, id)?, reseed);
		Ok(())
	}

	/// The joker activation counts since the last call (option
	/// `joker_activation_stats`): an int64 array `(150, 2)` in
	/// `balatro_joker_keys()` order, the antes each joker was held in and
	/// the antes it triggered in, over the finished antes of new runs; all
	/// 0 with the option off. The counts start over.
	fn take_joker_activation<'py>(
		&mut self, py: Python<'py>,
	) -> PyResult<Bound<'py, PyArray2<i64>>> {
		let mut sum = [[0i64; 2]; N_JOKERS];
		add_activation(&mut sum, &self.env.take_joker_activation());
		activation_array(py, &sum)
	}

	/// The id of the start point the game started from, `-1` for a new run.
	fn episode_start(&self) -> i32 {
		self.env.episode_start().unwrap_or(-1)
	}

	/// The `.bal` script of the game so far (`StartPool.add` replays it), or
	/// `""` if the env does not `record`.
	fn script(&self) -> &str {
		self.env.script()
	}

	/// The game's playing cards and round counters, for deck-fixing metrics:
	///
	/// - `cards`, uint8 `(n, 3)`: (rank id 2..14, suit 0..3 in Spades,
	///   Hearts, Clubs, Diamonds order, enhancement id with 6 = Stone) of
	///   every card the run owns. The first `n_deck` rows are the draw pile,
	///   the next `n_hand` the hand in order, then the played and the
	///   discarded cards.
	/// - `hand_size`, `hands_left`, `discards_left`, `hands_played`,
	///   `discards_used`, `selecting_hand`, `ante`, `round`.
	/// - `consumables` and `jokers` (their kinds), `n_consumables`,
	///   `n_jokers`, `dollars`.
	fn deck_stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
		deck_stats_dict(py, self.env.game())
	}

	/// The deck's card entropy (bits) now, and its lowest at a round start
	/// this episode.
	fn deck_entropy(&self) -> (f64, f64) {
		self.env.deck_entropy()
	}
}
