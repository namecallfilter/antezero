//! `BalatroCoreEnv`: one game with `RLBalatro`'s lean actions and
//! observation.

use numpy::PyArrayDyn;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use sim::MAX_SEED_LEN;
use sim::balatro::{BalConfig, BalEnv, is_script_seed};

use super::outputs::Outputs;
use super::start_pool::{PyStartPool, deck_stats_dict, start_point};
use super::step_info::step_info_to_dict;
use crate::args::parse_deck;

/// `cfg`, checked.
///
/// # Errors
///
/// Returns a `ValueError` for a `max_steps` below 1, then for `reward_money`
/// with a `money_per_reward` that is not positive and finite.
pub(super) fn checked(cfg: BalConfig) -> PyResult<BalConfig> {
	if cfg.max_steps <= 0 {
		return Err(PyValueError::new_err(format!(
			"max_steps must be positive, got {}",
			cfg.max_steps
		)));
	}
	if cfg.reward_money && !(cfg.money_per_reward.is_finite() && cfg.money_per_reward > 0.0) {
		return Err(PyValueError::new_err(format!(
			"reward_money needs a positive, finite money_per_reward, got {}",
			cfg.money_per_reward
		)));
	}
	Ok(cfg)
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
/// - `obs`, float32 `(8282,)`: the observation (`balatro_obs_layout`);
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
/// Options: `deck` (a deck key such as `"b_red"`) and `stake` (1 to 8) of
/// new runs; `max_steps`, the steps after which an episode is truncated;
/// `reward_blind` for each blind beaten; `reward_win` for a won run, or with
/// `reward_win_log` the log10 of the chips of its last round; `endless_ante`
/// above 8 to play on after the win until that ante's boss is beaten;
/// `reward_lose` for a lost run, plus with `reward_lose_partial` the share of
/// the blind's chips that was scored; `reward_money` to pay the dollars
/// earned over `money_per_reward` in place of `reward_blind`; `reward_chips`
/// times the share of the blind's chips a played hand scores;
/// `reward_blue_seal` for each Blue Seal the deck gains;
/// `reward_skip_deferred` to pay a skipped blind when the next one is
/// beaten; `step_cost` taken from every step and `toggle_cost` from a joker
/// reorder; `disable_softlocks` to allow skipping a pack the game would be
/// stuck in; `obs_hide_face_down` to show nothing of face-down cards;
/// `record` to keep the game's script.
///
/// Raises `ValueError` for an unknown deck or stake, a `max_steps` below 1,
/// or `reward_money` with a `money_per_reward` that is not positive and
/// finite.
#[pyclass(name = "BalatroCoreEnv", module = "antezero_sim")]
pub(crate) struct PyBalatroEnv {
	env: BalEnv,
}

#[pymethods]
impl PyBalatroEnv {
	#[new]
	#[pyo3(signature = (
		deck = "b_red",
		stake = 1,
		max_steps = 5000,
		reward_blind = 1.0,
		reward_win = 10.0,
		reward_win_log = false,
		endless_ante = 0,
		reward_lose = 0.0,
		reward_lose_partial = true,
		reward_money = false,
		money_per_reward = 15.0,
		reward_chips = 0.0,
		reward_blue_seal = 0.0,
		reward_skip_deferred = false,
		step_cost = 0.0,
		toggle_cost = 0.0,
		disable_softlocks = false,
		obs_hide_face_down = false,
		record = false,
	))]
	#[expect(
		clippy::too_many_arguments,
		clippy::fn_params_excessive_bools,
		reason = "pyo3 maps each of the 19 Python keyword options (RLBalatro's BalatroEnv options) to one parameter"
	)]
	fn new(
		deck: &str, stake: u8, max_steps: i32, reward_blind: f32, reward_win: f32,
		reward_win_log: bool, endless_ante: i32, reward_lose: f32, reward_lose_partial: bool,
		reward_money: bool, money_per_reward: f32, reward_chips: f32, reward_blue_seal: f32,
		reward_skip_deferred: bool, step_cost: f32, toggle_cost: f32, disable_softlocks: bool,
		obs_hide_face_down: bool, record: bool,
	) -> PyResult<PyBalatroEnv> {
		let (back, stake) = parse_deck(deck, stake)?;
		let cfg = checked(BalConfig {
			back,
			stake,
			max_steps,
			reward_blind,
			reward_win,
			reward_win_log,
			endless_ante,
			reward_lose,
			reward_lose_partial,
			reward_money,
			money_per_reward,
			reward_chips,
			reward_blue_seal,
			reward_skip_deferred,
			step_cost,
			toggle_cost,
			disable_softlocks,
			hide_face_down: obs_hide_face_down,
			record,
			..BalConfig::default()
		})?;
		Ok(PyBalatroEnv {
			env: BalEnv::new(cfg),
		})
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
		let mut out = Outputs::borrow(py, &[], obs, sel, mask, specs, hctx)?;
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
	/// `illegal`, `dead_end` (bool); `ante`, `round`, `dollars` (negative in
	/// debt), `steps`, `blinds` (beaten this step), `softlocks_avoided`,
	/// `blue_seals` (in the deck) (int); `score` (on the last step, the
	/// chips of the last round) and `earned` (dollars this step) (float);
	/// `deck_drop` (float: the bits of card entropy the deck fell below the
	/// episode's lowest at a round start, else 0), `round_start` (bool) and
	/// `deck_metrics` (5 floats: at a round start the deck's rank, suit and
	/// card entropy, its unreachable cards and its size; else 0); and for a
	/// step that played a hand `hand_played` (the hand's position in
	/// `balatro_hands()`, else `-1`), `hs_declared` (the hand declared, 12
	/// for action 0, else `-1`), `hand_score`, `played_cards`,
	/// `played_scoring`, `blue_held` and `blue_played`.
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
		let mut out = Outputs::borrow(py, &[], obs, sel, mask, specs, hctx)?;
		let buffers = out.buffers()?;
		let info = self.env.step_select(action, &picks);
		buffers.write(&mut self.env);
		step_info_to_dict(py, &info)
	}

	/// Sets the deck and the stake of the new runs that later resets start.
	/// Raises `ValueError`, and changes neither, if one of them is unknown.
	fn set_deck(&mut self, deck: &str, stake: u8) -> PyResult<()> {
		let (back, stake) = parse_deck(deck, stake)?;
		self.env.set_deck(back, stake);
		Ok(())
	}

	/// Turns on or off paying the episode's return as `log10` of its best
	/// hand score (`floor(chips x mult)`) as it improves, in place of the
	/// blind, win, loss partial credit and money rewards. Raises `ValueError`
	/// when turning it on with `reward_money` set.
	fn set_reward_best_score(&mut self, on: bool) -> PyResult<()> {
		self.env
			.set_reward_best_score(on)
			.map_err(|e| PyValueError::new_err(e.to_string()))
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

	/// Sets the deck-fixing reward per bit, paid on top of the other rewards:
	/// at each round start, the fall of the deck's card entropy below its
	/// lowest this episode, times `per_bit`; 0 turns it off. Raises
	/// `ValueError` for a negative or non-finite reward.
	fn set_reward_deckfix(&mut self, per_bit: f32) -> PyResult<()> {
		self.env
			.set_reward_deckfix(per_bit)
			.map_err(|e| PyValueError::new_err(e.to_string()))
	}

	/// The deck's card entropy (bits) now, and its lowest at a round start
	/// this episode.
	fn deck_entropy(&self) -> (f64, f64) {
		self.env.deck_entropy()
	}
}
