//! `BalatroCoreVecEnv`: many `BalatroCoreEnv` games stepped together on a
//! thread pool.

use numpy::ndarray::Dimension;
use numpy::{
	Element, PyArrayDyn, PyReadonlyArray, PyReadonlyArray1, PyReadonlyArray2, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;
use sim::balatro::{BalConfig, BalEnv, BalStepInfo, MAX_PICKS};

use super::env::checked;
use super::outputs::Outputs;
use super::start_pool::{PyStartPool, start_point};
use super::step_info::infos_vec_to_dict;
use crate::args::{at, at_mut, parse_deck};

/// The values of the input array `a`, named `name` in errors.
///
/// # Errors
///
/// Returns a `ValueError` if `a` does not have the shape `shape` or is not
/// C-contiguous.
fn input<'a, T: Element, D: Dimension>(
	a: &'a PyReadonlyArray<'_, T, D>, name: &str, shape: &[usize],
) -> PyResult<&'a [T]> {
	if a.shape() != shape {
		return Err(PyValueError::new_err(format!(
			"{name} has shape {:?}, expected {shape:?}",
			a.shape()
		)));
	}
	if !a.is_c_contiguous() {
		return Err(PyValueError::new_err(format!("{name} is not C-contiguous")));
	}
	Ok(a.as_slice().expect("a C-contiguous array is one slice"))
}

/// `num_envs` games stepped together on `threads` threads, each as a
/// `BalatroCoreEnv` with the same options. An env whose game ends starts
/// its next one in the same step.
///
/// The arrays of `reset_all` and `step_all` are the five of
/// `BalatroCoreEnv` with a leading axis of `num_envs`: `obs` float32
/// `(num_envs, 8282)`, `sel` float32 `(num_envs, 44)`, `masks` uint8
/// `(num_envs, 152)`, `specs` int32 `(num_envs, 32, 3)` and `hctx` int32
/// `(num_envs, 32)`, all C-contiguous.
///
/// Raises `ValueError` for what `BalatroCoreEnv` refuses and for a
/// `num_envs` or `threads` of 0.
#[pyclass(name = "BalatroCoreVecEnv", module = "antezero_sim")]
pub(crate) struct PyBalatroVecEnv {
	envs: Vec<BalEnv>,
	pool: rayon::ThreadPool,
}

#[pymethods]
impl PyBalatroVecEnv {
	#[new]
	#[pyo3(signature = (
		num_envs,
		threads = 16,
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
		reason = "pyo3 maps each of the 21 Python keyword options (RLBalatro's BalatroVecEnv options) to one parameter"
	)]
	fn new(
		num_envs: usize, threads: usize, deck: &str, stake: u8, max_steps: i32, reward_blind: f32,
		reward_win: f32, reward_win_log: bool, endless_ante: i32, reward_lose: f32,
		reward_lose_partial: bool, reward_money: bool, money_per_reward: f32, reward_chips: f32,
		reward_blue_seal: f32, reward_skip_deferred: bool, step_cost: f32, toggle_cost: f32,
		disable_softlocks: bool, obs_hide_face_down: bool, record: bool,
	) -> PyResult<PyBalatroVecEnv> {
		if num_envs == 0 {
			return Err(PyValueError::new_err("num_envs must be > 0"));
		}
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
		if threads == 0 {
			return Err(PyValueError::new_err("threads must be > 0"));
		}
		let pool = rayon::ThreadPoolBuilder::new()
			.num_threads(threads)
			.build()
			.map_err(|e| PyValueError::new_err(format!("cannot build thread pool: {e}")))?;
		let envs = pool.install(|| {
			(0..num_envs)
				.into_par_iter()
				.map(|_| BalEnv::new(cfg.clone()))
				.collect()
		});
		Ok(PyBalatroVecEnv { envs, pool })
	}

	/// Starts a game in every env and writes the five arrays. `seeds` is a
	/// uint64 array `(num_envs,)` of seed indices, one for each env's new
	/// run. Raises `ValueError`, and starts nothing, for an array of the
	/// wrong shape or not C-contiguous.
	#[expect(
		clippy::too_many_arguments,
		clippy::needless_pass_by_value,
		reason = "one Python call passes the seeds and the five output arrays, and pyo3 extracts `seeds` as an owned read guard"
	)]
	fn reset_all<'py>(
		&mut self, py: Python<'py>, seeds: PyReadonlyArray1<'py, u64>,
		obs: &Bound<'py, PyArrayDyn<f32>>, sel: &Bound<'py, PyArrayDyn<f32>>,
		masks: &Bound<'py, PyArrayDyn<u8>>, specs: &Bound<'py, PyArrayDyn<i32>>,
		hctx: &Bound<'py, PyArrayDyn<i32>>,
	) -> PyResult<()> {
		let n = self.envs.len();
		let seeds = input(&seeds, "seeds", &[n])?;
		let mut out = Outputs::borrow(py, &[n], obs, sel, masks, specs, hctx)?;
		let rows = out.buffers()?.rows();
		let (pool, envs) = (&self.pool, &mut self.envs);
		py.detach(|| {
			pool.install(|| {
				envs.par_iter_mut()
					.zip(seeds)
					.zip(rows)
					.for_each(|((env, &seed), row)| {
						env.reset_index(seed);
						row.write(env);
					});
			});
		});
		Ok(())
	}

	/// Takes one step in every env and writes the five arrays.
	///
	/// `actions` is an int32 array `(num_envs,)`. `picks` is an int32 array
	/// `(num_envs, 5)`: each env's cards as for `BalatroCoreEnv.step_into`,
	/// ended by a negative entry if there are fewer than 5. `reset_seeds` is
	/// a uint64 array `(num_envs,)`: the seed index of the game an env
	/// starts if this step ends its game; its arrays then show the new game.
	///
	/// Returns a dict with the keys of `BalatroCoreEnv.step_into`, each an
	/// array with a row per env: float32 `reward`, `earned` and `deck_drop`,
	/// float64 `score` and `hand_score`, bool `terminated`, `truncated`,
	/// `won`, `illegal`, `dead_end` and `round_start`, float32 `deck_metrics`
	/// `(num_envs, 5)`, and int32 `(num_envs,)` for the others.
	///
	/// Raises `ValueError`, and steps no env, for an array of the wrong
	/// shape or not C-contiguous.
	#[expect(
		clippy::too_many_arguments,
		clippy::needless_pass_by_value,
		reason = "one Python call passes actions, picks, reset seeds and the five output arrays, and pyo3 extracts the three inputs as owned read guards"
	)]
	fn step_all<'py>(
		&mut self, py: Python<'py>, actions: PyReadonlyArray1<'py, i32>,
		picks: PyReadonlyArray2<'py, i32>, reset_seeds: PyReadonlyArray1<'py, u64>,
		obs: &Bound<'py, PyArrayDyn<f32>>, sel: &Bound<'py, PyArrayDyn<f32>>,
		masks: &Bound<'py, PyArrayDyn<u8>>, specs: &Bound<'py, PyArrayDyn<i32>>,
		hctx: &Bound<'py, PyArrayDyn<i32>>,
	) -> PyResult<Bound<'py, PyDict>> {
		let n = self.envs.len();
		let actions = input(&actions, "actions", &[n])?;
		let picks = input(&picks, "picks", &[n, MAX_PICKS])?;
		let reset_seeds = input(&reset_seeds, "reset_seeds", &[n])?;
		let mut out = Outputs::borrow(py, &[n], obs, sel, masks, specs, hctx)?;
		let rows = out.buffers()?.rows();
		let (pool, envs) = (&self.pool, &mut self.envs);
		let infos: Vec<BalStepInfo> = py.detach(|| {
			pool.install(|| {
				envs.par_iter_mut()
					.zip(actions)
					.zip(picks.par_chunks(MAX_PICKS))
					.zip(reset_seeds)
					.zip(rows)
					.map(|((((env, &action), picks), &seed), row)| {
						let k = picks.iter().take_while(|&&c| c >= 0).count();
						let info = env.step_select(action, &picks[..k]);
						if info.terminated || info.truncated {
							env.reset_index(seed);
						}
						row.write(env);
						info
					})
					.collect()
			})
		});
		infos_vec_to_dict(py, &infos)
	}

	/// Sets the deck and the stake of the new runs env `i` starts from its
	/// next reset on. Raises `ValueError`, and changes nothing, for an
	/// unknown deck or stake or an `i` that is not an env.
	fn set_deck(&mut self, i: usize, deck: &str, stake: u8) -> PyResult<()> {
		let (back, stake) = parse_deck(deck, stake)?;
		at_mut(&mut self.envs, i)?.set_deck(back, stake);
		Ok(())
	}

	/// Turns on or off, for every env, paying the episode's return as `log10`
	/// of its best hand score (`floor(chips x mult)`) as it improves, in
	/// place of the blind, win, loss partial credit and money rewards. Raises
	/// `ValueError` when turning it on with `reward_money` set (every env
	/// shares it).
	fn set_reward_best_score(&mut self, on: bool) -> PyResult<()> {
		for env in &mut self.envs {
			env.set_reward_best_score(on)
				.map_err(|e| PyValueError::new_err(e.to_string()))?;
		}
		Ok(())
	}

	/// Sets the deck-fixing reward per bit of every env, paid on top of the
	/// other rewards: at each round start, the fall of the deck's card
	/// entropy below its lowest this episode, times `per_bit`; 0 turns it
	/// off. Raises `ValueError` for a negative or non-finite reward.
	fn set_reward_deckfix(&mut self, per_bit: f32) -> PyResult<()> {
		for env in &mut self.envs {
			env.set_reward_deckfix(per_bit)
				.map_err(|e| PyValueError::new_err(e.to_string()))?;
		}
		Ok(())
	}

	/// `BalatroCoreEnv.set_start` for env `i`. Raises `ValueError` for an
	/// `i` that is not an env, too.
	fn set_start(
		&mut self, i: usize, pool: Option<&PyStartPool>, id: i32, reseed: bool,
	) -> PyResult<()> {
		let start = start_point(pool, id)?;
		at_mut(&mut self.envs, i)?.set_start(start, reseed);
		Ok(())
	}

	/// The id of the start point the game of env `i` started from, `-1` for
	/// a new run. Raises `ValueError` for an `i` that is not an env.
	fn episode_start(&self, i: usize) -> PyResult<i32> {
		at(&self.envs, i).map(|env| env.episode_start().unwrap_or(-1))
	}
}
