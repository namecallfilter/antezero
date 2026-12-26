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
use sim::MAX_SEED_LEN;
use sim::balatro::{BalEnv, BalStepInfo, MAX_PICKS, is_script_seed};

use super::env::{config, config_error};
use super::outputs::Outputs;
use super::start_pool::{PyStartPool, start_point};
use super::step_info::infos_vec_to_dict;
use crate::args::{at, at_mut, parse_deck};
use crate::rows::{borrow, slice};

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

/// Validates that `seeds` has `expected` entries and every entry is a legal
/// Balatro script seed.
///
/// # Errors
///
/// Returns a `ValueError` on length mismatch or an invalid seed string.
fn validate_str_seeds(seeds: &[String], name: &str, expected: usize) -> PyResult<()> {
	if seeds.len() != expected {
		return Err(PyValueError::new_err(format!(
			"{name} has length {}, expected {expected}",
			seeds.len()
		)));
	}
	for (i, seed) in seeds.iter().enumerate() {
		if !is_script_seed(seed) {
			return Err(PyValueError::new_err(format!(
				"{name}[{i}] = {seed:?}: a seed is 1 to {MAX_SEED_LEN} bytes without whitespace or '#'"
			)));
		}
	}
	Ok(())
}

/// `num_envs` games stepped together on `threads` threads, each as a
/// `BalatroCoreEnv` with the same keyword options. An env whose game ends
/// starts its next one in the same step.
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
	#[pyo3(signature = (num_envs, threads = 16, **options))]
	fn new(
		num_envs: usize, threads: usize, options: Option<&Bound<'_, PyDict>>,
	) -> PyResult<PyBalatroVecEnv> {
		if num_envs == 0 {
			return Err(PyValueError::new_err("num_envs must be > 0"));
		}
		if threads == 0 {
			return Err(PyValueError::new_err("threads must be > 0"));
		}
		let cfg = config(options)?;
		let pool = rayon::ThreadPoolBuilder::new()
			.num_threads(threads)
			.build()
			.map_err(|e| PyValueError::new_err(format!("cannot build thread pool: {e}")))?;
		let envs: Result<Vec<BalEnv>, _> = pool.install(|| {
			(0..num_envs)
				.into_par_iter()
				.map(|_| BalEnv::try_new(cfg.clone()))
				.collect()
		});
		Ok(PyBalatroVecEnv {
			envs: envs.map_err(config_error)?,
			pool,
		})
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

	/// Starts a game in every env using string seeds (`seeds` of length
	/// `num_envs`, e.g. `"TEST0000"`) and writes the five arrays.
	///
	/// Raises `ValueError`, and starts nothing, on a length mismatch, an
	/// invalid seed string, or an output array of the wrong shape or not
	/// C-contiguous.
	#[expect(
		clippy::too_many_arguments,
		clippy::needless_pass_by_value,
		reason = "one Python call passes the seeds and the five output arrays, and pyo3 extracts `seeds` as an owned Vec<String>"
	)]
	fn reset_all_str<'py>(
		&mut self, py: Python<'py>, seeds: Vec<String>, obs: &Bound<'py, PyArrayDyn<f32>>,
		sel: &Bound<'py, PyArrayDyn<f32>>, masks: &Bound<'py, PyArrayDyn<u8>>,
		specs: &Bound<'py, PyArrayDyn<i32>>, hctx: &Bound<'py, PyArrayDyn<i32>>,
	) -> PyResult<()> {
		let n = self.envs.len();
		validate_str_seeds(&seeds, "seeds", n)?;
		let mut out = Outputs::borrow(py, &[n], obs, sel, masks, specs, hctx)?;
		let rows = out.buffers()?.rows();
		let (pool, envs) = (&self.pool, &mut self.envs);
		py.detach(|| {
			pool.install(|| {
				envs.par_iter_mut()
					.zip(&seeds)
					.zip(rows)
					.for_each(|((env, seed), row)| {
						env.reset(seed.as_str());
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
	/// `won`, `illegal`, `dead_end`, `reorder_unneeded` and `round_start`,
	/// float32 `deck_metrics`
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

	/// Takes one step in every env like `step_all`, using string
	/// `reset_seeds` (length `num_envs`) for any env whose episode ends on
	/// this step.
	#[expect(
		clippy::too_many_arguments,
		clippy::needless_pass_by_value,
		reason = "one Python call passes actions, picks, reset seeds and the five output arrays, and pyo3 extracts the inputs as owned values"
	)]
	fn step_all_str<'py>(
		&mut self, py: Python<'py>, actions: PyReadonlyArray1<'py, i32>,
		picks: PyReadonlyArray2<'py, i32>, reset_seeds: Vec<String>,
		obs: &Bound<'py, PyArrayDyn<f32>>, sel: &Bound<'py, PyArrayDyn<f32>>,
		masks: &Bound<'py, PyArrayDyn<u8>>, specs: &Bound<'py, PyArrayDyn<i32>>,
		hctx: &Bound<'py, PyArrayDyn<i32>>,
	) -> PyResult<Bound<'py, PyDict>> {
		let n = self.envs.len();
		let actions = input(&actions, "actions", &[n])?;
		let picks = input(&picks, "picks", &[n, MAX_PICKS])?;
		validate_str_seeds(&reset_seeds, "reset_seeds", n)?;
		let mut out = Outputs::borrow(py, &[n], obs, sel, masks, specs, hctx)?;
		let rows = out.buffers()?.rows();
		let (pool, envs) = (&self.pool, &mut self.envs);
		let infos: Vec<BalStepInfo> = py.detach(|| {
			pool.install(|| {
				envs.par_iter_mut()
					.zip(actions)
					.zip(picks.par_chunks(MAX_PICKS))
					.zip(&reset_seeds)
					.zip(rows)
					.map(|((((env, &action), picks), seed), row)| {
						let k = picks.iter().take_while(|&&c| c >= 0).count();
						let info = env.step_select(action, &picks[..k]);
						if info.terminated || info.truncated {
							env.reset(seed.as_str());
						}
						row.write(env);
						info
					})
					.collect()
			})
		});
		infos_vec_to_dict(py, &infos)
	}

	/// Reset selected slots without changing the other games or output rows.
	#[expect(
		clippy::too_many_arguments,
		clippy::needless_pass_by_value,
		reason = "one Python call passes seed/active inputs and five output arrays"
	)]
	fn reset_active<'py>(
		&mut self, py: Python<'py>, seeds: PyReadonlyArray1<'py, u64>,
		active: PyReadonlyArray1<'py, u8>, obs: &Bound<'py, PyArrayDyn<f32>>,
		sel: &Bound<'py, PyArrayDyn<f32>>, masks: &Bound<'py, PyArrayDyn<u8>>,
		specs: &Bound<'py, PyArrayDyn<i32>>, hctx: &Bound<'py, PyArrayDyn<i32>>,
	) -> PyResult<()> {
		let n = self.envs.len();
		let seeds = input(&seeds, "seeds", &[n])?;
		let active = input(&active, "active", &[n])?;
		let mut out = Outputs::borrow(py, &[n], obs, sel, masks, specs, hctx)?;
		let rows = out.buffers()?.rows();
		let (pool, envs) = (&self.pool, &mut self.envs);
		py.detach(|| {
			pool.install(|| {
				envs.par_iter_mut()
					.zip(seeds)
					.zip(active)
					.zip(rows)
					.for_each(|(((env, &seed), &on), row)| {
						if on != 0 {
							env.reset_index(seed);
							row.write(env);
						}
					});
			});
		});
		Ok(())
	}

	/// Step selected slots, without resetting terminal games. Terminal and
	/// inactive output rows are unchanged. Inactive info columns are defaults.
	/// A caller must reset terminal lanes before activating them again.
	#[expect(
		clippy::too_many_arguments,
		clippy::needless_pass_by_value,
		reason = "one Python call passes actions/picks/active inputs and five output arrays"
	)]
	fn step_active<'py>(
		&mut self, py: Python<'py>, actions: PyReadonlyArray1<'py, i32>,
		picks: PyReadonlyArray2<'py, i32>, active: PyReadonlyArray1<'py, u8>,
		obs: &Bound<'py, PyArrayDyn<f32>>, sel: &Bound<'py, PyArrayDyn<f32>>,
		masks: &Bound<'py, PyArrayDyn<u8>>, specs: &Bound<'py, PyArrayDyn<i32>>,
		hctx: &Bound<'py, PyArrayDyn<i32>>,
	) -> PyResult<Bound<'py, PyDict>> {
		let n = self.envs.len();
		let actions = input(&actions, "actions", &[n])?;
		let picks = input(&picks, "picks", &[n, MAX_PICKS])?;
		let active = input(&active, "active", &[n])?;
		let mut out = Outputs::borrow(py, &[n], obs, sel, masks, specs, hctx)?;
		let rows = out.buffers()?.rows();
		let (pool, envs) = (&self.pool, &mut self.envs);
		let infos: Vec<BalStepInfo> = py.detach(|| {
			pool.install(|| {
				envs.par_iter_mut()
					.zip(actions)
					.zip(picks.par_chunks(MAX_PICKS))
					.zip(active)
					.zip(rows)
					.map(|((((env, &action), picks), &on), row)| {
						if on == 0 {
							return BalStepInfo::default();
						}
						let k = picks.iter().take_while(|&&c| c >= 0).count();
						let info = env.step_select(action, &picks[..k]);
						if !info.terminated && !info.truncated {
							row.write(env);
						}
						info
					})
					.collect()
			})
		});
		infos_vec_to_dict(py, &infos)
	}

	/// Active rollout step, writing [illegal, terminated, truncated, won] into a caller-owned uint8 array (n,4).
	#[expect(
		clippy::too_many_arguments,
		clippy::needless_pass_by_value,
		reason = "one call passes actions, picks, active and preallocated output buffers"
	)]
	fn step_active_flags<'py>(
		&mut self, py: Python<'py>, actions: PyReadonlyArray1<'py, i32>,
		picks: PyReadonlyArray2<'py, i32>, active: PyReadonlyArray1<'py, u8>,
		obs: &Bound<'py, PyArrayDyn<f32>>, sel: &Bound<'py, PyArrayDyn<f32>>,
		masks: &Bound<'py, PyArrayDyn<u8>>, specs: &Bound<'py, PyArrayDyn<i32>>,
		hctx: &Bound<'py, PyArrayDyn<i32>>, flags: &Bound<'py, PyArrayDyn<u8>>,
	) -> PyResult<()> {
		let n = self.envs.len();
		let actions = input(&actions, "actions", &[n])?;
		let picks = input(&picks, "picks", &[n, MAX_PICKS])?;
		let active = input(&active, "active", &[n])?;
		let mut out = Outputs::borrow(py, &[n], obs, sel, masks, specs, hctx)?;
		let mut flag_guard = borrow(flags.as_unbound(), py, &[n, 4])?;
		let flags = slice(&mut flag_guard)?;
		let rows = out.buffers()?.rows();
		let (pool, envs) = (&self.pool, &mut self.envs);
		py.detach(|| {
			pool.install(|| {
				envs.par_iter_mut()
					.zip(actions)
					.zip(picks.par_chunks(MAX_PICKS))
					.zip(active)
					.zip(rows)
					.zip(flags.par_chunks_mut(4))
					.for_each(|(((((env, &action), picks), &on), row), flags)| {
						if on == 0 {
							flags.fill(0);
							return;
						}
						let k = picks.iter().take_while(|&&c| c >= 0).count();
						let info = env.step_select(action, &picks[..k]);
						if !info.terminated && !info.truncated {
							row.write(env);
						}
						flags.copy_from_slice(&[
							u8::from(info.illegal),
							u8::from(info.terminated),
							u8::from(info.truncated),
							u8::from(info.won),
						]);
					});
			});
		});
		Ok(())
	}

	/// Scripts of selected slots in requested order (empty when not recording).
	fn recorded_scripts(&self, slots: Vec<usize>) -> PyResult<Vec<String>> {
		slots
			.into_iter()
			.map(|i| at(&self.envs, i).map(|env| env.script().to_owned()))
			.collect()
	}

	/// Sets the deck and the stake of the new runs env `i` starts from its
	/// next reset on. Raises `ValueError`, and changes nothing, for an
	/// unknown deck or stake or an `i` that is not an env.
	fn set_deck(&mut self, i: usize, deck: &str, stake: u8) -> PyResult<()> {
		let (back, stake) = parse_deck(deck, stake)?;
		at_mut(&mut self.envs, i)?.set_deck(back, stake);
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
