//! `BalatroCoreVecEnv`: many `BalatroCoreEnv` games stepped together on a
//! thread pool.

use numpy::ndarray::Dimension;
use numpy::{
	Element, PyArray2, PyArrayDyn, PyReadonlyArray, PyReadonlyArray1, PyReadonlyArray2,
	PyReadwriteArray2, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;
use sim::MAX_SEED_LEN;
use sim::balatro::{BalEnv, BalStepInfo, MAX_PICKS, N_JOKERS, PRIV_SIZE, is_script_seed};

use super::env::{activation_array, add_activation, config, config_error};
use super::outputs::Outputs;
use super::start_pool::{PyStartPool, push_point, start_point};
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
/// `(num_envs, 8283)`, `sel` float32 `(num_envs, 44)`, `masks` uint8
/// `(num_envs, 152)`, `specs` int32 `(num_envs, 32, 3)` and `hctx` int32
/// `(num_envs, hand_ctx_len)`, all C-contiguous.
///
/// Raises `ValueError` for what `BalatroCoreEnv` refuses and for a
/// `num_envs` or `threads` of 0.
#[pyclass(name = "BalatroCoreVecEnv", module = "antezero_sim")]
pub(crate) struct PyBalatroVecEnv {
	envs: Vec<BalEnv>,
	pool: rayon::ThreadPool,
	/// Each env's hand context length (`BalEnv::hand_ctx_len`).
	hctx_len: usize,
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
		let hctx_len = cfg.hand_ctx_len();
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
			hctx_len,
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
		let mut out = Outputs::borrow(py, &[n], obs, sel, masks, specs, hctx, self.hctx_len)?;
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
		let mut out = Outputs::borrow(py, &[n], obs, sel, masks, specs, hctx, self.hctx_len)?;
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
	/// `won`, `illegal`, `dead_end`, `reorder_unneeded`, `round_start`,
	/// `target_taken`, `target_sold`, `target_sold_trig` and `target_held`,
	/// int32 `target_sold_ante`, `target_trigger_antes`, `target_reset_antes`
	/// and `target_held_antes`,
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
		let mut out = Outputs::borrow(py, &[n], obs, sel, masks, specs, hctx, self.hctx_len)?;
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

	/// Starts a new episode in the envs `ids` only, each with the seed index
	/// at the same position of `seeds`, and writes their rows of the five
	/// arrays (the other rows are left as they are). Each env starts as its
	/// `set_deck` and `set_start` say, like a reset in `step_all`.
	///
	/// `ids` is an int64 array `(k,)` of distinct env indices and `seeds` a
	/// uint64 array `(k,)`. Raises `ValueError`, and resets nothing, for an
	/// index that is not an env or is listed twice, for arrays of other
	/// lengths, or for an output array of the wrong shape or not
	/// C-contiguous.
	#[expect(
		clippy::too_many_arguments,
		clippy::needless_pass_by_value,
		reason = "one Python call passes the envs, their seeds and the five output arrays, and pyo3 extracts the two inputs as owned read guards"
	)]
	fn reset_some<'py>(
		&mut self, py: Python<'py>, ids: PyReadonlyArray1<'py, i64>,
		seeds: PyReadonlyArray1<'py, u64>, obs: &Bound<'py, PyArrayDyn<f32>>,
		sel: &Bound<'py, PyArrayDyn<f32>>, masks: &Bound<'py, PyArrayDyn<u8>>,
		specs: &Bound<'py, PyArrayDyn<i32>>, hctx: &Bound<'py, PyArrayDyn<i32>>,
	) -> PyResult<()> {
		let n = self.envs.len();
		let k = ids.len();
		let picked = input(&ids, "ids", &[k])?;
		let seeds = input(&seeds, "seeds", &[k])?;
		let mut plan: Vec<Option<u64>> = vec![None; n];
		for (&i, &seed) in picked.iter().zip(seeds) {
			let slot = usize::try_from(i)
				.ok()
				.and_then(|i| plan.get_mut(i))
				.ok_or_else(|| PyValueError::new_err(format!("env {i} is not an env of {n}")))?;
			if slot.replace(seed).is_some() {
				return Err(PyValueError::new_err(format!("env {i} is listed twice")));
			}
		}
		let mut out = Outputs::borrow(py, &[n], obs, sel, masks, specs, hctx, self.hctx_len)?;
		let rows = out.buffers()?.rows();
		let (pool, envs) = (&self.pool, &mut self.envs);
		py.detach(|| {
			pool.install(|| {
				envs.par_iter_mut()
					.zip(&plan)
					.zip(rows)
					.for_each(|((env, seed), row)| {
						if let Some(seed) = *seed {
							env.reset_index(seed);
							row.write(env);
						}
					});
			});
		});
		Ok(())
	}

	/// Adds a copy of env `i`'s game as it is now to `pool` as a new start
	/// point, and returns the point's id. Its script is the episode's
	/// recording so far (empty unless the env `record`s). Raises
	/// `ValueError` for an `i` that is not an env.
	fn snapshot(&self, i: usize, mut pool: PyRefMut<'_, PyStartPool>) -> PyResult<i32> {
		let env = at(&self.envs, i)?;
		Ok(push_point(
			&mut pool,
			env.game().clone(),
			env.script().to_owned(),
		))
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
		let mut out = Outputs::borrow(py, &[n], obs, sel, masks, specs, hctx, self.hctx_len)?;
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

	/// The length of each env's hand context (`hctx`): 32, and with
	/// `joker_filters` the filter's pick sets after it (see
	/// `BalatroCoreEnv.hand_ctx_len`).
	#[getter]
	fn hand_ctx_len(&self) -> usize {
		self.hctx_len
	}

	/// Writes every env's privileged observation of its game as it is now
	/// (the critic's hidden information: the next draw-pile cards in draw
	/// order, and the next ante's boss) to `out`, a float32 array
	/// `(num_envs, privileged_len)`.
	///
	/// Raises `ValueError`, and writes nothing, for an array of the wrong
	/// shape or not C-contiguous.
	fn privileged_all(
		&mut self, py: Python<'_>, mut out: PyReadwriteArray2<'_, f32>,
	) -> PyResult<()> {
		let n = self.envs.len();
		if out.shape() != [n, PRIV_SIZE] {
			return Err(PyValueError::new_err(format!(
				"out has shape {:?}, expected {:?}",
				out.shape(),
				[n, PRIV_SIZE]
			)));
		}
		let out = out
			.as_slice_mut()
			.map_err(|_| PyValueError::new_err("out is not C-contiguous"))?;
		let (pool, envs) = (&self.pool, &mut self.envs);
		py.detach(|| {
			pool.install(|| {
				envs.par_iter_mut()
					.zip(out.par_chunks_mut(PRIV_SIZE))
					.for_each(|(env, row)| env.write_privileged(row));
			});
		});
		Ok(())
	}

	/// The length of each env's privileged observation (`privileged_all`).
	#[classattr]
	fn privileged_len() -> usize {
		PRIV_SIZE
	}

	/// `BalatroCoreEnv.take_joker_activation`, summed over the envs.
	fn take_joker_activation<'py>(
		&mut self, py: Python<'py>,
	) -> PyResult<Bound<'py, PyArray2<i64>>> {
		let mut sum = [[0i64; 2]; N_JOKERS];
		for env in &mut self.envs {
			add_activation(&mut sum, &env.take_joker_activation());
		}
		activation_array(py, &sum)
	}

	/// `BalatroCoreEnv.take_joker_activation` of env `i` alone: taken right
	/// after the step that ends its episode, the counts of that game only.
	/// Raises `ValueError` for an `i` that is not an env.
	fn take_joker_activation_at<'py>(
		&mut self, py: Python<'py>, i: usize,
	) -> PyResult<Bound<'py, PyArray2<i64>>> {
		let mut sum = [[0i64; 2]; N_JOKERS];
		add_activation(
			&mut sum,
			&at_mut(&mut self.envs, i)?.take_joker_activation(),
		);
		activation_array(py, &sum)
	}

	/// The id of the start point the game of env `i` started from, `-1` for
	/// a new run. Raises `ValueError` for an `i` that is not an env.
	fn episode_start(&self, i: usize) -> PyResult<i32> {
		at(&self.envs, i).map(|env| env.episode_start().unwrap_or(-1))
	}
}
