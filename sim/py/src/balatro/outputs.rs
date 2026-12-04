//! The five arrays an environment writes into, borrowed for writing.

use numpy::{PyArrayDyn, PyReadwriteArrayDyn};
use pyo3::prelude::*;
use rayon::prelude::*;
use sim::balatro::{BalEnv, N_ACTIONS, N_SEL_VERBS, OBS_SIZE, SEL_F, SPEC_WIDTH};

use crate::rows::{borrow, slice};

/// The five arrays an environment writes into (see
/// `BalEnv::write_all_obs`), borrowed for writing.
pub(super) struct Outputs<'py> {
	obs: PyReadwriteArrayDyn<'py, f32>,
	sel: PyReadwriteArrayDyn<'py, f32>,
	mask: PyReadwriteArrayDyn<'py, u8>,
	specs: PyReadwriteArrayDyn<'py, i32>,
	hctx: PyReadwriteArrayDyn<'py, i32>,
	/// The length of an environment's hand context.
	hctx_len: usize,
}

impl<'py> Outputs<'py> {
	/// Borrows the arrays. Each must have the shape `lead` followed by its
	/// own: `lead` is empty for one environment and `[n]` for `n` of them;
	/// the hand context's own is `hctx_len` (`BalEnv::hand_ctx_len`).
	///
	/// # Errors
	///
	/// Returns a `ValueError` if an array has another shape or is in use.
	#[expect(
		clippy::too_many_arguments,
		reason = "the five arrays of one Python call, their leading axes, and the hand context's length, which the env's options decide"
	)]
	pub(super) fn borrow(
		py: Python<'py>, lead: &[usize], obs: &Bound<'py, PyArrayDyn<f32>>,
		sel: &Bound<'py, PyArrayDyn<f32>>, mask: &Bound<'py, PyArrayDyn<u8>>,
		specs: &Bound<'py, PyArrayDyn<i32>>, hctx: &Bound<'py, PyArrayDyn<i32>>, hctx_len: usize,
	) -> PyResult<Outputs<'py>> {
		let shape = |own: &[usize]| [lead, own].concat();
		Ok(Outputs {
			obs: borrow(obs.as_unbound(), py, &shape(&[OBS_SIZE]))?,
			sel: borrow(sel.as_unbound(), py, &shape(&[SEL_F]))?,
			mask: borrow(mask.as_unbound(), py, &shape(&[N_ACTIONS]))?,
			specs: borrow(specs.as_unbound(), py, &shape(&[N_SEL_VERBS, SPEC_WIDTH]))?,
			hctx: borrow(hctx.as_unbound(), py, &shape(&[hctx_len]))?,
			hctx_len,
		})
	}

	/// # Errors
	///
	/// Returns a `ValueError` if an array is not C-contiguous.
	pub(super) fn buffers(&mut self) -> PyResult<Buffers<'_>> {
		Ok(Buffers {
			obs: slice(&mut self.obs)?,
			sel: slice(&mut self.sel)?,
			mask: slice(&mut self.mask)?,
			specs: slice(&mut self.specs)?,
			hctx: slice(&mut self.hctx)?,
			hctx_len: self.hctx_len,
		})
	}
}

/// The values of the output arrays: all of them, or one environment's.
pub(super) struct Buffers<'a> {
	obs: &'a mut [f32],
	sel: &'a mut [f32],
	mask: &'a mut [u8],
	specs: &'a mut [i32],
	hctx: &'a mut [i32],
	hctx_len: usize,
}

impl<'a> Buffers<'a> {
	/// The buffers of each environment, for arrays whose shapes were checked
	/// to hold a row per environment.
	pub(super) fn rows(self) -> impl IndexedParallelIterator<Item = Buffers<'a>> {
		self.obs
			.par_chunks_mut(OBS_SIZE)
			.zip(self.sel.par_chunks_mut(SEL_F))
			.zip(self.mask.par_chunks_mut(N_ACTIONS))
			.zip(self.specs.par_chunks_mut(N_SEL_VERBS * SPEC_WIDTH))
			.zip(self.hctx.par_chunks_mut(self.hctx_len))
			.map(move |((((obs, sel), mask), specs), hctx)| Buffers {
				obs,
				sel,
				mask,
				specs,
				hctx,
				hctx_len: self.hctx_len,
			})
	}

	pub(super) fn write(self, env: &mut BalEnv) {
		env.write_all_obs(self.obs, self.sel, self.mask, self.specs, self.hctx);
	}
}
