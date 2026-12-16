//! A shared library loaded with `dlopen` (Linux, macOS).

use std::ffi::{CStr, CString, c_char, c_int, c_void};
use std::os::unix::ffi::OsStrExt;
use std::path::Path;

use super::LoadError;

unsafe extern "C" {
	fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
	fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
	fn dlclose(handle: *mut c_void) -> c_int;
	fn dlerror() -> *mut c_char;
}
const RTLD_NOW: c_int = 2;

/// A loaded shared library, unloaded on drop.
#[derive(Debug)]
pub struct Library(*mut c_void);

impl Drop for Library {
	fn drop(&mut self) {
		// SAFETY: `self.0` is the handle `dlopen` returned, released only here.
		unsafe { dlclose(self.0) };
	}
}

impl Library {
	/// Loads the library at `path`.
	pub fn open(path: &Path) -> Result<Library, LoadError> {
		let library_error = |reason: String| LoadError::Library {
			dll: path.to_path_buf(),
			reason,
		};
		let name = CString::new(path.as_os_str().as_bytes())
			.map_err(|_| library_error("the path holds a NUL byte".to_owned()))?;
		// SAFETY: `name` is a NUL-terminated path that outlives the call.
		let handle = unsafe { dlopen(name.as_ptr(), RTLD_NOW) };
		if handle.is_null() {
			// SAFETY: `dlerror` returns null or a NUL-terminated message,
			// copied here before any other `dl*` call.
			let message = unsafe { dlerror() };
			let reason = if message.is_null() {
				"dlopen failed".to_owned()
			} else {
				// SAFETY: a non-null `dlerror` result is a NUL-terminated string.
				unsafe { CStr::from_ptr(message) }
					.to_string_lossy()
					.into_owned()
			};
			return Err(library_error(reason));
		}
		Ok(Library(handle))
	}

	/// The address of the exported symbol `name`, null if there is none.
	pub fn symbol(&self, name: &CStr) -> *mut c_void {
		// SAFETY: `self.0` is a loaded library and `name` is NUL-terminated.
		unsafe { dlsym(self.0, name.as_ptr()) }
	}
}
