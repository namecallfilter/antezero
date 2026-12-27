//! A DLL loaded with `LoadLibraryExW` (the game's `lua51.dll`).

use std::ffi::{CStr, c_char, c_int, c_void};
use std::os::windows::ffi::OsStrExt;
use std::path::{self, Path};
use std::{iter, ptr};

use super::LoadError;

/// A loaded module (`HMODULE`), only ever behind a pointer.
#[repr(C)]
struct ModuleHandle {
	_opaque: [u8; 0],
}

#[link(name = "kernel32")]
unsafe extern "system" {
	fn LoadLibraryExW(name: *const u16, file: *mut c_void, flags: u32) -> *mut ModuleHandle;
	fn GetProcAddress(module: *mut ModuleHandle, name: *const c_char) -> *mut c_void;
	fn FreeLibrary(module: *mut ModuleHandle) -> c_int;
	safe fn GetLastError() -> u32;
}
const LOAD_WITH_ALTERED_SEARCH_PATH: u32 = 0x0000_0008;

/// A loaded DLL, released on drop.
#[derive(Debug)]
pub struct Library(*mut ModuleHandle);

impl Drop for Library {
	fn drop(&mut self) {
		// SAFETY: `self.0` is the handle `LoadLibraryExW` returned, released only here.
		unsafe { FreeLibrary(self.0) };
	}
}

impl Library {
	/// Loads the DLL at `dll`.
	pub fn open(dll: &Path) -> Result<Library, LoadError> {
		// `LOAD_WITH_ALTERED_SEARCH_PATH` is undefined for a relative path.
		let dll = path::absolute(dll).map_err(|source| LoadError::Path {
			dll: dll.to_path_buf(),
			source,
		})?;
		let wide: Vec<u16> = dll.as_os_str().encode_wide().chain(iter::once(0)).collect();
		// SAFETY: `wide` is a NUL-terminated UTF-16 path that outlives the
		// call, and the reserved file handle is null as required.
		let handle = unsafe {
			LoadLibraryExW(
				wide.as_ptr(),
				ptr::null_mut(),
				LOAD_WITH_ALTERED_SEARCH_PATH,
			)
		};
		if handle.is_null() {
			return Err(LoadError::Library {
				dll,
				reason: format!("error {}", GetLastError()),
			});
		}
		Ok(Library(handle))
	}

	/// The address of the exported symbol `name`, null if there is none.
	pub fn symbol(&self, name: &CStr) -> *mut c_void {
		// SAFETY: `self.0` is a loaded module and `name` is NUL-terminated.
		unsafe { GetProcAddress(self.0, name.as_ptr()) }
	}
}
