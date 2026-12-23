mod error;
#[cfg(unix)]
#[path = "library_unix.rs"]
mod library;
#[cfg(windows)]
#[path = "library_windows.rs"]
mod library;
#[cfg(any(windows, unix))]
mod state;
#[cfg(not(any(windows, unix)))]
#[path = "unavailable.rs"]
mod state;

pub use error::{LoadError, LuaError};
pub(crate) use state::State;
