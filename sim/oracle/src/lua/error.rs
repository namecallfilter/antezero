use std::error::Error;
use std::ffi::c_int;
use std::path::PathBuf;
use std::string::FromUtf8Error;
use std::{fmt, io};

/// Why the `LuaJIT` library gave no Lua state.
#[derive(Debug)]
pub enum LoadError {
	/// The DLL's path could not be made absolute.
	Path { dll: PathBuf, source: io::Error },
	/// The library could not be loaded (Windows' `GetLastError` code or
	/// `dlerror`'s message).
	Library { dll: PathBuf, reason: String },
	/// The library lacks this Lua C API function.
	MissingSymbol(&'static str),
	/// No library to load: `BALATRO_LUA51` is not set and the platform has
	/// no default.
	NoLibrary,
	/// `luaL_newstate` returned null.
	NewState,
	/// Neither Windows nor Unix: no library can load.
	Unsupported,
}

impl fmt::Display for LoadError {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		match self {
			LoadError::Path { dll, source } => write!(f, "{}: {source}", dll.display()),
			LoadError::Library { dll, reason } => {
				write!(f, "could not load {} ({reason})", dll.display())
			}
			LoadError::MissingSymbol(name) => write!(f, "missing symbol {name}"),
			LoadError::NoLibrary => {
				f.write_str("no LuaJIT library: set BALATRO_LUA51 to libluajit-5.1.so")
			}
			LoadError::NewState => f.write_str("luaL_newstate failed"),
			LoadError::Unsupported => {
				f.write_str("the oracle needs Windows or Unix to load LuaJIT")
			}
		}
	}
}

impl Error for LoadError {}

/// A Lua chunk or call that failed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LuaError {
	/// Loading or running the code raised this message.
	Raised(String),
	/// The code raised an error value that is not a string (its Lua type code).
	RaisedValue { lua_type: c_int },
	/// The code returned a value of this Lua type, not a string, number or `nil`.
	NotAString { lua_type: c_int },
	/// The returned string is not UTF-8.
	NotUtf8(FromUtf8Error),
}

impl fmt::Display for LuaError {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		match self {
			LuaError::Raised(message) => f.write_str(message),
			LuaError::RaisedValue { lua_type } => write!(f, "error value of Lua type {lua_type}"),
			LuaError::NotAString { lua_type } => {
				write!(f, "expected a string result, got Lua type {lua_type}")
			}
			LuaError::NotUtf8(e) => write!(f, "the result is not UTF-8: {e}"),
		}
	}
}

impl Error for LuaError {}
