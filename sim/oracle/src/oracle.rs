use std::error::Error;
use std::ffi::CStr;
use std::path::{Path, PathBuf};
use std::{env, fmt};

use serde_json::Value;

use crate::lua::{LoadError, LuaError, State};

/// The harness' entry point: it evaluates one Lua expression (see `lua/harness.lua`).
const HARNESS_ENTRY: &CStr = c"oracle";

/// The `LuaJIT` library: `BALATRO_LUA51`, else (on Windows) the Steam
/// install's `lua51.dll`. Elsewhere there is no default: point
/// `BALATRO_LUA51` at a `libluajit-5.1.so`.
#[must_use]
pub fn default_dll() -> Option<PathBuf> {
	if let Some(p) = env::var_os("BALATRO_LUA51") {
		return Some(PathBuf::from(p));
	}
	cfg!(windows)
		.then(|| PathBuf::from(r"C:\Program Files (x86)\Steam\steamapps\common\Balatro\lua51.dll"))
}

/// The extracted game scripts: `BALATRO_SRC`, else `reference/balatro` in the repository.
#[must_use]
pub fn default_src() -> PathBuf {
	if let Some(p) = env::var_os("BALATRO_SRC") {
		return PathBuf::from(p);
	}
	Path::new(env!("CARGO_MANIFEST_DIR")).join("../../reference/balatro")
}

fn lua_dir() -> PathBuf {
	Path::new(env!("CARGO_MANIFEST_DIR")).join("lua")
}

/// Whether the bare `LuaJIT` state can be created on this machine.
#[must_use]
pub fn dll_available() -> bool {
	default_dll().is_some_and(|p| p.exists())
}

/// Whether the full game harness can run on this machine.
#[must_use]
pub fn available() -> bool {
	dll_available() && default_src().join("game.lua").exists()
}

/// `s` as a Lua 5.1 string literal.
#[must_use]
pub fn lua_str(s: &str) -> String {
	use std::fmt::Write;

	let mut out = String::with_capacity(s.len() + 2);
	out.push('"');
	for &b in s.as_bytes() {
		match b {
			b'"' => out.push_str("\\\""),
			b'\\' => out.push_str("\\\\"),
			0x20..=0x7e => out.push(char::from(b)),
			// Control and non-ASCII bytes as decimal escapes (byte exact).
			_ => write!(out, "\\{b:03}").expect("writing to a String cannot fail"),
		}
	}
	out.push('"');
	out
}

/// The path `p` as a Lua string literal, with forward slashes (which Lua's
/// `dofile` and `package.path` take on Windows too).
#[must_use]
pub fn lua_path(p: &Path) -> String {
	lua_str(&p.display().to_string().replace('\\', "/"))
}

/// Why [`Oracle::new`] failed.
#[derive(Debug)]
pub enum InitError {
	/// The DLL gave no Lua state.
	Load(LoadError),
	/// The harness raised an error while loading.
	Harness(LuaError),
}

impl From<LoadError> for InitError {
	fn from(e: LoadError) -> Self {
		InitError::Load(e)
	}
}

impl From<LuaError> for InitError {
	fn from(e: LuaError) -> Self {
		InitError::Harness(e)
	}
}

impl fmt::Display for InitError {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		match self {
			InitError::Load(e) => e.fmt(f),
			InitError::Harness(e) => e.fmt(f),
		}
	}
}

impl Error for InitError {}

/// Why [`Oracle::command_json`] failed.
#[derive(Debug)]
pub enum ReplyError {
	/// The command raised an error.
	Lua(LuaError),
	/// The reply is not JSON.
	Json(serde_json::Error),
}

impl fmt::Display for ReplyError {
	fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
		match self {
			ReplyError::Lua(e) => e.fmt(f),
			ReplyError::Json(e) => write!(f, "the reply is not JSON: {e}"),
		}
	}
}

impl Error for ReplyError {}

/// A live `LuaJIT` state, optionally running the Balatro harness.
#[derive(Debug)]
pub struct Oracle {
	lua: State,
}

impl Oracle {
	/// The full harness, for a test that needs the game.
	///
	/// # Panics
	///
	/// If the game's `lua51.dll` and scripts are missing, or the harness does not load.
	#[must_use]
	pub fn require() -> Self {
		assert!(
			available(),
			"the oracle needs the game's lua51.dll and scripts (see oracle/src/lib.rs)"
		);
		Self::new().expect("the harness loads (`available()` holds)")
	}

	/// A bare `LuaJIT` state, for a test that needs the DLL only.
	///
	/// # Panics
	///
	/// If `lua51.dll` is missing or does not load.
	#[must_use]
	pub fn require_bare() -> Self {
		assert!(
			dll_available(),
			"the oracle needs the game's lua51.dll (see oracle/src/lib.rs)"
		);
		Self::new_bare().expect("lua51.dll loads (`dll_available()` holds)")
	}

	/// Loads `lua51.dll` and creates a bare `LuaJIT` state (no harness).
	///
	/// # Errors
	///
	/// Returns why the DLL could not be loaded or the state not created.
	pub fn new_bare() -> Result<Self, LoadError> {
		let dll = default_dll().ok_or(LoadError::NoLibrary)?;
		Ok(Oracle {
			lua: State::new(&dll)?,
		})
	}

	/// Loads the full headless game harness.
	///
	/// # Errors
	///
	/// Returns why the DLL or the harness could not be loaded.
	pub fn new() -> Result<Self, InitError> {
		let mut o = Self::new_bare()?;
		let boot = format!(
			"HARNESS_SRC = {}\nHARNESS_DIR = {}\npackage.path = HARNESS_DIR..'/?.lua;'..HARNESS_SRC..'/?.lua;'..package.path\nrequire('harness')",
			lua_path(&default_src()),
			lua_path(&lua_dir())
		);
		o.exec(&boot)?;
		Ok(o)
	}

	/// Runs a chunk of Lua code.
	///
	/// # Errors
	///
	/// Returns the Lua error message.
	pub fn exec(&mut self, code: &str) -> Result<(), LuaError> {
		self.lua.exec(code)
	}

	/// Evaluates a Lua chunk that returns a string (or a number; `nil`
	/// gives an empty string).
	///
	/// # Errors
	///
	/// Returns the Lua error message, or what the chunk returned instead.
	pub fn eval(&mut self, code: &str) -> Result<String, LuaError> {
		self.lua.eval(code)
	}

	/// Evaluates the harness expression `expr` (such as `H.act{...}`) and
	/// returns its string result (as [`eval`](Self::eval)), with a traceback
	/// on errors.
	///
	/// # Errors
	///
	/// Returns the Lua error message, or what the expression returned instead.
	pub fn command(&mut self, expr: &str) -> Result<String, LuaError> {
		self.lua.call(HARNESS_ENTRY, expr)
	}

	/// [`command`](Self::command), with the reply read as JSON.
	///
	/// # Errors
	///
	/// Returns the Lua error, or why the reply is not JSON.
	pub fn command_json(&mut self, expr: &str) -> Result<Value, ReplyError> {
		let reply = self.command(expr).map_err(ReplyError::Lua)?;
		serde_json::from_str(&reply).map_err(ReplyError::Json)
	}
}
