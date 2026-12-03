//! Stands in for `state.rs` off Windows, where the game's `lua51.dll` cannot
//! load: no Lua state can exist, so the oracle compiles but never runs.

use std::ffi::CStr;
use std::path::Path;

use super::{LoadError, LuaError};

#[derive(Debug)]
pub enum State {}

impl State {
	pub fn new(_dll: &Path) -> Result<State, LoadError> {
		Err(LoadError::Unsupported)
	}

	pub fn exec(&mut self, _code: &str) -> Result<(), LuaError> {
		match *self {}
	}

	pub fn eval(&mut self, _code: &str) -> Result<String, LuaError> {
		match *self {}
	}

	pub fn call(&mut self, _name: &CStr, _arg: &str) -> Result<String, LuaError> {
		match *self {}
	}
}
