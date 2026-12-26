//! Replays `.bal` scripts and writes, for every step of each, one JSON line
//! `{"a": line, "s": state dump, "t": scoring trace}` to stdout, then
//! `{"end": true, "err": null | reason}` after each script. The first step of
//! a script is the new run (`"a": ""`). Each trace entry is
//! `[source, slot or hand, effect, value or null]`.
//!
//! `cargo run --release --features score-trace --example rich_steps -- A.bal B.bal`
//! (or `-` to read the paths from stdin, one per line).

use std::io::{self, BufRead as _, BufWriter, Write as _};
use std::{env, fs};

use serde_json::{Value, json};
use sim::balatro::replay_steps;
use sim::score_trace::{ScoreEffect, ScoreEvent, ScoreSource};

fn trace_entry(e: &ScoreEvent) -> Value {
	let (kind, at) = match e.source {
		ScoreSource::Hand(h) => ("hand", json!(h.name())),
		ScoreSource::Played(i) => ("played", json!(i)),
		ScoreSource::Held(i) => ("held", json!(i)),
		ScoreSource::Joker(i) => ("joker", json!(i)),
		ScoreSource::Consumable(i) => ("consumable", json!(i)),
		ScoreSource::Deck => ("deck", Value::Null),
	};
	let (effect, value) = match e.effect {
		ScoreEffect::Chips(v) => ("chips", Some(v)),
		ScoreEffect::Mult(v) => ("mult", Some(v)),
		ScoreEffect::XMult(v) => ("xmult", Some(v)),
		ScoreEffect::Dollars(v) => ("dollars", Some(v)),
		ScoreEffect::Balance(v) => ("balance", Some(v)),
		ScoreEffect::Score(v) => ("score", Some(v)),
		ScoreEffect::Message => ("message", None),
		ScoreEffect::Scoring => ("scoring", None),
		ScoreEffect::Retrigger => ("retrigger", None),
		ScoreEffect::Debuffed => ("debuffed", None),
		ScoreEffect::LevelUp => ("level_up", None),
		ScoreEffect::NotAllowed => ("not_allowed", None),
	};
	json!([kind, at, effect, value])
}

fn main() -> io::Result<()> {
	let mut paths: Vec<String> = env::args().skip(1).collect();
	if paths == ["-"] {
		paths = io::stdin().lock().lines().collect::<io::Result<_>>()?;
	}
	let mut out = BufWriter::new(io::stdout().lock());
	for path in &paths {
		let script = fs::read_to_string(path)?;
		let mut failed: Option<io::Error> = None;
		let replayed = replay_steps(&script, |_, line, game| {
			if failed.is_some() {
				return;
			}
			if line.is_empty() {
				game.record_scoring(true);
			}
			let trace: Vec<Value> = game.take_scoring().iter().map(trace_entry).collect();
			let rec = json!({"a": line, "s": game.to_dump(), "t": trace});
			if let Err(e) = writeln!(out, "{rec}") {
				failed = Some(e);
			}
		});
		if let Some(e) = failed {
			return Err(e);
		}
		let err = replayed.err().map(|e| e.to_string());
		writeln!(out, "{}", json!({"end": true, "err": err}))?;
	}
	out.flush()
}
