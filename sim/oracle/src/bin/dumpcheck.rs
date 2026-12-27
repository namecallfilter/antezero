//! The state dump importer checked against the real game (see
//! `oracle::dumpcheck`).
//!
//! Usage: `dumpcheck [games=30] [first_seed=1] [max_steps=400]
//! [import_rate=0.1] [inject_rate=0.1] [challenge=none]`. Game `n` uses seed
//! `D<first_seed + n>`, the `n`-th deck (of all of them, in turn; a
//! challenge's own deck with a challenge such as `c_jokerless_1`) and the
//! `n`-th stake; `ORACLE_TOP_UP` as for `difftest`. Exits with status 1 if
//! any check failed.

use std::collections::BTreeMap;
use std::env;
use std::error::Error;
use std::process::ExitCode;
use std::str::FromStr;

use oracle::command::Start;
use oracle::difftest::{self, GameSpec};
use oracle::policy::CLI_SEED_MIX;
use oracle::{Oracle, dumpcheck};
use sim::data::Back;
use sim::{Challenge, Stake, num};

const USAGE: &str =
	"usage: dumpcheck [games] [first_seed] [max_steps] [import_rate] [inject_rate] [challenge]";

fn arg<T: FromStr>(a: &[String], i: usize, name: &str, default: T) -> Result<T, Box<dyn Error>> {
	match a.get(i) {
		None => Ok(default),
		Some(s) => Ok(s.parse().map_err(|_| format!("bad {name} {s:?}"))?),
	}
}

fn run() -> Result<ExitCode, Box<dyn Error>> {
	let a: Vec<String> = env::args().skip(1).collect();
	if a.len() > 6 {
		return Err("too many arguments".into());
	}
	let games: u64 = arg(&a, 0, "games", 30)?;
	let first: u64 = arg(&a, 1, "first_seed", 1)?;
	let max_steps: usize = arg(&a, 2, "max_steps", 400)?;
	let import_rate: f64 = arg(&a, 3, "import_rate", 0.1)?;
	let inject_rate: f64 = arg(&a, 4, "inject_rate", 0.1)?;
	if !(0.0..=1.0).contains(&import_rate) || !(0.0..=1.0).contains(&inject_rate) {
		return Err("import_rate and inject_rate must be in [0, 1]".into());
	}
	let end = first
		.checked_add(games)
		.ok_or("first_seed + games overflows")?;
	let challenge: Option<Challenge> = match a.get(5).map(String::as_str) {
		None | Some("none") => None,
		Some(c) => Some(c.parse()?),
	};
	let backs: Vec<Back> = match challenge {
		Some(c) => vec![c.back()],
		None => Back::simulated().collect(),
	};
	let top_up = difftest::env_top_up()?;
	let mut o = Oracle::new()?;
	let (mut ok, mut steps, mut followed) = (0, 0, 0);
	let mut imports: BTreeMap<&str, usize> = BTreeMap::new();
	for id in first..end {
		let seed = format!("D{id:07}");
		let back = backs[num::pick(id, backs.len())];
		let stake = Stake::ALL[num::pick(id, Stake::ALL.len())];
		let spec = GameSpec {
			start: Start {
				seed: &seed,
				back,
				stake,
				challenge,
			},
			max_steps,
			policy_seed: id.wrapping_mul(CLI_SEED_MIX),
			inject_rate,
			top_up,
		};
		let at = format!("{seed} {} stake {}", back.key(), u8::from(stake));
		match dumpcheck::check_game(&mut o, &spec, import_rate) {
			Ok(s) => {
				ok += 1;
				let n: usize = s.imports.values().sum();
				println!(
					"ok   {at}: {} steps, ante {}, {n} imports, {} followed steps",
					s.steps, s.max_ante, s.followed
				);
				steps += s.steps;
				followed += s.followed;
				for (phase, n) in s.imports {
					*imports.entry(phase).or_default() += n;
				}
			}
			Err(e) => println!("FAIL {at}: {e}"),
		}
	}
	let n: usize = imports.values().sum();
	println!(
		"{ok}/{games} games passed: {steps} steps, {n} imports ({imports:?}), {followed} followed steps"
	);
	Ok(if ok == games {
		ExitCode::SUCCESS
	} else {
		ExitCode::FAILURE
	})
}

fn main() -> ExitCode {
	match run() {
		Ok(code) => code,
		Err(e) => {
			eprintln!("dumpcheck: {e}\n{USAGE}");
			ExitCode::from(2)
		}
	}
}
