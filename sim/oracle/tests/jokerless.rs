//! The Jokerless challenge against the real game, deep into the run. A
//! random policy rarely gets past ante 3 without jokers (`difftest ...
//! c_jokerless_1` covers those antes from the run's start), so here the
//! game's challenge run is taken to a later ante with every poker hand
//! scoring enough to beat its blinds, and past the win into Endless Mode for
//! the starts beyond ante 8. It plays on through shops (its money topped up
//! on entering each), packs, tags and bosses, the showdown bosses of antes
//! 8 and 16 among them; it is read into the simulator from its state dump,
//! and then both play the same commands, compared after every one (state
//! and timeline, as in `oracle::difftest`). It needs the game's `LuaJIT`
//! and scripts, so it only runs when asked for:
//! `cargo test -p oracle --test jokerless -- --include-ignored`.

use oracle::command::Start;
use oracle::difftest::{self, Checks, Comparison};
use oracle::policy::{CLI_SEED_MIX, Policy};
use oracle::{Oracle, canon};
use sim::data::Boss;
use sim::game::Game;
use sim::{Challenge, Stake, num};

/// The antes the runs start at, each with whether the run is past its win
/// (Endless Mode).
const STARTS: [(i32, bool); 8] = [
	(2, false),
	(4, false),
	(6, false),
	(7, false),
	(9, true),
	(12, true),
	(14, true),
	(15, true),
];
const ROUNDS: u64 = 4;
const STEPS: usize = 400;

#[test]
#[ignore = "needs the game's LuaJIT and scripts; run with --include-ignored"]
fn deep_jokerless_runs_are_the_game() {
	let mut o = Oracle::require();
	let challenge = Challenge::Jokerless;
	let (mut steps, mut max_ante, mut showdowns) = (0, 0, 0);
	for n in 0..ROUNDS * u64::try_from(STARTS.len()).expect("a few starts") {
		let (ante, endless) = num::pick_of(&STARTS, n);
		let seed = format!("J{n:07}");
		let start = Start {
			seed: &seed,
			back: challenge.back(),
			stake: num::pick_of(&Stake::ALL, n / 2),
			challenge: Some(challenge),
		};
		o.command(&start.to_lua()).expect("the run starts");
		o.exec(&format!(
			"G.GAME.won, G.GAME.win_notified = {endless}, {endless}
			G.GAME.round_resets.ante = {ante}
			for _, h in pairs(G.GAME.hands) do h.chips, h.mult = 1e100, 1e100 end"
		))
		.expect("the run goes on at a later ante");
		let mut j = o.command_json("H.state()").expect("the harness dumps");
		let mut g = Game::from_dump(&j).unwrap_or_else(|e| panic!("{seed}: {e}"));
		assert_eq!(g.setup.challenge, Some(challenge));
		g.setup.endless = endless;
		let mut policy = Policy::new(n.wrapping_mul(CLI_SEED_MIX), 0.05).with_top_up(Some(60.0));
		let mut history = Vec::new();
		let mut last_boss = None;
		for step in 0..STEPS {
			let failure = if step == 0 {
				let d = canon::diff(&canon::from_sim(&g), &canon::from_lua(&j));
				(!d.is_empty()).then(|| {
					d.iter()
						.take(12)
						.map(ToString::to_string)
						.collect::<Vec<_>>()
						.join("; ")
				})
			} else {
				match difftest::compare(&g, &j, Checks::Timeline) {
					Comparison::Diverged(m) => Some(m.to_string()),
					Comparison::Match | Comparison::FrameOffset(_) => None,
				}
			};
			if let Some(f) = failure {
				panic!(
					"{seed} from ante {ante}, step {step}: {f}\nafter the commands {:?}",
					&history[history.len().saturating_sub(12)..]
				);
			}
			let boss = g.blind_select.boss;
			if boss.boss() == Some(Boss::Showdown) && last_boss != Some(boss) {
				showdowns += 1;
			}
			last_boss = Some(boss);
			let Some(command) = policy
				.advance(&mut g)
				.unwrap_or_else(|e| panic!("{seed}: {e}"))
			else {
				break;
			};
			history.push(command.to_string());
			j = o.command_json(&command.to_lua()).expect("the harness acts");
			steps += 1;
			max_ante = max_ante.max(g.run.ante);
		}
	}
	println!("{steps} steps, up to ante {max_ante}, {showdowns} showdown bosses rolled");
	assert!(
		steps > 5000 && max_ante >= 16 && showdowns >= 8,
		"{steps} steps, up to ante {max_ante}, {showdowns} showdown bosses"
	);
}
