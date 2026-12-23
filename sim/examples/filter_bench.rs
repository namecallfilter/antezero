//! Env throughput with and without the joker-trigger filters:
//! `cargo run --release --example filter_bench [seconds] [envs] [threads]`.
//!
//! Like `BalatroCoreVecEnv.step_all`: `envs` environments split over
//! `threads` long-lived threads, each step a random legal action with random
//! legal picks, then the observation, mask, specs and hand context written.
//! Every case runs the same seeds; the cases alternate, three rounds.

#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

use std::time::Instant;
use std::{env, thread};

use sim::balatro::{
	BalConfig, BalEnv, HS_CTX, MAX_PICKS, N_ACTIONS, N_SEL_VERBS, OBS_SIZE, SEL_F, SPEC_WIDTH,
	SelSpec, sel_verb_index, trigger_joker_slot,
};
use sim::data::ALL_JOKERS;
use sim::inject::Inject;
use sim::num;
use sim::rng::Xorshift;

/// The joker slots and hand cards the actions can name.
const N_JOKER_SLOTS: usize = 20;
const N_HAND_SLOTS: usize = 24;

/// One benchmark case.
#[derive(Clone, Copy)]
struct Case {
	name: &'static str,
	filters: bool,
	/// Jokers injected at each reset (random kinds).
	jokers: usize,
	/// Take a filter action with this chance when one is legal (in 1000s).
	use_filters_per_mille: usize,
}

/// The output arrays of one env.
struct Bufs {
	obs: Vec<f32>,
	sel: Vec<f32>,
	mask: Vec<u8>,
	specs: Vec<i32>,
	hctx: Vec<i32>,
}

fn reset(env: &mut BalEnv, seed: u64, case: Case, rng: &mut Xorshift) {
	env.reset_index(seed);
	for _ in 0..case.jokers {
		let j = ALL_JOKERS[rng.below(ALL_JOKERS.len())];
		env.game_mut().inject(Inject::joker(j));
	}
	env.refresh();
}

/// A random legal action of `b`, with random picks by the env's rule.
fn choose(env: &BalEnv, bufs: &Bufs, case: Case, rng: &mut Xorshift, picks: &mut Vec<i32>) -> i32 {
	picks.clear();
	let mut legal = [0usize; N_ACTIONS];
	let mut n = 0;
	let mut filters = [0usize; N_JOKER_SLOTS];
	let mut nf = 0;
	for (a, &m) in bufs.mask.iter().enumerate() {
		if m == 0 {
			continue;
		}
		if trigger_joker_slot(a).is_some() {
			filters[nf] = a;
			nf += 1;
		} else {
			legal[n] = a;
			n += 1;
		}
	}
	let use_filter = nf > 0 && (n == 0 || rng.below(1000) < case.use_filters_per_mille);
	let a = if use_filter {
		filters[rng.below(nf)]
	} else if n > 0 {
		legal[rng.below(n)]
	} else {
		return 0;
	};
	if let Some(v) = sel_verb_index(a) {
		let row = &bufs.specs[v * SPEC_WIDTH..(v + 1) * SPEC_WIDTH];
		if row[1] >= 0 {
			let spec = SelSpec {
				lo: usize::try_from(row[0]).expect("a count"),
				hi: usize::try_from(row[1]).expect("a count"),
				eligible: row[2].cast_unsigned(),
			};
			let mut prefix = 0u32;
			for (i, c) in env
				.game()
				.areas
				.hand
				.cards
				.iter()
				.take(N_HAND_SLOTS)
				.enumerate()
			{
				if c.forced.is_locked() {
					prefix |= 1 << i;
				}
			}
			while picks.len() < MAX_PICKS {
				let rule = env.pick_rule(v, &spec, prefix, picks.len());
				if rule.cards == 0 || (rule.can_stop && rng.below(3) == 0) {
					break;
				}
				let k = rng.below(num::index(rule.cards.count_ones()));
				let c = (0..N_HAND_SLOTS)
					.filter(|&i| rule.cards >> i & 1 != 0)
					.nth(k)
					.expect("k is below the count");
				prefix |= 1 << c;
				picks.push(i32::try_from(c).expect("small"));
			}
		}
	}
	i32::try_from(a).expect("an action id")
}

/// Steps per second of `case` for `secs` seconds.
fn run(case: Case, secs: f64, envs: usize, threads: usize) -> (f64, f64) {
	let cfg = BalConfig {
		joker_filters: case.filters,
		..BalConfig::default()
	};
	assert!(
		threads > 0 && envs.is_multiple_of(threads),
		"{envs} envs must split evenly over {threads} threads"
	);
	let per = envs / threads;
	let start = Instant::now();
	let (steps, illegal) = thread::scope(|s| {
		// (Every worker starts before the first is joined.)
		#[expect(
			clippy::needless_collect,
			reason = "the workers must all be spawned before any join"
		)]
		let workers: Vec<_> = (0..threads)
			.map(|t| {
				let cfg = cfg.clone();
				s.spawn(move || {
					let mut rng = Xorshift::new(0x9e37_79b9 + num::index64(t));
					let mut envs: Vec<BalEnv> = (0..per)
						.map(|_| BalEnv::try_new(cfg.clone()).expect("a valid config"))
						.collect();
					let hl = envs[0].hand_ctx_len();
					let mut bufs: Vec<Bufs> = (0..per)
						.map(|_| Bufs {
							obs: vec![0.0; OBS_SIZE],
							sel: vec![0.0; SEL_F],
							mask: vec![0; N_ACTIONS],
							specs: vec![0; N_SEL_VERBS * SPEC_WIDTH],
							hctx: vec![0; hl],
						})
						.collect();
					let mut seed = num::index64(t) * 1_000_000;
					for (e, b) in envs.iter_mut().zip(&mut bufs) {
						reset(e, seed, case, &mut rng);
						seed += 1;
						e.write_all_obs(
							&mut b.obs,
							&mut b.sel,
							&mut b.mask,
							&mut b.specs,
							&mut b.hctx,
						);
					}
					let mut picks = Vec::with_capacity(MAX_PICKS);
					let (mut steps, mut illegal) = (0u64, 0u64);
					while start.elapsed().as_secs_f64() < secs {
						for (e, b) in envs.iter_mut().zip(&mut bufs) {
							let a = choose(e, b, case, &mut rng, &mut picks);
							let info = e.step_select(a, &picks);
							illegal += u64::from(info.illegal);
							if info.terminated || info.truncated {
								reset(e, seed, case, &mut rng);
								seed += 1;
							}
							e.write_all_obs(
								&mut b.obs,
								&mut b.sel,
								&mut b.mask,
								&mut b.specs,
								&mut b.hctx,
							);
							steps += 1;
						}
					}
					(steps, illegal)
				})
			})
			.collect();
		workers
			.into_iter()
			.map(|w| w.join().expect("a worker finishes"))
			.fold((0, 0), |(steps, illegal), (s, i)| (steps + s, illegal + i))
	});
	let el = start.elapsed().as_secs_f64();
	(
		num::float(usize::try_from(steps).expect("fits")) / el,
		num::float(usize::try_from(illegal).expect("fits")),
	)
}

/// The cost of the filter search per decision, by game state: the time of
/// `refresh` (the mask and, with filters, the search) on sampled states of
/// random games with 5 random jokers, with and without the filters.
fn breakdown() {
	use std::collections::BTreeMap;
	let on_case = Case {
		name: "",
		filters: true,
		jokers: 5,
		use_filters_per_mille: 0,
	};
	let on_cfg = BalConfig {
		joker_filters: true,
		..BalConfig::default()
	};
	let mut off = BalEnv::try_new(BalConfig::default()).expect("a valid config");
	let mut env = BalEnv::try_new(on_cfg).expect("a valid config");
	let mut rng = Xorshift::new(7);
	let hl = env.hand_ctx_len();
	let mut b = Bufs {
		obs: vec![0.0; OBS_SIZE],
		sel: vec![0.0; SEL_F],
		mask: vec![0; N_ACTIONS],
		specs: vec![0; N_SEL_VERBS * SPEC_WIDTH],
		hctx: vec![0; hl],
	};
	let mut ob = Bufs {
		hctx: vec![0; HS_CTX],
		..Bufs {
			obs: vec![0.0; OBS_SIZE],
			sel: vec![0.0; SEL_F],
			mask: vec![0; N_ACTIONS],
			specs: vec![0; N_SEL_VERBS * SPEC_WIDTH],
			hctx: Vec::new(),
		}
	};
	let mut stats: BTreeMap<String, (u64, f64, f64)> = BTreeMap::new();
	let mut picks = Vec::new();
	let mut seed = 0;
	reset(&mut env, seed, on_case, &mut rng);
	let reps = 200;
	for step in 0..60_000u64 {
		env.write_all_obs(
			&mut b.obs,
			&mut b.sel,
			&mut b.mask,
			&mut b.specs,
			&mut b.hctx,
		);
		if step % 20 == 0 {
			off.game_mut().clone_from(env.game());
			let t = Instant::now();
			for _ in 0..reps {
				off.refresh();
				off.write_all_obs(
					&mut ob.obs,
					&mut ob.sel,
					&mut ob.mask,
					&mut ob.specs,
					&mut ob.hctx,
				);
			}
			let t_off = t.elapsed().as_secs_f64() * 1e6 / f64::from(reps);
			let t = Instant::now();
			for _ in 0..reps {
				env.refresh();
				env.write_all_obs(
					&mut b.obs,
					&mut b.sel,
					&mut b.mask,
					&mut b.specs,
					&mut b.hctx,
				);
			}
			let t_on = t.elapsed().as_secs_f64() * 1e6 / f64::from(reps);
			let e = stats
				.entry(format!("{:?}", env.game().flow.state))
				.or_insert((0, 0.0, 0.0));
			e.0 += 1;
			e.1 += t_off;
			e.2 += t_on;
		}
		let a = choose(&env, &b, on_case, &mut rng, &mut picks);
		let info = env.step_select(a, &picks);
		if info.terminated || info.truncated {
			seed += 1;
			reset(&mut env, seed, on_case, &mut rng);
		}
	}
	let total: u64 = stats.values().map(|v| v.0).sum();
	for (k, (n, off_us, on_us)) in &stats {
		let nf = num::float(usize::try_from(*n).expect("fits"));
		println!(
			"{k:<16} {:>5.1}% of steps  refresh+obs off {:>6.2} us  on {:>6.2} us  (+{:.2} us)",
			100.0 * nf / num::float(usize::try_from(total).expect("fits")),
			off_us / nf,
			on_us / nf,
			(on_us - off_us) / nf
		);
	}
}

fn main() {
	let args: Vec<String> = env::args().collect();
	let secs: f64 = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(10.0);
	let envs: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(512);
	let threads: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(8);
	let cases = [
		Case {
			name: "off, 0 jokers",
			filters: false,
			jokers: 0,
			use_filters_per_mille: 0,
		},
		Case {
			name: "on (obs only), 0 jokers",
			filters: true,
			jokers: 0,
			use_filters_per_mille: 0,
		},
		Case {
			name: "off, 5 jokers",
			filters: false,
			jokers: 5,
			use_filters_per_mille: 0,
		},
		Case {
			name: "on (obs only), 5 jokers",
			filters: true,
			jokers: 5,
			use_filters_per_mille: 0,
		},
		Case {
			name: "on, 5 jokers, filters 20%",
			filters: true,
			jokers: 5,
			use_filters_per_mille: 200,
		},
		Case {
			name: "off, 7 jokers",
			filters: false,
			jokers: 7,
			use_filters_per_mille: 0,
		},
		Case {
			name: "on (obs only), 7 jokers",
			filters: true,
			jokers: 7,
			use_filters_per_mille: 0,
		},
		Case {
			name: "on, 7 jokers, filters 20%",
			filters: true,
			jokers: 7,
			use_filters_per_mille: 200,
		},
	];
	if args.get(4).is_some_and(|a| a == "breakdown") {
		breakdown();
		return;
	}
	println!("{envs} envs x {threads} threads, {secs} s per run");
	if let Some(only) = args.get(4) {
		let case = cases[only.parse::<usize>().expect("a case index")];
		let (sps, _) = run(case, secs, envs, threads);
		println!("{:<28} {sps:>9.0} steps/s", case.name);
		return;
	}
	for round in 0..3 {
		for case in cases {
			let (sps, illegal) = run(case, secs, envs, threads);
			println!(
				"round {round}  {:<28} {:>9.0} steps/s  ({illegal} illegal)",
				case.name, sps
			);
		}
	}
}
