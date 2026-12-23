//! The environment's options around the winning ante's boss:
//! `hide_final_boss` (the boss stays unknown until its blind select) and
//! `boss_forks` (a copy of the game at that blind select, to play against
//! other bosses with `BalEnv::start_boss_fork`).

use std::fmt::Debug;

use sim::balatro::{
	ACT_PLAY, ACT_REROLL_BOSS, ACT_SELECT_BLIND, ACT_SELL_JOKER, ACT_SKIP_BLIND, BalConfig, BalEnv,
	N_ACTIONS, N_SEL_VERBS, OBS_GROUPS, OBS_SIZE, SEL_F, SPEC_WIDTH, SelSpec, sel_verb_index,
};
use sim::data::{Back, BlindKind, Joker, Voucher};
use sim::game::{FinalBoss, at_final_boss_select, final_boss_ahead};
use sim::inject::Inject;
use sim::rng::Xorshift;
use sim::{Game, Stake, State};

/// The boss id columns' value for an unknown final boss.
const UNKNOWN_BOSS: f32 = 31.0;
/// The scalar holding the ante's boss id + 1.
const SCALAR_BOSS: usize = 27;
/// The round context column of the boss's chips.
const CTX_CHIPS_BOSS: usize = 42;

/// The offset of the observation group `name`.
fn group(name: &str) -> usize {
	let mut off = 0;
	for g in OBS_GROUPS {
		if g.name == name {
			return off;
		}
		off += g.rows * g.columns;
	}
	panic!("no observation group {name}");
}

/// The arrays `write_all_obs` writes.
#[derive(Clone, PartialEq, Debug)]
struct View {
	obs: Vec<f32>,
	sel: Vec<f32>,
	mask: Vec<u8>,
	specs: Vec<i32>,
	hctx: Vec<i32>,
}

fn view(env: &mut BalEnv) -> View {
	let mut v = View {
		obs: vec![0.0; OBS_SIZE],
		sel: vec![0.0; SEL_F],
		mask: vec![0; N_ACTIONS],
		specs: vec![0; N_SEL_VERBS * SPEC_WIDTH],
		hctx: vec![0; env.hand_ctx_len()],
	};
	env.write_all_obs(
		&mut v.obs,
		&mut v.sel,
		&mut v.mask,
		&mut v.specs,
		&mut v.hctx,
	);
	v
}

/// Asserts `a == b`, naming the first array and position that differ.
fn assert_same(a: &View, b: &View, what: &str) {
	fn first<T: PartialEq + Debug>(name: &str, x: &[T], y: &[T]) -> Option<String> {
		let i = x.iter().zip(y).position(|(p, q)| p != q)?;
		Some(format!("{name}[{i}]: {:?} != {:?}", x[i], y[i]))
	}
	let diff = first("obs", &a.obs, &b.obs)
		.or_else(|| first("sel", &a.sel, &b.sel))
		.or_else(|| first("mask", &a.mask, &b.mask))
		.or_else(|| first("specs", &a.specs, &b.specs))
		.or_else(|| first("hctx", &a.hctx, &b.hctx));
	assert!(diff.is_none(), "{what}: {}", diff.unwrap_or_default());
}

fn boss_shown(v: &View) -> f32 {
	v.obs[SCALAR_BOSS]
}

/// An env whose new run (seed index `seed`) is moved to the winning ante,
/// its small blind on deck, with `boss` as the ante's boss, Retcon (so that
/// the boss could always be rerolled) and $100.
fn ante_8_env(cfg: &BalConfig, seed: u64, boss: BlindKind) -> BalEnv {
	let mut env = BalEnv::try_new(cfg.clone()).expect("valid options");
	env.reset_index(seed);
	let g = env.game_mut();
	g.run.ante = g.setup.win_ante;
	g.blind_select.boss = boss;
	g.inject(Inject::Voucher(Voucher::Retcon));
	g.inject(Inject::Dollars(100.0));
	env.refresh();
	assert_eq!(env.game().flow.state, State::BlindSelect);
	env
}

/// The cards of selection verb `v` (for the action `a`): the first ones the
/// rule allows, as few as it lets stop at.
fn first_picks(env: &BalEnv, v: &View, a: usize) -> Vec<i32> {
	let Some(verb) = sel_verb_index(a) else {
		return Vec::new();
	};
	let row = &v.specs[verb * SPEC_WIDTH..(verb + 1) * SPEC_WIDTH];
	// A verb that takes no cards has the most -1.
	let Ok(hi) = usize::try_from(row[1]) else {
		return Vec::new();
	};
	let spec = SelSpec {
		lo: usize::try_from(row[0]).expect("a legal verb's lo is not negative"),
		hi,
		eligible: row[2].cast_unsigned(),
	};
	let mut chosen = 0u32;
	for (i, c) in env.game().areas.hand.cards.iter().enumerate() {
		chosen |= u32::from(c.forced.is_locked()) << i;
	}
	let mut picked = Vec::new();
	loop {
		let rule = env.pick_rule(verb, &spec, chosen, picked.len());
		if rule.cards == 0 || rule.can_stop {
			return picked;
		}
		let card = rule.cards.trailing_zeros();
		chosen |= 1 << card;
		picked.push(i32::try_from(card).expect("a hand position"));
	}
}

/// One decision: select the small blind, skip the big one, play the first
/// cards in a round (whose blind is cut to 1 chip so that it is beaten), and
/// in a shop or a pack a random legal action (`rng`) but `REROLL_BOSS`.
fn decide(env: &mut BalEnv, v: &View, rng: &mut Xorshift) -> (usize, Vec<i32>) {
	let g = env.game();
	if g.flow.state == State::BlindSelect {
		let a = if v.mask[ACT_SKIP_BLIND] != 0
			&& g.blind_select.on_deck_kind() == Some(BlindKind::Big)
		{
			ACT_SKIP_BLIND
		} else {
			ACT_SELECT_BLIND
		};
		return (a, Vec::new());
	}
	if g.flow.state == State::SelectingHand && v.mask[ACT_PLAY] != 0 {
		return (ACT_PLAY, first_picks(env, v, ACT_PLAY));
	}
	let others: Vec<usize> = (0..N_ACTIONS)
		.filter(|&a| v.mask[a] != 0 && a != ACT_REROLL_BOSS)
		.collect();
	let a = others[rng.below(others.len())];
	(a, first_picks(env, v, a))
}

/// Cuts the blind of a round to 1 chip, so that any play beats it.
fn easy_blind(env: &mut BalEnv) {
	if env.game().flow.state == State::SelectingHand && env.game().blind.chips > 1.0 {
		env.game_mut().blind.chips = 1.0;
		env.refresh();
	}
}

fn hiding() -> BalConfig {
	BalConfig {
		hide_final_boss: true,
		..BalConfig::default()
	}
}

/// [`hiding`] with the options of a training run: joker-trigger filters,
/// face-down cards hidden, reorders masked.
fn hiding_as_trained() -> BalConfig {
	BalConfig {
		joker_filters: true,
		hide_face_down: true,
		reorder_mask: true,
		disable_softlocks: true,
		..hiding()
	}
}

#[test]
fn a_hidden_final_boss_shows_as_unknown_and_cannot_be_rerolled() {
	let mut env = ante_8_env(&hiding(), 7, BlindKind::FinalVessel);
	let v = view(&mut env);
	assert!(final_boss_ahead(env.game()));
	assert_eq!(boss_shown(&v), UNKNOWN_BOSS);
	assert_eq!(v.obs[group("blind_tags") + 2], UNKNOWN_BOSS);
	assert_eq!(v.obs[group("round_ctx") + CTX_CHIPS_BOSS], 0.0);
	assert_eq!(v.mask[ACT_REROLL_BOSS], 0);

	let mut open = ante_8_env(&BalConfig::default(), 7, BlindKind::FinalVessel);
	let w = view(&mut open);
	assert_ne!(boss_shown(&w), UNKNOWN_BOSS);
	assert!(w.obs[group("round_ctx") + CTX_CHIPS_BOSS] > 0.0);
	assert_eq!(
		w.mask[ACT_REROLL_BOSS], 1,
		"Retcon and $100: the boss can be rerolled"
	);
}

/// Plays the same decisions in one env per showdown boss, from the winning
/// ante's small blind select to the boss's blind select; returns the views
/// of each env at each decision.
fn walk_per_boss(cfg: &BalConfig, seed: u64) -> Vec<Vec<View>> {
	let mut envs: Vec<BalEnv> = FinalBoss::SHOWDOWNS
		.iter()
		.map(|b| ante_8_env(cfg, seed, b.kind()))
		.collect();
	let mut rngs: Vec<Xorshift> = envs.iter().map(|_| Xorshift::new(seed)).collect();
	let mut out = vec![Vec::new(); envs.len()];
	for _ in 0..200 {
		if envs.iter().all(|e| at_final_boss_select(e.game())) {
			break;
		}
		for (k, env) in envs.iter_mut().enumerate() {
			easy_blind(env);
			let v = view(env);
			let (a, picks) = decide(env, &v, &mut rngs[k]);
			out[k].push(v);
			let info = env.step_select(i32::try_from(a).expect("an action id"), &picks);
			assert!(!info.illegal, "the walk takes legal actions");
		}
	}
	for (k, env) in envs.iter_mut().enumerate() {
		assert!(
			at_final_boss_select(env.game()),
			"every walk reaches the boss blind select"
		);
		out[k].push(view(env));
	}
	out
}

#[test]
fn nothing_shows_which_showdown_boss_is_ahead() {
	let mut all_distinct = 0;
	for (seed, cfg) in [11, 12, 13, 14, 15, 16]
		.into_iter()
		.flat_map(|seed| [(seed, hiding()), (seed, hiding_as_trained())])
	{
		let walks = walk_per_boss(&cfg, seed);
		let n = walks[0].len();
		assert!(n > 3, "the walk passes a round and a shop");
		for w in &walks[1..] {
			assert_eq!(w.len(), n);
			// Every decision before the boss blind select looks the same.
			for (t, (x, y)) in w[..n - 1].iter().zip(&walks[0][..n - 1]).enumerate() {
				assert_same(x, y, &format!("seed {seed}, decision {t}"));
			}
		}
		// At its blind select each boss shows, and Retcon may reroll it.
		let shown: Vec<f32> = walks.iter().map(|w| boss_shown(&w[n - 1])).collect();
		for (i, s) in shown.iter().enumerate() {
			assert_ne!(*s, UNKNOWN_BOSS);
			assert_eq!(walks[i][n - 1].mask[ACT_REROLL_BOSS], 1);
		}
		// (A Boss Tag from the skipped big blind rerolls them all alike.)
		let mut distinct = shown.clone();
		distinct.sort_by(f32::total_cmp);
		distinct.dedup();
		all_distinct += usize::from(distinct.len() == shown.len());
	}
	assert!(all_distinct > 0, "some walk keeps the five bosses apart");
}

#[test]
fn without_the_option_the_boss_shows_all_along() {
	let walks = walk_per_boss(&BalConfig::default(), 11);
	assert_ne!(
		walks[0][0], walks[1][0],
		"the walk tells the bosses apart from the start"
	);
}

fn forking() -> BalConfig {
	BalConfig {
		boss_forks: true,
		..BalConfig::default()
	}
}

/// An env (with `boss_forks`) walked to the winning ante's boss blind select.
fn forked_env(seed: u64) -> BalEnv {
	let mut env = ante_8_env(&forking(), seed, BlindKind::FinalBell);
	let mut rng = Xorshift::new(seed);
	for _ in 0..200 {
		if env.boss_fork().is_some() {
			break;
		}
		easy_blind(&mut env);
		let v = view(&mut env);
		let (a, picks) = decide(&mut env, &v, &mut rng);
		env.step_select(i32::try_from(a).expect("an action id"), &picks);
	}
	env
}

#[test]
fn a_boss_fork_is_the_game_at_the_boss_blind_select() {
	let env = forked_env(21);
	let fork = env
		.boss_fork()
		.expect("the walk reaches the boss blind select");
	assert!(at_final_boss_select(fork));
	assert_eq!(fork.blind_select.boss, BlindKind::FinalBell);
	for boss in FinalBoss::ALL {
		let mut other = BalEnv::try_new(forking()).expect("valid options");
		other
			.start_boss_fork(fork, boss)
			.expect("the fork is at the boss blind select");
		// Reroll is masked even with Retcon, so the env selects the boss.
		let g = other.game();
		assert_eq!(g.flow.state, State::SelectingHand, "{boss:?}");
		assert_eq!(FinalBoss::of_blind(&g.blind), Some(boss));
		assert!(
			other.boss_fork().is_none(),
			"a fork keeps no fork of its own"
		);
	}
	let mut env = env;
	env.drop_boss_fork();
	assert!(env.boss_fork().is_none());
}

#[test]
fn a_combo_fork_reports_its_boss_after_a_sale_lifts_the_leaf() {
	let env = forked_env(22);
	let mut start = env
		.boss_fork()
		.expect("the walk reaches the boss blind select")
		.clone();
	start.inject(Inject::joker(Joker::Joker));
	let mut fork = BalEnv::try_new(forking()).expect("valid options");
	fork.start_boss_fork(&start, FinalBoss::Combo)
		.expect("the fork is at the boss blind select");
	let sell = i32::try_from(ACT_SELL_JOKER).expect("an action id");
	let mut info = fork.step_select(sell, &[]);
	assert!(!info.illegal, "the joker can be sold in the boss round");
	assert_eq!(
		FinalBoss::of_blind(&fork.game().blind),
		None,
		"the sale lifted the stacked Leaf"
	);
	let mut rng = Xorshift::new(22);
	for _ in 0..200 {
		if info.terminated || info.truncated {
			break;
		}
		let v = view(&mut fork);
		let (a, picks) = decide(&mut fork, &v, &mut rng);
		info = fork.step_select(i32::try_from(a).expect("an action id"), &picks);
	}
	assert!(info.terminated, "the fork ends with the boss blind");
	assert_eq!(info.final_boss, Some(FinalBoss::Combo));
}

#[test]
fn a_fork_needs_the_boss_blind_select() {
	let g = Game::new_run("NOTBOSS1", Back::Red, Stake::White);
	let mut env = BalEnv::try_new(forking()).expect("valid options");
	assert!(env.start_boss_fork(&g, FinalBoss::Bell).is_err());
}

#[test]
fn a_fork_with_the_original_boss_plays_as_the_original() {
	for seed in [31, 32, 33] {
		// Without Retcon the original selects its boss by itself, as the fork.
		let mut orig = BalEnv::try_new(forking()).expect("valid options");
		orig.reset_index(seed);
		let g = orig.game_mut();
		g.run.ante = g.setup.win_ante;
		g.blind_select.boss = BlindKind::FinalHeart;
		orig.refresh();
		let mut rng = Xorshift::new(seed);
		while orig.boss_fork().is_none() {
			easy_blind(&mut orig);
			let v = view(&mut orig);
			let (a, picks) = decide(&mut orig, &v, &mut rng);
			orig.step_select(i32::try_from(a).expect("an action id"), &picks);
		}
		let mut fork = BalEnv::try_new(forking()).expect("valid options");
		let start = orig.boss_fork().expect("checked above");
		// (A Boss Tag from the skip may have rerolled the boss set above.)
		let boss = FinalBoss::of(start.blind_select.boss).expect("a showdown boss");
		fork.start_boss_fork(start, boss)
			.expect("the fork is at the boss blind select");
		let mut steps = 0;
		loop {
			let (seen, seen_fork) = (view(&mut orig), view(&mut fork));
			assert_same(&seen, &seen_fork, &format!("seed {seed}, step {steps}"));
			if seen.mask.iter().all(|&m| m == 0) {
				break;
			}
			// Play the first cards: the boss round is lost or won the same.
			let (act, picks) = if seen.mask[ACT_PLAY] != 0 {
				(ACT_PLAY, first_picks(&orig, &seen, ACT_PLAY))
			} else {
				let first = (0..N_ACTIONS)
					.find(|&a| seen.mask[a] != 0)
					.expect("a legal action");
				(first, first_picks(&orig, &seen, first))
			};
			let act = i32::try_from(act).expect("an action id");
			let (info, info_fork) = (orig.step_select(act, &picks), fork.step_select(act, &picks));
			assert_eq!(
				(info.terminated, info.won),
				(info_fork.terminated, info_fork.won)
			);
			if info.terminated {
				assert_eq!(info.final_boss, Some(boss));
				assert_eq!(info_fork.final_boss, Some(boss));
				break;
			}
			steps += 1;
		}
		assert!(steps > 0);
	}
}
