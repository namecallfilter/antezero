//! The winning ante's boss from outside the game: putting another showdown
//! boss in its place, and the combo boss, whose stacked effects act together
//! (`Blind::stacked`). Each pair of the combo's effects is played out here.

use sim::data::{Back, BlindKind, BlindSet, Joker};
use sim::game::{
	BlindSlot, BlindStatus, FinalBoss, NotAtFinalBossSelect, at_final_boss_select,
	final_boss_ahead, set_final_boss,
};
use sim::inject::Inject;
use sim::{Action, CardMask, Game, Stake, State};

/// A new run moved to the winning ante (8) with the small and the big blind
/// done: the boss's blind select, its boss The Violet Vessel, with
/// `jokers`.
fn at_boss_select(seed: &str, jokers: &[Joker]) -> Game {
	let mut g = Game::new_run(seed, Back::Red, Stake::White);
	for &j in jokers {
		g.inject(Inject::joker(j));
	}
	g.run.ante = g.setup.win_ante;
	g.blind_select.boss = BlindKind::FinalVessel;
	g.blind_select.states[BlindSlot::Small] = BlindStatus::Skipped;
	g.blind_select.states[BlindSlot::Big] = BlindStatus::Skipped;
	g.blind_select.states[BlindSlot::Boss] = BlindStatus::Select;
	g.blind_select.on_deck = Some(BlindSlot::Boss);
	assert!(at_final_boss_select(&g));
	g
}

/// [`at_boss_select`] with the boss `kind` and the effects `stacked` on it,
/// and its blind selected.
fn boss_round(seed: &str, jokers: &[Joker], kind: BlindKind, stacked: &[BlindKind]) -> Game {
	let mut g = at_boss_select(seed, jokers);
	g.blind_select.boss = kind;
	let mut set = BlindSet::default();
	for &k in stacked {
		set.insert(k);
	}
	g.blind_select.stacked = set;
	g.step(Action::SelectBlind)
		.expect("the boss can be selected");
	assert_eq!(g.flow.state, State::SelectingHand);
	g
}

/// The chips of a boss blind of size `mult` at the winning ante (White
/// Stake, Red Deck).
fn chips(mult: f64) -> f64 {
	let mut probe = at_boss_select("CHIPSIZE", &[]);
	probe
		.step(Action::SelectBlind)
		.expect("the boss can be selected");
	// The Violet Vessel is 6 times the ante's base.
	probe.blind.chips / 6.0 * mult
}

fn debuffed_cards(g: &Game) -> usize {
	g.areas.hand.cards.iter().filter(|c| c.core.debuff).count()
}

fn debuffed_jokers(g: &Game) -> usize {
	g.areas.jokers.iter().filter(|c| c.core.debuff).count()
}

fn forced_cards(g: &Game) -> usize {
	g.areas
		.hand
		.cards
		.iter()
		.filter(|c| c.forced.is_locked())
		.count()
}

/// Plays one card: the forced one, if any, else the first.
fn play_some(g: &mut Game) {
	let i = g
		.areas
		.hand
		.cards
		.iter()
		.position(|c| c.forced.is_locked())
		.unwrap_or(0);
	let m: CardMask = [i].into_iter().collect();
	g.step(Action::Play(m))
		.expect("one card (the forced one, if any) can be played");
}

/// Sells joker 0.
fn sell_first_joker(g: &mut Game) {
	g.step(Action::SellJoker(0))
		.expect("a joker can be sold in a round");
}

const JOKERS: [Joker; 3] = [Joker::Joker, Joker::GreedyJoker, Joker::LustyJoker];

#[test]
fn the_winning_antes_bosses_are_the_five_showdown_bosses() {
	let keys: Vec<&str> = FinalBoss::SHOWDOWNS.map(FinalBoss::key).to_vec();
	assert_eq!(keys, [
		"bl_final_acorn",
		"bl_final_bell",
		"bl_final_heart",
		"bl_final_leaf",
		"bl_final_vessel"
	]);
}

#[test]
fn set_final_boss_needs_the_boss_blind_select() {
	let mut g = Game::new_run("NOTYETBB", Back::Red, Stake::White);
	assert_eq!(
		set_final_boss(&mut g, FinalBoss::Bell),
		Err(NotAtFinalBossSelect)
	);
	let mut g = at_boss_select("SETBOSS1", &[]);
	for boss in FinalBoss::ALL {
		set_final_boss(&mut g, boss).expect("at the boss blind select");
		assert_eq!(g.blind_select.boss, boss.kind());
		assert_eq!(g.blind_select.stacked, boss.stacked());
	}
}

#[test]
fn a_substituted_boss_is_the_blind_played() {
	for boss in FinalBoss::SHOWDOWNS {
		let mut g = at_boss_select("SUBBOSS1", &JOKERS);
		set_final_boss(&mut g, boss).expect("at the boss blind select");
		g.step(Action::SelectBlind)
			.expect("the boss can be selected");
		assert_eq!(g.blind.kind, Some(boss.kind()));
		assert_eq!(g.blind.stacked, BlindSet::default());
		assert_eq!(FinalBoss::of_blind(&g.blind), Some(boss));
	}
}

#[test]
fn the_final_boss_is_ahead_until_its_blind_select() {
	let mut g = at_boss_select("AHEAD001", &[]);
	assert!(!final_boss_ahead(&g), "at its blind select it shows");
	g.blind_select.states[BlindSlot::Boss] = BlindStatus::Upcoming;
	assert!(final_boss_ahead(&g));
	g.blind_select.boss = BlindKind::Hook;
	assert!(!final_boss_ahead(&g), "only a showdown boss");
}

#[test]
fn the_combo_stacks_bell_heart_and_leaf_on_the_vessel() {
	let mut g = at_boss_select("COMBO001", &JOKERS);
	set_final_boss(&mut g, FinalBoss::Combo).expect("at the boss blind select");
	g.step(Action::SelectBlind)
		.expect("the boss can be selected");
	assert_eq!(g.blind.kind, Some(BlindKind::FinalVessel));
	assert_eq!(FinalBoss::of_blind(&g.blind), Some(FinalBoss::Combo));
	assert_eq!(g.blind.chips, chips(6.0), "the Vessel's size");
	assert_eq!(debuffed_cards(&g), g.areas.hand.cards.len(), "the Leaf");
	assert_eq!(forced_cards(&g), 1, "the Bell");
	assert_eq!(debuffed_jokers(&g), 1, "the Heart");
}

// The pairs of the combo's effects, each on The Violet Vessel (the combo's
// blind) and, for the three that can be stacked, one as the blind and the
// other stacked on it.

#[test]
fn vessel_and_leaf_selling_a_joker_lifts_the_leaf_alone() {
	let mut g = boss_round("PAIRVL01", &JOKERS, BlindKind::FinalVessel, &[
		BlindKind::FinalLeaf,
	]);
	assert_eq!(debuffed_cards(&g), g.areas.hand.cards.len());
	sell_first_joker(&mut g);
	assert_eq!(debuffed_cards(&g), 0, "the Leaf is lifted");
	assert!(!g.blind.disabled, "the blind itself is not disabled");
	assert_eq!(g.blind.chips, chips(6.0), "the Vessel's size stays");
}

#[test]
fn vessel_and_heart_debuff_a_joker_each_hand() {
	let mut g = boss_round("PAIRVH01", &JOKERS, BlindKind::FinalVessel, &[
		BlindKind::FinalHeart,
	]);
	assert_eq!(g.blind.chips, chips(6.0));
	assert_eq!(debuffed_jokers(&g), 1);
	play_some(&mut g);
	assert_eq!(
		debuffed_jokers(&g),
		1,
		"the next draw debuffs one joker again"
	);
}

#[test]
fn vessel_and_bell_force_a_card() {
	let g = boss_round("PAIRVB01", &JOKERS, BlindKind::FinalVessel, &[
		BlindKind::FinalBell,
	]);
	assert_eq!(g.blind.chips, chips(6.0));
	assert_eq!(forced_cards(&g), 1);
	assert_eq!(debuffed_jokers(&g), 0);
	assert_eq!(debuffed_cards(&g), 0);
}

#[test]
fn bell_and_heart_force_a_card_and_debuff_a_joker() {
	for (kind, stacked) in [
		(BlindKind::FinalBell, BlindKind::FinalHeart),
		(BlindKind::FinalHeart, BlindKind::FinalBell),
	] {
		let mut g = boss_round("PAIRBH01", &JOKERS, kind, &[stacked]);
		assert_eq!(g.blind.chips, chips(2.0));
		assert_eq!(forced_cards(&g), 1);
		assert_eq!(debuffed_jokers(&g), 1);
		play_some(&mut g);
		if g.flow.state == State::SelectingHand {
			assert_eq!(forced_cards(&g), 1, "a new forced card after the draw");
			assert_eq!(debuffed_jokers(&g), 1);
		}
	}
}

#[test]
fn bell_and_leaf_selling_a_joker_lifts_the_leaf_and_keeps_the_forced_card() {
	let mut g = boss_round("PAIRBL01", &JOKERS, BlindKind::FinalBell, &[
		BlindKind::FinalLeaf,
	]);
	assert_eq!(forced_cards(&g), 1);
	assert_eq!(debuffed_cards(&g), g.areas.hand.cards.len());
	sell_first_joker(&mut g);
	assert_eq!(debuffed_cards(&g), 0);
	assert_eq!(forced_cards(&g), 1, "the Bell still acts");
	assert!(!g.blind.disabled);
}

#[test]
fn a_leaf_blind_disables_everything_stacked_on_it_when_a_joker_is_sold() {
	// Verdant Leaf as the blind is the game's: a sold joker disables the
	// blind, and with it what is stacked on it.
	let mut g = boss_round("PAIRLB01", &JOKERS, BlindKind::FinalLeaf, &[
		BlindKind::FinalBell,
	]);
	assert_eq!(forced_cards(&g), 1);
	sell_first_joker(&mut g);
	assert!(g.blind.disabled);
	assert_eq!(debuffed_cards(&g), 0);
	assert_eq!(forced_cards(&g), 0, "the Bell is disabled too");
}

#[test]
fn heart_and_leaf_selling_a_joker_lifts_the_leaf_and_keeps_the_hearts_joker() {
	let mut g = boss_round("PAIRHL01", &JOKERS, BlindKind::FinalHeart, &[
		BlindKind::FinalLeaf,
	]);
	assert_eq!(debuffed_cards(&g), g.areas.hand.cards.len());
	assert_eq!(debuffed_jokers(&g), 1);
	// Sell a joker the Heart did not debuff.
	let free = g
		.areas
		.jokers
		.iter()
		.position(|c| !c.core.debuff)
		.expect("one of three jokers is debuffed");
	g.step(Action::SellJoker(u8::try_from(free).expect("a joker slot")))
		.expect("a joker can be sold");
	assert_eq!(debuffed_cards(&g), 0, "the Leaf is lifted");
	assert_eq!(debuffed_jokers(&g), 1, "the Heart's joker stays debuffed");
	play_some(&mut g);
	if g.flow.state == State::SelectingHand {
		assert_eq!(debuffed_jokers(&g), 1, "the Heart still acts");
		assert_eq!(debuffed_cards(&g), 0);
	}
}

#[test]
fn chicot_disables_the_whole_combo() {
	let mut g = at_boss_select("CHICOT01", &[
		Joker::Chicot,
		Joker::Joker,
		Joker::GreedyJoker,
	]);
	set_final_boss(&mut g, FinalBoss::Combo).expect("at the boss blind select");
	g.step(Action::SelectBlind)
		.expect("the boss can be selected");
	assert!(g.blind.disabled);
	assert_eq!(
		g.blind.chips,
		chips(2.0),
		"the Vessel's size is cut to a third"
	);
	assert_eq!(debuffed_cards(&g), 0);
	assert_eq!(forced_cards(&g), 0);
	assert_eq!(debuffed_jokers(&g), 0);
}

#[test]
fn luchador_sold_disables_the_whole_combo() {
	let mut g = at_boss_select("LUCHA001", &[
		Joker::Luchador,
		Joker::Joker,
		Joker::GreedyJoker,
	]);
	set_final_boss(&mut g, FinalBoss::Combo).expect("at the boss blind select");
	g.step(Action::SelectBlind)
		.expect("the boss can be selected");
	assert_eq!(forced_cards(&g), 1);
	let slot = g
		.areas
		.jokers
		.iter()
		.position(|c| c.joker() == Some(Joker::Luchador))
		.expect("Luchador is held");
	g.step(Action::SellJoker(u8::try_from(slot).expect("a joker slot")))
		.expect("Luchador can be sold");
	assert!(g.blind.disabled);
	assert_eq!(g.blind.chips, chips(2.0));
	assert_eq!(debuffed_cards(&g), 0);
	assert_eq!(forced_cards(&g), 0);
	assert_eq!(debuffed_jokers(&g), 0);
}

#[test]
fn a_beaten_combo_wins_the_run_and_leaves_nothing_stacked() {
	let mut g = at_boss_select("COMBOEND", &JOKERS);
	set_final_boss(&mut g, FinalBoss::Combo).expect("at the boss blind select");
	g.step(Action::SelectBlind)
		.expect("the boss can be selected");
	// A blind any hand beats: the Leaf's debuffed cards still score the
	// hand's base chips.
	g.blind.chips = 1.0;
	play_some(&mut g);
	assert!(g.run_won());
	assert_eq!(g.flow.state, State::RoundEval);
	assert_eq!(g.blind.stacked, BlindSet::default(), "the blind is reset");
}
