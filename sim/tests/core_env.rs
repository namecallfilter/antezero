//! The native environment (`sim::balatro`) against the game it wraps: what
//! it lets a policy declare is what the game scores, what it hides stays
//! hidden, and what it reports is the game's state.

use std::mem;
use std::sync::Arc;

use sim::balatro::{
	ACT_DISCARD, ACT_PLAY, ACT_PLAY_HAND, ACT_SELECT_BLIND, BalConfig, BalEnv, HCTX_FORCED, HS_CTX,
	N_ACTIONS, N_SEL_VERBS, OBS_GROUPS, OBS_SIZE, SEL_F, SPEC_WIDTH, SelSpec, StartPoint,
	deck_metrics, sel_verb_index,
};
use sim::data::{Back, BlindKind, HandType, Joker, Rank, Seal, Suit};
use sim::hand_eval::{self, EvalFlags};
use sim::inject::Inject;
use sim::rng::Xorshift;
use sim::{Action, Forced, Game, Kind, PlayingCard, Stake, num};

/// An environment whose episode starts in `game`.
fn env_at(game: Game, cfg: BalConfig) -> BalEnv {
	let mut env = BalEnv::try_new(cfg).expect("the tests' options are valid");
	let start = StartPoint {
		game,
		script: String::new(),
		id: Some(0),
	};
	env.set_start(Some(Arc::new(start)), false);
	env.reset("START");
	env
}

/// Everything an environment shows a policy.
#[derive(PartialEq)]
struct Seen {
	obs: Vec<f32>,
	sel: [f32; SEL_F],
	mask: [u8; N_ACTIONS],
	specs: [i32; N_SEL_VERBS * SPEC_WIDTH],
	hctx: [i32; HS_CTX],
}

fn see(env: &mut BalEnv) -> Seen {
	let mut seen = Seen {
		obs: vec![0.0; OBS_SIZE],
		sel: [0.0; SEL_F],
		mask: [0; N_ACTIONS],
		specs: [0; N_SEL_VERBS * SPEC_WIDTH],
		hctx: [0; HS_CTX],
	};
	env.write_all_obs(
		&mut seen.obs,
		&mut seen.sel,
		&mut seen.mask,
		&mut seen.specs,
		&mut seen.hctx,
	);
	seen
}

fn shown(game: &Game, hide_face_down: bool) -> Seen {
	let cfg = BalConfig {
		hide_face_down,
		..BalConfig::default()
	};
	see(&mut env_at(game.clone(), cfg))
}

/// A new run of the seed, at the start of its first round.
fn first_round(seed: &str) -> Game {
	let mut game = Game::new_run(seed, Back::Red, Stake::White);
	game.step(Action::SelectBlind)
		.expect("the first blind can be played");
	game
}

/// A game in its first round, holding `jokers` and exactly the hand `cards`.
fn round_with(jokers: &[Joker], cards: &[(Rank, Suit)]) -> Game {
	let mut game = Game::new_run("COREENV", Back::Red, Stake::White);
	for &joker in jokers {
		game.inject(Inject::joker(joker));
	}
	game.step(Action::SelectBlind)
		.expect("the first blind can be played");
	let hand = &mut game.areas.hand.cards;
	hand.truncate(cards.len());
	assert_eq!(hand.len(), cards.len(), "the hand is dealt enough cards");
	for (card, &(rank, suit)) in hand.iter_mut().zip(cards) {
		(card.rank, card.suit) = (rank, suit);
	}
	game
}

const STRAIGHT_FLUSH: usize = HandType::StraightFlush.index();

/// A straight and a flush that Four Fingers finds in five cards without one
/// suit holding the straight.
const SPLIT_STRAIGHT_FLUSHES: [[(Rank, Suit); 5]; 2] = [
	[
		(Rank::Two, Suit::Hearts),
		(Rank::Three, Suit::Hearts),
		(Rank::Four, Suit::Hearts),
		(Rank::Five, Suit::Clubs),
		(Rank::King, Suit::Hearts),
	],
	[
		(Rank::Two, Suit::Hearts),
		(Rank::Three, Suit::Hearts),
		(Rank::Four, Suit::Hearts),
		(Rank::Seven, Suit::Hearts),
		(Rank::Five, Suit::Clubs),
	],
];

#[test]
fn a_straight_flush_four_fingers_makes_across_suits_can_be_declared_and_scores() {
	let declare = ACT_PLAY_HAND + STRAIGHT_FLUSH;
	for cards in SPLIT_STRAIGHT_FLUSHES {
		let mut env = env_at(
			round_with(&[Joker::FourFingers], &cards),
			BalConfig::default(),
		);
		assert_eq!(see(&mut env).mask[declare], 1, "{cards:?} can be declared");
		let info = env.step_select(num::id(declare), &[0, 1, 2, 3, 4]);
		assert!(!info.illegal, "{cards:?} can be picked");
		assert_eq!(
			(info.hand_played, info.hs_declared),
			(Some(HandType::StraightFlush), Some(STRAIGHT_FLUSH)),
			"{cards:?} is scored as declared"
		);

		let mut plain = env_at(round_with(&[], &cards), BalConfig::default());
		assert_eq!(see(&mut plain).mask[declare], 0, "not without Four Fingers");
	}
}

/// A hand of eight cards of few suits and ranks, so that straights and
/// flushes are common.
fn crowded_hand(rng: &mut Xorshift) -> Vec<(Rank, Suit)> {
	(0..8)
		.map(|_| {
			let suit = if rng.chance(0.7) {
				Suit::Hearts
			} else {
				Suit::Clubs
			};
			(Rank::ALL[rng.below(8)], suit)
		})
		.collect()
}

#[test]
fn the_picks_of_a_declared_straight_flush_are_the_ones_the_scorer_completes() {
	let verb = sel_verb_index(ACT_PLAY_HAND + STRAIGHT_FLUSH).expect("a selection verb");
	let rng = &mut Xorshift::new(0x5eed);
	let (mut stops, mut narrowed) = (0, 0);
	for round in 0..240 {
		let flags = EvalFlags {
			four_fingers: round % 4 != 0,
			shortcut: round % 3 == 0,
			smeared: false,
		};
		let mut jokers = Vec::new();
		if flags.four_fingers {
			jokers.push(Joker::FourFingers);
		}
		if flags.shortcut {
			jokers.push(Joker::Shortcut);
		}
		let cards = crowded_hand(rng);
		let env = env_at(round_with(&jokers, &cards), BalConfig::default());
		let hand = &env.game().areas.hand.cards;
		let selections: Vec<u32> = (0..1u32 << hand.len())
			.filter(|set| set.count_ones() <= 5)
			.collect();
		let scores = |set: u32| {
			let picked: Vec<&PlayingCard> = (0..hand.len())
				.filter(|i| set >> i & 1 != 0)
				.map(|i| &hand[i])
				.collect();
			hand_eval::evaluate(&picked, flags).has(HandType::StraightFlush)
		};
		let complete: Vec<u32> = selections.iter().copied().filter(|&s| scores(s)).collect();
		for &picked in &selections {
			let reaches = |card: usize| {
				let with = picked | 1 << card;
				with != picked && complete.iter().any(|&set| set & with == with)
			};
			let expected: u32 = (0..hand.len())
				.filter(|&card| reaches(card))
				.map(|card| 1 << card)
				.sum();
			let any_five = SelSpec {
				lo: 1,
				hi: 5,
				eligible: 0,
			};
			let rule = env.pick_rule(verb, &any_five, picked, 0);
			let (allowed, stop) = (rule.cards, rule.can_stop);
			let what = format!("{cards:?} with {flags:?} after picking {picked:#b}");
			assert_eq!(allowed, expected, "the next cards of {what}");
			assert_eq!(stop, complete.contains(&picked), "stopping in {what}");
			stops += u32::from(stop);
			narrowed += u32::from(allowed != 0 && allowed.count_ones() + picked.count_ones() < 8);
		}
	}
	assert!(
		stops > 100 && narrowed > 100,
		"{stops} stop states and {narrowed} narrowed states, need over 100 each"
	);
}

#[test]
fn hiding_face_down_cards_shows_the_same_whichever_unseen_card_is_in_the_hand() {
	let mut game = first_round("HIDDEN");
	let dealt = &mut game.areas.hand.cards[2];
	(dealt.core.face_down, dealt.wheel_flipped) = (true, true);
	let (rank, suit) = (dealt.rank, dealt.suit);
	let twin = &mut game.areas.deck[0];
	(twin.rank, twin.suit, twin.seal) = (rank, suit, Some(Seal::Red));

	let mut swapped = game.clone();
	let areas = &mut swapped.areas;
	let (in_hand, in_deck) = (&mut areas.hand.cards[2], &mut areas.deck[0]);
	mem::swap(in_hand, in_deck);
	mem::swap(&mut in_hand.core.face_down, &mut in_deck.core.face_down);
	mem::swap(&mut in_hand.wheel_flipped, &mut in_deck.wheel_flipped);

	assert!(
		shown(&game, false) != shown(&swapped, false),
		"the two games show different cards"
	);
	assert!(
		shown(&game, true) == shown(&swapped, true),
		"with face-down cards hidden they show the same"
	);
}

/// Where the observation's rows of the hand cards start, how many they are
/// and how long each is.
fn hand_rows() -> (usize, usize, usize) {
	let start = group_offset("hand");
	let hand = OBS_GROUPS
		.iter()
		.find(|group| group.name == "hand")
		.expect("the observation has hand rows");
	(start, hand.rows, hand.columns)
}

/// A round whose one joker is `joker`, face down, with hand cards that every
/// joker that marks cards marks, and the same game with a plain Joker there.
fn face_down_joker_and_plain(joker: Joker) -> (Game, Game) {
	let mut game = round_with(&[joker], &[(Rank::Two, Suit::Hearts); 3]);
	let round = game.round;
	let hand = &mut game.areas.hand.cards;
	(hand[0].rank, hand[0].suit) = (round.idol_card.rank, round.idol_card.suit);
	(hand[1].rank, hand[1].suit) = (round.mail_rank.rank, round.ancient_suit);
	hand[2].suit = round.castle_suit;
	game.areas.jokers[0].core.face_down = true;
	let mut plain = game.clone();
	plain.areas.jokers[0].kind = Kind::Joker(Joker::Joker);
	(game, plain)
}

#[test]
fn hiding_face_down_cards_shows_the_same_whichever_joker_lies_face_down() {
	let (start, rows, columns) = hand_rows();
	let hand = start..start + rows * columns;
	for joker in [Joker::Idol, Joker::Mail, Joker::Ancient, Joker::Castle] {
		let (game, plain) = face_down_joker_and_plain(joker);
		assert!(
			shown(&game, false).obs[hand.clone()] != shown(&plain, false).obs[hand.clone()],
			"{joker:?} shows on the hand cards"
		);
		assert!(
			shown(&game, true) == shown(&plain, true),
			"a face-down {joker:?} shows nothing"
		);
	}
}

/// Concealed hand-rule jokers cannot reveal their identity before playing,
/// yet generic Play still scores using the actual joker.
#[test]
fn concealed_hand_rule_jokers_do_not_change_public_hand_declarations() {
	let gap_straight = [
		(Rank::Two, Suit::Hearts),
		(Rank::Four, Suit::Clubs),
		(Rank::Six, Suit::Spades),
		(Rank::Eight, Suit::Diamonds),
		(Rank::Ten, Suit::Hearts),
	];
	for (joker, cards, hand_type, flag) in [
		(
			Joker::FourFingers,
			SPLIT_STRAIGHT_FLUSHES[0],
			HandType::StraightFlush,
			1,
		),
		(Joker::Shortcut, gap_straight, HandType::Straight, 2),
	] {
		let mut game = round_with(&[joker], &cards);
		let declare = ACT_PLAY_HAND + hand_type.index();
		let visible = shown(&game, true);
		assert_eq!(visible.hctx[25], flag);
		assert_eq!(
			visible.mask[declare], 1,
			"the visible joker enables its hand"
		);
		game.areas.jokers[0].core.face_down = true;
		let mut plain = game.clone();
		plain.areas.jokers[0].kind = Kind::Joker(Joker::Joker);

		let hidden = shown(&game, true);
		assert!(
			hidden == shown(&plain, true),
			"all actor buffers must hide the concealed {joker:?}"
		);
		assert_eq!(hidden.hctx[25], 0);
		assert_eq!(hidden.mask[declare], 0);
		assert_eq!(hidden.mask[ACT_PLAY], 1, "generic Play remains legal");
		let open = shown(&game, false);
		assert_eq!(open.hctx[25], flag);
		assert_eq!(open.mask[declare], 1);

		let cfg = BalConfig {
			hide_face_down: true,
			..BalConfig::default()
		};
		let mut env = env_at(game, cfg);
		let info = env.step_select(num::id(ACT_PLAY), &[0, 1, 2, 3, 4]);
		assert!(!info.illegal, "generic Play must not reject the true hand");
		assert_eq!(
			info.hand_played,
			Some(hand_type),
			"actual scoring is unchanged"
		);
	}
}

#[test]
fn a_face_down_joker_the_deck_view_counts_with_shows_unless_it_is_debuffed() {
	let (start, rows, columns) = hand_rows();
	let hand = start..start + rows * columns;
	for joker in [Joker::Smeared, Joker::Pareidolia] {
		let (mut game, mut plain) = face_down_joker_and_plain(joker);
		assert!(
			shown(&game, true).obs[hand.clone()] != shown(&plain, true).obs[hand.clone()],
			"a face-down {joker:?} shows on the hand cards"
		);
		game.areas.jokers[0].core.debuff = true;
		plain.areas.jokers[0].core.debuff = true;
		assert!(
			shown(&game, true) == shown(&plain, true),
			"a debuffed face-down {joker:?} shows nothing"
		);
	}
}

#[test]
fn a_forced_card_past_the_observed_hand_is_part_of_every_selection() {
	let (_, rows, _) = hand_rows();
	let mut game = first_round("FORCED");
	let areas = &mut game.areas;
	areas.hand.cards.extend(areas.deck.drain(..20));
	let held = areas.hand.cards.len();
	let forced = &mut areas.hand.cards[held - 1];
	forced.forced = Forced::Locked { place: 0 };
	let forced = forced.core.id;

	for action in [ACT_PLAY, ACT_DISCARD] {
		let mut env = env_at(game.clone(), BalConfig::default());
		let seen = see(&mut env);
		let hand = &env.game().areas.hand.cards;
		let at = hand.iter().position(|card| card.core.id == forced);
		let at = at.expect("the forced card is in the hand");
		assert!(at < rows, "the forced card has a row");
		assert_ne!(seen.hctx[at] & HCTX_FORCED, 0, "and is shown as forced");
		let verb = sel_verb_index(action).expect("a selection verb");
		let pick = seen.specs[verb * SPEC_WIDTH + 2]
			.trailing_zeros()
			.cast_signed();
		let info = env.step_select(num::id(action), &[pick]);
		assert!(!info.illegal, "action {action} takes the forced card");
		let hand = &env.game().areas.hand.cards;
		assert_eq!(hand.len(), held - 2, "it takes two cards");
		assert!(
			hand.iter().all(|card| card.core.id != forced),
			"the forced card is one of them"
		);
	}
}

#[test]
fn a_card_forced_during_a_step_is_moved_into_the_observed_hand() {
	let (_, rows, _) = hand_rows();
	let mut game = first_round("BELL");
	game.blind.kind = Some(BlindKind::FinalBell);
	game.round.discards_left = 8.0;
	let areas = &mut game.areas;
	areas.hand.cards.extend(areas.deck.drain(..30));
	let cfg = BalConfig {
		record: true,
		..BalConfig::default()
	};
	let mut env = env_at(game, cfg);
	assert!(!env.script().contains("move_hand"), "no card is forced yet");

	let verb = sel_verb_index(ACT_DISCARD).expect("a selection verb");
	for _ in 0..8 {
		let pick = see(&mut env).specs[verb * SPEC_WIDTH + 2]
			.trailing_zeros()
			.cast_signed();
		let info = env.step_select(num::id(ACT_DISCARD), &[pick]);
		assert!(!info.illegal, "the discard takes the forced card");
		let hand = &env.game().areas.hand.cards;
		let forced = hand.iter().rposition(|card| card.forced.is_locked());
		let forced = forced.expect("Cerulean Bell forces a card after every discard");
		assert!(forced < rows, "the forced card has a row");
	}
	assert!(
		env.script().contains("move_hand"),
		"a card past the rows was forced and moved"
	);
}

#[test]
fn a_round_that_starts_without_discards_is_not_a_dead_end() {
	let mut game = Game::new_run("NODISCARD", Back::Red, Stake::White);
	game.inject(Inject::Joker {
		joker: Joker::Burglar,
		edition: None,
		eternal: true,
	});
	let mut env = env_at(game, BalConfig::default());
	let info = env.step_select(num::id(ACT_SELECT_BLIND), &[]);
	assert_eq!(env.game().round.discards_left, 0.0, "Burglar took them");
	assert_eq!(
		(info.illegal, info.terminated, info.dead_end),
		(false, false, false)
	);
	assert_eq!(see(&mut env).mask[ACT_PLAY], 1, "a hand can be played");
}

#[test]
fn a_step_reports_debt_as_negative_dollars() {
	let mut game = first_round("DEBT");
	game.run.dollars = -3.0;
	let mut env = env_at(game, BalConfig::default());
	let info = env.step_select(num::id(ACT_DISCARD), &[0]);
	assert_eq!((info.illegal, info.dollars), (false, -3));
}

/// The offset of the observation group `name`.
fn group_offset(name: &str) -> usize {
	OBS_GROUPS
		.iter()
		.take_while(|group| group.name != name)
		.map(|group| group.rows * group.columns)
		.sum()
}

/// The last hand's score over the blind's chips that the round context
/// shows, for a game whose last hand scored `score`.
fn blind_share_seen(score: f64) -> (f32, f64) {
	let mut game = first_round("SHARE");
	game.history.last_hand_played = Some(HandType::Pair);
	game.run.last_hand_score = score;
	let chips = game.blind.chips;
	let mut env = env_at(game, BalConfig::default());
	(see(&mut env).obs[group_offset("round_ctx") + 3], chips)
}

#[test]
fn a_huge_last_hand_shows_a_finite_log_share_of_the_blind() {
	let (seen, chips) = blind_share_seen(1e300);
	assert!(seen.is_finite(), "{seen}");
	let want = num::feat(1e300_f64.ln() - chips.ln());
	assert!((seen - want).abs() < 1e-3, "{seen} vs {want}");
}

#[test]
fn an_infinite_last_hand_shows_finite_round_features() {
	let (seen, chips) = blind_share_seen(f64::INFINITY);
	let want = num::feat(f64::MAX.ln() - chips.ln());
	assert!((seen - want).abs() < 1e-3, "{seen} vs {want}");
	let mut game = first_round("SHARE");
	game.history.last_hand_played = Some(HandType::Pair);
	game.run.last_hand_score = f64::INFINITY;
	game.run.last_hand_chips = f64::INFINITY;
	game.run.last_hand_mult = f64::NAN;
	let mut env = env_at(game, BalConfig::default());
	let off = group_offset("round_ctx");
	let obs = see(&mut env).obs;
	assert!(
		obs[off..off + 4].iter().all(|x| x.is_finite()),
		"{:?}",
		&obs[off..off + 4]
	);
	assert_eq!(obs[off + 2], 0.0);
}

#[test]
fn a_hand_below_the_blind_shows_a_negative_log_share() {
	let (seen, chips) = blind_share_seen(10.0);
	assert!(seen < 0.0, "{seen}");
	let want = 11.0_f64.ln() - chips.ln();
	assert!((f64::from(seen) - want).abs() < 1e-5, "{seen} vs {want}");
}

#[test]
fn a_standard_deck_has_full_entropy_and_unreachable_cards_past_its_turns() {
	let game = first_round("DECKFIX");
	let m = deck_metrics(&game);
	assert!(
		(m.rank_entropy - 13f64.log2()).abs() < 1e-12,
		"rank entropy {}",
		m.rank_entropy
	);
	assert!(
		(m.suit_entropy - 2.0).abs() < 1e-12,
		"suit entropy {}",
		m.suit_entropy
	);
	assert!(
		(m.idol_entropy - 52f64.log2()).abs() < 1e-12,
		"idol entropy {}",
		m.idol_entropy
	);
	// Red at White stake: 8 cards in hand, 4 hands and 4 discards
	assert_eq!((m.cards, m.unreachable), (52, 52.0 - 8.0 - 5.0 * 7.0));
}

#[test]
fn ten_copies_of_one_card_have_no_entropy() {
	let mut game = Game::new_run("DECKFIX", Back::Red, Stake::White);
	let deck = &mut game.areas.deck;
	deck.truncate(10);
	for card in deck.iter_mut() {
		(card.rank, card.suit) = (Rank::Ace, Suit::Hearts);
	}
	let m = deck_metrics(&game);
	assert_eq!(
		(m.rank_entropy, m.suit_entropy, m.idol_entropy),
		(0.0, 0.0, 0.0)
	);
}

#[test]
fn a_round_start_reports_the_deck_and_pays_nothing_for_the_start_deck() {
	let mut game = Game::new_run("DECKFIX", Back::Red, Stake::White);
	for card in game.areas.deck.iter_mut().take(20) {
		(card.rank, card.suit) = (Rank::Ace, Suit::Hearts);
	}
	let cfg = BalConfig {
		reward_deckfix: 1.0,
		..BalConfig::default()
	};
	let mut env = env_at(game, cfg);
	let (now, low) = env.deck_entropy();
	assert!(now < 52f64.log2() && now == low, "{now} {low}");
	let info = env.step_select(num::id(ACT_SELECT_BLIND), &[]);
	assert_eq!((info.deck_drop, info.reward), (0.0, 0.0));
	let m = deck_metrics(env.game());
	let at_start = info.deck_metrics.expect("the blind's round starts");
	assert_eq!(at_start.idol_entropy, m.idol_entropy);
	assert_eq!(at_start.unreachable, m.unreachable);
	assert_eq!(at_start.cards, 52);
	let info = env.step_select(num::id(ACT_DISCARD), &[0]);
	assert!(
		info.deck_metrics.is_none(),
		"only the round's first step is its start"
	);
}

#[test]
fn options_that_break_the_episode_or_its_rewards_are_refused() {
	let refused = |cfg: BalConfig| BalEnv::try_new(cfg).unwrap_err().to_string();
	let money = |money_per_reward| BalConfig {
		reward_money: true,
		money_per_reward,
		..BalConfig::default()
	};
	let deckfix = |reward_deckfix| BalConfig {
		reward_deckfix,
		..BalConfig::default()
	};
	assert_eq!(
		refused(BalConfig {
			max_steps: 0,
			..BalConfig::default()
		}),
		"max_steps must be positive, got 0"
	);
	for x in [0.0, -15.0, f32::NAN, f32::INFINITY] {
		assert!(refused(money(x)).starts_with("reward_money needs"), "{x}");
	}
	assert_eq!(
		refused(BalConfig {
			reward_best_score: true,
			..money(15.0)
		}),
		"reward_best_score and reward_money are exclusive"
	);
	for x in [-1.0, f32::NAN, f32::INFINITY] {
		assert!(
			refused(deckfix(x)).starts_with("reward_deckfix must"),
			"{x}"
		);
	}
}
