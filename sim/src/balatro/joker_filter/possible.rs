//! Necessary conditions for a joker to trigger on some play: what the
//! search tests before it looks at the plays, to skip the jokers that cannot
//! trigger (each is true whenever some play may trigger the joker; the
//! property test checks that the search drops no triggerable joker).

use super::context::{Actor, Ctx, Retouch, count};
use super::play::{MAX_PLAY, hand_joker, played_most};
use crate::data::{BlindKind, HandType, Joker, Rarity};
use crate::num;
use crate::rng::lua_mod;

/// Whether the joker `a` could trigger on some play: a necessary condition
/// (true when unsure), to skip searching the plays for it.
pub(super) fn possible(cx: &Ctx<'_>, a: Actor) -> bool {
	use Joker as J;
	if any_play(cx, a) {
		return true;
	}
	if cx.hook
		&& matches!(
			a.kind,
			J::Mail | J::Castle | J::HitTheRoad | J::Yorick | J::Trading
		) {
		return true;
	}
	if let Some(ok) = card_possible(cx, a).or_else(|| hand_possible(cx, a)) {
		return ok;
	}
	let masks = &cx.m;
	let game = cx.g;
	let live = cx.all & !cx.debuff;
	let acting = |kind: Joker| cx.n_acting(kind) > 0;
	// Money that may be paid before the joker pass (Bull, Bootstraps).
	let money = game.run.dollars + game.run.dollar_buffer.unwrap_or(0.0);
	let earns = || {
		!cx.retouches().is_empty()
			|| cx.gold_seal | masks.lucky != 0
			|| (acting(J::RoughGem) && masks.suit[3] != 0)
			|| (acting(J::Ticket) && masks.gold != 0)
			|| ((acting(J::Business) || acting(J::ReservedParking)) && masks.face != 0)
			|| acting(J::TodoList)
			|| acting(J::Matador)
			|| (cx.hook && acting(J::Mail))
	};
	match a.kind {
		J::Vampire => cx.drain != 0,
		J::Baron => masks.rank[13] & !cx.debuff != 0,
		J::ShootTheMoon => masks.rank[12] & !cx.debuff != 0,
		J::ReservedParking => masks.face != 0,
		J::Hiker | J::Selzer | J::HangingChad => live != 0,
		J::Dusk => game.round.hands_left == 1.0 && live != 0,
		J::Dna => game.round.hands_played == 0.0,
		J::SixthSense => game.round.hands_played == 0.0 && masks.rank[6] != 0,
		J::Square => count(cx.all) >= 4,
		J::Vagabond => vagabond_possible(cx),
		J::Hologram => cx.dna > 0,
		J::Caino => {
			masks.face != 0 && (masks.glass != 0 || cx.has_sixth || !cx.retouches().is_empty())
		}
		J::Glass => masks.glass & live != 0 || !cx.retouches().is_empty(),
		J::Oops => {
			!a.bp
				&& cx.oops_held
				&& (masks.lucky & live != 0
					|| cx.has_space
					|| cx.has_bloodstone
					|| cx.has_8ball
					|| cx.has_business
					|| cx.has_parking)
		}
		J::Acrobat => game.round.hands_left == 1.0,
		J::Blackboard => count(cx.all & !cx.black) <= if cx.hook { 7 } else { 5 },
		J::Mime => {
			let held = cx.all;
			held & masks.steel & !cx.debuff != 0
				|| (cx.has_baron && held & masks.rank[13] != 0)
				|| (cx.has_moon && held & masks.rank[12] != 0)
				|| (cx.has_parking && masks.face != 0)
				|| (cx.has_fist && held & !masks.stone != 0)
		}
		J::Baseball => game.areas.jokers.iter().enumerate().any(|(other, c)| {
			other != a.target && c.joker().is_some_and(|oj| oj.rarity() == Rarity::Uncommon)
		}),
		J::Matador => {
			let blind = &game.blind;
			let boss_triggers = matches!(
				blind.kind,
				Some(
					BlindKind::Flint
						| BlindKind::Arm
						| BlindKind::Ox
						| BlindKind::Psychic
						| BlindKind::Eye
						| BlindKind::Mouth
				)
			);
			cx.debuff != 0 || (!blind.disabled && boss_triggers)
		}
		J::LoyaltyCard => {
			let every = 5.0;
			let created = game.areas.jokers[a.target].core.hands_played_at_create;
			lua_mod(every - 1.0 - (game.run.hands_played - created), every + 1.0) == every
		}
		J::Bull => money > 0.0 || earns(),
		J::Bootstraps => money >= 5.0 || earns(),
		// (A single card that is not a face card scores as a high card.)
		J::RideTheBus => cx.all & !masks.face != 0 || has_vampire(cx),
		J::Half => !game.blind.active(BlindKind::Psychic),
		J::RaisedFist | J::GreenJoker | J::Space => true,
		_ => false,
	}
}

/// [`possible`] for Vagabond: a free consumable slot, and $4 or less in the
/// joker pass (after The Tooth's $1 per card played, or The Ox's toll).
fn vagabond_possible(cx: &Ctx<'_>) -> bool {
	let blind = &cx.g.blind;
	let tooth = if blind.active(BlindKind::Tooth) {
		num::float(MAX_PLAY)
	} else {
		0.0
	};
	cx.rooms > 0.0 && (cx.g.run.dollars - tooth <= 4.0 || blind.active(BlindKind::Ox))
}

/// Whether a Vampire drains the scoring cards before they score.
fn has_vampire(cx: &Ctx<'_>) -> bool {
	cx.retouches().iter().any(|r| r.kind == Retouch::Vampire)
}

/// [`possible`] for the jokers that pay for a scoring card: some card of the
/// hand passes the joker's test (any card may, once Vampire drains them).
/// `None` for the other jokers.
fn card_possible(cx: &Ctx<'_>, a: Actor) -> Option<bool> {
	use Joker as J;
	let masks = &cx.m;
	let live = cx.all & !cx.debuff;
	let rank = |id: usize| masks.rank[id] & !cx.debuff;
	let vampire = has_vampire(cx);
	let midas = cx.retouches().iter().any(|r| r.kind == Retouch::Midas);
	let mask = match a.kind {
		J::GreedyJoker | J::RoughGem => masks.suit[3],
		J::LustyJoker | J::Bloodstone => masks.suit[1],
		J::WrathfulJoker | J::Arrowhead => masks.suit[0],
		J::GluttenousJoker | J::OnyxAgate => masks.suit[2],
		J::Ancient => masks.ancient,
		J::Scholar => rank(14),
		J::WalkieTalkie => rank(10) | rank(4),
		J::Fibonacci => rank(2) | rank(3) | rank(5) | rank(8) | rank(14),
		J::EvenSteven => rank(2) | rank(4) | rank(6) | rank(8) | rank(10),
		J::OddTodd => rank(3) | rank(5) | rank(7) | rank(9) | rank(14),
		J::Triboulet => rank(12) | rank(13),
		J::Hack => rank(2) | rank(3) | rank(4) | rank(5),
		J::Wee => rank(2),
		J::J8Ball => rank(8),
		J::Idol => masks.idol,
		J::Ticket if midas => masks.gold & live | masks.face,
		J::Ticket => masks.gold & live,
		J::LuckyCat => masks.lucky & live,
		J::ScaryFace | J::Smiley | J::Photograph | J::Business | J::SockAndBuskin => masks.face,
		J::MidasMask => return Some(masks.face != 0 || (vampire && masks.stone != 0)),
		_ => return None,
	};
	// (8 Ball's Tarot needs a free consumable slot.)
	let room = a.kind != J::J8Ball || cx.rooms > 0.0;
	Some(room && (mask != 0 || vampire))
}

/// [`possible`] for the jokers that need a poker hand (or the scoring cards
/// of one) in the play: the hand can be made of the hand's cards. `None` for
/// the other jokers.
fn hand_possible(cx: &Ctx<'_>, a: Actor) -> Option<bool> {
	use Joker as J;
	let masks = &cx.m;
	let can = |hand: HandType| cx.hands.contains(hand);
	let vampire = has_vampire(cx);
	Some(match a.kind {
		J::Superposition => cx.rooms > 0.0 && can(HandType::Straight) && masks.rank[14] != 0,
		J::Seance => cx.rooms > 0.0 && can(HandType::StraightFlush),
		J::Trousers => can(HandType::TwoPair),
		J::Runner | J::Shortcut => can(HandType::Straight),
		J::FourFingers => can(HandType::Straight) || can(HandType::Flush),
		J::TodoList => cx.ability(a).to_do.is_some_and(can),
		J::CardSharp => {
			let hands = &cx.g.hands;
			HandType::ALL
				.into_iter()
				.any(|hand| hands[hand].played_this_round > 0.0 && can(hand))
		}
		// (Four scoring cards: two pair, four of a kind, a straight, a flush.)
		J::FlowerPot => {
			// (Its suits count debuffed cards.)
			let any = &cx.suit_any;
			let wild = count(any[0] & any[1] & any[2] & any[3]);
			let suits = any.iter().filter(|&&s| s != 0).count();
			let four = cx.splash
				|| can(HandType::TwoPair)
				|| can(HandType::FourOfAKind)
				|| can(HandType::Straight)
				|| can(HandType::Flush);
			(suits + wild >= 4 && four) || vampire
		}
		// (Two scoring cards: a pair, a straight, a flush.)
		J::SeeingDouble => {
			let two =
				cx.splash || can(HandType::Pair) || can(HandType::Straight) || can(HandType::Flush);
			let clubs = masks.suit[2];
			let suits = clubs != 0 && (masks.suit[0] | masks.suit[1] | masks.suit[3]) & !clubs != 0
				|| count(clubs) >= 2;
			(suits && two) || vampire
		}
		J::Obelisk => HandType::ALL
			.into_iter()
			.any(|hand| can(hand) && !played_most(cx, hand)),
		_ => return hand_joker(a.kind).map(|(hand, _)| can(hand)),
	})
}

/// Whether the joker-pass effect of `a` is real for any hand the boss does
/// not debuff, whatever the cards (a state test only).
fn any_play(cx: &Ctx<'_>, a: Actor) -> bool {
	use Joker as J;
	let g = cx.g;
	let ab = cx.ability(a);
	if a.kind != J::SeeingDouble
		&& a.kind != J::Obelisk
		&& hand_joker(a.kind).is_none()
		&& ab.x_mult > 1.0
	{
		return true;
	}
	match a.kind {
		J::Abstract
		| J::Misprint
		| J::Stuntman
		| J::Supernova
		| J::GrosMichel
		| J::Cavendish
		| J::GreenJoker => true,
		J::MysticSummit => g.round.discards_left == 0.0,
		J::Banner => g.round.discards_left > 0.0,
		J::BlueJoker => !g.areas.deck.is_empty(),
		J::Erosion => g.run.starting_deck_size - num::float(g.areas.playing_card_count()) > 0.0,
		J::FortuneTeller => g.history.consumable_usage_tarot > 0.0,
		J::Stencil => ab.x_mult != 1.0,
		J::Wee | J::Square | J::Runner | J::IceCream => ab.chips != 0.0,
		J::Castle => ab.chips > 0.0,
		J::Stone => ab.stone_tally > 0.0,
		J::SteelJoker => ab.steel_tally > 0.0,
		J::DriversLicense => ab.driver_tally >= 16.0,
		J::Joker => ab.mult != 0.0,
		J::Ceremonial | J::Swashbuckler | J::Trousers | J::Flash | J::Popcorn | J::RedCard => {
			ab.mult > 0.0
		}
		J::Caino => ab.caino_xmult > 1.0,
		_ => false,
	}
}
