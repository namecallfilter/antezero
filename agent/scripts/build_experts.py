#!/usr/bin/env python3
"""Generate v2 Gold-stake specialist ("expert") training presets with explicit,
audited per-niche boost lists (no coarse group leakage).

Key invariants:
- NEVER bans any Rare or Legendary joker (there are only 20 Rares; banning them
  drastically distorts Rare shop/pack RNG).
- NEVER bans universal glue/enablers (Hanging Chad, Dusk, Mime, Oops, Trading
  Card, Sixth Sense, hand-size/discard tech, econ, food/early-tempo bridges).
- Never bans a joker in the specialist's own synergy net (targets + boost_jokers).
- Uses continuous ShopTilt (soft-bans + favorite boosts + perishable odds tilt)
  with an independent slow cosine anneal on game shares (ban_jokers_frac 1.0->0.80,
  target_frac 0.60->0.15) that overlaps White->Gold annealing.

Usage:
    python agent/scripts/build_experts.py --list
    python agent/scripts/build_experts.py --out-dir agent/configs/experts
    python agent/scripts/build_experts.py --jokers-csv runs/129c/jokers.csv --list
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

REPO_ROOT = Path(__file__).resolve().parents[2]
JOKER_SPEC_PATH = REPO_ROOT / "sim" / "data" / "joker_spec.json"
# deck_phi_good per deck_target (and the vanilla scores, for the comments), from scripts/calibrate_deck_phi.py.
DECK_PHI_PATH = REPO_ROOT / "agent" / "configs" / "experts" / "deck_phi_calibration.json"
DECK_BETA = 0.15
BOOST_RARE_MULT = 4.0


def win_grid(beta: float, win_hand: float) -> dict[str, int | float]:
    """0.02-wide HL-Gauss bins centred on 0 and 1 covering [-beta, 1 + beta + win_hand] with >= 0.01 margin."""
    n_neg = math.ceil((beta + 0.01 - 1e-12) / 0.02)
    n_pos = math.ceil((beta + win_hand + 0.01 - 1e-12) / 0.02)
    lo = -round((2 * n_neg + 1) * 0.01, 2)
    hi = round(1.0 + (2 * n_pos + 1) * 0.01, 2)
    bins = 51 + n_neg + n_pos
    return {"win_bins": bins, "win_min": lo, "win_max": hi}

ALL_DECKS = [
    "b_red", "b_blue", "b_yellow", "b_green", "b_black",
    "b_magic", "b_nebula", "b_ghost", "b_abandoned", "b_checkered",
    "b_zodiac", "b_painted", "b_anaglyph", "b_plasma", "b_erratic",
]

# Surgical 13-joker soft-ban pool: empirical Ante-8 Pairslop / anti-discard /
# anti-deckfix carries from 129c @ u20000 (constellation kept unbanned; early
# flat-mult bridges & underused scalers kept unbanned). Each joker is
# automatically exempted in any niche that boosts it.
DEFAULT_SHORTCUT_BANS = [
    "j_supernova",
    "j_hologram",
    "j_blackboard",
    "j_green_joker",
    "j_fortune_teller",
    "j_card_sharp",
    "j_vampire",
    "j_ramen",
    "j_flash",
    "j_blue_joker",
    "j_acrobat",
    "j_trousers",
    "j_half",
]

# Universal glue, deck-fixers, boss safety, econ, and self-expiring early-tempo
# bridges: explicitly NEVER banned in any specialist preset.
UNIVERSAL_KEEP = {
    # Universal retrigger / synergy glue
    "j_hanging_chad", "j_dusk", "j_selzer", "j_mime", "j_oops", "j_ring_master",
    # Deck-fixing & hand/discard tech
    "j_trading", "j_sixth_sense", "j_juggler", "j_turtle_bean", "j_troubadour",
    "j_drunkard", "j_merry_andy", "j_burglar",
    # Boss / tag safety
    "j_luchador", "j_mr_bones", "j_diet_cola", "j_matador",
    # Economy & shop/consumable flow
    "j_mail", "j_golden", "j_egg", "j_business", "j_reserved_parking",
    "j_faceless", "j_cloud_9", "j_rocket", "j_to_the_moon", "j_gift",
    "j_delayed_grat", "j_ticket", "j_chaos", "j_credit_card", "j_riff_raff",
    "j_cartomancer", "j_hallucination", "j_astronomer", "j_satellite", "j_space",
    # Food / self-expiring early-ante tempo bridges (ramen excluded: anti-discard Pairslop carry)
    "j_ice_cream", "j_popcorn", "j_gros_michel", "j_misprint",
}


@dataclass(frozen=True)
class ExpertSpec:
    name: str
    title: str
    description: str
    target_jokers: tuple[str, ...]
    extra_boost_jokers: tuple[str, ...]
    deck_target: str  # the win-kept deck shaping's potential (sim DeckTarget; "none": no deck shaping)
    deck_boosts: dict[str, float]  # relative weight per deck (default deck = 1.0)
    extra_ban_jokers: tuple[str, ...] = ()  # optional niche-specific extra soft-bans (Common/Uncommon only)
    target_frac: float = 0.60
    target_frac_end: float = 0.15
    ban_jokers_frac: float = 1.00
    ban_jokers_frac_end: float = 0.80
    ban_jokers_keep_prob: float = 0.20
    ban_jokers_perishable_prob: float = 0.85
    boost_jokers_mult: float = 2.0
    boost_jokers_rare_mult: float = BOOST_RARE_MULT
    boost_jokers_perishable_prob: float = 0.15
    other_jokers_perishable_mult: float = 1.5
    expert_anneal_end: int = 15000
    target_anneal_start: int = -1
    target_anneal_end: int = -1
    reward_deck_beta: float = DECK_BETA  # win-kept deck shaping weight (0 with deck_target "none")
    reward_deck_beta_end: float = -1.0   # >= 0: end value along expert_anneal (-1: hold)
    win_hand_target: str = "none"        # target-hand family for winning boss round (four_kind = 4oaK/5oaK/Flush Five)
    reward_win_hand: float = 0.0         # optional additive bonus on matching wins
    win_other_scale: float = 1.0         # 0/1 win multiplier for non-matching wins (e.g. 0.25 = 4:1 ratio)
    win_other_scale_end: float = -1.0    # >= 0: end value along expert_anneal (-1: hold)


# v2 Specialist Roster: 8 clean, audited archetypes with zero cross-niche leakage.
EXPERTS: tuple[ExpertSpec, ...] = (
    ExpertSpec(
        name="low_ranks",
        title="Low Ranks (Abandoned Theme)",
        description="Numbered 2–5 / Odd / Even / Ace synergies — zero face-card leakage",
        target_jokers=(
            "j_wee", "j_hack", "j_fibonacci", "j_odd_todd",
            "j_even_steven", "j_walkie_talkie", "j_8_ball", "j_scholar",
        ),
        extra_boost_jokers=("j_hiker", "j_dusk", "j_selzer"),
        deck_target="low_cards",
        expert_anneal_end=10000,
        ban_jokers_frac_end=0.0,
        target_anneal_start=2000,
        target_anneal_end=5000,
        target_frac_end=0.0,
        reward_deck_beta=0.40,
        reward_deck_beta_end=0.10,
        win_hand_target="low_cards",
        reward_win_hand=0.0,
        win_other_scale=0.25,
        win_other_scale_end=0.80,
        deck_boosts={"b_abandoned": 4.0, "b_erratic": 2.5, "b_magic": 1.5, "b_plasma": 1.5},
    ),
    ExpertSpec(
        name="straights",
        title="Straights & Straight Flush",
        description="Sequential hand scaling + hand-size/discard draw consistency (2-stage auto-batch + vanilla Stage 2)",
        target_jokers=(
            "j_runner", "j_shortcut", "j_four_fingers", "j_order",
            "j_superposition", "j_crazy", "j_devious", "j_seance",
        ),
        extra_boost_jokers=("j_juggler", "j_troubadour", "j_drunkard"),
        deck_target="straight",
        expert_anneal_end=10000,
        ban_jokers_frac_end=0.0,
        target_anneal_start=2000,
        target_anneal_end=5000,
        target_frac_end=0.0,
        reward_deck_beta=0.40,
        reward_deck_beta_end=0.10,
        win_hand_target="straight",
        reward_win_hand=0.0,
        win_other_scale=0.25,
        win_other_scale_end=0.80,
        deck_boosts={"b_abandoned": 2.5, "b_painted": 2.5, "b_blue": 1.5, "b_red": 1.5},
    ),
    ExpertSpec(
        name="suit_flush",
        title="Single-Suit & Flush",
        description="Monosuit Flush & suit-payoff builds (no multi-suit Flower Pot / Seeing Double)",
        target_jokers=(
            "j_bloodstone", "j_ancient", "j_arrowhead", "j_onyx_agate",
            "j_rough_gem", "j_blackboard", "j_tribe", "j_castle", "j_smeared", "j_oops",
        ),
        extra_boost_jokers=(
            "j_wrathful_joker", "j_gluttenous_joker", "j_lusty_joker",
            "j_greedy_joker", "j_droll", "j_crafty", "j_four_fingers",
        ),
        deck_target="flush_count",
        expert_anneal_end=10000,
        ban_jokers_frac_end=0.0,
        target_anneal_start=2000,
        target_anneal_end=5000,
        target_frac_end=0.0,
        reward_deck_beta=0.40,
        reward_deck_beta_end=0.10,
        win_hand_target="flush",
        reward_win_hand=0.0,
        win_other_scale=0.25,
        win_other_scale_end=0.80,
        deck_boosts={"b_checkered": 4.0, "b_erratic": 2.5, "b_magic": 1.5, "b_nebula": 1.5},
    ),
    ExpertSpec(
        name="four_kind",
        title="4 / 5-of-a-Kind & Deck Thinning",
        description="Rank-agnostic 3/4/5oaK & heavy tarot/spectral deck-fixing (incl. Vagabond) with nonspecific retriggers only",
        target_jokers=(
            "j_family", "j_trio", "j_idol", "j_dna",
            "j_sixth_sense", "j_trading", "j_vagabond", "j_dusk",
        ),
        extra_boost_jokers=("j_zany", "j_wily", "j_selzer", "j_erosion", "j_cartomancer"),
        deck_target="four_kind_dig",
        expert_anneal_end=12000,
        target_anneal_start=2000,
        target_anneal_end=5000,
        target_frac_end=0.0,
        reward_deck_beta=0.40,
        reward_deck_beta_end=0.10,
        win_hand_target="four_kind",
        reward_win_hand=0.0,
        win_other_scale=0.25,
        win_other_scale_end=0.80,
        deck_boosts={"b_erratic": 4.0, "b_ghost": 2.0, "b_magic": 2.0, "b_abandoned": 2.0},
    ),
    ExpertSpec(
        name="kings_steel",
        title="Held-in-Hand Steel Kings / Queens",
        description="Baron / Mime / Steel / Shoot the Moon + hand-size (no played-face Photochad leakage)",
        target_jokers=(
            "j_baron", "j_mime", "j_steel_joker", "j_shoot_the_moon",
            "j_reserved_parking", "j_dna", "j_trading",
        ),
        extra_boost_jokers=("j_juggler", "j_troubadour", "j_turtle_bean", "j_raised_fist", "j_sixth_sense"),
        deck_target="held_mult",
        deck_boosts={"b_erratic": 3.0, "b_painted": 3.0, "b_plasma": 2.0, "b_ghost": 2.0},
    ),
    ExpertSpec(
        name="deck_growth",
        title="Deck Growth & Enhancements",
        description="Card-adding, Stone, Glass, Lucky, and enhancement-scaling builds",
        target_jokers=(
            "j_hologram", "j_certificate", "j_marble", "j_stone",
            "j_vampire", "j_midas_mask", "j_drivers_license", "j_glass", "j_lucky_cat", "j_oops",
        ),
        extra_boost_jokers=("j_dna",),
        deck_target="none",
        reward_deck_beta=0.0,
        deck_boosts={"b_magic": 2.5, "b_zodiac": 2.5, "b_ghost": 2.0, "b_plasma": 1.5},
    ),
    ExpertSpec(
        name="face_cards",
        title="Played Face Cards & Jack Discard",
        description="Played face-card retriggers & payoffs (Photograph, Sock, Scary, Smiley, Pareidolia, Hit the Road)",
        target_jokers=(
            "j_photograph", "j_sock_and_buskin", "j_scary_face", "j_smiley",
            "j_pareidolia", "j_hit_the_road", "j_midas_mask", "j_business", "j_faceless",
        ),
        extra_boost_jokers=("j_dusk", "j_selzer", "j_reserved_parking", "j_ticket"),
        deck_target="face_cards",
        deck_boosts={"b_erratic": 3.0, "b_yellow": 2.0, "b_painted": 2.0, "b_plasma": 1.5},
    ),
    ExpertSpec(
        name="weird_scaling",
        title="Weird / Hard-to-Use Scaling",
        description="Dagger, Obelisk, Invisible, Glass, Flower Pot, Seeing Double, Loyalty, Throwback — extra 3x boost & competing scalers soft-banned",
        target_jokers=(
            "j_ceremonial", "j_obelisk", "j_invisible", "j_glass",
            "j_flower_pot", "j_seeing_double", "j_loyalty_card", "j_throwback",
        ),
        extra_boost_jokers=("j_egg", "j_gift", "j_riff_raff"),
        extra_ban_jokers=(
            "j_constellation", "j_hologram", "j_vampire", "j_flash",
            "j_bull", "j_bootstraps", "j_acrobat", "j_blackboard",
            "j_steel_joker", "j_lucky_cat", "j_cavendish",
            "j_madness", "j_stencil",
        ),
        deck_target="concentration",
        deck_boosts={"b_black": 3.0, "b_ghost": 2.5, "b_anaglyph": 2.5, "b_yellow": 2.0},
        boost_jokers_mult=3.0,
    ),
    ExpertSpec(
        name="econ_scaling",
        title="Economy, Reroll & Tarot/Planet Scaling",
        description="Underutilized econ engines & money/shop/consumable payoffs (Bull, Bootstraps, Flash, Rocket, To the Moon, Satellite, Ticket, Astronomer, Cartomancer)",
        target_jokers=(
            "j_bull", "j_bootstraps", "j_flash", "j_rocket",
            "j_to_the_moon", "j_satellite", "j_ticket", "j_cloud_9",
            "j_astronomer", "j_cartomancer",
        ),
        extra_boost_jokers=("j_constellation", "j_gift", "j_chaos"),
        deck_target="none",
        reward_deck_beta=0.0,
        deck_boosts={"b_yellow": 3.5, "b_zodiac": 2.5, "b_anaglyph": 2.5, "b_magic": 2.0},
        boost_jokers_mult=2.5,
    ),
)


def load_rarities() -> dict[str, str]:
    spec = json.loads(JOKER_SPEC_PATH.read_text())
    return {k: v["rarity"] for k, v in spec["entries"].items()}


def shortcut_pool_from_csv(path: Path, rarities: dict[str, str], top_k: int) -> list[str]:
    """Read the last update's per-joker usage from a run's `jokers.csv` and
    return the top-K Common/Uncommon jokers outside UNIVERSAL_KEEP."""
    rows_by_u: dict[int, list[tuple[str, float]]] = {}
    with path.open() as f:
        for row in csv.DictReader(f):
            u = int(row["update"])
            key = row["joker"]
            if not key.startswith("j_"):
                key = f"j_{key}"
            held = float(row.get("held_rate", row.get("held", 0.0)))
            rows_by_u.setdefault(u, []).append((key, held))
    if not rows_by_u:
        raise ValueError(f"{path}: no rows found")
    last_u = max(rows_by_u)
    ranked = sorted(rows_by_u[last_u], key=lambda kv: -kv[1])
    out = []
    for k, _ in ranked:
        if rarities.get(k) not in ("common", "uncommon"):
            continue
        if k in UNIVERSAL_KEEP:
            continue
        out.append(k)
        if len(out) >= top_k:
            break
    return out


def build_combo_weights(deck_boosts: dict[str, float], stake: int = 8) -> dict[str, list[float]]:
    """Single-stake combo_weights table with natural decks upweighted."""
    table: dict[str, list[float]] = {}
    for d in ALL_DECKS:
        row = [0.0] * 8
        row[stake - 1] = float(deck_boosts.get(d, 1.0))
        table[d] = row
    return table


def compute_lists(
    spec: ExpertSpec,
    shortcut_pool: Iterable[str],
    rarities: dict[str, str],
) -> tuple[list[str], list[str]]:
    """Return `(boost_jokers, ban_jokers)` for `spec`."""
    boost: list[str] = []
    for j in (*spec.target_jokers, *spec.extra_boost_jokers):
        if j not in boost:
            assert j in rarities, f"Unknown joker key in {spec.name}: {j}"
            assert rarities[j] != "legendary", f"Legendary joker in boost list of {spec.name}: {j}"
            boost.append(j)

    protected: set[str] = set(boost) | UNIVERSAL_KEEP

    bans = []
    for j in (*shortcut_pool, *spec.extra_ban_jokers):
        rarity = rarities.get(j)
        if rarity in ("rare", "legendary"):
            continue  # hard invariant: never ban Rares or Legendaries
        if j in protected:
            continue
        if j not in bans:
            bans.append(j)

    assert all(rarities.get(j) in ("common", "uncommon") for j in bans), (
        f"Rare/Legendary joker leaked into ban list for {spec.name}: {bans}"
    )
    assert not (set(bans) & UNIVERSAL_KEEP), (
        f"Universal keep joker leaked into ban list for {spec.name}: {set(bans) & UNIVERSAL_KEEP}"
    )
    return boost, bans


def render_yaml(spec: ExpertSpec, boost: list[str], bans: list[str], deck_phi: dict, deck_phi_wins: int,
                stake: int = 8) -> str:
    cw_src = build_combo_weights(spec.deck_boosts, stake=1)
    cw_tgt = build_combo_weights(spec.deck_boosts, stake=stake)
    lines = [
        f"# Specialist expert preset (v2): {spec.name} — {spec.title}",
        f"# {spec.description}",
        "# Generated by agent/scripts/build_experts.py (0 Rare/Legendary or universal-glue jokers banned).",
        "",
        "all_stakes: true",
        'stakes: ""',
        f"stake_only: {stake}",
        f"combo_weights: {json.dumps(cw_src)}",
        f"tgt_combo_weights: {json.dumps(cw_tgt)}",
        "",
        f"target_frac: {spec.target_frac}",
        f"target_jokers: {','.join(spec.target_jokers)}",
        "target_trigger_reward: 0.25",
        "target_sold_penalty: 1.0",
        "",
        f"ban_jokers: {','.join(bans)}",
        f"ban_jokers_frac: {spec.ban_jokers_frac}",
        f"ban_jokers_keep_prob: {spec.ban_jokers_keep_prob}",
        f"ban_jokers_perishable_prob: {spec.ban_jokers_perishable_prob}",
        "",
        f"boost_jokers: {','.join(boost)}",
        f"boost_jokers_mult: {spec.boost_jokers_mult}",
        f"boost_jokers_rare_mult: {spec.boost_jokers_rare_mult}",
        f"boost_jokers_perishable_prob: {spec.boost_jokers_perishable_prob}",
        f"other_jokers_perishable_mult: {spec.other_jokers_perishable_mult}",
        "",
        "# Independent slow anneal on game shares (overlaps White->Gold anneal; keeps >=80% tilted games):",
        "expert_anneal_start: 2000",
        f"expert_anneal_end: {spec.expert_anneal_end}",
        f"ban_jokers_frac_end: {spec.ban_jokers_frac_end}",
        f"target_frac_end: {spec.target_frac_end}",
        *([f"target_anneal_start: {spec.target_anneal_start}",
           f"target_anneal_end: {spec.target_anneal_end}"] if spec.target_anneal_start >= 0 else []),
        "expert_anneal_shape: cosine",
        "",
        "# Win-kept deck shaping (on from u0, outside the anneal): each round start pays",
        "# reward_deck_beta * the change in Phi^ = clip((score - vanilla) / (deck_phi_good - vanilla), 0, 1), vanilla the",
        "# score of a fresh deck of the game's kind at Gold (computed per game by the sim);",
        "# a game that ends without the win pays -beta * Phi^_last, so only a win keeps beta * (Phi^_final - Phi^_0).",
        f"deck_target: {spec.deck_target}",
        "reward_deck_target: 0.0",
        f"reward_deck_beta: {spec.reward_deck_beta}",
        *([f"reward_deck_beta_end: {spec.reward_deck_beta_end}"] if spec.reward_deck_beta_end >= 0 else []),
    ]
    if spec.reward_deck_beta > 0:
        cal = deck_phi[spec.deck_target]
        lines += [
            f"# vanilla {cal['vanilla']:.6f} for most decks ({cal['vanilla_min']:.6f}..{cal['vanilla_max']:.6f} over all 15)",
            f"deck_phi_good: {cal['good']:.6f}   # top 1% (p99) of {deck_phi_wins} human Gold wins ({DECK_PHI_PATH.name})",
        ]
    if spec.win_hand_target != "none" and (spec.reward_win_hand > 0 or spec.win_other_scale < 1.0):
        lines += [
            "",
            "# Target-hand win objective (outside the anneal) when >50% of the winning boss round's points match:",
            f"win_hand_target: {spec.win_hand_target}",
            f"reward_win_hand: {spec.reward_win_hand}",
            *([f"win_other_scale: {spec.win_other_scale}"] if spec.win_other_scale < 1.0 else []),
            *([f"win_other_scale_end: {spec.win_other_scale_end}"] if spec.win_other_scale_end >= 0 else []),
        ]
    beta_max = max(spec.reward_deck_beta, spec.reward_deck_beta_end) if spec.deck_target != "none" else 0.0
    wh_add = spec.reward_win_hand if spec.win_hand_target != "none" else 0.0
    if beta_max > 0 or wh_add > 0:
        grid = win_grid(beta_max, wh_add)
        lines += [f"{k}: {v}" for k, v in grid.items()]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--list", action="store_true", help="Print summary of all expert presets")
    ap.add_argument("--out-dir", type=Path, help="Write YAML preset overlays to this directory")
    ap.add_argument("--jokers-csv", type=Path, help="Derive shortcut ban pool from a run's jokers.csv")
    ap.add_argument("--top-k", type=int, default=15, help="Top-K Common/Uncommon jokers from jokers.csv")
    ap.add_argument("--stake", type=int, default=8, help="Target stake (1..8, default 8 = Gold)")
    args = ap.parse_args()

    rarities = load_rarities()
    cal = json.loads(DECK_PHI_PATH.read_text())

    if args.jokers_csv:
        shortcut_pool = shortcut_pool_from_csv(args.jokers_csv, rarities, args.top_k)
    else:
        shortcut_pool = list(DEFAULT_SHORTCUT_BANS)

    if args.out_dir:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        # Clean stale YAMLs from prior versions (e.g. removed niches).
        valid_names = {f"{s.name}.yaml" for s in EXPERTS}
        for old in args.out_dir.glob("*.yaml"):
            if old.name not in valid_names:
                old.unlink()

    for spec in EXPERTS:
        boost, bans = compute_lists(spec, shortcut_pool, rarities)
        if args.list or not args.out_dir:
            boosts = ", ".join(f"{k}:{v:g}x" for k, v in spec.deck_boosts.items())
            print(f"[{spec.name}] {spec.title} — {spec.description}")
            print(f"  targets ({len(spec.target_jokers)}): {', '.join(spec.target_jokers)}")
            print(f"  boost   ({len(boost)}, {spec.boost_jokers_mult:g}x, {int(spec.boost_jokers_perishable_prob*100)}% perish): {', '.join(boost)}")
            print(f"  softban ({len(bans)}, {spec.ban_jokers_keep_prob:g}x, {int(spec.ban_jokers_perishable_prob*100)}% perish, 0 rare): {', '.join(bans)}")
            print(f"  deck_target={spec.deck_target} (beta={spec.reward_deck_beta}) | boosts: {boosts}")
        if args.out_dir:
            out_path = args.out_dir / f"{spec.name}.yaml"
            out_path.write_text(render_yaml(spec, boost, bans, cal["targets"], cal["wins"], stake=args.stake))
            print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
