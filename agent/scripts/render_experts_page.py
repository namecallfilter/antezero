#!/usr/bin/env python3
"""Render a self-contained, interactive HTML overview of the v2 specialist
("expert") roster with real Balatro joker & deck sprites (read from the sibling
RLBalatro/reference/game textures at build time; not committed as binary assets).

Usage:
    python agent/scripts/render_experts_page.py \
        --out /home/ksprague/claude_playground/claude-01/experts_v2.html
"""
from __future__ import annotations

import argparse
import base64
import html
import json
import re
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
import build_experts as be  # noqa: E402

REPO_ROOT = SCRIPT_DIR.parents[1]
WORKSPACE_ROOT = REPO_ROOT.parent
GAME_DIR = WORKSPACE_ROOT / "RLBalatro" / "reference" / "game"
JOKER_SPEC_PATH = REPO_ROOT / "sim" / "data" / "joker_spec.json"
DECK_SPEC_PATH = REPO_ROOT / "sim" / "data" / "deck_spec.json"
USAGE_PATH = REPO_ROOT / "agent" / "data" / "joker_usage_129c.json"

UNIVERSAL_KEEP_GROUPS = [
    ("Retrigger & Synergy Glue", ["j_hanging_chad", "j_dusk", "j_selzer", "j_mime", "j_oops", "j_ring_master"]),
    ("Deck-Fixing & Hand/Discard Tech", [
        "j_trading", "j_sixth_sense", "j_juggler", "j_turtle_bean",
        "j_troubadour", "j_drunkard", "j_merry_andy", "j_burglar",
    ]),
    ("Boss & Tag Safety", ["j_luchador", "j_mr_bones", "j_diet_cola", "j_matador"]),
    ("Economy & Shop/Consumable Flow", [
        "j_mail", "j_golden", "j_egg", "j_business", "j_reserved_parking",
        "j_faceless", "j_cloud_9", "j_rocket", "j_to_the_moon", "j_gift",
        "j_delayed_grat", "j_ticket", "j_chaos", "j_credit_card", "j_riff_raff",
        "j_cartomancer", "j_hallucination", "j_astronomer", "j_satellite", "j_space",
    ]),
    ("Self-Expiring Food & Early Tempo", [
        "j_ice_cream", "j_popcorn", "j_gros_michel", "j_misprint",
    ]),
]

RARITY_COLORS = {
    "common": ("#3b82f6", "#1d4ed8"),
    "uncommon": ("#22c55e", "#15803d"),
    "rare": ("#ef4444", "#b91c1c"),
    "legendary": ("#a855f7", "#7e22ce"),
}

# Live / latest specialist run status badges (updated 2026-12-22)
EXPERT_RUN_STATUS: dict[str, tuple[str, str]] = {
    "four_kind": ("✓ 136i: 51.87% @ u23k (82.7% 4oaK, vanilla Stage 2)", "st-live"),
    "straights": ("⏳ 136j: Queued (2-stage SNR auto-batch, u0→10k→15k)", "st-queued"),
    "low_ranks": ("pilot 135/135a (d192) · d384 v3 pending", "st-next"),
    "suit_flush": ("v3 recipe ready (win_hand_target=flush)", "st-next"),
    "kings_steel": ("pilot 135c (d192) · d384 v3 pending", "st-next"),
}


def parse_lua_positions(lua_path: Path) -> tuple[dict[str, tuple[int, int]], dict[str, tuple[int, int]]]:
    lua = lua_path.read_text()
    j_pos: dict[str, tuple[int, int]] = {}
    for m in re.finditer(
        r"\b(j_[a-z0-9_]+)\s*=\s*\{[^\n]*?pos\s*=\s*\{\s*x\s*=\s*(\d+)\s*,\s*y\s*=\s*(\d+)\s*\}",
        lua,
    ):
        j_pos[m.group(1)] = (int(m.group(2)), int(m.group(3)))
    b_pos: dict[str, tuple[int, int]] = {}
    for m in re.finditer(
        r"\b(b_[a-z0-9_]+)\s*=\s*\{[^\n]*?pos\s*=\s*\{\s*x\s*=\s*(\d+)\s*,\s*y\s*=\s*(\d+)\s*\}",
        lua,
    ):
        b_pos[m.group(1)] = (int(m.group(2)), int(m.group(3)))
    return j_pos, b_pos


def b64_png(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")


def joker_card_html(
    key: str,
    spec_entries: dict,
    j_pos: dict[str, tuple[int, int]],
    usage_map: dict,
    badge: str = "",
    badge_cls: str = "",
    extra_tags: list[str] | None = None,
) -> str:
    entry = spec_entries[key]
    name = entry["name"]
    rarity = entry["rarity"]
    cost = entry.get("cost", "")
    text = entry.get("text", "")
    x, y = j_pos.get(key, (0, 0))
    wee_cls = " wee" if key == "j_wee" else ""
    u = usage_map.get(key)
    rank_html = ""
    usage_tip = ""
    if u:
        rk = u["rank"]
        rk_cls = "rk-hi" if rk <= 30 else ("rk-lo" if rk >= 91 else "rk-mid")
        rank_html = f'<span class="rank-pill {rk_cls}">#{rk}</span>'
        usage_tip = (
            f' | 129c final-win #{rk} ({u["end_wins"]} A8 wins, {u["kept_win_pct"]:.0f}% kept-to-win, '
            f'pickup #{u["pickup_rank"]} @ {u["pct"]:.1f}%)'
        )
    tooltip = html.escape(f"{name} ({rarity.title()}, ${cost}){usage_tip} — {text}")
    search_blob = html.escape(f"{key} {name} {rarity} #{u['rank'] if u else ''} {text}".lower())
    badge_html = f'<span class="badge {badge_cls}">{html.escape(badge)}</span>' if badge else ""
    tags_html = ""
    if extra_tags:
        tags_html = '<div class="mini-tags">' + "".join(
            f'<span class="mini-tag">{html.escape(t)}</span>' for t in extra_tags
        ) + "</div>"
    return (
        f'<div class="jcard rarity-{rarity}" data-key="{html.escape(key)}" '
        f'data-search="{search_blob}" title="{tooltip}">'
        f'{rank_html}{badge_html}'
        f'<div class="sprite-wrap">'
        f'<div class="jsprite{wee_cls}" style="background-position: -{x * 71}px -{y * 95}px;"></div>'
        f'</div>'
        f'<div class="jname">{html.escape(name)}</div>'
        f'{tags_html}'
        f'</div>'
    )


def deck_chip_html(key: str, mult: float, deck_entries: dict, b_pos: dict[str, tuple[int, int]]) -> str:
    entry = deck_entries.get(key, {})
    name = entry.get("name", key).replace(" Deck", "")
    x, y = b_pos.get(key, (0, 0))
    return (
        f'<div class="deck-chip" title="{html.escape(name)} Deck ({mult:g}x weight)">'
        f'<div class="dsprite" style="background-position: -{x * 71}px -{y * 95}px;"></div>'
        f'<div class="dinfo"><span class="dname">{html.escape(name)}</span>'
        f'<span class="dmult">{mult:g}×</span></div>'
        f'</div>'
    )


def build_html() -> str:
    spec_entries = json.loads(JOKER_SPEC_PATH.read_text())["entries"]
    deck_entries = json.loads(DECK_SPEC_PATH.read_text())["entries"]
    usage_data = json.loads(USAGE_PATH.read_text()) if USAGE_PATH.exists() else {"jokers": {}}
    usage_map = usage_data.get("jokers", {})
    rarities = {k: v["rarity"] for k, v in spec_entries.items()}
    j_pos, b_pos = parse_lua_positions(GAME_DIR / "game.lua")

    jokers_b64 = b64_png(GAME_DIR / "resources/textures/1x/Jokers.png")
    enhancers_b64 = b64_png(GAME_DIR / "resources/textures/1x/Enhancers.png")

    # Map each joker -> list of expert names that target/boost it
    joker_experts: dict[str, list[str]] = {}
    expert_cards_html: list[str] = []
    for spec in be.EXPERTS:
        boost, bans = be.compute_lists(spec, be.DEFAULT_SHORTCUT_BANS, rarities)
        tgt_set = set(spec.target_jokers)
        for j in boost:
            joker_experts.setdefault(j, []).append(spec.name)

        deck_chips = "".join(
            deck_chip_html(dk, mult, deck_entries, b_pos)
            for dk, mult in sorted(spec.deck_boosts.items(), key=lambda kv: -kv[1])
        )
        target_cards = "".join(
            joker_card_html(j, spec_entries, j_pos, usage_map, badge="★ TGT", badge_cls="b-tgt")
            for j in spec.target_jokers
        )
        extra_boost = [j for j in boost if j not in tgt_set]
        extra_cards = "".join(
            joker_card_html(j, spec_entries, j_pos, usage_map, badge=f"+{spec.boost_jokers_mult:g}×", badge_cls="b-boost")
            for j in extra_boost
        )
        extra_ban_html = ""
        if spec.extra_ban_jokers:
            eb_cards = "".join(
                joker_card_html(j, spec_entries, j_pos, usage_map, badge="0.2×", badge_cls="b-ban")
                for j in spec.extra_ban_jokers
                if j in bans and j not in be.DEFAULT_SHORTCUT_BANS
            )
            extra_ban_html = f"""
          <div class="joker-block">
            <div class="row-label">Extra Niche Soft-Bans (competing scaling +Mult / ×Mult · 0.2× shop, 85% perishable)</div>
            <div class="jgrid compact">{eb_cards}</div>
          </div>"""
        if spec.deck_target != "none" and spec.reward_deck_beta > 0:
            beta_s = (
                f"β={spec.reward_deck_beta:g}→{spec.reward_deck_beta_end:g}"
                if spec.reward_deck_beta_end >= 0
                else f"β={spec.reward_deck_beta:g}"
            )
            dt_pill = f'deck_target: <strong>{html.escape(spec.deck_target)}</strong> ({beta_s}, win-kept)'
        else:
            dt_pill = "deck_target: <strong>none</strong> (joker-focused)"
        wh_pill = ""
        if spec.win_hand_target != "none":
            wos = (
                f"{spec.win_other_scale:g}→{spec.win_other_scale_end:g}"
                if spec.win_other_scale_end >= 0
                else f"{spec.win_other_scale:g}"
            )
            wh_pill = f'<span class="pill pill-wh">win_hand: <strong>{html.escape(spec.win_hand_target)}</strong> (other×{wos})</span>'
        status_pill = ""
        if spec.name in EXPERT_RUN_STATUS:
            st_txt, st_cls = EXPERT_RUN_STATUS[spec.name]
            status_pill = f'<span class="pill {st_cls}">{html.escape(st_txt)}</span>'
        tgt_end_u = spec.target_anneal_end if spec.target_anneal_end > 0 else spec.expert_anneal_end
        ban_s = f"ban_frac {int(spec.ban_jokers_frac*100)}%→{int(spec.ban_jokers_frac_end*100)}% (u2k→u{spec.expert_anneal_end//1000}k)"
        tgt_s = f"target_frac {int(spec.target_frac*100)}%→{int(spec.target_frac_end*100)}% (u2k→u{tgt_end_u//1000}k)"
        expert_cards_html.append(f"""
        <section class="expert-card" id="exp-{spec.name}">
          <div class="exp-head">
            <div>
              <div class="exp-kicker">configs/experts/{spec.name}.yaml · {ban_s} · {tgt_s}</div>
              <h2>{html.escape(spec.title)}</h2>
              <p class="exp-desc">{html.escape(spec.description)}</p>
            </div>
            <div class="exp-pills">
              {status_pill}
              <span class="pill pill-dt">{dt_pill}</span>
              {wh_pill}
              <span class="pill pill-cnt">{len(spec.target_jokers)} anchors · {len(boost)} boosted ({spec.boost_jokers_mult:g}× / {spec.boost_jokers_rare_mult:g}× Rare) · {len(bans)} soft-ban</span>
            </div>
          </div>
          <div class="decks-row">
            <span class="row-label">Stage 1 Boosted Decks (Uniform 15 in Stage 2)</span>
            <div class="decks-list">{deck_chips}</div>
          </div>
          <div class="joker-block">
            <div class="row-label">Anchor Targets (first-pack gift {int(spec.target_frac*100)}% → {int(spec.target_frac_end*100)}%) &amp; Boosted Synergies ({spec.boost_jokers_mult:g}× shop / {spec.boost_jokers_rare_mult:g}× Rare, {int(spec.boost_jokers_perishable_prob*100)}% perishable)</div>
            <div class="jgrid">{target_cards}{extra_cards}</div>
          </div>{extra_ban_html}
        </section>
        """)

    # Soft-banned Pair/Hologram crutches (sorted by 129c usage rank)
    ban_sorted = sorted(be.DEFAULT_SHORTCUT_BANS, key=lambda j: usage_map.get(j, {}).get("rank", 999))
    ban_cards = "".join(
        joker_card_html(j, spec_entries, j_pos, usage_map, badge="0.2×", badge_cls="b-ban")
        for j in ban_sorted
    )

    # All 20 Rares (0 banned, sorted by 129c usage rank)
    all_rares = sorted(
        [k for k, v in spec_entries.items() if v["rarity"] == "rare"],
        key=lambda j: usage_map.get(j, {}).get("rank", 999),
    )
    rare_cards = "".join(
        joker_card_html(
            j,
            spec_entries,
            j_pos,
            usage_map,
            badge="BOOST" if j in joker_experts else "1×",
            badge_cls="b-tgt" if j in joker_experts else "b-neut",
            extra_tags=joker_experts.get(j, []),
        )
        for j in all_rares
    )

    # Universal keep groups (sorted by 129c usage rank within each group)
    keep_sections = []
    for title, keys in UNIVERSAL_KEEP_GROUPS:
        skeys = sorted(keys, key=lambda j: usage_map.get(j, {}).get("rank", 999))
        cards = "".join(
            joker_card_html(j, spec_entries, j_pos, usage_map, badge="KEEP", badge_cls="b-keep")
            for j in skeys
        )
        keep_sections.append(f"""
        <div class="keep-group">
          <h3>{html.escape(title)} <span>({len(keys)})</span></h3>
          <div class="jgrid compact">{cards}</div>
        </div>
        """)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AnteZero Specialists v2 — Joker Rosters &amp; ShopTilt</title>
<style>
  :root {{
    --bg: #0f171a;
    --felt: #132226;
    --card: #18292e;
    --card2: #1d3238;
    --border: #2a464f;
    --text: #e6f0f2;
    --muted: #93adb5;
    --gold: #f5b942;
    --teal: #2dd4bf;
    --red: #f87171;
    --blue: #60a5fa;
    --green: #4ade80;
    --purple: #c084fc;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    background: radial-gradient(circle at 20% 0%, #193138 0%, var(--bg) 55%);
    color: var(--text);
    line-height: 1.4;
  }}
  .wrap {{ max-width: 1480px; margin: 0 auto; padding: 24px 20px 64px; }}
  header {{
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: flex-end; gap: 16px;
    border-bottom: 1px solid var(--border); padding-bottom: 18px; margin-bottom: 20px;
  }}
  h1 {{ margin: 0 0 6px; font-size: 26px; letter-spacing: -0.02em; }}
  .sub {{ margin: 0; color: var(--muted); font-size: 14px; }}
  .controls {{ display: flex; gap: 10px; align-items: center; flex-wrap: wrap; }}
  #search {{
    background: var(--card); border: 1px solid var(--border); color: var(--text);
    padding: 8px 12px; border-radius: 8px; width: 280px; font-size: 14px; outline: none;
  }}
  #search:focus {{ border-color: var(--teal); }}
  .btn {{
    background: var(--card2); border: 1px solid var(--border); color: var(--text);
    padding: 8px 12px; border-radius: 8px; cursor: pointer; font-size: 13px;
  }}
  .btn:hover {{ border-color: var(--teal); }}

  .summary-strip {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 12px;
    margin-bottom: 24px;
  }}
  .stat-box {{
    background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px;
  }}
  .stat-box .k {{ font-size: 11px; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); }}
  .stat-box .v {{ font-size: 15px; font-weight: 600; margin-top: 4px; }}
  .stat-box .d {{ font-size: 12px; color: var(--muted); margin-top: 2px; }}

  .experts-grid {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(620px, 1fr)); gap: 18px;
    margin-bottom: 30px;
  }}
  @media (max-width: 680px) {{ .experts-grid {{ grid-template-columns: 1fr; }} }}
  .expert-card {{
    background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 18px;
    box-shadow: 0 8px 24px rgba(0,0,0,0.28);
  }}
  .exp-head {{ display: flex; justify-content: space-between; align-items: flex-start; gap: 12px; flex-wrap: wrap; }}
  .exp-kicker {{ font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 11px; color: var(--teal); }}
  .expert-card h2 {{ margin: 2px 0 4px; font-size: 20px; }}
  .exp-desc {{ margin: 0; font-size: 13px; color: var(--muted); }}
  .exp-pills {{ display: flex; flex-direction: column; align-items: flex-end; gap: 6px; }}
  .pill {{
    font-size: 12px; padding: 3px 9px; border-radius: 999px; background: var(--card2); border: 1px solid var(--border);
    white-space: nowrap;
  }}
  .pill-dt {{ border-color: rgba(45,212,191,0.45); color: #ccfbf1; }}
  .pill-wh {{ border-color: rgba(245,185,66,0.55); color: #fef3c7; }}
  .st-live {{ border-color: rgba(74,222,128,0.65); background: rgba(20,83,45,0.45); color: #bbf7d0; font-weight: 600; }}
  .st-queued {{ border-color: rgba(96,165,250,0.65); background: rgba(30,58,138,0.45); color: #dbeafe; font-weight: 600; }}
  .st-next {{ border-color: rgba(148,163,184,0.35); color: var(--muted); }}
  .pill-cnt {{ color: var(--muted); }}

  .decks-row {{
    display: flex; align-items: center; gap: 12px; margin: 14px 0 12px; padding: 8px 10px;
    background: rgba(0,0,0,0.2); border-radius: 10px; flex-wrap: wrap;
  }}
  .row-label {{
    font-size: 11px; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); font-weight: 600;
  }}
  .decks-list {{ display: flex; gap: 10px; flex-wrap: wrap; }}
  .deck-chip {{
    display: flex; align-items: center; gap: 6px; background: var(--card2); border: 1px solid var(--border);
    border-radius: 8px; padding: 4px 8px 4px 4px;
  }}
  .dsprite {{
    width: 71px; height: 95px;
    background-image: url("data:image/png;base64,{enhancers_b64}");
    background-repeat: no-repeat; image-rendering: pixelated;
    transform: scale(0.38); transform-origin: top left;
    margin-right: -44px; margin-bottom: -59px;
    border-radius: 6px;
  }}
  .dinfo {{ display: flex; flex-direction: column; line-height: 1.15; }}
  .dname {{ font-size: 12px; font-weight: 600; }}
  .dmult {{ font-size: 11px; color: var(--gold); font-weight: 700; }}

  .joker-block {{ margin-top: 10px; }}
  .jgrid {{
    display: grid; grid-template-columns: repeat(auto-fill, minmax(92px, 1fr)); gap: 10px; margin-top: 10px;
  }}
  .jgrid.compact {{ grid-template-columns: repeat(auto-fill, minmax(84px, 1fr)); gap: 8px; }}

  .jcard {{
    position: relative; background: #101d21; border: 1px solid var(--border); border-radius: 10px;
    padding: 8px 6px 6px; display: flex; flex-direction: column; align-items: center;
    cursor: pointer; transition: transform 0.12s ease, border-color 0.12s ease, box-shadow 0.12s ease;
  }}
  .jcard:hover {{ transform: translateY(-2px); border-color: var(--teal); z-index: 2; }}
  .jcard.rarity-common {{ border-bottom: 3px solid var(--blue); }}
  .jcard.rarity-uncommon {{ border-bottom: 3px solid var(--green); }}
  .jcard.rarity-rare {{ border-bottom: 3px solid var(--red); }}
  .jcard.rarity-legendary {{ border-bottom: 3px solid var(--purple); }}
  .jcard.dim {{ opacity: 0.16; filter: grayscale(0.8); }}
  .jcard.hl {{
    border-color: var(--gold) !important;
    box-shadow: 0 0 0 2px var(--gold), 0 0 18px rgba(245,185,66,0.45);
    transform: translateY(-2px) scale(1.03);
    z-index: 3;
  }}

  .sprite-wrap {{
    width: 71px; height: 95px; display: flex; align-items: center; justify-content: center;
    overflow: hidden;
  }}
  .jsprite {{
    width: 71px; height: 95px; flex: 0 0 71px;
    background-image: url("data:image/png;base64,{jokers_b64}");
    background-repeat: no-repeat; image-rendering: pixelated;
  }}
  .jsprite.wee {{ transform: scale(0.72); }}
  .jname {{
    margin-top: 5px; font-size: 11px; text-align: center; font-weight: 600;
    color: var(--text); line-height: 1.2; word-break: break-word;
  }}
  .badge {{
    position: absolute; top: 4px; right: 4px; font-size: 9px; font-weight: 800;
    padding: 2px 5px; border-radius: 5px; letter-spacing: 0.03em; z-index: 2;
  }}
  .rank-pill {{
    position: absolute; top: 4px; left: 4px; font-size: 9px; font-weight: 800;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    padding: 2px 4px; border-radius: 5px; z-index: 2;
    background: rgba(15,23,26,0.88); border: 1px solid rgba(255,255,255,0.14);
  }}
  .rk-hi {{ color: #fb923c; border-color: rgba(251,146,60,0.5); }}
  .rk-mid {{ color: #cbd5e1; }}
  .rk-lo {{ color: #38bdf8; border-color: rgba(56,189,248,0.5); }}
  .b-tgt {{ background: var(--gold); color: #1b1404; }}
  .b-boost {{ background: var(--teal); color: #042420; }}
  .b-ban {{ background: #dc2626; color: #fff; }}
  .b-keep {{ background: #334155; color: #e2e8f0; }}
  .b-neut {{ background: #1e293b; color: #94a3b8; }}

  .mini-tags {{ display: flex; flex-wrap: wrap; gap: 3px; justify-content: center; margin-top: 4px; }}
  .mini-tag {{
    font-size: 9px; padding: 1px 4px; border-radius: 4px; background: rgba(45,212,191,0.16);
    color: #99f6e4; border: 1px solid rgba(45,212,191,0.35);
  }}

  .panel {{
    background: var(--card); border: 1px solid var(--border); border-radius: 14px;
    padding: 18px; margin-bottom: 20px;
  }}
  .panel h2 {{ margin: 0 0 4px; font-size: 19px; }}
  .panel .pdesc {{ margin: 0 0 12px; font-size: 13px; color: var(--muted); }}
  .keep-group {{ margin-top: 16px; }}
  .keep-group h3 {{ margin: 0 0 6px; font-size: 14px; color: #cbd5e1; }}
  .keep-group h3 span {{ color: var(--muted); font-weight: 400; }}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <div>
      <h1>AnteZero Specialists v3 — 2-Stage Curriculum, Auto-Batch &amp; ShopTilt</h1>
      <p class="sub">{len(be.EXPERTS)} audited Gold-stake niches (d384×8L) · 0 Rares banned · updated 2026-12-22 · top-left <strong>#rank</strong> = 129c @ u20k <strong>final Ante-8 winning lineup</strong> rank (<span style="color:#fb923c">#1–30 top carries</span> · <span style="color:#38bdf8">#91–150 underused</span>) · hover for stats</p>
    </div>
    <div class="controls">
      <input id="search" type="search" placeholder="Search joker (e.g. wee, baron, photo, rare)..." autocomplete="off">
      <button class="btn" id="clearBtn">Clear</button>
    </div>
  </header>

  <div class="summary-strip">
    <div class="stat-box">
      <div class="k">Live Benchmarks (8,010 Gold Greedy)</div>
      <div class="v" style="color:var(--green)">129l: 59.33% · 136i: 51.87% @ u23k</div>
      <div class="d">129l (+6.47 pp over 129c) · 136i (+8.94 pp over 136g, 82.7% 4oaK on 100% vanilla shops) · 136j queued</div>
    </div>
    <div class="stat-box">
      <div class="k">Stage 1: Discovery (u0→u10k, 1024×64)</div>
      <div class="v" style="color:var(--teal)">ShopTilt 100%→0% · SNR Auto-Batch 4k→8k</div>
      <div class="d">2.0×/4.0× Rare boosts (15% per.) · target_frac 60%→0% (u5k) · win-kept β 0.40→0.10 · other×0.25→0.80</div>
    </div>
    <div class="stat-box">
      <div class="k">Stage 2: Vanilla Polish (u10k→u15k, 2048×64)</div>
      <div class="v" style="color:var(--gold)">100% Vanilla Shops &amp; Uniform 15 Decks</div>
      <div class="d">mb=16,384 (auto→32k if sig&lt;20%) · lr=1.2e-5 + one-way KL brake · 1/1/1 aux heads · ent_target=1.15</div>
    </div>
    <div class="stat-box">
      <div class="k">Key Discoveries Applied</div>
      <div class="v" style="color:var(--blue)">B_crit ≈ 1,600·(1−WR)⁻³·³ · BestGames +20%</div>
      <div class="d">SNR batch doubling clears the ~53% mb=4k noise wall · Ante-9 BestGames fix · every-100u checkpoint soup</div>
    </div>
  </div>

  <div class="experts-grid">
    {"".join(expert_cards_html)}
  </div>

  <section class="panel" id="panel-bans">
    <h2>Soft-Banned Pairslop / Anti-Discard / Fat-Deck Carries ({len(be.DEFAULT_SHORTCUT_BANS)} Common/Uncommon · 0 Rares)</h2>
    <p class="pdesc">0.2× within-rarity weight, 85% perishable, 0% eternal on tilted games (~95.5% fewer Ante-8-usable copies). Auto-exempted in any niche that boosts them (Hologram/Vampire in <code>deck_growth</code>, Blackboard in <code>suit_flush</code>, Flash in <code>econ_scaling</code>). Constellation, early flat-mult bridges, and underused scalers stay unbanned.</p>
    <div class="jgrid">{ban_cards}</div>
  </section>

  <section class="panel" id="panel-rares">
    <h2>All 20 Rare Jokers — Never Banned</h2>
    <p class="pdesc">Rare pool RNG stays intact across every specialist. Tags show which v2 niches boost each Rare (2.0× within Rare pool, 15% perishable).</p>
    <div class="jgrid">{rare_cards}</div>
  </section>

  <section class="panel" id="panel-keep">
    <h2>Universal Keep List (44 Common/Uncommon · Explicitly Never Banned)</h2>
    <p class="pdesc">Retrigger glue, deck-fixing, hand-size/discard tech, boss counters, economy/consumables, and self-expiring early-ante food bridges remain available in every specialist.</p>
    {"".join(keep_sections)}
  </section>
</div>

<script>
  const search = document.getElementById('search');
  const clearBtn = document.getElementById('clearBtn');
  const cards = Array.from(document.querySelectorAll('.jcard'));
  let pinnedKey = null;

  function applyFilter() {{
    const q = search.value.trim().toLowerCase();
    for (const c of cards) {{
      const matchQ = !q || c.dataset.search.includes(q);
      const matchPin = !pinnedKey || c.dataset.key === pinnedKey;
      c.classList.toggle('dim', !(matchQ && matchPin));
      c.classList.toggle('hl', Boolean((q && matchQ) || (pinnedKey && c.dataset.key === pinnedKey)));
    }}
  }}

  search.addEventListener('input', () => {{ pinnedKey = null; applyFilter(); }});
  clearBtn.addEventListener('click', () => {{ search.value = ''; pinnedKey = null; applyFilter(); }});
  for (const c of cards) {{
    c.addEventListener('click', () => {{
      pinnedKey = (pinnedKey === c.dataset.key) ? null : c.dataset.key;
      applyFilter();
    }});
  }}
</script>
</body>
</html>
"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--out",
        type=Path,
        default=WORKSPACE_ROOT / "experts_v2.html",
        help="Output HTML path",
    )
    args = ap.parse_args()
    args.out.write_text(build_html(), encoding="utf-8")
    print(f"wrote {args.out} ({args.out.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
