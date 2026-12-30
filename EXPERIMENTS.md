# Experiments (`deck-rank-tokens`)

Compact log of experiments on this branch. Format: **What**, **Why**, **Result**.

---

## 1. Deck Rank Tokens (`139` vs `140`) — Done

- **What:** `deck_mode=default` (`139`) vs `deck_mode=self_13` (`140`) on 4 decks (`b_blue`, `b_erratic`, `b_abandoned`, `b_checkered`), White->Gold anneal (`u=0..2,000`), run to `u=9,500`.
- **Why:** Expose per-rank deck composition as 13 self-attention tokens so the policy can read draw odds and deck-fixing state directly instead of inferring them from summary scalars.
- **Result:** `self_13` won by **+5.55pp** at `u=9,500` (2,000g Gold Stake eval):

  | Run | Total | `b_blue` | `b_erratic` | `b_abandoned` | `b_checkered` |
  |---|---:|---:|---:|---:|---:|
  | `139` (`default`) | `35.25%` | `40.6%` | `23.6%` | `31.0%` | `45.8%` |
  | `140` (`self_13`) | **`40.80%`** | **`51.4%`** | **`30.4%`** | **`33.8%`** | **`47.6%`** |

  Behaviourally, `140` isolated Flushes to Checkered (`71%` of wins) and dropped Flush wins on Blue/Erratic/Abandoned from `20–43%` down to `0–2%`, shifting them to Pair / Two Pair and `4–7%` 4oaK+. Kept as default for subsequent runs.

---

## 2. Live Rule Tokens + Dedicated Deck Token (`141e` vs `141f`, prev `141c` vs `141d`) — In Progress

- **What:** `rule_tokens=0` (`141e`, control) vs `rule_tokens=1` (`141f`, treatment) on 4 rule-distinct decks (`b_plasma`, `b_green`, `b_ghost`, `b_blue`). Both use `deck_mode=self_13`, `boss_mode=default`, `deck_grad_cos=1`, `big_hands.yaml` shaping, `anneal_end=3000`, and `tgt_start_pool=pools/doc_human_gold_v1` (`tgt_start_frac=0.2`).
  - `rule_tokens=1` adds 7 always-on numeric rule tokens (`round_budget`, `slots`, `interest_econ`, `round_end_money`, `shop_pricing`, `shop_rates`, `blind_scaling`), up to 6 active-only rule tokens (`plasma_scoring`, `omen_globe`, `planet_vouchers`, `illusion`, `boss_reroll`, `stake_stickers`), 1 dedicated `rolemat` + learned deck token, and 1 shared skip/tag/Anaglyph token (10–11 tokens on Gold Stake).
- **Why:** Put deck rules and voucher effects into one live-rule representation (effects first, e.g. hands/discards, slots, Plasma scoring, 2x blind scaling) instead of scattering them across flat scalars and overloaded blind tokens.
- **Result (`141c` vs `141d` stopped at `u=4,733` / `u=3,202`; restarted as `141e` / `141f`):**

  | Update | Run | Total | Avg Ante | `b_blue` | `b_green` | `b_ghost` | `b_plasma` |
  |---:|---|---:|---:|---:|---:|---:|---:|
  | `1,500` | `141c` (`rule_tokens=0`) | `2.55%` | `4.40` | `4.2%` | `1.6%` | `3.6%` | `0.8%` |
  | `1,500` | `141d` (`rule_tokens=1`) | **`4.65%`** | `4.63` | **`9.8%`** | **`3.6%`** | **`4.8%`** | `0.4%` |
  | `2,000` | `141c` (`rule_tokens=0`) | `5.00%` | `3.31` | `9.4%` | `4.6%` | `5.8%` | `0.2%` (`2.56`) |
  | `2,000` | `141d` (`rule_tokens=1`) | **`8.20%`** | `3.90` | **`16.4%`** | **`5.6%`** | **`10.8%`** | `0.0%` (`2.88`) |
  | `2,500` | `141c` (`rule_tokens=0`) | `9.80%` | `3.67` | `19.4%` | `7.4%` | `12.0%` | `0.4%` (`2.13`) |
  | `2,500` | `141d` (`rule_tokens=1`) | **`11.95%`** | `4.05` | **`21.2%`** | **`12.0%`** | **`14.6%`** | `0.0%` (`1.76`) |
  | `3,000` | `141c` (`rule_tokens=0`) | `15.25%` | `4.57` | `23.4%` | `15.8%` | `15.6%` | `6.2%` (`3.72`) |
  | `3,000` | `141d` (`rule_tokens=1`) | `14.20%` | `4.15` | **`26.0%`** | `14.0%` | **`16.8%`** | `0.0%` (`1.47`) |
  | `4,500` | `141c` (`rule_tokens=0`) | `24.60%` | `5.45` | `34.2%` | `22.4%` | `27.2%` | `14.6%` (`4.88`) |

  On `141c`/`141d` (`anneal_end=2000`, `tgt_start_pool=""`), `141d` beat `141c` on Blue/Green/Ghost through `u=2,500` (`+2.15pp`) and on Blue/Ghost at `u=3,000`, but `141d` Plasma hit `0/500` at `u=2,000` and collapsed to Ante 1 (`1.47`) with zero Gold start-pool signal. Restarted both as `141e`/`141f` with `anneal_end=3000`, `tgt_start_pool=pools/doc_human_gold_v1` (`0.2`), and `deck_grad_cos=1` on both arms:

  | Update | `141e` (`rule_tokens=0`) | `141f` (`rule_tokens=1`) | Delta (`141f - 141e`) |
  |---:|---:|---:|---:|
  | `5,000` | `29.90%` | **`32.50%`** | `+2.60pp` |
  | `6,000` | `36.85%` | **`38.65%`** | `+1.80pp` |
  | `7,000` | `39.60%` | **`40.60%`** | `+1.00pp` |
  | `8,000` | **`42.00%`** | `41.70%` | `-0.30pp` |
  | `8,500` | **`45.95%`** | `44.95%` | `-1.00pp` |
  | `9,000` | `44.55%` | **`45.70%`** | `+1.15pp` |
  | `9,500` | **`46.50%`** | `45.00%` | `-1.50pp` |
  | `10,000` | `45.75%` (`57.8 / 44.8 / 49.6 / 30.8`) | **`46.75%`** (`57.6 / 46.8 / 52.6 / 30.0`) | `+1.00pp` |

  Across `u=8,500–10,000` (`45.69%` vs `45.60%` mean; 2,000g eval diff SE `~1.6pp`), `141e` and `141f` are **within noise** on 4 decks. Keeping `rule_tokens` / `rule_mode` anyway so the 15-deck generalist has explicit live-rule/deck differentiation (and for later distillation from deck specialists).

---

## 3. General Big-Hand Shaping (`big_hands.yaml`) — In Progress

- **What:** `WinHandTarget::BigHand` (all 4/5-card hands except Two Pair) + `DeckTarget::BigHand` (`max` of normalized Flush, 4oaK-dig, and Straight deck metrics), annealed to pure Gold Stake win rate (`reward_deck_beta: 0.4 -> 0.0`, `win_other_scale: 0.25 -> 1.0`) over `u=2,000..5,000`, with no joker bans.
- **Why:** Generalize the Flush/4oaK/Straights specialist shaping into a single non-restrictive prior that encourages early deck-fixing and 4/5-card hands without locking out Pair/Two Pair late.
- **Result:** Produced an ante dip at `u=2,000` (hardest on `b_plasma`: `0.2%`, ante `2.56`), similar to `136m`, followed by a rebound once the `u=2k..5k` anneal started (`141c` at `u=3,000`: `15.25%` total, `b_plasma` up to `6.2%`). Final effect on hand distribution and peak win rate TBD at `u=10,000`.

---

## 4. Per-Deck Gradient Cosine Logging (`deck_grad_cos=1`) — Active on `141e` / `141f`

- **What:** Rotating pairwise deck policy-gradient cosine (`deck_cos/<d1>_vs_<d2>`) + within-deck split-half SNR (`deck_cos/same_<deck>`) logged every 10 updates (~0.7% wall-clock overhead).
- **Why:** Distinguish cross-deck gradient conflict (where PCGrad or per-deck heads would help) from low within-deck signal-to-noise.
- **Result:**
  - Retrospective `u=9,500` probe on `139` vs `140`: on `139`, Checkered conflicted with all other decks (`-0.10` to `-0.37`); on `140`, within-deck SNR improved and Blue conflicted with the other three (`-0.35` to `-0.56`).
  - Live on `141c` (`u=2,000–2,590`): cross-deck cosines vs. Plasma were near zero / slightly positive (`-0.03` to `+0.19`), while `same_plasma` SNR was `0.133` vs `0.415–0.503` on the other three decks — showing Plasma's `u=2,000` stall was win-signal starvation rather than gradient conflict.

---

## 5. 15-Deck Compact Boss + Fast Unified XAttn A/B (`142a` / `142b` / `142e`) — In Progress

- **What:** 3-arm 15-deck Gold Stake A/B (matching `129c` baseline: `all_stakes=1`, `stakes=1`, `stake_only=8`, `anneal_end=2000`, `start_pool=pools/human_wrg_v1`, `tgt_start_pool=pools/doc_human_gold_v1`, `deck_grad_cos=1`, no `big_hands.yaml`):
  - **`142a`** (baseline, Vast `68560268`): `deck_mode=self_13 rule_mode=self boss_mode=default` (`18.96M` params)
  - **`142b`** (+ compact bosses, Vast `68560272`): `deck_mode=self_13 rule_mode=self boss_mode=compact_self` (`18.96M` params; rolemat-style 3-slot `[current, seen, unseen]` boss pooling: `2` active tokens in Ante 1, `3` in Antes 2–8+)
  - **`142e`** (fast unified cross-attention, local RTX 5070 Ti): `deck_mode=xattn_13 deck_rank_fast=1 rule_mode=xattn boss_mode=compact_xattn ctx_xattn=1 ctx_xattn_layers=0,2,4,6` (`20.30M` params; Rust pre-aggregated `13×24` draw-pile rank obs + ONE shared boolean-masked cross-attn bank, 0 draw-pile cards in main sequence; compiled `fwd+bwd` `78.9 ms` vs `149.0 ms` for `self` and `58.1 ms` for `129c`)
- **Why:** Test compact 3-token boss cycle awareness without a 28-token slowdown, and test whether Rust `deck_rank_obs` + unified cross-attention preserves win rate while recovering near-`129c` SPS.
- **Result:** (`eval_every=1000`, `8,010g` all 15 decks):
  - `u=2,000`: `129c` `12.66%` | `142a` `14.42%` | `142b` `15.02%` | `142e` **`15.26%`**
  - `u=3,000`: `129c` `19.98%` | `142a` `22.91%` | `142b` `20.07%` | `142e` **`23.68%`**
  - `u=4,000`: `129c` `24.73%` | `142a` **`30.29%`** | `142b` `24.87%` | `142e` `27.94%`
  - `u=5,000`: `129c` `26.98%` | `142a` **`35.13%`** (`+8.15pp` vs `129c`) | `142b` `29.48%` *(stopped, `68560272` destroyed)* | `142e` `32.67%` *(minibatch bumped `4096 -> 8192` at `u=4,500` to match `142a`'s `u=4,281` doubling)*.
  - **Key finding (`142e` vs `142a` at `u=5,000`):** `142e` trailed by **`-4.82pp` on the 4 composition decks** (`b_abandoned -8.6`, `b_checkered -4.5`, `b_erratic -4.5`, `b_painted -1.7`) vs only `-1.60pp` on the other 11 decks — because `xattn_13` (`mix=False`) has no cross-rank self-attention across the 13 draw-pile ranks. Switching to the **hybrid (`deck_mode=self_13 deck_rank_fast=1` + `rule_mode=xattn boss_mode=compact_xattn ctx_xattn=1`)** restores full 8-layer bidirectional rank self-attention while keeping `~9.5–10.2k sps` (only ~10–15% slower than `142e`). *(Earlier `142c` and `142d` were killed and replaced by `142e`.)*

---

## 6. Pilot Specialist Fleet Plan (Agent Handoff)

- **What:** Train a parallel fleet of single-deck Gold Stake specialists (`143a..143g`) on Vast.ai once `142b` vs `142e` locks in the base architecture, paired with the `15k–20k` 15-deck generalist (`142b` or `142e`) for the remaining standard decks.
- **Why:**
  - Pooled `deck_cos` across `700+` probes (`141e/f` + `142a/b`) shows cross-deck gradients are near-orthogonal (`between = +0.024..+0.039`) while within-deck gradients are strongly aligned (`same = +0.43`). Multi-deck training dilutes each deck's gradient rather than cancelling it (so PCGrad is low-ROI; dedicated deck specialists or upsampling are the right lever).
  - Strategy-switching decks (`b_checkered`, `b_plasma`, `b_painted`, `b_abandoned`, `b_erratic`) get pulled into the 15-deck Pair/Two-Pair basin when trained jointly, so they should train **from scratch** (not late fine-tuned out of a `15k` Pair checkpoint).
  - Running all 7 specialists in parallel on `$0.20–$0.26/hr` Vast boxes completes in ~16–20 hours wall-clock (`~$25–$35` total for `10k–12k` updates each).

### Pre-Launch Gate (Check Before Launching Fleet)
1. **Pick winning architecture from `142b` vs `142e` (`u=5k–10k`):**
   - If `142e` (`deck_mode=xattn_13 deck_rank_fast=1 rule_mode=xattn boss_mode=compact_xattn ctx_xattn=1 ctx_xattn_layers=0,2,4,6`, `~11k sps`, `8.2 GB` VRAM) matches `142b` (`self_13 + rule_mode=self + boss_mode=compact_self`, `~8.5k sps`), use `142e`'s flags for the entire fleet.
   - Otherwise use `142b`'s flags + `deck_rank_fast=1`.
2. **Check `141f` final `u=10,000` vs `141e` (`45.75%`)** to confirm `rule_tokens` holds or beats control.
3. **Keep `142a` to `u=10k`**, and let `142b` / `142e` run to `u=15k–20k` (generalist base for the 8 standard decks + warm-start for `b_black`).

### Pilot Specialist Roster & Doc-Informed Shaping Objectives

All 15 decks sorted by pooled gradient cosine (`vs_rest`, lowest to highest) across `142a` + `142b` + `142e` (`746` `vs_rest` / `732` `same` probes, `~50` per deck).

| Deck | Arm | `vs_rest` | `same` | Shaping (`β` / `other`, `2k→5k`) | `anneal_end` | Doc Starts | Notes |
|---|---|---:|---:|---|---:|---:|---|
| `b_nebula` | **`143c`** | `-0.027` | `+0.562` | Pure Gold (`xattn_13`) | `2k` | `183` | **Live** (`68686376`): `u5k 26.2%` (`+1.9pp` vs `142e`) |
| `b_green` | *Gen* | `+0.001` | `+0.619` | — | — | — | No-interest econ (watch for specialist) |
| `b_black` | **`143a`** | `+0.055` | `+0.566` | Pure Gold (`xattn_13`) | `5k` | `507` | **Live** (`68686371`): `u6k 10.4%` (`+136` White starts) |
| `b_magic` | *Gen* | `+0.070` | `+0.560` | — | — | — | 2× Fool + Crystal Ball |
| `b_painted` | **`143e`** | `+0.071` | `+0.505` | `big_hand` (`self_13`, `0.4→0.1` / `0.25→0.80`) | `2k` | `450` | **Live** (`68686380`): `u4k 28.9%` (`+4.4pp` vs `142a`) |
| `b_erratic` | **`143g`** | `+0.073` | `+0.576` | `big_hand` (`self_13`, `0.4→0.1` / `0.25→0.80`) | `2k` | `508` | **Live** (`68686387`): `u3k 11.3%` (rebounding post-2k dip) |
| `b_red` | *Gen* | `+0.081` | `+0.570` | — | — | — | Standard `+1` discard |
| `b_plasma` | **`143b`** | `+0.084` | `+0.560` | Pure Gold (`xattn_13`) | `3k` | `130` | **Live** (`68688213`): `u5k 19.9%` (`a5.64`; pure `+Chips` so far) |
| `b_ghost` | *Gen* | `+0.084` | `+0.568` | — | — | — | Hex + shop Spectrals |
| `b_yellow` | *`143h`* | `+0.091` | `+0.545` | Pure Gold *(opt)* | `2k` | `350+` | `+$10` start; Doc 7/10 Pair (low prio) |
| `b_zodiac` | *Gen* | `+0.119` | `+0.571` | — | — | — | Overstock + Tarot/Planet Merchant |
| `b_anaglyph` | *Gen* | `+0.123` | `+0.624` | — | — | — | Double Tags |
| `b_blue` | *Gen* | `+0.123` | `+0.472` | — | — | — | Standard `+1` hand |
| `b_abandoned` | **`143f`** | `+0.136` | `+0.547` | `big_hand` (`self_13`, `0.4→0.1` / `0.25→0.85`) | `2k` | `258` | **Live** (`68686382`): `u4k 26.8%` (`+2.3pp` vs `142e`) |
| `b_checkered` | **`143d`** | `+0.175` | `+0.515` | `flush_count`+`flush` (`xattn_13`, `0.4→0.1` / `0.25→0.80`) | `2k` | `228` | **Live** (`68671971`): **`u7k 66.9%`** (`a7.60`, `+10.7pp` vs `136i`) |

- **Shared specialist flags:** `142e` arch (`deck_mode=xattn_13 deck_rank_fast=1 rule_mode=xattn boss_mode=compact_xattn ctx_xattn=1 ctx_xattn_layers=0,2,4,6`, `db363de`), 0 joker bans, `eval_every=1000 eval_games=2000`, `start_frac=0.0 start_frac_end=0.0 start_frac_anneal_updates=20000` (`143a` uses `start_frac=0.2 start_filter="deck_name=b_black"`), `tgt_start_pool=pools/doc_human_gold_v1 tgt_start_frac=0.2 tgt_start_filter="deck_name=<deck>"`, cosine shaping anneal `u=2k→5k`, and `win_bins=93 win_min=-0.43 win_max=1.43` on shaped arms (`deck_phi_good=4.0` for `flush_count`, `1.0` for `big_hand`).
- ***Gen*** decks are served by the `15k–20k` 15-deck generalist (`142e`). Note `b_green` (`+0.001` `vs_rest`, `+0.619` `same`) is a good candidate if we add an 8th specialist later.

### Operational Handoff Notes for a Fresh Agent
- **Repo / branch:** `worktrees/untested/antezero-deckrew` on branch `deck-rank-tokens` (`origin/deck-rank-tokens`).
- **Start pools (required on all arms):** `tgt_start_pool=pools/doc_human_gold_v1 tgt_start_frac=0.2 tgt_start_filter="deck_name=<deck>"` (anneals `0.2 -> 0` over `20,000` updates via `start_frac_end=0.0 start_frac_anneal_updates=20000`). **Important:** `pools/human_wrg_v1` only has points for starter decks (`b_black`, `b_yellow`, etc.) and **0 points** for `b_plasma`, `b_nebula`, `b_checkered`, `b_painted`, `b_abandoned`, `b_erratic` — so for `143b`–`143g`, keep `start_filter=""` (or `start_frac=0.0` during White warmup) and always set `tgt_start_filter="deck_name=<deck>"` explicitly so target Gold starts don't leak other decks. Do **not** leave `tgt_start_pool=""` (caused Plasma starvation on `141d`).
- **Shaping floor note:** Default `agent/configs/experts/big_hands.yaml` anneals `reward_deck_beta_end=0.0` and `win_other_scale_end=1.0`, which lets PPO drift back to Pair (`win_hand_rate: 83% -> 11.6%`). For `143e`–`143g`, override `reward_deck_beta_end=0.1 win_other_scale_end=0.8` on the CLI.
- **Single-deck targeting:** Set `all_stakes=1 stakes="" combo_weights='{"<deck>": [1,0,0,0,0,0,0,0]}' tgt_combo_weights='{"<deck>": [0,0,0,0,0,0,0,1]}'` and `eval_every=1000 eval_games=2000` (unselected seeds, never cherry-pick).
- **Vast.ai deployment:**
  - Use `kspra-3080`'s Vast CLI (`/home/ksprague/.local/share/vastai-venv/bin/vastai`).
  - Filter: `gpu_name in [RTX_5070_Ti,RTX_5080,RTX_4080S]`, `cpu_cores_effective>=16`, high-IPC Ryzen 7/9 CPU (`>= 3.5 GHz`), `>= 30 GB` RAM, `reliability>=0.98`, `disk=60`, image `pytorch/pytorch:2.9.1-cuda12.8-cudnn9-devel`.
  - Deploy the cached Ubuntu 22.04 (`manylinux_2_34`) `abi3-py310` `antezero_sim` wheel at `kspra-3080:~/claude_playground/claude-01/vast_runs/antezero_sim-cp310-abi3-manylinux_2_34.whl` (avoids `GLIBC_2.38` mismatch on the `pytorch:2.9.1` container; includes `deck_rank_obs`, `rule_obs`, `boss_obs`), `agent/src`, `agent/configs`, `agent/data`, `agent/pools`, and **`sim/data/`** (required by `rolemat`).
  - Register every new run in `kspra-3080:~/claude_playground/claude-01/vast_runs/instances.tsv` so `vast_runs/bin/sync.sh` auto-uploads offline W&B logs, pulls checkpoints, and destroys instances on `EXIT=0`.
  - Run naming (`AGENTS.md`): plain number + letter suffix (`143a`..`143g`), no descriptive suffixes.

---

## 7. `d512` 15-Deck Generalist (`144`, Colab A100/H100) + Voting Distillation Plan — Ready to Launch

- **What:** Train a `d_model=512, layers=8, heads=16` (`34.89M` params) 15-deck Gold Stake generalist from scratch via `notebooks/generalist_d512_colab.ipynb` on Google Colab A100/H100:
  - **Hybrid architecture (`db363de`):** `deck_mode=self_13 deck_rank_fast=1` (full 8-layer bidirectional self-attention over Rust's 13×24 draw-pile rank tokens) + `rule_mode=xattn boss_mode=compact_xattn ctx_xattn=1` (`0,2,4,6`), `ent_enc=rolemat` (`embed_from=""`, `emb_fix=1`).
  - **Gentle win-kept deck-fixing:** `deck_target=big_hand deck_phi_good=1.0 win_hand_target=none` (no Pair penalty), `reward_deck_beta: 0.2 -> 0.0` cosine over `u=2k..10k` (`win_bins=93 win_min=-0.43 win_max=1.43`), landing at pure Gold `0/1` for Stage 2 (`u=10k..20k`).
  - **Start pools:** `start_pool=pools/human_wrg_v1 start_frac=0.2 -> 0.0` + `tgt_start_pool=pools/doc_human_gold_v1 tgt_start_frac=0.2 -> 0.0` over `20,000` updates.
- **Next stage (Voting → Distillation):** Run `144` (`d512` generalist) + the `143a`–`143g` specialists with voting as the ensemble teacher policy (identical observation & action space), then distill into a stronger unified generalist.

---

## 8. Proposed v2 Specialists (`0f09e14` — Lossless Triton `DeckRankEncoder` + `boss_mode=seen_tok`)

### Key Lessons from v1 (`143a`–`143g`) & Architecture Cleanup
1. **15-deck cross-transfer is strongly positive:** Pure 100% single-deck runs trailed 15-deck `142a` (`44.21%` at `u=10k`) on their *own* decks for hand-agnostic/econ decks (`b_black` `10.7%` vs `18.7%`, `b_plasma` `22.6%` vs `30.3%` stuck in pure `+Chips`, `b_nebula` `29.4%` vs `37.3%`, `b_erratic` `17.1%` vs `42.9%`). Only strategy-switching shaped specialists beat `142a` at matched updates (`143d` `b_checkered` **`68.85%`** at `u=8k` vs `142a` `45.51%` at `u=10k`; `143e` `b_painted` `+3.1pp` at `u=5k`).
2. **Codebase pruned & accelerated (`0f09e14`):** Removed `xattn_13`, `FastDeckRankEncoder` (which dropped shared `center`/`suit`/`edition`/`seal` embeddings and card-level conjunctions), `CompactBossEncoder` (which caused rank-1 `self.boss.weight` gradient collapse at `cos=+0.9997` and `36×` LN scale blowup), and `ctx_xattn`. Replaced with:
   - **Lossless fused Triton `DeckRankEncoder`** (`deck_mode=self_13`, `0` graph breaks, `-755 MB` VRAM, **`9.1k sps`** on RTX 5080 vs `142a`'s `7.8k sps` — `+17%` real SPS with `0` information loss).
   - **`boss_mode=seen_tok`:** 1 self-attention token = `ZeroLinear(28, d)(seen_01) + zone` (`std ~ 0.02`, zero `boss.weight` interference, resets each boss cycle).
   - **GAE $\lambda$ gate (`142k` vs `142l`, live):** Both running `142a + boss_mode=seen_tok` on `0f09e14` (`142k`: `gae_lambda=0.95`, `142l`: `gae_lambda=0.80`); adopt whichever wins at `u=5k–10k`.

### Proposed v2 Specialist Roster (All 50/50 Multi-Deck Mix)

Every v2 specialist trains on **50% target deck + 50% all other 14 decks** (`combo_weights={"default":[1,...],"<target>":[14,...]}`) to preserve cross-deck economy/`xMult` resilience while dedicating half of every batch to the target deck.

| Priority | Target Deck | Init Source | Shaping (`u=2k→5k` or `2k→10k` cosine) | `win_bins` | Rationale |
|---:|---|---|---|---|---|
| **1** | **`b_checkered`** | **From scratch** | `flush_count` (`φ=4.0`), `win_hand=flush`, `β: 0.4→0.1`, `other: 0.25→0.80` (`2k→5k`) | `93` (`[-0.43, 1.43]`) | Biggest specialist gain (`+23.3pp` over `142a`); `self_13` fixes `143d`'s `xattn_13` weakness and 50/50 prevents late-stage `136k` catch-up |
| **2** | **`b_painted`** | **From scratch** | `big_hand` (`φ=1.0`), `win_hand=big_hand`, `β: 0.4→0.1`, `other: 0.25→0.80` (`2k→5k`) | `93` (`[-0.43, 1.43]`) | Beat `142a` at matched `u=5k` (`+3.1pp`); Doc 7/11 4oaK/FH |
| **3** | **`b_abandoned`** | **From scratch** *(or `init_from=142k` `u=10k`)* | `big_hand` (`φ=1.0`), `win_hand=big_hand`, `β: 0.4→0.1`, `other: 0.25→0.85` (`2k→5k`) | `93` (`[-0.43, 1.43]`) | Trimmed 40-card deck splits Straight/4oaK/Pair; `142a` `u=10k` hit `43.3%` so branching from `142k` is a viable fast-track |
| **4** | **`b_plasma`** | **`init_from=142k` (`u=10k`)** | Pure Gold `0/1` *(optional `aux_win_head=1` gentle `big_hand` `0.15→0`)* | `51` (`[-0.01, 1.01]`) | Avoids `143b`'s pure-`+Chips` trap by starting with `xMult`/econ already learned (`142a` `30.3%` vs `143b` `22.6%`) |
| **5** | **`b_black`** | **`init_from=142k` (`u=10k`)** | Pure Gold `0/1` | `51` (`[-0.01, 1.01]`) | `142a` `u=10k` (`18.7%`) is `+8.0pp` ahead of from-scratch `143a` (`10.7%`); 50/50 branch with moderate LR focuses on `-1` hand survival |
| **6** | **`b_nebula`** | **`init_from=142k` (`u=10k`)** | Pure Gold `0/1` | `51` (`[-0.01, 1.01]`) | Hand-agnostic (`-1` consumable slot); `142a` `u=10k` (`37.3%`) is `+7.9pp` ahead of `143c` (`29.4%`) |
| **7** | **`b_erratic`** | **`init_from=142k` (`u=10k`)** *(or scratch w/ gentle `β: 0.2→0`, `win_hand=none`)* | Pure Gold `0/1` *(or `aux_win_head=1` `big_hand` `0.2→0`)* | `51` (`[-0.01, 1.01]`) | `142a` `u=10k` (`42.9%`) crushed `143g` (`17.1%`); avoids `143g`'s aggressive `win_other_scale=0.25` collapse |
| **8** | **`b_green`** *(opt)* | **`init_from=142k` (`u=10k`)** | Pure Gold `0/1` | `51` (`[-0.01, 1.01]`) | No-interest economy; lowest `vs_rest` (`+0.001`) among non-specialist decks |

### Shared v2 Training Recipes
- **From-scratch arms (1–3):** `1024x64` Stage 1 (`u=0..10k`, `lr=6e-4→1.58e-5` `log_rational`, `anneal_end=2000`, `start_frac=0.2→0`, `tgt_start_frac=0.2→0` over `20k`) → `2048x64` Stage 2 (`u=10k..20k`, `minibatch_size=8192`, `lr=1.2e-5` `const`).
- **Generalist-branched arms (4–8):** `init_from=<142k_u10000.pt>` (fresh optimizer, step 0), `anneal=1 anneal_start=0 anneal_end=0` (keeps `v_aux.1` at Gold Stake `α=1.0`), moderate LR (`lr=1e-4→1.5e-5` with `200–300` update warmup so the critic adapts to the 50/50 distribution before large policy steps), `ent_coef=0.01`, `2048x64` (`minibatch_size=8192`), `stop_update=10000`.
- **Optional shaping on branched arms:** If enabling `big_hand` shaping on a branched `win_bins=51` checkpoint, use `aux_win_head=1 aux_win_coef=0.15 value_head_weights={aux_win:0.25}` so `v_aux.1` stays pure `P(win)` (`51` bins, zero head reset) and total `vf_coef` stays balanced.
