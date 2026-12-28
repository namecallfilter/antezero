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

  On `141c`/`141d` (`anneal_end=2000`, `tgt_start_pool=""`), `141d` beat `141c` on Blue/Green/Ghost through `u=2,500` (`+2.15pp`) and on Blue/Ghost at `u=3,000`, but `141d` Plasma hit `0/500` at `u=2,000` and collapsed to Ante 1 (`1.47`) with zero Gold start-pool signal. Restarted both as `141e`/`141f` with `anneal_end=3000`, `tgt_start_pool=pools/doc_human_gold_v1` (`0.2`), and `deck_grad_cos=1` on both arms.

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
- **Result:** All 3 arms running (`eval_every=1000`, `8,010g` all 15 decks). *(Earlier `142c` [24 separate xattn blocks, `5.9k sps`] and `142d` [`xattn_13` fell through to `else:` special draw-pile branch, `8.4k sps`] were killed and replaced by `142e`.)*
