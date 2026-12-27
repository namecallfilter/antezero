# Handoff: 13 Per-Rank DeepSets Draw-Pile Tokens + Cross-Attention Ablation

## Goal & Motivation
In the current architecture (`agent/src/antezero_agent/models/policy.py`), the entire remaining draw pile (`fdeck`, shape `(B, 120, CARD_F)`) is compressed into **1 histogram token** (`deck_seal_tokens=False` adds raw special cards to full self-attention, which explodes `L` on Certificate/BP/BS; `deck_seal_tokens=True` squishes everything into 1 unsealed + up to 4 seal histogram tokens).

Two problems this creates — especially visible on our **Straights specialist (`136j`)** where live draw-pile outs are critical:
1. **Single-token bottleneck + no hand-to-draw-pile relational bias:** `PairwiseBias` (`rel_bias.py`) already has `rank_diff_1` (Straights incl. A–2), `rank_diff_2` (Shortcut incl. A–3), and `same_rank`, but they cannot fire between hand cards and the draw pile because there are no per-rank draw-pile tokens.
2. **Marginal histogram loses card conjunctions:** `deck_counts()` sums `rank×suit`, `enh`, `ed`, and `seal` independently, so `"1 Red-Seal Steel K + 1 Plain Glass K"` and `"1 Red-Seal Glass K + 1 Plain Steel K"` produce the exact same vector.

### Core Idea: Nonlinear Card-Embedding DeepSets Pooled into 13 Rank Tokens
Bind each draw-pile card's attributes **nonlinearly before pooling**, then `scatter_add_` by rank `r ∈ {2..14}` weighted by `1 / deck_len`:
- For each present card `c` in `fdeck` (`fdeck[..., 0] > 0`), compute:
  $$e(c) = \text{MLP}\big(\text{suit}(c),\; \text{enh}(c),\; \text{ed}(c),\; \text{seal}(c),\; \text{symlog}(\text{chips}(c)),\; \text{debuff}(c)\big) \in \mathbb{R}^d$$
  Because `MLP` is nonlinear (`Linear -> GELU -> Linear`), distinct `(suit, enh, ed, seal)` conjunctions map to distinct quasi-orthogonal directions in $\mathbb{R}^d$ (distinguishable even for `"1 Red-Seal Steel K♠ + 1 Lucky K♥ + 1 Purple-Seal Glass K♦"`).
- Pool by rank `r ∈ {0..12}` (mapping `rank 2..14 -> 0..12`, ignoring rank < 2 e.g. Stone cards or routing them to a separate scalar/deck token):
  $$p_r = \frac{1}{\max(\text{deck\_len}, 1)} \sum_{c \in \text{deck},\, \text{rank}(c) = r} e(c)$$
  - Weighting by `1 / deck_len` keeps norms strictly bounded even with 100 Red-Seal Steel Kings, while preserving exact single-draw probability!
  - Combine with `rank_emb[r + 2]` (shared with hand cards) + explicit linear projection of per-rank scalars `[symlog(count(r)), count(r) / deck_len, suit_counts_4(r) / deck_len, is_empty(r)]` + a learned `draw_rank` zone embedding.
- **Always exactly `D = 13` tokens** — fixed shape, zero deduplication/overflow logic, zero padding waste, `torch.compile`-friendly, handles 100 Red-Seal Steel Kings and 75 random Certificate+BP+BS cards at identical speed.

---

## Candidates to Implement (behind `cfg.deck_mode: str = "default"`)

Keep `deck_mode = "default"` **100% bit-for-bit identical** (same RNG draws, same state-dict keys) to existing runs!

1. **`deck_mode = "xattn_13"` (Primary candidate — ~3–5% FLOPs):**
   - Keep the main Transformer sequence `seq` unchanged (`deck_seal_tokens` or single `deck` token stays as-is, no draw-pile tokens in the main FFN!).
   - Build the `(B, 13, d)` DeepSets rank tensor `dr` once per forward pass.
   - Add lightweight **one-way cross-attention** in each `FastEncoderLayer` (or configurable subset of layers, default all layers):
     - Queries = `norm_q(x)` from active table tokens `(B, L, d)`; Keys/Values = `K_draw(dr), V_draw(dr)` of shape `(B, 13, d)`.
     - **No FFN** and no Q/O projections on the 13 rank tokens (6× cheaper per layer than adding 13 tokens to self-attention!).
     - **Relational bias `(B, H, L, 13)`** from `t_rank` (hand/table cards) to `draw_ranks = [2..14]`: `same_rank`, `rank_diff_1` (incl. A–2), `rank_diff_2` (incl. A–3), plus a per-head bias for non-card tokens (readout/glob/blind/jokers).
     - **Zero-init output projection** (`ZeroLinear` or `nn.init.zeros_(out_proj.weight)`) so step 0 is exact identity (supports warm-start from existing checkpoints too!).
     - Mask out empty ranks (`count(r) == 0`) or let `is_empty(r)` tell the model directly (note: **do NOT mask out `count(r) == 0`**! Knowing that `count(8) == 0` is *critical* so hand cards `6-7-9-10` explicitly see 0 outs left!).

2. **`deck_mode = "xattn_13_mix"` (~5–6% FLOPs):**
   - Identical to `xattn_13`, except apply **1 lightweight self-attention + FFN layer over the 13 rank tokens (`13 × 13`)** *before* the main encoder cross-attends into them (with `rank_diff_1 / rank_diff_2` bias on the `13 × 13` attention!).
   - Lets the 13 rank tokens compute contiguous-run / Straight-density features (e.g. `5–6–7–8–9` strength) before hand cards query them.

3. **`deck_mode = "self_13"` (Upper-bound expressivity check — ~30–35% FLOPs):**
   - Put the 13 DeepSets rank tokens directly into the main Transformer sequence `seq` (replacing `deck_seal_tokens` / `special` draw-pile slots; keep `rank = 2..14` on those 13 slots so existing `PairwiseBias` `same_rank / rank_diff_1 / rank_diff_2` fires automatically!).
   - Tests whether giving the 13 rank tokens full 8-layer self-attention + FFN buys anything over `xattn_13` / `xattn_13_mix`.

---

## Exact Files & Integration Points (`antezero-deckrew/`)

1. **`agent/src/antezero_agent/config.py`**:
   - Add `deck_mode: str = "default"` (`"default" | "xattn_13" | "xattn_13_mix" | "self_13"`).
   - Validate in `Config.check()`.

2. **`agent/src/antezero_agent/models/__init__.py`**:
   - In `model_config(cfg)`: emit `mc["deck_mode"] = cfg.deck_mode` when `cfg.deck_mode != "default"`.
   - Add `"deck_mode"` to `EXTRA_KEYS`.
   - Add `"deck_rank_"` (prefix for new modules) to `NEW_VALUE_PARAMS` if warm-starting from older checkpoints.

3. **`agent/src/antezero_agent/models/policy.py`**:
   - Reference existing draw-pile observation layout (`fdeck = self.part(x, "deck")`, shape `(B, 120, CARD_F)`):
     - `fdeck[..., 0] > 0`: present mask
     - `fdeck[..., 1]`: `center_id` (`C_BASE` for plain, else enhancement ID)
     - `fdeck[..., 2]`: `rank` (`2..14`; `0` or `< 2` for rankless e.g. Stone)
     - `fdeck[..., 3]`: `suit` (`1..4` = Spades/Hearts/Clubs/Diamonds, `0` = none)
     - `fdeck[..., 4]`: `edition` (`0..4`)
     - `fdeck[..., 5]`: `seal` (`0..4`)
     - `fdeck[..., 6]`: `debuff` (`0/1`)
     - `fdeck[..., 16]`: `chips` (`symlog(fdeck[..., 16])`)
   - Add `DeckRankEncoder(nn.Module)` building `(B, 13, d)` from `fdeck`:
     - Per-card embedding: reuse or mirror `center`, `suit`, `ed`, `seal` + `[symlog(chips), debuff]` -> 2-layer GELU MLP -> `(B, 120, d)`.
     - Mask by `present & (rank >= 2) & (rank <= 14)`, `scatter_add_` into `(B, 13, d)` at `rank - 2`, divide by `deck_len.clamp(min=1)`.
     - Add `rank_emb[2..14]` + linear projection of per-rank scalars `[symlog(count), count / deck_len, suit_counts_4 / deck_len, (count == 0).float()]` + `LayerNorm`.
     - If `xattn_13_mix`: run 1 `FastEncoderLayer(d, heads)` over the 13 tokens (with static `rank_diff_1` / `rank_diff_2` bias on `13 × 13`).
   - For `xattn_13` / `xattn_13_mix`:
     - Add `DeckCrossAttention(d, heads)` (pre-norm Q on `x`, K/V on `dr`, optional `(B, H, L, 13)` rank-offset bias from `t_rank` to `[2..14]`, zero-init `out_proj`).
     - Thread `dr` and `xattn_bias` through `FastEncoder.forward` / `Policy._joker_encode` (check both `cstream is not None` and `self.enc(...)` paths in `policy.py` lines 703–716!).
   - For `self_13`:
     - Replace the `deck_seal_tokens` / `special` slots in `row_lens`, `max_slots`, `keep`, `ct`, and `t_rank` (set `t_rank = 2..14` on those 13 slots so `PairwiseBias` fires automatically!).

4. **`agent/src/antezero_agent/models/layers.py`**:
   - Add `DeckCrossAttention` (or `FastCrossAttention`) cleanly alongside `FastSelfAttention` / `FastEncoderLayer`. Keep `FastEncoderLayer.forward` backward-compatible when `deck_kv=None`.

---

## Verification & Ablation Plan

1. **Unit & Stress Tests (`agent/tests/test_deck_rank.py`):**
   - `deck_mode="default"` produces bit-for-bit identical outputs/keys to before.
   - All 3 modes (`xattn_13`, `xattn_13_mix`, `self_13`) pass forward, backward (finite grads on every param), `act()`, `evaluate_actions()`, checkpoint save/load roundtrip, and `torch.compile` without graph breaks.
   - **Conjunction sensitivity test:** verify `DeckRankEncoder` produces strictly different outputs for `"1 Red-Seal Steel K♠ + 1 Plain Glass K♠"` vs `"1 Red-Seal Glass K♠ + 1 Plain Steel K♠"`.
   - **Stress test:** verify `100 Red-Seal Steel K♠` and `75 random Certificate sealed cards` both have bounded norms and identical tensor shapes / runtime.
2. **Micro-benchmark (Wall-Clock Speed):**
   - Measure forward+backward throughput (samples/sec) on `d192×4L` and `d384×8L` (`bf16`, `torch.compile`, `B=1024`) comparing `default` (`deck_seal_tokens=True`) vs `xattn_13` vs `xattn_13_mix` vs `self_13`.
3. **Weak-Model Straights Ablation (`d192×4L`, `straights.yaml`, ~3k updates):**
   - Run 4 matched-seed runs on `straights.yaml` (`d_model=192, layers=4, heads=6`, `512×64` or `1024×64`, `deck_seal_tokens=True` baseline vs `xattn_13` vs `xattn_13_mix` vs `self_13`).
   - Compare at `u1k, u2k, u3k`: Gold eval WR (overall + `b_abandoned`/`b_painted`/`b_blue`/`b_black`), mean ante, Straight play %, `deck_bits`, and steps/sec.
   - **Remember `AGENTS.md`:** use plain run names (e.g. `137a`, `137b`, `137c`, `137d`), never descriptive suffixes; never cherry-pick seeds.
