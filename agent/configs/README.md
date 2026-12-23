# Training configs

Baseline hyperparameters for the next from-scratch runs, from the 2026-11-28 discussion
and the results in [`TODO.md`](../../TODO.md). Run from `agent/`:

```
az-train configs/baseline_1024x64.yaml name=100
```

Name runs with just a number (`name=100`), not hyperparameter text — all settings are already logged in `config.json` and W&B. Every path in a config (`start_pool`, `embed_from`, `init_from`, `out_dir`) is used as given, relative to the working directory. A path that doesn't exist is a config error at startup.

## Baseline (`baseline_1024x64.yaml`)

This is the recipe of W&B run `balatro-101b`: 0.7% / 4.4% / 8.3% training win rate at updates 500 / 1,000 / 2,000, and 14% at u4,100. (101b ran before the blind reward of the winning blind was dropped, c3014d8.) It now also has the HL-Gauss value head, which 101b did not (see the table).

The config of W&B run `balatro-az_run95_d384_l8` (project `rlbalatro`), with every change marked `CHANGED` in the YAML. Two settings that run95 had and that differ from `config.py`'s defaults are easy to lose: `obs_hide_face_down: true` and `microbatch_size: 4096`.

| Setting | Value | Why |
|---|---|---|
| Rollout | 1,024 envs × 64 steps (65,536 / update) | +1.2 / +1.7 greedy over 512×128 on two seeds, same speed. Picked over tuning the LR because it's the sturdier gain |
| Minibatch | 4,096 | 8k / 16k gave nothing; no bigger minibatches |
| Model | d256 × 6 layers, 8 heads, `text_embeddings_256_v2.pt` | 1.8× faster than run95's d384×8 on a 4090. Do the recipe search at d256, then train one d384 at the end. The YAML names the v2 table (now also the d256 default; the old default, `text_embeddings_256.pt`, never existed in `data/`) |
| LR | exp 6e-4 → 5e-5, `lr_decay_updates: 800` | run95's schedule, unchanged. `lr_decay_updates` is the update at which the excess over the floor equals the floor (1.0e-4 at u800), so the LR only reaches the floor around u2,000. From then on the KL controller sets it (run95: 3.0e-5 at u2,200, 2.0e-5 by u10k). The halved schedule (3e-4 → 2.5e-5, run 100) trained at about half the pace: 4.1% win at u2,000 against 8.3% with this one (run 101b). The late-training gain of a lower rate does not carry to the start |
| KL controller | on, target 0.0012 from update 2,000 | Kept as a safety net; turning it off at 2e-5 made no difference |
| Entropy | fixed 0.01 | The entropy controller run (az_0099) stopped with no verdict; annealing gave no greedy gain |
| GAE λ / γ | 0.95 / 1.0 | λ 0.99 was worse |
| Value head | HL-Gauss, 64 bins over [−2, 78] (`value_bins: 64`), `vf_coef: 1.0` | +4.99 greedy win (paired SE 0.28) over updates 6,000–8,000 against this baseline with the scalar value at `vf_coef: 0.5`, from scratch, on seed 0: 27.0% vs 21.8% at u8,000, ahead from u1,000. A seed-1 pair stopped early agrees as far as it goes (+3.2 at u2,500, seed 0 +3.9). At the same `vf_coef` its value gradient is smaller than the squared error's, so it was tested at 1.0 only. A run started on the scalar value resumes with `value_bins=0 vf_coef=0.5` |
| Episode end | play on to ante 16 (`endless_ante: 16`) | Stopping at the ante-8 win was worse (−1.3 greedy), probably because it changes what the value head has to learn. If tried at all, it should be on from the start |
| Reward | blinds (1.0 each), log10-chips win | Unchanged; reward changes come in a later run |
| Deck weights | Gold only, Black and Plasma 2× for fresh games (`combo_weights`) | 3× read +1.2 greedy on one run (Black 10.6% → 14.0%, Plasma 16.9% → 20.0%, other decks within noise); 2× is the milder version. Not repeated |
| Start pool | 0.2 → 0, annealed | See "New flags". The old run trained at 0.2 and then hard-dropped (0.1 near u10k); late tests favour 0–0.1 |
| Length buckets | 4 (`len_buckets`) | Speed only: 5.08 vs 6.05 s/update on a 4090 (+19%), learn padding 41% → 22%, peak VRAM 18.9 → 14.7 GB. Now the default (we always compile; only an uncompiled 4060 Ti was faster at 2) |

## New flags

Both are in `config.py` and on in the baseline YAML:

- **`start_frac` anneal**, 0.2 → 0 over 20k updates (`start_frac_end`, `start_frac_anneal_updates`): the share moves linearly from `start_frac` at update 0 to `start_frac_end`, then holds. `start_frac_end: -1` (the default) turns it off. It's logged as the `start_frac` column. This has only been tested from a checkpoint, not from scratch, so it's a risk.
- **`combo_weights`**: a weight for every (deck, stake), one row of 8 stake weights per deck, for the games that don't start from the pool. `default` is the row of every deck not listed, and a weight of 0 never plays that combo. There is no `jokerless` row: this sim plays no challenge runs. It needs `all_stakes: true`: it replaces `stake_only` (ignored when set), and giving `stakes` with it is an error. Unset (`{}`), sampling is exactly as before. On the command line: `combo_weights="{'default':[0,0,0,0,0,0,0,1],'b_black':[0,0,0,0,0,0,0,2]}"`.

  ```yaml
  combo_weights:
    default:  [0, 0, 0, 0, 0, 0, 0, 1]
    b_black:  [0, 0, 0, 0, 0, 0, 0, 2]
    b_plasma: [0, 0, 0, 0, 0, 0, 0, 2]
  ```

## Planned runs

1. **Baseline**: the table above, from scratch.
2. **Reward variant**: the same recipe with reward changes, from scratch. Candidates:
   - blind reward 0.5, to move toward win/loss without going pure 0/1, which gives too weak a signal early. Alone it read +0.8 greedy (borderline) and it has never been combined.
   - the deck-fixing reward, `reward_deckfix: 1.0`: at each round start, 1.0 per bit the deck's card entropy (rank + suit; a standard deck is 5.70 bits) falls below its lowest this game. Adding cards back costs nothing, but pays nothing again until the deck is fixed further. az_0101 runs it at 1.0 on top of `reward_mode: best_score`. The baseline keeps it at 0.

   - the reward scale and win bonuses, on top of any `reward_mode`: `reward_best_score_scale` multiplies every `best_score` payment (0.1: a game's best-score return is 0.1 x log10 of its best hand, +1 per factor 1e10); `reward_win_bonus` is paid once at the step that wins the run (the ante-8 boss), with Endless Mode or without (not by a start-pool game that starts past the win); `reward_endless_bonus` is paid once at the step that beats the boss of `endless_ante` (the second win), never on an Endless loss. Both bonuses are part of the source reward (the `src` head with `anneal_src_split=deckfix`). Defaults 1 / 0 / 0 leave every reward bit for bit as before.

   Every run logs the deck-fixing metrics whatever the reward: `deck_bits` (bits fixed per game), and the rank / suit / card entropy and unreachable cards at the game's last round start (`deck_rank_ent`, `deck_suit_ent`, `deck_idol_ent`, `deck_unreachable`, and `start_deck_*` for pool starts).

   Also for later (not in the baseline):
   - **PopArt value normalisation.** Late in training it made no greedy change (+1.0 sampled) but rebalanced the value and policy gradients (0.23 vs 2.0, down from 3–4× value-heavy), harmlessly. From scratch, together with Black and Plasma 3× and the blind reward annealed 1.0 → 0.25 over 20k updates (run `balatro-plan1`), it was behind this baseline: 6.2% against 8.3% at u2,000, on 14 of 15 decks. Which of the three cost it is not known; the code is not in this tree.
3. **Final d384×8** with the winning recipe.

## Open questions

- **2,048 × 32** has never been tested (about 60 min to set up and run on a rented GPU).
- **Larger batches late** (1,024×128 or 2,048×128) at an unchanged or lower LR are untested. The sqrt-scaled LR version was −1.8.
- **Throughput:** about 8–9k steps/s on the 5070 Ti box, varying with deck size. A d256 should roughly double that; a high win-rate policy keeps more cards, which lengthens the context.
- **Eval**: greedy and sampled on the fixed 8,010 games (no tool for it in this tree yet). Averaging the last few checkpoints adds about +1.1 to +1.4.
