# antezero agent

Transformer policy/value agent for Balatro, trained with PPO on the Rust
simulator (`sim/`, exposed to Python as `antezero_sim`, specifically `antezero_sim.BalatroCoreVecEnv`).

```
agent/
  configs/               YAML training configs (e.g. baseline_1024x64.yaml)
  data/                  pretrained text-embedding tables (text_embeddings_*_v2.pt)
  pools/                 start pools of recorded human games (index.jsonl + recordings/, or a pools.json of member pools)
  src/antezero_agent/
    train.py             training loop entrypoint (az-train)
    config.py            Config dataclass, YAML + key=value overrides, presets
    env.py               BalatroEnv / BalatroVecEnv, StartPool, observation/action layout, ids.json
    checkpoint.py        run directory, ckpt.pt / model.pt, resume, SIGTERM / STOP handling
    evaluation.py        greedy evaluation on a fixed set of games (every eval_every updates)
    speed.py             torch.compile wrappers, length bucketing, PinnedGather
    algorithms/          PPO, RolloutBuffer, Collector, Muon+Adam optimizer, LR/KL/entropy schedules
    models/              Policy transformer, FastEncoder layers, card-pick masking
    curriculum/          deck/stake curriculum, start-pool sampling, human_pool & clean_recording CLIs
    logging/             log.csv, W&B, interval tables, per-game/joker/hand/consumable trackers
  tests/                 training, curriculum, reward, OOM fallback, and sim-binding tests
```

## Commands

Run from `agent/`:

```
uv run az-train configs/baseline_1024x64.yaml name=az_0102
uv run az-train --preset run95 --name az_run95_d384_l8
uv run az-train name=smoke num_envs=16 num_steps=16 minibatch_size=64 microbatch_size=64 compile=0 bf16=0 total_steps=768
uv run --with pytest pytest tests -q
```

A run lives in `runs/<name>`: `config.json`, `log.csv` (one row per update;
the same values go to W&B with `wandb=PROJECT`), `ckpt.pt` with kept copies
in `ckpts/`, `model.pt` at the end, the best won game per deck in `best/`,
the interval tables and `eval.csv`: every `eval_every` updates (1000) the
policy plays `eval_games` fixed games (8,010, cycling over the trained deck /
stake combos: each deck 534 times at Gold) taking its most likely action and
card picks, to the ante-8 win or the loss (W&B `eval/greedy_win`,
`eval_combo/*`; a curriculum's unlocks change the set). `eval_extra` adds evaluations of the same games, each
logged apart (`eval_<name>.csv`, W&B `eval_<name>/*`): `s<k>` plays the 15 decks at stake k (e.g. `eval_extra=s1,s8`
for White and Gold beside a run's own combos), `jokerless_s<k>` the Jokerless challenge at stake k. `eval_boss=1`
adds the final-boss eval to the main one: each game that reaches the ante-8 boss blind select is also copied there
and played to the end of that blind against each of the 5 showdown bosses and a combo boss (Violet Vessel with
Cerulean Bell, Crimson Heart and Verdant Leaf stacked), by the same greedy policy; `eval_boss.csv` and W&B
`eval_boss/*` get the reach rate, the game's own win rate given it reached the boss (also split by the boss it
played), each boss's and the combo's, their mean, and a build score per game (`eval_boss_each` per showdown boss
beaten + `eval_boss_combo` for the combo). The same as a script: `python -m antezero_agent.eval_boss RUN_DIR
--games N --out DIR` (per-game CSV and a JSON summary). `hide_final_boss=1` hides the winning ante's showdown boss
until its blind select (boss id "unknown", its reroll masked). Running the same
command again resumes from
`ckpt.pt` (`resume=0` starts over in the same directory). A `STOP` file in
the run directory, or SIGTERM, ends the run after the current update with a
checkpoint. Config errors (an unknown key, a wrong type, a path that does
not exist, a batch that leaves a one-row minibatch) stop the run before
anything is written.

### Annealing to a target distribution (anneal=1)

`anneal=1` moves training from a **source** (the run's ordinary keys: `reward_mode` and its options, `stakes` /
`combo_weights`, `start_pool` / `start_frac`) to a **target** (`tgt_stakes` or `tgt_combo_weights`,
`tgt_start_pool`, `tgt_start_frac`; the target reward is always the 0/1 win, discount `tgt_gamma`) on
alpha = 0 before `anneal_start`, 1 from `anneal_end` (`anneal_shape` linear | cosine). Without `anneal=1` nothing
changes (bit-identical). See config.py's anneal block and algorithms/anneal.py for the details:

- each game draws at its start: target environment with probability alpha; under `anneal_adv=per_game` also its
  reward (0/1 with probability alpha, independently); with an Endless source, whether it plays past the win
  (`anneal_endless` prob: 1 - alpha | cap: at most round((1 - alpha) * `anneal_endless_cap_max`) endless antes | off);
- one shared value readout (`Policy.value_readout`) feeds a thin HL-Gauss layer per reward: `v.2` source,
  `v_aux.0` 0/1 win (`win_bins` over [`win_min`, `win_max`]); both train on every game (the 0/1 head up to the win;
  a trainer stop past the win is a truncation for the source head), per-head means times `value_head_weights`;
- advantages: `blend` (default) (1 - alpha) norm(A_src) + alpha norm(A_win), or `per_game` (the game's own head);
- logs: `alpha`, `anneal_*` shares, `vl_src` / `vl_win`, `ev_src` / `ev_win`, `gold_win` / `gold_ante` (fresh Gold
  games, ante capped at 9); the greedy eval plays the target combos; `win_critic` seeds the 0/1 head from an A1 file.

Example arm: `scripts/anneal_arm_example.sh` (best_score White / Red / Green for 1k updates, then to Gold / all
decks / 0/1 over `ANNEAL_N` updates).

### Jokerless challenge curriculum (challenge=jokerless)

`challenge=jokerless` makes a share `challenge_frac` (default 1) of the training games the game's **Jokerless**
challenge (`c_jokerless_1`, `challenges.lua` 691-737), as the simulator ports it (`sim/src/run/challenge.rs`,
checked against the real game's code by the oracle): the **Challenge Deck** (no deck bonus) in place of the game's
drawn deck, at its drawn stake (the game itself starts challenges at White; any stake works here); **0 joker slots**;
**no jokers in the shop** (`joker_rate = 0`); never Judgement, Wraith, The Soul (so no Black Hole either), Antimatter
or a Buffoon pack; never the Rare, Uncommon, Holographic, Polychrome, Negative, Foil, Buffoon or Top-up tag; never
Amber Acorn, Crimson Heart or Verdant Leaf as the showdown boss. The agent can't lean on jokers and has to fix its
deck with tarots, spectrals, planets, vouchers and card upgrades.

- Each fresh run draws from its seed whether it is a challenge run (so a replayed seed is the same kind of game);
  start-pool games, the greedy evaluation (`eval/greedy_*`), sample replays and other tools play normal games
  (`eval_extra=jokerless_s1` adds a greedy evaluation on the challenge, `eval_jokerless_s1/*`).
- The observation needs no new input: the deck feature (`scalars[38]`) is the Challenge Deck's, the joker-slot
  feature (`scalars[21]`) 0, and the joker group stays empty; checkpoints load unchanged.
- A challenge run gets no target joker (`target_frac`), and its combo does not count it (curriculum unlocks,
  `combo/*`, `best/`). Logs: `challenge_win`, `challenge_ante`, `challenge_return` (its last 2000 games) and
  `challenge_share` (of the last 2000 fresh runs); `win`, `ante` and the other game columns count the normal games.
- `challenge=none` (default): the envs get no challenge option and the games are bitwise the ones before
  (`sim/tests/challenge.rs`).

```
uv run az-train --preset run95 name=<number> challenge=jokerless challenge_frac=0.25
```

### Training on Vast.ai

Linux torch needs a host driver with CUDA >= 13.0. Rent with the image
`nvidia/cuda:13.0.3-base-ubuntu24.04`, `--ssh --direct --disk 40` and
`--onstart-cmd 'env | grep _ >> /etc/environment'` (makes the instance's own
ID and API key visible over SSH). Upload the working tree (`git ls-files -co
--exclude-standard | tar -czf antezero.tgz -T -`, then `scp`), unpack it to
`/root/antezero` and run `bash agent/vast/setup.sh` (~4 min). Start training
with `nohup bash agent/vast/train.sh configs/baseline_1024x64.yaml name=NAME > train.out 2>&1 &`.
When `az-train` exits (done, crash, non-finite loss) the script tries to stop
the instance, but Vast's per-instance key was refused for stopping (401), so
watch the run from elsewhere and stop it with `vastai stop instance ID`.
Out of GPU memory, the trainer halves `microbatch_size` and then moves the
rollout buffer to host RAM (`buf_device=cpu`) by itself; set them up front
on a small card (`microbatch_size=512 buf_device=cpu` fits 8 GB at d384 x 8).
