# antezero agent

Transformer policy/value agent for Balatro, trained with PPO on the Rust
simulator (`sim/`, exposed to Python as `antezero_sim`, specifically `antezero_sim.BalatroCoreVecEnv`).

```
agent/
  configs/               YAML training configs (e.g. baseline_1024x64.yaml)
  data/                  pretrained text-embedding tables (text_embeddings_*_v2.pt)
  pools/                 start pools of recorded human games (index.jsonl + recordings/)
  src/antezero_agent/
    train.py             training loop entrypoint (az-train)
    config.py            Config dataclass, YAML + key=value overrides, presets
    env.py               BalatroEnv / BalatroVecEnv, StartPool, observation/action layout, ids.json
    checkpoint.py        run directory, ckpt.pt / model.pt, resume, SIGTERM / STOP handling
    speed.py             torch.compile wrappers, length bucketing, PinnedGather
    algorithms/          PPO, RolloutBuffer, Collector, Muon+Adam optimizer, LR/KL/entropy schedules
    models/              Policy transformer, flat MLP / ResNet backbones (flat.py), FastEncoder layers,
                         card-pick masking
    curriculum/          deck/stake curriculum, start-pool sampling, human_pool & clean_recording CLIs
    logging/             log.csv, W&B, interval tables, per-game/joker/hand/consumable trackers
  tests/                 training, curriculum, reward, OOM fallback, and sim-binding tests
```

## Backbones

`model=` picks the network: `policy` (the entity Transformer, default), `mlp` or `resnet` (`models/flat.py`).
The flat ones read the observation as one padded vector: each card slot up to `flat_slots` (default hand 16,
jokers 8, consumables 6, shop 8, vouchers 4, boosters 4, pack 8, tags 6), projected to `flat_slot_dim`, plus the
global, blind and deck vectors, through `layers` MLP layers or SimBa-style residual blocks of width `flat_width`.
They keep the Transformer's card featurization, value head and card picker. The action logits come from one linear
head on the trunk (one logit per action, one softmax), and the picker scores the hand cards / jokers by their own
embeddings against a query from the trunk. Cards past a slot maximum get logits and can be picked, but the trunk
doesn't see them. Pilots, layered on the baseline:

```
uv run az-train configs/baseline_1024x64.yaml configs/mlp_pilot.yaml name=<number>
uv run az-train configs/baseline_1024x64.yaml configs/resnet_pilot.yaml name=<number>
```

The deck: the observation's `deck_stats` rows count every card the run owns (the full deck view) and the cards
still to come (the remaining view), by rank x suit, enhancement, edition, seal, enhancement x suit, chips and face
cards, with no limit on deck size (`env.DECK_STATS_FEATURES`). The flat models always read them; `flat_deck=detailed`
also gives the first `flat_deck_rows` (32) special remaining cards (enhanced, edition or seal) a slot each. The
Transformer reads them with `deck_stats=1` (off by default, so its outputs are unchanged).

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
in `ckpts/`, `model.pt` at the end, the best won game per deck in `best/`
and the interval tables. Running the same command again resumes from
`ckpt.pt` (`resume=0` starts over in the same directory). A `STOP` file in
the run directory, or SIGTERM, ends the run after the current update with a
checkpoint. Config errors (an unknown key, a wrong type, a path that does
not exist, a batch that leaves a one-row minibatch) stop the run before
anything is written.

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
