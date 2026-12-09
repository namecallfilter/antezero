#!/bin/bash
# anneal_arm_example.sh (NOT launched): an anneal arm on branch anneal (tree antezero-anneal, sim in .pydeps).
#   Source: best_score on White / Red / Green (Endless to ante 16), human_wrg_v1 starts at 20%, for updates 0..999;
#   then anneal over N = ANNEAL_N updates (default 2000) to the target: Gold, all 15 decks uniform, 0/1 win,
#   doc_human_gold_v1 starts at 50% (the 117e pool share), ended at the win. blend advantages (anneal_adv=blend),
#   Endless continuation with probability 1 - alpha (anneal_endless=prob, the default for an Endless source).
#   From scratch (d384 L8, 384 text embeddings). Launch with NAME=<plain run number>.
#   Entropy capped at 1.15 from u1000 as in 117e (the uncapped smoke drifted up and lost its Gold play as alpha -> 1).
#   Compare against 117e on gold_win / gold_ante (fresh Gold games, ante capped at 9) and eval/* (greedy, target combos).
NAME=${NAME:?set NAME to a plain run number}; ANNEAL_N=${ANNEAL_N:-2000}
C=/home/ksprague/claude_playground/claude-01; T=$C/antezero-anneal
cd "$T/agent" || exit 1
mkdir -p "$C/cache$NAME/tmp"
export TMPDIR="$C/cache$NAME/tmp" TORCHINDUCTOR_CACHE_DIR="$C/cache$NAME/inductor" TRITON_CACHE_DIR="$C/cache$NAME/triton"
export WANDB_BASE_URL=https://api.forge.coreweave.com
export PYTHONPATH="$T/.pydeps:$T/agent/src:$T/bridge/src"
"$C/antezero-deckent/.venv/bin/python" -u -m antezero_agent.train configs/baseline_1024x64.yaml name=$NAME \
  d_model=384 layers=8 heads=12 embed_from=data/text_embeddings_384_v2.pt \
  lr=6e-4 lr_floor=5e-5 lr_decay_updates=800 lr_schedule=exp kl_start=2000 microbatch_size=2048 vf_coef=0.5 \
  ent_coef=0.01 ent_coef_max=0.01 ent_target=1.15 ent_start=1000 \
  reorder_mask=1 deck_seal_tokens=1 joker_filters=1 joker_filter_sels=512 joker_filter_gate_bias=-4.0 target_frac=0 \
  reward_mode=best_score endless_ante=16 stakes=1,2,3 "combo_weights={}" value_bins=64 value_min=-1 value_max=31 \
  start_pool=pools/human_wrg_v1 start_frac=0.2 start_frac_end=-1 \
  anneal=1 anneal_start=1000 anneal_end=$((1000 + ANNEAL_N)) anneal_shape=linear anneal_adv=blend anneal_endless=prob \
  tgt_stakes=8 tgt_start_pool=pools/doc_human_gold_v1 tgt_start_frac=0.5 win_bins=51 win_min=-0.01 win_max=1.01 \
  len_buckets=4 total_steps=1310720000 save_every=100 keep_ckpt_every=500 wandb=rlbalatro wandb_id=balatro-$NAME \
  env_threads=32 "$@" 2>&1 | tee -a "$C/$NAME.log"
exit ${PIPESTATUS[0]}
