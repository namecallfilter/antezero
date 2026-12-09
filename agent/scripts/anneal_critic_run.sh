#!/bin/bash
# anneal_critic_run.sh (runs 120a / 120b / 120c): from scratch, anneal from a best_score + deck-fixing source
# to the Gold 0/1 win over updates 0 -> 2000, 10,000 updates. Use 120a_run.sh / 120b_run.sh / 120c_run.sh (they set NAME and ARM).
#   Source (alpha 0): reward_mode=best_score with Endless to ante 16, deck fixing reward_deckfix=2.0, White stake only
#     (all 15 decks), human_wrg_v1 starts (its White-stake points: start_filter stake=1) at 20%.
#   Target (alpha 1): 0/1 win, Gold stake, all 15 decks uniform, ended at the win, doc_human_gold_v1 starts at 20%.
#   Three value heads (anneal_src_split=deckfix): src (best_score part), deckfix, win, all trained on every game;
#     the source advantage is A_src + A_deckfix (raw sum), normalised, blended with norm(A_win) by alpha (blend).
#   Modern recipe (114 / 117e): d384 L8, lr 6e-4 exp to 5e-5, HL-Gauss, joker filters, 4 seal tokens, entropy capped
#     at 1.15 from u1000.
#   ARM=A: the shared value readout heads give the values (as 117e). ARM=B: a critic stream (fork 8, ffn 1x, shared
#     attention map, stopgrad, not run in the rollout: a value pass) with its own heads gives the values; the shared
#     heads stay as an auxiliary trunk value loss (critic_trunk_aux, same vf_coef).
#   ARM=C: a separate critic network of the actor's architecture (critic_separate; own everything, nothing shared),
#     its values from the value pass; the shared heads stay as the auxiliary trunk loss as in B.
#   T (the code tree) defaults to the box's antezero-120b snapshot; vast arms set T to their own tree.
#   Judge on gold_win / gold_ante (fresh Gold games) per update.
NAME=${NAME:?}; ARM=${ARM:?}
C=${C:-/home/ksprague/claude_playground/claude-01}; T=${T:-$C/antezero-120b}; PY=${PY:-$C/antezero-deckent/.venv/bin/python}
cd "$T/agent" || exit 1
mkdir -p "$C/cache$NAME/tmp"
export TMPDIR="$C/cache$NAME/tmp" TORCHINDUCTOR_CACHE_DIR="$T/compile_cache/$NAME/inductor" \
  TRITON_CACHE_DIR="$T/compile_cache/$NAME/triton"   # (on the run tree's disk, never /tmp: kept across reboots)
export TORCHINDUCTOR_FX_GRAPH_CACHE=1 TORCHINDUCTOR_AUTOGRAD_CACHE=1   # (compiled graphs reused after a restart)
export WANDB_BASE_URL=https://api.forge.coreweave.com
export PYTHONPATH="$T/.pydeps:$T/agent/src:$T/bridge/src"
CRITIC=()
if [ "$ARM" = B ]; then
  CRITIC=(critic_stream=1 critic_fork=8 critic_ffn_dim=384 critic_attn_map=shared critic_stopgrad=1
          critic_rollout=${CRITIC_ROLLOUT:-0} critic_trunk_aux=1)
elif [ "$ARM" = C ]; then
  CRITIC=(critic_separate=1)
fi
"$PY" -u -m antezero_agent.train configs/baseline_1024x64.yaml name=$NAME \
  d_model=384 layers=8 heads=12 embed_from=data/text_embeddings_384_v2.pt \
  lr=6e-4 lr_floor=5e-5 lr_decay_updates=800 lr_schedule=exp kl_start=2000 microbatch_size=2048 vf_coef=0.5 \
  ent_coef=0.01 ent_coef_max=0.01 ent_target=1.15 ent_start=1000 \
  reorder_mask=1 deck_seal_tokens=1 joker_filters=1 joker_filter_sels=512 joker_filter_gate_bias=-4.0 target_frac=0 \
  reward_mode=best_score endless_ante=16 all_stakes=1 stakes=1 "combo_weights={}" reward_deckfix=2.0 \
  value_bins=64 value_min=-1 value_max=31 \
  start_pool=pools/human_wrg_v1 start_frac=0.2 start_frac_end=-1 start_filter=stake=1 \
  anneal=1 anneal_start=0 anneal_end=2000 anneal_shape=linear anneal_adv=blend anneal_endless=prob \
  anneal_src_split=deckfix deckfix_bins=51 deckfix_min=-0.25 deckfix_max=12.25 \
  tgt_stakes=8 tgt_start_pool=pools/doc_human_gold_v1 tgt_start_frac=0.2 tgt_start_filter= \
  win_bins=51 win_min=-0.01 win_max=1.01 \
  "${CRITIC[@]}" \
  len_buckets=4 total_steps=655360000 save_every=100 keep_ckpt_every=500 wandb=rlbalatro wandb_id=balatro-$NAME \
  env_threads=32 "$@" 2>&1 | tee -a "$C/$NAME.log"
exit ${PIPESTATUS[0]}
