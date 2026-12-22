#!/bin/bash
# deck_rank_ablation.sh ARM: the draw-pile rank-token ablation (DECK_RANK_TOKENS_HANDOFF.md), 4 matched arms on the
# straights expert at d192 x 4L, u0 -> u3000. DRAFT, NOT LAUNCHED (no compute has been authorized for it).
#   138: deck_mode=default       (the control: deck_seal_tokens=1, exactly the code without deck_mode)
#   139: deck_mode=xattn_13      (13 rank tokens, cross-attended from every layer, zero-init output)
#   140: deck_mode=xattn_13_mix  (as 139 + 1 self-attention + MLP layer over the 13 tokens first)
#   141: deck_mode=self_13       (13 rank tokens as sequence slots in place of the 4 seal tokens)
# Every arm is run_136j.sh's stage 1 (straights.yaml, 1024 x 64, mb 4096, log_rational LR 6e-4, same seed 0, same
# schedules) except d_model=192 layers=4 heads=6 embed_from=data/text_embeddings_192_v2.pt and stop_update=3000;
# the arms differ from each other only in deck_mode (and name / wandb_id). eval_every=1000: greedy Gold evals at
# u1000 / u2000 / u3000. snr_mb_start=3000 keeps 136j's SNR settings; with stop_update=3000 it never doubles.
# Compare per update (u1k, u2k, u3k): Gold eval WR (overall + b_abandoned / b_painted / b_blue / b_black), mean ante,
# Straight play %, deck_bits, steps/sec. Running the 4 arms side by side on one GPU makes steps/sec comparable only
# between arms that ran together.
#
# Code: a frozen copy of branch deck-rank-tokens (Python-only change vs deck-rewards e2cbdf3; the sim is unchanged),
# with the sim built into $T/.pydeps, e.g. on the box:
#   C=/home/ksprague/claude_playground/claude-01; T=$C/antezero-138-frozen
#   git -C $C/antezero clone/worktree or `git archive <commit> | tar -x -C $T`, then build the sim into $T/.pydeps
#   (as for antezero-136j-frozen), and chmod -R a-w $T.
set -uo pipefail
NAME=${1:?usage: deck_rank_ablation.sh 138|139|140|141}
case "$NAME" in
  138) MODE=default ;;
  139) MODE=xattn_13 ;;
  140) MODE=xattn_13_mix ;;
  141) MODE=self_13 ;;
  *) echo "unknown arm $NAME (138..141)" >&2; exit 2 ;;
esac
C=/home/ksprague/claude_playground/claude-01
T=${T:-$C/antezero-138-frozen}
PY=${PY:-$C/antezero-deckent/.venv/bin/python}
ENV_THREADS=${ENV_THREADS:-8}   # (8 each for the 4 arms side by side on the box's 32 cores; the same in every arm)
cd "$T/agent" || exit 1
mkdir -p "$C/cache$NAME/tmp"
export TMPDIR="$C/cache$NAME/tmp"
export TORCHINDUCTOR_CACHE_DIR="$C/cache$NAME/inductor"
export TRITON_CACHE_DIR="$C/cache$NAME/triton"
export TORCHINDUCTOR_FX_GRAPH_CACHE=1
export TORCHINDUCTOR_AUTOGRAD_CACHE=1
export WANDB_BASE_URL=https://api.forge.coreweave.com
export PYTHONPATH="$T/.pydeps:$T/agent/src"

"$PY" -u -m antezero_agent.train configs/baseline_1024x64.yaml configs/experts/straights.yaml name=$NAME \
  d_model=192 layers=4 heads=6 embed_from=data/text_embeddings_192_v2.pt \
  emb_fix=1 max_grad_norm=4.0 clip=0.2 vf_coef=0.166667 \
  ent_enc=rolemat ent_id_dropout=0 ent_delta_wd=0 ent_role_fix=1 \
  pick_pair_exact=1 pick_lookahead=1 pick_chosen_emb=1 pick_set_attn=1 pick_step_key=1 pick_init_fix=1 \
  ent_coef=0.01 ent_coef_max=0.01 ent_target=1.15 ent_start=1000 \
  reorder_mask=1 deck_seal_tokens=1 joker_filters=1 joker_filter_sels=512 joker_filter_gate_bias=-4.0 \
  reward_mode=best_score endless_ante=16 reward_deckfix=2.0 \
  value_bins=64 value_min=-1 value_max=31 \
  start_pool=pools/human_wrg_v1 start_frac=0.2 start_frac_end=-1 start_filter=stake=1 \
  anneal=1 anneal_start=0 anneal_end=2000 anneal_shape=linear anneal_adv=blend anneal_endless=prob \
  anneal_src_split=deckfix deckfix_bins=51 deckfix_min=-0.25 deckfix_max=12.25 \
  tgt_stakes=8 tgt_start_pool=pools/doc_human_gold_v1 tgt_start_frac=0.2 tgt_start_filter= \
  microbatch_size=2048 len_buckets=4 save_every=100 keep_ckpt_every=500 \
  total_steps=1310720000 lr=6e-4 lr_schedule=log_rational lr_floor=1.584893e-5 lr_decay_updates=800 kl_start=20000 \
  num_envs=1024 num_steps=64 minibatch_size=4096 \
  snr_mb_thresh=0.20 snr_mb_window=100 snr_mb_start=3000 snr_mb_max=8192 \
  eval_every=1000 stop_update=3000 \
  deck_mode=$MODE \
  wandb=rlbalatro wandb_id=balatro-$NAME env_threads=$ENV_THREADS \
  2>&1 | tee -a "$C/$NAME.log"
exit ${PIPESTATUS[0]}
