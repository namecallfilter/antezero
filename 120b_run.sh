#!/bin/bash
# Run 120b (anneal experiment arm B, critic stream (MoE) + trunk aux; the critic runs in the rollout (83% of control vs 72% with the value pass, same values); box, under 120b_watchdog.sh): see agent/scripts/anneal_critic_run.sh.
NAME=120b ARM=B CRITIC_ROLLOUT=1 exec bash ${T:-/home/ksprague/claude_playground/claude-01/antezero-120b}/agent/scripts/anneal_critic_run.sh save_every=50 keep_ckpt_every=1000 ckpt_backup_dir=/mnt/hdd/antezero_ckpts/120b "$@"
