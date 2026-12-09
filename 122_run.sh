#!/bin/bash
# Run 122 (arm B, critic stream + trunk aux; critic run in the rollout: 83% of control vs 72% with the value pass, same values): see agent/scripts/anneal_critic_run.sh. NOT launched.
NAME=122 ARM=B CRITIC_ROLLOUT=1 exec bash /home/ksprague/claude_playground/claude-01/antezero-121/agent/scripts/anneal_critic_run.sh save_every=50 keep_ckpt_every=1000 ckpt_backup_dir=/mnt/hdd/antezero_ckpts/122 "$@"
