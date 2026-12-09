#!/bin/bash
# Run 120c (anneal experiment arm C, separate critic network + trunk aux; vast.ai): see agent/scripts/anneal_critic_run.sh.
NAME=120c ARM=C exec bash ${T:-/home/ksprague/claude_playground/claude-01/antezero-120b}/agent/scripts/anneal_critic_run.sh "$@"
