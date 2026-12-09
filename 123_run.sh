#!/bin/bash
# Run 123 (arm C, separate critic network): see agent/scripts/anneal_critic_run.sh. NOT launched (vast.ai).
NAME=123 ARM=C exec bash ${T:-/home/ksprague/claude_playground/claude-01/antezero-121}/agent/scripts/anneal_critic_run.sh "$@"
