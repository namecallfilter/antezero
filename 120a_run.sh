#!/bin/bash
# Run 120a (anneal experiment arm A, shared value readout heads: the baseline; vast.ai): see agent/scripts/anneal_critic_run.sh.
NAME=120a ARM=A exec bash ${T:-/home/ksprague/claude_playground/claude-01/antezero-120b}/agent/scripts/anneal_critic_run.sh "$@"
