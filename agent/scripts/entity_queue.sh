#!/bin/bash
# Queue the entity-encoder value-probe arms on the GPU box, chained after Stage 4.
#
#   bash agent/scripts/entity_queue.sh          # from the laptop: sync the files, start the waiter on the box
#
# Syncs this branch's encoder files to the box (same path, $C/antezero-jsem), then starts a nohup waiter there. The
# waiter waits for $DATA/DONE_STAGE4_ORACLE and, if the Stage 4 seed replicates are queued (run_stage4_seeds.sh), for
# $DATA/DONE_STAGE4_SEEDS too, so it never shares the GPU with them. Then it runs 3 seeds of each arm at d192 L6 H6
# (Stage 4's value protocol and lr), skipping arms already in results.jsonl, and writes ENTITY_SUMMARY.md and
# DONE_ENTITY.
#   ent_id         per-id rows (the current model)
#   ent_set        set encoder + per-id residual (id dropout 0.1)
#   ent_sg         set encoder + 1 graph-attention layer + residual (id dropout 0.1)
#   ent_sg_ho15    ent_sg with 15 jokers held out: spec only, no id row (fixed RNG seed 0 among jokers held in
#                  >= 0.5% of train states); final_holdout / final_rest = test states with / without one of them
#   ent_id_ho15    the control for ent_sg_ho15: per-id rows, the 15 held-out ids mapped to one UNK row
set -euo pipefail
BOX=${BOX:-kspra-3080}
C=/home/ksprague/claude_playground/claude-01
J=$C/antezero-jsem
FILES=(agent/scripts/entity_bench.py agent/src/antezero_agent/semantic_spec.py
       agent/src/antezero_agent/models/entity_encoder.py agent/src/antezero_agent/ids.json sim/data)

ssh "$BOX" "mkdir -p $J/agent/scripts $J/agent/src/antezero_agent/models $J/sim"
(cd "$J" && rsync -aR "${FILES[@]}" "$BOX:$J/")

ssh "$BOX" "cat > $J/run_entity_queue.sh" <<'EOF'
#!/bin/bash
set -euo pipefail
DATA=/home/ksprague/value_probe_be_50k
C=/home/ksprague/claude_playground/claude-01
J=$C/antezero-jsem
PY=$C/antezero-deckent/.venv/bin/python
AZ_PP="$C/antezero-small-arch/agent/src:$C/antezero-score-probe/.pydeps"
[ -f "$DATA/DONE_ENTITY" ] && exit 0
exec 6>"$DATA/entity.lock"
flock -n 6 || exit 0
exec >>"$DATA/run_entity.log" 2>&1
echo "=== [$(date)] entity queue: waiting for DONE_STAGE4_ORACLE ==="
while [ ! -f "$DATA/DONE_STAGE4_ORACLE" ]; do sleep 60; done
if [ -f "$DATA/run_stage4_seeds.sh" ] || [ -f "$DATA/run_stage4_seeds.py" ]; then
  echo "=== [$(date)] waiting for DONE_STAGE4_SEEDS ==="
  while [ ! -f "$DATA/DONE_STAGE4_SEEDS" ]; do sleep 60; done
fi
has_arm() { [ -f "$1" ] && grep -Fq "\"name\": \"$2\"" "$1"; }
VP_PROTO="--max-epochs 2 --es-after-epochs 0.5 --es-patience 6000 --eval-every 1000 --bs 512 --wd 0.02 --eval-n 25000 --val-frac 0.05 --device cuda --amp"
D192="--d 192 --layers 6 --heads 6"
run() {
  local name="$1"; shift
  if has_arm "$DATA/results.jsonl" "$name"; then echo "[skip] $name"; return; fi
  echo "=== [$(date)] $name ==="
  PYTHONPATH="$AZ_PP" $PY -u "$J/agent/scripts/entity_bench.py" value train --data "$DATA" $VP_PROTO $D192 \
    --lr 8e-4 --name "$name" "$@"
}
for s in 0 1 2; do
  run "ent_id_s$s"      --seed $s --entity-encoder none
  run "ent_set_s$s"     --seed $s --entity-encoder set       --id-dropout 0.1
  run "ent_sg_s$s"      --seed $s --entity-encoder set+graph --id-dropout 0.1
  run "ent_sg_ho15_s$s" --seed $s --entity-encoder set+graph --id-dropout 0.1 --holdout 15
  run "ent_id_ho15_s$s" --seed $s --entity-encoder none --holdout 15
done
PYTHONPATH="$AZ_PP" $PY -u -m antezero_agent.value_probe.bench table --data "$DATA" --ref ent_id_s0 \
  | tee "$DATA/ENTITY_SUMMARY.md"
touch "$DATA/DONE_ENTITY"
echo "=== [$(date)] entity queue ALL DONE ==="
EOF
ssh "$BOX" "chmod +x $J/run_entity_queue.sh && cd $J && nohup setsid ./run_entity_queue.sh >/dev/null 2>&1 < /dev/null & echo started"
echo "queued on $BOX: log /home/ksprague/value_probe_be_50k/run_entity.log"
