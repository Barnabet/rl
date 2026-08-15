#!/bin/bash
# Continuous checkpoint evaluator: whenever training saves a new checkpoint,
# rate it on the TrueSkill ladder (vs anchor + current top entries).
# Niced to stay out of the training run's way. Log: data/eval/autoeval.log
cd /workspace/bot
seen=""
while true; do
  latest=$(for d in data/checkpoints/v2-multimode-*/[0-9]*/; do
             ts=$(basename "$d"); echo "$ts $d"
           done | sort -n | tail -1 | cut -d' ' -f2)
  if [ -n "$latest" ] && [ "$latest" != "$seen" ] \
     && [ -f "$latest/PPO_POLICY.pt" ] && [ -f "$latest/BOOK_KEEPING_VARS.json" ]; then
    sleep 10  # let the save finish
    echo "=== $(date -u +%H:%M:%SZ) rating $latest ===" >> data/eval/autoeval.log
    nice -n 19 python3 eval.py rate "$latest" -n 20 --wandb \
      --anchors data/checkpoints/v2-multimode-1786230407375220489/50005948 \
                data/checkpoints/v2-multimode-1786243449465227892/115013654 \
      >> data/eval/autoeval.log 2>&1
    seen="$latest"
  fi
  sleep 300
done
