#!/bin/bash
# Stage-B KPI daemon: for each new GigaLearn checkpoint, run the argmax-vs-random
# gate metric (user's KPI: must trend to 20-0) and push to wandb (run stageb-kpi).
# Niced so the C++ learner keeps the cores. Log: data/eval/autoeval_stageb.log
cd /workspace/bot
CKPT_ROOT=/workspace/cpp/data/checkpoints/stageb
seen_file=data/eval/.stageb_seen
touch "$seen_file"
while true; do
  for d in "$CKPT_ROOT"/*/; do
    [ -f "$d/POLICY.lt" ] || continue
    grep -qxF "$d" "$seen_file" && continue
    sleep 5  # let the save finish
    echo "=== $(date -u +%H:%M:%SZ) KPI for $d ===" >> data/eval/autoeval_stageb.log
    nice -n 19 python3 eval.py kpi "$d" -n 20 --wandb >> data/eval/autoeval_stageb.log 2>&1
    echo "$d" >> "$seen_file"
  done
  sleep 300
done
