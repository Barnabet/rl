#!/bin/bash
# Stage-C 8xp (obs-v3 era) KPI daemon — STAGED, launch at cutover only.
# Same shape as autoeval_stagec.sh but:
#   - CKDIR/SEEN point at the stagec-8xp lineage (fresh SEEN: step numbering
#     restarts at ~0, stale 8x entries would wrongly skip evals)
#   - CPP_EVAL_BIN/METRICS_FILE env overrides route cross_kpi.py/nexto_kpi.py
#     through the V3-aware build-8xp binary into metrics_c8xp.jsonl
#     (build-arch predates AttnObsV3 and asserts on 508-dim checkpoints)
#   - extra probe vs the frozen 8x teacher (the distill source): the DIRECT
#     A/B meter for "did the obs fix alone cure pad blindness". The anchor copy
#     at checkpoints/anchors/8x-teacher is created by the cutover runbook.
# This daemon only MEASURES; weight swaps + restarts are done by Claude/Louis.
cd /workspace/bot || exit 1
export CPP_EVAL_BIN=/workspace/cpp/GigaLearnCPP-Leak-rebuild/build-8xp/BotTrain
export METRICS_FILE=metrics_c8xp.jsonl
CKDIR=/workspace/cpp/data/checkpoints/stagec-8xp
TEACHER8X=/workspace/cpp/data/checkpoints/anchors/8x-teacher
SEEN=data/eval/.autoeval_stagec8xp_seen
touch "$SEEN"
while true; do
  for d in $(ls "$CKDIR" 2>/dev/null | grep -E "^[0-9]+$" | sort -n); do
    grep -qx "$d" "$SEEN" && continue
    [ -f "$CKDIR/$d/POLICY.lt" ] || continue
    # 20M KPI cadence (skip odd 10M buckets), same duty-cycle math as 8x.
    if [ $(( (d / 10000000) % 2 )) -eq 1 ]; then echo "$d" >> "$SEEN"; continue; fi
    echo "=== kpi $d $(date -u +%H:%M) ==="
    flock data/eval/.eval_slot.lock python -u eval.py kpi "$CKDIR/$d" --wandb --metrics-file metrics_c8xp.jsonl --no-anchors
    echo "=== cross-kpi $d $(date -u +%H:%M) ==="
    flock data/eval/.eval_slot.lock python -u tools/cross_kpi.py "$CKDIR/$d"
    echo "=== teacher-kpi $d $(date -u +%H:%M) ==="
    flock data/eval/.eval_slot.lock python -u tools/cross_kpi.py "$CKDIR/$d" /workspace/cpp/data/checkpoints/stagec/1430045976 kpi1430c
    # Direct A/B vs the 8x teacher this era distilled from: any sustained edge
    # here is the obs-fix payoff (rewards are byte-identical across the eras).
    echo "=== 8x-teacher-kpi $d $(date -u +%H:%M) ==="
    flock data/eval/.eval_slot.lock python -u tools/cross_kpi.py "$CKDIR/$d" "$TEACHER8X" kpi8xt
    echo "=== nexto-kpi $d $(date -u +%H:%M) ==="
    flock data/eval/.eval_slot.lock python -u tools/nexto_kpi.py "$CKDIR/$d"
    echo "$d" >> "$SEEN"
  done
  sleep 120
done
