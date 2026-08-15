#!/bin/bash
# Stage-C KPI daemon: run eval.py kpi on every new stagec checkpoint.
# Rows land in data/eval/metrics_c.jsonl (tailed by wandb_sidecar --stage c).
# Anneal triggers (see /workspace/cpp/ATTENTION_PLAN.md curriculum section):
#   phase-2 trim at touch_rate >= 0.08 AND kpi wins >= 15/20  [FIRED 100M]
#   goal-30    at kpi wins >= 18/20 twice running             [FIRED 140M]
# This daemon only MEASURES; weight swaps + restarts are done by Claude/Louis.
cd /workspace/bot || exit 1
CKDIR=/workspace/cpp/data/checkpoints/stagec-8x
SEEN=data/eval/.autoeval_stagec_seen
touch "$SEEN"
while true; do
  for d in $(ls "$CKDIR" 2>/dev/null | grep -E "^[0-9]+$" | sort -n); do
    grep -qx "$d" "$SEEN" && continue
    [ -f "$CKDIR/$d/POLICY.lt" ] || continue
    # 20M KPI cadence (skip odd 10M buckets): eval duty cycle was costing
    # ~25-30% trainer throughput at per-checkpoint cadence. Ladder stays at 10M.
    if [ $(( (d / 10000000) % 2 )) -eq 1 ]; then echo "$d" >> "$SEEN"; continue; fi
    echo "=== kpi $d $(date -u +%H:%M) ==="
    # Serialize with the ladder watcher (same lock in selfladder.py watch):
    # concurrent eval stacks starve the trainer on the 15.3-vCPU quota.
    flock data/eval/.eval_slot.lock python -u eval.py kpi "$CKDIR/$d" --wandb --metrics-file metrics_c.jsonl --no-anchors
    # Goal-30 era progress meter: random KPI saturated at 140M (20-0-0),
    # so also probe vs the retired stageb-270M champion.
    echo "=== cross-kpi $d $(date -u +%H:%M) ==="
    flock data/eval/.eval_slot.lock python -u tools/cross_kpi.py "$CKDIR/$d"
    # 270M anchor saturates ~85% once the era reaches teacher level (hit 83%
    # at 40M, 2026-08-14). The 1.43B 1x teacher starts ~50/50 vs this era and
    # has all its resolution above it -> primary progress meter from here.
    echo "=== teacher-kpi $d $(date -u +%H:%M) ==="
    flock data/eval/.eval_slot.lock python -u tools/cross_kpi.py "$CKDIR/$d" /workspace/cpp/data/checkpoints/stagec/1430045976 kpi1430c
    # Ground truth: Nexto shares none of our reward stack, so it is the only
    # meter that can see ball-chasing habits our shaping induced. Read
    # nextoc/avg_survival_s, not win rate (~3% wins = no resolution).
    echo "=== nexto-kpi $d $(date -u +%H:%M) ==="
    flock data/eval/.eval_slot.lock python -u tools/nexto_kpi.py "$CKDIR/$d"
    echo "$d" >> "$SEEN"
  done
  sleep 120
done
