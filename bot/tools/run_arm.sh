#!/bin/bash
# REWARD_SPEC_V2 arm runner (v2).
#   run_arm.sh <arm-name> <weights.json> [extra BotTrain flags...]
#
# v2 changes over v1:
#   - probes EVERY checkpoint the arm saved (10M and 20M), so we can see whether
#     an effect is still growing or has plateaued -- and whether 10M suffices.
#   - runs the SKILL eval automatically (behaviour says what changed, skill says
#     whether it helped). Gap caught by Louis 2026-08-12.
set -u
ARM=$1; WEIGHTS=$2; shift 2
EXTRA=("$@")

WARM=/workspace/cpp/data/checkpoints/stagec/1230013476
START_TS=1230013476
STEPS=20000000
TARGET=$(( START_TS + STEPS ))
DIR=/workspace/cpp/data/arms/$ARM
LOG=/workspace/cpp/data/arm_${ARM}.log

echo "=== arm $ARM: weights=$WEIGHTS extra='${EXTRA[*]:-none}' target=$TARGET"
rm -rf "$DIR"; mkdir -p "$DIR"
cp -r "$WARM" "$DIR/" || { echo "FATAL: warm-start checkpoint missing"; exit 1; }

cd /workspace/cpp || exit 1
nohup ./GigaLearnCPP-Leak-rebuild/build-kl/BotTrain --stage c \
  --reward-weights "$WEIGHTS" "${EXTRA[@]}" \
  --ent 0.008 --gamma 0.99539 --lr 5.1e-5 --epochs 2 --kl-target 0.018 \
  --checkpoints "$DIR" >> "$LOG" 2>&1 &
PID=$!
echo "  trainer pid $PID -> $LOG"

while kill -0 $PID 2>/dev/null; do
  TS=$(grep "Total Timesteps" "$LOG" 2>/dev/null | tail -1 | tr -dc '0-9')
  if [ -n "$TS" ] && [ "$TS" -ge "$TARGET" ]; then echo "  reached $TS, stopping"; break; fi
  sleep 20
done
kill $PID 2>/dev/null
for i in $(seq 1 20); do kill -0 $PID 2>/dev/null || break; sleep 1; done
kill -9 $PID 2>/dev/null
sleep 5

# Probe every saved checkpoint EXCEPT the warm-start copy we seeded the dir with
for CK in $(ls -d "$DIR"/*/ | sed 's:/$::' | sort -t/ -k7 -n); do
  BASE=$(basename "$CK")
  [ "$BASE" = "$(basename $WARM)" ] && continue
  [ "$(ls "$CK" | wc -l)" -ge 10 ] || { echo "  skip incomplete $BASE"; continue; }
  MSTEPS=$(( (BASE - START_TS) / 1000000 ))
  echo "  probing $BASE (+${MSTEPS}M)"
  taskset -c 0-7 nice -n 10 python3 - "$CK" "${ARM}@${MSTEPS}M" <<'PY'
import json, sys, time
sys.path.insert(0, '/workspace/bot')
from botlib.eval import Policy, probe_game_metrics
ck, tag = sys.argv[1], sys.argv[2]
p = Policy.from_cpp_dir(ck, "arm")
t0 = time.time()
m = probe_game_metrics(p, n_episodes=200)
out = {k: m[k] for k in sorted(m) if k.startswith("game/")}
out["_ckpt"] = ck; out["_arm"] = tag; out["_secs"] = round(time.time() - t0, 1)
print(json.dumps(out, indent=2))
with open("/workspace/bot/data/eval/arm_metrics.jsonl", "a") as f:
    f.write(json.dumps(out) + "\n")
PY
done

/workspace/bot/tools/arm_skill_eval.sh "$ARM"
echo "=== arm $ARM done"
