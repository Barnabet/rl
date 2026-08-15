#!/bin/bash
# REWARD_SPEC_V2 arm SKILL evaluation.  arm_skill_eval.sh <arm-name>
#
# The behavioural probe in run_arm.sh answers "what did the reward change?".
# This answers "did it HELP?" -- an arm that hits harder while losing games is a
# bad arm, and behaviour alone cannot see that. (Gap caught by Louis, 2026-08-12.)
#
# Two meters:
#  1. HEAD-TO-HEAD vs the shared warm-start checkpoint. This is the real A/B:
#     50% = the 20M steps changed nothing, >50% = improvement, <50% = regression.
#     Every arm plays the identical opponent, so arms are directly comparable.
#  2. kpi270c vs the stageb-270M anchor -- continuity with the meter we have 40+
#     historical readings for.
set -u
ARM=$1
BIN=/workspace/cpp/GigaLearnCPP-Leak-rebuild/build-eval/BotTrain
WARM=/workspace/cpp/data/checkpoints/stagec/1230013476
ANCHOR=/workspace/cpp/data/checkpoints/stageb/270047026
DIR=/workspace/cpp/data/arms/$ARM
OUT=/workspace/bot/data/eval/arm_metrics.jsonl

CK=$(ls -d "$DIR"/*/ 2>/dev/null | sort -t/ -k7 -n | tail -1); CK=${CK%/}
[ -z "$CK" ] && { echo "FATAL: no checkpoint in $DIR"; exit 1; }
echo "=== skill eval, arm $ARM: $CK"

run_match() {  # <label> <opponent>
  local label=$1 opp=$2 tmp
  tmp=$(mktemp --suffix=.json)
  "$BIN" --eval-match "$CK" "$opp" --games 200 --eval-out "$tmp" > /dev/null 2>&1 \
    || { echo "  $label: EVAL FAILED"; rm -f "$tmp"; return 1; }
  python3 - "$tmp" "$label" "$ARM" "$CK" "$OUT" <<'PY'
import json, sys
tmp, label, arm, ck, out = sys.argv[1:6]
r = json.load(open(tmp))
wr = r["a_wins"] / r["games"]
print(f"  {label}: {r['a_wins']}-{r['b_wins']} ({r['draws']} draws) = {wr:.1%}")
with open(out, "a") as f:
    f.write(json.dumps({f"skill/{label}_wins": r["a_wins"],
                        f"skill/{label}_losses": r["b_wins"],
                        f"skill/{label}_draws": r["draws"],
                        f"skill/{label}_win_rate": wr,
                        "_arm": arm, "_ckpt": ck}) + "\n")
PY
  rm -f "$tmp"
}

# vs_warm is the one that matters: 50% means this arm's 20M steps did nothing.
run_match vs_warm   "$WARM"
run_match vs_anchor "$ANCHOR"
echo "=== skill eval $ARM done"
