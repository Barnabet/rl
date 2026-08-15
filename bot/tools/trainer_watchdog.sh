#!/bin/bash
# Stage-c trainer watchdog.
#
# WHY (history corrected 2026-08-14): the founding incident -- the 2026-08-13
# 09:10Z "clean external kill, cause unknown" -- was actually a second
# concurrent Claude session killing the trainer (Louis's account). Not a
# recurring failure mode after all, but the watchdog is KEPT (Louis ok'd):
# it guards long unattended runs against real crashes and session deaths, with
# the sentinel interlock for intentional stops.
#
# Checks every 60s. Restarts via /workspace/cpp/data/trainer_cmd.sh, which is the
# single source of truth for the launch flags.
#
# TWO SAFETY INTERLOCKS, both of which exist because of real incidents:
#
# 1. SENTINEL FILE /workspace/cpp/data/NO_AUTORESTART
#    Touch it to stop the watchdog restarting anything. REQUIRED before any
#    deliberate stop -- during the reward-arm phase the main trainer was
#    intentionally down for hours to free the GPU, and a watchdog would have
#    clobbered the experiment and fought for the GPU. The runbook already warns
#    heartbeats not to "helpfully" restart in that situation; this is the same
#    hazard, automated.
#
# 2. CRASH-LOOP GUARD: max 3 restarts per 30 min. If the trainer is dying on
#    startup (bad config, corrupt checkpoint, missing binary), hammering it does
#    not help and floods stagec.log. On tripping, it writes the sentinel and
#    stops, leaving the situation frozen for a human.
#
# Liveness check EXCLUDES eval processes: the eval binary is also named
# BotTrain, so a bare pgrep -x returns 2 pids mid-eval. Two exclusion rules:
#   - cmdline contains --eval-match (era-proof: from the 8xp era on, trainer
#     and eval share the SAME binary path, so path exclusion can't work)
#   - exe path ends /build-eval/BotTrain (legacy cross_kpi660/arm tooling)
# An allowlist on the trainer's path is NOT used: it broke the moment
# build/ moved to build-kl/.

LOG=/workspace/bot/data/eval/trainer_watchdog.log
SENTINEL=/workspace/cpp/data/NO_AUTORESTART
CMD=/workspace/cpp/data/trainer_cmd.sh
WINDOW=1800
MAX=3

declare -a RESTARTS=()

log() { echo "$(date -u +'%Y-%m-%dT%H:%M:%SZ') $*" >> "$LOG"; }

trainer_pid() {
  for p in $(pgrep -x BotTrain); do
    tr '\0' ' ' < "/proc/$p/cmdline" 2>/dev/null | grep -q -- '--eval-match' && continue
    readlink "/proc/$p/exe" 2>/dev/null | grep -q '/build-eval/BotTrain$' && continue
    echo "$p"; return
  done
}

log "watchdog started (pid $$), interval 60s, max $MAX restarts / $((WINDOW/60))min"

while true; do
  sleep 60
  [ -e "$SENTINEL" ] && continue

  pid=$(trainer_pid)
  [ -n "$pid" ] && continue

  # Confirm with a second look 10s later -- avoids racing a restart in progress.
  sleep 10
  pid=$(trainer_pid)
  [ -n "$pid" ] && continue
  [ -e "$SENTINEL" ] && continue

  now=$(date +%s)
  keep=()
  for t in "${RESTARTS[@]}"; do [ $((now - t)) -lt $WINDOW ] && keep+=("$t"); done
  RESTARTS=("${keep[@]}")

  if [ "${#RESTARTS[@]}" -ge "$MAX" ]; then
    log "CRASH-LOOP GUARD TRIPPED: ${#RESTARTS[@]} restarts in <${WINDOW}s. Writing sentinel and stopping. HUMAN NEEDED."
    echo "written by trainer_watchdog.sh crash-loop guard $(date -u)" > "$SENTINEL"
    log "watchdog exiting"
    exit 1
  fi

  last_ts=$(grep -h "Total Timesteps:" /workspace/cpp/data/stagec-8x.log /workspace/cpp/data/stagec-8xp.log 2>/dev/null | tail -1)
  log "TRAINER DOWN. last log line: ${last_ts:-none}. restarting via $CMD"
  nohup bash "$CMD" >> "$LOG" 2>&1 &
  RESTARTS+=("$now")
  sleep 60
  newpid=$(trainer_pid)
  if [ -n "$newpid" ]; then
    log "restart OK, trainer pid $newpid"
  else
    log "restart FAILED, no trainer pid after 60s"
  fi
done
