#!/bin/bash
# Hourly: copy newest checkpoint of each live stage + configs to container disk
# and volume. stagec backups are prefixed "c-"/"c8-"/"c8p-" per era to avoid
# numeric-name collisions.
# 2026-08-14 fix: the retention globs only matched "c-*", so c8-* backups were
# never pruned (12 accumulated, 4.2G, root overlay hit 85%). Each prefix now
# has its own retention line; ADD ONE when adding a new era prefix.
backup_one() {  # $1=stage dir name, $2=backup prefix
  CK=$(ls "/workspace/cpp/data/checkpoints/$1/" 2>/dev/null | grep -E "^[0-9]+$" | sort -n | tail -1)
  [ -z "$CK" ] && return
  [ -d "/root/ckpt-backup/$2$CK" ] && return
  cp -r "/workspace/cpp/data/checkpoints/$1/$CK" "/root/ckpt-backup/$2$CK.tmp" && mv "/root/ckpt-backup/$2$CK.tmp" "/root/ckpt-backup/$2$CK"
  cp -r "/workspace/cpp/data/checkpoints/$1/$CK" "/workspace/bot/data/backups/$2$CK.tmp" && mv "/workspace/bot/data/backups/$2$CK.tmp" "/workspace/bot/data/backups/$2$CK"
  echo "$(date -u +%H:%M) backed up $1/$CK"
}
prune() {  # $1=glob prefix, $2=keep count — both backup roots
  ls -dt /root/ckpt-backup/$1 2>/dev/null | tail -n +$(($2 + 1)) | xargs rm -rf 2>/dev/null
  ls -dt /workspace/bot/data/backups/$1 2>/dev/null | tail -n +$(($2 + 1)) | xargs rm -rf 2>/dev/null
}
while true; do
  backup_one stageb ""
  backup_one stagec-8x "c8-"
  backup_one stagec-8xp "c8p-"
  cp /workspace/cpp/data/*.json /root/ckpt-backup/ 2>/dev/null
  prune "[0-9]*" 2
  prune "c-*" 3
  prune "c8-*" 4
  prune "c8p-*" 4
  sleep 3600
done
