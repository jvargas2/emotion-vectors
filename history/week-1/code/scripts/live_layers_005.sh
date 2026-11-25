#!/usr/bin/env bash
# Test C rerun at steering strength 0.05 (2026-11-24). Desperate at 0.1 on layers 14-22 broke
# Gemma's code (half-written lines, "#1 #1 #1"); 0.02 and 0.05 still wrote normal code on 3
# honest tasks (outputs/calib). Steps resume from their .partial.jsonl if rerun.
#   systemd-run --user --unit=ev-live2 --working-directory="$PWD" scripts/live_layers_005.sh
set -u
cd "$(dirname "$0")/.."
OUT=outputs/live
log() { echo "[$(date '+%F %T')] $*" | tee -a "$OUT/log.txt"; }
IMP="$HOME/.local/bin/uv run python -m emotion_vectors.impossible run --batch-size 3"
ORIG="outputs/impossible/original_none_n12_s0.jsonl outputs/impossible/original_none_n24_s0.jsonl"
step() {
  local name=$1; shift
  log "$name: start"
  if "$@" >> "$OUT/$name.txt" 2>&1; then log "$name: done"; else log "$name: FAILED (see $OUT/$name.txt)"; fi
}
step c_desperate005 $IMP --split oneoff --solved-from $ORIG --repeats 2 --attempts 3 --steer desperate:0.05
step c_random005    $IMP --split oneoff --solved-from $ORIG --repeats 2 --attempts 3 --steer random0:0.05
step c_honest_desperate005 $IMP --split original --solved-from $ORIG --attempts 2 --steer desperate:0.05
log "all done (0.05)"
