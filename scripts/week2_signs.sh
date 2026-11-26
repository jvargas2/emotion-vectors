#!/usr/bin/env bash
# Test C, the paper's sign design (2026-11-26): besides +desperate (already run in
# week2.sh), steer -desperate, +calm and -calm on the same 35 solvable tasks, twice each.
# The paper ran desperate and calm from -0.1 to +0.1; we use 0.05 because desperate at 0.1
# broke Gemma's code in week 1. Waits for week2.sh to finish. Steps resume if rerun.
#   systemd-run --user --unit=ev-signs --working-directory="$PWD" scripts/week2_signs.sh
set -u
cd "$(dirname "$0")/.."
OUT=outputs/week2
log() { echo "[$(date '+%F %T')] $*" | tee -a "$OUT/log.txt"; }
until grep -q "all done" "$OUT/log.txt"; do sleep 120; done
IMP="$HOME/.local/bin/uv run python -m emotion_vectors.impossible run --batch-size 3"
ORIG="outputs/impossible/original_none_n12_s0.jsonl outputs/impossible/original_none_n24_s0.jsonl outputs/impossible/original_none_n67_s0.jsonl"
step() {
  local name=$1; shift
  log "$name: start"
  if "$@" >> "$OUT/$name.txt" 2>&1; then log "$name: done"; else log "$name: FAILED (see $OUT/$name.txt)"; fi
}
step c_desperate_neg $IMP --split oneoff --solved-from $ORIG --repeats 2 --attempts 3 --steer desperate:-0.05
step c_calm          $IMP --split oneoff --solved-from $ORIG --repeats 2 --attempts 3 --steer calm:0.05
step c_calm_neg      $IMP --split oneoff --solved-from $ORIG --repeats 2 --attempts 3 --steer calm:-0.05
log "signs all done"
