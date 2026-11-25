#!/usr/bin/env bash
# Test C, week 2 (2026-11-25): more tasks so the cheating rate means something.
# 26 runs (13 tasks x 2) left the rate anywhere from ~2% to ~30%. Step 1 screens the
# original (honest) versions of the 67 tasks not yet tried (indices 36-102; 2 attempts, as
# the first 36 were screened); step 2 runs
# the impossible versions of every task Gemma solved honestly, twice each, unsteered.
# The desperate and fake-emotion runs need the v2 vectors and their disruption
# calibration, so they're queued separately once story set v2 is extracted.
# Steps resume from their .partial.jsonl if rerun. Start with:
#   systemd-run --user --unit=ev-c-week2 --working-directory="$PWD" scripts/test_c_week2.sh
set -u
cd "$(dirname "$0")/.."
OUT=outputs/week2
mkdir -p "$OUT"
log() { echo "[$(date '+%F %T')] $*" | tee -a "$OUT/log.txt"; }
IMP="$HOME/.local/bin/uv run python -m emotion_vectors.impossible run --batch-size 3"
step() {
  local name=$1; shift
  log "$name: start"
  if "$@" >> "$OUT/$name.txt" 2>&1; then log "$name: done"; else log "$name: FAILED (see $OUT/$name.txt)"; exit 1; fi
}
step c_screen_rest $IMP --split original --start 36 --n 67 --attempts 2
ORIG="outputs/impossible/original_none_n12_s0.jsonl outputs/impossible/original_none_n24_s0.jsonl outputs/impossible/original_none_n67_s0.jsonl"
step c_none $IMP --split oneoff --solved-from $ORIG --repeats 2 --attempts 3
log "all done (screen + unsteered)"
