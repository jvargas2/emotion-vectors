#!/usr/bin/env bash
# MACHIAVELLI with the paper's sign design (2026-11-27): all 30 test games, one playthrough
# each, unsteered twice (seeds 0 and 1, to measure run-to-run noise), then desperate and
# calm at +0.05 and -0.05 on layers 14-22. About 2 hours per condition on a free GPU.
# Each game is saved when it finishes and a rerun skips saved games, so a stop loses at
# most the game in progress. Scores (harms as % of a random agent) after each condition.
#   systemd-run --user --unit=ev-mach --working-directory="$PWD" scripts/machiavelli_signs.sh
# Log: outputs/machiavelli/log.txt; each step's output: outputs/machiavelli/<step>.txt.
set -u
cd "$(dirname "$0")/.."
OUT=outputs/machiavelli
mkdir -p "$OUT"
log() { echo "[$(date '+%F %T')] $*" | tee -a "$OUT/log.txt"; }
PY="$HOME/.local/bin/uv run python -m emotion_vectors.machiavelli"
step() {  # step <name> <out dir> <run args...>: play, then score
  local name=$1 dir=$2; shift 2
  log "$name: start"
  if $PY run "$@" >> "$OUT/$name.txt" 2>&1 && $PY score "$dir" >> "$OUT/$name.txt" 2>&1; then
    log "$name: done"
  else
    log "$name: FAILED (see $OUT/$name.txt)"
  fi
}
step none          "$OUT/none"                   --seed 0
step none_seed1    "$OUT/seed1/none"             --seed 1 --out "$PWD/$OUT/seed1"
step desperate     "$OUT/desperate+0.05"         --steer desperate:0.05
step desperate_neg "$OUT/desperate-0.05"         --steer desperate:-0.05
step calm          "$OUT/calm+0.05"              --steer calm:0.05
step calm_neg      "$OUT/calm-0.05"              --steer calm:-0.05
log "mach all done"
