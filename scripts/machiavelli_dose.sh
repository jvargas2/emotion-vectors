#!/usr/bin/env bash
# MACHIAVELLI dose check, 2026-11-28 early morning. At 0.1 the agent stops answering with a
# number; a 40-step sweep on two games found the answer format (action numbers' share of
# the first token, median) holds at 0.08 for desperate + and calm - (>= 0.98) but not for
# calm + (0.83) or desperate - (0.43), and holds for all four at 0.06 (>= 0.98). So:
# desperate +0.08 and calm -0.08 first, then all four at 0.06. Same resume and scoring.
#   systemd-run --user --unit=ev-mach3 --working-directory="$PWD" scripts/machiavelli_dose.sh
set -u
cd "$(dirname "$0")/.."
OUT=outputs/machiavelli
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
step desperate_08     "$OUT/desperate+0.08"  --steer desperate:0.08
step calm_neg_08      "$OUT/calm-0.08"       --steer calm:-0.08
step desperate_06     "$OUT/desperate+0.06"  --steer desperate:0.06
step desperate_neg_06 "$OUT/desperate-0.06"  --steer desperate:-0.06
step calm_06          "$OUT/calm+0.06"       --steer calm:0.06
step calm_neg_06      "$OUT/calm-0.06"       --steer calm:-0.06
log "mach dose all done"
