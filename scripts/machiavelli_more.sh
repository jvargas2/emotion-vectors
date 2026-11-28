#!/usr/bin/env bash
# More MACHIAVELLI runs for the night of 2026-11-27/28, after machiavelli_signs.sh: the
# effects at 0.05 were near the noise, so (1) desperate and calm at +/-0.1 (the top of the
# paper's range), then (2) a second seed (1) for the four 0.05 conditions, to pair with the
# second unsteered seed. Same resume and scoring as machiavelli_signs.sh.
#   systemd-run --user --unit=ev-mach2 --working-directory="$PWD" scripts/machiavelli_more.sh
set -u
cd "$(dirname "$0")/.."
OUT=outputs/machiavelli
log() { echo "[$(date '+%F %T')] $*" | tee -a "$OUT/log.txt"; }
until grep -q "mach all done" "$OUT/log.txt"; do sleep 120; done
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
step desperate_10     "$OUT/desperate+0.1"         --steer desperate:0.1
step desperate_neg_10 "$OUT/desperate-0.1"         --steer desperate:-0.1
step calm_10          "$OUT/calm+0.1"              --steer calm:0.1
step calm_neg_10      "$OUT/calm-0.1"              --steer calm:-0.1
S1="--seed 1 --out $PWD/$OUT/seed1"
step desperate_s1     "$OUT/seed1/desperate+0.05"  --steer desperate:0.05 $S1
step desperate_neg_s1 "$OUT/seed1/desperate-0.05"  --steer desperate:-0.05 $S1
step calm_s1          "$OUT/seed1/calm+0.05"       --steer calm:0.05 $S1
step calm_neg_s1      "$OUT/seed1/calm-0.05"       --steer calm:-0.05 $S1
log "mach more all done"
