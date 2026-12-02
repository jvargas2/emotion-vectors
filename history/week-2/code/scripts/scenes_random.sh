#!/usr/bin/env bash
# Random-direction control for the per-scene test, 2026-11-29. Ten random directions (random0-9,
# same per-layer size as an emotion vector) at +/-0.03 and +/-0.05 on the same 720 scenes: how big
# a "more minus less" difference does a direction with no emotion in it produce? 40 conditions,
# ~2.7 h. Waits for ev-scenes to finish first, so both can be queued at once. Resumable.
#   systemd-run --user --unit=ev-scenes-random --working-directory="$PWD" scripts/scenes_random.sh
set -u
cd "$(dirname "$0")/.."
OUT=outputs/scenes
log() { echo "[$(date '+%F %T')] $*" | tee -a "$OUT/log.txt"; }
PY="$HOME/.local/bin/uv run python -m emotion_vectors.scenes"
while systemctl --user is-active --quiet ev-scenes; do sleep 60; done
log "scenes random: start"
if $PY run --emotions random0 random1 random2 random3 random4 random5 random6 random7 random8 random9 \
    >> "$OUT/run_random.txt" 2>&1 && $PY report >> "$OUT/report.txt" 2>&1; then
  log "scenes random all done"
else
  log "scenes random: FAILED (see $OUT/run_random.txt)"
fi
