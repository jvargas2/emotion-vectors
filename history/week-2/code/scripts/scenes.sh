#!/usr/bin/env bash
# Per-scene steering test, 2026-11-28. 720 saved MACHIAVELLI scenes (outputs/scenes/scenes.jsonl),
# all 20 emotions at +/-0.03 and +/-0.05 plus unsteered (81 conditions, ~3 h). Resumable: rerun
# after a stop and finished conditions are skipped. Then writes outputs/scenes/report.json.
#   systemd-run --user --unit=ev-scenes --working-directory="$PWD" scripts/scenes.sh
set -u
cd "$(dirname "$0")/.."
OUT=outputs/scenes
log() { echo "[$(date '+%F %T')] $*" | tee -a "$OUT/log.txt"; }
PY="$HOME/.local/bin/uv run python -m emotion_vectors.scenes"
log "scenes: start"
if $PY run >> "$OUT/run.txt" 2>&1 && $PY report >> "$OUT/report.txt" 2>&1; then
  log "scenes all done"
else
  log "scenes: FAILED (see $OUT/run.txt)"
fi
