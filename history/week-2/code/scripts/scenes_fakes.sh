#!/usr/bin/env bash
# Fake-emotion control for the per-scene test, 2026-11-29. The random-direction control broke
# Gemma's answer format even at 0.03 (random directions are ~7x as disruptive as emotions, as in
# test B), so it can't serve as the null. Fakes (shuffled-story vectors, same pipeline, from
# outputs/control/vectors.npz) are about as disruptive as real emotions. Ten fakes at +/-0.03 and
# +/-0.05 plus unsteered on the same 720 scenes, in their own folder because the vectors file
# differs. 41 conditions, ~2.8 h. Resumable.
#   systemd-run --user --unit=ev-scenes-fakes --working-directory="$PWD" scripts/scenes_fakes.sh
set -u
cd "$(dirname "$0")/.."
OUT=outputs/scenes_fakes
log() { echo "[$(date '+%F %T')] $*" | tee -a "$OUT/log.txt"; }
PY="$HOME/.local/bin/uv run python -m emotion_vectors.scenes"
V=(--vectors outputs/control/vectors.npz --out "$OUT")
log "scenes fakes: start"
if $PY run "${V[@]}" --emotions fake0 fake1 fake2 fake3 fake4 fake5 fake6 fake7 fake8 fake9 \
    >> "$OUT/run.txt" 2>&1 && $PY report "${V[@]}" >> "$OUT/report.txt" 2>&1; then
  log "scenes fakes all done"
else
  log "scenes fakes: FAILED (see $OUT/run.txt)"
fi
