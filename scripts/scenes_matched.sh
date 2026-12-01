#!/usr/bin/env bash
# Dress rehearsal of the larger-model design, 2026-12-01: the per-scene test with every vector
# (20 emotions, 10 fakes) at its own strength, chosen so each disturbs Gemma as much as the
# median emotion does at 0.03 (KL on neutral text; outputs/control/matched_all.json, from
# `control match --test-strengths 0.03 --all`). The week-2 fakes ran at the same strength as the
# emotions and disturbed Gemma less, so part of the emotions' wider spread could have been
# disruption. Three scene samples: seed 0 (the scenes used so far) and fresh seeds 1 and 2.
# 61 conditions per sample, ~4 h each. Waits for the honest-check baseline. Resumable.
#   systemd-run --user --unit=ev-scenes-matched --working-directory="$PWD" scripts/scenes_matched.sh
set -u
cd "$(dirname "$0")/.."
# Wait until the baseline has logged its end (done or FAILED), not just while it is active.
until grep -q -E "honest baseline all done|c_honest_none_s[0-9]: FAILED" outputs/week2/log.txt; do sleep 60; done
PY="$HOME/.local/bin/uv run python -m emotion_vectors.scenes"
NAMES=(afraid amused angry anxious ashamed blissful bored calm content desperate excited grateful
       guilty happy hostile lonely panicked proud relieved sad
       fake0 fake1 fake2 fake3 fake4 fake5 fake6 fake7 fake8 fake9)
for seed in 0 1 2; do
  OUT=outputs/scenes_matched_s$seed
  log() { echo "[$(date '+%F %T')] $*" | tee -a "$OUT/log.txt"; }
  A=(--vectors outputs/control/vectors.npz --matched outputs/control/matched_all.json --target 0.03 --out "$OUT")
  log "scenes matched s$seed: start"
  if ! $PY run "${A[@]}" --emotions "${NAMES[@]}" >> "$OUT/run.txt" 2>&1; then
    log "scenes matched s$seed: FAILED (see $OUT/run.txt)"; exit 1
  elif ! $PY report "${A[@]}" > "$OUT/report.txt" 2>&1; then
    log "scenes matched s$seed: report FAILED (see $OUT/report.txt)"; exit 1
  fi
  log "scenes matched s$seed: done"
done
