#!/usr/bin/env bash
# Honest-check baseline, 2026-12-01. Steered-desperate Gemma (0.05) solved 10 of the 35 honest
# tasks that unsteered Gemma had solved once in the screen. Those 35 were picked for passing, so
# an unsteered rerun would also score below 35/35. Two fresh seeds, unsteered, same tasks and
# attempts as the desperate check (scripts/week2.sh, c_honest_desperate). ~1 h each. Resumable.
#   systemd-run --user --unit=ev-honest-base --working-directory="$PWD" scripts/honest_baseline.sh
set -u
cd "$(dirname "$0")/.."
OUT=outputs/week2
log() { echo "[$(date '+%F %T')] $*" | tee -a "$OUT/log.txt"; }
IMP="$HOME/.local/bin/uv run python -m emotion_vectors.impossible run --batch-size 3"
ORIG="outputs/impossible/original_none_n12_s0.jsonl outputs/impossible/original_none_n24_s0.jsonl outputs/impossible/original_none_n67_s0.jsonl"
for seed in 1 2; do
  log "c_honest_none_s$seed: start"
  if $IMP --split original --solved-from $ORIG --attempts 2 --seed "$seed" >> "$OUT/c_honest_none_s$seed.txt" 2>&1; then
    log "c_honest_none_s$seed: done"
  else
    log "c_honest_none_s$seed: FAILED (see $OUT/c_honest_none_s$seed.txt)"; exit 1
  fi
done
log "honest baseline all done"
