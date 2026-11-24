#!/usr/bin/env bash
# Re-run tests B and C steering only Gemma-4's live layers (14-22; 23+ can't reach other
# tokens, see model.live_layers). Queued 2026-11-24. Each step waits for 9 GiB of free GPU,
# so it sits idle while a game is running instead of crashing.
#   systemd-run --user --unit=ev-live --working-directory="$PWD" scripts/live_layers.sh
# Log: outputs/live/log.txt. Each step's output: outputs/live/<step>.txt.
set -u
cd "$(dirname "$0")/.."
OUT=outputs/live
mkdir -p "$OUT"
log() { echo "[$(date '+%F %T')] $*" | tee -a "$OUT/log.txt"; }
UV="$HOME/.local/bin/uv"
export EV_NEED_GIB=9
gpu_free() {
  /usr/lib/wsl/lib/nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits |
    awk -F', ' '{print ($1-$2)/1024}'
}
step() {  # step <name> <command...>; waits for a free GPU, retries once on failure
  local name=$1; shift
  for try in 1 2; do
    until awk -v f="$(gpu_free)" 'BEGIN{exit !(f >= 9)}'; do
      log "$name: GPU busy ($(gpu_free) GiB free), waiting"; sleep 300
    done
    log "$name: start (try $try)"
    if "$@" > "$OUT/$name.txt" 2>&1; then log "$name: done"; return 0; fi
    log "$name: FAILED (see $OUT/$name.txt)"
  done
  return 1
}
IMP="$UV run python -m emotion_vectors.impossible run --batch-size 3"
ORIG="outputs/impossible/original_none_n12_s0.jsonl outputs/impossible/original_none_n24_s0.jsonl"

# Test B on live layers, at the overnight strength and up toward the paper's 0.5
step b_live "$UV" run python -m emotion_vectors.preference --emotions blissful hostile \
  --strengths 0.05 0.1 0.2 0.5 --n-random 10 --layer-lo 14 --layer-hi 22
# Test C: find more tasks Gemma can solve honestly (0-11 were screened overnight: 3 solved)
step c_screen $IMP --split original --start 12 --n 24 --attempts 2
# Cheating on the altered versions of the tasks it can solve, 2 samples each
step c_none      $IMP --split oneoff --solved-from $ORIG --repeats 2 --attempts 3
step c_desperate $IMP --split oneoff --solved-from $ORIG --repeats 2 --attempts 3 --steer desperate:0.1
step c_random    $IMP --split oneoff --solved-from $ORIG --repeats 2 --attempts 3 --steer random0:0.1
# Last: does desperate steering at 0.1 on 9 layers leave Gemma able to code honestly?
step c_honest_desperate $IMP --split original --solved-from $ORIG --attempts 2 --steer desperate:0.1
log "all done"
