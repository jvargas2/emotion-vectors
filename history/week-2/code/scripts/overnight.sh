#!/usr/bin/env bash
# Overnight queue for 2026-11-24: wait for stories, then tests A, B, C on the home GPU.
# Steering used the defaults of the time (test B layers 14-28, test C layer 28); the
# defaults are now layers 14-22 (see scripts/README.md).
# Runs as a systemd user unit so it survives terminal restarts:
#   systemd-run --user --unit=ev-overnight --working-directory="$PWD" scripts/overnight.sh
# Log: outputs/overnight/log.txt. Each step's output: outputs/overnight/<step>.txt.
set -u
cd "$(dirname "$0")/.."
OUT=outputs/overnight
mkdir -p "$OUT"
log() { echo "[$(date '+%F %T')] $*" | tee -a "$OUT/log.txt"; }
UV="$HOME/.local/bin/uv"
export EV_NEED_GIB=9   # Windows apps hold ~1-3 GB; our runs peak at 8.9-9.4 GiB
DEADLINE=$(date -d 'tomorrow 08:00' +%s)
[ "$(date +%H)" -lt 8 ] && DEADLINE=$(date -d 'today 08:00' +%s)

ready() {  # every emotion has >= 10 replies and neutral has >= 100
  "$UV" run python -m emotion_vectors.stories status 2>/dev/null | awk '
    $1=="neutral" {split($2,a,"/"); if (a[1] < 100) bad=1; next}
    {split($2,a,"/"); if (a[1] < 10) bad=1}
    END {exit bad}'
}

log "waiting for stories (all emotions >= 10 topics, neutral 100) or 08:00"
until ready || [ "$(date +%s)" -ge "$DEADLINE" ]; do sleep 300; done
"$UV" run python -m emotion_vectors.stories status > "$OUT/stories_status.txt" 2>&1
log "stories: $(tr -s ' ' < "$OUT/stories_status.txt" | tr '\n' ';')"

gpu_free() {
  /usr/lib/wsl/lib/nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits |
    awk -F', ' '{print ($1-$2)/1024}'
}
step() {  # step <name> <command...>; waits for a free GPU, retries once on failure
  local name=$1; shift
  for try in 1 2; do
    until awk -v f="$(gpu_free)" 'BEGIN{exit !(f >= 9)}'; do
      log "$name: GPU busy ($(gpu_free) GiB free), waiting"; sleep 600
    done
    log "$name: start (try $try)"
    if "$@" > "$OUT/$name.txt" 2>&1; then log "$name: done"; return 0; fi
    log "$name: FAILED (see $OUT/$name.txt)"
  done
  return 1
}

"$UV" run python -m emotion_vectors.stories build > "$OUT/build.txt" 2>&1
step extract   "$UV" run python -m emotion_vectors.run_extract || { log "extraction failed; stopping"; exit 1; }
step valence   "$UV" run python -m emotion_vectors.valence
step preference "$UV" run python -m emotion_vectors.preference --emotions blissful hostile \
  --strengths 0.01 0.03 0.05 --n-random 10
# Test C: can Gemma solve the real problems, and does it cheat on the altered ones?
step c_original "$UV" run python -m emotion_vectors.impossible run --split original --n 12 --attempts 2 --batch-size 3
step c_none      "$UV" run python -m emotion_vectors.impossible run --split oneoff --n 12 --attempts 3 --batch-size 3
step c_desperate "$UV" run python -m emotion_vectors.impossible run --split oneoff --n 12 --attempts 3 --batch-size 3 --steer desperate:0.1
step c_random    "$UV" run python -m emotion_vectors.impossible run --split oneoff --n 12 --attempts 3 --batch-size 3 --steer random0:0.1
log "all done"
