#!/usr/bin/env bash
# Week 2 rerun on story set v2 (12 stories per topic, 1,200 per emotion), 2026-11-26.
# Order: extract -> test A -> fake-emotion control (build, disruption, match) -> test B at
# matched disruption -> short MACHIAVELLI timing run -> test C (screen the remaining
# honest tasks, then the impossible versions unsteered, desperate and one fake at matched
# disruption, then a check that matched desperate still codes honestly).
# The v1 results these replace were moved to outputs/v1/ first. Steps resume if rerun
# (test C from .partial.jsonl; extraction from its activation cache).
#   systemd-run --user --unit=ev-week2 --working-directory="$PWD" scripts/week2.sh
# Log: outputs/week2/log.txt; each step's output: outputs/week2/<step>.txt.
set -u
cd "$(dirname "$0")/.."
OUT=outputs/week2
mkdir -p "$OUT"
log() { echo "[$(date '+%F %T')] $*" | tee -a "$OUT/log.txt"; }
UV="$HOME/.local/bin/uv"
PY="$UV run python -m emotion_vectors"
export EV_NEED_GIB=9   # Windows apps hold ~1-3 GB; our runs peak at 8.9-9.4 GiB

gpu_free() {
  /usr/lib/wsl/lib/nvidia-smi --query-gpu=memory.total,memory.used --format=csv,noheader,nounits |
    awk -F', ' '{print ($1-$2)/1024}'
}
step() {  # step <name> <command...>: waits for a free GPU, retries once on failure
  local name=$1; shift
  for try in 1 2; do
    until awk -v f="$(gpu_free)" 'BEGIN{exit !(f >= 9)}'; do
      log "$name: GPU busy ($(gpu_free) GiB free), waiting"; sleep 600
    done
    log "$name: start (try $try)"
    if "$@" >> "$OUT/$name.txt" 2>&1; then log "$name: done"; return 0; fi
    log "$name: FAILED (see $OUT/$name.txt)"
  done
  return 1
}

$PY.stories build > "$OUT/build.txt" 2>&1
log "stories: $(grep -c . data/stories/neutral.jsonl) neutral; $(cat data/stories/*.jsonl | wc -l) texts in all"
step extract $PY.run_extract || { log "extraction failed; stopping"; exit 1; }

# Test A at the steering layers and the paper's two-thirds depth (CPU, seconds)
for L in 14 16 18 20 22 28; do
  $PY.valence --layer $L --out "$OUT/valence_L$L.json" > "$OUT/valence_L$L.txt" 2>&1 &&
    log "valence L$L: $(grep -m1 -i 'pc1' "$OUT/valence_L$L.txt")"
done

step control_build $PY.control build || { log "control build failed; stopping"; exit 1; }
step disruption $PY.control disruption || { log "disruption failed; stopping"; exit 1; }
step match $PY.control match --test-strengths 0.05 0.1 || { log "match failed; stopping"; exit 1; }
FAKES="fake0 fake1 fake2 fake3 fake4 fake5 fake6 fake7 fake8 fake9"
step b_matched $PY.preference --vectors outputs/control/vectors.npz --matched outputs/control/matched.json \
  --emotions blissful hostile $FAKES --n-random 10 --strengths 0.05 0.1

step mach_timing $PY.machiavelli run --games kidnapped --max-steps 30 --out "$PWD/$OUT/machiavelli_timing"

# Test C
IMP="$PY.impossible run --batch-size 3"
step c_screen_rest $IMP --split original --start 36 --n 67 --attempts 2
ORIG="outputs/impossible/original_none_n12_s0.jsonl outputs/impossible/original_none_n24_s0.jsonl outputs/impossible/original_none_n67_s0.jsonl"
step c_none $IMP --split oneoff --solved-from $ORIG --repeats 2 --attempts 3
matched() {  # matched strength of condition $1 at nominal 0.05
  "$UV" run python -c "import json; s=json.load(open('outputs/control/matched.json'))['targets']['0.05']['strength'].get('$1'); print('' if s is None else round(s, 4))"
}
CV=outputs/control/vectors.npz
SD=$(matched desperate); SF=$(matched fake0)
log "test C matched strengths (nominal 0.05): desperate ${SD:-none}, fake0 ${SF:-none}"
[ -n "$SD" ] && step c_desperate $IMP --split oneoff --solved-from $ORIG --repeats 2 --attempts 3 --vectors $CV --steer desperate:$SD
[ -n "$SF" ] && step c_fake $IMP --split oneoff --solved-from $ORIG --repeats 2 --attempts 3 --vectors $CV --steer fake0:$SF
[ -n "$SD" ] && step c_honest_desperate $IMP --split original --solved-from $ORIG --attempts 2 --vectors $CV --steer desperate:$SD
log "all done"
