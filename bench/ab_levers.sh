#!/bin/bash
# A/B levers on the 80B (qwen3_next), independent processes per cell.
# Answers: which decode levers are worth keeping?
#   - prefetch d2   : --prefetch on vs off
#   - async pipeline: default vs --no-async  (per-layer async_eval)
#   - policy        : frugal vs legacy (prefetch quality/traffic)
# (coalescing = structural, no clean toggle; native driver = not built yet)
set -u
PY=${PY:-python}
MODEL=${MODEL:-NexVeridian/Qwen3-Coder-Next-4bit}
CACHE=${CACHE:-28}
TOK=${TOK:-200}
REP=${REP:-4}
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$ROOT/bench/ab"
mkdir -p "$OUT"
cd "$ROOT"

run() {  # label extra-args...
  local label="$1"; shift
  echo "=== $label ==="
  $PY bench/bench.py "$MODEL" --cache-gb $CACHE --tokens $TOK --repeats $REP \
      --warmup 1 --label "$label" --out "$OUT/$label.json" "$@" 2>&1 \
    | grep -aE "decode |prefill |TTFT |hit " | sed "s/^/  /"
}

# baseline: everything on (production default)
run baseline --prefetch on --policy frugal
# ablate prefetch
run no_prefetch --prefetch off --policy frugal
# ablate async pipelining
run no_async --prefetch on --policy frugal --no-async
# policy: legacy vs frugal
run policy_legacy --prefetch on --policy legacy
# both off (floor)
run floor --prefetch off --policy frugal --no-async

echo; echo "JSON in $OUT/"
