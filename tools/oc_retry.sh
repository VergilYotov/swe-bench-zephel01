#!/usr/bin/env bash
# oc_retry.sh - adaptive qwen benchmark: fast base pass + per-fail-class retries.
#
# usage: oc_retry.sh <label> [task ids, default = 8-task challenge set]
# env:   OC_RETRY_CFG   opencode config (default: local-ai config)
#        OUT            results dir (default: results/ocbench)
#        OC_RETRY_BASE  base model (default: fast qwen entry)
#
# Policy (fail-class -> model:attempts:phase-timeout), evidence in
# llama.cpp/scripts/bench-results.md (effort matrix + t105/t103 history):
#   t102 -> fast retry          :1:420   (fast 4/6; think-mode 0/6 - never think)
#   t103 -> think-med           :3:600   (only arm that solved it under the cap)
#   t105 -> think-low           :3:420   (only arm that ever solved t105)
#   t046 + other -> think-low   :1:420   (flippy tasks; think-low 3/6 and the
#                                         qwen-think single-shot solver)
set -uo pipefail

LABEL=${1:?usage: oc_retry.sh <label> [ids]}
shift || true
IDS=${IDS:-t064,t069,t085,t093,t102,t103,t105,t046}
[ $# -gt 0 ] && IDS="$*"
BASE=${OC_RETRY_BASE:-llamacpp/qwen38_q4xl_sharp_think-off}
CFG=${OC_RETRY_CFG:-/home/freeman/proj/ai/local-ai/config/qwen.jsonc}
OUT=${OUT:-results/ocbench}
BENCH_DIR=/home/freeman/proj/ai/swe-bench-zephel01

run_bench() { # <label> <model> <ids> <timeout>
  (cd "$BENCH_DIR" && uv run python tools/oc_bench.py \
     --label "$1" --model "$2" --config "$CFG" \
     --timeout "$4" --ledgers tasks.jsonl,tasks_l6.jsonl,tasks_l7.jsonl \
     --ids "$3" --out "$OUT")
}
newest() { ls -t "$BENCH_DIR/$OUT"/*_"$1"_results.json 2>/dev/null | head -1; }
resolved_ids() { python3 - "$1" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
print(' '.join(t['task_id'] for t in d['rows'] if t['resolved']))
PY
}

T_TOTAL=0
t_mark() { T0=$(date +%s); }
t_add()  { T_TOTAL=$(( T_TOTAL + $(date +%s) - T0 )); }

echo "== [oc_retry $LABEL] base pass: $BASE ids=$IDS"
t_mark
run_bench "$LABEL" "$BASE" "$IDS" 420 || true
t_add
BASE_JSON=$(newest "$LABEL")
[ -z "$BASE_JSON" ] && { echo "oc_retry: base pass produced no results json" >&2; exit 1; }

declare -A OK
mapfile -t ALL < <(echo "$IDS" | tr ',' '\n')
while read -r id; do [ -n "$id" ] && OK[$id]=1; done < <(resolved_ids "$BASE_JSON" | tr ' ' '\n')

for id in "${ALL[@]}"; do
  [ -n "${OK[$id]:-}" ] && continue
  case $id in
    t102) M=$BASE;               A=1; T=420 ;;
    t103) M=llamacpp/qwen38_q4xl_sharp_think-med;   A=3; T=600 ;;
    t105) M=llamacpp/qwen38_q4xl_sharp_think-low;   A=3; T=420 ;;
    *)    M=llamacpp/qwen38_q4xl_sharp_think-low;   A=1; T=420 ;;
  esac
  for a in $(seq 1 "$A"); do
    echo "== [oc_retry $LABEL] retry $id attempt $a/$A ($M, phase-timeout $T)"
    t_mark
    run_bench "$LABEL-retry-$id-a$a" "$M" "$id" "$T" || true
    t_add
    RJ=$(newest "$LABEL-retry-$id-a$a")
    if [ -n "$RJ" ] && resolved_ids "$RJ" | grep -qw "$id"; then
      OK[$id]=1
      echo "== [oc_retry $LABEL] $id RESOLVED on attempt $a"
      break
    fi
  done
done

RES=0; FAILED=""
for id in "${ALL[@]}"; do
  if [ -n "${OK[$id]:-}" ]; then RES=$((RES+1)); else FAILED="$FAILED $id"; fi
done
echo "== [oc_retry $LABEL] FINAL: $RES/${#ALL[@]} resolved | wall ~${T_TOTAL}s"
[ -n "$FAILED" ] && echo "== [oc_retry $LABEL] unresolved:$FAILED"
[ "$RES" -eq "${#ALL[@]}" ]
