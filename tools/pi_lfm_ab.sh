#!/usr/bin/env bash
# pi_lfm_ab.sh - one-shot deferred A/B: LFM2.5-24B-A2B UD-Q4_K_XL base vs
# +harness-hub pi-LoRA, both arms through pi_bench.py on challenge-8 + L7-6.
#
# Per arm: serve_lfm.sh (PILORA=off/on, unsloth b12588 container, --jinja,
# card sampling 0.1/50/1.05 server-side), health-wait, tool-call smoke,
# challenge-8 run + L7-6 run, GPU freed between arms and at the end.
# Base GGUF already in the HF cache (downloaded 2026-11-21); each server
# start is a ~1-2 min load, not a download.
#
# usage:
#   tools/pi_lfm_ab.sh                    # 4 runs (2 arms x {challenge-8, L7-6})
#   R2=on tools/pi_lfm_ab.sh              # 8 runs (adds r2 repeats per set)
#   FROM_ARM=pilora tools/pi_lfm_ab.sh    # resume: skip the base arm
#   SKIP_CH8=on / SKIP_L76=on             # drop one task set
#
# outputs: results/pibench/<label>_report.md + _results.json, appended
# summary.csv rows, server logs in local-ai/.state/server-lfm-{base,pilora}.log
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOCAL_AI="/home/freeman/proj/ai/local-ai"
L76_IDS="t063,t076,t092,t101,t104,t107"   # L7-6 set (bench-results.md line 83)
PORT="${OC_PORT:-8080}"
HEALTH_TIMEOUT="${HEALTH_TIMEOUT:-1500}"  # s; first-load worst case

cd "$REPO"

# never leave the GPU held on error/exit
cleanup() { podman rm -f -t 10 llama-oc >/dev/null 2>&1 || true; }
trap cleanup EXIT

wait_health() {
  local deadline=$((SECONDS + HEALTH_TIMEOUT))
  until curl -s --max-time 2 "http://127.0.0.1:$PORT/health" 2>/dev/null | grep -q '"ok"'; do
    if [[ $SECONDS -ge $deadline ]]; then
      echo "pi_lfm_ab: server health timeout after ${HEALTH_TIMEOUT}s" >&2
      return 1
    fi
    sleep 5
  done
}

smoke_toolcall() {  # fails the run if --jinja tool parsing regressed
  local resp
  resp=$(curl -s --max-time 120 "http://127.0.0.1:$PORT/v1/chat/completions" \
    -H 'Content-Type: application/json' -d '{"messages":[{"role":"user","content":"What is the weather in Paris? Use the tool."}],"max_tokens":600,"tools":[{"type":"function","function":{"name":"get_weather","description":"Get current weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}]}')
  echo "$resp" | python3 -c "import json,sys; m=json.load(sys.stdin)['choices'][0]['message']; tc=m.get('tool_calls') or []; assert tc and tc[0]['function']['name']=='get_weather', 'smoke: no tool_calls'; print('smoke: tool_calls ok')"
}

serve_arm() {  # $1 = off|on
  local lora="$1"
  echo "pi_lfm_ab: serving arm PILORA=$lora (log: $LOCAL_AI/.state/server-lfm-$( [[ $lora == on ]] && echo pilora || echo base ).log)"
  (cd "$LOCAL_AI" && PILORA="$lora" nohup ./serve/serve_lfm.sh \
     > ".state/server-lfm-$( [[ $lora == on ]] && echo pilora || echo base ).log" 2>&1 &)
  wait_health
  if [[ "$lora" == on ]]; then
    grep -m1 -q "lora" "$LOCAL_AI/.state/server-lfm-pilora.log" || true  # load line, cosmetic
  fi
  smoke_toolcall
}

stop_server() {
  echo "pi_lfm_ab: stopping server (freeing GPU)"
  cleanup
  sleep 3
}

run_set() {  # $1 label, $2 model-id, $3 ids ('' = challenge-8 default)
  local label="$1" model="$2" ids="$3"
  echo "pi_lfm_ab: pi_bench label=$label model=$model ids=${ids:-<challenge-8>}"
  if [[ -n "$ids" ]]; then
    uv run python tools/pi_bench.py --label "$label" --model "$model" --ids "$ids"
  else
    uv run python tools/pi_bench.py --label "$label" --model "$model"
  fi
}

run_arm() {  # $1 = base|pilora ; runs both task sets (+r2 if R2=on)
  local arm="$1" suffix r
  suffix="$arm"   # label stem: pi-lfm-q4-<arm>
  serve_arm "$([[ $arm == pilora ]] && echo on || echo off)"
  for r in r1 $([[ "${R2:-off}" == on ]] && echo r2); do
    [[ "${SKIP_CH8:-off}" != on ]] && run_set "pi-lfm-q4-$suffix-$r" "llamacpp/lfm25_q4_$([[ $arm == pilora ]] && echo pilora || echo base)" ""
    [[ "${SKIP_L76:-off}" != on ]] && run_set "pi-lfm-q4-$suffix-l76-$r" "llamacpp/lfm25_q4_$([[ $arm == pilora ]] && echo pilora || echo base)" "$L76_IDS"
  done
  stop_server
}

case "${FROM_ARM:-base}" in
  base)    run_arm base; run_arm pilora ;;
  pilora)  run_arm pilora ;;
  *) echo "FROM_ARM must be base|pilora" >&2; exit 2 ;;
esac

echo "pi_lfm_ab: done. Rows appended to results/pibench/summary.csv:"
tail -n $(( 4 * ( [[ "${R2:-off}" == on ]] && echo 2 || echo 1 ) )) results/pibench/summary.csv 2>/dev/null || true
