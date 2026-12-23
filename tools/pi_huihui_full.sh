#!/usr/bin/env bash
# pi_huihui_full.sh - huihui abliterated full-bench orchestrator: waits for the
# UD-Q4_K_XL download (local-ai/.state/dl-huihui.log), stops the running
# server, serves the huihui rung with the exact rung-1 flags (serve_qwen_
# huihui.sh), tool-call smoke, then pi_bench.py --ids all (76 tasks).
#
# usage: nohup tools/pi_huihui_full.sh > results/pibench/huihui-full.log 2>&1 &
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"

LOCAL_AI="/home/freeman/proj/ai/local-ai"
MODEL_DIR="/home/freeman/models/huggingface/hub/models--huihui-ai--Huihui-Qwen3.8-27B-abliterated-GGUF"
GGUF="Huihui-Qwen3.8-27B-abliterated-UD-Q4_K_XL.gguf"
DL_LOG="$LOCAL_AI/.state/dl-huihui.log"
MODEL="llamacpp/qwen38_q4xl_sharp_think-off-Huihui"
LABEL="pi-huihui-q4xl-full-r1"
stamp() { date +%H:%M:%S; }

echo "[$(stamp)] huihui-full: waiting for download ($GGUF)"
deadline=$((SECONDS + 21600))
while :; do
  if [[ -n "$(find "$MODEL_DIR/snapshots" -name "$GGUF" -print -quit 2>/dev/null)" ]] \
     && ! ls "$MODEL_DIR"/blobs/*.incomplete >/dev/null 2>&1 \
     && ! pgrep -f "hf download huihui-ai" >/dev/null; then
    break
  fi
  (( SECONDS >= deadline )) && { echo "[$(stamp)] download wait timeout" >&2; exit 1; }
  sleep 60
done
SNAP="$(find "$MODEL_DIR/snapshots" -name "$GGUF" -exec dirname {} \; | head -1 | xargs basename)"
echo "[$(stamp)] download complete (snapshot $SNAP)"

stop_server() { podman rm -f -t 10 llama-oc >/dev/null 2>&1 || docker rm -f llama-oc >/dev/null 2>&1 || true; sleep 3; }

serve() { # $1 = extra env (MODEL_SNAP already exported by caller)
  stop_server
  (cd "$LOCAL_AI" && nohup serve/serve_qwen_huihui.sh > ".state/server-huihui.log" 2>&1 &)
  local deadline=$((SECONDS + 1500))
  until curl -s --max-time 2 http://127.0.0.1:8080/health 2>/dev/null | grep -q '"ok"'; do
    (( SECONDS >= deadline )) && return 1
    sleep 5
  done
}

echo "[$(stamp)] serving huihui rung (MTP on)"
if ! serve; then
  echo "[$(stamp)] MTP serve failed health check - retry with OC_SPEC=off"
  stop_server
  OC_SPEC=off serve || { echo "[$(stamp)] serve failed twice, aborting" >&2; exit 1; }
fi

smoke_toolcall() {
  curl -s --max-time 120 http://127.0.0.1:8080/v1/chat/completions \
    -H 'Content-Type: application/json' \
    -d '{"messages":[{"role":"user","content":"What is the weather in Paris? Use the tool."}],"max_tokens":600,"tools":[{"type":"function","function":{"name":"get_weather","description":"Get current weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}]}' \
  | python3 -c "import json,sys; m=json.load(sys.stdin)['choices'][0]['message']; tc=m.get('tool_calls') or []; assert tc and tc[0]['function']['name']=='get_weather', 'no tool_calls'; print('toolcall smoke OK')"
}
smoke_toolcall

echo "[$(stamp)] pi_bench $LABEL ($MODEL, --ids all)"
uv run python tools/pi_bench.py --label "$LABEL" --model "$MODEL" --ids all \
  || echo "[$(stamp)] BENCH FAILED: $LABEL" >&2

echo "[$(stamp)] done - stopping server"
stop_server
echo "HUIHUI FULL DONE"
