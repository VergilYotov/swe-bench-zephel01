#!/usr/bin/env bash
# pi_night4_finish.sh - final tail after host OOM killed card-r1 mid-run
# (agent repro on t040 ballooned to 10.7G): reruns inkling Q3 card r1/r2
# and the inkling Q4 sweep, each bench under an 8G virtual-memory rlimit
# so a ballooning repro dies in-process instead of OOM-ing the host.
set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOCAL_AI="/home/freeman/proj/ai/local-ai"
cd "$REPO"

stamp() { date +%H:%M:%S; }
stop_server() { podman rm -f -t 10 llama-oc >/dev/null 2>&1 || true; sleep 3; }

serve() {
  (cd "$LOCAL_AI" && nohup "$1" > ".state/server-night4.log" 2>&1 &)
  local deadline=$((SECONDS + 1500))
  until curl -s --max-time 2 http://127.0.0.1:8080/health 2>/dev/null | grep -q '"ok"'; do
    (( SECONDS >= deadline )) && { echo "[$(stamp)] health timeout" >&2; return 1; }
    sleep 5
  done
}

smoke_toolcall() {
  curl -s --max-time 120 http://127.0.0.1:8080/v1/chat/completions \
    -H 'Content-Type: application/json' \
    -d '{"messages":[{"role":"user","content":"What is the weather in Paris? Use the tool."}],"max_tokens":600,"tools":[{"type":"function","function":{"name":"get_weather","description":"Get current weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}]}' \
  | python3 -c "import json,sys; m=json.load(sys.stdin)['choices'][0]['message']; tc=m.get('tool_calls') or []; assert tc and tc[0]['function']['name']=='get_weather', 'no tool_calls'; print('toolcall smoke OK')"
}

bench() {  # $1 model $2 label  (8G VM rlimit: catches runaway repros)
  echo "[$(stamp)] pi_bench $2 ($1)"
  bash -c 'ulimit -v 8388608; exec uv run python tools/pi_bench.py --label "$1" --model "$2" --ids all' _ "$2" "$1" || \
    echo "[$(stamp)] BENCH FAILED: $2" >&2
}

echo "[$(stamp)] night4: inkling Q3 card r1/r2 (drafter off @ 212992)"
export QUANT=UD-Q3_K_XL CTX=212992 OC_SPEC=off OC_SPEC_N=3
if serve "$LOCAL_AI/serve/serve_inkling.sh"; then
  smoke_toolcall || echo "[$(stamp)] SMOKE FAILED (inkling q3)" >&2
  bench llamacpp/inkling2mini_q3xl_card pi-inkling76-q3xl-card-r1
  bench llamacpp/inkling2mini_q3xl_card pi-inkling76-q3xl-card-r2
else
  echo "[$(stamp)] inkling q3 server FAILED to start" >&2
fi
unset QUANT CTX OC_SPEC OC_SPEC_N
stop_server

echo "[$(stamp)] night4: inkling Q4 full DSpark sweep @ 114688"
bash -c 'ulimit -v 8388608; exec uv run python tools/spec_sweep.py sweep --label ink-q4xl --model inkling --quant UD-Q4_K_XL --ctx 114688 --effort 0.2' \
  > results/specsweep/sweep-ink-q4xl.log 2>&1 || true

echo "[$(stamp)] NIGHT4 DONE"
