#!/usr/bin/env bash
# pi_night3_tail.sh - manual tail of the night pipeline with user overrides:
# qwen Q3 campaign at MTP n3 (not the sweep winner n5) at the PROBED max
# ctx for n3; then inkling Q3 campaigns (drafter off @ 212992 per sweep);
# then the inkling Q4 full sweep @ 114688.
#
# Starts by waiting for the inkling Q3 sweep (round 3, running detached)
# to write its summary.
set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOCAL_AI="/home/freeman/proj/ai/local-ai"
cd "$REPO"

stamp() { date +%H:%M:%S; }
stop_server() { podman rm -f -t 10 llama-oc >/dev/null 2>&1 || true; sleep 3; }
stable_ctx() { grep -oP 'largest stable ctx = \K[0-9]+' "$1" 2>/dev/null | tail -1; }

serve() {  # env: QUANT CTX OC_SPEC OC_SPEC_N
  (cd "$LOCAL_AI" && nohup "$1" > ".state/server-night3.log" 2>&1 &)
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

bench() {
  echo "[$(stamp)] pi_bench $2 ($1)"
  uv run python tools/pi_bench.py --label "$2" --model "$1" --ids all || \
    echo "[$(stamp)] BENCH FAILED: $2" >&2
}

echo "[$(stamp)] night3: waiting for inkling Q3 sweep summary"
while [[ ! -f results/specsweep/ink-q3xl/summary.md ]]; do sleep 60; done
while pgrep -f "spec_sweep.py sweep" >/dev/null; do sleep 30; done
stop_server
echo "[$(stamp)] inkling sweep done:"
cat results/specsweep/ink-q3xl/summary.md

echo "[$(stamp)] PHASE P: qwen n3 ctx-ceiling probe (262144 down)"
uv run python tools/spec_sweep.py probe --model qwen3 --quant UD-Q3_K_XL \
  --ctx-list 262144,245760,229376,204800 --spec on --spec-n 3 \
  > results/specsweep/probe-qwen3-q3xl-n3-ceiling.log 2>&1 || true
QWEN_CTX=$(stable_ctx results/specsweep/probe-qwen3-q3xl-n3-ceiling.log)
QWEN_CTX=${QWEN_CTX:-184320}
echo "[$(stamp)] qwen n3 max stable ctx = $QWEN_CTX"

python3 - "$QWEN_CTX" <<'EOF'
import re, sys
ctx, p = sys.argv[1], "tools/pi_bench.py"
s = open(p).read()
pat = r'("id": "qwen38_q3xl_sharp_think-off",(?:(?!"id":).)*?"contextWindow": )\d+,'
s2, n = re.subn(pat, lambda m: m.group(1) + ctx + ",", s, flags=re.S)
assert n == 1, f"expected 1 substitution, got {n}"
open(p, "w").write(s2)
print(f"pi_bench q3xl contextWindow -> {ctx}")
EOF

echo "[$(stamp)] PHASE 4a: qwen Q3 campaign (n3 @ $QWEN_CTX)"
export QUANT=UD-Q3_K_XL CTX="$QWEN_CTX" OC_SPEC=on OC_SPEC_N=3
if serve "$LOCAL_AI/serve/serve_qwen.sh"; then
  smoke_toolcall || echo "[$(stamp)] SMOKE FAILED (qwen q3 n3)" >&2
  bench llamacpp/qwen38_q3xl_sharp_think-off pi-qwen76-q3xl-thinkoff-r1
  bench llamacpp/qwen38_q3xl_sharp_think-off pi-qwen76-q3xl-thinkoff-r2
else
  echo "[$(stamp)] qwen q3 n3 server FAILED to start" >&2
fi
unset QUANT CTX OC_SPEC OC_SPEC_N
stop_server

echo "[$(stamp)] PHASE 4b: inkling Q3 campaign (drafter off @ 212992)"
export QUANT=UD-Q3_K_XL CTX=212992 OC_SPEC=off OC_SPEC_N=3
if serve "$LOCAL_AI/serve/serve_inkling.sh"; then
  smoke_toolcall || echo "[$(stamp)] SMOKE FAILED (inkling q3)" >&2
  bench llamacpp/inkling2mini_q3xl_eff02 pi-inkling76-q3xl-eff02-r1
  bench llamacpp/inkling2mini_q3xl_eff02 pi-inkling76-q3xl-eff02-r2
  bench llamacpp/inkling2mini_q3xl_card pi-inkling76-q3xl-card-r1
  bench llamacpp/inkling2mini_q3xl_card pi-inkling76-q3xl-card-r2
else
  echo "[$(stamp)] inkling q3 server FAILED to start" >&2
fi
unset QUANT CTX OC_SPEC OC_SPEC_N
stop_server

echo "[$(stamp)] PHASE 5: inkling Q4 full DSpark sweep @ 114688"
uv run python tools/spec_sweep.py sweep --label ink-q4xl --model inkling \
  --quant UD-Q4_K_XL --ctx 114688 --effort 0.2 \
  > results/specsweep/sweep-ink-q4xl.log 2>&1 || true

echo "[$(stamp)] NIGHT3 DONE"
echo "[$(stamp)] NIGHT2 DONE (tail completed by night3)" >> results/specsweep/night2.log
