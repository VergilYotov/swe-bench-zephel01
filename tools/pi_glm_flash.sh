#!/usr/bin/env bash
# pi_glm_flash.sh - pibench run against a Z.ai GLM Coding Plan model
# (default glm-5.3-flash; any zai models.json entry via PI_MODEL/PI_LABEL).
# Pure API: no llama-server/podman, GPU stays free. Mirrors
# the local A/B wrappers minus the serving part:
#
#   1. preflight: GLM_API_KEY + one chat/tool-call smoke against the remote
#      endpoint (fails fast on auth or tool-parsing regressions)
#   2. t064 smoke task through pi_bench.py
#   3. full challenge-8 run (same AGENTS.md/timeouts/turn cap as the
#      qwen/gemma rows -> directly comparable)
#
# Model sampling parameters are untouched: the endpoint defaults apply
# (thinking on for flash).
#
# usage:
#   tools/pi_glm_flash.sh                       # glm-5.3-flash: smoke + challenge-8
#   SMOKE=off tools/pi_glm_flash.sh             # challenge-8 only
#   PI_MODEL=glm-5.3 PI_LABEL=pi-glm53 \
#       tools/pi_glm_flash.sh                   # any other zai model entry
#
# outputs: results/pibench/<label>_report.md + _results.json, appended
# summary.csv rows
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
KEY_FILE="/home/freeman/proj/ai/hermes/data/profiles/zai/.env"
BASE_URL="https://api.z.ai/api/coding/paas/v4"
MODEL="${PI_MODEL:-glm-5.3-flash}"
LABEL="${PI_LABEL:-pi-glm53flash}"

cd "$REPO"

key="$(sed -n 's/^GLM_API_KEY=//p' "$KEY_FILE" 2>/dev/null | head -1)"
if [[ -z "$key" && -n "${GLM_API_KEY:-}" ]]; then key="$GLM_API_KEY"; fi
[[ -n "$key" ]] || { echo "pi_glm_flash: no GLM_API_KEY (env or $KEY_FILE)" >&2; exit 1; }

echo "pi_glm_flash: endpoint smoke (auth + tool parsing)"
resp=$(curl -s --max-time 120 "$BASE_URL/chat/completions" \
  -H "Authorization: Bearer $key" -H 'Content-Type: application/json' \
  -d '{"model":"'"$MODEL"'","messages":[{"role":"user","content":"What is the weather in Paris? Use the tool."}],"max_tokens":2000,"tools":[{"type":"function","function":{"name":"get_weather","description":"Get current weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}]}')
# max_tokens 2000: thinking is on by default, a 600 budget can starve the
# tool call on this model family
echo "$resp" | python3 -c "import json,sys; m=json.load(sys.stdin)['choices'][0]['message']; tc=m.get('tool_calls') or []; assert tc and tc[0]['function']['name']=='get_weather', 'smoke: no tool_calls'; print('smoke: tool_calls ok')"

if [[ "${SMOKE:-on}" == on ]]; then
  echo "pi_glm_flash: t064 smoke task ($MODEL)"
  uv run python tools/pi_bench.py --label "$LABEL-smoke" \
      --model "zai/$MODEL" --ids t064
fi

echo "pi_glm_flash: challenge-8 run ($MODEL)"
uv run python tools/pi_bench.py --label "$LABEL-r1" \
    --model "zai/$MODEL"

echo "pi_glm_flash: done. Rows appended to results/pibench/summary.csv:"
tail -n 2 results/pibench/summary.csv 2>/dev/null || true
