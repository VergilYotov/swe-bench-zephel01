#!/usr/bin/env bash
# oc_glm_twophase.sh - two-stage (plan -> build) ocbench runs for the Z.ai
# GLM Coding Plan models on challenge-8. Pure API: no llama-server/podman.
#
# Per arm (one per model, plan and build both on the same model):
#   phase 1: model reads the issue, writes PLAN.md, touches no code
#   phase 2: same opencode session continues (-s), implements PLAN.md
#
# Config: local-ai/config/zai.jsonc (GLM_API_KEY from the hermes zai
# profile; AGENTS.md instructions via absolute path - note the legacy
# qwen.jsonc "AGENTS.md" relative entry never resolved in bench workspaces).
#
# usage:
#   tools/oc_glm_twophase.sh             # smoke task + both arms
#   SMOKE=off tools/oc_glm_twophase.sh   # both arms only
#   ARMS="glm-5.3" tools/oc_glm_twophase.sh  # single arm
#
# outputs: results/ocbench/<label>_report.md + _results.json, appended
# summary.csv rows
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
KEY_FILE="/home/freeman/proj/ai/hermes/data/profiles/zai/.env"
CONFIG="/home/freeman/proj/ai/local-ai/config/zai.jsonc"
BASE_URL="https://api.z.ai/api/coding/paas/v4"
IDS="t064,t069,t085,t093,t102,t103,t105,t046"
LEDGERS="tasks.jsonl,tasks_l6.jsonl,tasks_l7.jsonl"

cd "$REPO"

export GLM_API_KEY="$(sed -n 's/^GLM_API_KEY=//p' "$KEY_FILE" 2>/dev/null | head -1)"
[[ -n "${GLM_API_KEY:-}" ]] || { echo "oc_glm_twophase: no GLM_API_KEY in $KEY_FILE" >&2; exit 1; }

echo "oc_glm_twophase: endpoint smoke (auth + tool parsing)"
resp=$(curl -s --max-time 120 "$BASE_URL/chat/completions" \
  -H "Authorization: Bearer $GLM_API_KEY" -H 'Content-Type: application/json' \
  -d '{"model":"glm-5.3-flash","messages":[{"role":"user","content":"What is the weather in Paris? Use the tool."}],"max_tokens":2000,"tools":[{"type":"function","function":{"name":"get_weather","description":"Get current weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}]}')
echo "$resp" | python3 -c "import json,sys; m=json.load(sys.stdin)['choices'][0]['message']; tc=m.get('tool_calls') or []; assert tc and tc[0]['function']['name']=='get_weather', 'smoke: no tool_calls'; print('smoke: tool_calls ok')"

run_arm() {  # $1 = zai model id, $2 = label
  echo "oc_glm_twophase: two-phase arm $1 (challenge-8)"
  uv run python tools/oc_bench.py --config "$CONFIG" \
    --two-phase --model "zai/$1" --plan-model "zai/$1" --build-model "zai/$1" \
    --label "$2" --ids "$IDS" --ledgers "$LEDGERS"
}

if [[ "${SMOKE:-on}" == on ]]; then
  echo "oc_glm_twophase: t064 two-phase smoke (glm-5.3-flash)"
  uv run python tools/oc_bench.py --config "$CONFIG" \
    --two-phase --model zai/glm-5.3-flash --plan-model zai/glm-5.3-flash \
    --build-model zai/glm-5.3-flash --label oc-glm53flash-2p-smoke \
    --ids t064 --ledgers "$LEDGERS"
fi

for arm in ${ARMS:-glm-5.3-flash glm-5.3}; do
  case "$arm" in
    glm-5.3-flash) run_arm "$arm" oc-glm53flash-2p-r1 ;;
    glm-5.3)       run_arm "$arm" oc-glm53-2p-r1 ;;
    *) echo "arm must be glm-5.3-flash|glm-5.3" >&2; exit 2 ;;
  esac
done

echo "oc_glm_twophase: done. Rows appended to results/ocbench/summary.csv:"
tail -n 2 results/ocbench/summary.csv 2>/dev/null || true
