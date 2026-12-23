#!/usr/bin/env bash
# pi_night1_q4.sh - Q4 GPU work while Q3 downloads run: inkling eff02-r3
# (noise-floor repeat) + card r1/r2 (the two Q4 card points, 76 tasks each)
# on the running inkling Q4 server. Stops the server at the end.
#
# usage: tools/pi_night1_q4.sh          (server must be healthy on :8080)
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"

run() {
  local model="$1" label="$2"
  echo "[$(date +%H:%M:%S)] pi_bench $label ($model)"
  uv run python tools/pi_bench.py --label "$label" --model "$model" --ids all
}

run llamacpp/inkling2mini_q4xl_eff02 pi-inkling76-eff02-r3
run llamacpp/inkling2mini_q4xl_card pi-inkling76-card-r1
run llamacpp/inkling2mini_q4xl_card pi-inkling76-card-r2

echo "[$(date +%H:%M:%S)] night1 done - stopping server"
(podman rm -f -t 10 llama-oc >/dev/null 2>&1 || docker rm -f llama-oc >/dev/null 2>&1) || true
echo "NIGHT1 DONE"
