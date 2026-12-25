#!/usr/bin/env bash
# pi_ablit_ab.sh - abliterated vs original weights: 76 tasks per arm, split into
# 4 shards that run at once on the server's 4 slots. Arms run one after another.
# usage: tools/pi_ablit_ab.sh <round> <rung:model-id[:thinking]>...
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
SOC=../local-ai/bin/soc; R="$1"; shift
trap '$SOC stop >/dev/null 2>&1' EXIT
mapfile -t IDS < <(cat tasks/tasks.jsonl tasks/tasks_l6.jsonl tasks/tasks_l7.jsonl | jq -r .task_id)
for arm in "$@"; do
  IFS=: read -r rung model think <<<"$arm"
  $SOC serve "$rung" >/dev/null 2>&1 || { echo "$rung r$R: SERVER FAILED"; continue; }
  t0=$SECONDS; pids=()
  for s in 0 1 2 3; do
    ids=$(for ((i=s; i<${#IDS[@]}; i+=4)); do echo "${IDS[i]}"; done | paste -sd,)
    # real-memory cap per shard: agent-written repros can balloon
    systemd-run --user --scope -q -p MemoryMax=5G -p MemorySwapMax=0 -p OOMPolicy=continue \
      uv run python tools/pi_bench.py --label "ablit-$rung-r$R-s$((s+1))" --model "llamacpp/$model" \
      ${think:+--thinking "$think"} --ids "$ids" >"../local-ai/.state/ablit-$rung-r$R-s$((s+1)).log" 2>&1 & pids+=($!)
  done
  wait "${pids[@]}"
  echo "$rung r$R: $(cat ../local-ai/.state/ablit-$rung-r$R-s?.log | grep -c '^   PASS') pass, $(cat ../local-ai/.state/ablit-$rung-r$R-s?.log | grep -c '^   FAIL') fail, elapsed $((SECONDS-t0))s, free VRAM $(nvidia-smi --query-gpu=memory.free --format=csv,noheader)"
  for p in "a Python LRU cache with TTL and unit tests" "a thread-safe token bucket rate limiter in Python" "a Python arithmetic expression parser and evaluator" "a Python CLI merging overlapping date ranges from CSV"; do
    curl -s localhost:8080/v1/chat/completions -H 'Content-Type: application/json' -d "{\"model\":\"$model\",\"messages\":[{\"role\":\"user\",\"content\":\"Write $p.\"}],\"max_tokens\":800}" | jq -c '.timings|[.predicted_per_second,.draft_n_accepted/.draft_n]'
  done | jq -sc '{solo_tps:(map(.[0])|add/length|round),draft_accept:(map(.[1])|add/length*100|round)}'
done
