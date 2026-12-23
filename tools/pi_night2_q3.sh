#!/usr/bin/env bash
# pi_night2_q3.sh - Q3 campaign orchestrator: waits for night1 + downloads,
# verifies checksums, probes Q3 ctx ceilings, runs full drafter/MTP sweeps
# (v2 protocol), then the 6 x 76-task Q3 campaigns at probed ctx + winning
# drafter config. Morning overflow: inkling Q4 full sweep.
#
# usage: nohup tools/pi_night2_q3.sh > results/specsweep/night2.log 2>&1 &
set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOCAL_AI="/home/freeman/proj/ai/local-ai"
HUB="/home/freeman/models/huggingface/hub"
QWEN_DIR="$HUB/models--unsloth--Qwen3.8-27B-GGUF"
INK_DIR="$HUB/models--unsloth--Inkling-2-Mini-GGUF"
QWEN_BLOB=7b20f0679da6f5c6ec7971e241630f44fe1e123e5c99bfea90c433268b355723
INK_BLOB=f72f396d1b479b14d76346df80baa449c8b1f399653bff38fa4764b359a40048
QWEN_SIZE=13146393504
INK_SIZE=13631778016
cd "$REPO"

stamp() { date +%H:%M:%S; }

wait_marker() { # $1 file, $2 marker, $3 timeout_s
  local deadline=$((SECONDS + $3))
  while (( SECONDS < deadline )); do
    grep -q "$2" "$1" 2>/dev/null && return 0
    sleep 60
  done
  echo "[$(stamp)] TIMEOUT waiting for '$2' in $1" >&2
  return 1
}

wait_size() { # $1 file, $2 size
  local deadline=$((SECONDS + 18000))
  while (( SECONDS < deadline )); do
    [[ -f "$1" ]] && [[ "$(stat -c %s "$1" 2>/dev/null)" == "$2" ]] && return 0
    sleep 60
  done
  echo "[$(stamp)] TIMEOUT waiting for $1 ($2 bytes)" >&2
  return 1
}

stable_ctx() { # $1 = probe output file (last RESULT line wins)
  grep -oP 'largest stable ctx = \K[0-9]+' "$1" 2>/dev/null | tail -1
}

winner() { # $1 = sweep label dir
  grep -oP 'Recommendation: \*\*\K[a-z0-9]+' \
    "results/specsweep/$1/summary.md" 2>/dev/null | tail -1
}

stop_server() { podman rm -f -t 10 llama-oc >/dev/null 2>&1 || true; sleep 3; }

serve() { # $1..= script name, env via globals QWEN/INK
  (cd "$LOCAL_AI" && nohup "$@" > ".state/server-night2.log" 2>&1 &)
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

bench() { # $1 model $2 label
  echo "[$(stamp)] pi_bench $2 ($1)"
  uv run python tools/pi_bench.py --label "$2" --model "$1" --ids all || \
    echo "[$(stamp)] BENCH FAILED: $2" >&2
}

echo "[$(stamp)] night2: waiting for night1 (Q4 GPU runs)"
wait_marker results/pibench/night1.log "NIGHT1 DONE" 18000 || true
echo "[$(stamp)] night1 done (or timed out). Waiting for Q3 downloads"
wait_size "$QWEN_DIR/blobs/$QWEN_BLOB" "$QWEN_SIZE" || exit 1
wait_size "$INK_DIR/blobs/$INK_BLOB" "$INK_SIZE" || exit 1
stop_server  # night1 leaves the GPU free, but be sure

echo "[$(stamp)] verifying sha256 + linking snapshots"
echo "$QWEN_BLOB  $QWEN_DIR/blobs/$QWEN_BLOB" | sha256sum -c - || { echo "QWEN Q3 checksum MISMATCH"; exit 1; }
echo "$INK_BLOB  $INK_DIR/blobs/$INK_BLOB" | sha256sum -c - || { echo "INKLING Q3 checksum MISMATCH"; exit 1; }
ln -sf "../../blobs/$QWEN_BLOB" "$QWEN_DIR/snapshots/4af51b3542f775b0a8e4b310bfb3f17e01c306c9/Qwen3.8-27B-UD-Q3_K_XL.gguf"
ln -sf "../../blobs/$INK_BLOB" "$INK_DIR/snapshots/45fd08764f2b0bf16b03a5483a80e5c7aaec8772/Inkling-2-Mini-UD-Q3_K_XL.gguf"
echo "[$(stamp)] downloads verified + linked"

echo "[$(stamp)] PHASE 2: qwen Q3 ctx probe (spec on n3)"
if [[ -n "${QWEN_CTX_FIXED:-}" ]]; then
  QWEN_CTX="$QWEN_CTX_FIXED"
else
  uv run python tools/spec_sweep.py probe --model qwen3 --quant UD-Q3_K_XL \
    --ctx-list 184320,163840 --spec on --spec-n 3 \
    > results/specsweep/probe-qwen3-q3xl.log 2>&1 || true
  QWEN_CTX=$(stable_ctx results/specsweep/probe-qwen3-q3xl.log); QWEN_CTX=${QWEN_CTX:-163840}
fi
echo "[$(stamp)] QWEN_CTX=$QWEN_CTX"

echo "[$(stamp)] PHASE 2: inkling Q3 ctx probe (no drafter)"
if [[ -n "${INK_CTX_FIXED:-}" ]]; then
  INK_CTX="$INK_CTX_FIXED"
else
  uv run python tools/spec_sweep.py probe --model inkling --quant UD-Q3_K_XL \
    --ctx-list 147456,163840,180224,196608,212992 \
    > results/specsweep/probe-inkling-q3xl.log 2>&1 || true
  INK_CTX=$(stable_ctx results/specsweep/probe-inkling-q3xl.log); INK_CTX=${INK_CTX:-147456}
fi
echo "[$(stamp)] INK_CTX=$INK_CTX"

if [[ "$QWEN_CTX" != "163840" ]]; then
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
fi

echo "[$(stamp)] PHASE 3a: qwen Q3 full MTP sweep @ $QWEN_CTX"
uv run python tools/spec_sweep.py sweep --label qwen-q3xl --model qwen3 \
  --quant UD-Q3_K_XL --ctx "$QWEN_CTX" \
  > results/specsweep/sweep-qwen-q3xl.log 2>&1 || true
QWEN_N=$(winner qwen-q3xl); QWEN_N=${QWEN_N:-none}
echo "[$(stamp)] qwen drafter winner: $QWEN_N"
if [[ "$QWEN_N" != "none" && "$QWEN_N" != "n3" ]]; then
  echo "[$(stamp)] re-probe qwen ctx at $QWEN_N"
  uv run python tools/spec_sweep.py probe --model qwen3 --quant UD-Q3_K_XL \
    --ctx-list "$QWEN_CTX" --spec on --spec-n "${QWEN_N#n}" \
    > results/specsweep/probe-qwen3-q3xl-recheck.log 2>&1 || true
  rc=$(stable_ctx results/specsweep/probe-qwen3-q3xl-recheck.log)
  [[ -z "$rc" ]] && { QWEN_CTX=163840; echo "[$(stamp)] fallback QWEN_CTX=163840"; }
fi
QWEN_SPEC=off; [[ "$QWEN_N" != "none" ]] && QWEN_SPEC=on

# sweep at 180224, NOT INK_CTX: DSpark adds ~2G and OOMs at 212992. Fill is
# capped at 131072 either way, so the measurement point is identical; the
# campaign still uses 212992 if the winner is none (re-probe handles on-arms)
INK_SWEEP_CTX="${INK_SWEEP_CTX:-180224}"
echo "[$(stamp)] PHASE 3b: inkling Q3 full DSpark sweep @ $INK_SWEEP_CTX (eff02)"
uv run python tools/spec_sweep.py sweep --label ink-q3xl --model inkling \
  --quant UD-Q3_K_XL --ctx "$INK_SWEEP_CTX" --effort 0.2 \
  > results/specsweep/sweep-ink-q3xl.log 2>&1 || true
INK_N=$(winner ink-q3xl); INK_N=${INK_N:-none}
echo "[$(stamp)] inkling drafter winner: $INK_N"
INK_SPEC=off; [[ "$INK_N" != "none" ]] && INK_SPEC=on
if [[ "$INK_SPEC" == "on" ]]; then
  echo "[$(stamp)] re-probe inkling ctx at $INK_N"
  uv run python tools/spec_sweep.py probe --model inkling --quant UD-Q3_K_XL \
    --ctx-list "$INK_CTX" --spec on --spec-n "${INK_N#n}" \
    > results/specsweep/probe-inkling-q3xl-recheck.log 2>&1 || true
  rc=$(stable_ctx results/specsweep/probe-inkling-q3xl-recheck.log)
  if [[ -z "$rc" ]]; then
    INK_CTX=163840
    uv run python tools/spec_sweep.py probe --model inkling --quant UD-Q3_K_XL \
      --ctx-list 163840 --spec on --spec-n "${INK_N#n}" \
      > results/specsweep/probe-inkling-q3xl-recheck2.log 2>&1 || true
    rc=$(stable_ctx results/specsweep/probe-inkling-q3xl-recheck2.log)
    [[ -z "$rc" ]] && { INK_CTX=147456; INK_SPEC=off; INK_N=none; }
  fi
fi
if [[ "$INK_SPEC" == "on" ]]; then
  echo "[$(stamp)] PHASE 3c: inkling card-effort confirm (none vs $INK_N)"
  uv run python tools/spec_sweep.py sweep --label ink-q3xl-card-confirm \
    --model inkling --quant UD-Q3_K_XL --ctx "$INK_SWEEP_CTX" \
    --arms "none,$INK_N" --rounds 1 \
    > results/specsweep/sweep-ink-q3xl-card.log 2>&1 || true
fi

echo "[$(stamp)] PHASE 4a: qwen Q3 campaign (ctx=$QWEN_CTX spec=$QWEN_SPEC n=$QWEN_N)"
export QUANT=UD-Q3_K_XL CTX="$QWEN_CTX" OC_SPEC="$QWEN_SPEC" OC_SPEC_N="${QWEN_N#n}"
if serve "$LOCAL_AI/serve/serve_qwen.sh"; then
  smoke_toolcall || echo "[$(stamp)] SMOKE FAILED (qwen q3)" >&2
  bench llamacpp/qwen38_q3xl_sharp_think-off pi-qwen76-q3xl-thinkoff-r1
  bench llamacpp/qwen38_q3xl_sharp_think-off pi-qwen76-q3xl-thinkoff-r2
else
  echo "[$(stamp)] qwen q3 server FAILED to start" >&2
fi
unset QUANT CTX OC_SPEC OC_SPEC_N
stop_server

echo "[$(stamp)] PHASE 4b: inkling Q3 campaign (ctx=$INK_CTX spec=$INK_SPEC n=$INK_N)"
export QUANT=UD-Q3_K_XL CTX="$INK_CTX" OC_SPEC="$INK_SPEC" OC_SPEC_N="${INK_N#n}"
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

echo "[$(stamp)] PHASE 5 (overflow): inkling Q4 full DSpark sweep @ 114688"
# Q4: DSpark ceiling ~114688 (Nov-21 probed); 147456 OOMs the drafter
uv run python tools/spec_sweep.py sweep --label ink-q4xl --model inkling \
  --quant UD-Q4_K_XL --ctx 114688 --effort 0.2 \
  > results/specsweep/sweep-ink-q4xl.log 2>&1 || true

echo "[$(stamp)] NIGHT2 DONE"
