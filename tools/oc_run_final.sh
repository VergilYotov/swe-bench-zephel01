#!/usr/bin/env bash
# opencode run wrapper for llmbench (type: cli, Tier A).
# `opencode run --format json` のイベントから最終アシスタントテキストだけを
# stdout に出す (llmbench の patch パーサに渡すため)。引数は opencode run へ透過。
set -euo pipefail
opencode run --format json "$@" | python3 -c '
import json, sys
texts = []
for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    try:
        ev = json.loads(line)
    except (json.JSONDecodeError, ValueError):
        continue
    part = ev.get("part") or {}
    if isinstance(part, dict) and part.get("type") == "text":
        texts.append(part.get("text") or "")
sys.stdout.write("\n".join(texts))
'
