#!/usr/bin/env python3
"""opencode agent x llmbench tasks — アグエンティック評価ハーネス (Tier B).

type: openai の「素の補完」とは異なり、opencode が実際にワークディレクトリで
ツール (read/edit/bash) を回してマルチターンで解く様子を測る。

タスクごとの流れ:
  1. buggy_code をワークディレクトリへコピー (tests は渡さない=隠しテスト)
  2. `opencode run --dir <ws> --auto -m <model>` をヘッドレス実行
     (OPENCODE_CONFIG で local/opencode/config.jsonc を差し込み)
  3. 終了後に tests をコピーして llmbench.sandbox.run_tests で採点
     (llmbench 本家と同じ `pytest tests -q -x` プロトコル)

usage:
  uv run python tools/oc_bench.py --label b0-baseline
  uv run python tools/oc_bench.py --label b1-t02 --temp 0.2
  uv run python tools/oc_bench.py --label b3-agents --temp 0.2   # instructions は config 側
  uv run python tools/oc_bench.py --ids t001,t041 --label smoke
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from llmbench.sandbox import cleanup, run_tests  # noqa: E402
from llmbench.tasks import load_tasks  # noqa: E402

DEFAULT_CONFIG = "/home/freeman/proj/ai/local-ai/config/qwen.jsonc"
TASKS_ROOT = REPO / "tasks"
LEDGERS = ["tasks.jsonl", "tasks_l6.jsonl"]

# 16問のストラタム (難易度別。台帳順で等間隔に抽出する)
STRATA = [("hard", 5), ("expert", 5), ("frontier", 2), ("architect", 4)]


def default_subset() -> list[str]:
    tasks = load_tasks(TASKS_ROOT, ledgers=LEDGERS)
    by_diff: dict[str, list[str]] = defaultdict(list)
    for t in tasks:
        by_diff[t.difficulty].append(t.task_id)
    picked: list[str] = []
    for diff, n in STRATA:
        pool = by_diff.get(diff, [])
        if not pool:
            continue
        step = max(1, len(pool) // n)
        picked.extend(pool[i] for i in range(0, len(pool), step)[:n])
    return picked


def strip_jsonc(text: str) -> str:
    try:
        json.loads(text)
        return text
    except (json.JSONDecodeError, ValueError):
        pass
    out: list[str] = []
    in_str = False
    esc = False
    for line in text.splitlines():
        buf: list[str] = []
        i = 0
        while i < len(line):
            ch = line[i]
            if in_str:
                buf.append(ch)
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                i += 1
                continue
            if ch == '"':
                in_str = True
                buf.append(ch)
                i += 1
                continue
            if ch == "/" and line[i : i + 2] == "//":
                break
            buf.append(ch)
            i += 1
        out.append("".join(buf))
        in_str = False
    return "\n".join(out)


def load_config(path: Path) -> dict:
    return json.loads(strip_jsonc(path.read_text(encoding="utf-8")))


def make_variant(
    base: dict,
    cfg_dir: Path,
    temp: float | None,
    options: dict | None,
    instructions: bool,
    model_id: str,
) -> Path:
    cfg = copy.deepcopy(base)
    if not instructions:
        cfg.pop("instructions", None)
    models = cfg["provider"]["llamacpp"]["models"]
    if model_id not in models:
        raise SystemExit(f"model id {model_id!r} not in config")
    merged = dict(options or {})
    if temp is not None:
        merged["temperature"] = temp
    if merged:
        models[model_id].setdefault("options", {}).update(merged)
    cfg_dir.mkdir(parents=True, exist_ok=True)
    p = cfg_dir / "cell_config.jsonc"
    p.write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    return p


def parse_events(stdout: str) -> list[dict]:
    """--format json のイベントを NDJSON / 配列の両方で吸収する."""
    events: list[dict] = []
    dec = json.JSONDecoder()
    for line in stdout.splitlines():
        s = line.strip()
        if not s.startswith(("{", "[")):
            continue
        try:
            obj = json.loads(s)
            if isinstance(obj, list):
                events.extend(o for o in obj if isinstance(o, dict))
            elif isinstance(obj, dict):
                events.append(obj)
        except (json.JSONDecodeError, ValueError):
            idx = s.find("{")
            while idx != -1:
                try:
                    obj, _ = dec.raw_decode(s, idx)
                    if isinstance(obj, dict):
                        events.append(obj)
                    break
                except (json.JSONDecodeError, ValueError):
                    idx = s.find("{", idx + 1)
    return events


def summarize(events: list[dict]) -> dict:
    """--format json イベント (NDJSON) から指標を集計する.

    イベント型: step-start / tool / text / step-finish。
    step-finish.part.tokens = {total, input, output, reasoning, cache{write,read}}。
    """
    tool_calls = 0
    turns = 0
    tool_errors = 0
    tok_in = tok_out = tok_cache = 0
    last_reason = ""
    texts: list[str] = []
    for ev in events:
        part = ev.get("part") or {}
        if not isinstance(part, dict):
            continue
        pt = part.get("type")
        if pt == "step-start":
            turns += 1
        elif pt == "tool":
            tool_calls += 1
            st = part.get("state") or {}
            if st.get("status") not in (None, "completed", "pending"):
                tool_errors += 1
        elif pt == "text":
            texts.append(part.get("text") or "")
        elif pt == "step-finish":
            tok = part.get("tokens") or {}
            tok_in += int(tok.get("input") or 0)
            tok_out += int(tok.get("output") or 0)
            cache = tok.get("cache") or {}
            tok_cache += int(cache.get("read") or 0)
            last_reason = part.get("reason") or last_reason
    return {
        "turns": turns,
        "tool_calls": tool_calls,
        "tool_errors": tool_errors,
        "tokens_in": tok_in,
        "tokens_out": tok_out,
        "tokens_cache_read": tok_cache,
        "stop_reason": last_reason,
        "final_text": "\n".join(texts).strip(),
    }


def run_one(task, args, cfg_path: Path, art_dir: Path, work_root: Path) -> dict:
    ws = Path(tempfile.mkdtemp(prefix=f"{task.task_id}_", dir=work_root))
    shutil.copytree(task.dir / "buggy_code", ws, dirs_exist_ok=True)
    issue_txt = f"BUG REPORT\n{task.issue(args.lang)}\n\n"
    if args.two_phase:
        build_model = args.build_model or args.model
        phases = [
            (args.plan_model, issue_txt +
             "The buggy Python source is in this directory. Analyze the bug "
             "and write a concise fix plan to a file named PLAN.md. "
             "Do not change any code."),
            (build_model,
             "Implement the fix described in PLAN.md in this directory. "
             "Edit the code in place."),
        ]
    else:
        prompt = issue_txt + \
            "The buggy Python source is in this directory. Fix it in place."
        if args.prompt_suffix:
            prompt = f"{prompt}\n\n{args.prompt_suffix}"
        phases = [(args.model, prompt)]

    env = {**os.environ, "OPENCODE_CONFIG": str(cfg_path)}
    art_dir.mkdir(parents=True, exist_ok=True)
    wall = 0.0
    error = ""
    events: list[dict] = []
    session_id = None
    for pi, (pmodel, pprompt) in enumerate(phases, 1):
        # opencode v2.3.2: no --dir flag (Popen cwd=ws sets the project);
        # --archived keeps bench sessions out of interactive session lists;
        # --standalone = private server per invocation, so OPENCODE_CONFIG
        # is actually read (the shared background service caches its config)
        # and the user's MCP servers never leak into bench runs
        cmd = ["opencode", "run", "--standalone", "--auto", "--format", "json",
               "--archived", "-m", pmodel]
        if pi > 1 and session_id:
            # same-session continuation: build phase sees the plan turn
            # (interactive plan -> Tab -> build workflow)
            cmd += ["-s", session_id]
        cmd.append(pprompt)
        t0 = time.monotonic()
        raw_lines: list[str] = []
        err_lines: list[str] = []
        turns = [0]
        done = threading.Event()
        truncation = ""

        def _reader():
            for line in proc.stdout:
                raw_lines.append(line)
                if '"step-start"' in line:
                    turns[0] += 1
            done.set()

        def _err_reader():
            for line in proc.stderr:
                err_lines.append(line)

        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            cwd=str(ws), env=env, start_new_session=True,
        )
        rt = threading.Thread(target=_reader, daemon=True)
        et = threading.Thread(target=_err_reader, daemon=True)
        rt.start(); et.start()

        deadline = t0 + args.timeout
        while not done.is_set():
            if time.monotonic() > deadline:
                truncation = f"phase{pi} timeout after {args.timeout}s; "
                break
            if args.max_turns and turns[0] >= args.max_turns:
                truncation = f"phase{pi} turn cap {args.max_turns} reached; "
                break
            done.wait(0.5)
        if truncation:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                proc.kill()
        done.wait(30)
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
        raw = "".join(raw_lines)
        err_out = "".join(err_lines)
        ev = parse_events(raw)
        if truncation:
            error += truncation
        elif proc.returncode not in (0, None):
            error += f"phase{pi} exit {proc.returncode}: {err_out[-300:]}; "
        events.extend(ev)
        if session_id is None:
            for e in ev:
                if e.get("sessionID"):
                    session_id = e["sessionID"]
                    break
        (art_dir / f"events-phase{pi}.jsonl").write_text(raw, encoding="utf-8")
        wall += time.monotonic() - t0

    s = summarize(events)
    (art_dir / "final.txt").write_text(s["final_text"], encoding="utf-8")

    shutil.copytree(task.dir / "tests", ws / "tests", dirs_exist_ok=True)
    tr = run_tests(ws, timeout=args.test_timeout)
    (art_dir / "test_output.txt").write_text(
        tr.stdout + "\n--- stderr ---\n" + tr.stderr, encoding="utf-8"
    )
    if not args.keep:
        cleanup(ws)
    return {
        "task_id": task.task_id,
        "difficulty": task.difficulty,
        "title": task.title,
        "resolved": tr.passed,
        "test_passed": tr.passed,
        "timed_out": tr.timed_out,
        "agent_wall_s": round(wall, 1),
        "agent_error": error,
        "turns": s["turns"],
        "tool_calls": s["tool_calls"],
        "tool_errors": s["tool_errors"],
        "tokens_in": s["tokens_in"],
        "tokens_out": s["tokens_out"],
        "tokens_cache_read": s["tokens_cache_read"],
        "stop_reason": s["stop_reason"],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", default="llamacpp/qwen38_q4xl_sharp_think-off")
    ap.add_argument("--label", required=True)
    ap.add_argument("--ids", help="comma-separated task ids (default: stratified 16)")
    ap.add_argument("--tasks", type=int, default=16, help="stratified subset size")
    ap.add_argument("--lang", default="en", choices=["en", "ja"])
    ap.add_argument("--temp", type=float, default=None,
                    help="override temperature via a variant OPENCODE_CONFIG")
    ap.add_argument("--options", default=None,
                    help="JSON object merged into the model's options "
                         "(e.g. '{\"temperature\":0.2,\"topP\":0.8}')")
    ap.add_argument("--prompt-suffix", default=None,
                    help="appended to each task prompt (e.g. muse strength steering)")
    ap.add_argument("--ledgers", default=None,
                    help="comma-separated ledger files (default: tasks.jsonl,tasks_l6.jsonl)")
    ap.add_argument("--two-phase", action="store_true",
                    help="plan/build split in ONE session (opencode -s "
                         "continuation): --plan-model plans, --build-model "
                         "implements, sharing context")
    ap.add_argument("--plan-model", default="llamacpp/qwen38_q4xl_sharp_think-xhigh")
    ap.add_argument("--build-model", default=None,
                    help="two-phase build model (default: --model)")
    ap.add_argument("--no-instructions", action="store_true",
                    help="drop curated AGENTS.md from the variant config")
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    ap.add_argument("--timeout", type=int, default=900, help="per-phase agent timeout (s)")
    ap.add_argument("--max-turns", type=int, default=40,
                    help="per-phase agent turn cap (0 = off; kills loop pathologies)")
    ap.add_argument("--test-timeout", type=int, default=120)
    ap.add_argument("--out", default=str(REPO / "results" / "ocbench"))
    ap.add_argument("--work-root", default="/tmp/opencode/ocbench")
    ap.add_argument("--keep", action="store_true", help="keep workdirs for inspection")
    args = ap.parse_args()

    ids = args.ids.split(",") if args.ids else None
    if ids is None:
        ids = default_subset()[: args.tasks]
    ledgers = args.ledgers.split(",") if args.ledgers else LEDGERS
    tasks = load_tasks(TASKS_ROOT, only=ids, ledgers=ledgers)
    print(f"[ocbench] {len(tasks)} tasks: {', '.join(t.task_id for t in tasks)}")

    base_cfg = load_config(Path(args.config))
    model_id = args.model.split("/", 1)[1]
    cell_dir = Path(args.work_root) / "cells" / args.label
    extra_opts = json.loads(args.options) if args.options else None
    needs_variant = bool(
        args.temp is not None or args.no_instructions or extra_opts
    )
    cfg_path = (
        make_variant(
            base_cfg, cell_dir, args.temp, extra_opts,
            not args.no_instructions, model_id,
        )
        if needs_variant else Path(args.config)
    )
    print(f"[ocbench] OPENCODE_CONFIG={cfg_path}"
          + (f" temp={args.temp}" if args.temp is not None else "")
          + (f" options={extra_opts}" if extra_opts else "")
          + (" instructions=off" if args.no_instructions else ""))

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = Path(args.out) / f"{stamp}_{args.label}"
    work_root = Path(args.work_root) / "ws"
    work_root.mkdir(parents=True, exist_ok=True)

    rows = []
    for i, task in enumerate(tasks, 1):
        print(f"== [{i}/{len(tasks)}] {task.task_id} {task.difficulty} "
              f"{task.title} ...", flush=True)
        row = run_one(task, args, cfg_path, run_dir / task.task_id, work_root)
        mark = "PASS" if row["resolved"] else "FAIL"
        print(f"   {mark} wall={row['agent_wall_s']}s turns={row['turns']} "
              f"tools={row['tool_calls']}"
              + (f" ERR={row['agent_error']}" if row["agent_error"] else ""),
              flush=True)
        rows.append(row)

    n = len(rows)
    res_n = sum(1 for r in rows if r["resolved"])
    summary = {
        "label": args.label,
        "model": args.model,
        "temperature": args.temp,
        "instructions": not args.no_instructions,
        "config": str(cfg_path),
        "n_tasks": n,
        "resolved": res_n,
        "resolved_rate": round(res_n / n, 4) if n else 0.0,
        "agent_wall_total_s": round(sum(r["agent_wall_s"] for r in rows), 1),
        "avg_turns": round(sum(r["turns"] for r in rows) / n, 2) if n else 0,
        "avg_tool_calls": round(sum(r["tool_calls"] for r in rows) / n, 2) if n else 0,
        "errors": sum(1 for r in rows if r["agent_error"]),
        "rows": rows,
    }
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir.parent / f"{stamp}_{args.label}_results.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    csv_path = Path(args.out) / "summary.csv"
    new_file = not csv_path.exists()
    with csv_path.open("a", newline="") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(["stamp", "label", "model", "temp", "instructions",
                        "tasks", "resolved", "rate", "wall_s", "avg_turns",
                        "avg_tools", "errors"])
        w.writerow([stamp, args.label, args.model, args.temp,
                    not args.no_instructions, n, res_n,
                    summary["resolved_rate"], summary["agent_wall_total_s"],
                    summary["avg_turns"], summary["avg_tool_calls"],
                    summary["errors"]])

    lines = [
        f"# ocbench: {args.label} ({stamp})",
        f"- model: `{args.model}` temp={args.temp} "
        f"instructions={'on' if not args.no_instructions else 'off'}",
        f"- resolved: **{res_n}/{n}** ({summary['resolved_rate']*100:.1f}%)  "
        f"wall: {summary['agent_wall_total_s']}s  "
        f"avg turns: {summary['avg_turns']}  "
        f"avg tools: {summary['avg_tool_calls']}  errors: {summary['errors']}",
        "",
        "| task | diff | resolved | wall_s | turns | tools | note |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        note = r["agent_error"] or ("timeout" if r["timed_out"] else "")
        lines.append(
            f"| {r['task_id']} | {r['difficulty']} | "
            f"{'yes' if r['resolved'] else 'no'} | {r['agent_wall_s']} | "
            f"{r['turns']} | {r['tool_calls']} | {note} |"
        )
    (run_dir.parent / f"{stamp}_{args.label}_report.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print(f"[ocbench] resolved {res_n}/{n} -> {run_dir.parent}")


if __name__ == "__main__":
    main()
