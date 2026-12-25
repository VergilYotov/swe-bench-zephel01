#!/usr/bin/env python3
"""pi coding agent x llmbench tasks — agentic eval harness (pi port of oc_bench).

Same protocol as tools/oc_bench.py, but the agent is the `pi` coding agent
(badlogic/earendil pi-coding-agent) instead of opencode:

  1. buggy_code -> workdir (tests stay hidden), AGENTS.md copied in for
     instruction parity with the opencode config's instructions: ["AGENTS.md"]
  2. `pi --print --mode json --no-session ...` headless in the workdir
     (PI_CODING_AGENT_DIR points at a bench-scoped home so the global
     ~/.pi/agent is never touched; the llamacpp provider comes from a
     generated models.json)
  3. tests copied in afterwards, graded with llmbench.sandbox.run_tests
     (identical `pytest tests -q -x` protocol as oc_bench/llmbench)

usage:
  uv run python tools/pi_bench.py --label pi-smoke --ids t064
  uv run python tools/pi_bench.py --label pi-qwen-r1 \
      --model llamacpp/qwen38_q4xl_sharp_think-off
"""

from __future__ import annotations

import argparse
import csv
import json
import os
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

from llmbench.sandbox import TestResult, cleanup, run_tests  # noqa: E402,F401
from llmbench.tasks import load_tasks  # noqa: E402

TASKS_ROOT = REPO / "tasks"
# challenge 8: 7x L7 grandmaster + 1x L6 architect (oc_retry.sh default set)
CHALLENGE_IDS = "t064,t069,t085,t093,t102,t103,t105,t046"
LEDGERS = ["tasks.jsonl", "tasks_l6.jsonl", "tasks_l7.jsonl"]

DEFAULT_AGENTS_MD = "/home/freeman/proj/ai/local-ai/config/AGENTS.md"

# llamacpp provider entries mirror the local-ai opencode configs 1:1
# (qwen.jsonc / inkling.jsonc winners). samplingParams are omitted: the
# serve scripts already pin card sampling server-side, and the baseline
# opencode entries sent nothing either.
MODELS_JSON = {
    "providers": {
        "llamacpp": {
            "name": "llama.cpp local",
            "baseUrl": "http://127.0.0.1:8080/v1",
            "apiKey": "sk-noop",
            "api": "openai-completions",
            "models": [
                {
                    "id": "qwen38_q4xl_sharp_think-off",
                    "name": "Qwen3.8-27B Sharp think-off",
                    "contextWindow": 163840,
                    "maxTokens": 8192,
                    "compat": {"maxTokensField": "max_tokens"},
                },
                {
                    "id": "qwen38_q4xl_sharp_think-off-Huihui",
                    "name": "Qwen3.8-27B huihui-abliterated Sharp think-off",
                    "contextWindow": 163840,
                    "maxTokens": 8192,
                    "compat": {"maxTokensField": "max_tokens"},
                },
                {
                    "id": "qwen38_q4km_sharp_think-off-Orca",
                    "name": "Qwen3.8-27B orcarouter-Uncensored Q4_K_M Sharp think-off",
                    "contextWindow": 131072,
                    "maxTokens": 8192,
                    "compat": {"maxTokensField": "max_tokens"},
                },
                {
                    "id": "qwen38_q4km_sharp_think-off-Atomic",
                    "name": "Qwen3.8-27B AtomicChat-Uncensored AD-Q4_K_M Sharp think-off",
                    "contextWindow": 131072,
                    "maxTokens": 8192,
                    "compat": {"maxTokensField": "max_tokens"},
                },
                {
                    "id": "qwen38_q4km_stock_think-Orca",
                    "name": "Qwen3.8-27B orcarouter-Uncensored Q4_K_M stock card settings",
                    "reasoning": True,
                    "contextWindow": 32768,
                    "maxTokens": 32768,
                    "compat": {"maxTokensField": "max_tokens"},
                },
                {
                    "id": "qwen38_q4km_stock_think-Atomic",
                    "name": "Qwen3.8-27B AtomicChat-Uncensored AD-Q4_K_M stock card settings",
                    "reasoning": True,
                    "contextWindow": 32768,
                    "maxTokens": 32768,
                    "compat": {"maxTokensField": "max_tokens"},
                },
                {
                    "id": "qwen38_q4xl_lora-sharp_think-off",
                    "name": "Qwen3.8-27B Sharp + pi-LoRA think-off",
                    "contextWindow": 163840,
                    "maxTokens": 8192,
                    "compat": {"maxTokensField": "max_tokens"},
                },
                {
                    "id": "qwen38_q4xl_lora_think-off",
                    "name": "Qwen3.8-27B stock + pi-LoRA think-off",
                    "contextWindow": 163840,
                    "maxTokens": 8192,
                    "compat": {"maxTokensField": "max_tokens"},
                },
                {
                    "id": "qwen38_q4xl_stock_think-off",
                    "name": "Qwen3.8-27B stock template think-off",
                    "contextWindow": 163840,
                    "maxTokens": 8192,
                    "compat": {"maxTokensField": "max_tokens"},
                },
                {
                    "id": "qwen38_q4xl_sharp_think",
                    "name": "Qwen3.8-27B Sharp think",
                    "reasoning": True,
                    "contextWindow": 163840,
                    "maxTokens": 32768,
                    "compat": {"maxTokensField": "max_tokens"},
                },
                {
                    "id": "qwen38_q4xl_sharp_think-Huihui",
                    "name": "Qwen3.8-27B huihui-abliterated Sharp think",
                    "reasoning": True,
                    "contextWindow": 163840,
                    "maxTokens": 32768,
                    "compat": {"maxTokensField": "max_tokens"},
                },
                {
                    "id": "qwen38_q4xl_stock_think",
                    "name": "Qwen3.8-27B stock template think",
                    "reasoning": True,
                    "contextWindow": 163840,
                    "maxTokens": 32768,
                    "compat": {"maxTokensField": "max_tokens"},
                },
                {
                    "id": "g26b_q4xl_think",
                    "name": "Gemma-4-26B-A4B-it think",
                    "reasoning": True,
                    "contextWindow": 262144,
                    "maxTokens": 32768,
                    "compat": {"maxTokensField": "max_tokens"},
                },
                {
                    "id": "muse30_q4xl",
                    "name": "Muse-Glimmer-30B",
                    "contextWindow": 131072,
                    "maxTokens": 32768,
                    "compat": {"maxTokensField": "max_tokens"},
                },
                {
                    "id": "qwen4_iq4xs",
                    "name": "Qwen4-35B-A3B UD-IQ4_XS (effort via --thinking)",
                    "reasoning": True,
                    "contextWindow": 131072,
                    "maxTokens": 32768,
                    "thinkingLevelMap": {
                        "minimal": None, "low": "low", "medium": None,
                        "high": "high", "xhigh": "xhigh", "max": None,
                    },
                    "compat": {
                        "maxTokensField": "max_tokens",
                        "thinkingFormat": "chat-template",
                        "chatTemplateKwargs": {"reasoning_effort": {
                            "$var": "thinking.effort", "omitWhenOff": True}},
                    },
                },
                {
                    "id": "muse15_q4xl",
                    "name": "Muse-Glimmer-1.5-30B (effort via --thinking)",
                    "reasoning": True,
                    "contextWindow": 131072,
                    "maxTokens": 32768,
                    "thinkingLevelMap": {
                        "minimal": None, "low": "low", "medium": "medium",
                        "high": "high", "xhigh": "xhigh", "max": None,
                    },
                    "compat": {
                        "maxTokensField": "max_tokens",
                        "thinkingFormat": "chat-template",
                        "chatTemplateKwargs": {"reasoning_effort": {
                            "$var": "thinking.effort", "omitWhenOff": True}},
                    },
                },
                {
                    "id": "inkling2mini_q4xl_eff02",
                    "name": "Inkling-2-Mini effort 0.2",
                    "reasoning": True,
                    "contextWindow": 81920,
                    "maxTokens": 16384,
                    "compat": {
                        "maxTokensField": "max_tokens",
                        "thinkingFormat": "chat-template",
                        "chatTemplateKwargs": {"reasoning_effort": 0.2},
                    },
                },
                {
                    "id": "inkling2mini_q4xl_card",
                    "name": "Inkling-2-Mini card (template default effort 0.9)",
                    "reasoning": True,
                    "contextWindow": 81920,
                    "maxTokens": 16384,
                    "compat": {
                        "maxTokensField": "max_tokens",
                        "thinkingFormat": "chat-template",
                    },
                },
                {
                    "id": "qwen38_q3xl_sharp",
                    "name": "Qwen3.8-27B Q3_K_XL Sharp think-off @262k",
                    "contextWindow": 262144,
                    "maxTokens": 8192,
                    "compat": {"maxTokensField": "max_tokens"},
                },
                {
                    "id": "inkling2mini_q3xl_eff02",
                    "name": "Inkling-2-Mini Q3_K_XL effort 0.2",
                    "reasoning": True,
                    "contextWindow": 81920,
                    "maxTokens": 16384,
                    "compat": {
                        "maxTokensField": "max_tokens",
                        "thinkingFormat": "chat-template",
                        "chatTemplateKwargs": {"reasoning_effort": 0.2},
                    },
                },
                {
                    "id": "inkling2mini_q3xl",
                    "name": "Inkling-2-Mini Q3_K_XL @212k card (effort 0.9)",
                    "reasoning": True,
                    "contextWindow": 81920,
                    "maxTokens": 16384,
                    "compat": {
                        "maxTokensField": "max_tokens",
                        "thinkingFormat": "chat-template",
                    },
                },
            ],
        },
        # zai (GLM Coding Plan) remote endpoint: OpenAI-compatible, no local
        # llama-server. apiKey "sk-noop" is replaced at runtime by
        # make_pi_home() from GLM_API_KEY (env or the hermes zai profile).
        # samplingParams omitted on purpose: endpoint/model defaults apply
        # (thinking on for flash; reasoning flag lets pi parse it).
        "zai": {
            "name": "Z.ai GLM Coding Plan",
            "baseUrl": "https://api.z.ai/api/coding/paas/v4",
            "apiKey": "sk-noop",
            "api": "openai-completions",
            "models": [
                {
                    "id": "glm-5.3-flash",
                    "name": "GLM-5.3 Flash",
                    "reasoning": True,
                    "contextWindow": 131072,
                    "maxTokens": 32768,
                    "compat": {"maxTokensField": "max_tokens"},
                },
                {
                    "id": "glm-5.3",
                    "name": "GLM-5.3",
                    "reasoning": True,
                    "contextWindow": 131072,
                    "maxTokens": 32768,
                    "compat": {"maxTokensField": "max_tokens"},
                },
            ],
        },
    }
}


# other builds of the same models: settings cloned from the original's entry, so only the
# weights differ
_MODELS = MODELS_JSON["providers"]["llamacpp"]["models"]
for _new, _base in [
    ("inkling2mini-huihui_q4xl_eff02", "inkling2mini_q4xl_eff02"),
    ("inkling2mini-orca_mix16_eff02", "inkling2mini_q4xl_eff02"),
    ("muse15-orca_mix18", "muse15_q4xl"),
    ("qwen4-huihui_iq4xs", "qwen4_iq4xs"),
    ("qwen4_basalt", "qwen4_iq4xs"),
    ("inkling2mini_basalt", "inkling2mini_q4xl_eff02"),
    ("inkling2mini-huihui_basalt", "inkling2mini_q4xl_eff02"),
    ("inkling2mini-gsq_basalt", "inkling2mini_q4xl_eff02"),
    ("inkling2mini-gsq_iq3s_eff02", "inkling2mini_q4xl_eff02"),
    ("muse15-gsq_iq3s", "muse15_q4xl"),
    ("qwen4-gsq_q3k", "qwen4_iq4xs"),
    ("muse15_basalt", "muse15_q4xl"),
    ("qwen38_basalt", "qwen38_q4xl_sharp_think-off"),
]:
    _entry = next(m for m in _MODELS if m["id"] == _base)
    _MODELS.append({**_entry, "id": _new, "name": f"{_entry['name']} [{_new}]"})
# the pack's own template thinks by default, the llama.cpp rung's does not
_MODELS[-1]["reasoning"] = True
_MODELS[-1]["compat"] = {"maxTokensField": "max_tokens", "thinkingFormat": "chat-template",
                         "chatTemplateKwargs": {"enable_thinking": False}}
# level name instead of 0.2: Basalt documents names (low = 0.2) and whole numbers 1-100 only
for _id in ("inkling2mini_basalt", "inkling2mini-huihui_basalt", "inkling2mini-gsq_basalt"):
    next(m for m in _MODELS if m["id"] == _id)["compat"] = {
        "maxTokensField": "max_tokens", "thinkingFormat": "chat-template",
        "chatTemplateKwargs": {"reasoning_effort": "low"}}


def default_subset() -> list[str]:
    tasks = load_tasks(TASKS_ROOT, ledgers=LEDGERS)
    by_diff: dict[str, list[str]] = defaultdict(list)
    for t in tasks:
        by_diff[t.difficulty].append(t.task_id)
    picked: list[str] = []
    for diff, n in [("hard", 5), ("expert", 5), ("frontier", 2), ("architect", 4)]:
        pool = by_diff.get(diff, [])
        if not pool:
            continue
        step = max(1, len(pool) // n)
        picked.extend(pool[i] for i in range(0, len(pool), step)[:n])
    return picked


def _kill_ws_squatters(ws) -> None:
    """SIGKILL every process whose cwd is inside the task workspace.

    Agents on the concurrency/deadlock tasks (t085 et al.) leave deadlocked
    repro scripts running in the background; they hold locks/ports and keep
    pytest's output pipes open, which is what hangs the bench."""
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit():
            continue
        try:
            if os.readlink(proc / "cwd") == str(ws):
                os.kill(int(proc.name), signal.SIGKILL)
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue


def _run_tests_hard(ws, timeout: int) -> TestResult:
    """run_tests with hard kill semantics.

    subprocess.run(timeout=...) only kills the direct pytest child and then
    waits forever for pipes held by orphaned grandchildren -> bench hang.
    Here pytest gets its own session and the WHOLE group is SIGKILLed on
    expiry; if pipes are still held, they are abandoned, never awaited."""
    cmd = [
        sys.executable, "-m", "pytest", "tests",
        "-q", "--no-header", "-x", "--timeout-method=thread",
        "-p", "no:cacheprovider",
    ]
    try:
        import pytest_timeout  # noqa: F401
    except ImportError:
        cmd = [c for c in cmd if c != "--timeout-method=thread"]
    env = {"PYTHONPATH": str(ws), "PATH": "/usr/bin:/bin:/usr/local/bin"}
    try:
        p = subprocess.Popen(
            cmd, cwd=ws, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, start_new_session=True, env=env,
        )
    except Exception as exc:  # noqa: BLE001
        return TestResult(passed=False, returncode=-1,
                          stdout=f"pytest launch failed: {exc}", stderr="")
    try:
        out, err = p.communicate(timeout=timeout)
        return TestResult(passed=p.returncode == 0, returncode=p.returncode,
                          stdout=out[-4000:], stderr=err[-2000:])
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(p.pid), signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            p.kill()
        try:
            out, err = p.communicate(timeout=10)
            out, err = out or "", err or ""
        except Exception:  # noqa: BLE001  # pipes still held: abandon them
            out, err = "", ""
            for stream in (p.stdout, p.stderr):
                try:
                    stream.close()
                except Exception:  # noqa: BLE001
                    pass
        return TestResult(passed=False, returncode=-1,
                          stdout=out[-2000:], stderr=err[-2000:])


def pi_version(pi_bin: str) -> str:
    try:
        out = subprocess.run([pi_bin, "--version"], capture_output=True,
                             text=True, timeout=30)
        return (out.stdout or out.stderr).strip().splitlines()[-1].strip()
    except Exception as exc:  # noqa: BLE001
        return f"unknown ({exc})"


def server_props(provider: str = "llamacpp") -> dict:
    """Best-effort record of the inference backend (for the report)."""
    import urllib.request

    if provider != "llamacpp":
        return {"endpoint": MODELS_JSON["providers"][provider]["baseUrl"]}
    try:
        with urllib.request.urlopen("http://127.0.0.1:8080/props", timeout=3) as r:
            d = json.load(r)
        return {"model_path": d.get("model_path"),
                "n_ctx": (d.get("default_generation_settings") or {})
                .get("n_ctx")}
    except Exception as exc:  # noqa: BLE001
        return {"error": str(exc)}


ZAI_KEY_FILES = [
    Path("/home/freeman/proj/ai/hermes/data/profiles/zai/.env"),
    Path("/home/freeman/proj/ai/hermes/data/.env"),
]


def load_zai_api_key() -> str | None:
    """GLM_API_KEY from env, else the first hermes .env that has it."""
    key = os.environ.get("GLM_API_KEY", "").strip()
    if key:
        return key
    for f in ZAI_KEY_FILES:
        try:
            for line in f.read_text(encoding="utf-8").splitlines():
                if line.startswith("GLM_API_KEY=") and line[12:].strip():
                    return line[12:].strip()
        except OSError:
            continue
    return None


def make_pi_home(pi_home: Path) -> Path:
    pi_home.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(json.dumps(MODELS_JSON))  # copy before key injection
    key = load_zai_api_key()
    if cfg["providers"].get("zai") and key:
        cfg["providers"]["zai"]["apiKey"] = key
    (pi_home / "models.json").write_text(
        json.dumps(cfg, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    os.chmod(pi_home / "models.json", 0o600)  # may carry the real API key
    return pi_home


def parse_line(line: str) -> dict | None:
    s = line.strip()
    if not s.startswith("{"):
        return None
    try:
        obj = json.loads(s)
    except (json.JSONDecodeError, ValueError):
        return None
    return obj if isinstance(obj, dict) else None


def summarize(events: list[dict]) -> dict:
    """Aggregate pi --mode json events.

    Relevant: message_start/message_end (per message, assistant carries
    usage {input, output, cacheRead, cacheWrite} + stopReason + content),
    tool_execution_start/end (tool calls), auto_retry_* (transient errors).
    """
    turns = 0
    tool_calls = 0
    tool_errors = 0
    tok_in = tok_out = tok_cache = 0
    last_reason = ""
    final_text = ""
    retries = 0
    for ev in events:
        et = ev.get("type")
        if et == "message_end":
            msg = ev.get("message") or {}
            if msg.get("role") != "assistant":
                continue
            turns += 1
            usage = msg.get("usage") or {}
            tok_in += int(usage.get("input") or 0)
            tok_out += int(usage.get("output") or 0)
            tok_cache += int(usage.get("cacheRead") or 0)
            last_reason = msg.get("stopReason") or last_reason
            texts = [c.get("text") or "" for c in (msg.get("content") or [])
                     if isinstance(c, dict) and c.get("type") == "text"]
            if texts:
                final_text = "\n".join(t for t in texts if t)
        elif et == "tool_execution_start":
            tool_calls += 1
        elif et == "tool_execution_end":
            res = ev.get("result")
            # tool_result blocks carry an isError flag on failure
            content = (res or {}).get("content") if isinstance(res, dict) else None
            if isinstance(content, list) and any(
                isinstance(c, dict) and c.get("isError") for c in content
            ):
                tool_errors += 1
        elif et == "auto_retry_start":
            retries += 1
    return {
        "turns": turns,
        "tool_calls": tool_calls,
        "tool_errors": tool_errors,
        "tokens_in": tok_in,
        "tokens_out": tok_out,
        "tokens_cache_read": tok_cache,
        "auto_retries": retries,
        "stop_reason": last_reason,
        "final_text": final_text,
    }


def run_one(task, args, pi_home: Path, art_dir: Path, work_root: Path) -> dict:
    ws = Path(tempfile.mkdtemp(prefix=f"{task.task_id}_", dir=work_root))
    shutil.copytree(task.dir / "buggy_code", ws, dirs_exist_ok=True)
    if args.agents:
        shutil.copy2(args.agents, ws / "AGENTS.md")

    issue_txt = f"BUG REPORT\n{task.issue(args.lang)}\n\n"
    prompt = issue_txt + "The buggy Python source is in this directory. Fix it in place."
    if args.prompt_suffix:
        prompt = f"{prompt}\n\n{args.prompt_suffix}"

    env = {**os.environ, "PI_CODING_AGENT_DIR": str(pi_home), "PI_OFFLINE": "1"}
    art_dir.mkdir(parents=True, exist_ok=True)

    model_id = args.model.split("/", 1)[1]
    cmd = [
        args.pi_bin,
        "--print", "--mode", "json",
        "--no-session",
        "--no-extensions", "--no-mcp", "--no-skills",
        "--no-themes", "--no-prompt-templates",
        "--approve",
        "--provider", args.model.split("/", 1)[0],
        "--model", model_id,
        *(["--thinking", args.thinking] if args.thinking else []),
        *[x for e in args.extension for x in ("-e", e)],
        prompt,
    ]

    t0 = time.monotonic()
    raw_lines: list[str] = []
    err_lines: list[str] = []
    turns = [0]
    done = threading.Event()
    truncation = ""

    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        cwd=str(ws), env=env, start_new_session=True,
    )

    def _reader():
        try:
            for line in proc.stdout:
                raw_lines.append(line)
                ev = parse_line(line)
                if (ev and ev.get("type") == "message_end"
                        and (ev.get("message") or {}).get("role") == "assistant"):
                    turns[0] += 1
        except ValueError:
            pass  # stream force-closed by the timeout watchdog: expected
        done.set()

    def _err_reader():
        try:
            for line in proc.stderr:
                err_lines.append(line)
        except ValueError:
            pass  # stream force-closed by the timeout watchdog: expected

    rt = threading.Thread(target=_reader, daemon=True)
    et = threading.Thread(target=_err_reader, daemon=True)
    rt.start(); et.start()

    deadline = t0 + args.timeout
    while not done.is_set():
        if time.monotonic() > deadline:
            truncation = f"timeout after {args.timeout}s; "
            break
        if args.max_turns and turns[0] >= args.max_turns:
            truncation = f"turn cap {args.max_turns} reached; "
            break
        done.wait(0.5)
    if truncation:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            proc.kill()
    # force-EOF stuck reader threads (orphaned grandchildren can hold the
    # pipes open past the killpg): closing the streams unblocks the readers
    for stream in (proc.stdout, proc.stderr):
        try:
            stream.close()
        except Exception:  # noqa: BLE001
            pass
    rt.join(5)
    et.join(5)
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            proc.kill()
    raw = "".join(raw_lines)
    err_out = "".join(err_lines)
    events = [ev for line in raw_lines if (ev := parse_line(line))]
    error = truncation
    if not truncation and proc.returncode not in (0, None):
        error += f"exit {proc.returncode}: {err_out[-300:]}; "
    wall = time.monotonic() - t0

    (art_dir / "events.jsonl").write_text(raw, encoding="utf-8")
    s = summarize(events)
    (art_dir / "final.txt").write_text(s["final_text"], encoding="utf-8")
    if err_out:
        (art_dir / "stderr.txt").write_text(err_out, encoding="utf-8")

    _kill_ws_squatters(ws)
    shutil.copytree(task.dir / "tests", ws / "tests", dirs_exist_ok=True)
    tr = _run_tests_hard(ws, timeout=args.test_timeout)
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
        "auto_retries": s["auto_retries"],
        "stop_reason": s["stop_reason"],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", default="llamacpp/qwen38_q4xl_sharp_think-off")
    ap.add_argument("--label", required=True)
    ap.add_argument("--ids", default=CHALLENGE_IDS,
                    help=f"comma-separated task ids (default: challenge 8)")
    ap.add_argument("--lang", default="en", choices=["en", "ja"])
    ap.add_argument("--pi-bin", default="pi")
    ap.add_argument("--agents", default=DEFAULT_AGENTS_MD,
                    help="AGENTS.md copied into each workspace "
                         "('' disables = --no-instructions parity)")
    ap.add_argument("--prompt-suffix", default=None)
    ap.add_argument("--extension", action="append", default=[],
                    help="extension file passed to pi with -e (repeatable)")
    ap.add_argument("--thinking", default=None,
                    help="pi --thinking level (default: pi's own default)")
    ap.add_argument("--ledgers", default=None,
                    help=f"comma-separated ledger files (default: {','.join(LEDGERS)})")
    ap.add_argument("--timeout", type=int, default=420, help="per-task agent timeout (s)")
    ap.add_argument("--max-turns", type=int, default=40,
                    help="per-task agent turn cap (0 = off; kills loop pathologies)")
    ap.add_argument("--test-timeout", type=int, default=120)
    ap.add_argument("--out", default=str(REPO / "results" / "pibench"))
    ap.add_argument("--work-root", default="/tmp/opencode/pibench")
    ap.add_argument("--keep", action="store_true", help="keep workdirs for inspection")
    args = ap.parse_args()

    ids = [i for i in args.ids.split(",") if i] if args.ids != "all" else None
    ledgers = args.ledgers.split(",") if args.ledgers else LEDGERS
    tasks = load_tasks(TASKS_ROOT, only=ids, ledgers=ledgers)
    print(f"[pibench] {len(tasks)} tasks: {', '.join(t.task_id for t in tasks)}")

    prov, _, model_id = args.model.partition("/")
    provider = MODELS_JSON["providers"].get(prov)
    if provider is None:
        raise SystemExit(
            f"model must be one of "
            + ", ".join(f"{p}/<id>" for p in MODELS_JSON["providers"])
            + f", got {args.model!r}")
    if model_id not in {m["id"] for m in provider["models"]}:
        raise SystemExit(f"model id {model_id!r} not in {prov!r} pi models.json template")
    if prov == "zai" and not load_zai_api_key():
        raise SystemExit(
            f"zai provider needs GLM_API_KEY (env or {' / '.join(map(str, ZAI_KEY_FILES))})")

    work_root = Path(args.work_root)
    pi_home = make_pi_home(work_root / "pi-home")
    ws_root = work_root / "ws"
    ws_root.mkdir(parents=True, exist_ok=True)
    ver = pi_version(args.pi_bin)
    props = server_props(prov)
    print(f"[pibench] pi {ver} | PI_CODING_AGENT_DIR={pi_home} | "
          f"AGENTS.md={'on' if args.agents else 'off'} | server={props}")

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_dir = Path(args.out) / f"{stamp}_{args.label}"

    rows = []
    for i, task in enumerate(tasks, 1):
        print(f"== [{i}/{len(tasks)}] {task.task_id} {task.difficulty} "
              f"{task.title} ...", flush=True)
        row = run_one(task, args, pi_home, run_dir / task.task_id, ws_root)
        mark = "PASS" if row["resolved"] else "FAIL"
        print(f"   {mark} wall={row['agent_wall_s']}s turns={row['turns']} "
              f"tools={row['tool_calls']}"
              + (f" ERR={row['agent_error']}" if row["agent_error"] else ""),
              flush=True)
        rows.append(row)

    n = len(rows)
    res_n = sum(1 for r in rows if r["resolved"])
    ti = sum(r["tokens_in"] for r in rows)
    to = sum(r["tokens_out"] for r in rows)
    tc = sum(r["tokens_cache_read"] for r in rows)
    summary = {
        "label": args.label,
        "harness": "pi",
        "pi_version": ver,
        "model": args.model,
        "thinking": args.thinking,
        "agents_md": args.agents,
        "instructions": bool(args.agents),
        "server": props,
        "n_tasks": n,
        "resolved": res_n,
        "resolved_rate": round(res_n / n, 4) if n else 0.0,
        "agent_wall_total_s": round(sum(r["agent_wall_s"] for r in rows), 1),
        "avg_turns": round(sum(r["turns"] for r in rows) / n, 2) if n else 0,
        "avg_tool_calls": round(sum(r["tool_calls"] for r in rows) / n, 2) if n else 0,
        "tokens_in": ti,
        "tokens_out": to,
        "tokens_cache_read": tc,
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
            w.writerow(["stamp", "label", "model", "instructions", "tasks",
                        "resolved", "rate", "wall_s", "avg_turns",
                        "avg_tools", "tok_in", "tok_out", "tok_cache", "errors"])
        w.writerow([stamp, args.label, args.model, bool(args.agents), n, res_n,
                    summary["resolved_rate"], summary["agent_wall_total_s"],
                    summary["avg_turns"], summary["avg_tool_calls"],
                    ti, to, tc, summary["errors"]])

    lines = [
        f"# pibench: {args.label} ({stamp})",
        f"- harness: pi {ver} (model `{args.model}`, "
        f"instructions={'on' if args.agents else 'off'})",
        f"- server: `{props}`",
        f"- resolved: **{res_n}/{n}** ({summary['resolved_rate']*100:.1f}%)  "
        f"wall: {summary['agent_wall_total_s']}s  "
        f"avg turns: {summary['avg_turns']}  "
        f"avg tools: {summary['avg_tool_calls']}  errors: {summary['errors']}",
        f"- tokens: in={ti} out={to} cache_read={tc}",
        "",
        "| task | diff | resolved | wall_s | turns | tools | tok_in | tok_out | note |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        note = r["agent_error"] or ("timeout" if r["timed_out"] else "")
        lines.append(
            f"| {r['task_id']} | {r['difficulty']} | "
            f"{'yes' if r['resolved'] else 'no'} | {r['agent_wall_s']} | "
            f"{r['turns']} | {r['tool_calls']} | {r['tokens_in']} | "
            f"{r['tokens_out']} | {note} |"
        )
    (run_dir.parent / f"{stamp}_{args.label}_report.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print(f"[pibench] resolved {res_n}/{n} -> {run_dir.parent}")


if __name__ == "__main__":
    main()
