#!/usr/bin/env python3
"""mini-swe-agent adapter for the local llmbench task set.

Runs minisweagent's DefaultAgent (bash-only loop, direct litellm -> local
llama.cpp server) on the same tasks/grading as tools/oc_bench.py, without
opencode in the loop.

usage:
  uv run python tools/mswe_bench.py --label mswe-fast --ids t064,t069,... [--temperature 0.7]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
for p in (str(REPO), str(REPO / "tools")):
    if p not in sys.path:
        sys.path.insert(0, p)

from llmbench.sandbox import cleanup, run_tests  # noqa: E402
from llmbench.tasks import load_tasks  # noqa: E402
from oc_bench import LEDGERS, TASKS_ROOT  # noqa: E402

from minisweagent.agents.default import DefaultAgent  # noqa: E402
from minisweagent.environments.local import LocalEnvironment  # noqa: E402
from minisweagent.models.litellm_model import LitellmModel  # noqa: E402

SYSTEM_TEMPLATE = """You are a helpful assistant that can interact with a computer shell to solve programming tasks."""

INSTANCE_TEMPLATE = """<bug_report>
{{ task }}
</bug_report>

<instructions>
The buggy Python source is in this directory (your working directory). Fix it in place so the hidden tests pass.

Rules:
- MODIFY: regular source files in the working directory. DO NOT MODIFY: tests, pyproject/setup/config files.
- Issue at least one bash command per response, see the result, then issue the next. Multiple independent commands per response are allowed.
- Non-interactive only: use -y / -f flags, pipe pagers to cat.
- If a command's output was too long and got truncated, re-run it with head, tail, grep, or nl to see the relevant slice.

Recommended workflow:
1. Locate and read the relevant code (grep before read).
2. Reproduce the failing behavior with a tiny script; if the task touches an existing API or format, capture the old behavior before changing it.
3. Edit the code in place to fix it.
4. Re-run your reproduction to verify.
5. When the fix is verified, submit (see below). Do not keep polishing.

Submission: run exactly `echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT` when done and verified. You cannot continue after it.
</instructions>"""

OBSERVATION_TEMPLATE = """{% if output.exception_info -%}
<exception>{{output.exception_info}}</exception>
{% endif -%}
<returncode>{{output.returncode}}</returncode>
{% if output.output | length < 10000 -%}
<output>
{{ output.output -}}
</output>
{%- else -%}
<warning>
The output of your last command was too long.
Please try a different command that produces less output.
If you're looking at a file you can try use head, tail or sed to view a smaller number of lines selectively.
</warning>
{%- set elided_chars = output.output | length - 10000 -%}
<output_head>
{{ output.output[:5000] }}
</output_head>
<elided_chars>
{{ elided_chars }} characters elided
</elided_chars>
<output_tail>
{{ output.output[-5000:] }}
</output_tail>
{%- endif %}"""

FORMAT_ERROR_TEMPLATE = """{% if finish_reason is defined and finish_reason == "length" -%}
Your previous response reached the output token limit before you produced a tool call, so it was cut off. Respond more concisely and finish with exactly one bash tool call.
{%- else -%}
Tool call error:

<error>
{{error}}
</error>

Every response needs to use the 'bash' tool at least once to execute commands.
Call the bash tool with your command as the argument:
- Tool: bash
- Arguments: {"command": "your_command_here"}

If you have completed the task, run exactly `echo COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT`.
{%- endif %}"""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--label", required=True)
    ap.add_argument("--model-name", default="openai/qwen38-local",
                    help="litellm model string (openai/ prefix -> OpenAI-compatible endpoint)")
    ap.add_argument("--api-base", default="http://127.0.0.1:8080/v1")
    ap.add_argument("--api-key", default="sk-noop")
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--step-limit", type=int, default=40)
    ap.add_argument("--timeout", type=int, default=420, help="per-task wall limit (s)")
    ap.add_argument("--test-timeout", type=int, default=120)
    ap.add_argument("--ids", help="comma-separated task ids")
    ap.add_argument("--lang", default="en", choices=["en", "ja"])
    ap.add_argument("--ledgers", default=None)
    ap.add_argument("--out", default=str(REPO / "results" / "mswe"))
    args = ap.parse_args()

    ids = args.ids.split(",") if args.ids else None
    ledgers = args.ledgers.split(",") if args.ledgers else ["tasks.jsonl", "tasks_l6.jsonl", "tasks_l7.jsonl"]
    tasks = load_tasks(TASKS_ROOT, only=ids, ledgers=ledgers)
    print(f"[mswe] {len(tasks)} tasks: {', '.join(t.task_id for t in tasks)}")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    run_dir = out_dir / f"{stamp}_{args.label}"
    run_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    t_start = time.monotonic()
    for i, task in enumerate(tasks, 1):
        print(f"== [{i}/{len(tasks)}] {task.task_id} {task.title} ...", flush=True)
        ws_root = run_dir / "ws"
        ws_root.mkdir(exist_ok=True)
        ws = Path(tempfile.mkdtemp(prefix=f"{task.task_id}_", dir=ws_root))
        shutil.copytree(task.dir / "buggy_code", ws, dirs_exist_ok=True)
        art = run_dir / "artifacts" / task.task_id
        art.mkdir(parents=True, exist_ok=True)

        env = LocalEnvironment(cwd=str(ws), timeout=60,
                               env={"PAGER": "cat", "MANPAGER": "cat", "LESS": "-R",
                                    "PIP_PROGRESS_BAR": "off", "TQDM_DISABLE": "1"})
        model = LitellmModel(
            model_name=args.model_name,
            model_kwargs={"base_url": args.api_base, "api_key": args.api_key,
                          "temperature": args.temperature},
            cost_tracking="ignore_errors",
            observation_template=OBSERVATION_TEMPLATE,
            format_error_template=FORMAT_ERROR_TEMPLATE,
        )
        t0 = time.monotonic()
        agent = DefaultAgent(model, env,
                             system_template=SYSTEM_TEMPLATE,
                             instance_template=INSTANCE_TEMPLATE,
                             step_limit=args.step_limit,
                             cost_limit=0.0,
                             wall_time_limit_seconds=args.timeout,
                             max_consecutive_format_errors=3,
                             output_path=art / "trajectory.json")
        exit_status = ""
        try:
            result = agent.run(task.issue(args.lang))
            exit_status = result.get("exit_status", "")
        except Exception as e:  # noqa: BLE001 - harness must survive agent crashes
            exit_status = f"CRASH: {type(e).__name__}: {e}"
            print(f"   agent crash: {exit_status}")
        wall = time.monotonic() - t0

        shutil.copytree(task.dir / "tests", ws / "tests", dirs_exist_ok=True)
        tr = run_tests(ws, timeout=args.test_timeout)
        (art / "test_output.txt").write_text(tr.stdout + "\n--- stderr ---\n" + tr.stderr)
        if not ws.exists():
            pass
        rows.append({
            "task_id": task.task_id, "difficulty": task.difficulty, "title": task.title,
            "resolved": tr.passed, "test_passed": tr.passed, "timed_out": tr.timed_out,
            "agent_wall_s": round(wall, 1), "agent_error": exit_status,
            "turns": agent.n_calls,
            "tool_calls": sum(1 for e in agent.messages if e.get("role") == "assistant"),
        })
        cleanup(ws)
        print(f"   {'PASS' if tr.passed else 'FAIL'} wall={wall:.1f}s turns={agent.n_calls} exit={exit_status}")

    n_res = sum(1 for r in rows if r["resolved"])
    result = {
        "label": args.label, "model": args.model_name, "n_tasks": len(rows),
        "resolved": n_res, "resolved_rate": n_res / max(len(rows), 1),
        "agent_wall_total_s": round(sum(r["agent_wall_s"] for r in rows), 1),
        "avg_turns": round(sum(r["turns"] for r in rows) / max(len(rows), 1), 2),
        "rows": rows,
    }
    (run_dir / f"{stamp}_{args.label}_results.json").write_text(json.dumps(result, indent=2))
    print(f"[mswe] resolved {n_res}/{len(rows)} -> {run_dir}")


if __name__ == "__main__":
    main()
