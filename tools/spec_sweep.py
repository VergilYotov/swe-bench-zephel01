#!/usr/bin/env python3
"""Speculative-drafter sweep at context load (v2 protocol) for local-ai rungs.

Full-range n sweep (none + n1..n6) with round-robin interleave and paired
per-round deltas vs the no-spec baseline, replacing the single-run sweeps
(+/-10-20% variance) behind the current serve-script defaults.

Protocol per arm-round (server restart each time; loads are page-cached):
  warmup 8-tok gen (discarded) -> 3 x 512-tok streamed gens at 70% ctx fill
  (first rep carries the prefill, TTFT reported separately; decode t/s is
  measured post-TTFT so reps 2-3 are pure cached-prefix decode), acceptance
  parsed from the serve-script log (same regex as scripts/bench/turn_sweep.py).

Modes:
  probe: ctx ladder (load + 2k-tok stress gen + VRAM headroom, stable >= 1G)
  sweep: arms x rounds, paired analysis, recommendation
  report: reprint a sweep summary from its rows.csv

usage:
  uv run python tools/spec_sweep.py probe  --model qwen3 --quant UD-Q3_K_XL \
      --ctx-list 163840,184320 --spec-n 3
  uv run python tools/spec_sweep.py sweep  --model inkling --quant UD-Q3_K_XL \
      --ctx 180224 --label ink-q3xl --effort 0.2
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
LOCAL_AI = Path("/home/freeman/proj/ai/local-ai")
LLAMA_CPP = Path("/home/freeman/proj/ai/llama.cpp-archive/corpus")
OUT_ROOT = REPO / "results" / "specsweep"
PORT = 8080
BASE = f"http://127.0.0.1:{PORT}"
VRAM_TOTAL_MIB = 24463
GPU = "GPU-7703ca1e-afbf-03bb-26a2-a815ebe2a512"

# registry: serve script + how spec/drafter arms map to env
MODELS = {
    "qwen3": {
        "script": "serve_qwen.sh",
        "spec_env": "mtp",          # OC_SPEC / OC_SPEC_N
    },
    "inkling": {
        "script": "serve_inkling.sh",
        "spec_env": "dspark",
    },
}

ACC_RE = re.compile(
    r"draft acceptance = ([\d.]+) \(\s*(\d+) accepted\s*/\s*(\d+) generated\),"
    r" mean len =\s*([\d.]+)")

TASK_INSTRUCTION = (
    "You are given source files from a C++ codebase.\n\n"
    "1) Locate where model architecture dispatch happens and name the "
    "function and file.\n"
    "2) Summarize in a short paragraph how a model gets loaded from a file "
    "to a ready context.\n\n")


# ---------------------------------------------------------------- server


def runtime() -> str:
    return "podman" if subprocess.run(["which", "podman"], capture_output=True).returncode == 0 else "docker"


def stop_server() -> None:
    subprocess.run([runtime(), "rm", "-f", "-t", "10", "llama-oc"],
                   capture_output=True)
    time.sleep(3)


def start_server(model: str, quant: str, ctx: int, spec: str, spec_n: int,
                 log_name: str) -> tuple[subprocess.Popen, Path]:
    stop_server()
    log = LOCAL_AI / ".state" / f"specsweep-{log_name}.log"
    env_full = dict(__import__("os").environ)
    env_full.update({"QUANT": quant, "CTX": str(ctx), "OC_SPEC": spec,
                     "OC_SPEC_N": str(spec_n)})
    p = subprocess.Popen(
        [str(LOCAL_AI / "serve" / MODELS[model]["script"])],
        cwd=str(LOCAL_AI), env=env_full,
        stdout=open(log, "w"), stderr=subprocess.STDOUT,
        start_new_session=True)
    return p, log


def wait_health(timeout_s: int, proc: subprocess.Popen) -> tuple[bool, str]:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if proc.poll() is not None:
            return False, "serve script exited"
        try:
            with urllib.request.urlopen(f"{BASE}/health", timeout=2) as r:
                if '"ok"' in r.read().decode():
                    return True, ""
        except Exception:
            pass
        time.sleep(5)
    return False, "health timeout"


def vram_used_mib() -> int:
    r = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        capture_output=True, text=True)
    try:
        return int(r.stdout.strip().splitlines()[0])
    except Exception:
        return -1


# ---------------------------------------------------------------- corpus


def build_corpus(token_budget: int) -> str:
    files = sorted(list((LLAMA_CPP / "src").glob("*.cpp"))
                   + list((LLAMA_CPP / "common").glob("*.cpp")))
    parts: list[str] = []
    chars = 0
    budget = int(token_budget * 3.6)  # rough first pass; calibrate() fixes
    for f in files:
        text = f.read_text(errors="replace")
        remaining = budget - chars
        if len(text) + 24 > remaining:
            # truncate the last file so total chars lands on the budget
            parts.append(f"// ==== {f.name} (truncated) ====\n"
                         + text[:max(0, remaining - 32)])
            break
        parts.append(f"// ==== {f.name} ====\n" + text)
        chars += len(text) + 24
        if chars >= budget:
            break
    return TASK_INSTRUCTION + "".join(parts)


def count_tokens(text: str) -> int:
    req = urllib.request.Request(
        f"{BASE}/tokenize", data=json.dumps({"content": text}).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        d = json.load(r)
    n = len(d["tokens"]) if isinstance(d, dict) else len(d)
    if n < 100:
        raise RuntimeError(f"/tokenize returned implausible count {n}")
    return n


_CORPUS_CACHE: dict[int, str] = {}


def get_corpus(token_target: int) -> str:
    """Corpus sized to exactly token_target on the RUNNING server's tokenizer.

    Frozen per target so every arm of a sweep measures identical KV state.
    Requires a healthy server (uses /tokenize)."""
    if token_target in _CORPUS_CACHE:
        return _CORPUS_CACHE[token_target]
    corpus = build_corpus(token_target)
    try:
        n = count_tokens(corpus)
        for _ in range(2):  # two refinement passes max
            if abs(n - token_target) / token_target <= 0.03:
                break
            corpus = build_corpus(int(token_target * token_target / n))
            n = count_tokens(corpus)
        print(f"  [corpus] target={token_target} actual={n} "
              f"({100 * n / token_target:.1f}%)", flush=True)
    except Exception as e:
        print(f"  [corpus] calibration failed ({e}); using 3.6cpt estimate",
              flush=True)
    _CORPUS_CACHE[token_target] = corpus
    return corpus


# ---------------------------------------------------------------- gens


def chat_gen(prompt: str, max_tokens: int, seed: int,
             effort: float | None, timeout_s: int) -> dict:
    body = {
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "seed": seed,
        "stream": True,
        "cache_prompt": True,
    }
    if effort is not None:
        body["chat_template_kwargs"] = {"reasoning_effort": effort}
    req = urllib.request.Request(
        f"{BASE}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"})
    t0 = time.time()
    ttft = None
    n_delta = 0
    usage = None
    with urllib.request.urlopen(req, timeout=timeout_s) as r:
        for raw in r:
            line = raw.decode(errors="replace").strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            try:
                obj = json.loads(line[6:])
            except Exception:
                continue
            if obj.get("usage"):
                usage = obj["usage"]
            ch = (obj.get("choices") or [{}])[0]
            d = ch.get("delta") or {}
            if d.get("content") or d.get("reasoning_content"):
                if ttft is None:
                    ttft = time.time() - t0
                n_delta += 1
    total = time.time() - t0
    gen_tok = (usage or {}).get("completion_tokens") or n_delta
    decode_s = max(1e-6, total - (ttft or total))
    return {
        "gen_tokens": gen_tok,
        "ttft_s": round(ttft or total, 1),
        "total_s": round(total, 1),
        "decode_tps": round(gen_tok / decode_s, 1) if gen_tok else 0.0,
    }


def acceptance_since(log: Path, offset: int) -> tuple[float, float, int]:
    """Mean acceptance + mean draft len over lines appended after offset."""
    data = log.read_text(errors="replace")
    accs, lens = [], []
    for m in ACC_RE.finditer(data[offset:]):
        accs.append(float(m.group(1)))
        lens.append(float(m.group(4)))
    if not accs:
        return 0.0, 0.0, 0
    return sum(accs) / len(accs), sum(lens) / len(lens), len(accs)


# ---------------------------------------------------------------- probe


def cmd_probe(a) -> None:
    rows = []
    for ctx in [int(x) for x in a.ctx_list.split(",")]:
        tag = f"probe-{a.model}-{a.quant}-{ctx}"
        print(f"=== probe {a.model} {a.quant} ctx={ctx} "
              f"spec={a.spec or 'off'} n={a.spec_n or '-'} ===", flush=True)
        proc, log = start_server(a.model, a.quant, ctx,
                                 a.spec or "off", a.spec_n or 3, tag)
        ok, err = wait_health(a.load_timeout, proc)
        if not ok:
            print(f"  LOAD FAIL: {err} (see {log})")
            tail = log.read_text(errors="replace").splitlines()[-6:]
            for ln in tail:
                print(f"    | {ln[:150]}")
            rows.append({"ctx": ctx, "loaded": False, "error": err})
            stop_server()
            continue
        vram_load = vram_used_mib()
        try:
            corpus = get_corpus(min(int(ctx * 0.70) - 2048, 131072))
            g = chat_gen(corpus, 2048, 42, a.effort, a.gen_timeout)
            # >=256: a terse-but-complete answer still proves load+prefill+decode
            ok_gen = g["gen_tokens"] >= 256
        except Exception as e:
            g, ok_gen = {"gen_tokens": 0, "decode_tps": 0, "total_s": 0}, False
            print(f"  GEN FAIL: {e}")
        vram_peak = vram_used_mib()
        headroom = VRAM_TOTAL_MIB - vram_peak
        stable = ok_gen and headroom >= 1024
        print(f"  load ok vram={vram_load} peak={vram_peak} headroom={headroom} "
              f"gen={g['gen_tokens']}tok {g.get('decode_tps', 0)}t/s "
              f"stable={'YES' if stable else 'NO'}")
        rows.append({"ctx": ctx, "loaded": True, "vram_load": vram_load,
                     "vram_peak": vram_peak, "headroom": headroom,
                     "gen_tokens": g["gen_tokens"],
                     "decode_tps": g["decode_tps"], "stable": stable})
        stop_server()
    out = OUT_ROOT / f"probe-{a.model}-{a.quant}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    new = not out.exists()
    with open(out, "a") as f:
        w = csv.DictWriter(f, fieldnames=[
            "ctx", "loaded", "vram_load", "vram_peak", "headroom",
            "gen_tokens", "decode_tps", "stable", "error"])
        if new:
            w.writeheader()
        for r in rows:
            w.writerow(r)
    stable_ctxs = [r["ctx"] for r in rows if r.get("stable")]
    print(f"PROBE RESULT {a.model} {a.quant}: "
          f"largest stable ctx = {max(stable_ctxs) if stable_ctxs else 'NONE'}"
          f" (rows -> {out})")


# ---------------------------------------------------------------- sweep


def run_arm_round(model, quant, ctx, arm, a) -> dict:
    tag = f"{a.label}-{arm['tag']}-r{a._round}"
    spec = "off" if arm["n"] is None else "on"
    proc, slog = start_server(model, quant, ctx, spec, arm["n"] or 0, tag)
    ok, err = wait_health(a.load_timeout, proc)
    if not ok:
        return {"arm": arm["tag"], "round": a._round, "error": f"load: {err}"}
    corpus = get_corpus(a._corpus_target)
    try:
        chat_gen(corpus, 8, 42, a.effort, 180)  # warmup, discarded
    except Exception:
        pass
    off = slog.stat().st_size
    reps = []
    for _ in range(a.reps):
        try:
            reps.append(chat_gen(corpus, a.gens, 42, a.effort, a.gen_timeout))
        except Exception as e:
            reps.append({"error": str(e)[:80], "gen_tokens": 0,
                         "decode_tps": 0.0, "ttft_s": 0, "total_s": 0})
    time.sleep(3)  # let acceptance lines flush
    acc, mlen, nlines = acceptance_since(slog, off)
    vram = vram_used_mib()
    stop_server()
    row = {"arm": arm["tag"], "round": a._round, "n_max": arm["n"] or 0,
           "tps_mean": round(sum(r["decode_tps"] for r in reps) / len(reps), 1),
           "tps_reps": "|".join(str(r["decode_tps"]) for r in reps),
           "gen_tokens": "|".join(str(r["gen_tokens"]) for r in reps),
           "ttft_first_s": reps[0]["ttft_s"],
           "accept": round(acc, 3) if nlines else "",
           "mean_draft_len": round(mlen, 2) if nlines else "",
           "vram_mib": vram,
           "error": ""}
    bad = [r for r in reps if r.get("error")]
    if bad or not reps or all(r["decode_tps"] == 0 for r in reps):
        row["error"] = "; ".join(r["error"] for r in bad if r.get("error")) or "all reps zero"
    print(f"  {arm['tag']:>5} r{a._round}: tps={row['tps_mean']:>6} "
          f"acc={row['accept']} vram={vram}"
          + (f" ERR={row['error'][:60]}" if row["error"] else ""), flush=True)
    return row


def cmd_sweep(a) -> None:
    if a.arms:
        want = [t.strip() for t in a.arms.split(",")]
        arms = [{"tag": "none", "n": None}] + [
            {"tag": f"n{i}", "n": i} for i in range(1, a.max_n + 1)]
        arms = [x for x in arms if x["tag"] in want]
    else:
        arms = [{"tag": "none", "n": None}] + [
            {"tag": f"n{i}", "n": i} for i in range(1, a.max_n + 1)]
    # cap absolute fill: decode t/s vs KV size is monotonic; 131k keeps
    # prefill (~2-3 min) affordable when ctx is very large
    a._corpus_target = min(int(a.ctx * 0.70) - 2048, 131072)
    out_dir = OUT_ROOT / a.label
    out_dir.mkdir(parents=True, exist_ok=True)
    rows_path = out_dir / "rows.csv"
    print(f"[specsweep] {a.label}: model={a.model} quant={a.quant} ctx={a.ctx} "
          f"arms=none+n1..n{a.max_n} rounds={a.rounds} reps={a.reps} "
          f"effort={a.effort}")
    rows = []
    done: set[tuple[str, int]] = set()
    if rows_path.exists():  # resume: keep valid arm-rounds from prior runs
        for r in csv.DictReader(open(rows_path)):
            r["round"] = int(r["round"])
            r["tps_mean"] = float(r["tps_mean"])
            rows.append(r)
            if not r.get("error"):
                done.add((r["arm"], r["round"]))
        print(f"[specsweep] resuming: {len(done)} valid arm-rounds kept")
    for rnd in range(1, a.rounds + 1):
        order = arms[rnd - 1:] + arms[:rnd - 1]  # rotate per round
        print(f"--- round {rnd} (order: {[x['tag'] for x in order]})", flush=True)
        for arm in order:
            if (arm["tag"], rnd) in done:
                print(f"  {arm['tag']:>5} r{rnd}: skip (already done)")
                continue
            a._round = rnd
            rows.append(run_arm_round(a.model, a.quant, a.ctx, arm, a))
            with open(rows_path, "w") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)
    summarize(rows, out_dir)


def summarize(rows, out_dir) -> None:
    by_arm = {}
    for r in rows:
        if not r.get("error"):
            by_arm.setdefault(r["arm"], []).append(r)
    none_tps = {r["round"]: r["tps_mean"] for r in by_arm.get("none", [])}

    def spread(vals):
        return round((max(vals) - min(vals)) / 2, 1) if len(vals) > 1 else 0.0

    lines = ["| arm | tps mean +/-spread | paired speedup per round | accept | vram |",
             "|---|---|---|---|---|"]
    stats = {}
    for arm, rs in by_arm.items():
        tps = [r["tps_mean"] for r in rs]
        pairs = []
        for r in rs:
            base = none_tps.get(r["round"])
            if base and arm != "none":
                pairs.append(round(r["tps_mean"] / base, 3))
        accs = [float(r["accept"]) for r in rs if r["accept"] not in ("", None)]
        stats[arm] = {"mean": round(sum(tps) / len(tps), 1), "spread": spread(tps),
                      "pairs": pairs}
        lines.append(
            f"| {arm} | {stats[arm]['mean']} +/-{stats[arm]['spread']} "
            f"| {' '.join(str(p) for p in pairs) or '-'} "
            f"| {round(sum(accs)/len(accs), 3) if accs else '-'} "
            f"| {rs[-1]['vram_mib']} |")
    # decision: drafting off unless some arm beats none by >=10% every
    # round; then best mean paired speedup, shallowest within 5% of the
    # best (cheaper VRAM -> more ctx headroom)
    cands = []
    for arm, st in stats.items():
        if arm == "none" or not st["pairs"]:
            continue
        if all(p >= 1.10 for p in st["pairs"]):
            cands.append((arm, sum(st["pairs"]) / len(st["pairs"])))
    if not cands:
        rec = "none"
    else:
        best = max(c for _, c in cands)
        within = [a for a, c in cands if c >= best * 0.95]
        rec = sorted(within, key=lambda a: int(a[1:]) if a[1:].isdigit() else 0)[0]
    lines.append("")
    lines.append(f"Recommendation: **{rec}** "
                 "(best mean paired speedup vs none, shallowest within 5% "
                 "of the best; none unless it clears 1.10x every round)")
    report = out_dir / "summary.md"
    report.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"[specsweep] summary -> {report}")


def cmd_report(a) -> None:
    rows = list(csv.DictReader(open(OUT_ROOT / a.label / "rows.csv")))
    for r in rows:
        r["round"] = int(r["round"])
        r["tps_mean"] = float(r["tps_mean"])
    summarize(rows, OUT_ROOT / a.label)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("probe")
    p.add_argument("--model", required=True, choices=list(MODELS))
    p.add_argument("--quant", required=True)
    p.add_argument("--ctx-list", required=True)
    p.add_argument("--spec", default=None, help="on = drafter on during probe")
    p.add_argument("--spec-n", type=int, default=None)
    p.add_argument("--effort", type=float, default=None)
    p.add_argument("--load-timeout", type=int, default=900)
    p.add_argument("--gen-timeout", type=int, default=900)

    p = sub.add_parser("sweep")
    p.add_argument("--label", required=True)
    p.add_argument("--model", required=True, choices=list(MODELS))
    p.add_argument("--quant", required=True)
    p.add_argument("--ctx", type=int, required=True)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--gens", type=int, default=512)
    p.add_argument("--max-n", type=int, default=6)
    p.add_argument("--arms", default=None,
                   help="comma tag subset, e.g. none,n3 (default: none+n1..max-n)")
    p.add_argument("--effort", type=float, default=None)
    p.add_argument("--load-timeout", type=int, default=900)
    p.add_argument("--gen-timeout", type=int, default=900)
    p.set_defaults(func=cmd_sweep)

    p = sub.add_parser("report")
    p.add_argument("--label", required=True)
    p.set_defaults(func=cmd_report)

    a = ap.parse_args()
    if a.cmd == "probe":
        cmd_probe(a)
    else:
        a.func(a)


if __name__ == "__main__":
    main()
