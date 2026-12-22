"""Outcome-blind infrastructure audit of packaged execution runs.

Reads only ``run.json``, ``raw_trace.jsonl`` and ``run.log`` of each run; never
a score or a judgment. A run with any ``infra`` signal is excluded from
judging, scoring and human review (EXPERIMENTS.md, infra gate). ``model``
signals are recorded, not excluded: a session that completed with no tool
call is a genuine outcome.

Signals:
  infra  missing_files          raw_trace.jsonl or benchmark_result.json absent
  infra  timeout                harness timeout marker in run.log, or run.json.timed_out
  infra  collector_truncation   trace records far fewer tool calls than run.log shows (log tool-call headers, not log length: a long prompt echoed into run.log is not evidence of truncation)
  infra  gateway_error          unrecovered HTTP 5xx / disconnect / transport error in run.log
  model  zero_tool_calls        clean exit, no tool call, no timeout

    python -m experiments.infra_audit <results_root> <feature>:<rep> [...]    e.g. warning:1 image:2
Writes ``<results_root>/execution/infra-audit-rep<N>-<feature>.json`` per argument.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

TOOL_CALL_TYPES = {"function_call", "custom_tool_call", "local_shell_call"}
GATEWAY_PATTERNS = [
    r"\b5\d\d\b.*(?:error|Error)", r"stream disconnected", r"Connection refused", r"connection reset", r"ECONNRESET",
    r"unexpected EOF", r"Transport error", r"error sending request", r"gateway.*error", r"context_length_exceeded",
    r"exceeded.*retry limit", r"Reconnecting",
]
RECOVERY_PATTERNS = [r"task_complete", r'"type":"task_complete"', r"tokens used", r"codex\s*$"]
TIMEOUT_MARKER = "[HARNESS] TIMEOUT"


def count_trace_tool_calls(trace: Path) -> tuple[int, int]:
    """(tool calls, lines) in a rollout; tolerant of malformed lines."""
    calls = lines = 0
    with trace.open(errors="replace") as fh:
        for line in fh:
            lines += 1
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            payload = event.get("payload") if isinstance(event.get("payload"), dict) else {}
            item = payload.get("item") if isinstance(payload.get("item"), dict) else {}
            if {event.get("type"), payload.get("type"), item.get("type")} & TOOL_CALL_TYPES:
                calls += 1
    return calls, lines


def count_log_tool_calls(log: str) -> int:
    """Conservative count of tool-call headers Codex prints in its verbose log."""
    return len(re.findall(r"^(?:exec|tool|mcp tool|command)\b", log, flags=re.M)) + len(re.findall(r'"type":\s*"function_call"', log))


def audit_run(run: Path) -> dict[str, list[str]]:
    signals: dict[str, list[str]] = {"infra": [], "model": []}
    trace, result, log_path, meta_path = run / "raw_trace.jsonl", run / "benchmark_result.json", run / "run.log", run / "run.json"
    if not trace.exists() or not result.exists():
        signals["infra"].append("missing_files")
        return signals
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    log = log_path.read_text(errors="replace") if log_path.exists() else ""

    if meta.get("timed_out") or TIMEOUT_MARKER in log:
        signals["infra"].append("timeout")

    n_trace, n_lines = count_trace_tool_calls(trace)
    n_log = count_log_tool_calls(log)
    log_lines = log.count("\n")
    if log and n_trace == 0 and n_lines <= 12 and n_log >= 5:
        signals["infra"].append(f"collector_truncation(trace_calls={n_trace},trace_lines={n_lines},log_lines={log_lines},log_calls~{n_log})")
    elif log and n_log >= 5 and n_trace <= max(1, n_log // 4):
        signals["infra"].append(f"collector_truncation(trace_calls={n_trace},log_calls~{n_log},trace_lines={n_lines})")

    hits = [p for p in GATEWAY_PATTERNS if re.search(p, log)]
    recovered = any(re.search(p, log[-4000:]) for p in RECOVERY_PATTERNS)
    if hits and not recovered and meta.get("exit_code") != 0:
        signals["infra"].append(f"gateway_error({','.join(hits)[:120]})")

    if n_trace == 0 and not signals["infra"] and meta.get("exit_code") == 0:
        signals["model"].append("zero_tool_calls")
    return signals


def audit_replicate(results_root: Path, feature: str, rep: int) -> dict:
    runs_dir = results_root / "execution" / feature / f"runs-rep{rep}"
    runs = sorted(p for p in runs_dir.glob("run_*") if p.is_dir())
    cells = {run.name: audit_run(run) for run in runs}
    return {
        "feature": feature, "rep": rep, "runs": len(runs),
        "infra_excluded": [name for name, s in cells.items() if s["infra"]],
        "model_noops": [name for name, s in cells.items() if s["model"]],
        "cells": cells,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Outcome-blind infra audit of packaged runs.")
    ap.add_argument("results_root", type=Path)
    ap.add_argument("targets", nargs="+", help="<feature>:<rep>, e.g. warning:1")
    a = ap.parse_args(argv)
    for spec in a.targets:
        feature, rep_text = spec.split(":")
        report = audit_replicate(a.results_root, feature, int(rep_text))
        out = a.results_root / "execution" / f"infra-audit-rep{rep_text}-{feature}.json"
        out.write_text(json.dumps(report, indent=1))
        print(f"{feature} rep{rep_text}: {report['runs']} runs | infra-excluded {len(report['infra_excluded'])} {report['infra_excluded']} | model no-ops {len(report['model_noops'])} {report['model_noops']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
