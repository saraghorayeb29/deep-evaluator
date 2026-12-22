"""Judging driver: run one arm over a schedule, one subprocess per scheduled judgment.

    python -m experiments.evaluator.run_schedule full <schedule.json> <out_dir> [--workers 10] [--limit N]
    python -m experiments.evaluator.run_schedule a1   <schedule.json> <out_dir>
    python -m experiments.evaluator.run_schedule a3   <schedule.json> <out_dir>

``full`` is the frozen Deep Evaluator; ``a3`` is the same judge with
``--diff-only-attribution``; ``a1`` is the single-call arm. Protocol facts
(three judgments per pair, orders, seed, consensus rule) live in the schedule
file; the driver never aggregates. Slots with an existing ``comparison_verdict.json``
are skipped so a relaunch resumes; a partial slot directory stops that slot.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
FULL_JUDGE = REPO / "experiments" / "evaluator" / "codex_full_trace_judge.py"
A1 = REPO / "experiments" / "ablations" / "a1_llm_judge_not_agent.py"
DEFAULT_CODEX_BIN = "codex"


def _env() -> dict:
    env = os.environ.copy()
    env.setdefault("JUDGE_GATEWAY_BASE_URL", "http://127.0.0.1:18080/openai/v1")
    env.setdefault("JUDGE_GATEWAY_KEY", "local-gateway-placeholder")
    env["PYTHONPATH"] = str(REPO)
    return env


def slot_dir(out: Path, slot: dict) -> Path:
    return out / slot["feature"] / slot["task_id"] / f"slot{slot['slot']}"


def _claim(dest: Path) -> bool:
    """True if this slot should run; False if a comparison verdict already exists. Raises on a partial directory."""
    if (dest / "comparison_verdict.json").is_file():
        return False
    if dest.exists() and any(dest.iterdir()):
        raise RuntimeError(f"partial slot directory requires inspection: {dest}")
    dest.mkdir(parents=True, exist_ok=True)
    return True


def _run(cmd: list[str], dest: Path) -> int:
    with (dest / "driver.log").open("w") as log:
        return subprocess.run(cmd, cwd=REPO, env=_env(), stdout=log, stderr=subprocess.STDOUT).returncode


def run_full(slot: dict, out: Path, *, codex_bin: str, timeout: int, diff_only_attribution: bool = False, revise_after_attribution: bool = False) -> int:
    dest = slot_dir(out, slot)
    if not _claim(dest):
        return 0
    cmd = [sys.executable, str(FULL_JUDGE), "--run-a", slot["run_a"], "--run-b", slot["run_b"], "--codex-bin", codex_bin,
           "--output-dir", str(dest), "--worktree-a", slot["worktree_a"], "--worktree-b", slot["worktree_b"],
           "--timeout", str(timeout)]
    if slot["order"] == "ba":
        cmd.append("--flip-orientation")
    if diff_only_attribution:
        cmd.append("--diff-only-attribution")
    if revise_after_attribution:
        cmd.append("--revise-after-attribution")
    return _run(cmd, dest)


def run_a1(slot: dict, out: Path, *, timeout: int) -> int:
    dest = slot_dir(out, slot)
    if not _claim(dest):
        return 0
    cmd = [sys.executable, str(A1), "--run-a", slot["run_a"], "--run-b", slot["run_b"], "--output-dir", str(dest),
           "--timeout", str(timeout)]
    if slot["order"] == "ba":
        cmd.append("--flip-orientation")
    return _run(cmd, dest)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run one judging arm over a schedule file.")
    ap.add_argument("arm", choices=["full", "a1", "a3", "full-revise"], help="full-revise: --revise-after-attribution")
    ap.add_argument("schedule", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--codex-bin", default=DEFAULT_CODEX_BIN, help="full and a3")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--timeout", type=int, default=1800)
    a = ap.parse_args(argv)

    out = a.out.resolve()  # children run with cwd=REPO; a relative out dir would land in the repo
    slots = sorted(json.loads(a.schedule.read_text())["slots_list"], key=lambda s: s["launch_index"])
    if a.limit:
        slots = slots[: a.limit]
    out.mkdir(parents=True, exist_ok=True)

    def job(slot: dict) -> int:
        if a.arm == "a1":
            return run_a1(slot, out, timeout=a.timeout)
        return run_full(slot, out, codex_bin=a.codex_bin, timeout=a.timeout, diff_only_attribution=(a.arm == "a3"), revise_after_attribution=(a.arm == "full-revise"))

    failures: list[str] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:
        futures = {pool.submit(job, s): s for s in slots}
        for f in concurrent.futures.as_completed(futures):
            s = futures[f]
            try:
                code = f.result()
            except Exception as error:  # noqa: BLE001  one slot's failure never stops the others
                print("ERROR", s["pair"], f"slot{s['slot']}", repr(error), flush=True)
                failures.append(f"{s['pair']}/slot{s['slot']}: {error}")
                continue
            print(s["pair"], f"slot{s['slot']}", code, flush=True)
            if code:
                failures.append(f"{s['pair']}/slot{s['slot']}: exit {code}")
    (out / "driver-summary.json").write_text(json.dumps({"arm": a.arm, "schedule": str(a.schedule), "slots": len(slots), "failures": failures}, indent=2) + "\n")
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
