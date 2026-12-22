#!/usr/bin/env python3
"""Prepare, validate, or explicitly execute the frozen 20-task cohort."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
from typing import Any

from experiments.adapters.warning_visibility.score import (
    TASK_SPECS,
    build_task_prompt,
    materialize_workspace,
    score_task,
)

PAPER = Path(__file__).resolve().parents[3]
DEFAULT_FROZEN_ROOT = Path(os.environ.get("DEEP_EVALUATOR_RESULTS", Path.home() / "research/deep-evaluator-results")) / "execution/warning"
COLLECTOR = PAPER / "experiments/trace_collection/collect_trace.py"
PYTHON = Path(os.environ.get("WARNING_COHORT_PYTHON", Path.home() / "research/.review-venv/bin/python"))
CONFIG_SHA256 = "7c5be124164fbbcb9476c46c815b5358bb488a1d7f7f55aa7f56f19f547838a8"
CONDITIONS: dict[str, dict[str, str]] = {
    "warning-hidden": {
        "commit": "eca97d85598b8d19cbe55fd2bf90c7499722fb84",
        "binary": "bin/ordered-before",
        "sha256": "bf4786bcb2852ccee26aa5155a620b4631227b7d68990ed20378c3e7711a1883",
    },
    "warning-visible": {
        "commit": "957d44918d334e89473b9abad14df96f843a19aa",
        "binary": "bin/ordered-after",
        "sha256": "b0e195fb30649e10cb543848463ba10fd098e4989640300c0d9b2a308617bf72",
    },
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_frozen_file(path: Path, expected_sha256: str) -> None:
    observed = sha256_file(path)
    if observed != expected_sha256:
        raise RuntimeError(
            f"SHA-256 mismatch for {path}: expected {expected_sha256}, observed {observed}"
        )


def build_run_plan(frozen_root: Path, rep: int = 0) -> dict[str, Any]:
    root = Path(frozen_root)
    jobs = [
        {
            "task_id": task_id,
            "condition": condition,
            "rep": rep,
            "run_directory": str(
                root / f"runs-rep{rep}" / f"run_{task_id}_{condition}_rep{rep}"
            ),
        }
        for task_id in TASK_SPECS
        for condition in CONDITIONS
    ]
    return {
        "schema_version": "warning-visibility-run-plan-v1",
        "task_count": len(TASK_SPECS),
        "pair_count": len(TASK_SPECS),
        "job_count": len(jobs),
        "conditions": CONDITIONS,
        "jobs": jobs,
    }


def prepare(frozen_root: Path) -> Path:
    root = Path(frozen_root)
    template_root = root / "templates"
    for task_id in TASK_SPECS:
        materialize_workspace(task_id, template_root / task_id)
    plan_path = root / "run-plan.json"
    plan_path.write_text(json.dumps(build_run_plan(root), indent=2) + "\n")
    return plan_path


def verify_freeze(frozen_root: Path) -> None:
    root = Path(frozen_root)
    verify_frozen_file(root / "config/ordered-output.toml", CONFIG_SHA256)
    for condition in CONDITIONS.values():
        verify_frozen_file(root / condition["binary"], condition["sha256"])
    freeze_path = root / "freeze.json"
    freeze = json.loads(freeze_path.read_text())
    for relative_path, expected in freeze["files"].items():
        verify_frozen_file(root / relative_path, expected)
    for absolute_path, expected in freeze["repository_files"].items():
        verify_frozen_file(Path(absolute_path), expected)
    if freeze["task_count"] != 20 or freeze["job_count"] != 40:
        raise RuntimeError("frozen cohort counts are not 20 tasks / 40 jobs")


def verify_environment(frozen_root: Path) -> None:
    root = Path(frozen_root)
    freeze = json.loads((root / "freeze.json").read_text())
    python = root / "environment/.venv/bin/python"
    expected = freeze["environment"]["package_versions"]
    probe = subprocess.run(
        [str(python), "-c", "import json,platform; import numpy,scipy,sklearn,pandas,matplotlib,torch,statsmodels; print(json.dumps({'python':platform.python_version(),'numpy':numpy.__version__,'scipy':scipy.__version__,'scikit-learn':sklearn.__version__,'pandas':pandas.__version__,'matplotlib':matplotlib.__version__,'torch':torch.__version__,'statsmodels':statsmodels.__version__}))"],
        capture_output=True, text=True, check=True,
    )
    observed = json.loads(probe.stdout)
    if observed != expected:
        raise RuntimeError(f"local environment mismatch: expected {expected}, observed {observed}")


def _zero_tool_calls(run_dir: Path) -> bool:
    for line in (run_dir / "raw_trace.jsonl").read_text(errors="replace").splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        payload = event.get("payload") if isinstance(event.get("payload"), dict) else event
        if payload.get("type") in ("function_call", "custom_tool_call"):
            return False
    return True


def run_one(frozen_root: Path, task_id: str, condition: str, rep: int = 0, attempt: int = 1) -> tuple[str, str, int]:
    root = Path(frozen_root)
    output_root = root / f"runs-rep{rep}"
    run_dir = output_root / f"run_{task_id}_{condition}_rep{rep}"
    if (run_dir / "run.json").is_file() and (run_dir / "benchmark_result.json").is_file():
        return task_id, condition, 0

    command = [
        str(PYTHON),
        str(COLLECTOR),
        "--release", condition,
        "--task-id", task_id,
        "--task", build_task_prompt(task_id),
        "--rep", str(rep),
        "--out-dir", str(output_root),
        "--codex-bin", str(root / CONDITIONS[condition]["binary"]),
        "--config", str(root / "config/ordered-output.toml"),
        "--workspace-template", str(root / "templates" / task_id),
        "--timeout", "900",
    ]
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env.update({
        "OPENAI_API_KEY": "local-gateway-placeholder",
        "PATH": f"{root / 'environment/.venv/bin'}:/usr/bin:/bin:/usr/sbin:/sbin:/opt/homebrew/bin",
        "PYTHONHASHSEED": "0",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
    })
    log = root / "logs" / f"{task_id}-{condition}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w") as handle:
        completed = subprocess.run(
            command,
            cwd=PAPER,
            env=env,
            stdout=handle,
            stderr=subprocess.STDOUT,
            check=False,
        )

    if (run_dir / "run.json").is_file() and attempt == 1 and _zero_tool_calls(run_dir):
        # Non-start: Codex ended the session on a message-only first turn without running anything.
        # Re-execute once (same rule as a provider disconnect); the attempt is kept for the infra audit.
        aside = output_root / "non-start-attempts" / f"{task_id}-{condition}-attempt1"
        aside.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(run_dir), str(aside))
        return run_one(frozen_root, task_id, condition, rep, attempt=2)
    if (run_dir / "run.json").is_file():
        benchmark = score_task(task_id, run_dir / "artifacts")
        (run_dir / "benchmark_result.json").write_text(
            json.dumps(benchmark, indent=2) + "\n"
        )
        trace_path = run_dir / "raw_trace.jsonl"
        trace = trace_path.read_text(errors="replace") if trace_path.is_file() else ""
        warning_match = TASK_SPECS[task_id]["warning_match"]
        (run_dir / "activation.json").write_text(json.dumps({
            "warning_visible_in_trace": warning_match in trace,
            "expected_for_condition": condition == "warning-visible",
            "warning_match": warning_match,
        }, indent=2) + "\n")
    return task_id, condition, completed.returncode


def execute(frozen_root: Path, max_workers: int, rep: int = 0) -> int:
    verify_freeze(frozen_root)
    verify_environment(frozen_root)
    prepare(frozen_root)
    jobs = [
        (job["task_id"], job["condition"])
        for job in build_run_plan(frozen_root, rep)["jobs"]
    ]
    failures = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(run_one, frozen_root, *job, rep) for job in jobs]
        for future in concurrent.futures.as_completed(futures):
            task_id, condition, returncode = future.result()
            print(task_id, condition, returncode, flush=True)
            failures += returncode != 0
    return int(failures != 0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_FROZEN_ROOT)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--max-workers", type=int, default=2)
    parser.add_argument("--rep", type=int, default=0, help="replicate index; output goes to runs-rep<N>/")
    args = parser.parse_args()
    if sum((args.prepare_only, args.verify_only, args.execute)) != 1:
        parser.error("choose exactly one of --prepare-only, --verify-only, or --execute")
    return args


def main() -> int:
    args = parse_args()
    if args.prepare_only:
        print(prepare(args.root))
        return 0
    if args.verify_only:
        verify_freeze(args.root)
        print(f"verified frozen cohort at {args.root}")
        return 0
    return execute(args.root, args.max_workers, args.rep)


if __name__ == "__main__":
    raise SystemExit(main())
