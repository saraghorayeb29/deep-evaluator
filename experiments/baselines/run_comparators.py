"""Run the published comparators over a pair manifest: FastChat MT-Bench pairwise (per pair) and
Agent-as-a-Judge (per run). Both are the pinned upstream code invoked through the repo's baseline
wrappers; this file only schedules them.

    python -m experiments.baselines.run_comparators mtbench <manifest.json> <out_dir> [--workers 10]
    python -m experiments.baselines.run_comparators aaj     <manifest.json> <out_dir> [--workers 10]

Layout: ``<out>/<feature>/<task_id>/`` for MT-Bench (one pair), ``<out>/<feature>/<task_id>/<arm>.json``
for Agent-as-a-Judge (``arm`` is ``a`` or ``b`` as in the manifest, blinding is not needed: neither
comparator is order-sensitive in the way the pairwise judge is, and the labels never reach the
model). Existing outputs are skipped so a relaunch resumes. Each unit writes only inside its own
directory; workers never share one.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
MTBENCH = REPO / "experiments" / "baselines" / "fastchat_native.py"
AAJ = REPO / "experiments" / "baselines" / "agent_as_a_judge" / "run_native.py"
GATEWAY = "http://127.0.0.1:18080/openai/v1"
KEY = "local-bifrost-placeholder"


def _env(arm: str) -> dict:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(REPO)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.setdefault("OPENAI_API_BASE", GATEWAY)
    env.setdefault("OPENAI_API_KEY", KEY)
    if arm == "aaj":
        env.setdefault("DEFAULT_LLM", "openai/vertex/claude-opus-4-8")
        env.setdefault("AAAJ_UPSTREAM_ROOT", "/tmp/aaaj-src")
        env.setdefault("TOKENIZERS_PARALLELISM", "false")
    else:
        env.setdefault("FASTCHAT_SRC", "/tmp/fastchat-src")
        env.setdefault("FASTCHAT_PYTHON", str(Path.home() / ".fastchat-venv" / "bin" / "python"))
    return env


def run_mtbench(entry: dict, out: Path, timeout: int) -> tuple[str, int]:
    dest = out / entry["feature"] / entry["task_id"]
    if (dest / "fastchat_provenance.json").exists():  # written last, after both judgments
        return f"{entry['feature']}/{entry['task_id']}", 0
    if dest.exists():
        shutil.rmtree(dest)  # partial: fastchat_native refuses an existing directory
    dest.parent.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(MTBENCH), "--run-a", entry["run_a"], "--run-b", entry["run_b"], "--output-dir", str(dest), "--timeout", str(timeout)]
    with (dest.parent / f"{entry['task_id']}.mtbench.log").open("w") as log:
        code = subprocess.run(cmd, cwd=REPO, env=_env("mtbench"), stdout=log, stderr=subprocess.STDOUT).returncode
    return f"{entry['feature']}/{entry['task_id']}", code


def run_aaj(entry: dict, arm: str, out: Path, timeout: int) -> tuple[str, int]:
    dest = out / entry["feature"] / entry["task_id"]
    dest.mkdir(parents=True, exist_ok=True)
    result = dest / f"{arm}.json"
    if result.exists() and result.stat().st_size > 0:
        return f"{entry['feature']}/{entry['task_id']}/{arm}", 0
    cmd = [sys.executable, str(AAJ), "--run", entry[f"run_{arm}"], "--out", str(result), "--timeout", str(timeout)]
    with (dest / f"{arm}.log").open("w") as log:
        code = subprocess.run(cmd, cwd=REPO, env=_env("aaj"), stdout=log, stderr=subprocess.STDOUT).returncode
    if code and result.exists():
        result.unlink()  # never leave a partial judgment that a relaunch would skip
    return f"{entry['feature']}/{entry['task_id']}/{arm}", code


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run MT-Bench pairwise or Agent-as-a-Judge over a pair manifest.")
    ap.add_argument("comparator", choices=["mtbench", "aaj"])
    ap.add_argument("manifest", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--timeout", type=int, default=1500)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args(argv)
    out = a.out.resolve()
    entries = json.loads(a.manifest.read_text())["entries"]
    if a.limit:
        entries = entries[: a.limit]
    if a.comparator == "mtbench":
        jobs = [(run_mtbench, (e, out, a.timeout)) for e in entries]
    else:
        jobs = [(run_aaj, (e, arm, out, a.timeout)) for e in entries for arm in ("a", "b")]
    failures = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=a.workers) as pool:
        for name, code in pool.map(lambda j: j[0](*j[1]), jobs):
            print(name, code, flush=True)
            if code:
                failures.append(name)
    (out / "driver-summary.json").write_text(json.dumps({"comparator": a.comparator, "manifest": str(a.manifest), "units": len(jobs), "failures": failures}, indent=2) + "\n")
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
