"""Run the same-version control: 180 comparison-only judgments with the frozen judge.

    earlier  RESULTS_ROOT OUT.csv      flatten the 40 + 60 judgments that existed before this run
    prepare  RESULTS_ROOT WORK         (in the container) write WORK/jobs.json and the blinded evidence
    run      WORK IMAGE [--only JOB ...]  (on the host) one container per judgment, resumable
    one      JOB_DIR                   (in the container) one judge session
    collect  WORK OUT.csv              one row per judgment, and a check that no version label reached a judge

A judge container sees its own evidence folder and nothing else: no job list, no run directory, no
version name. A session that ends without a verdict file, or without a tool call, is an infrastructure
failure and runs again in a new folder. A session with a verdict never runs again.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SEED = 20261223
MODEL = "claude-opus-4-8"
TIMEOUT = 1800  # seconds per session, as in the study
MAX_TRIES = 4
VERDICTS = {"1_better", "2_better", "no_clear_difference", "indeterminate"}
FIELDS = ["condition", "task_id", "version", "judgment", "shown_first", "verdict", "winner"]


def winner(verdict: str, shown_first: str) -> str:
    """The run the verdict names: A, B, or the verdict itself when it names none."""
    if verdict not in {"1_better", "2_better"}:
        return verdict
    return shown_first if verdict == "1_better" else {"A": "B", "B": "A"}[shown_first]


def write_csv(rows: list, path: str, extra: tuple = ()) -> None:
    rows = sorted(rows, key=lambda r: (r["condition"], r["task_id"], r["version"], int(r["judgment"])))
    with open(path, "w", newline="") as f:
        out = csv.DictWriter(f, FIELDS + list(extra), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)
    print(len(rows), "rows,", sum(r["winner"] in {"A", "B"} for r in rows), "name a winner")


def version_of(task_id: str) -> tuple:
    """(task, version) from a schedule task id; same-version ids end in __<build>-before or __<build>-after."""
    task, _, release = task_id.partition("__")
    return task, release.rsplit("-", 1)[-1]


def earlier(root: Path, out: str) -> None:
    from experiments.evaluator.common import blinded_runs
    rows = []
    for condition, schedule, folder in (("same", "schedule-same-rep0v1-x1.json", "same-rep0v1"), ("different", "schedule-rep0-x3.json", "rep0")):
        for s in json.loads((root / "judging" / schedule).read_text())["slots_list"]:
            if s["feature"] != "image_inspection":
                continue
            slot = root / "judging" / folder / "deep_evaluator" / s["feature"] / s["task_id"] / f"slot{s['slot']}"
            verdict = json.loads((slot / "comparison_verdict.json").read_text())["verdict"]
            task, version = version_of(s["task_id"])
            first = blinded_runs(task, Path(), {}, Path(), {}, flip=s["order"] == "ba")[0][1]
            rows.append(dict(condition=condition, task_id=task, version=version, judgment=s["slot"],
                             shown_first=first, verdict=verdict, winner=winner(verdict, first)))
    write_csv(rows, out)


def prepare(root: Path, work: Path) -> None:
    from experiments.evaluator.build_schedule import build
    from experiments.evaluator.codex_full_trace_judge import prepare_evidence_workspace
    jobs = []
    for condition, same in (("same", (0, 1)), ("different", None)):
        for s in build(root, Path("unused"), 0, ["image"], same)[1]["slots_list"]:
            task, version = version_of(s["task_id"])
            jobs.append(dict(condition=condition, task_id=task, version=version, judgment=s["slot"], order=s["order"],
                             run_a=s["run_a"], run_b=s["run_b"]))
    random.Random(SEED).shuffle(jobs)  # both conditions run interleaved
    for i, job in enumerate(jobs, 1):
        job["job"] = f"j{i:03d}"
        package = prepare_evidence_workspace(job["run_a"], job["run_b"], work / "evidence" / job["job"], job["order"] == "ba")
        assert package["task_id"] == job["task_id"]
        job["shown_first"] = package["blind_map"]["Version 1"]
    (work / "jobs.json").write_text(json.dumps(jobs, indent=1) + "\n")
    print(len(jobs), "jobs")


def one(job_dir: Path) -> None:
    from experiments.evaluator.codex_full_trace_judge import CodexBackend, build_prompt
    backend, home = CodexBackend(), job_dir / "codex_home"
    home.mkdir()
    backend.prepare_home(home, MODEL)
    try:
        r = backend.turn(job_dir / "workspace", home, build_prompt(), job_dir, "comparison", TIMEOUT)
        verdict = r["raw_result"]["verdict"]
        if verdict not in VERDICTS:
            raise RuntimeError(f"not a verdict: {verdict!r}")
        # Written last: its presence means the session gave a valid judgment.
        (job_dir / "session.json").write_text(json.dumps(dict(verdict=verdict, seconds=round(r["wall_clock_seconds"]), commands=len(r["tool_commands"]))))
    finally:
        subprocess.run(["chmod", "-R", "a+rwX", str(home), *map(str, job_dir.glob("comparison_*"))])


def tries(work: Path, job: str) -> list:
    return sorted((work / "tries").glob(f"{job}-*"))


def run_job(work: Path, image: str, job: str) -> None:
    while not any((t / "session.json").exists() for t in tries(work, job)):
        n = len(tries(work, job)) + 1
        if n > MAX_TRIES:
            print(job, "GAVE UP", flush=True)
            return
        folder = work / "tries" / f"{job}-{n}"
        folder.mkdir(parents=True)
        folder.chmod(0o777)
        with (folder / "container.log").open("w") as log:
            code = subprocess.run([
                "docker", "run", "--rm", "--name", f"same-version-{job}-{n}", "--network", "host", "--security-opt", "seccomp=unconfined",
                "-e", "JUDGE_GATEWAY_BASE_URL", "-e", "JUDGE_GATEWAY_KEY",
                "-v", f"{folder}:/job", "-v", f"{work / 'evidence' / job / 'evidence'}:/job/workspace/evidence:ro",
                "-v", f"{Path(__file__).resolve()}:/run.py:ro", "--entrypoint", "python", image, "/run.py", "one", "/job",
            ], stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL).returncode
        print(time.strftime("%H:%M:%S"), folder.name, "exit", code, flush=True)
        if code:
            time.sleep(30)


def run(work: Path, image: str, workers: int, only: list) -> None:
    jobs = [j["job"] for j in json.loads((work / "jobs.json").read_text())]
    (work / "tries").mkdir(exist_ok=True)
    (work / "tries").chmod(0o755)  # collect reads it as the container user
    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(lambda j: run_job(work, image, j), only or jobs))
    print("FINISHED", sum(any((t / "session.json").exists() for t in tries(work, j)) for j in jobs), "of", len(jobs), flush=True)


def collect(work: Path, out: str) -> None:
    from experiments.judge_input import find_arm_tells
    rows, tells, failed = [], 0, []
    for job in json.loads((work / "jobs.json").read_text()):
        done = [t for t in tries(work, job["job"]) if (t / "session.json").exists()]
        failed += [t.name for t in tries(work, job["job"]) if t not in done]
        if not done:
            print("missing:", job["job"], job["condition"], job["task_id"], job["version"], job["judgment"])
            continue
        assert len(done) == 1, done
        session = json.loads((done[0] / "session.json").read_text())
        for line in (done[0] / "comparison_trace.jsonl").open():
            event = json.loads(line)
            if event.get("type") == "response_item":
                tells += len(find_arm_tells(json.dumps(event["payload"])))
        rows.append({**{k: job[k] for k in FIELDS[:5]}, "verdict": session["verdict"], "winner": winner(session["verdict"], job["shown_first"]),
                     "seconds": session["seconds"], "commands": session["commands"], "failed_tries": len(tries(work, job["job"])) - 1})
    write_csv(rows, out, ("seconds", "commands", "failed_tries"))
    print("version labels seen by a judge:", tells, "| failed sessions:", failed)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["earlier", "prepare", "run", "one", "collect"])
    p.add_argument("paths", nargs="+")
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--only", nargs="+", default=[], help="run: these job ids only")
    a = p.parse_args()
    first, second = Path(a.paths[0]).resolve(), a.paths[1] if len(a.paths) > 1 else None
    if a.command == "earlier":
        earlier(first, second)
    elif a.command == "prepare":
        prepare(first, Path(second))
    elif a.command == "run":
        run(first, second, a.workers, a.only)
    elif a.command == "one":
        one(first)
    else:
        collect(first, second)


if __name__ == "__main__":
    main()
