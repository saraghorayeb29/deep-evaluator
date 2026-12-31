"""Resumable, parallel, two-stage runner for the distractor & replicate control study.

    python -m studies.distractor_and_replicate_control.runner all --work-dir WORK [--smoke] [--workers 8]
    python -m studies.distractor_and_replicate_control.runner execute --work-dir WORK [--smoke] [--workers 8]
    python -m studies.distractor_and_replicate_control.runner judge --work-dir WORK [--exec-mode docker|local] [--backend codex|claude] [--workers 6]
    python -m studies.distractor_and_replicate_control.runner analyze --work-dir WORK
"""
from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from experiments.evaluator import codex_full_trace_judge as judge_mod
from experiments.harness_runs import REQUIRED_POINTERS
from studies.distractor_and_replicate_control.harness_repo import (
    ARM_TO_REF,
    build_harness_repo,
    checkout_neutral_worktrees,
    run_agent_task,
)
from studies.distractor_and_replicate_control.tasks import TASKS, smoke_task_ids

SEED = 20261226
ARMS = ("causal_obvious", "causal_subtle", "null_diff", "same_version_control")
BUILDS = ("base", "causal_obvious", "causal_subtle", "null_diff")
DEFAULT_IMAGE = "deep-evaluator:fresh"
DEFAULT_AGENT_MODEL = "claude-sonnet-4-6"
DEFAULT_JUDGE_MODEL = "claude-opus-4-8"
DEFAULT_BASE_URL = "http://127.0.0.1:4000/v1"
DEFAULT_TIMEOUT = 900


def selected_tasks(smoke: bool) -> list[str]:
    return smoke_task_ids() if smoke else [t.task_id for t in TASKS]


def build_execution_plan(tasks: list[str], replicates: int) -> list[dict]:
    """Interleaved round-robin queue across builds, tasks, and replicates in one batch."""
    jobs = []
    # Ensure base has at least 2 replicates so same_version_control always pairs distinct runs.
    for rep in range(max(replicates, 2)):
        for task_id in tasks:
            for build in BUILDS:
                if build != "base" and rep >= replicates:
                    continue
                jobs.append({"build": build, "task_id": task_id, "rep": rep})
    random.Random(SEED).shuffle(jobs)
    return jobs


def build_judge_schedule(work_dir: Path, tasks: list[str], replicates: int, manifest: dict) -> list[dict]:
    """Schedule 4 arms x tasks x R execution pairs x J=2 balanced orders (1 ab + 1 ba), shuffled."""
    runs_root = work_dir / "runs"
    base_reps = max(replicates, 2)
    slots = []
    for arm in ARMS:
        for task_id in tasks:
            for pair_idx in range(replicates):
                if arm == "same_version_control":
                    rep_a = pair_idx
                    rep_b = (pair_idx + 1) % base_reps
                    run_a = runs_root / "base" / task_id / f"rep{rep_a}"
                    run_b = runs_root / "base" / task_id / f"rep{rep_b}"
                    ref_a, ref_b = "rev_base", "rev_base"
                    run_attr = False
                else:
                    rep_a = rep_b = pair_idx
                    run_a = runs_root / "base" / task_id / f"rep{pair_idx}"
                    run_b = runs_root / arm / task_id / f"rep{pair_idx}"
                    ref_a, ref_b = "rev_base", ARM_TO_REF[arm]
                    run_attr = True
                # Perfectly balanced J=2 counterbalancing (1 ab + 1 ba), eliminating 2:1 position bias.
                for slot_idx, order in ((1, "ab"), (2, "ba")):
                    slots.append({
                        "arm": arm,
                        "task_id": task_id,
                        "pair_idx": pair_idx,
                        "rep_a": rep_a,
                        "rep_b": rep_b,
                        "slot": slot_idx,
                        "order": order,
                        "run_a": str(run_a),
                        "run_b": str(run_b),
                        "ref_a": ref_a,
                        "ref_b": ref_b,
                        "head_a": manifest["base_sha"],
                        "head_b": manifest["arms"][arm]["head"] if arm != "same_version_control" else manifest["base_sha"],
                        "run_attribution": run_attr,
                    })
    random.Random(SEED + 1).shuffle(slots)
    for i, slot in enumerate(slots, start=1):
        slot["job_id"] = f"j{i:04d}"
    return slots


def _prepare_exec_worktrees(work_dir: Path, manifest: dict) -> dict[str, Path]:
    repo = Path(manifest["repo"])
    wt_root = work_dir / "exec_worktrees"
    wt_root.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for build, ref in ARM_TO_REF.items():
        wt = wt_root / ref
        if not (wt / "mini_agent" / "runner.py").is_file():
            if wt.exists():
                shutil.rmtree(wt)
            subprocess.run(["git", "worktree", "add", "-q", "--detach", str(wt), manifest["arms"][build]["head"]], cwd=repo, check=True)
        paths[build] = wt
    return paths


def run_execute(work_dir: Path, *, smoke: bool, replicates: int, workers: int, agent_model: str, agent_base_url: str, agent_api_key: str) -> None:
    manifest = build_harness_repo(work_dir / "harness")
    worktrees = _prepare_exec_worktrees(work_dir, manifest)
    tasks = selected_tasks(smoke)
    jobs = build_execution_plan(tasks, replicates)
    print(f"[execute] {len(jobs)} agent runs ({len(tasks)} tasks, R={replicates}, workers={workers})", flush=True)

    def _one(job: dict) -> tuple[dict, dict | None, str | None]:
        run_dir = work_dir / "runs" / job["build"] / job["task_id"] / f"rep{job['rep']}"
        oracle_path = work_dir / "oracles" / job["build"] / job["task_id"] / f"rep{job['rep']}.json"
        try:
            oracle = run_agent_task(
                worktrees[job["build"]],
                job["task_id"],
                run_dir,
                oracle_path,
                base_url=agent_base_url,
                api_key=agent_api_key,
                model=agent_model,
            )
            return job, oracle, None
        except Exception as exc:  # noqa: BLE001
            return job, None, str(exc)

    failures = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for job, oracle, err in pool.map(_one, jobs):
            tag = f"{job['build']}/{job['task_id']}/rep{job['rep']}"
            if err or oracle is None:
                print(f"[execute] FAIL {tag}: {err}", flush=True)
                failures.append({"job": tag, "error": err})
            else:
                print(f"[execute] OK {tag} passed={oracle['passed']} score={oracle['score']}", flush=True)
    if failures:
        raise RuntimeError(f"{len(failures)} execution jobs failed; first: {failures[0]}")


def _prepare_all_evidence(work_dir: Path, slots: list[dict]) -> list[dict]:
    ev_root = work_dir / "evidence"
    ev_root.mkdir(parents=True, exist_ok=True)
    enriched = []
    for slot in slots:
        dest = ev_root / slot["job_id"]
        meta_path = dest / "package.json"
        if meta_path.is_file() and (dest / "evidence").is_dir():
            pkg = json.loads(meta_path.read_text())
        else:
            pkg = judge_mod.prepare_evidence_workspace(
                slot["run_a"], slot["run_b"], dest, slot["order"] == "ba",
                required_pointers=REQUIRED_POINTERS,
            )
            meta_path.write_text(json.dumps(pkg, indent=2) + "\n")
        enriched.append({**slot, "blind_map": pkg["blind_map"]})
    (work_dir / "schedule.json").write_text(json.dumps({"seed": SEED, "slots": enriched}, indent=2) + "\n")
    return enriched


def _stage1_in_process(job_dir: Path, backend_name: str, model: str, timeout: int, codex_bin: str) -> None:
    """Internal entrypoint (container or local) for Stage 1 comparison ONLY."""
    backend = judge_mod.make_backend(backend_name, codex_bin)
    ws = job_dir / "workspace"
    home = job_dir / backend.home_name
    try:
        comp = judge_mod.run_comparison(backend, model, ws, home, judge_mod.build_prompt(), job_dir, timeout)
        (job_dir / "stage1_done.json").write_text(json.dumps({
            "verdict": comp.get("verdict"),
            "rationale": comp.get("rationale", ""),
            "session_id": comp.get("session_id"),
            "tool_calls": len(comp.get("tool_commands", [])),
            "wall_clock_seconds": comp.get("wall_clock_seconds"),
            "cwd": str(ws.resolve()),
        }, indent=2) + "\n")
    finally:
        subprocess.run(["chmod", "-R", "a+rwX", str(job_dir)], check=False)


def _stage2_in_process(
    job_dir: Path, backend_name: str, model: str, timeout: int, codex_bin: str,
    wt_a: Path, wt_b: Path, blind_map: dict, verdict: str, rationale: str, session_id: str, diff_only: bool,
) -> None:
    """Internal entrypoint (container or local) for Stage 2 attribution ONLY."""
    backend = judge_mod.make_backend(backend_name, codex_bin)
    ws = job_dir / "workspace"
    home = job_dir / backend.home_name
    backend.prepare_home(home, model) if backend.name == "claude" else None
    try:
        attr = judge_mod.attribute_in_session(
            backend, ws, home, job_dir, wt_a, wt_b, blind_map,
            verdict, rationale, session_id, timeout,
            diff_only_attribution=diff_only, with_commits=True,
        )
        (job_dir / "stage2_done.json").write_text(json.dumps({
            "attribution": attr.get("attribution"),
            "attributed_files": attr.get("attributed_files", []),
            "attributed_commits": attr.get("attributed_commits", []),
            "ruled_out_commits": attr.get("ruled_out_commits", []),
            "attributed_change": attr.get("attributed_change", ""),
            "causal_strength": attr.get("causal_strength"),
            "evidence_cited": attr.get("evidence_cited", []),
            "reason": attr.get("reason"),
            "tool_calls": len(attr.get("tool_commands", [])),
            "wall_clock_seconds": attr.get("wall_clock_seconds"),
        }, indent=2) + "\n")
    finally:
        subprocess.run(["chmod", "-R", "a+rwX", str(job_dir)], check=False)


def _docker_env_flags() -> list[str]:
    flags = []
    for key in ("JUDGE_GATEWAY_BASE_URL", "JUDGE_GATEWAY_KEY", "ANTHROPIC_BASE_URL", "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"):
        if os.environ.get(key):
            flags.extend(["-e", key])
    return flags


def _clean_dir(path: Path) -> None:
    if not path.exists():
        return
    try:
        shutil.rmtree(path)
    except PermissionError:
        subprocess.run(["docker", "run", "--rm", "-v", f"{path.parent}:/p", "alpine:3.20", "rm", "-rf", f"/p/{path.name}"], check=True)


def _prep_docker_job_dir(job_dir: Path) -> None:
    # Pre-create workspace/evidence as host-user owned so Docker does not auto-create root-owned mount points.
    ev_mnt = job_dir / "workspace" / "evidence"
    ev_mnt.mkdir(parents=True, exist_ok=True)
    for d in (job_dir, job_dir / "workspace", ev_mnt):
        d.chmod(0o777)


def _run_slot_docker(work_dir: Path, slot: dict, manifest: dict, *, image: str, backend: str, model: str, timeout: int) -> dict:
    job_id = slot["job_id"]
    slot_root = work_dir / "judging" / job_id
    result_path = slot_root / "slot_result.json"
    if result_path.is_file():
        return json.loads(result_path.read_text())

    ev_src = work_dir / "evidence" / job_id / "evidence"
    stage1 = slot_root / "stage1"

    # Stage 1 container: mounts ONLY evidence:ro at neutral /job/workspace/evidence:ro; NO worktrees exist in container!
    if not (stage1 / "stage1_done.json").is_file():
        _clean_dir(stage1)
        _prep_docker_job_dir(stage1)
        with (stage1 / "container.log").open("w") as log:
            code = subprocess.run([
                "docker", "run", "--rm", "--network", "host", "--security-opt", "seccomp=unconfined",
                *_docker_env_flags(),
                "-v", f"{stage1}:/job",
                "-v", f"{ev_src}:/job/workspace/evidence:ro",
                "--entrypoint", "python", image,
                "-m", "studies.distractor_and_replicate_control.runner", "_stage1",
                "--job-dir", "/job", "--backend", backend, "--model", model, "--timeout", str(timeout),
            ], stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL).returncode
        if code != 0 or not (stage1 / "stage1_done.json").is_file():
            raise RuntimeError(f"{job_id} stage1 container failed (exit {code}); see {stage1 / 'container.log'}")

    s1 = json.loads((stage1 / "stage1_done.json").read_text())
    de_attr = None
    a3_attr = None

    # Stage 2 containers: ONLY after Stage 1 recorded a directional verdict, mount neutral rev_a/rev_b worktrees.
    if slot["run_attribution"] and s1.get("verdict") in {"1_better", "2_better"}:
        home_name = "claude_home" if backend == "claude" else "codex_home"
        with tempfile.TemporaryDirectory(prefix="stage2-wt-") as wt_tmp:
            wt_a, wt_b = checkout_neutral_worktrees(Path(manifest["repo"]), slot["head_a"], slot["head_b"], Path(wt_tmp))
            subprocess.run(["chmod", "-R", "a+rX", wt_tmp], check=False)
            for tag, diff_only in (("stage2_de", False), ("stage2_a3", True)):
                s2_dir = slot_root / tag
                if not (s2_dir / "stage2_done.json").is_file():
                    _clean_dir(s2_dir)
                    _prep_docker_job_dir(s2_dir)
                    shutil.copytree(stage1 / home_name, s2_dir / home_name)
                    for fname in ("comparison_raw.jsonl", "comparison_verdict.json"):
                        if (stage1 / fname).is_file():
                            shutil.copy2(stage1 / fname, s2_dir / fname)
                    subprocess.run(["chmod", "-R", "a+rwX", str(s2_dir)], check=False)
                    meta_in = s2_dir / "stage2_meta.json"
                    meta_in.write_text(json.dumps({
                        "blind_map": slot["blind_map"],
                        "verdict": s1["verdict"],
                        "rationale": s1.get("rationale", ""),
                        "session_id": s1["session_id"],
                    }))
                    meta_in.chmod(0o644)
                    with (s2_dir / "container.log").open("w") as log:
                        cmd = [
                            "docker", "run", "--rm", "--network", "host", "--security-opt", "seccomp=unconfined",
                            *_docker_env_flags(),
                            "-v", f"{s2_dir}:/job",
                            "-v", f"{ev_src}:/job/workspace/evidence:ro",
                            "-v", f"{wt_tmp}:{wt_tmp}:ro",
                            "--entrypoint", "python", image,
                            "-m", "studies.distractor_and_replicate_control.runner", "_stage2",
                            "--job-dir", "/job", "--backend", backend, "--model", model, "--timeout", str(timeout),
                            "--wt-a", str(wt_a), "--wt-b", str(wt_b),
                        ]
                        if diff_only:
                            cmd.append("--diff-only")
                        code = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL).returncode
                    if code != 0 or not (s2_dir / "stage2_done.json").is_file():
                        raise RuntimeError(f"{job_id} {tag} container failed (exit {code}); see {s2_dir / 'container.log'}")
                loaded = json.loads((s2_dir / "stage2_done.json").read_text())
                if diff_only:
                    a3_attr = loaded
                else:
                    de_attr = loaded

    record = {
        **{k: slot[k] for k in ("job_id", "arm", "task_id", "pair_idx", "rep_a", "rep_b", "slot", "order", "blind_map", "head_a", "head_b")},
        "stage1": s1,
        "attribution_de": de_attr,
        "attribution_a3": a3_attr,
    }
    result_path.write_text(json.dumps(record, indent=2) + "\n")
    return record


def _run_slot_local(work_dir: Path, slot: dict, manifest: dict, *, backend: str, model: str, timeout: int, codex_bin: str) -> dict:
    job_id = slot["job_id"]
    slot_root = work_dir / "judging" / job_id
    result_path = slot_root / "slot_result.json"
    if result_path.is_file():
        return json.loads(result_path.read_text())

    ev_parent = work_dir / "evidence" / job_id
    stage1 = slot_root / "stage1"
    stage1.mkdir(parents=True, exist_ok=True)
    backend_obj = judge_mod.make_backend(backend, codex_bin)

    with judge_mod.neutral_workspace(ev_parent) as neutral:
        if not (stage1 / "stage1_done.json").is_file():
            comp = judge_mod.run_comparison(backend_obj, model, neutral, stage1 / backend_obj.home_name, judge_mod.build_prompt(), stage1, timeout)
            (stage1 / "stage1_done.json").write_text(json.dumps({
                "verdict": comp.get("verdict"),
                "rationale": comp.get("rationale", ""),
                "session_id": comp.get("session_id"),
                "tool_calls": len(comp.get("tool_commands", [])),
                "wall_clock_seconds": comp.get("wall_clock_seconds"),
                "cwd": str(neutral.resolve()),
            }, indent=2) + "\n")
        s1 = json.loads((stage1 / "stage1_done.json").read_text())
        de_attr = None
        a3_attr = None
        if slot["run_attribution"] and s1.get("verdict") in {"1_better", "2_better"}:
            with tempfile.TemporaryDirectory(prefix="stage2-wt-") as wt_tmp:
                wt_a, wt_b = checkout_neutral_worktrees(Path(manifest["repo"]), slot["head_a"], slot["head_b"], Path(wt_tmp))
                for tag, diff_only in (("stage2_de", False), ("stage2_a3", True)):
                    s2_dir = slot_root / tag
                    if not (s2_dir / "stage2_done.json").is_file():
                        if s2_dir.exists():
                            shutil.rmtree(s2_dir)
                        s2_dir.mkdir(parents=True)
                        shutil.copytree(stage1 / backend_obj.home_name, s2_dir / backend_obj.home_name)
                        attr = judge_mod.attribute_in_session(
                            backend_obj, neutral, s2_dir / backend_obj.home_name, s2_dir, wt_a, wt_b,
                            slot["blind_map"], s1["verdict"], s1.get("rationale", ""), s1["session_id"],
                            timeout, diff_only_attribution=diff_only, with_commits=True,
                        )
                        (s2_dir / "stage2_done.json").write_text(json.dumps({
                            "attribution": attr.get("attribution"),
                            "attributed_files": attr.get("attributed_files", []),
                            "attributed_commits": attr.get("attributed_commits", []),
                            "ruled_out_commits": attr.get("ruled_out_commits", []),
                            "attributed_change": attr.get("attributed_change", ""),
                            "causal_strength": attr.get("causal_strength"),
                            "evidence_cited": attr.get("evidence_cited", []),
                            "reason": attr.get("reason"),
                            "tool_calls": len(attr.get("tool_commands", [])),
                            "wall_clock_seconds": attr.get("wall_clock_seconds"),
                        }, indent=2) + "\n")
                    loaded = json.loads((s2_dir / "stage2_done.json").read_text())
                    if diff_only:
                        a3_attr = loaded
                    else:
                        de_attr = loaded

    record = {
        **{k: slot[k] for k in ("job_id", "arm", "task_id", "pair_idx", "rep_a", "rep_b", "slot", "order", "blind_map", "head_a", "head_b")},
        "stage1": s1,
        "attribution_de": de_attr,
        "attribution_a3": a3_attr,
    }
    result_path.write_text(json.dumps(record, indent=2) + "\n")
    return record


def run_judge(
    work_dir: Path, *, smoke: bool, replicates: int, workers: int, exec_mode: str,
    image: str, backend: str, judge_model: str, timeout: int, codex_bin: str,
) -> None:
    manifest = build_harness_repo(work_dir / "harness")
    tasks = selected_tasks(smoke)
    slots = _prepare_all_evidence(work_dir, build_judge_schedule(work_dir, tasks, replicates, manifest))
    subprocess.run(["chmod", "-R", "a+rX", str(work_dir / "evidence")], check=False)
    print(f"[judge] {len(slots)} slots ({exec_mode}, backend={backend}, model={judge_model}, workers={workers})", flush=True)

    def _one(slot: dict) -> tuple[str, dict | None, str | None]:
        try:
            if exec_mode == "docker":
                rec = _run_slot_docker(work_dir, slot, manifest, image=image, backend=backend, model=judge_model, timeout=timeout)
            else:
                rec = _run_slot_local(work_dir, slot, manifest, backend=backend, model=judge_model, timeout=timeout, codex_bin=codex_bin)
            return slot["job_id"], rec, None
        except Exception as exc:  # noqa: BLE001
            return slot["job_id"], None, str(exc)

    failures = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for job_id, rec, err in pool.map(_one, slots):
            if err or rec is None:
                print(f"[judge] FAIL {job_id}: {err}", flush=True)
                failures.append({"job_id": job_id, "error": err})
            else:
                v = rec["stage1"]["verdict"]
                de = (rec["attribution_de"] or {}).get("attribution")
                a3 = (rec["attribution_a3"] or {}).get("attribution")
                print(f"[judge] OK {job_id} ({rec['arm']}/{rec['task_id']}) verdict={v} de={de} a3={a3}", flush=True)
    if failures:
        raise RuntimeError(f"{len(failures)} judge slots failed; first: {failures[0]}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)

    def _common(sp):
        sp.add_argument("--work-dir", type=Path, required=True)
        sp.add_argument("--smoke", action="store_true", help="run 2 tasks only (fast verification)")
        sp.add_argument("--replicates", type=int, default=None, help="execution replicates R (default: 1 in --smoke, 3 in full)")
        sp.add_argument("--workers", type=int, default=6)

    for name in ("build-repo", "execute", "judge", "analyze", "all"):
        sp = sub.add_parser(name)
        _common(sp)
        if name in ("execute", "all"):
            sp.add_argument("--agent-model", default=DEFAULT_AGENT_MODEL)
            sp.add_argument("--agent-base-url", default=os.environ.get("AGENT_BASE_URL", DEFAULT_BASE_URL))
            sp.add_argument("--agent-api-key", default=os.environ.get("AGENT_API_KEY", "none"))
        if name in ("judge", "all"):
            sp.add_argument("--exec-mode", choices=["docker", "local"], default="docker")
            sp.add_argument("--image", default=DEFAULT_IMAGE)
            sp.add_argument("--backend", choices=["codex", "claude"], default="codex")
            sp.add_argument("--judge-model", default=DEFAULT_JUDGE_MODEL)
            sp.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT)
            sp.add_argument("--codex-bin", default=judge_mod.DEFAULT_CODEX_BIN)

    # Internal two-stage container entrypoints.
    s1 = sub.add_parser("_stage1")
    s1.add_argument("--job-dir", type=Path, required=True)
    s1.add_argument("--backend", choices=["codex", "claude"], required=True)
    s1.add_argument("--model", required=True)
    s1.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT)
    s1.add_argument("--codex-bin", default=judge_mod.DEFAULT_CODEX_BIN)

    s2 = sub.add_parser("_stage2")
    s2.add_argument("--job-dir", type=Path, required=True)
    s2.add_argument("--backend", choices=["codex", "claude"], required=True)
    s2.add_argument("--model", required=True)
    s2.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT)
    s2.add_argument("--codex-bin", default=judge_mod.DEFAULT_CODEX_BIN)
    s2.add_argument("--wt-a", type=Path, required=True)
    s2.add_argument("--wt-b", type=Path, required=True)
    s2.add_argument("--diff-only", action="store_true")

    args = p.parse_args(argv)
    if args.command == "_stage1":
        _stage1_in_process(args.job_dir, args.backend, args.model, args.timeout, args.codex_bin)
        return 0
    if args.command == "_stage2":
        meta = json.loads((args.job_dir / "stage2_meta.json").read_text())
        _stage2_in_process(
            args.job_dir, args.backend, args.model, args.timeout, args.codex_bin,
            args.wt_a, args.wt_b, meta["blind_map"], meta["verdict"], meta["rationale"], meta["session_id"], args.diff_only,
        )
        return 0

    work_dir = args.work_dir.resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    reps = args.replicates if args.replicates is not None else (1 if args.smoke else 3)

    if args.command == "build-repo":
        m = build_harness_repo(work_dir / "harness")
        print(json.dumps(m, indent=2))
        return 0
    if args.command in ("execute", "all"):
        run_execute(
            work_dir, smoke=args.smoke, replicates=reps, workers=args.workers,
            agent_model=args.agent_model, agent_base_url=args.agent_base_url, agent_api_key=args.agent_api_key,
        )
    if args.command in ("judge", "all"):
        run_judge(
            work_dir, smoke=args.smoke, replicates=reps, workers=args.workers,
            exec_mode=args.exec_mode, image=args.image, backend=args.backend,
            judge_model=args.judge_model, timeout=args.timeout, codex_bin=args.codex_bin,
        )
    if args.command in ("analyze", "all"):
        from studies.distractor_and_replicate_control.analyze import write_report
        write_report(work_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
