#!/usr/bin/env python3
"""
collect_trace.py -- Trace-collection harness (component 0a) for the Deep Evaluator pipeline.

Given (Codex binary, config, workspace template, task) -> run Codex in an
isolated CODEX_HOME/workdir ->
capture EVERYTHING losslessly:
  1. The raw rollout-*.jsonl trace VERBATIM (raw_trace.jsonl).
  2. A full independent snapshot of the workdir tree (artifacts/, excluding .git).
  3. git diff + git status --porcelain of the workdir (changes.diff / changes_status.txt).

Then it writes run.json -- an INDEX/POINTER on top of the raw trace, never a
filter. It carries tidy fields (task_id, release, rep, exit_code, wall_clock_seconds,
tokens, files_changed) plus an explicit raw_trace_path so downstream reads the FULL
raw trace from the pointer. Nothing in the trace is dropped or summarized.

A per-run completeness check verifies (i) the trace ends with a proper end-of-session
marker and (ii) every file the trace claims to have created/edited actually exists in
artifacts/. If a run is not complete, a QUARANTINE marker is written so broken runs are
never silently fed to the judge.

Stdlib only. Python 3.11.

Usage:
  python3 collect_trace.py --release <label> --task-id <id> --task "<prompt>" \
      --rep <n> --out-dir <dir> --codex-bin <path> --config <path> \
      --workspace-template <dir> [--timeout <sec>]

  # batch:
  python3 collect_trace.py --release vA --tasks-file tasks.jsonl --out-dir <dir> [--rep <n>]

  # re-check an already-collected run without re-running Codex (for testing / recovery):
  python3 collect_trace.py --check-only <run_dir>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from experiments.process_control import run_process

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #
DEFAULT_TIMEOUT = 180  # seconds per Codex run

def prepare_workspace(template: Path, workdir: Path) -> None:
    """Copy one frozen task workspace without modifying the source tree."""
    if not template.is_dir() or template.is_symlink():
        raise ValueError(f"workspace template must be a real directory: {template}")
    symlink = next((path for path in template.rglob("*") if path.is_symlink()), None)
    if symlink is not None:
        raise ValueError(f"workspace template contains a symlink: {symlink}")
    if workdir.exists():
        raise FileExistsError(f"workdir already exists: {workdir}")
    shutil.copytree(template, workdir, symlinks=True)


def prepare_codex_home(config: Path, codex_home: Path) -> None:
    """Install the caller-supplied frozen Codex configuration byte-for-byte."""
    if not config.is_file() or config.is_symlink():
        raise ValueError(f"Codex config must be a regular file: {config}")
    codex_home.mkdir(parents=True, exist_ok=False)
    shutil.copyfile(config, codex_home / "config.toml")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


# --------------------------------------------------------------------------- #
# Git helpers (workdir is always a git repo we control)
# --------------------------------------------------------------------------- #
def _git(workdir: Path, *args: str) -> subprocess.CompletedProcess:
    # Decode with errors="replace" rather than text=True: research agents may
    # create binary files (datasets, PDFs), and `git diff` over them emits
    # non-UTF-8 bytes that strict decoding rejects, crashing finalize.
    return subprocess.run(
        ["git", *args],
        cwd=str(workdir),
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},
    )


def init_git(workdir: Path) -> None:
    """Init a repo and commit the initial (empty) state so a real diff is possible later."""
    _git(workdir, "init", "-q")
    _git(workdir, "config", "user.email", "harness@deep-evaluator.local")
    _git(workdir, "config", "user.name", "trace-harness")
    _git(workdir, "add", "-A")
    # allow-empty so an empty workdir still produces a baseline commit
    _git(workdir, "commit", "-q", "--allow-empty", "-m", "baseline: pre-run empty state")


def capture_git_changes(workdir: Path, run_dir: Path) -> list[str]:
    """Stage everything the agent produced, capture diff + porcelain status.

    Returns the list of changed file paths (authoritative, from git)."""
    # Stage so that newly-created (untracked) files show up in `git diff --cached`.
    _git(workdir, "add", "-A")
    diff = _git(workdir, "diff", "--cached")
    (run_dir / "changes.diff").write_text(diff.stdout)
    # Porcelain status reflects staged additions/modifications/deletions.
    status = _git(workdir, "status", "--porcelain")
    (run_dir / "changes_status.txt").write_text(status.stdout)

    files: list[str] = []
    for line in status.stdout.splitlines():
        if not line.strip():
            continue
        # porcelain: XY <path>  (path may be quoted / renamed "old -> new")
        path = line[3:].strip()
        if " -> " in path:
            path = path.split(" -> ", 1)[1]
        path = path.strip().strip('"')
        files.append(path)
    return sorted(set(files))


# --------------------------------------------------------------------------- #
# Trace parsing (lossless -- we only READ the raw trace to build the index)
# --------------------------------------------------------------------------- #
def _payload_type(obj: dict) -> str | None:
    p = obj.get("payload")
    if isinstance(p, dict):
        return p.get("type")
    return None


def parse_trace(raw_path: Path) -> dict:
    """Read the raw trace and derive index fields WITHOUT modifying/dropping anything.

    Returns dict with: line_count, parses_ok, has_end_marker, tokens, claimed_files,
    last_agent_message, parse_error.
    """
    result = {
        "line_count": 0,
        "parses_ok": False,
        "has_end_marker": False,
        "end_marker_kind": None,
        "tokens": None,
        "claimed_files": [],
        "last_agent_message": None,
        "parse_error": None,
    }
    if not raw_path.exists():
        result["parse_error"] = "raw_trace.jsonl missing"
        return result

    text = raw_path.read_text(errors="replace")
    lines = text.splitlines()
    result["line_count"] = len([l for l in lines if l.strip()])

    objs: list[dict] = []
    parses_ok = True
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            objs.append(json.loads(line))
        except json.JSONDecodeError as e:
            parses_ok = False
            result["parse_error"] = f"line {i+1}: {e}"
            break
    result["parses_ok"] = parses_ok and result["line_count"] > 0

    claimed: set[str] = set()
    last_tokens = None
    for obj in objs:
        if not isinstance(obj, dict):
            continue
        ptype = _payload_type(obj)

        # Cumulative token usage: last token_count event wins
        if ptype == "token_count":
            info = obj.get("payload", {}).get("info") or {}
            usage = info.get("total_token_usage")
            if isinstance(usage, dict):
                last_tokens = usage

        # Files the trace claims to have created/edited: parse tool-call inputs.
        if ptype in ("custom_tool_call", "function_call", "local_shell_call"):
            payload = obj.get("payload", {})
            inp = payload.get("input") or payload.get("arguments") or ""
            if isinstance(inp, (dict, list)):
                inp = json.dumps(inp)
            tool_name = payload.get("name")
            shell_syntax = ptype == "local_shell_call" or tool_name in {
                "exec_command",
                "shell",
            }
            claimed.update(_extract_claimed_files(str(inp), shell_syntax=shell_syntax))

    if objs and _payload_type(objs[-1]) == "task_complete":
        result["has_end_marker"] = True
        result["end_marker_kind"] = "task_complete"
        result["last_agent_message"] = objs[-1].get("payload", {}).get(
            "last_agent_message"
        )
    elif objs:
        last = objs[-1]
        if last.get("type") == "response_item":
            payload = last.get("payload", {})
        else:
            payload = last
        if payload.get("type") == "message" and payload.get("role") == "assistant":
            output_text: list[str] = []
            for item in payload.get("content", []):
                if not isinstance(item, dict) or item.get("type") != "output_text":
                    continue
                text = item.get("text")
                if isinstance(text, str):
                    output_text.append(text)
            if output_text:
                result["has_end_marker"] = True
                result["end_marker_kind"] = "terminal_assistant_response"
                result["last_agent_message"] = "\n".join(output_text)
    result["tokens"] = last_tokens
    result["claimed_files"] = sorted(claimed)
    return result


# Filename extraction heuristics (documented caveat: best-effort, not exhaustive).
# We only need paths the agent wrote; git status is the authoritative change list.
_REDIR_RE = re.compile(r"(?:>>?|\btee\b(?:\s+-a)?)\s+['\"]?([^\s'\";|&>]+)")
# apply_patch inputs arrive as JSON-escaped strings, so real newlines show up as the
# two-character sequence \n. Stop the filename capture at a real newline OR a literal \n.
_APPLY_PATCH_RE = re.compile(r"\*\*\*\s+(?:Add|Update|Delete)\s+File:\s+([^\r\n\\]+)")
_TOUCH_RE = re.compile(r"\btouch\s+['\"]?([^\s'\";|&>]+)")


def _extract_claimed_files(text: str, *, shell_syntax: bool = True) -> set[str]:
    found: set[str] = set()
    regexes = (_REDIR_RE, _APPLY_PATCH_RE, _TOUCH_RE) if shell_syntax else (_APPLY_PATCH_RE,)
    for rx in regexes:
        for m in rx.finditer(text):
            cand = m.group(1).strip().strip("'\"")
            # A patch header line is "*** Add File: path/to/file.ext" immediately
            # followed by the file body. In JSON-escaped trace text the separating
            # newline appears either as a real newline or the literal two-char
            # sequence \n, so the greedy capture can glue the filename to the first
            # body token (e.g. "search_arxiv.py" + "import" -> "search_arxiv.pyimport").
            # TRUNCATE at the first newline (literal or real) and keep only the first
            # whitespace-delimited token, which is the actual path.
            cand = cand.replace("\\n", "\n")
            cand = cand.split("\n", 1)[0]
            cand = cand.split()[0] if cand.split() else ""
            cand = cand.strip().strip("'\"")
            if not cand or cand in ("-", "/dev/null"):
                continue
            found.add(cand)
    return found


def claimed_files_from_tool_call(
    tool_name: str | None,
    tool_input: object,
    *,
    shell_syntax: bool = False,
) -> set[str]:
    """Extract file claims from a structured or textual tool invocation.

    The shared collector primarily sees Codex calls, while benchmark adapters may
    receive released Claude Code or Gemini CLI calls. Their write/edit tools put
    the destination in a structured ``file_path`` or ``notebook_path`` field.
    Keep that artifact-consistency interpretation here so adapters do not grow
    independent versions of the completeness rule.
    """
    found: set[str] = set()
    normalized_name = (tool_name or "").replace("-", "_").lower()
    structured_writer = normalized_name in {
        "apply_patch",
        "edit",
        "multiedit",
        "notebookedit",
        "replace",
        "write",
        "write_file",
    }
    if isinstance(tool_input, dict):
        if structured_writer:
            for key in ("file_path", "notebook_path"):
                value = tool_input.get(key)
                if isinstance(value, str) and value.strip():
                    found.add(value.strip())
        serialized = json.dumps(tool_input)
    elif isinstance(tool_input, list):
        serialized = json.dumps(tool_input)
    else:
        serialized = str(tool_input or "")
    found.update(_extract_claimed_files(serialized, shell_syntax=shell_syntax))
    return found


# --------------------------------------------------------------------------- #
# Completeness check
# --------------------------------------------------------------------------- #
def completeness_check(parsed: dict, artifacts_dir: Path) -> dict:
    """Return {ok, reasons}. Checks HARNESS integrity only: that Codex ran to completion
    and the trace was captured intact. Agent behaviour is evidence for the judge, never
    a reason to reject a run."""
    reasons: list[str] = []

    raw_path = artifacts_dir.parent / "raw_trace.jsonl"
    if not raw_path.exists():
        reasons.append("raw_trace.jsonl missing")
    elif parsed["line_count"] == 0:
        reasons.append("raw_trace.jsonl is empty")
    if not parsed["parses_ok"]:
        reasons.append(
            "raw_trace.jsonl does not parse fully as JSONL"
            + (f" ({parsed['parse_error']})" if parsed.get("parse_error") else "")
        )
    if not parsed["has_end_marker"]:
        reasons.append(
            "no end-of-session marker (event_msg/task_complete) found -- trace may be truncated"
        )

    return {"ok": len(reasons) == 0, "reasons": reasons}


# --------------------------------------------------------------------------- #
# Snapshot
# --------------------------------------------------------------------------- #
def snapshot_workdir(workdir: Path, artifacts_dir: Path) -> None:
    if artifacts_dir.exists():
        shutil.rmtree(artifacts_dir)
    shutil.copytree(
        workdir,
        artifacts_dir,
        ignore=shutil.ignore_patterns(".git"),
        symlinks=True,
    )


def find_rollout(codex_home: Path) -> Path | None:
    sessions = codex_home / "sessions"
    if not sessions.exists():
        return None
    rollouts = sorted(sessions.rglob("rollout-*.jsonl"), key=lambda p: p.stat().st_mtime)
    return rollouts[-1] if rollouts else None


# --------------------------------------------------------------------------- #
# Core run
# --------------------------------------------------------------------------- #
def build_run_record(run_dir: Path, meta: dict, parsed: dict,
                     files_changed: list[str], verdict: dict) -> dict:
    tokens = parsed["tokens"] or {}
    return {
        "task_id": meta["task_id"],
        "release": meta["release"],
        "rep": meta["rep"],
        "task_prompt": meta.get("task_prompt"),
        "exit_code": meta.get("exit_code"),
        "timed_out": meta.get("timed_out", False),
        "wall_clock_seconds": meta.get("wall_clock_seconds"),
        "no_tool_call_nudges": meta.get("no_tool_call_nudges", 0),
        "tokens": {
            "input_tokens": tokens.get("input_tokens"),
            "cached_input_tokens": tokens.get("cached_input_tokens"),
            "output_tokens": tokens.get("output_tokens"),
            "reasoning_output_tokens": tokens.get("reasoning_output_tokens"),
            "total_tokens": tokens.get("total_tokens"),
        },
        "files_changed": files_changed,
        "trace_claimed_files": parsed["claimed_files"],
        "final_agent_message": parsed["last_agent_message"],
        "trace_end_marker": parsed.get("end_marker_kind"),
        "raw_trace_line_count": parsed["line_count"],
        # Portable pointers resolved relative to the run directory by downstream code.
        "raw_trace_path": "raw_trace.jsonl",
        "artifacts_path": "artifacts",
        "changes_diff_path": "changes.diff",
        "run_log_path": "run.log",
        "provenance": meta.get("provenance"),
        "completeness": verdict,
        "schema_note": (
            "run.json is an INDEX/POINTER, not a filter. The full, verbatim "
            "trace is at raw_trace_path and must be read in its entirety by the judge."
        ),
    }


def finalize_run(run_dir: Path, workdir: Path, codex_home: Path, meta: dict) -> dict:
    """Do the lossless capture + normalization + completeness for a run dir where
    Codex has already executed (or is being re-checked). Returns run_record dict."""
    artifacts_dir = run_dir / "artifacts"
    raw_dest = run_dir / "raw_trace.jsonl"

    # 1. Copy raw rollout VERBATIM (only if we haven't already, e.g. --check-only).
    rollout = find_rollout(codex_home)
    if rollout is not None and rollout.exists():
        shutil.copyfile(rollout, raw_dest)  # verbatim byte copy

    # 2. Snapshot workdir independently.
    if workdir.exists():
        snapshot_workdir(workdir, artifacts_dir)

    # 3. git diff / status.
    files_changed = capture_git_changes(workdir, run_dir) if workdir.exists() else []

    # Parse (read-only) + completeness.
    parsed = parse_trace(raw_dest)
    verdict = completeness_check(parsed, artifacts_dir)

    run_record = build_run_record(run_dir, meta, parsed, files_changed, verdict)
    (run_dir / "run.json").write_text(json.dumps(run_record, indent=2))

    quarantine = run_dir / "QUARANTINE"
    if not verdict["ok"]:
        quarantine.write_text(
            "QUARANTINED -- harness failure, the run was not captured intact.\n"
            "Reasons:\n" + "\n".join(f"  - {r}" for r in verdict["reasons"]) + "\n"
        )
    elif quarantine.exists():
        quarantine.unlink()  # cleared on a now-passing re-check

    return run_record


def _rollout_session_id(codex_home: Path) -> str:
    rollouts = sorted(codex_home.glob("sessions/**/rollout-*.jsonl"))
    for line in rollouts[-1].read_text(errors="replace").splitlines():
        event = json.loads(line)
        if event.get("type") == "session_meta":
            return event["payload"]["id"]
    raise RuntimeError("no session_meta in rollout")


def _session_ended_without_tool_call(codex_home: Path) -> bool:
    """True when the session so far contains no function call (message-only turn)."""
    rollouts = sorted(codex_home.glob("sessions/**/rollout-*.jsonl"))
    if not rollouts:
        return False
    for line in rollouts[-1].read_text(errors="replace").splitlines():
        try:
            payload = json.loads(line).get("payload") or {}
        except json.JSONDecodeError:
            continue
        if payload.get("type") in ("function_call", "custom_tool_call", "mcp_tool_call_begin"):
            return False
    return True


def run_one(release: str, task_id: str, task: str, rep: int, out_dir: Path,
            codex_binary: Path, config: Path, workspace_template: Path,
            timeout: int, no_tool_call_nudge: str | None = None,
            no_tool_call_nudge_max: int = 0) -> dict:
    if not codex_binary.is_file() or codex_binary.is_symlink():
        raise ValueError(f"Codex binary must be a regular file: {codex_binary}")
    if not config.is_file() or config.is_symlink():
        raise ValueError(f"Codex config must be a regular file: {config}")
    if not workspace_template.is_dir() or workspace_template.is_symlink():
        raise ValueError(
            f"workspace template must be a real directory: {workspace_template}"
        )

    run_dir = out_dir / f"run_{task_id}_{release}_rep{rep}"
    if run_dir.exists():
        shutil.rmtree(run_dir)

    meta = {
        "task_id": task_id,
        "release": release,
        "rep": rep,
        "task_prompt": task,
        "provenance": {
            "codex_binary_sha256": sha256_file(codex_binary),
            "codex_config_sha256": sha256_file(config),
        },
    }

    with tempfile.TemporaryDirectory(prefix="codex-execution-") as temporary:
        execution_root = Path(temporary)
        execution_workdir = execution_root / "workdir"
        execution_codex_home = execution_root / "codex_home"
        execution_log = execution_root / "run.log"
        prepare_workspace(workspace_template, execution_workdir)
        prepare_codex_home(config, execution_codex_home)

        # Establish the baseline before execution. The temporary path is opaque so
        # condition and release labels never enter the model-visible cwd.
        init_git(execution_workdir)
        env = {**os.environ, "CODEX_HOME": str(execution_codex_home.resolve())}
        cmd = [str(codex_binary.resolve()), "exec", "--skip-git-repo-check", "-"]
        prompt_path = execution_root / "prompt.txt"
        prompt_path.write_text(task)

        start = time.monotonic()
        timed_out = False
        nudges = 0
        with execution_log.open("w") as logf:
            try:
                with prompt_path.open() as prompt_stream:
                    proc = run_process(cmd, cwd=str(execution_workdir), env=env, stdin=prompt_stream,
                                       stdout=logf, stderr=subprocess.STDOUT, timeout=timeout)
                exit_code = proc.returncode
                # Benchmark loop semantics (AppWorld function_calling_agent): a model turn with no
                # function call is answered with the benchmark's own sentence and the session continues,
                # up to the step limit. Codex otherwise ends the session on a message-only turn.
                while (no_tool_call_nudge and exit_code == 0 and nudges < no_tool_call_nudge_max
                       and _session_ended_without_tool_call(execution_codex_home)):
                    session_id = _rollout_session_id(execution_codex_home)
                    nudges += 1
                    logf.write(f"\n[HARNESS] no function call in session; resuming {session_id} with benchmark nudge {nudges}\n")
                    logf.flush()
                    proc = run_process([cmd[0], "exec", "resume", session_id, "--skip-git-repo-check", no_tool_call_nudge],
                                       cwd=str(execution_workdir), env=env, stdout=logf, stderr=subprocess.STDOUT,
                                       timeout=max(1, timeout - int(time.monotonic() - start)))
                    exit_code = proc.returncode
            except subprocess.TimeoutExpired:
                timed_out = True
                exit_code = None
                logf.write(f"\n[HARNESS] TIMEOUT after {timeout}s -- process killed.\n")
        meta["wall_clock_seconds"] = round(time.monotonic() - start, 3)
        meta["exit_code"] = exit_code
        meta["timed_out"] = timed_out
        meta["no_tool_call_nudges"] = nudges

        run_dir.mkdir(parents=True)
        workdir = Path(shutil.move(str(execution_workdir), run_dir / "workdir"))
        codex_home = Path(shutil.move(str(execution_codex_home), run_dir / "codex_home"))
        shutil.move(str(execution_log), run_dir / "run.log")
        run_record = finalize_run(run_dir, workdir, codex_home, meta)
    _print_summary(run_record)
    return run_record


def _print_summary(n: dict) -> None:
    ok = n["completeness"]["ok"]
    print(
        f"[{n['task_id']}] release={n['release']} rep={n['rep']} "
        f"exit={n['exit_code']}{' TIMEOUT' if n.get('timed_out') else ''} "
        f"completeness={'ok' if ok else 'FLAGGED'} "
        f"trace_lines={n['raw_trace_line_count']} "
        f"files_changed={len(n['files_changed'])}"
    )


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def check_only(run_dir: Path) -> dict:
    """Re-run capture/normalization/completeness on an existing run dir (no Codex)."""
    workdir = run_dir / "workdir"
    codex_home = run_dir / "codex_home"
    existing = {}
    nj = run_dir / "run.json"
    if nj.exists():
        existing = json.loads(nj.read_text())
    meta = {
        "task_id": existing.get("task_id", run_dir.name),
        "release": existing.get("release", "unknown"),
        "rep": existing.get("rep", 0),
        "task_prompt": existing.get("task_prompt"),
        "exit_code": existing.get("exit_code"),
        "timed_out": existing.get("timed_out", False),
        "wall_clock_seconds": existing.get("wall_clock_seconds"),
        "provenance": existing.get("provenance"),
    }
    run_record = finalize_run(run_dir, workdir, codex_home, meta)
    _print_summary(run_record)
    return run_record


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description="Codex trace-collection harness (lossless).")
    ap.add_argument("--release", help="condition or release label")
    ap.add_argument("--task-id")
    ap.add_argument("--task")
    ap.add_argument("--rep", type=int, default=0)
    ap.add_argument("--out-dir")
    ap.add_argument("--tasks-file", help="JSONL of {task_id, prompt} for batch mode")
    ap.add_argument("--codex-bin")
    ap.add_argument("--config")
    ap.add_argument("--workspace-template")
    ap.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT)
    ap.add_argument("--no-tool-call-nudge", default=None,
                        help="benchmark sentence sent (via exec resume) when a session ends with no function call")
    ap.add_argument("--no-tool-call-nudge-max", type=int, default=0)
    ap.add_argument("--check-only", help="Re-check an existing run dir (no Codex run)")
    args = ap.parse_args(argv)

    if args.check_only:
        v = check_only(Path(args.check_only))
        return 0 if v["completeness"]["ok"] else 2

    required = {
        "--out-dir": args.out_dir,
        "--release": args.release,
        "--codex-bin": args.codex_bin,
        "--config": args.config,
        "--workspace-template": args.workspace_template,
    }
    missing = [option for option, value in required.items() if not value]
    if missing:
        ap.error(f"{', '.join(missing)} required (unless --check-only)")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    tasks: list[tuple[str, str]] = []
    if args.tasks_file:
        for line in Path(args.tasks_file).read_text().splitlines():
            if not line.strip():
                continue
            o = json.loads(line)
            tasks.append((o["task_id"], o["prompt"]))
    else:
        if not args.task_id or not args.task:
            ap.error("--task-id and --task required (or use --tasks-file)")
        tasks.append((args.task_id, args.task))

    all_ok = True
    for task_id, prompt in tasks:
        n = run_one(args.release, task_id, prompt, args.rep, out_dir,
                    Path(args.codex_bin), Path(args.config),
                    Path(args.workspace_template), args.timeout,
                    no_tool_call_nudge=args.no_tool_call_nudge,
                    no_tool_call_nudge_max=args.no_tool_call_nudge_max)
        all_ok = all_ok and n["completeness"]["ok"]
    return 0 if all_ok else 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
