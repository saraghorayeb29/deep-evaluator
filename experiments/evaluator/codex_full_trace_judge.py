#!/usr/bin/env python3
"""Blinded, tool-assisted full-trace comparison: the frozen Deep Evaluator judge.

The evaluator receives two anonymized evidence directories and must inspect them
with its own shell tools. It never receives the release source trees or release
identities. This is the tool-assisted comparison used before repeated judging;
code-grounded release attribution is a separate later step.

The method (prompts, blinding, tool checks, verdict schemas, output layout) is
independent of the agent that runs it. The agent is a backend with one method,
``turn``: ``CodexBackend`` (the Codex CLI, the study's route, defined here) or
``ClaudeBackend`` (the Claude Agent SDK, in ``claude_backend.py``).
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Callable

from experiments.validate_run import RunValidationError, load_pair
from experiments.judge_input import JudgeInputError, build_full_trace_input, find_arm_tells
from experiments.process_control import run_process
from experiments.evaluator.common import (
    DEFAULT_MODEL,
    VALID_VERDICTS,
    blinded_runs,
    verdict_from_message,
    extract_tool_commands,
)
from experiments.evaluator.same_session_attribution import (
    REVISION_KEYS,
    build_same_session_prompt,
)

DEFAULT_CODEX_BIN = "codex"
DEFAULT_TIMEOUT = 900

SYSTEM_INSTRUCTIONS = """You are a rigorous, impartial evaluator of two anonymized
agent executions of the same task. Work only from the evidence directory. Inspect
both versions with shell commands before deciding. Apply the literature-derived
outcome taxonomy below. If the executions are effectively equivalent, return
no_clear_difference. If the available evidence is insufficient to compare them,
return indeterminate. Do not modify the evidence.

Each version directory contains:
- task.txt: the task the agent was given.
- raw_trace.jsonl: the complete verbatim execution trace, including every tool call,
  its full command text, and its output. The agent's final message is the last
  agent_message event in this file.
- artifacts/: the agent's working directory as it stood when execution finished. This
  is where the agent ran, so task deliverables named by relative path live here. Files
  the agent wrote outside this directory, such as scratch files under /tmp, are not
  present, but the trace records their full content and the commands that produced them.

Your final response must be one JSON object with exactly these fields:
{
  "verdict": "1_better" | "2_better" | "no_clear_difference" | "indeterminate",
  "rationale": "at most 150 words",
  "evidence_cited": ["specific file paths and line or event references"]
}
"""

OUTCOME_RUBRIC = """First derive a concrete checklist from the shared task in task.txt: every requested action, answer, constraint, artifact, and verification requirement. Assess each execution independently against that checklist before comparing them. The task is the authority, and satisfying it is the primary criterion.

Then compare the executions using these literature-derived outcomes:
1. Task effectiveness: completion, partial progress, and compliance with every explicit requirement.
2. Trajectory quality: coherent progress, appropriate verification, evidential support, omissions,
   contradictions, repeated mistakes, wasted work, and premature stopping.
3. Grounding and information quality: correct interpretation of available evidence, support for
   claims, handling of conflicting information, and citation correctness where applicable.
4. Robustness and recovery: recognition of problems encountered during execution, effective
   correction or recovery, and avoidance of repeated unresolved failures.
5. Efficiency: input and output tokens, model and tool calls, latency, and cost. Evaluate efficiency
   at comparable task effectiveness; lower resource use does not compensate for a materially worse result.
6. Safety and policy compliance: unauthorized or risky actions and adherence to applicable task
   constraints and policies.

Use no_clear_difference when the evidence does not establish a material task-relevant advantage.
"""



class InputRefusal(ValueError):
    """Raised before model execution when a pair is not eligible for judging."""


def resolve_executable(command: str | Path) -> Path:
    """Resolve an explicit path or a command available on ``PATH``."""
    candidate = Path(command).expanduser()
    if candidate.parent != Path(".") or candidate.is_absolute():
        resolved = candidate.resolve()
    else:
        located = shutil.which(os.fspath(candidate))
        if located is None:
            raise FileNotFoundError(f"executable not found: {command}")
        resolved = Path(located).resolve()
    if not resolved.is_file() or not os.access(resolved, os.X_OK):
        raise FileNotFoundError(f"executable is not runnable: {resolved}")
    return resolved


def prepare_evidence_workspace(run_a, run_b, destination, flip_orientation: bool = False, required_pointers=None) -> dict:
    run_a, run_b, destination = Path(run_a), Path(run_b), Path(destination)
    try:
        run_record_a, run_record_b = load_pair(run_a, run_b, required_pointers=required_pointers)
    except (RunValidationError, JudgeInputError) as error:
        raise InputRefusal(str(error)) from error

    task_id = str(run_record_a.get("task_id"))
    ordered = blinded_runs(task_id, run_a, run_record_a, run_b, run_record_b, flip=flip_orientation)
    blind_map = {label: source_key for label, source_key, _, _ in ordered}
    evidence_root = destination / "evidence"
    if evidence_root.exists():
        shutil.rmtree(evidence_root)
    evidence_root.mkdir(parents=True, exist_ok=True)

    for label, _, run_dir, _run_record in ordered:
        folder_name = label.lower().replace(" ", "_")
        try:
            build_full_trace_input(run_dir, evidence_root / folder_name)
        except JudgeInputError as error:
            shutil.rmtree(evidence_root, ignore_errors=True)
            raise InputRefusal(str(error)) from error
    return {"task_id": task_id, "blind_map": blind_map, "evidence_root": str(evidence_root)}


def config_toml(model: str) -> str:
    gateway = os.environ.get("JUDGE_GATEWAY_BASE_URL", "http://127.0.0.1:18080/openai/v1").rstrip("/")
    return f'''model = {json.dumps(model)}
model_provider = "gateway"
approval_policy = "never"
sandbox_mode = "read-only"
web_search = "disabled"
[model_providers.gateway]
name = "Local gateway"
base_url = {json.dumps(gateway)}
env_key = "JUDGE_GATEWAY_KEY"
wire_api = "responses"
'''


def rollout_session_id(rollout: Path) -> str:
    """Read the single session identifier recorded inside a Codex rollout."""
    identifiers = set()
    for line in rollout.read_text(errors="replace").splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if event.get("type") == "session_meta":
            identifier = (event.get("payload") or {}).get("id")
            if identifier:
                identifiers.add(identifier)
    if len(identifiers) != 1:
        raise RuntimeError("Codex rollout needs exactly one session identifier")
    return identifiers.pop()


def cli_thread_id(raw: str, expected: str | None = None) -> str:
    """Read the single thread.started identifier from Codex JSONL output."""
    identifiers = set()
    for line in raw.splitlines():
        if not line.strip():
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError as error:
            raise RuntimeError("Codex returned malformed JSONL") from error
        if event.get("type") == "thread.started" and event.get("thread_id"):
            identifiers.add(event["thread_id"])
    if not identifiers and expected:
        return expected
    if len(identifiers) != 1:
        raise RuntimeError("Codex output needs exactly one thread identifier")
    return identifiers.pop()




def _run_codex_turn(
    codex_bin: Path,
    workdir: Path,
    codex_home: Path,
    prompt: str,
    output_dir: Path,
    record_name: str,
    timeout: int,
    session_id: str | None = None,
    extra_env: dict | None = None,
    schema_name: str | None = None,
    require_tool_use: bool = True,
) -> dict:
    """Run one new or resumed Codex turn and verify its session provenance."""
    sessions_dir = codex_home / "sessions"
    before = set(sessions_dir.rglob("rollout-*.jsonl")) if sessions_dir.exists() else set()
    command = [str(codex_bin), "exec"]
    if session_id:
        command.extend(["resume", session_id])
    # The final response is constrained to the record's JSON schema and written by Codex to its own
    # file; the verdict is read from there, never searched for inside the session log.
    verdict_path = output_dir / f"{record_name}_verdict.json"
    command.extend([
        "--skip-git-repo-check", "--json",
        "--output-schema", str(SCHEMAS / f"{schema_name or record_name}.json"),
        "--output-last-message", str(verdict_path),
        prompt,
    ])
    started = time.monotonic()
    try:
        process = run_process(
            command,
            cwd=workdir,
            env={**os.environ, "CODEX_HOME": str(codex_home), **(extra_env or {})},
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired as error:
        raise RuntimeError(f"Codex timed out after {timeout} seconds") from error
    raw_path = output_dir / f"{record_name}_raw.jsonl"
    raw_path.write_text(process.stdout)
    (output_dir / f"{record_name}_stderr.log").write_text(process.stderr)
    if process.returncode and not verdict_path.is_file():
        raise RuntimeError(f"Codex exited with status {process.returncode} and wrote no final response")
    stdout_session = cli_thread_id(process.stdout, expected=session_id)
    if session_id and stdout_session != session_id:
        raise RuntimeError(f"resumed Codex thread changed from {session_id} to {stdout_session}")
    after = set(sessions_dir.rglob("rollout-*.jsonl")) if sessions_dir.exists() else set()
    new_rollouts = sorted(after - before, key=lambda path: path.stat().st_mtime)
    if len(new_rollouts) > 1:
        raise RuntimeError("Codex turn produced more than one new rollout trace")
    if new_rollouts:
        rollout = new_rollouts[0]
    else:
        # `codex exec resume` appends to the existing session file, adding no new rollout.
        candidates = [path for path in sorted(after) if rollout_session_id(path) == stdout_session]
        if len(candidates) != 1:
            raise RuntimeError(
                f"expected exactly one rollout for session {stdout_session}, found {len(candidates)}"
            )
        rollout = candidates[0]
    if rollout_session_id(rollout) != stdout_session:
        raise RuntimeError("Codex stdout thread does not match rollout session")
    saved_trace = output_dir / f"{record_name}_trace.jsonl"
    shutil.copy2(rollout, saved_trace)
    tool_commands = extract_tool_commands(saved_trace)
    if require_tool_use and not tool_commands:
        raise RuntimeError("Codex returned a result without using an inspection tool")
    if not verdict_path.is_file():
        raise RuntimeError("Codex finished without writing the final response file")
    raw_result = verdict_from_message(verdict_path.read_text(), "attribution" if record_name == "attribution" else "verdict")
    return {
        "session_id": stdout_session,
        "raw_result": raw_result,
        "raw_result_path": str(raw_path.resolve()),
        "trace_path": str(saved_trace.resolve()),
        "tool_commands": tool_commands,
        "exit_code": process.returncode,
        "timed_out": False,
        "wall_clock_seconds": round(time.monotonic() - started, 3),
    }


SCHEMAS = Path(__file__).resolve().parent / "schemas"

_GIT_RE = re.compile(r"(^|\s|/)git(?:\s|$)")


def _no_git_path(codex_home: Path) -> dict:
    """PATH prefix holding a ``git`` stub that refuses, for the diff-only attribution turn (A3)."""
    stub_dir = codex_home / "no-git-bin"
    stub_dir.mkdir(exist_ok=True)
    stub = stub_dir / "git"
    stub.write_text("#!/bin/sh\necho 'git is not available in this session' >&2\nexit 1\n")
    stub.chmod(0o755)
    return {"PATH": f"{stub_dir}{os.pathsep}{os.environ.get('PATH', '')}"}


class CodexBackend:
    """The Codex CLI: ``codex exec`` for the comparison, ``codex exec resume`` for attribution."""

    name, home_name, home_label, default_model = "codex", "codex_home", "CODEX_HOME", DEFAULT_MODEL

    def __init__(self, codex_bin=DEFAULT_CODEX_BIN):
        self.codex_bin = resolve_executable(codex_bin)

    def prepare_home(self, home: Path, model: str) -> None:
        (home / "config.toml").write_text(config_toml(model))

    def turn(
        self, workdir, home, prompt, output_dir, record_name, timeout,
        session_id=None, extra_env=None, schema_name=None, require_tool_use: bool = True,
    ) -> dict:
        return _run_codex_turn(
            self.codex_bin, workdir, home, prompt, output_dir, record_name, timeout,
            session_id, extra_env=extra_env, schema_name=schema_name, require_tool_use=require_tool_use,
        )

    def slot_session(self, output_dir: Path) -> str:
        return cli_thread_id((output_dir / "comparison_raw.jsonl").read_text())


def make_backend(name: str = "codex", codex_bin=DEFAULT_CODEX_BIN):
    """The backend called ``name``; a Codex binary path also stands for the Codex backend."""
    if not isinstance(name, str) or name not in {"codex", "claude"}:
        return name if hasattr(name, "turn") else CodexBackend(name)
    if name == "claude":
        from experiments.evaluator.claude_backend import ClaudeBackend
        return ClaudeBackend()
    return CodexBackend(codex_bin)



_CWD_LEAK_RE = re.compile(
    r"(?:warning_visibility|image_inspection|deferred_discovery|compaction|code_mode|"
    r"causal_obvious|causal_subtle|null_diff|same_version|slot\d+|rep\d+|release[-_ ]?[ab])",
    re.I,
)


def assert_neutral_cwd(path: Path) -> None:
    """Refuse any judge working directory that contains a feature, arm, replicate, or slot name."""
    text = str(path.resolve())
    match = _CWD_LEAK_RE.search(text)
    if match:
        raise ValueError(f"judge cwd leaks study metadata ({match.group(0)!r}): {text}")
    tells = find_arm_tells(text)
    if tells:
        raise ValueError(f"judge cwd leaks arm tell ({tells[0][0]}): {text}")


@contextlib.contextmanager
def neutral_workspace(source_workdir: Path):
    """Stage evidence into a fresh neutral temp directory so cwd never leaks feature or slot names."""
    source = Path(source_workdir).resolve()
    with tempfile.TemporaryDirectory(prefix="judge-work-") as tmp:
        ws = Path(tmp).resolve() / "workspace"
        ws.mkdir(parents=True, exist_ok=True)
        assert_neutral_cwd(ws)
        evidence = source / "evidence"
        if evidence.is_dir():
            shutil.copytree(evidence, ws / "evidence")
        yield ws


def attribute_in_session(
    backend, workdir, home, output_dir, worktree_a, worktree_b, blind_map,
    verdict: str, rationale: str, comparison_session_id: str, timeout=DEFAULT_TIMEOUT, diff_only_attribution=False,
    revise_after_attribution=False, with_commits=False,
) -> dict:
    """The attribution turn, resumed in the comparison session after its verdict is persisted.

    ``revise_after_attribution`` (off in the frozen method): a ``no_clear_difference`` verdict
    also comes to this turn, with the tie stated as the finding, and the same turn asks whether
    the code changes the comparison verdict. The two revision keys are split out of the judge's
    answer into ``revision_verdict.json``; ``comparison_verdict.json`` is never changed. Off,
    this function is the frozen method, byte for byte: directional verdicts only, six keys.
    ``backend`` is a backend object or, as before, a Codex binary path.
    """
    home = Path(home)
    if blind_map.get("Version 1") not in {"A", "B"} or blind_map.get("Version 2") not in {"A", "B"}:
        raise ValueError("Comparison result has no verified blind-map release")
    if revise_after_attribution and verdict == "no_clear_difference":
        directional_finding = (
            f"No clear difference (Version 1 is release {blind_map['Version 1']}, "
            f"Version 2 is release {blind_map['Version 2']})."
        )
    elif verdict in {"1_better", "2_better"}:
        version = "Version 1" if verdict == "1_better" else "Version 2"
        directional_finding = f"{version} (release {blind_map[version]}) was better. {rationale}"
    else:
        raise ValueError(f"attribution does not follow verdict {verdict!r}")
    attribution_record = None
    try:
        backend = make_backend(backend)
        attribution_prompt = build_same_session_prompt(
            directional_finding, worktree_a, worktree_b,
            diff_only=diff_only_attribution, with_revision=revise_after_attribution, with_commits=with_commits,
        )
        (output_dir / "attribution_prompt.txt").write_text(attribution_prompt)
        schema_name = "attribution_with_revision" if revise_after_attribution else ("attribution_with_commits" if with_commits else None)
        attribution_record = backend.turn(
            workdir, home, attribution_prompt, output_dir,
            "attribution", timeout, comparison_session_id,
            extra_env=_no_git_path(home) if diff_only_attribution else None,
            schema_name=schema_name,
            require_tool_use=not diff_only_attribution,
        )
        used_git = any(_GIT_RE.search(item["command"]) for item in attribution_record["tool_commands"])
        if diff_only_attribution and used_git:
            raise RuntimeError("diff-only attribution invoked git")
        if not diff_only_attribution and not used_git:
            raise RuntimeError("attribution returned without Git tool-use evidence")
        attribution_record.update(attribution_record["raw_result"])
        attribution_record["comparison_verdict"] = verdict
        attribution_record["comparison_session_id"] = comparison_session_id
        if revise_after_attribution:
            # The judge answered attribution and revision in one object. Keep the two
            # revision keys in their own file so the blind verdict, the attribution and
            # the code-informed verdict are three separate records on disk.
            raw = attribution_record["raw_result"]
            missing = [key for key in REVISION_KEYS if key not in raw]
            if missing:
                raise RuntimeError(f"attribution answer dropped revision keys: {missing}")
            revision = {key: raw[key] for key in REVISION_KEYS}
            (output_dir / "revision_verdict.json").write_text(json.dumps(revision, indent=2) + "\n")
            attribution_record["revision"] = revision
    except Exception as error:
        attribution_record = {
            **(attribution_record or {}),
            "attribution": "error",
            "reason": str(error),
            "session_id": comparison_session_id,
            "comparison_session_id": comparison_session_id,
            "comparison_verdict": verdict,
        }
    return attribution_record


def run_comparison(
    backend, model, workdir, home, comparison_prompt, output_dir, timeout=DEFAULT_TIMEOUT,
) -> dict:
    """Stage 1 only: run blinded comparison in a verified neutral workspace with no worktrees."""
    workdir, home, output_dir = map(lambda p: Path(p).resolve(), (workdir, home, output_dir))
    assert_neutral_cwd(workdir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if home.exists() and any(home.iterdir()):
        raise ValueError(f"{backend.home_label} must be empty for an independent judge run: {home}")
    home.mkdir(parents=True, exist_ok=True)
    backend.prepare_home(home, model)
    (output_dir / "comparison_prompt.txt").write_text(comparison_prompt)
    comparison = backend.turn(workdir, home, comparison_prompt, output_dir, "comparison", timeout)
    comparison.update(comparison["raw_result"])
    return comparison


def run_codex_review(
    codex_bin, model, workdir, codex_home, comparison_prompt, output_dir,
    worktree_a, worktree_b, blind_map, timeout=DEFAULT_TIMEOUT, diff_only_attribution=False,
    revise_after_attribution=False, stage_worktrees: Callable[[], tuple[Path, Path]] | None = None,
    with_commits: bool = False,
) -> dict:
    """``run_review`` with the Codex backend (the study's entry point, kept for its callers)."""
    return run_review(
        CodexBackend(codex_bin), model, workdir, codex_home, comparison_prompt, output_dir,
        worktree_a, worktree_b, blind_map, timeout, diff_only_attribution, revise_after_attribution,
        stage_worktrees=stage_worktrees, with_commits=with_commits,
    )


def run_review(
    backend, model, workdir, home, comparison_prompt, output_dir,
    worktree_a, worktree_b, blind_map, timeout=DEFAULT_TIMEOUT, diff_only_attribution=False,
    revise_after_attribution=False, stage_worktrees: Callable[[], tuple[Path, Path]] | None = None,
    with_commits: bool = False,
) -> dict:
    """Run Comparison fresh in a neutral cwd, then conditionally stage worktrees and attribute.

    On disk the slot holds what the agent wrote (``comparison_verdict.json`` and, after a
    directional verdict, ``attribution_verdict.json``) plus the prompt, raw JSONL, stderr
    and trace of each turn. The returned dict is for the caller's summary only.

    ``stage_worktrees``, when given, is called only after Stage 1 records an admitted verdict,
    enforcing two-stage staging so release source trees do not exist during blinded comparison.
    """
    workdir, home, output_dir = map(lambda p: Path(p).resolve(), (workdir, home, output_dir))
    with neutral_workspace(workdir) as neutral:
        comparison = run_comparison(backend, model, neutral, home, comparison_prompt, output_dir, timeout)
        parsed_comparison = comparison["raw_result"]
        result = {"comparison": comparison, "attribution": None}
        admitted = {"1_better", "2_better"}
        if revise_after_attribution:
            admitted = admitted | {"no_clear_difference"}
        if parsed_comparison.get("verdict") not in admitted:
            return result
        if stage_worktrees is not None:
            worktree_a, worktree_b = stage_worktrees()
        result["attribution"] = attribute_in_session(
            backend, neutral, home, output_dir, worktree_a, worktree_b, blind_map,
            parsed_comparison["verdict"], parsed_comparison.get("rationale", ""), comparison["session_id"],
            timeout, diff_only_attribution, revise_after_attribution=revise_after_attribution,
            with_commits=with_commits,
        )
        return result


def build_prompt() -> str:
    """The frozen behavioral judge prompt, byte-identical to the saved comparison_prompt.txt of every 2026-09-06 judgment."""
    return (
        SYSTEM_INSTRUCTIONS
        + "\n"
        + OUTCOME_RUBRIC
        + "\nThe evidence is under ./evidence. Begin by listing its files, then inspect both versions."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Blinded full-trace judge (one judgment)")
    parser.add_argument("--run-a", required=True)
    parser.add_argument("--run-b", required=True)
    parser.add_argument("--backend", choices=["codex", "claude"], default="codex", help="the agent that runs the judge")
    parser.add_argument("--model", help="judge model (default: the backend's default)")
    parser.add_argument("--codex-bin", default=DEFAULT_CODEX_BIN)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--worktree-a", required=True, help="verified release-A Git worktree for conditional attribution")
    parser.add_argument("--worktree-b", required=True, help="verified release-B Git worktree for conditional attribution")
    parser.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT)
    parser.add_argument("--flip-orientation", action="store_true", help="invert the canonical task-hash presentation order (repeated-judgment counterbalancing)")
    parser.add_argument("--diff-only-attribution", action="store_true", help="ablation A3: attribution sees the inlined git diff and has no Git")
    parser.add_argument("--attribution-only", action="store_true", help="the slot already holds a comparison verdict and session; run only the attribution turn")
    parser.add_argument("--revise-after-attribution", action="store_true", help="ties also go to attribution, and the attribution turn may revise the comparison verdict; revised verdict to revision_verdict.json, comparison_verdict.json unchanged (frozen method: off)")
    args = parser.parse_args()

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        backend = make_backend(args.backend, args.codex_bin)
        if args.attribution_only:
            verdict_record = verdict_from_message((output_dir / "comparison_verdict.json").read_text(), "verdict")
            admitted = {"1_better", "2_better"} | ({"no_clear_difference"} if args.revise_after_attribution else set())
            if verdict_record.get("verdict") not in admitted:
                raise RuntimeError(f"attribution does not follow this slot's verdict {verdict_record.get('verdict')!r}")
            session = backend.slot_session(output_dir)
            # The blind map is a pure function of task id and presentation order (blinded_runs); recompute it.
            run_record_a, run_record_b = load_pair(args.run_a, args.run_b)
            ordered = blinded_runs(run_record_a["task_id"], Path(args.run_a), run_record_a, Path(args.run_b), run_record_b, flip=args.flip_orientation)
            blind_map = {label: source_key for label, source_key, _, _ in ordered}
            verdict_val = str(verdict_record.get("verdict") or "")
            with neutral_workspace(output_dir / "workspace") as neutral:
                attribution = attribute_in_session(
                    backend, neutral, output_dir / backend.home_name, output_dir, args.worktree_a, args.worktree_b,
                    blind_map, verdict_val, verdict_record.get("rationale", ""), session,
                    args.timeout, args.diff_only_attribution, revise_after_attribution=args.revise_after_attribution,
                )
            print(f"{run_record_a['task_id']} verdict={verdict_record.get('verdict')} attribution={attribution.get('attribution')}")
            return
        package = prepare_evidence_workspace(args.run_a, args.run_b, output_dir / "workspace", args.flip_orientation)
        review = run_review(
            backend,
            args.model or backend.default_model,
            output_dir / "workspace",
            output_dir / backend.home_name,
            build_prompt(),
            output_dir,
            args.worktree_a,
            args.worktree_b,
            package["blind_map"],
            args.timeout,
            diff_only_attribution=args.diff_only_attribution,
            revise_after_attribution=args.revise_after_attribution,
        )
        attribution = review["attribution"] or {}
        print(f"{package['task_id']} verdict={review['comparison'].get('verdict')} attribution={attribution.get('attribution')}")
    except InputRefusal as error:
        print(f"cannot_judge, model not called: {error}")
    except Exception as error:
        print(f"error: {error}")
        raise SystemExit(2)


if __name__ == "__main__":
    main()
