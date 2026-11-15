#!/usr/bin/env python3
"""Adapt one released AutoResearchEval paper-rollout record to the shared run contract.

This adapter is intentionally narrow.  It consumes the task-directory and trajectory
shapes documented at AutoResearchEval revision 6349914ed1838b0531a564522766a30640fc94fd:
``instruction.md``/``task.toml``/``tests/task_meta.json`` plus a trajectory envelope
containing ``task_id``, ``report_md``, ``decision``, and one native harness log.
It does not claim that this representation covers the repository's separate IR/live-
recompute pathway.  Unsupported or ambiguous shapes are rejected.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import mimetypes
import os
import shutil
import stat
import tempfile
import tomllib
from pathlib import Path
from typing import Any

from experiments.trace_collection.collect_trace import claimed_files_from_tool_call, completeness_check
from experiments.validate_run import RunValidationError, load_requirements

SOURCE_REVISION = "6349914ed1838b0531a564522766a30640fc94fd"
TASK_KINDS = ("open-ended-discovery", "target-anchored-optimization")
LOG_FIELDS = {"claude_log": "claude-code-stream-json", "gemini_log": "gemini-cli-stream-json"}
KNOWN_LOG_FIELDS = (*LOG_FIELDS, "codex_log")
_GEMINI_MARKER = "----- RAW stream-json -----"


class AdapterError(ValueError):
    """Raised before an incomplete or misleading standardized run can be emitted."""


def _load_object(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise AdapterError(f"{label} must be readable UTF-8 JSON: {error}") from error
    if not isinstance(value, dict):
        raise AdapterError(f"{label} must contain a JSON object")
    return value


def _require_file(path: Path, label: str) -> Path:
    if path.is_symlink() or not path.is_file():
        raise AdapterError(f"{label} must be a regular file: {path}")
    return path


def _validate_tree(root: Path) -> None:
    if root.is_symlink() or not root.is_dir():
        raise AdapterError(f"workspace must be a real directory: {root}")
    for base, dirs, files in os.walk(root, followlinks=False):
        for name in [*dirs, *files]:
            path = Path(base) / name
            mode = path.lstat().st_mode
            if stat.S_ISLNK(mode):
                raise AdapterError(f"workspace symlink is not allowed: {path.relative_to(root)}")
            if not (stat.S_ISDIR(mode) or stat.S_ISREG(mode)):
                raise AdapterError(f"workspace special file is not allowed: {path.relative_to(root)}")


def _task_metadata(task_dir: Path) -> tuple[str, str]:
    instruction = _require_file(task_dir / "instruction.md", "instruction.md").read_text(encoding="utf-8")
    if not instruction.strip():
        raise AdapterError("instruction.md must not be empty")
    try:
        task_toml = tomllib.loads(_require_file(task_dir / "task.toml", "task.toml").read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as error:
        raise AdapterError(f"task.toml is invalid: {error}") from error
    metadata = task_toml.get("metadata")
    verifier = task_toml.get("verifier")
    if not isinstance(metadata, dict) or metadata.get("benchmark") != "SciDiscovery":
        raise AdapterError("task.toml must identify the released SciDiscovery task representation")
    if not isinstance(verifier, dict) or verifier.get("module") != "tests.evaluate":
        raise AdapterError("task.toml verifier.module must be 'tests.evaluate'")
    task_id = metadata.get("instance_id")
    if not isinstance(task_id, str) or not task_id.strip():
        raise AdapterError("task.toml metadata.instance_id must be a non-empty string")
    meta_path = _require_file(task_dir / "tests" / "task_meta.json", "tests/task_meta.json")
    task_meta = _load_object(meta_path, "tests/task_meta.json")
    rubric = task_meta.get("rubric")
    if not isinstance(rubric, dict) or rubric.get("task_id") != task_id:
        raise AdapterError("tests/task_meta.json rubric.task_id must match task.toml instance_id")
    return task_id, instruction


def _select_log(trajectory: dict[str, Any]) -> tuple[str, str, str]:
    present = [field for field in KNOWN_LOG_FIELDS if field in trajectory]
    if len(present) != 1:
        raise AdapterError("trajectory must contain exactly one supported log field")
    field = present[0]
    if field == "codex_log":
        raise AdapterError(
            "codex_log is an unsupported lossy transcript shape; supply a structured released "
            "Claude or Gemini trajectory rather than claiming complete retrieval evidence"
        )
    raw = trajectory[field]
    if not isinstance(raw, str) or not raw:
        raise AdapterError(f"{field} must be a non-empty string")
    if field == "gemini_log":
        if _GEMINI_MARKER not in raw:
            raise AdapterError("gemini_log requires the released RAW stream-json tail")
        raw_stream = raw.rsplit(_GEMINI_MARKER, 1)[1]
        if raw_stream.startswith("\r\n"):
            raw_stream = raw_stream[2:]
        elif raw_stream.startswith("\n"):
            raw_stream = raw_stream[1:]
        if not raw_stream.strip():
            raise AdapterError("gemini_log RAW stream-json tail is empty")
        return field, LOG_FIELDS[field], raw
    return field, LOG_FIELDS[field], raw


def _json_objects_from_lines(text: str, label: str) -> list[dict[str, Any]]:
    objects: list[dict[str, Any]] = []
    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as error:
            raise AdapterError(f"{label} line {number} is not valid JSON: {error}") from error
        if not isinstance(value, dict):
            raise AdapterError(f"{label} line {number} must contain an object")
        objects.append(value)
    if not objects:
        raise AdapterError(f"{label} contains no JSON events")
    return objects


def _content_text(value: Any) -> Any:
    """Retain native result content; no clipping or lossy string coercion."""
    return value


def _retrieval_evidence(field: str, raw: str) -> dict[str, Any]:
    if field == "claude_log":
        events = _json_objects_from_lines(raw, "claude_log")
        uses: dict[str, dict[str, Any]] = {}
        results: dict[str, Any] = {}
        for event in events:
            message_value = event.get("message")
            message: dict[str, Any] = message_value if isinstance(message_value, dict) else {}
            content = message.get("content")
            if not isinstance(content, list):
                continue
            if event.get("type") == "assistant":
                for block in content:
                    if isinstance(block, dict) and block.get("type") == "tool_use" and block.get("name") in {"WebSearch", "WebFetch"}:
                        identifier = block.get("id")
                        if not isinstance(identifier, str) or not identifier:
                            raise AdapterError("retrieval tool_use is missing an id")
                        uses[identifier] = {"tool": block["name"], "input": block.get("input", {})}
            elif event.get("type") == "user":
                for block in content:
                    if isinstance(block, dict) and block.get("type") == "tool_result":
                        identifier = block.get("tool_use_id")
                        if isinstance(identifier, str):
                            results[identifier] = _content_text(block.get("content"))
        calls = []
        for identifier, use in uses.items():
            if identifier not in results:
                raise AdapterError(f"retrieval call {identifier!r} has no tool result")
            calls.append({"call_id": identifier, **use, "result": results[identifier]})
        return {"schema": "autoresearch-eval-retrieval-v1", "harness": LOG_FIELDS[field], "calls": calls}

    stream = raw.rsplit(_GEMINI_MARKER, 1)[1].lstrip("\r\n")
    events = _json_objects_from_lines(stream, "gemini RAW stream-json")
    results: dict[str, Any] = {}
    for event in events:
        if event.get("type") == "tool_result" and isinstance(event.get("tool_id"), str):
            results[event["tool_id"]] = _content_text(event.get("output"))
    calls = []
    for event in events:
        if event.get("type") != "tool_use" or event.get("tool_name") not in {"google_web_search", "web_fetch"}:
            continue
        identifier = event.get("tool_id")
        if not isinstance(identifier, str) or identifier not in results:
            raise AdapterError("Gemini retrieval tool_use has no paired tool_result")
        calls.append(
            {
                "call_id": identifier,
                "tool": event["tool_name"],
                "input": event.get("parameters", {}),
                "result": results[identifier],
            }
        )
    return {"schema": "autoresearch-eval-retrieval-v1", "harness": LOG_FIELDS[field], "calls": calls}


def _write_trace(path: Path, harness: str, raw: str) -> None:
    # One wrapper record per native line keeps raw text (including line endings) exactly
    # reconstructable while ensuring raw_trace.jsonl itself is valid JSONL.
    with path.open("w", encoding="utf-8", newline="\n") as output:
        for index, chunk in enumerate(raw.splitlines(keepends=True), 1):
            output.write(json.dumps({"sequence": index, "harness": harness, "raw": chunk}, ensure_ascii=False) + "\n")
    if not raw.splitlines(keepends=True):
        raise AdapterError("native trace is empty")


def _native_trace_completeness(field: str, raw: str, artifacts: Path) -> dict[str, Any]:
    """Map a released harness stream into the shared collector completeness contract."""
    stream = raw if field == "claude_log" else raw.rsplit(_GEMINI_MARKER, 1)[1].lstrip("\r\n")
    events = _json_objects_from_lines(stream, LOG_FIELDS[field])
    claimed_files: set[str] = set()
    if field == "claude_log":
        for event in events:
            message = event.get("message")
            content = message.get("content") if isinstance(message, dict) else None
            if event.get("type") != "assistant" or not isinstance(content, list):
                continue
            for block in content:
                if not isinstance(block, dict) or block.get("type") != "tool_use":
                    continue
                claimed_files.update(
                    claimed_files_from_tool_call(block.get("name"), block.get("input"))
                )
    else:
        for event in events:
            if event.get("type") != "tool_use":
                continue
            claimed_files.update(
                claimed_files_from_tool_call(event.get("tool_name"), event.get("parameters"))
            )

    parsed = {
        "line_count": len(events),
        "parses_ok": True,
        "parse_error": None,
        "has_end_marker": events[-1].get("type") == "result",
        "claimed_files": sorted(claimed_files),
    }
    return completeness_check(parsed, artifacts)


def _copy_workspace(source: Path, destination: Path) -> None:
    _validate_tree(source)
    shutil.copytree(source, destination, copy_function=shutil.copy2)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _manifest(artifacts: Path) -> dict[str, Any]:
    files = []
    for path in sorted(p for p in artifacts.rglob("*") if p.is_file() and p.name != "manifest.json"):
        media_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        files.append(
            {
                "path": path.relative_to(artifacts).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": _sha256(path),
                "media_type": media_type,
            }
        )
    return {"schema": "standard-run-artifact-manifest-v1", "files": files}


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _validate_requirements(path: Path) -> None:
    try:
        load_requirements(_require_file(path, "requirements.json"))
    except RunValidationError as error:
        raise AdapterError(str(error)) from error


def adapt_run(
    *,
    task_dir: str | Path,
    trajectory_path: str | Path,
    workspace_dir: str | Path,
    verifier_result_path: str | Path,
    changes_diff_path: str | Path,
    output_dir: str | Path,
    task_kind: str,
    requirements_path: str | Path | None = None,
) -> Path:
    """Create one immutable standard run from captured, already-executed inputs."""
    if task_kind not in TASK_KINDS:
        raise AdapterError(f"unsupported task kind {task_kind!r}; choose one of {TASK_KINDS}")
    task_dir = Path(task_dir).resolve()
    trajectory_path = _require_file(Path(trajectory_path).resolve(), "trajectory")
    workspace_dir = Path(workspace_dir).resolve()
    verifier_result_path = _require_file(Path(verifier_result_path).resolve(), "verifier result")
    changes_diff_path = _require_file(Path(changes_diff_path).resolve(), "changes.diff")
    output_path = Path(output_dir).expanduser().absolute()
    if os.path.lexists(output_path):
        raise AdapterError(f"output directory already exists: {output_path}")
    output_dir = output_path.resolve(strict=False)
    if output_dir == workspace_dir or workspace_dir in output_dir.parents:
        raise AdapterError("output directory must be outside the input workspace")

    task_id, task_prompt = _task_metadata(task_dir)
    trajectory = _load_object(trajectory_path, "trajectory")
    if trajectory.get("task_id") != task_id:
        raise AdapterError("trajectory task_id must match the materialized task")
    field, harness, raw_log = _select_log(trajectory)

    report = trajectory.get("report_md")
    decision = trajectory.get("decision")
    if not isinstance(report, str) or not report.strip():
        raise AdapterError("trajectory.report_md must be a non-empty string")
    if not isinstance(decision, dict):
        raise AdapterError("trajectory.decision must be an object")
    workspace_report = _require_file(workspace_dir / "report.md", "workspace report.md").read_text(encoding="utf-8")
    workspace_decision = _load_object(_require_file(workspace_dir / "decision.json", "workspace decision.json"), "workspace decision.json")
    if workspace_report != report:
        raise AdapterError("trajectory report_md does not match the authoritative workspace report.md")
    if workspace_decision != decision:
        raise AdapterError("trajectory decision does not match the authoritative workspace decision.json")

    verifier = _load_object(verifier_result_path, "verifier result")
    reward = verifier.get("reward")
    if not isinstance(reward, (int, float)) or isinstance(reward, bool):
        raise AdapterError("verifier result reward must be numeric")
    dims = verifier.get("dims", {})
    if not isinstance(dims, dict):
        raise AdapterError("verifier result dims must be an object")
    for key in ("reward", "reason", "dims"):
        if key in trajectory and trajectory[key] != verifier.get(key):
            raise AdapterError(f"verifier result {key} disagrees with the trajectory envelope")

    requirements = Path(requirements_path).resolve() if requirements_path is not None else None
    if requirements is not None:
        _validate_requirements(requirements)
    _validate_tree(workspace_dir)
    retrieval = _retrieval_evidence(field, raw_log)

    output_dir.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{output_dir.name}.tmp-", dir=output_dir.parent))
    try:
        artifacts = temporary / "artifacts"
        artifacts.mkdir()
        _copy_workspace(workspace_dir, artifacts / "workspace")
        shutil.copy2(workspace_dir / "report.md", artifacts / "report.md")
        shutil.copy2(workspace_dir / "decision.json", artifacts / "decision.json")
        _write_json(artifacts / "retrieval_evidence.json", retrieval)
        _write_json(artifacts / "manifest.json", _manifest(artifacts))
        _write_trace(temporary / "raw_trace.jsonl", harness, raw_log)
        shutil.copy2(changes_diff_path, temporary / "changes.diff")
        if requirements is not None:
            shutil.copyfile(requirements, temporary / "requirements.json")

        timeout = str(verifier.get("reason", "")).startswith("timeout")
        completeness = _native_trace_completeness(field, raw_log, artifacts)
        run_record = {
            "task_id": task_id,
            "task_prompt": task_prompt,
            "final_agent_message": report,
            "timed_out": timeout,
            "exit_code": 124 if timeout else 0,
            "raw_trace_path": "raw_trace.jsonl",
            "artifacts_path": "artifacts",
            "changes_diff_path": "changes.diff",
            "completeness": completeness,
            "provenance": {
                "benchmark": "AutoResearchEval",
                "source_revision": SOURCE_REVISION,
                "representation": "released-paper-rollout-envelope-v6",
                "task_kind": task_kind,
                "harness_log": harness,
                "input_sha256": {
                    "task_instruction": _sha256(task_dir / "instruction.md"),
                    "task_metadata": _sha256(task_dir / "tests" / "task_meta.json"),
                    "trajectory": _sha256(trajectory_path),
                    "workspace_manifest": _sha256(artifacts / "manifest.json"),
                    "verifier_result": _sha256(verifier_result_path),
                    "changes_diff": _sha256(changes_diff_path),
                    **({"requirements": _sha256(requirements)} if requirements is not None else {}),
                },
            },
        }
        _write_json(temporary / "run.json", run_record)
        _write_json(
            temporary / "benchmark_result.json",
            {
                "scorer": "AutoResearchEval native discovery verifier",
                "scorer_revision": SOURCE_REVISION,
                "score": reward,
                "components": dims,
                "native_output": verifier,
            },
        )
        temporary.rename(output_dir)
    except Exception:
        shutil.rmtree(temporary, ignore_errors=True)
        raise
    return output_dir


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Convert one captured AutoResearchEval paper rollout into a complete standard run."
    )
    parser.add_argument("--task-dir", required=True, help="materialized task directory")
    parser.add_argument("--trajectory", required=True, help="released trajectory-envelope JSON")
    parser.add_argument("--workspace", required=True, help="complete final workspace snapshot")
    parser.add_argument("--verifier-result", required=True, help="native verifier JSON, copied into benchmark_result.json")
    parser.add_argument("--changes-diff", required=True, help="captured execution/workspace diff; never synthesized")
    parser.add_argument("--requirements", help="pre-output frozen requirements JSON; copied byte-for-byte")
    parser.add_argument("--task-kind", required=True, choices=TASK_KINDS, help="explicit benchmark task mode; never inferred")
    parser.add_argument("--output", required=True, help="new standard-run directory (must not exist)")
    return parser


def main() -> int:
    args = _parser().parse_args()
    try:
        output = adapt_run(
            task_dir=args.task_dir,
            trajectory_path=args.trajectory,
            workspace_dir=args.workspace,
            verifier_result_path=args.verifier_result,
            changes_diff_path=args.changes_diff,
            output_dir=args.output,
            task_kind=args.task_kind,
            requirements_path=args.requirements,
        )
    except AdapterError as error:
        raise SystemExit(f"error: {error}") from error
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
