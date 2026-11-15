#!/usr/bin/env python3
"""Convert one persisted ASI-Bench result into the paper's standard run layout.

This adapter is intentionally standalone and uses only the Python standard library.
See README.md beside this file for the CLI and provenance contract.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any, NoReturn

from experiments.trace_collection.collect_trace import completeness_check, parse_trace
from experiments.validate_run import RunValidationError, load_requirements

ASI_RESULT_REQUIRED_KEYS = frozenset(
    {
        "instance_id",
        "task_id",
        "prompt_level",
        "agent_name",
        "gates_passed",
        "gate_results",
        "score_results",
        "final_score",
        "status",
    }
)
SUPPORTED_RESULT_SCHEMA_VERSIONS = {0, 1}
DEFAULT_SCORER_NAME = "ASI-Bench task-specific public scorer"
LOCAL_SCORER_NAME = "ASI-Bench seed31415 public local scorer"


class AdapterError(ValueError):
    """Raised when source evidence cannot form a complete standard run."""


def _fail(message: str) -> NoReturn:
    raise AdapterError(message)


def _load_object(path: Path, label: str) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise AdapterError(f"{label} is not readable valid UTF-8 JSON: {error}") from error
    if not isinstance(value, dict):
        _fail(f"{label} must contain a JSON object")
    return value


def _read_nonempty_text(path: Path, label: str) -> str:
    try:
        value = path.read_text(encoding="utf-8")
    except (OSError, UnicodeError) as error:
        raise AdapterError(f"{label} is not readable UTF-8 text: {error}") from error
    if not value.strip():
        _fail(f"{label} must not be empty")
    return value


def _validate_requirements(path: Path) -> None:
    try:
        load_requirements(path)
    except RunValidationError as error:
        raise AdapterError(str(error)) from error


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _relative_file_paths(root: Path) -> list[str]:
    paths: list[str] = []
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            _fail(f"artifact symlinks are not accepted: {path.relative_to(root).as_posix()}")
        if path.is_file():
            paths.append(path.relative_to(root).as_posix())
        elif not path.is_dir():
            _fail(f"unsupported artifact entry: {path.relative_to(root).as_posix()}")
    return paths


def _validate_result(result: dict[str, Any]) -> None:
    missing = sorted(ASI_RESULT_REQUIRED_KEYS - result.keys())
    if missing:
        _fail(f"ASI-Bench result is missing required keys: {', '.join(missing)}")
    schema_version = result.get("result_schema_version", 0)
    if isinstance(schema_version, bool) or schema_version not in SUPPORTED_RESULT_SCHEMA_VERSIONS:
        _fail(f"unsupported ASI-Bench result_schema_version: {schema_version!r}")
    for field in ("instance_id", "task_id", "prompt_level", "agent_name", "status"):
        if not isinstance(result.get(field), str) or not result[field].strip():
            _fail(f"ASI-Bench result.{field} must be a non-empty string")
    if not isinstance(result["gate_results"], list):
        _fail("ASI-Bench result.gate_results must be an array")
    if not isinstance(result["score_results"], list):
        _fail("ASI-Bench result.score_results must be an array")
    score = result["final_score"]
    if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score):
        _fail("ASI-Bench result.final_score must be a finite number")


def _local_score(report_path: Path, result: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    report = _load_object(report_path, "ASI-Bench local score report")
    if report.get("schema_version") != 1 or report.get("repo") != "seed31415":
        _fail("local score report must be schema_version 1 for repo seed31415")
    if report.get("official") is not False or report.get("score_scope") != "public_local":
        _fail("local score report must identify a non-official public_local score")
    rows = report.get("results")
    if not isinstance(rows, list):
        _fail("local score report.results must be an array")
    identity = (result["task_id"], result["instance_id"], result["prompt_level"], result.get("attempt", 1))
    matches = [
        row for row in rows
        if isinstance(row, dict)
        and (row.get("task_id"), row.get("instance_id"), row.get("prompt_level"), row.get("attempt", 1)) == identity
    ]
    if len(matches) != 1:
        _fail(f"local score report must contain exactly one row matching {identity!r}")
    row = matches[0]
    if row.get("scorer_internal_error") is not False:
        _fail("matching local score row has a scorer internal error")
    score = row.get("final_score")
    if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(score):
        _fail("matching local score row.final_score must be a finite number")
    if not isinstance(row.get("gate_results"), list) or not isinstance(row.get("score_results"), list):
        _fail("matching local score row must contain gate_results and score_results arrays")
    return report, row


def _declared_outputs(result: dict[str, Any], outputs_dir: Path) -> list[dict[str, Any]]:
    agent_output = result.get("agent_output")
    if not isinstance(agent_output, dict):
        _fail("ASI-Bench result.agent_output must be an object")
    persisted = agent_output.get("persisted_outputs")
    if not isinstance(persisted, dict) or not isinstance(persisted.get("files"), list):
        _fail("ASI-Bench result.agent_output.persisted_outputs.files must be an array")
    declared_dir = persisted.get("dir")
    if declared_dir is not None and declared_dir != outputs_dir.name:
        _fail(
            "ASI-Bench persisted_outputs.dir does not match the sibling .outputs directory: "
            f"{declared_dir!r} versus {outputs_dir.name!r}"
        )
    return persisted["files"]


def _validate_artifacts(result: dict[str, Any], outputs_dir: Path) -> list[dict[str, Any]]:
    if not outputs_dir.is_dir():
        _fail(f"ASI-Bench outputs directory is missing: {outputs_dir}")
    actual_files = _relative_file_paths(outputs_dir)
    declared_files: list[str] = []
    manifest: list[dict[str, Any]] = []
    for index, record in enumerate(_declared_outputs(result, outputs_dir)):
        if not isinstance(record, dict):
            _fail(f"persisted_outputs.files[{index}] must be an object")
        relative = record.get("path")
        if not isinstance(relative, str) or not relative:
            _fail(f"persisted_outputs.files[{index}].path must be a non-empty string")
        if relative in declared_files:
            _fail(f"persisted_outputs.files repeats path: {relative}")
        declared_files.append(relative)
        candidate = (outputs_dir / relative).resolve()
        try:
            candidate.relative_to(outputs_dir.resolve())
        except ValueError as error:
            raise AdapterError(f"declared output escapes .outputs: {relative}") from error
        if record.get("missing"):
            _fail(f"declared ASI-Bench output is marked missing: {relative}")
        if not candidate.is_file() or candidate.is_symlink():
            _fail(f"declared ASI-Bench output is missing: {relative}")
        expected_size = record.get("bytes")
        if isinstance(expected_size, bool) or not isinstance(expected_size, int):
            _fail(f"declared output has invalid byte count: {relative}")
        if candidate.stat().st_size != expected_size:
            _fail(f"declared output byte count mismatch: {relative}")
        expected_hash = record.get("sha256")
        digest = _sha256(candidate)
        if not isinstance(expected_hash, str) or digest != expected_hash.lower():
            _fail(f"declared output SHA-256 mismatch: {relative}")
        manifest.append({"path": relative, "bytes": expected_size, "sha256": digest})
    if sorted(declared_files) != actual_files:
        _fail("declared persisted outputs do not match the .outputs file tree")
    return manifest


def _status_fields(result: dict[str, Any]) -> tuple[int, bool]:
    agent_output = result.get("agent_output")
    agent_status = agent_output.get("status") if isinstance(agent_output, dict) else None
    statuses = {result["status"], agent_status}
    timed_out = "timeout" in statuses
    return (0 if result["status"] == "completed" and not timed_out else 1, timed_out)


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def adapt(args: argparse.Namespace) -> Path:
    result_path = args.result_json.resolve()
    result = _load_object(result_path, "ASI-Bench result JSON")
    _validate_result(result)
    local_report = local_row = None
    if args.local_score_report is not None:
        local_report, local_row = _local_score(args.local_score_report.resolve(), result)
    outputs_dir = result_path.with_suffix(".outputs")
    artifact_manifest = _validate_artifacts(result, outputs_dir)
    artifact_paths = [entry["path"] for entry in artifact_manifest]
    task_prompt = _read_nonempty_text(args.task_prompt_file, "task prompt")
    final_response = _read_nonempty_text(args.final_response_file, "final response")
    if not args.trace_jsonl.is_file():
        _fail(f"complete Codex trace is missing: {args.trace_jsonl}")
    if args.trace_jsonl.stat().st_size == 0:
        _fail("complete Codex trace must not be empty")
    if not args.changes_diff.is_file():
        _fail(f"changes diff is missing: {args.changes_diff}")
    if args.requirements_json is not None:
        if not args.requirements_json.is_file():
            _fail(f"pre-frozen requirements JSON is missing: {args.requirements_json}")
        _validate_requirements(args.requirements_json)

    destination = args.output_dir.expanduser().absolute()
    if os.path.lexists(destination):
        _fail(f"output directory already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{destination.name}.tmp-", dir=destination.parent))
    try:
        shutil.copytree(outputs_dir, staging / "artifacts", symlinks=False)
        shutil.copyfile(args.trace_jsonl, staging / "raw_trace.jsonl")
        shutil.copyfile(args.changes_diff, staging / "changes.diff")
        if args.requirements_json is not None:
            shutil.copyfile(args.requirements_json, staging / "requirements.json")

        parsed_trace = parse_trace(staging / "raw_trace.jsonl")
        completeness = completeness_check(parsed_trace, staging / "artifacts")

        score_source = local_row if local_row is not None else result
        benchmark_result = {
            "scorer": LOCAL_SCORER_NAME if local_row is not None else args.scorer_name,
            "scorer_revision": args.scorer_revision,
            "score": score_source["final_score"],
            "components": {
                "gate_results": score_source["gate_results"],
                "score_results": score_source["score_results"],
            },
        }
        if local_report is not None:
            benchmark_result.update({"official": False, "score_scope": "public_local"})
        _write_json(staging / "benchmark_result.json", benchmark_result)

        exit_code, timed_out = _status_fields(result)
        run_record = {
            "task_id": result["task_id"],
            "task_prompt": task_prompt,
            "final_agent_message": final_response,
            "exit_code": exit_code,
            "timed_out": timed_out,
            "files_changed": artifact_paths,
            "raw_trace_path": "raw_trace.jsonl",
            "artifacts_path": "artifacts",
            "changes_diff_path": "changes.diff",
            "completeness": completeness,
            "provenance": {
                "adapter": "asi_bench_standard_run",
                "asi_bench_revision": args.asi_bench_revision,
                "source_result_sha256": _sha256(result_path),
                "source_result_schema_version": result.get("result_schema_version", 0),
                **(
                    {"local_score_report_sha256": _sha256(args.local_score_report.resolve())}
                    if args.local_score_report is not None else {}
                ),
                "instance_id": result["instance_id"],
                "prompt_level": result["prompt_level"],
                "agent_name": result["agent_name"],
                "attempt": result.get("attempt", 1),
                "asi_bench_status": result["status"],
                "artifact_manifest": artifact_manifest,
            },
            "schema_note": (
                "run.json is an index. raw_trace.jsonl and artifacts/ contain the "
                "complete judge evidence; benchmark_result.json is analysis-only."
            ),
        }
        _write_json(staging / "run.json", run_record)
        os.replace(staging, destination)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return destination


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-json", required=True, type=Path)
    parser.add_argument("--task-prompt-file", required=True, type=Path)
    parser.add_argument("--final-response-file", required=True, type=Path)
    parser.add_argument("--trace-jsonl", required=True, type=Path)
    parser.add_argument(
        "--requirements-json",
        type=Path,
        help="Optional pre-frozen Agent-as-a-Judge requirements file",
    )
    parser.add_argument("--changes-diff", required=True, type=Path)
    parser.add_argument("--scorer-revision", required=True)
    parser.add_argument("--asi-bench-revision", required=True)
    parser.add_argument("--scorer-name", default=DEFAULT_SCORER_NAME)
    parser.add_argument("--local-score-report", type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    try:
        output = adapt(_parser().parse_args(argv))
    except AdapterError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
