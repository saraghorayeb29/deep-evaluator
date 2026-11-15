"""Load and validate saved execution directories.

A run directory remains the source of truth. ``run.json`` indexes its trace and
artifacts; it is never rendered as model input.
"""

from __future__ import annotations

import json
from pathlib import Path
from collections.abc import Iterable
from typing import Any


class RunValidationError(ValueError):
    """Raised when a saved run is incomplete or violates the shared contract."""


_REQUIRED_TEXT_FIELDS = ("task_id", "task_prompt")
_POINTERS = {
    "raw_trace_path": ("raw_trace.jsonl", "file"),
    "artifacts_path": ("artifacts", "directory"),
    "changes_diff_path": ("changes.diff", "file"),
}


def _read_json(path: Path, label: str) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise RunValidationError(f"{label} is not readable valid JSON: {error}") from error


def _required_text(mapping: dict[str, Any], field: str, label: str) -> str:
    value = mapping.get(field)
    if not isinstance(value, str) or not value.strip():
        raise RunValidationError(f"{label}.{field} must be a non-empty string")
    return value


def _resolve_pointer(
    run_dir: Path,
    run_record: dict[str, Any],
    field: str,
    canonical: str,
    kind: str,
) -> Path:
    configured = run_record.get(field)
    if configured is not None and (not isinstance(configured, str) or not configured):
        raise RunValidationError(f"run.json.{field} must be a non-empty relative path")
    relative = Path(configured) if configured else Path(canonical)
    if relative.is_absolute():
        raise RunValidationError(f"run.json.{field} points outside run directory")
    candidate = run_dir / relative
    if candidate.is_symlink():
        raise RunValidationError(f"run.json.{field} must not reference a symlink")
    resolved = candidate.resolve()
    try:
        resolved.relative_to(run_dir)
    except ValueError as error:
        raise RunValidationError(f"run.json.{field} points outside run directory") from error
    valid = resolved.is_dir() if kind == "directory" else resolved.is_file()
    if not valid:
        raise RunValidationError(f"{canonical} is missing from {run_dir}")
    return resolved


def validate_requirements(raw: Any) -> list[dict[str, Any]]:
    """Validate and normalize the shared frozen-requirements representation."""
    if not isinstance(raw, list) or not raw:
        raise RunValidationError("requirements.json must contain a non-empty array")
    requirements: list[dict[str, Any]] = []
    identifiers: set[str] = set()
    for index, item in enumerate(raw):
        if not isinstance(item, dict):
            raise RunValidationError(f"requirements.json[{index}] must be an object")
        requirement_id = _required_text(item, "id", f"requirements.json[{index}]")
        if requirement_id in identifiers:
            raise RunValidationError(f"duplicate requirement id: {requirement_id}")
        identifiers.add(requirement_id)
        description = _required_text(item, "description", f"requirements.json[{index}]")
        prerequisites = item.get("prerequisites")
        if not isinstance(prerequisites, list) or any(not isinstance(value, str) for value in prerequisites):
            raise RunValidationError(f"requirement {requirement_id} prerequisites must be an array of IDs")
        if len(prerequisites) != len(set(prerequisites)):
            raise RunValidationError(f"requirement {requirement_id} repeats a prerequisite")
        requirements.append(
            {"id": requirement_id, "description": description, "prerequisites": list(prerequisites)}
        )
    for requirement in requirements:
        unknown = set(requirement["prerequisites"]) - identifiers
        if unknown:
            raise RunValidationError(
                f"requirement {requirement['id']} has unknown prerequisites: {sorted(unknown)}"
            )

    prerequisites_by_id = {item["id"]: item["prerequisites"] for item in requirements}
    state: dict[str, int] = {}

    def visit(requirement_id: str) -> None:
        if state.get(requirement_id) == 1:
            raise RunValidationError("requirements.json contains a prerequisite cycle")
        if state.get(requirement_id) == 2:
            return
        state[requirement_id] = 1
        for prerequisite in prerequisites_by_id[requirement_id]:
            visit(prerequisite)
        state[requirement_id] = 2

    for requirement_id in prerequisites_by_id:
        visit(requirement_id)
    return requirements


def load_requirements(path: Path) -> list[dict[str, Any]]:
    return validate_requirements(_read_json(path, "requirements.json"))


def load_run(
    run_dir: str | Path,
    *,
    require_requirements: bool = False,
    required_pointers: Iterable[str] | None = None,
    include_requirements: bool = True,
) -> dict[str, Any]:
    """Load one eligible run from ``run.json`` and resolve its evidence paths."""
    run_path = Path(run_dir).resolve()
    run_index_path = run_path / "run.json"
    run_record = _read_json(run_index_path, "run.json")
    if not isinstance(run_record, dict):
        raise RunValidationError("run.json must contain an object")
    for field in _REQUIRED_TEXT_FIELDS:
        _required_text(run_record, field, "run.json")
    completeness = run_record.get("completeness")
    if not isinstance(completeness, dict):
        raise RunValidationError("run.json.completeness must be an object")
    reasons = [str(reason) for reason in completeness.get("reasons", [])]
    if completeness.get("ok") is not True:
        raise RunValidationError("; ".join(reasons) or "completeness.ok is not true")
    quarantine = run_path / "QUARANTINE"
    if quarantine.is_file():
        raise RunValidationError(f"QUARANTINE present: {quarantine.read_text(errors='replace').strip()}")

    loaded = dict(run_record)
    loaded["run_dir"] = run_path
    selected_pointers = set(_POINTERS if required_pointers is None else required_pointers)
    unknown_pointers = selected_pointers - _POINTERS.keys()
    if unknown_pointers:
        raise ValueError(f"unknown run pointer field(s): {sorted(unknown_pointers)}")
    for field, (canonical, kind) in _POINTERS.items():
        loaded[field] = (
            _resolve_pointer(run_path, run_record, field, canonical, kind)
            if field in selected_pointers
            else None
        )

    if require_requirements and not include_requirements:
        raise ValueError("require_requirements requires include_requirements")
    requirements_path = run_path / "requirements.json"
    if include_requirements:
        if requirements_path.is_symlink():
            raise RunValidationError("requirements.json must not be a symlink")
        if requirements_path.is_file():
            loaded["requirements"] = load_requirements(requirements_path)
        elif require_requirements:
            raise RunValidationError(f"requirements.json is missing from {run_path}")
        else:
            loaded["requirements"] = None
    else:
        loaded["requirements"] = None

    return loaded


def load_pair(
    run_a: str | Path,
    run_b: str | Path,
    *,
    require_requirements: bool = False,
    required_pointers: Iterable[str] | None = None,
    include_requirements: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load a matched pair and ensure task and optional requirements agree."""
    first = load_run(
        run_a,
        require_requirements=require_requirements,
        required_pointers=required_pointers,
        include_requirements=include_requirements,
    )
    second = load_run(
        run_b,
        require_requirements=require_requirements,
        required_pointers=required_pointers,
        include_requirements=include_requirements,
    )
    if first["task_id"] != second["task_id"]:
        raise RunValidationError(
            f"task_id mismatch: {first['task_id']!r} versus {second['task_id']!r}"
        )
    if first["task_prompt"] != second["task_prompt"]:
        raise RunValidationError("task_prompt differs between the paired runs")
    if require_requirements and first["requirements"] != second["requirements"]:
        raise RunValidationError("requirements.json differs between the paired runs")
    return first, second
