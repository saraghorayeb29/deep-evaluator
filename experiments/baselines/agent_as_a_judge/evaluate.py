#!/usr/bin/env python3
"""Compare two completed native Agent-as-a-Judge outputs downstream."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from experiments.baselines.agent_as_a_judge.constants import (
    CRITICAL_THRESHOLD,
    FROZEN_EVALUATOR_MODEL,
    MAJORITY_VOTE,
    PLANNING,
    SETTING,
    SOURCE_COMMIT,
)
from experiments.validate_run import RunValidationError, validate_requirements

METHOD_NAME = "agent_as_a_judge_requirement_completion"
SOURCE_URL = f"https://github.com/metauto-ai/agent-as-a-judge/tree/{SOURCE_COMMIT}"


class ContractError(ValueError):
    """A frozen-requirement or native-output contract was violated."""


def _read_json(path: Path, label: str) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ContractError(f"{label} is not readable valid JSON: {error}") from error


def _validate_requirements(raw: Any) -> list[dict[str, Any]]:
    try:
        return validate_requirements(raw)
    except RunValidationError as error:
        raise ContractError(str(error)) from error


def _cannot_judge(reason: str) -> dict[str, Any]:
    return {
        "method": METHOD_NAME,
        "source_commit": SOURCE_COMMIT,
        "verdict": "cannot_judge",
        "reason": reason,
    }


# With MAJORITY_VOTE identical single-model votes, upstream's agreement ratio
# (confidence) is always MAJORITY_VOTE / MAJORITY_VOTE == 1.0, and satisfied_ratio
# is 1.0 for a satisfied requirement and 0.0 otherwise. Derive rather than hardcode
# so changing --majority_vote does not turn a config change into a spurious
# "malformed metadata" error pointed at the judgment file instead of the flag.
EXPECTED_CONFIDENCE = MAJORITY_VOTE / MAJORITY_VOTE


def _expected_satisfied_ratio(satisfied: bool) -> float:
    return 1.0 if satisfied else 0.0


def _score_one(
    requirements: list[dict[str, Any]], judgment: Any, execution_id: str
) -> dict[str, Any]:
    if not isinstance(judgment, dict) or not isinstance(judgment.get("requirements"), list):
        raise ContractError(f"{execution_id}: malformed native judgment")
    native = judgment["requirements"]
    if len(native) != len(requirements):
        raise ContractError(f"{execution_id}: incomplete requirement judgments")
    judge_stats = judgment.get("judge_stats")
    if not isinstance(judge_stats, list) or len(judge_stats) != len(requirements):
        raise ContractError(f"{execution_id}: missing native metadata in judge_stats")

    by_id: dict[str, dict[str, Any]] = {}
    for item in native:
        if not isinstance(item, dict):
            raise ContractError(f"{execution_id}: malformed requirement label")
        requirement_id = item.get("requirement_id")
        satisfied = item.get("satisfied")
        # Invariant: requirement identity (unique string id) and the satisfied
        # field (a real boolean) are what the comparison consumes.
        if (
            not isinstance(requirement_id, str)
            or requirement_id in by_id
            or not isinstance(satisfied, bool)
        ):
            raise ContractError(f"{execution_id}: malformed requirement label")
        by_id[requirement_id] = item

    # Invariant: the native judgment covers exactly the frozen requirement set.
    expected_ids = {item["id"] for item in requirements}
    if set(by_id) != expected_ids:
        raise ContractError(f"{execution_id}: incomplete requirement judgments")

    stats_by_index: dict[int, dict[str, Any]] = {}
    for entry in judge_stats:
        if not isinstance(entry, dict) or not isinstance(entry.get("requirement_index"), int):
            raise ContractError(f"{execution_id}: malformed native judge_stats")
        index = entry["requirement_index"]
        if index in stats_by_index or index < 0 or index >= len(requirements):
            raise ContractError(f"{execution_id}: malformed native judge_stats")
        stats_by_index[index] = entry
    if set(stats_by_index) != set(range(len(requirements))):
        raise ContractError(f"{execution_id}: incomplete native judge_stats")

    # Invariant: each judged criterion is the frozen requirement, matched by id.
    for index, requirement in enumerate(requirements):
        raw = by_id[requirement["id"]]
        if raw.get("criteria") != requirement["description"]:
            raise ContractError(f"{execution_id}: criterion differs from frozen requirements")
        stats = stats_by_index[index].get("llm_stats")
        if not isinstance(stats, dict) or not isinstance(stats.get("reason"), list):
            raise ContractError(f"{execution_id}: native requirement reasons are malformed")

    independent = {requirement_id: by_id[requirement_id]["satisfied"] for requirement_id in expected_ids}
    prerequisites = {item["id"]: item["prerequisites"] for item in requirements}
    dependency_aware: dict[str, bool] = {}

    def met(requirement_id: str) -> bool:
        if requirement_id not in dependency_aware:
            dependency_aware[requirement_id] = independent[requirement_id] and all(
                met(prerequisite) for prerequisite in prerequisites[requirement_id]
            )
        return dependency_aware[requirement_id]

    for requirement_id in expected_ids:
        met(requirement_id)

    enriched = []
    for index, requirement in enumerate(requirements):
        raw = by_id[requirement["id"]]
        stats = stats_by_index[index]["llm_stats"]
        satisfied = raw["satisfied"]
        enriched.append({
            "requirement_id": requirement["id"],
            "description": requirement["description"],
            "prerequisites": requirement["prerequisites"],
            "satisfied": satisfied,
            "independently_satisfied": independent[requirement["id"]],
            "dependency_aware_satisfied": dependency_aware[requirement["id"]],
            "reason": stats["reason"],
            "llm_stats": stats,
            "confidence": raw.get("confidence", EXPECTED_CONFIDENCE),
            "satisfied_ratio": raw.get("satisfied_ratio", _expected_satisfied_ratio(satisfied)),
            "majority_vote": raw.get("majority_vote", MAJORITY_VOTE),
            "critical_threshold": raw.get("critical_threshold", CRITICAL_THRESHOLD),
        })
    total = len(requirements)
    independent_met = sum(independent.values())
    dependency_met = sum(dependency_aware.values())
    return {
        "execution_id": execution_id,
        "independent_completion": {
            "met": independent_met, "total": total, "score": independent_met / total,
        },
        "dependency_aware_completion": {
            "met": dependency_met, "total": total, "score": dependency_met / total,
        },
        "requirements": enriched,
    }


def compare_upstream_judgments(
    requirements: list[dict[str, Any]],
    judgment_a: Any,
    judgment_b: Any,
    *,
    execution_ids: tuple[str, str] = ("A", "B"),
) -> dict[str, Any]:
    """Compare two already-produced native judgments as downstream study analysis."""
    try:
        frozen = _validate_requirements(requirements)
        scored = [
            _score_one(frozen, judgment_a, execution_ids[0]),
            _score_one(frozen, judgment_b, execution_ids[1]),
        ]
    except (ContractError, RunValidationError) as error:
        # Only contract/requirement violations yield cannot_judge. Programming
        # errors (TypeError, KeyError) must crash loudly rather than masquerade
        # as a legitimate cannot_judge that silently drops a pair from the study.
        return _cannot_judge(str(error))
    left, right = (item["dependency_aware_completion"]["met"] for item in scored)
    verdict = (
        "no_clear_difference"
        if left == right
        else f"{execution_ids[0] if left > right else execution_ids[1]}_better"
    )
    return {
        "method": METHOD_NAME,
        "source_commit": SOURCE_COMMIT,
        "source_code": SOURCE_URL,
        "native_execution": {
            "setting": SETTING,
            "planning": PLANNING,
            "majority_vote": MAJORITY_VOTE,
            "critical_threshold": CRITICAL_THRESHOLD,
        },
        "adaptation": (
            "Two independently produced native judgments compared by dependency-aware "
            "Requirements Met; independent Requirements Met is diagnostic."
        ),
        "primary_metric": "dependency_aware_completion",
        "diagnostic_metric": "independent_completion",
        "verdict": verdict,
        "executions": scored,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--requirements", required=True, type=Path)
    parser.add_argument("--judgment-a", required=True, type=Path)
    parser.add_argument("--judgment-b", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    result = compare_upstream_judgments(
        _read_json(args.requirements, "requirements"),
        _read_json(args.judgment_a, "judgment A"),
        _read_json(args.judgment_b, "judgment B"),
    )
    rendered = json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    args.out.write_text(rendered, encoding="utf-8")
    print(rendered, end="")


if __name__ == "__main__":
    main()