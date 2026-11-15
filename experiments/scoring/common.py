"""Shared helpers: read a packaged run, write its benchmark_result.json."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def final_agent_message(run_dir: Path) -> str:
    """Last assistant message of the run, from run.json (the collector extracts it from the verbatim rollout)."""
    record = json.loads((Path(run_dir) / "run.json").read_text())
    return str(record.get("final_agent_message") or "")


def write_result(run_dir: Path, scorer: str, scorer_revision: str, score: float, components: dict[str, Any]) -> dict[str, Any]:
    result = {"scorer": scorer, "scorer_revision": scorer_revision, "score": float(score), "components": components}
    (Path(run_dir) / "benchmark_result.json").write_text(json.dumps(result, indent=2) + "\n")
    return result
