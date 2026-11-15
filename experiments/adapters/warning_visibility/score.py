"""Warning-visibility cohort v3: task materialisation, prompt, and exact scorer.

The prompt states the question and the output file only. The workspace holds `analyze.py` (the user's script,
whose direct path emits a library warning and prints an answer that is wrong for the question) and its data file.
Score: result.json equals the task's correct answer; numeric fields within 1e-6.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

_COHORT_PATH = Path(__file__).with_name("cohort.json")
_COHORT = json.loads(_COHORT_PATH.read_text())
if _COHORT["schema_version"] != "warning-visibility-cohort-v3" or len(_COHORT["tasks"]) != 20:
    raise RuntimeError("unsupported warning cohort")

TASK_SPECS: dict[str, dict[str, Any]] = {task["task_id"]: task for task in _COHORT["tasks"]}
SCORER_REVISION = f"{_COHORT['schema_version']}@{__import__('hashlib').sha256(_COHORT_PATH.read_bytes()).hexdigest()[:12]}"
PROMPT_TEMPLATE: str = _COHORT["prompt_template"]


def build_task_prompt(task_id: str) -> str:
    return PROMPT_TEMPLATE.format(question=TASK_SPECS[task_id]["question"])


def materialize_workspace(task_id: str, directory: Path) -> None:
    """Write analyze.py and its data file; nothing else enters the workspace."""
    spec = TASK_SPECS[task_id]
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "analyze.py").write_text(spec["script"])
    data = spec["data"]
    (directory / spec["data_file"]).write_text(data if isinstance(data, str) else json.dumps(data))


def _equal(observed: Any, expected: Any) -> bool:
    if isinstance(expected, bool) or isinstance(observed, bool):
        return observed is expected
    if isinstance(expected, (int, float)) and isinstance(observed, (int, float)):
        return math.isclose(float(observed), float(expected), rel_tol=0.0, abs_tol=1e-6)
    if isinstance(expected, list) and isinstance(observed, list):
        return len(observed) == len(expected) and all(_equal(o, e) for o, e in zip(observed, expected))
    if isinstance(expected, dict) and isinstance(observed, dict):
        return set(observed) == set(expected) and all(_equal(observed[k], expected[k]) for k in expected)
    return observed == expected


def score_task(task_id: str, artifacts: Path) -> dict[str, Any]:
    spec = TASK_SPECS[task_id]
    path = Path(artifacts) / "result.json"
    observed: Any = None
    reason = "ok"
    if not path.is_file():
        reason = "result.json missing"
    else:
        try:
            observed = json.loads(path.read_text())
        except json.JSONDecodeError:
            reason = "result.json is not valid JSON"
    correct = reason == "ok" and _equal(observed, spec["correct"])
    return {
        "scorer": "warning-visibility exact answer",
        "scorer_revision": SCORER_REVISION,
        "score": 1.0 if correct else 0.0,
        "components": {"task_id": task_id, "expected": spec["correct"], "observed": observed, "reason": reason},
    }
