"""AppWorld (deferred tool discovery feature): the authors' state-based evaluator, run inline.

Paper: Trivedi et al. 2024, "AppWorld", Section 3.3: each task ships unit tests over the final
database state (required changes present, no collateral changes, answer matches); a task is
solved only if all tests pass (Task Goal Completion). Code: src/appworld/evaluator.py
(TestTracker.success = pass_count == num_tests), invoked by AppWorld.evaluate().

Our implementation: the evaluator must run against the live AppWorld instance that holds the
run's end state, so it is called by the cohort runner immediately after each run
(deep-evaluator-results/execution/deferred/run_appworld_cohort.py, `world.evaluate()`), and the
full tracker (every pass and failure with its requirement text) is stored in benchmark_result.json
under components.native_evaluation. score = 1.0 iff native_evaluation.success. This module does
not recompute anything; `read_score` returns what the evaluator wrote.
"""

from __future__ import annotations

import json
from pathlib import Path

SCORER_REVISION = "42b5bcf3cd334fee33f0c37c02070a9f5807add5"


def read_score(run_dir: Path) -> dict:
    result = json.loads((Path(run_dir) / "benchmark_result.json").read_text())
    if result.get("scorer_revision") != SCORER_REVISION:
        raise RuntimeError(f"unexpected AppWorld evaluator revision in {run_dir}")
    native = result["components"]["native_evaluation"]
    assert result["score"] == (1.0 if native["success"] else 0.0)
    return result
