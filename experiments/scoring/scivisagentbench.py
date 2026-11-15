"""SciVisAgentBench (image inspection feature): the authors' vision-LLM rubric, run by their code.

Paper: SciVisAgentBench (arXiv 2603.29139), Section 4.3: each task has visualization goals; a
vision-language judge compares the agent's image with the reference image and scores each goal
0 to 10; the visualization-quality score is the sum over goals. Section 6.2: the judge is repeated
three times. Code: benchmark/evaluation_framework/evaluation_manager.py::evaluate_vision
(visualization_quality = sum of goal scores, max = goals_count * 10; output_generation 5 and
efficiency 10 are additional components we do not use as the headline).

Our implementation: the authors' entrypoint `run_codex_cli_eval.py --eval-only` is executed
three times per run by deep-evaluator-results/judging/scivis-rubric/run_rubric_reps.sh with the
judge routed to vertex/claude-opus-4-8 (authors' default temperature 0.1 kept). This module only
READS those outputs: per run, the three visualization_quality values; score = mean / max.
The one code change to the authors' evaluator (a guarded temperature omission for the GPT-5.2
route) is recorded in judging/scivis-rubric/overlay/PATCH.diff.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path

from experiments.scoring.common import write_result

SCORER_REVISION = "b9435d13e9ff979226b1754e6c467efeb026978a"  # SciVisAgentBench commit


def rubric_passes(rubric_root: Path, task: str, arm: str) -> list[tuple[int, int]]:
    """(visualization_quality, max) for each judge pass k1..k3 of one run."""
    out = []
    for k in sorted(Path(rubric_root).glob("k*")):
        files = list((k / "results" / f"{task}-{arm}").glob(f"{task}_result_*.json"))
        if not files:
            continue
        r = json.loads(files[0].read_text())["evaluation"]["subtype_results"]["vision"]["individual_results"][0]
        out.append((int(r["scores"]["visualization_quality"]), int(r["goals_count"]) * 10))
    return out


def score_run(run_dir: Path, rubric_root: Path, task: str, arm: str) -> dict:
    passes = rubric_passes(rubric_root, task, arm)
    if len(passes) != 3:
        raise RuntimeError(f"expected 3 rubric passes for {task}-{arm}, found {len(passes)}")
    maxes = {m for _, m in passes}
    if len(maxes) != 1:
        raise RuntimeError(f"inconsistent max across passes for {task}-{arm}: {maxes}")
    mx = maxes.pop()
    vals = [v for v, _ in passes]
    return write_result(
        run_dir, "SciVisAgentBench visualization_quality rubric (authors' evaluator, 3 passes, mean/max)", SCORER_REVISION,
        statistics.mean(vals) / mx,
        {"passes": vals, "max": mx, "judge": "vertex/claude-opus-4-8", "temperature": 0.1},
    )
