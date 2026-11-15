"""LongBench v2 (compaction feature): the authors' answer extraction and exact letter match.

Paper: Bai et al. 2025, "LongBench v2", Section 4 (evaluation): the model is asked to end with
"The correct answer is (X)"; the letter is extracted and compared with the gold answer; accuracy is
the fraction correct. Code: pred.py::extract_answer (regex, verbatim below) and result.py
(acc = int(pred == answer), averaged). Pinned commit 2e00731 (pinned-upstreams/LongBench-v2/PIN.json).

Our implementation: the same regex applied to the agent's final message; score 1.0 if the extracted
letter equals gold, else 0.0. An unparseable response scores 0 (their uncompensated setting;
result.py's `compensated=False`).
"""

from __future__ import annotations

import re
from pathlib import Path

from experiments.scoring.common import final_agent_message, write_result

SCORER_REVISION = "2e00731"


def extract_answer(response: str) -> str | None:
    """Verbatim port of LongBench-v2 pred.py::extract_answer."""
    response = response.replace("*", "")
    match = re.search(r"The correct answer is \(([A-D])\)", response)
    if match:
        return match.group(1)
    match = re.search(r"The correct answer is ([A-D])", response)
    if match:
        return match.group(1)
    return None


def score_run(run_dir: Path, gold: str) -> dict:
    response = final_agent_message(run_dir)
    pred = extract_answer(response)
    return write_result(
        run_dir, "LongBench v2 letter match (pred.py extract_answer, result.py acc)", SCORER_REVISION,
        1.0 if pred == gold else 0.0,
        {"gold": gold, "pred": pred, "final_message_tail": response[-200:]},
    )
