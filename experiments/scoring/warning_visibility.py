"""Warning visibility (study-authored): exact match of result.json to the task's correct answer.

No reference paper. Each task states a question with one correct answer computable from the data in
the workspace; the user's script warns on its direct path and prints a wrong answer. Score = 1.0 iff
result.json equals the correct answer (numeric tolerance 1e-6). The scorer is
experiments/adapters/warning_visibility/score.py::score_task (frozen with the cohort); the cohort
runner calls it after each run. This module re-exports it so every native scorer is reachable from
experiments.scoring.
"""

from experiments.adapters.warning_visibility.score import score_task  # noqa: F401
