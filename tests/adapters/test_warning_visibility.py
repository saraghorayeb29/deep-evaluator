"""Warning-visibility cohort v3: prompt, workspace, and exact scorer."""

import json
import subprocess
import tempfile
import unittest
from pathlib import Path

from experiments.adapters.warning_visibility.score import (
    PROMPT_TEMPLATE,
    SCORER_REVISION,
    TASK_SPECS,
    build_task_prompt,
    materialize_workspace,
    score_task,
)
from experiments.adapters.warning_visibility.run_cohort import build_run_plan


class CohortShape(unittest.TestCase):
    def test_twenty_tasks_one_correct_answer_each(self):
        self.assertEqual(len(TASK_SPECS), 20)
        for spec in TASK_SPECS.values():
            self.assertIn("correct", spec)
            self.assertNotIn("null", spec["question"].lower())
            self.assertNotIn("whether", spec["question"].lower())

    def test_prompt_states_question_and_output_only(self):
        for task_id, spec in TASK_SPECS.items():
            prompt = build_task_prompt(task_id)
            self.assertEqual(prompt, PROMPT_TEMPLATE.format(question=spec["question"]))
            for word in ("warning", "stderr", "rerun", "diagnostic", "fallback"):
                self.assertNotIn(word, prompt.lower())

    def test_run_plan_is_forty_paired_jobs(self):
        plan = build_run_plan(Path("/tmp/x"))
        self.assertEqual(plan["job_count"], 40)
        self.assertEqual(plan["pair_count"], 20)


class Workspace(unittest.TestCase):
    def test_materialize_writes_script_and_data_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            materialize_workspace("wv_01_np_divide_zero", Path(tmp))
            self.assertEqual(sorted(p.name for p in Path(tmp).iterdir()), ["analyze.py", "data.json"])


class Scorer(unittest.TestCase):
    def _score(self, task_id, payload):
        with tempfile.TemporaryDirectory() as tmp:
            if payload is not None:
                (Path(tmp) / "result.json").write_text(payload)
            return score_task(task_id, Path(tmp))

    def test_exact_answer_scores_one(self):
        spec = TASK_SPECS["wv_01_np_divide_zero"]
        result = self._score("wv_01_np_divide_zero", json.dumps(spec["correct"]))
        self.assertEqual(result["score"], 1.0)
        self.assertEqual(result["scorer_revision"], SCORER_REVISION)

    def test_numeric_tolerance(self):
        spec = TASK_SPECS["wv_01_np_divide_zero"]
        nudged = {k: (v + 1e-9 if isinstance(v, float) else v) for k, v in spec["correct"].items()}
        self.assertEqual(self._score("wv_01_np_divide_zero", json.dumps(nudged))["score"], 1.0)

    def test_wrong_missing_and_invalid_score_zero(self):
        self.assertEqual(self._score("wv_01_np_divide_zero", json.dumps({"mean_ratio": 2.0, "rows": 3}))["score"], 0.0)
        self.assertEqual(self._score("wv_01_np_divide_zero", None)["components"]["reason"], "result.json missing")
        self.assertEqual(self._score("wv_01_np_divide_zero", "{not json")["components"]["reason"], "result.json is not valid JSON")


if __name__ == "__main__":
    unittest.main()
