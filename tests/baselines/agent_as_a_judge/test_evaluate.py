"""Regression checks for downstream comparison of native Agent-as-a-Judge outputs."""
from __future__ import annotations

import unittest
from typing import Any
import experiments.baselines.agent_as_a_judge.evaluate as EVALUATOR


class ScoringRegressionTests(unittest.TestCase):
    @staticmethod
    def make_judgment(
        requirements: list[dict[str, Any]], labels: list[bool], reasons: list[str] | None = None
    ) -> dict[str, Any]:
        reasons = reasons or [f"reason-{index}" for index in range(len(requirements))]
        native = []
        judge_stats = []
        for index, (requirement, satisfied, reason) in enumerate(zip(requirements, labels, reasons)):
            ratio = 1.0 if satisfied else 0.0
            native.append({
                "requirement_id": requirement["id"],
                "prerequisites": requirement["prerequisites"],
                "criteria": requirement["description"],
                "category": "",
                "satisfied": satisfied,
                "confidence": 1.0,
                "satisfied_ratio": ratio,
                "majority_vote": 1,
                "critical_threshold": 0.5,
            })
            stats = {
                "satisfied": satisfied,
                "reason": [reason],
                "confidence": 1.0,
                "satisfied_ratio": ratio,
                "majority_vote": 1,
                "critical_threshold": 0.5,
            }
            judge_stats.append({
                "requirement_index": index,
                "criteria": requirement["description"],
                "satisfied": satisfied,
                "llm_stats": stats,
                "total_time": 0.0,
            })
        return {"requirements": native, "judge_stats": judge_stats}

    def test_module_is_downstream_analysis_only(self) -> None:
        for removed_judgment_path in (
            "judge_one",
            "evaluate_judge_inputs",
            "run_released_workflow",
            "OpenAICompatibleProvider",
        ):
            self.assertFalse(hasattr(EVALUATOR, removed_judgment_path), removed_judgment_path)


    def test_public_method_identity_and_frozen_upstream_settings(self) -> None:
        self.assertEqual(EVALUATOR.SOURCE_COMMIT, "43c2fa7b84ef0c1522e8250576e6798bace29dd0")
        self.assertEqual(EVALUATOR.SETTING, "gray_box")
        self.assertEqual(EVALUATOR.PLANNING, "efficient (no planning)")
        self.assertEqual(EVALUATOR.MAJORITY_VOTE, 1)
        self.assertEqual(EVALUATOR.CRITICAL_THRESHOLD, 0.5)
        self.assertEqual(EVALUATOR.FROZEN_EVALUATOR_MODEL, "vertex/claude-opus-4-8")

    def test_malformed_boolean_label_cannot_be_scored(self) -> None:
        requirements = [{"id": "r", "description": "R", "prerequisites": []}]
        malformed = {"requirements": [{"requirement_id": "r", "satisfied": "yes"}]}
        valid = {"requirements": [{"requirement_id": "r", "satisfied": True}]}
        result = EVALUATOR.compare_upstream_judgments(requirements, malformed, valid)
        self.assertEqual(result["verdict"], "cannot_judge")
        self.assertNotIn("executions", result)

    def test_boolean_only_test_double_cannot_masquerade_as_released_output(self) -> None:
        requirements = [{"id": "r", "description": "R", "prerequisites": []}]
        boolean_only = {"requirements": [{"requirement_id": "r", "satisfied": True}]}
        result = EVALUATOR.compare_upstream_judgments(requirements, boolean_only, boolean_only)
        self.assertEqual(result["verdict"], "cannot_judge")
        self.assertIn("native metadata", result["reason"])

    def test_dependency_aware_comparison_is_post_hoc(self) -> None:
        requirements = [
            {"id": "base", "description": "base", "prerequisites": []},
            {"id": "child", "description": "child", "prerequisites": ["base"]},
        ]
        judgment_a = self.make_judgment(requirements, [True, True])
        judgment_b = self.make_judgment(requirements, [False, True])

        result = EVALUATOR.compare_upstream_judgments(requirements, judgment_a, judgment_b)

        self.assertEqual(result["verdict"], "A_better")
        self.assertEqual(result["executions"][1]["independent_completion"]["met"], 1)
        self.assertEqual(result["executions"][1]["dependency_aware_completion"]["met"], 0)
        self.assertIn("independently produced native judgments", result["adaptation"])

    def test_duplicate_criteria_keep_requirement_indexed_native_reasons(self) -> None:
        requirements = [
            {"id": "first", "description": "same criterion", "prerequisites": []},
            {"id": "second", "description": "same criterion", "prerequisites": []},
        ]
        judgment = self.make_judgment(requirements, [True, False], ["first reason", "second reason"])

        result = EVALUATOR.compare_upstream_judgments(requirements, judgment, judgment)

        self.assertEqual(result["executions"][0]["requirements"][0]["reason"], ["first reason"])
        self.assertEqual(result["executions"][0]["requirements"][1]["reason"], ["second reason"])

    def test_programming_errors_are_not_swallowed_as_cannot_judge(self) -> None:
        # A non-contract error inside scoring (here a malformed frozen requirement
        # list that trips a KeyError, not a ContractError) must propagate rather
        # than be reported as a legitimate cannot_judge that silently drops a pair.
        requirements = [{"id": "r", "description": "R", "prerequisites": []}]
        judgment = self.make_judgment(requirements, [True])
        original = EVALUATOR._score_one

        def boom(*args: Any, **kwargs: Any) -> Any:
            raise KeyError("simulated programming error")

        EVALUATOR._score_one = boom
        try:
            with self.assertRaises(KeyError):
                EVALUATOR.compare_upstream_judgments(requirements, judgment, judgment)
        finally:
            EVALUATOR._score_one = original


if __name__ == "__main__":
    unittest.main()
