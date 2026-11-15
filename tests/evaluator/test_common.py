"""Shared evaluator primitives: one definition each, and blinding as a check, not a rewrite.

Every method resolves the verdict, blinding and rollout primitives to the same
objects in ``experiments.evaluator.common``. Blinding is verified by
``judge_input.blind_text``: the one blinding rule, re-exported unchanged.
"""

from __future__ import annotations

import unittest
from pathlib import Path

from experiments import judge_input
from experiments.evaluator import codex_full_trace_judge as CODEX
from experiments.evaluator import common


class SharedIdentityTests(unittest.TestCase):
    def test_blinding_check_is_the_single_shared_object(self) -> None:
        self.assertIs(common.blind_text, judge_input.blind_text)
        self.assertIs(common.ArmTellError, judge_input.ArmTellError)

    def test_constants_are_single_valued_and_shared(self) -> None:
        self.assertEqual(common.DEFAULT_MODEL, "vertex/claude-opus-4-8")
        self.assertEqual(common.VALID_VERDICTS, {"1_better", "2_better", "no_clear_difference", "indeterminate"})
        self.assertIs(CODEX.DEFAULT_MODEL, common.DEFAULT_MODEL)
        self.assertIs(CODEX.VALID_VERDICTS, common.VALID_VERDICTS)

    def test_shared_callables_are_the_common_definitions(self) -> None:
        self.assertIs(CODEX.blinded_runs, common.blinded_runs)
        self.assertIs(CODEX.extract_tool_commands, common.extract_tool_commands)


class VerdictFromMessageTests(unittest.TestCase):
    def test_plain_object(self) -> None:
        self.assertEqual(common.verdict_from_message('{"verdict": "2_better", "rationale": "r", "evidence_cited": []}', "verdict")["verdict"], "2_better")

    def test_prose_around_the_object_and_braces_quoted_inside_it(self) -> None:
        message = ('All facts confirmed.\n\n{"verdict": "no_clear_difference", "rationale": "same", '
                   '"evidence_cited": ["complete_task {}"]}\n\nDone.')
        self.assertEqual(common.verdict_from_message(message, "verdict")["verdict"], "no_clear_difference")

    def test_message_without_a_judgment_raises(self) -> None:
        with self.assertRaises(ValueError):
            common.verdict_from_message("I could not decide. {\"note\": 1}", "verdict")


if __name__ == "__main__":
    unittest.main()
