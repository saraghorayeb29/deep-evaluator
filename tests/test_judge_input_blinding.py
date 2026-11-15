"""The blinding rule: study paths masked identically for both arms; any arm tell refuses."""

import unittest
from pathlib import Path

from experiments.judge_input import ArmTellError, blind_text, find_arm_tells, mask_study_paths


class MaskStudyPaths(unittest.TestCase):
    def test_workspace_paths_are_masked_regardless_of_arm(self):
        a = "cwd /Users/x/research/deep-evaluator-results/execution/image/native-ab12/cells/run-0f1e/workspace/ABC/data"
        b = "cwd /Users/x/research/deep-evaluator-results/execution/image/native-ab12/cells/run-9c8d/workspace/ABC/data"
        self.assertEqual(mask_study_paths(a), mask_study_paths(b))
        self.assertEqual(mask_study_paths(a), "cwd <workspace>/ABC/data")

    def test_ordinary_english_is_untouched(self):
        text = "answered directly; the user redirects output after the run"
        self.assertEqual(blind_text(text, Path("x")), text)


class ArmTells(unittest.TestCase):
    def test_arm_labels_refuse(self):
        for tell in ("pr2723-after", "warning-hidden", "deferred-on", "ordered-before", "#2364", "runs-rep0"):
            with self.assertRaises(ArmTellError, msg=tell):
                blind_text(f"some text {tell} more text", Path("run"))

    def test_plain_numbers_and_words_are_not_tells(self):
        self.assertEqual(find_arm_tells("row 2363,2364,2365 and a hidden layer, visible light, va- cant"), [])


if __name__ == "__main__":
    unittest.main()
