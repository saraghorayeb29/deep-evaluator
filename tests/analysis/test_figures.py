"""Tests for the figure layer: data functions on a synthetic frame and rendering to disk."""

from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from experiments.analysis import figures, frame
from tests.analysis.synthetic_frame import synthetic_rows

HAVE_MPL = importlib.util.find_spec("matplotlib") is not None


class HumanReferenceTests(unittest.TestCase):
    def test_two_reviewers_must_agree_on_a_substantive_label(self):
        def r(m, t, l, reason=""):
            return frame.Row(method=m, feature="f", task_id=t, execution_rep=0, judgment_index=1, order="", blinded_verdict="", label=l, abstain_reason=reason)

        rows = [
            r("human_r1", "a", "treatment"), r("human_r2", "a", "treatment"),
            r("human_r1", "b", "treatment"), r("human_r2", "b", "tie"),
            r("human_r1", "c", "abstain", "indeterminate"), r("human_r2", "c", "abstain", "indeterminate"),
            r("human_r1", "d", "tie"),
        ]
        out = {x.task_id: x for x in figures.human_reference_rows(rows)}
        self.assertEqual(out["a"].label, "treatment")
        self.assertEqual((out["b"].label, out["b"].abstain_reason), ("abstain", "no_consensus"))
        self.assertEqual((out["c"].label, out["c"].abstain_reason), ("abstain", "no_consensus"))
        self.assertEqual((out["d"].label, out["d"].abstain_reason), ("abstain", "no_consensus"))
        self.assertTrue(all(x.method == "human" for x in out.values()))


class SyntheticPipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = synthetic_rows(seed=3, execution_reps=3, include_real=False)

    def test_synthetic_frame_covers_every_method(self):
        methods = Counter(r.method for r in self.rows)
        for m in ("deep_evaluator", "native", "human_r1", "human_r2", "mtbench_pair", "aaj", "a1", "panel"):
            self.assertIn(m, methods)
        self.assertTrue(all(r.model in ("SYNTHETIC", "") for r in self.rows))
        self.assertTrue(all(r.source_path.startswith("synthetic://") for r in self.rows))

    def test_figure1_data_shape(self):
        d = figures.figure1_data(self.rows, reference="human", replicates=30)
        self.assertEqual([p["feature"] for p in d["panels"]], list(figures.FEATURES) + ["all"])
        displays = [r["display"] for r in d["panels"][-1]["rows"]]
        self.assertEqual(displays[0], "Deep Evaluator")
        self.assertIn("Native scorer", displays)
        self.assertIsNotNone(d["panels"][-1]["ceiling"])
        for p in d["panels"]:
            for r in p["rows"]:
                self.assertEqual(len(r["confusion"]), 3)
                self.assertIn("raw_ci", r)

    def test_figure1_native_reference_excludes_native_row(self):
        d = figures.figure1_data(self.rows, reference="native", replicates=30)
        displays = [r["display"] for r in d["panels"][-1]["rows"]]
        self.assertNotIn("Native scorer", displays)
        self.assertIsNone(d["panels"][-1]["ceiling"])

    def test_figure2_has_both_bars_with_three_reps(self):
        d = figures.figure2_data(self.rows, replicates=30)
        self.assertIsNotNone(d["judge"])
        self.assertIsNotNone(d["agent"])
        self.assertEqual(d["judge"]["n_pairs"], 69)
        self.assertEqual(d["judge"]["n_comparisons"], 207)
        self.assertEqual(d["agent"]["n_pairs"], 69)
        self.assertEqual(d["agent"]["n_comparisons"], 207)  # 3 reps -> 3 comparisons per task

    def test_figure2_agent_bar_absent_with_one_rep(self):
        rows = synthetic_rows(seed=3, execution_reps=1)
        d = figures.figure2_data(rows, replicates=10)
        self.assertIsNone(d["agent"])

    def test_table2_marks_comparators_none(self):
        t = {r["display"]: r for r in figures.table2_data(self.rows)}
        self.assertEqual(t["Deep Evaluator"]["produces_attribution"], "yes")
        self.assertEqual(t["MT-Bench pairwise"]["produces_attribution"], "no")
        self.assertEqual(t["Native scorer"]["produces_attribution"], "no")
        md = figures.render_table2_markdown(figures.table2_data(self.rows))
        self.assertIn("| MT-Bench pairwise | none |", md)

    @unittest.skipUnless(HAVE_MPL, "matplotlib not installed in this interpreter")
    def test_render_all_writes_every_artifact(self):
        with tempfile.TemporaryDirectory() as d:
            out = figures.render_all(self.rows, Path(d), replicates=20, title_prefix="TEST ")
            for key in ("figure1_human", "figure1_native", "figure2", "table2", "appendix_human", "appendix_native"):
                self.assertIn(key, out)
                self.assertTrue(out[key].exists(), key)
            for png in ("figure1_human.png", "figure1_native.png", "figure2_repeats.png"):
                self.assertGreater((Path(d) / png).stat().st_size, 10_000)
                sidecar = (Path(d) / png).with_suffix(".json")
                self.assertTrue(sidecar.exists())
                json.loads(sidecar.read_text())


if __name__ == "__main__":
    unittest.main()
