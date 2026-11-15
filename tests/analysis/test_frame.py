"""Tests for the verdict frame, on fixtures only.

Pins against a real results tree were removed on 2026-09-08 when the rep-0
data was archived; they are to be rewritten against the new cohort when it
exists (EXPERIMENTS.md, workstream G).
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from experiments.analysis import frame
from experiments.evaluator.common import blinded_runs


class UnblindTests(unittest.TestCase):
    def test_directional_verdicts_follow_blind_map(self):
        arms = {"A": "control", "B": "treatment"}
        self.assertEqual(frame.unblind("1_better", {"Version 1": "A", "Version 2": "B"}, arms), ("control", ""))
        self.assertEqual(frame.unblind("2_better", {"Version 1": "A", "Version 2": "B"}, arms), ("treatment", ""))
        self.assertEqual(frame.unblind("1_better", {"Version 1": "B", "Version 2": "A"}, arms), ("treatment", ""))
        self.assertEqual(frame.unblind("2_better", {"Version 1": "B", "Version 2": "A"}, arms), ("control", ""))

    def test_tie_and_abstentions(self):
        arms = {"A": "control", "B": "treatment"}
        bm = {"Version 1": "A", "Version 2": "B"}
        self.assertEqual(frame.unblind("no_clear_difference", bm, arms), ("tie", ""))
        self.assertEqual(frame.unblind("indeterminate", bm, arms), ("abstain", "indeterminate"))
        self.assertEqual(frame.unblind("not_judgeable", bm, arms), ("abstain", "not_judgeable"))
        self.assertEqual(frame.unblind("", bm, arms), ("abstain", "invalid"))
        self.assertEqual(frame.unblind("3_better", bm, arms), ("abstain", "invalid"))

    def test_arm_of_release_refuses_unknown(self):
        self.assertEqual(frame.arm_of_release("warning_visibility", "warning-visible"), "treatment")
        self.assertEqual(frame.arm_of_release("deferred_discovery", "deferred-off"), "control")
        with self.assertRaises(ValueError):
            frame.arm_of_release("warning_visibility", "pr2723-after")

    def test_canonical_order_uses_frozen_blinded_runs(self):
        for task in ("wb_01_np_divide_zero", "argon-bubble", "396c5a2_1", "agent_capacity_audit"):
            for flipped in (False, True):
                ordered = blinded_runs(task, Path("a"), {}, Path("b"), {}, flip=flipped)
                expect = "ab" if ordered[0][1] == "A" else "ba"
                self.assertEqual(frame.canonical_order(task, flipped), expect)
            self.assertNotEqual(frame.canonical_order(task, False), frame.canonical_order(task, True))


class RowTests(unittest.TestCase):
    def _row(self, **kw):
        base = dict(method="m", feature="f", task_id="t", execution_rep=0, judgment_index=1, order="ab", blinded_verdict="x", label="tie")
        base.update(kw)
        return frame.Row(**base)

    def test_abstain_requires_reason_and_vice_versa(self):
        self._row(label="abstain", abstain_reason="missing")
        with self.assertRaises(ValueError):
            self._row(label="abstain")
        with self.assertRaises(ValueError):
            self._row(label="tie", abstain_reason="missing")
        with self.assertRaises(ValueError):
            self._row(label="better")

    def test_csv_round_trip(self):
        rows = [self._row(), self._row(label="abstain", abstain_reason="missing", native_score_treatment=None, native_score_control=0.5)]
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "f.csv"
            self.assertEqual(frame.write_csv(rows, p), 2)
            back = frame.read_csv(p)
        self.assertEqual(back, rows)


class FixtureReaderTests(unittest.TestCase):
    """A two-pair tree built on the fly, exercising every reader path."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.root = root
        self.entries = []
        for task, feature, rel_t, rel_c, score_t, score_c in [
            ("t_even", "warning_visibility", "warning-visible", "warning-hidden", 1.0, 0.0),
            ("t_odd", "deferred_discovery", "deferred-on", "deferred-off", 1.0, 1.0),
        ]:
            run_t, run_c = root / f"run_{task}_T", root / f"run_{task}_C"
            for run, rel, score in ((run_t, rel_t, score_t), (run_c, rel_c, score_c)):
                run.mkdir()
                (run / "run.json").write_text(json.dumps({"task_id": task, "release": rel, "rep": 0}))
                (run / "benchmark_result.json").write_text(json.dumps({"score": score}))
            # run_a is the control here on purpose, so A != treatment
            self.entries.append({"feature": feature, "task_id": task, "run_a": str(run_c), "run_b": str(run_t)})
        (root / "manifest.json").write_text(json.dumps({"entries": self.entries}))
        # schedule: three judgments per pair, orders ab, ba, ab
        slots = []
        for e in self.entries:
            for k, order in ((1, "ab"), (2, "ba"), (3, "ab")):
                slots.append({"feature": e["feature"], "task_id": e["task_id"], "slot": k, "order": order})
        (root / "schedule.json").write_text(json.dumps({"slots_list": slots}))
        self.reviews = root / "reviews"
        # write verdict files: judgment 1 says 2_better, judgment 2 says 1_better, judgment 3 missing
        for e in self.entries:
            for k, verdict in ((1, "2_better"), (2, "1_better")):
                d = self.reviews / e["feature"] / e["task_id"] / f"slot{k}"
                d.mkdir(parents=True)
                (d / "comparison_verdict.json").write_text(json.dumps({"verdict": verdict, "rationale": "r", "evidence_cited": []}))
                (d / "attribution_verdict.json").write_text(
                    "Here is the attribution.\n" + json.dumps({"attribution": "supported_connection", "attributed_files": ["x.rs", "y.rs"], "causal_strength": "single_change_causal"})
                )

    def tearDown(self):
        self.tmp.cleanup()

    def test_repeated_reader_labels_orders_and_missing(self):
        rows = list(frame.read_scheduled(self.reviews, self.root / "schedule.json", self.root / "manifest.json", method="deep_evaluator"))
        self.assertEqual(len(rows), 6)
        by = {(r.task_id, r.judgment_index): r for r in rows}
        for task in ("t_even", "t_odd"):
            # Whatever the canonical orientation, the unblinded label must follow the blind map
            # that blinded_runs gives for this task and order; judgment 2 is flipped.
            for k, verdict in ((1, "2_better"), (2, "1_better")):
                r = by[(task, k)]
                bm = {label: src for label, src, _, _ in blinded_runs(task, Path("a"), {}, Path("b"), {}, flip=(k == 2))}
                version = "Version 1" if verdict == "1_better" else "Version 2"
                expect = "treatment" if bm[version] == "B" else "control"  # run_b is the treatment in this fixture
                self.assertEqual(r.label, expect, (task, k))
                self.assertEqual(r.attribution_label, "supported_connection")
                self.assertEqual(r.attribution_files, "x.rs;y.rs")
                self.assertEqual(r.model, "vertex/claude-opus-4-8")
            miss = by[(task, 3)]
            self.assertEqual((miss.label, miss.abstain_reason, miss.blinded_verdict), ("abstain", "missing", ""))
            self.assertEqual([by[(task, k)].order for k in (1, 2, 3)], [frame.canonical_order(task, False), frame.canonical_order(task, True), frame.canonical_order(task, False)])
        self.assertTrue(all(r.native_score_treatment is not None for r in rows))

    def test_native_reader_sign_and_tie_band(self):
        rows = {r.task_id: r for r in frame.read_native(self.root / "manifest.json")}
        self.assertEqual(rows["t_even"].label, "treatment")
        self.assertEqual(rows["t_odd"].label, "tie")
        wide = {r.task_id: r for r in frame.read_native(self.root / "manifest.json", tie_band=2.0)}
        self.assertEqual(wide["t_even"].label, "tie")

    def test_pair_with_two_runs_of_same_arm_is_refused(self):
        bad = dict(self.entries[0])
        bad["run_a"] = bad["run_b"]
        (self.root / "bad.json").write_text(json.dumps({"entries": [bad]}))
        with self.assertRaises(ValueError):
            list(frame.read_native(self.root / "bad.json"))


if __name__ == "__main__":
    unittest.main()
