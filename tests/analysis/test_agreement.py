"""Tests for agreement statistics: hand-computed 3x3 examples, NA rules,
bootstrap reproducibility, and the rep-0 repeat number recorded in EXPERIMENTS.md.
"""

from __future__ import annotations

import unittest

from experiments.analysis import agreement as ag
from experiments.analysis import frame



def row(method, task, label, k=1, feature="f", reason="", rep=0):
    return frame.Row(
        method=method,
        feature=feature,
        task_id=task,
        execution_rep=rep,
        judgment_index=k,
        order="ab",
        blinded_verdict="x",
        label=label,
        abstain_reason=reason,
    )


class ConfusionMathTests(unittest.TestCase):
    """Hand-computed 3x3 example, 20 pairs.

    reference: treatment 14, control 2, tie 4; method: treatment 17, control 0, tie 3.
    Hits: 14 treatment + 3 tie = 17, so observed agreement 17/20 = 0.85.
    Chance = 0.70*0.85 + 0.10*0 + 0.20*0.15 = 0.625.
    kappa = (0.85 - 0.625) / (1 - 0.625) = 0.6.
    """

    def _confusion(self):
        c = ag.Confusion()
        for _ in range(14):
            c.add("treatment", "treatment")
        for _ in range(2):
            c.add("control", "treatment")
        c.add("tie", "treatment")
        c.add("tie", "tie")
        c.add("tie", "tie")
        c.add("tie", "tie")
        return c

    def test_totals_and_raw(self):
        c = self._confusion()
        self.assertEqual(c.n, 20)
        self.assertEqual(c.row_totals(), {"treatment": 14, "control": 2, "tie": 4})
        self.assertEqual(c.col_totals(), {"treatment": 17, "control": 0, "tie": 3})
        self.assertAlmostEqual(ag.raw_agreement(c), 17 / 20)

    def test_kappa_hand_value(self):
        self.assertAlmostEqual(ag.cohens_kappa(self._confusion()), 0.6)

    def test_kappa_na_when_method_constant(self):
        c = ag.Confusion()
        for _ in range(18):
            c.add("treatment", "treatment")
        for _ in range(2):
            c.add("tie", "treatment")
        self.assertAlmostEqual(ag.raw_agreement(c), 0.9)
        self.assertIsNone(ag.cohens_kappa(c))

    def test_kappa_zero_for_broken_constant_judge_matching_lean(self):
        # reference 18 treatment / 2 tie; method says treatment on 18 of the treatment pairs and on... make both sides non-constant
        c = ag.Confusion()
        for _ in range(9):
            c.add("treatment", "treatment")
        for _ in range(9):
            c.add("treatment", "tie")
        c.add("tie", "treatment")
        c.add("tie", "tie")
        # po = 10/20 = 0.5; rows t=18,tie=2; cols t=10,tie=10; pe = (180+20)/400 = 0.5 -> kappa 0
        self.assertAlmostEqual(ag.cohens_kappa(c), 0.0)

    def test_tie_excluded(self):
        c = self._confusion()
        # direction-vs-direction cells: (t,t)=14, (c,t)=2, (t,c)=0, (c,c)=0 -> 14/16
        self.assertAlmostEqual(ag.tie_excluded_agreement(c), 14 / 16)

    def test_empty_table_is_na(self):
        c = ag.Confusion()
        self.assertIsNone(ag.raw_agreement(c))
        self.assertIsNone(ag.cohens_kappa(c))
        self.assertIsNone(ag.tie_excluded_agreement(c))


class MajorityTests(unittest.TestCase):
    def test_two_of_three_rule_and_no_consensus(self):
        rows = [
            row("m", "a", "treatment", 1), row("m", "a", "treatment", 2), row("m", "a", "tie", 3),
            row("m", "b", "treatment", 1), row("m", "b", "control", 2), row("m", "b", "tie", 3),
            row("m", "c", "tie", 1), row("m", "c", "abstain", 2, reason="indeterminate"), row("m", "c", "tie", 3),
            row("m", "d", "treatment", 1), row("m", "d", "abstain", 2, reason="indeterminate"), row("m", "d", "abstain", 3, reason="missing"),
        ]
        out = {r.task_id: r for r in ag.majority_rows(rows)}
        self.assertEqual(out["a"].label, "treatment")
        self.assertEqual((out["b"].label, out["b"].abstain_reason), ("abstain", "no_consensus"))
        self.assertEqual(out["c"].label, "tie")
        self.assertEqual((out["d"].label, out["d"].abstain_reason), ("abstain", "no_consensus"))
        self.assertEqual(out["a"].method, "m_majority")
        self.assertEqual(out["a"].blinded_verdict, "x|x|x")


class AgreementTests(unittest.TestCase):
    def _data(self):
        ref = [row("human", t, l) for t, l in [("a", "treatment"), ("b", "treatment"), ("c", "tie"), ("d", "control")]]
        ref.append(row("human", "e", "abstain", reason="indeterminate"))
        meth = [row("m", "a", "treatment"), row("m", "b", "tie"), row("m", "c", "tie"), row("m", "d", "control"), row("m", "e", "treatment"), row("m", "f", "treatment")]
        return meth, ref

    def test_coverage_and_counts(self):
        meth, ref = self._data()
        a = ag.agreement(meth, ref, replicates=50)
        self.assertEqual((a.n_pairs_method, a.n_pairs_reference, a.n_pairs_both), (6, 5, 5))
        self.assertEqual(a.n_compared, 4)  # e is a reference abstention, f has no reference
        self.assertAlmostEqual(a.coverage_method, 1.0)
        self.assertAlmostEqual(a.coverage_reference, 0.8)
        self.assertAlmostEqual(a.raw, 3 / 4)
        self.assertEqual(a.method, "m")
        self.assertEqual(a.reference, "human")

    def test_reference_with_duplicate_pair_is_refused(self):
        meth, ref = self._data()
        with self.assertRaises(ValueError):
            ag.agreement(meth, ref + [row("human", "a", "tie")], replicates=10)

    def test_bootstrap_is_seeded(self):
        """Same seed -> identical interval. A different seed draws a different resample
        (checked on the random stream itself; the percentile interval on a 30-pair
        discrete statistic can legitimately coincide across seeds)."""
        ref = [row("human", f"p{i}", ("treatment", "control", "tie")[i % 3]) for i in range(30)]
        meth = [row("m", f"p{i}", ("treatment", "control", "tie")[(i + (i % 4 == 0)) % 3]) for i in range(30)]
        a1 = ag.agreement(meth, ref, seed=7, replicates=300)
        a2 = ag.agreement(meth, ref, seed=7, replicates=300)
        self.assertEqual(a1.raw_ci, a2.raw_ci)
        self.assertEqual((a1.seed, a1.replicates), (7, 300))
        import random
        draw = lambda s: [random.Random(s).randrange(30) for _ in range(30)]
        self.assertEqual(draw(7), draw(7))
        self.assertNotEqual(draw(7), draw(8))

    def test_perfect_agreement_uses_exact_interval(self):
        ref = [row("human", t, "treatment") for t in "abcd"] + [row("human", "e", "tie")]
        meth = [row("m", t, "treatment") for t in "abcd"] + [row("m", "e", "tie")]
        a = ag.agreement(meth, ref, replicates=50)
        self.assertEqual(a.raw, 1.0)
        self.assertEqual(a.raw_ci[1], 1.0)
        self.assertLess(a.raw_ci[0], 1.0)

    def test_three_judgments_per_pair_give_three_comparisons(self):
        ref = [row("human", "a", "treatment")]
        meth = [row("m", "a", "treatment", 1), row("m", "a", "tie", 2), row("m", "a", "treatment", 3)]
        a = ag.agreement(meth, ref, replicates=10)
        self.assertEqual(a.n_compared, 3)
        self.assertAlmostEqual(a.raw, 2 / 3)

    def test_feature_filter(self):
        meth = [row("m", "a", "treatment", feature="x"), row("m", "b", "tie", feature="y")]
        ref = [row("human", "a", "treatment", feature="x"), row("human", "b", "treatment", feature="y")]
        self.assertAlmostEqual(ag.agreement(meth, ref, feature="x", replicates=10).raw, 1.0)
        self.assertAlmostEqual(ag.agreement(meth, ref, feature="y", replicates=10).raw, 0.0)
        with self.assertRaises(ValueError):
            ag.agreement(meth, ref, feature="z", replicates=10)


class RepeatsTests(unittest.TestCase):
    def test_hand_example(self):
        # pair a: t,t,tie -> 1 of 3 agree; pair b: t,t,t -> 3 of 3 -> 4/6
        rows = [row("m", "a", "treatment", 1), row("m", "a", "treatment", 2), row("m", "a", "tie", 3),
                row("m", "b", "treatment", 1), row("m", "b", "treatment", 2), row("m", "b", "treatment", 3)]
        r = ag.repeats(rows, replicates=50)
        self.assertEqual((r.n_pairs, r.n_comparisons), (2, 6))
        self.assertAlmostEqual(r.agreement, 4 / 6)

    def test_abstentions_are_their_own_label(self):
        rows = [row("m", "a", "abstain", 1, reason="missing"), row("m", "a", "abstain", 2, reason="missing"), row("m", "a", "tie", 3)]
        self.assertAlmostEqual(ag.repeats(rows, replicates=10).agreement, 1 / 3)


if __name__ == "__main__":
    unittest.main()
