"""Tests for the infra audit and the schedule builder: fixture runs, no results tree."""

from __future__ import annotations

import json
import os
import random
import tempfile
import unittest
from pathlib import Path

from experiments import infra_audit
from experiments.evaluator import build_schedule

ARCHIVE = Path(os.environ.get("DEEP_EVALUATOR_ARCHIVE", Path.home() / "research" / "deep-evaluator-results" / "archive-2026-09-08-prompt-fidelity"))


def _run(root: Path, name: str, *, trace_events=(), log: str = "", meta: dict | None = None, result: bool = True) -> Path:
    run = root / name
    run.mkdir(parents=True)
    (run / "raw_trace.jsonl").write_text("".join(json.dumps(e) + "\n" for e in trace_events))
    if result:
        (run / "benchmark_result.json").write_text("{}")
    (run / "run.log").write_text(log)
    (run / "run.json").write_text(json.dumps({"exit_code": 0, **(meta or {})}))
    return run


TOOL = {"type": "response_item", "payload": {"type": "function_call"}}


class InfraAuditTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_clean_run_has_no_signal(self):
        run = _run(self.root, "ok", trace_events=[TOOL, TOOL], log="exec ls\nexec cat\ntokens used 10\n")
        self.assertEqual(infra_audit.audit_run(run), {"infra": [], "model": []})

    def test_missing_result_is_infra(self):
        run = _run(self.root, "nores", trace_events=[TOOL], result=False)
        self.assertEqual(infra_audit.audit_run(run)["infra"], ["missing_files"])

    def test_timeout_from_meta_or_log(self):
        self.assertIn("timeout", infra_audit.audit_run(_run(self.root, "t1", trace_events=[TOOL], meta={"timed_out": True}))["infra"])
        self.assertIn("timeout", infra_audit.audit_run(_run(self.root, "t2", trace_events=[TOOL], log="[HARNESS] TIMEOUT\n"))["infra"])

    def test_collector_truncation_when_log_shows_calls_the_trace_lacks(self):
        log = "".join(f"exec cmd{i}\n" for i in range(8))
        sig = infra_audit.audit_run(_run(self.root, "trunc", trace_events=[], log=log))
        self.assertTrue(any(s.startswith("collector_truncation") for s in sig["infra"]), sig)

    def test_gateway_error_only_when_unrecovered_and_nonzero_exit(self):
        bad = _run(self.root, "gw", trace_events=[TOOL], log="stream disconnected\n", meta={"exit_code": 1})
        self.assertTrue(any(s.startswith("gateway_error") for s in infra_audit.audit_run(bad)["infra"]))
        recovered = _run(self.root, "gw2", trace_events=[TOOL], log="stream disconnected\n...\ntokens used 5\n", meta={"exit_code": 0})
        self.assertEqual(infra_audit.audit_run(recovered)["infra"], [])

    def test_zero_tool_calls_is_model_not_infra(self):
        sig = infra_audit.audit_run(_run(self.root, "noop", trace_events=[], log="short\n"))
        self.assertEqual(sig, {"infra": [], "model": ["zero_tool_calls"]})

    def test_replicate_report_lists_exclusions(self):
        runs = self.root / "execution" / "warning" / "runs-rep1"
        _run(runs, "run_a_warning-hidden_rep1", trace_events=[TOOL])
        _run(runs, "run_a_warning-visible_rep1", trace_events=[TOOL], result=False)
        report = infra_audit.audit_replicate(self.root, "warning", 1)
        self.assertEqual(report["runs"], 2)
        self.assertEqual(report["infra_excluded"], ["run_a_warning-visible_rep1"])
        self.assertEqual(report["model_noops"], [])


class BuildScheduleTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        runs = self.root / "execution" / "warning" / "runs-rep0"
        for task in ("t1", "t2", "t3", "t4"):
            for release in ("warning-hidden", "warning-visible"):
                (runs / f"run_{task}_{release}_rep0").mkdir(parents=True)
        (self.root / "execution" / "infra-audit-rep0-warning.json").write_text(json.dumps({"infra_excluded": ["run_t3_warning-hidden_rep0"]}))
        self.wt = self.root / "wt"

    def tearDown(self):
        self.tmp.cleanup()

    def test_pairs_exclude_audited_runs_and_name_worktrees(self):
        pairs = build_schedule.pairs_for(self.root, self.wt, "warning", 0)
        self.assertEqual([p["task_id"] for p in pairs], ["t1", "t2", "t4"])
        self.assertTrue(pairs[0]["run_a"].endswith("run_t1_warning-hidden_rep0"))
        self.assertTrue(pairs[0]["run_b"].endswith("run_t1_warning-visible_rep0"))
        self.assertEqual(Path(pairs[0]["worktree_a"]).name, "ordered-output-before")

    def test_schedule_is_three_per_pair_two_to_one_and_seeded(self):
        manifest, schedule = build_schedule.build(self.root, self.wt, 0, ["warning"])
        self.assertEqual((manifest["pair_count"], schedule["slots"], schedule["seed"]), (3, 9, 20260907))
        by_pair: dict[str, list[str]] = {}
        for s in schedule["slots_list"]:
            by_pair.setdefault(s["pair"], []).append(s["order"])
        for i, pair in enumerate(sorted(by_pair, key=lambda p: [e["task_id"] for e in manifest["entries"]].index(p.split("/")[1]))):
            orders = sorted(by_pair[pair])
            self.assertEqual(orders, ["ab", "ab", "ba"] if i % 2 == 0 else ["ab", "ba", "ba"], pair)
        self.assertEqual(sorted(s["launch_index"] for s in schedule["slots_list"]), list(range(1, 10)))
        again = build_schedule.build(self.root, self.wt, 0, ["warning"])[1]
        self.assertEqual(schedule, again)
        self.assertNotEqual(schedule["slots_list"], build_schedule.build(self.root, self.wt, 1, ["warning"])[1]["slots_list"])

    def test_write_records_manifest_hash(self):
        manifest, schedule = build_schedule.build(self.root, self.wt, 0, ["warning"])
        mp, sp = build_schedule.write(manifest, schedule, self.root / "judging", 0)
        written = json.loads(sp.read_text())
        self.assertEqual(written["manifest"], mp.name)
        self.assertEqual(len(written["manifest_sha256"]), 64)


@unittest.skipUnless((ARCHIVE / "judging" / "schedule-rep1-x3.json").exists(), "archived rep-1 schedule not present")
class ArchivedScheduleReproductionTests(unittest.TestCase):
    """The slot logic reproduces the rep-1 schedule (built 2026-09-08) from its manifest, slot for slot.

    Rep 0's schedule (2026-09-07) was built by an earlier script that is not preserved and does
    not reproduce from this logic; recorded in EXPERIMENTS.md as a provenance gap of the archived run.
    """

    def test_rep1_schedule_reproduces_from_its_manifest(self):
        manifest = json.loads((ARCHIVE / "judging" / "manifest-rep1-pairs.json").read_text())
        archived = json.loads((ARCHIVE / "judging" / "schedule-rep1-x3.json").read_text())
        rng = random.Random(archived["seed"])
        slots = []
        for i, e in enumerate(manifest["entries"]):
            majority = "ab" if i % 2 == 0 else "ba"
            orders = [majority, majority, "ba" if majority == "ab" else "ab"]
            rng.shuffle(orders)
            slots += [(f"{e['feature']}/{e['task_id']}", s, o) for s, o in enumerate(orders, start=1)]
        rng.shuffle(slots)
        mine = {(p, s): (o, k) for k, (p, s, o) in enumerate(slots, start=1)}
        theirs = {(x["pair"], x["slot"]): (x["order"], x["launch_index"]) for x in archived["slots_list"]}
        self.assertEqual(mine, theirs)
        self.assertEqual(build_schedule.SEED_BASE + 1, archived["seed"])
        self.assertEqual(build_schedule.CONSENSUS_RULE, archived["consensus_rule"])
        self.assertEqual(build_schedule.ORDER_RULE, archived["order_rule"])


if __name__ == "__main__":
    unittest.main()
