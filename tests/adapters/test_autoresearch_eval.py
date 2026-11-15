from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
EXPERIMENTS = REPO_ROOT / "experiments"
ADAPTER = EXPERIMENTS / "adapters/autoresearch_eval/adapt.py"

from experiments.adapters.autoresearch_eval.adapt import AdapterError, adapt_run
from experiments.validate_run import load_run


PINNED_REVISION = "6349914ed1838b0531a564522766a30640fc94fd"


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


class AutoResearchEvalAdapterTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.task = self.root / "task"
        (self.task / "tests").mkdir(parents=True)
        (self.task / "instruction.md").write_text("# Prompt\nInvestigate the stated tension.\n", encoding="utf-8")
        (self.task / "task.toml").write_text(
            'version = "1.0"\n[metadata]\nbenchmark = "SciDiscovery"\n'
            'instance_id = "fixture-task"\ncategory = "discovery"\n'
            '[verifier]\nmodule = "tests.evaluate"\n',
            encoding="utf-8",
        )
        _write_json(self.task / "tests" / "task_meta.json", {"rubric": {"task_id": "fixture-task"}})

        self.workspace = self.root / "workspace"
        self.workspace.mkdir()
        self.report = "# Research report\n\nA complete conclusion with café.\n"
        (self.workspace / "report.md").write_text(self.report, encoding="utf-8")
        self.decision = {"conclusion": "A complete conclusion.", "result": {"value": 0.91}}
        _write_json(self.workspace / "decision.json", self.decision)
        (self.workspace / "support").mkdir()
        self.binary = b"\x00\x01\xfffigure"
        (self.workspace / "support" / "figure.bin").write_bytes(self.binary)

        use = {
            "type": "assistant",
            "message": {"content": [{"type": "tool_use", "id": "search-1", "name": "WebSearch", "input": {"query": "full query"}}]},
        }
        result = {
            "type": "user",
            "message": {"content": [{"type": "tool_result", "tool_use_id": "search-1", "content": "complete retrieved evidence " + "x" * 5000}]},
        }
        complete = {"type": "result", "subtype": "success", "result": self.report}
        self.native_log = json.dumps(use) + "\n" + json.dumps(result) + "\n" + json.dumps(complete) + "\n"
        self.trajectory = self.root / "trajectory.json"
        _write_json(
            self.trajectory,
            {
                "task_id": "fixture-task",
                "report_md": self.report,
                "decision": self.decision,
                "claude_log": self.native_log,
                "reward": 0.8,
                "reason": "soft rubric",
                "dims": {"conclusion_match": 0.7},
            },
        )
        self.verifier = self.root / "verifier.json"
        self.native_verifier = {"reward": 0.8, "reason": "soft rubric", "dims": {"conclusion_match": 0.7}, "calls": [{"raw": "kept"}]}
        _write_json(self.verifier, self.native_verifier)
        self.requirements = self.root / "requirements.json"
        self.requirements_bytes = b'[{"id":"R1","description":"Write the report","prerequisites":[]}]\n'
        self.requirements.write_bytes(self.requirements_bytes)
        self.diff = self.root / "changes.diff"
        self.diff.write_text("diff --git a/a.py b/a.py\n", encoding="utf-8")
        self.out = self.root / "run"

    def tearDown(self) -> None:
        self.temp.cleanup()

    def _adapt(self, **overrides: object) -> Path:
        args = {
            "task_dir": self.task,
            "trajectory_path": self.trajectory,
            "workspace_dir": self.workspace,
            "verifier_result_path": self.verifier,
            "changes_diff_path": self.diff,
            "output_dir": self.out,
            "task_kind": "open-ended-discovery",
            "requirements_path": self.requirements,
        }
        args.update(overrides)
        return adapt_run(**args)

    def test_adapts_released_claude_envelope_without_losing_evidence(self) -> None:
        run = self._adapt()
        loaded = load_run(run, require_requirements=True)

        self.assertEqual(loaded["task_id"], "fixture-task")
        self.assertEqual(loaded["task_prompt"], "# Prompt\nInvestigate the stated tension.\n")
        self.assertEqual(loaded["final_agent_message"], self.report)
        self.assertEqual((run / "artifacts" / "workspace" / "support" / "figure.bin").read_bytes(), self.binary)
        self.assertEqual((run / "artifacts" / "report.md").read_text(encoding="utf-8"), self.report)
        self.assertEqual(json.loads((run / "artifacts" / "decision.json").read_text()), self.decision)
        self.assertEqual((run / "requirements.json").read_bytes(), self.requirements_bytes)
        self.assertEqual((run / "changes.diff").read_bytes(), self.diff.read_bytes())

        trace_rows = [json.loads(line) for line in (run / "raw_trace.jsonl").read_text().splitlines()]
        self.assertEqual("".join(row["raw"] for row in trace_rows), self.native_log)
        retrieval = json.loads((run / "artifacts" / "retrieval_evidence.json").read_text())
        self.assertEqual(retrieval["calls"][0]["result"], "complete retrieved evidence " + "x" * 5000)

        benchmark = json.loads((run / "benchmark_result.json").read_text())
        self.assertEqual(benchmark["native_output"], self.native_verifier)
        self.assertEqual(benchmark["score"], 0.8)
        self.assertFalse((run / "artifacts" / "benchmark_result.json").exists())
        run_record = json.loads((run / "run.json").read_text())
        self.assertEqual(run_record["provenance"]["source_revision"], PINNED_REVISION)
        self.assertNotIn(str(self.root), json.dumps(run_record))
        manifest = json.loads((run / "artifacts" / "manifest.json").read_text())
        item = next(x for x in manifest["files"] if x["path"] == "workspace/support/figure.bin")
        self.assertEqual(item["sha256"], hashlib.sha256(self.binary).hexdigest())

    def test_supports_target_anchored_label_without_inferring_it(self) -> None:
        run = self._adapt(task_kind="target-anchored-optimization")
        run_record = json.loads((run / "run.json").read_text())
        self.assertEqual(run_record["provenance"]["task_kind"], "target-anchored-optimization")

    def test_missing_trace_claim_is_recorded_but_not_rejected_by_loader(self) -> None:
        data = json.loads(self.trajectory.read_text())
        events = [json.loads(line) for line in data["claude_log"].splitlines()]
        events.insert(
            -1,
            {
                "type": "assistant",
                "message": {
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "write-missing",
                            "name": "Write",
                            "input": {"file_path": "missing-analysis.txt", "content": "not captured"},
                        }
                    ]
                },
            },
        )
        data["claude_log"] = "".join(json.dumps(event) + "\n" for event in events)
        _write_json(self.trajectory, data)

        run = self._adapt()
        run_record = json.loads((run / "run.json").read_text())

        self.assertTrue(run_record["completeness"]["ok"], run_record["completeness"]["reasons"])
        load_run(run, require_requirements=True)

    def test_rejects_unsupported_or_ambiguous_trajectory_shape(self) -> None:
        data = json.loads(self.trajectory.read_text())
        data["gemini_log"] = "{}\n"
        _write_json(self.trajectory, data)
        with self.assertRaisesRegex(AdapterError, "exactly one supported log field"):
            self._adapt()

    def test_rejects_report_that_disagrees_with_workspace(self) -> None:
        (self.workspace / "report.md").write_text("different", encoding="utf-8")
        with self.assertRaisesRegex(AdapterError, "report_md does not match"):
            self._adapt()

    def test_rejects_gemini_without_structured_raw_tail(self) -> None:
        data = json.loads(self.trajectory.read_text())
        del data["claude_log"]
        data["gemini_log"] = "flattened and lossy"
        _write_json(self.trajectory, data)
        with self.assertRaisesRegex(AdapterError, "RAW stream-json"):
            self._adapt()

    def test_refuses_existing_output_and_workspace_symlinks(self) -> None:
        self.out.mkdir()
        with self.assertRaisesRegex(AdapterError, "already exists"):
            self._adapt()
        self.out.rmdir()
        (self.workspace / "link").symlink_to(self.workspace / "report.md")
        with self.assertRaisesRegex(AdapterError, "symlink"):
            self._adapt()

    def test_refuses_broken_symlink_output_destination(self) -> None:
        self.out.symlink_to(self.root / "missing-target", target_is_directory=True)

        with self.assertRaisesRegex(AdapterError, "already exists"):
            self._adapt()

        self.assertTrue(self.out.is_symlink())

    def test_refuses_output_inside_input_workspace(self) -> None:
        nested_output = self.workspace / "nested-run"
        with self.assertRaisesRegex(AdapterError, "outside the input workspace"):
            self._adapt(output_dir=nested_output)
        self.assertFalse(nested_output.exists())

    def test_cli_documents_and_executes_the_same_adapter(self) -> None:
        cmd = [
            sys.executable,
            str(ADAPTER),
            "--task-dir", str(self.task),
            "--trajectory", str(self.trajectory),
            "--workspace", str(self.workspace),
            "--verifier-result", str(self.verifier),
            "--changes-diff", str(self.diff),
            "--requirements", str(self.requirements),
            "--task-kind", "open-ended-discovery",
            "--output", str(self.out),
        ]
        proc = subprocess.run(cmd, text=True, capture_output=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(Path(proc.stdout.strip()).resolve(), self.out.resolve())
        self.assertTrue((self.out / "run.json").is_file())


if __name__ == "__main__":
    unittest.main()
