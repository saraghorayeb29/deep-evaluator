from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from experiments import validate_run


class RunContractTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.run_dir = Path(self.temporary_directory.name) / "run"
        self.run_dir.mkdir()
        (self.run_dir / "raw_trace.jsonl").write_text('{"type":"event"}\n')
        (self.run_dir / "artifacts").mkdir()
        (self.run_dir / "artifacts" / "answer.txt").write_text("answer")
        (self.run_dir / "changes.diff").write_text("")
        self.run_record = {
            "task_id": "task-1",
            "release": "candidate",
            "task_prompt": "Complete the task.",
            "final_agent_message": "Done.",
            "raw_trace_path": "raw_trace.jsonl",
            "artifacts_path": "artifacts",
            "changes_diff_path": "changes.diff",
            "exit_code": 0,
            "timed_out": False,
            "completeness": {"ok": True, "reasons": []},
        }
        self._write_run()

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def _write_run(self) -> None:
        (self.run_dir / "run.json").write_text(json.dumps(self.run_record))

    def test_load_run_uses_run_json_and_resolves_canonical_files(self) -> None:
        loaded = validate_run.load_run(self.run_dir)

        self.assertEqual(loaded["task_id"], "task-1")
        self.assertEqual(loaded["raw_trace_path"], (self.run_dir / "raw_trace.jsonl").resolve())
        self.assertEqual(loaded["artifacts_path"], (self.run_dir / "artifacts").resolve())
        self.assertEqual(loaded["changes_diff_path"], (self.run_dir / "changes.diff").resolve())

    def test_normalized_json_is_not_a_fallback(self) -> None:
        (self.run_dir / "normalized.json").write_text((self.run_dir / "run.json").read_text())
        (self.run_dir / "run.json").unlink()

        with self.assertRaisesRegex(validate_run.RunValidationError, "run.json"):
            validate_run.load_run(self.run_dir)

    def test_requirements_sidecar_preserves_dependencies(self) -> None:
        requirements = [
            {"id": "foundation", "description": "Build the foundation.", "prerequisites": []},
            {"id": "feature", "description": "Add the feature.", "prerequisites": ["foundation"]},
        ]
        (self.run_dir / "requirements.json").write_text(json.dumps(requirements))

        loaded = validate_run.load_run(self.run_dir, require_requirements=True)

        self.assertEqual(loaded["requirements"], requirements)

    def test_required_requirements_sidecar_fails_closed_when_missing(self) -> None:
        with self.assertRaisesRegex(validate_run.RunValidationError, "requirements.json"):
            validate_run.load_run(self.run_dir, require_requirements=True)

    def test_incomplete_run_is_ineligible(self) -> None:
        self.run_record["completeness"] = {"ok": False, "reasons": ["trace truncated"]}
        self._write_run()

        with self.assertRaisesRegex(validate_run.RunValidationError, "trace truncated"):
            validate_run.load_run(self.run_dir)

    def test_pair_requires_the_same_task_and_requirements(self) -> None:
        requirements = [{"id": "r1", "description": "Do it.", "prerequisites": []}]
        (self.run_dir / "requirements.json").write_text(json.dumps(requirements))
        other = Path(self.temporary_directory.name) / "other"
        other.mkdir()
        for name in ("raw_trace.jsonl", "changes.diff"):
            (other / name).write_text("")
        (other / "artifacts").mkdir()
        other_run_record = dict(self.run_record)
        other_run_record["task_id"] = "different-task"
        (other / "run.json").write_text(json.dumps(other_run_record))
        (other / "requirements.json").write_text(json.dumps(requirements))

        with self.assertRaisesRegex(validate_run.RunValidationError, "task_id mismatch"):
            validate_run.load_pair(self.run_dir, other, require_requirements=True)

    def test_pair_requires_the_same_task_prompt(self) -> None:
        other = Path(self.temporary_directory.name) / "other"
        other.mkdir()
        (other / "raw_trace.jsonl").write_text('{"type":"event"}\n')
        (other / "artifacts").mkdir()
        (other / "changes.diff").write_text("")
        other_run_record = dict(self.run_record)
        other_run_record["task_prompt"] = "A different task prompt."
        (other / "run.json").write_text(json.dumps(other_run_record))

        with self.assertRaisesRegex(validate_run.RunValidationError, "task_prompt differs"):
            validate_run.load_pair(self.run_dir, other)


if __name__ == "__main__":
    unittest.main()
