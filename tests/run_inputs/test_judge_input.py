from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from experiments import judge_input, validate_run


class JudgeInputTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)
        self.run_dir = self.root / "run"
        self.run_dir.mkdir()
        self.trace_bytes = b'{"event":"tool","payload":"\\u2603"}\n\x00\xff'
        (self.run_dir / "raw_trace.jsonl").write_bytes(self.trace_bytes)
        (self.run_dir / "artifacts").mkdir()
        (self.run_dir / "artifacts" / "nested").mkdir()
        self.artifact_bytes = b"\x00\x01binary vA release-A artifact\xff"
        (self.run_dir / "artifacts" / "nested" / "result.bin").write_bytes(self.artifact_bytes)
        (self.run_dir / "changes.diff").write_text("SECRET_DIFF_SENTINEL")
        self.requirements_bytes = b'[{"id":"r1","description":"Do it.","prerequisites":[]}]'
        (self.run_dir / "requirements.json").write_bytes(self.requirements_bytes)
        (self.run_dir / "benchmark_result.json").write_text(
            json.dumps({"scorer": "official", "scorer_revision": "SECRET_SCORE", "score": 1})
        )
        (self.run_dir / "release-label.txt").write_text("SECRET_RELEASE")
        self.run_record = {
            "task_id": "task-1",
            "release": "SECRET_RELEASE",
            "provenance": {"parent_path": "/secret/parent"},
            "task_prompt": "Complete the task.\n",
            "final_agent_message": "Finished.\n",
            "raw_trace_path": "raw_trace.jsonl",
            "artifacts_path": "artifacts",
            "changes_diff_path": "changes.diff",
            "exit_code": 0,
            "timed_out": False,
            "completeness": {"ok": True, "reasons": []},
        }
        (self.run_dir / "run.json").write_text(json.dumps(self.run_record))

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    @staticmethod
    def _members(directory: Path) -> list[str]:
        return sorted(path.relative_to(directory).as_posix() for path in directory.rglob("*"))

    def _assert_no_sensitive_inputs(self, destination: Path) -> None:
        for excluded in (
            "run.json",
            "changes.diff",
            "benchmark_result.json",
            "release-label.txt",
        ):
            self.assertFalse((destination / excluded).exists(), excluded)
        rendered_parts = []
        for path in destination.rglob("*"):
            if not path.is_file():
                continue
            try:
                rendered_parts.append(path.read_bytes().decode("utf-8"))
            except UnicodeDecodeError:
                continue
        rendered = "\n".join(rendered_parts)
        self.assertNotIn(str(self.run_dir), rendered)
        self.assertNotIn("SECRET_DIFF_SENTINEL", rendered)
        self.assertNotIn("SECRET_SCORE", rendered)
        self.assertNotIn("SECRET_RELEASE", rendered)
        self.assertNotIn("/secret/parent", rendered)

    def test_final_answer_input_has_exact_allowlist(self) -> None:
        destination = self.root / "final-answer"

        judge_input.build_final_answer_input(self.run_dir, destination)

        self.assertEqual(self._members(destination), ["final_response.txt", "task.txt"])
        self.assertEqual((destination / "task.txt").read_text(), "Complete the task.\n")
        self.assertEqual((destination / "final_response.txt").read_text(), "Finished.\n")
        self._assert_no_sensitive_inputs(destination)

    def test_final_answer_input_does_not_require_or_scan_excluded_evidence(self) -> None:
        (self.run_dir / "raw_trace.jsonl").unlink()
        shutil.rmtree(self.run_dir / "artifacts")
        (self.run_dir / "changes.diff").unlink()
        (self.run_dir / "requirements.json").write_text("not-json")
        (self.run_dir / "benchmark_result.json").write_text("not-json")
        (self.run_dir / "excluded-link").symlink_to(self.root / "missing")

        destination = self.root / "final-answer-minimal"
        judge_input.build_final_answer_input(self.run_dir, destination)

        self.assertEqual(self._members(destination), ["final_response.txt", "task.txt"])

    def test_full_trace_input_has_exact_allowlist_and_byte_exact_copies(self) -> None:
        destination = self.root / "full-trace"

        judge_input.build_full_trace_input(self.run_dir, destination)

        self.assertEqual(
            self._members(destination),
            [
                "artifacts",
                "artifacts/nested",
                "artifacts/nested/result.bin",
                "raw_trace.jsonl",
                "task.txt",
            ],
        )
        self.assertEqual((destination / "raw_trace.jsonl").read_bytes(), self.trace_bytes)
        self.assertEqual(
            (destination / "artifacts" / "nested" / "result.bin").read_bytes(),
            self.artifact_bytes,
        )
        self._assert_no_sensitive_inputs(destination)

    def test_full_trace_refuses_an_arm_tell_and_masks_study_paths(self) -> None:
        (self.run_dir / "raw_trace.jsonl").write_text('{"event":"tool","text":"see pr2723-after"}\n')
        with self.assertRaises(judge_input.ArmTellError):
            judge_input.build_full_trace_input(self.run_dir, self.root / "refused")
        self.assertFalse((self.root / "refused").exists())

        path = "/Users/someone/research/deep-evaluator-results/execution/image/native-0a1b/cells/run-2c3d/workspace"
        (self.run_dir / "raw_trace.jsonl").write_text('{"event":"tool","text":"cwd ' + path + '/data"}\n')
        destination = self.root / "masked"
        judge_input.build_full_trace_input(self.run_dir, destination)
        self.assertEqual((destination / "raw_trace.jsonl").read_text(), '{"event":"tool","text":"cwd <workspace>/data"}\n')

    def test_rejects_forbidden_provenance_filename_nested_in_artifacts(self) -> None:
        (self.run_dir / "artifacts" / "benchmark_result.json").write_text("{}")

        with self.assertRaisesRegex(judge_input.JudgeInputError, "forbidden"):
            judge_input.build_full_trace_input(self.run_dir, self.root / "judge-input")

    def test_requirement_input_has_exact_allowlist_and_byte_exact_requirements(self) -> None:
        destination = self.root / "requirement"

        judge_input.build_requirement_input(self.run_dir, destination)

        self.assertEqual(
            self._members(destination),
            [
                "artifacts",
                "artifacts/nested",
                "artifacts/nested/result.bin",
                "raw_trace.jsonl",
                "requirements.json",
                "task.txt",
            ],
        )
        self.assertEqual((destination / "requirements.json").read_bytes(), self.requirements_bytes)
        self._assert_no_sensitive_inputs(destination)

    def test_rejects_evidence_pointer_outside_the_run_directory(self) -> None:
        external_trace = self.root / "external-trace.jsonl"
        external_trace.write_text("secret parent evidence")
        self.run_record["raw_trace_path"] = str(external_trace)
        (self.run_dir / "raw_trace.jsonl").unlink()
        (self.run_dir / "run.json").write_text(json.dumps(self.run_record))

        with self.assertRaisesRegex(judge_input.JudgeInputError, "outside run directory"):
            judge_input.build_full_trace_input(self.run_dir, self.root / "judge-input")

        self.assertFalse((self.root / "judge-input").exists())

    def test_rejects_symlinked_raw_trace(self) -> None:
        real_trace = self.run_dir / "real-trace.jsonl"
        real_trace.write_bytes(self.trace_bytes)
        (self.run_dir / "raw_trace.jsonl").unlink()
        (self.run_dir / "raw_trace.jsonl").symlink_to(real_trace)

        with self.assertRaisesRegex(judge_input.JudgeInputError, "symlink"):
            judge_input.build_full_trace_input(self.run_dir, self.root / "judge-input")

    def test_rejects_symlinked_destination_parent(self) -> None:
        real_parent = self.root / "real-parent"
        real_parent.mkdir()
        linked_parent = self.root / "linked-parent"
        linked_parent.symlink_to(real_parent, target_is_directory=True)

        with self.assertRaisesRegex(judge_input.JudgeInputError, "symlink"):
            judge_input.build_final_answer_input(self.run_dir, linked_parent / "judge-input")

    def test_rejects_destination_inside_source_run(self) -> None:
        destination = self.run_dir / "judge-input"

        with self.assertRaisesRegex(judge_input.JudgeInputError, "inside source run"):
            judge_input.build_full_trace_input(self.run_dir, destination)

        self.assertFalse(destination.exists())
        self.assertEqual(list(self.run_dir.glob(".judge-input.tmp-*")), [])

    def test_rejects_existing_destination_without_modifying_it(self) -> None:
        destination = self.root / "judge-input"
        destination.mkdir()
        sentinel = destination / "keep.txt"
        sentinel.write_text("unchanged")

        with self.assertRaises(FileExistsError):
            judge_input.build_final_answer_input(self.run_dir, destination)

        self.assertEqual(sentinel.read_text(), "unchanged")

    def test_rejects_symlink_destination_even_when_broken(self) -> None:
        destination = self.root / "judge-input"
        destination.symlink_to(self.root / "missing-target", target_is_directory=True)

        with self.assertRaises(FileExistsError):
            judge_input.build_final_answer_input(self.run_dir, destination)

    def test_creates_temporary_destination_when_none_is_given(self) -> None:
        destination = judge_input.build_final_answer_input(self.run_dir)
        self.addCleanup(shutil.rmtree, destination, True)

        self.assertTrue(destination.is_dir())
        self.assertEqual(self._members(destination), ["final_response.txt", "task.txt"])
        self.assertFalse(destination.is_relative_to(self.run_dir))

    def test_failed_copy_does_not_publish_partial_destination(self) -> None:
        destination = self.root / "judge-input"
        with mock.patch.object(judge_input, "copy_blinded", side_effect=OSError("copy failed")):
            with self.assertRaisesRegex(OSError, "copy failed"):
                judge_input.build_full_trace_input(self.run_dir, destination)

        self.assertFalse(destination.exists())
        self.assertEqual(list(self.root.glob(".judge-input.tmp-*")), [])


if __name__ == "__main__":
    unittest.main()
