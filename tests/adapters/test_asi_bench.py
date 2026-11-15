from __future__ import annotations

import hashlib
import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
ADAPTER = REPO_ROOT / "experiments/adapters/asi_bench/adapter.py"


class AsiBenchAdapterCliTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_dir.name)
        self.source = self.root / "source" / "physics.example"
        self.source.mkdir(parents=True)
        self.result_path = self.source / "physics.example__seed31415__b2.json"
        self.outputs = self.result_path.with_suffix(".outputs")
        (self.outputs / "results").mkdir(parents=True)
        self.binary = b"\x93NUMPY\x00\xff\x10"
        (self.outputs / "solution.py").write_bytes(b"print('science')\n")
        (self.outputs / "results" / "array.npy").write_bytes(self.binary)

        self.result = {
            "result_schema_version": 1,
            "instance_id": "physics.example__seed31415",
            "task_id": "physics.example",
            "attempt": 1,
            "prompt_level": "b2",
            "agent_name": "codex",
            "parameters": {"seed": 31415},
            "gates_passed": True,
            "hard_gates_passed": True,
            "soft_gate_failures": 0,
            "gate_results": [
                {
                    "scorer_name": "file_exists",
                    "score": 1.0,
                    "max_score": 1.0,
                    "passed": True,
                    "details": {"checked": "results/array.npy"},
                    "message": "ok",
                    "severity": "hard",
                }
            ],
            "score_results": [
                {
                    "scorer_name": "numerical_accuracy",
                    "score": 87.5,
                    "max_score": 100.0,
                    "passed": True,
                    "details": {"rmse": 0.0125},
                    "message": "within tolerance",
                }
            ],
            "final_score": 87.5,
            "max_possible_score": 100.0,
            "execution_time_seconds": 12.25,
            "status": "completed",
            "provenance": {"agent": {"revision": "agent-rev"}},
            "agent_output": {
                "code_files": ["solution.py"],
                "data_files": ["results/array.npy"],
                "log": "private runner log",
                "status": "completed",
                "persisted_outputs": {
                    "dir": self.outputs.name,
                    "files": [
                        self._manifest("solution.py"),
                        self._manifest("results/array.npy"),
                    ],
                },
            },
        }
        self.result_path.write_text(json.dumps(self.result), encoding="utf-8")
        self.prompt = self.root / "prompt.md"
        self.prompt.write_text("Compute the requested scientific result.\n", encoding="utf-8")
        self.final = self.root / "final.txt"
        self.final.write_text("Completed; outputs are in results/.\n", encoding="utf-8")
        self.trace = self.root / "rollout.jsonl"
        self.trace_bytes = b'{"type":"session_meta","id":"abc"}\n{"type":"event_msg","payload":{"type":"task_complete","last_agent_message":"done"}}\n'
        self.trace.write_bytes(self.trace_bytes)
        self.requirements = self.root / "frozen-requirements.json"
        self.requirements_data = [
            {"id": "R1", "description": "Produce the requested array.", "prerequisites": []}
        ]
        self.requirements.write_text(json.dumps(self.requirements_data), encoding="utf-8")
        self.diff = self.root / "workspace.diff"
        self.diff_bytes = b"diff --git a/solution.py b/solution.py\nnew file mode 100644\n"
        self.diff.write_bytes(self.diff_bytes)
        self.run_dir = self.root / "standard-run"

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def _manifest(self, relative: str) -> dict[str, object]:
        data = (self.outputs / relative).read_bytes()
        return {
            "path": relative,
            "sha256": hashlib.sha256(data).hexdigest(),
            "bytes": len(data),
        }

    def _command(self, *extra: str, include_requirements: bool = True) -> list[str]:
        command = [
            sys.executable,
            str(ADAPTER),
            "--result-json",
            str(self.result_path),
            "--task-prompt-file",
            str(self.prompt),
            "--final-response-file",
            str(self.final),
            "--trace-jsonl",
            str(self.trace),
            "--changes-diff",
            str(self.diff),
            "--scorer-revision",
            "c1f78767c29664de9967b46d32eb4a7733c9050c",
            "--asi-bench-revision",
            "563edcba65c948139e812ced120cc672eb0c3b75",
            "--output-dir",
            str(self.run_dir),
        ]

        if include_requirements:
            command.extend(["--requirements-json", str(self.requirements)])
        command.extend(extra)
        return command

    def _run(self, *extra: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(self._command(*extra), text=True, capture_output=True, check=False)

    def test_cli_writes_lossless_contract_run_from_schema_v1_result(self) -> None:
        completed = self._run()
        self.assertEqual(completed.returncode, 0, completed.stderr)

        self.assertEqual((self.run_dir / "raw_trace.jsonl").read_bytes(), self.trace_bytes)
        self.assertEqual((self.run_dir / "changes.diff").read_bytes(), self.diff_bytes)
        self.assertEqual(
            (self.run_dir / "artifacts" / "results" / "array.npy").read_bytes(), self.binary
        )
        self.assertEqual(
            (self.run_dir / "artifacts" / "solution.py").read_bytes(), b"print('science')\n"
        )
        self.assertEqual(
            json.loads((self.run_dir / "requirements.json").read_text(encoding="utf-8")),
            self.requirements_data,
        )

        benchmark = json.loads((self.run_dir / "benchmark_result.json").read_text())
        self.assertEqual(benchmark["score"], 87.5)
        self.assertEqual(benchmark["components"]["gate_results"], self.result["gate_results"])
        self.assertEqual(benchmark["components"]["score_results"], self.result["score_results"])

        run_record = json.loads((self.run_dir / "run.json").read_text())
        self.assertEqual(run_record["task_id"], "physics.example")
        self.assertEqual(run_record["task_prompt"], self.prompt.read_text())
        self.assertEqual(run_record["final_agent_message"], self.final.read_text())
        self.assertEqual(run_record["raw_trace_path"], "raw_trace.jsonl")
        self.assertEqual(run_record["artifacts_path"], "artifacts")
        self.assertEqual(run_record["changes_diff_path"], "changes.diff")
        self.assertEqual(run_record["exit_code"], 0)
        self.assertFalse(run_record["timed_out"])
        self.assertEqual(run_record["completeness"], {"ok": True, "reasons": []})
        self.assertEqual(
            run_record["provenance"]["asi_bench_revision"],
            "563edcba65c948139e812ced120cc672eb0c3b75",
        )
        manifest_by_path = {
            item["path"]: item for item in run_record["provenance"]["artifact_manifest"]
        }
        self.assertEqual(manifest_by_path["results/array.npy"]["bytes"], len(self.binary))
        self.assertEqual(
            manifest_by_path["results/array.npy"]["sha256"],
            hashlib.sha256(self.binary).hexdigest(),
        )

        probe = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "from experiments.validate_run import load_run; "
                    "run=load_run(r'%s', require_requirements=True); "
                    "assert run['requirements']"
                )
                % self.run_dir,
            ],
            cwd=REPO_ROOT,
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(probe.returncode, 0, probe.stderr)

    def test_cli_uses_matching_public_local_score_instead_of_unscored_placeholder(self) -> None:
        self.result["score_results"] = [{
            "scorer_name": "unscored_submission",
            "score": 0.0,
            "max_score": 0.0,
            "passed": True,
            "details": {"unscored_submission": True},
            "message": "produce-only placeholder",
        }]
        self.result["final_score"] = 0.0
        self.result_path.write_text(json.dumps(self.result), encoding="utf-8")
        local_report = self.root / "local_score_seed31415.json"
        scored_row = {
            "source_result": f"physics.example/{self.result_path.name}",
            "task_id": "physics.example",
            "instance_id": "physics.example__seed31415",
            "prompt_level": "b2",
            "attempt": 1,
            "hard_gates_passed": True,
            "soft_gate_failures": 0,
            "gate_results": self.result["gate_results"],
            "score_results": [{"scorer_name": "numerical_accuracy", "score": 91.0}],
            "final_score": 91.0,
            "max_score": 100.0,
            "scorer_internal_error": False,
        }
        local_report.write_text(json.dumps({
            "schema_version": 1,
            "repo": "seed31415",
            "official": False,
            "score_scope": "public_local",
            "results": [scored_row],
        }), encoding="utf-8")

        completed = self._run("--local-score-report", str(local_report))

        self.assertEqual(completed.returncode, 0, completed.stderr)
        benchmark = json.loads((self.run_dir / "benchmark_result.json").read_text())
        self.assertEqual(benchmark["score"], 91.0)
        self.assertEqual(benchmark["components"]["score_results"], scored_row["score_results"])
        self.assertFalse(benchmark["official"])
        self.assertEqual(benchmark["score_scope"], "public_local")
        run_record = json.loads((self.run_dir / "run.json").read_text())
        self.assertIn("local_score_report_sha256", run_record["provenance"])

    def test_judge_artifacts_exclude_result_and_scorer_sidecars(self) -> None:
        (self.source / (self.result_path.stem + ".trajectory.json")).write_text(
            json.dumps({"reference_answer": "do not expose"}), encoding="utf-8"
        )
        (self.source / "framework_task_info.json").write_text(
            json.dumps({"reference": "do not expose"}), encoding="utf-8"
        )

        completed = self._run()
        self.assertEqual(completed.returncode, 0, completed.stderr)
        artifact_files = {
            path.relative_to(self.run_dir / "artifacts").as_posix()
            for path in (self.run_dir / "artifacts").rglob("*")
            if path.is_file()
        }
        self.assertEqual(artifact_files, {"solution.py", "results/array.npy"})
        artifact_bytes = b"".join(
            path.read_bytes()
            for path in (self.run_dir / "artifacts").rglob("*")
            if path.is_file()
        )
        self.assertNotIn(b"reference_answer", artifact_bytes)
        self.assertNotIn(b"scorer_name", artifact_bytes)

    def test_cli_omits_requirements_when_none_were_prefrozen(self) -> None:
        completed = subprocess.run(
            self._command(include_requirements=False),
            text=True,
            capture_output=True,
            check=False,
        )

        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertFalse((self.run_dir / "requirements.json").exists())
        probe = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "from experiments.validate_run import load_run; "
                    "run=load_run(r'%s'); assert run['requirements'] is None"
                )
                % self.run_dir,
            ],
            cwd=REPO_ROOT,
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(probe.returncode, 0, probe.stderr)

    def test_empty_trace_is_rejected_as_incomplete(self) -> None:
        self.trace.write_bytes(b"")

        completed = self._run()

        self.assertEqual(completed.returncode, 2)
        self.assertIn("trace must not be empty", completed.stderr)
        self.assertFalse(self.run_dir.exists())

    def test_missing_trace_claim_is_recorded_but_not_rejected_by_loader(self) -> None:
        records = [
            {
                "type": "response_item",
                "payload": {
                    "type": "custom_tool_call",
                    "name": "apply_patch",
                    "input": "*** Begin Patch\n*** Add File: missing.txt\n+absent\n*** End Patch",
                },
            },
            {"type": "event_msg", "payload": {"type": "task_complete"}},
        ]
        self.trace.write_text("".join(json.dumps(record) + "\n" for record in records))

        completed = self._run()

        self.assertEqual(completed.returncode, 0, completed.stderr)
        run_record = json.loads((self.run_dir / "run.json").read_text())
        self.assertTrue(run_record["completeness"]["ok"], run_record["completeness"]["reasons"])
        probe = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "from experiments.validate_run import load_run; "
                    "load_run(r'%s', require_requirements=True)"
                )
                % self.run_dir,
            ],
            cwd=REPO_ROOT,
            text=True,
            capture_output=True,
            check=False,
        )
        self.assertEqual(probe.returncode, 0, probe.stderr)

    def test_nonfinite_final_score_is_rejected(self) -> None:
        self.result["final_score"] = math.nan
        self.result_path.write_text(json.dumps(self.result), encoding="utf-8")

        completed = self._run()

        self.assertEqual(completed.returncode, 2)
        self.assertIn("finite", completed.stderr)
        self.assertFalse(self.run_dir.exists())

    def test_invalid_prefrozen_requirements_are_rejected_without_partial_run(self) -> None:
        self.requirements.write_text(
            json.dumps([{"id": "R1", "description": "Broken", "prerequisites": ["UNKNOWN"]}]),
            encoding="utf-8",
        )

        completed = self._run()

        self.assertEqual(completed.returncode, 2)
        self.assertIn("unknown prerequisite", completed.stderr)
        self.assertFalse(self.run_dir.exists())

    def test_undeclared_persisted_output_is_rejected(self) -> None:
        (self.outputs / "undeclared.txt").write_text("unexpected", encoding="utf-8")

        completed = self._run()

        self.assertEqual(completed.returncode, 2)
        self.assertIn("do not match", completed.stderr)
        self.assertFalse(self.run_dir.exists())

    def test_broken_symlink_output_destination_is_not_overwritten(self) -> None:
        self.run_dir.symlink_to(self.root / "missing-target", target_is_directory=True)

        completed = self._run()

        self.assertEqual(completed.returncode, 2)
        self.assertIn("already exists", completed.stderr)
        self.assertTrue(self.run_dir.is_symlink())


if __name__ == "__main__":
    unittest.main()
