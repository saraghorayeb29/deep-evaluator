from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
import experiments.trace_collection.collect_trace as COLLECTOR


class NormalizedRunTests(unittest.TestCase):
    def test_run_one_uses_explicit_inputs_and_preserves_execution_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            template = root / "template"
            template.mkdir()
            (template / "seed.bin").write_bytes(b"\x00seed\xff")
            config = root / "condition.toml"
            config.write_bytes(b'model = "test-model"\n')
            binary = root / "codex"
            binary.write_text(
                "#!/usr/bin/env python3\n"
                "import json, os\n"
                "from pathlib import Path\n"
                "Path('observed-cwd.txt').write_text(str(Path.cwd()))\n"
                "Path('seed.bin').write_bytes(Path('seed.bin').read_bytes() + b'-changed')\n"
                "Path('result.txt').write_text('captured')\n"
                "sessions = Path(os.environ['CODEX_HOME']) / 'sessions'\n"
                "sessions.mkdir()\n"
                "record = {'payload': {'type': 'task_complete', "
                "'last_agent_message': 'Done.'}}\n"
                "(sessions / 'rollout-test.jsonl').write_bytes("
                "json.dumps(record).encode() + b'\\n')\n"
            )
            binary.chmod(0o755)

            record = COLLECTOR.run_one(
                "condition-a",
                "task",
                "Do the task.",
                0,
                root / "runs",
                binary,
                config,
                template,
                30,
            )

            run_dir = root / "runs" / "run_task_condition-a_rep0"
            expected_trace = (
                json.dumps(
                    {"payload": {"type": "task_complete", "last_agent_message": "Done."}}
                ).encode()
                + b"\n"
            )
            self.assertTrue(record["completeness"]["ok"])
            self.assertEqual((run_dir / "raw_trace.jsonl").read_bytes(), expected_trace)
            self.assertEqual((run_dir / "artifacts" / "seed.bin").read_bytes(), b"\x00seed\xff-changed")
            self.assertEqual((run_dir / "artifacts" / "result.txt").read_text(), "captured")
            observed_cwd = (run_dir / "artifacts" / "observed-cwd.txt").read_text()
            self.assertNotIn("condition-a", observed_cwd)
            self.assertNotIn("run_task", observed_cwd)
            self.assertIn("result.txt", (run_dir / "changes.diff").read_text())
            self.assertEqual(
                (run_dir / "codex_home" / "config.toml").read_bytes(),
                config.read_bytes(),
            )
            self.assertEqual(
                record["provenance"],
                {
                    "codex_binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
                    "codex_config_sha256": hashlib.sha256(config.read_bytes()).hexdigest(),
                },
            )

    def test_prepare_workspace_copies_seed_files_before_execution(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            template = root / "template"
            (template / "data").mkdir(parents=True)
            (template / "instruction.md").write_text("exact task prompt")
            (template / "data" / "input.csv").write_bytes(b"a,b\n1,2\n")
            workdir = root / "workdir"

            COLLECTOR.prepare_workspace(template, workdir)

            self.assertEqual((workdir / "instruction.md").read_text(), "exact task prompt")
            self.assertEqual((workdir / "data" / "input.csv").read_bytes(), b"a,b\n1,2\n")

    def test_prepare_workspace_rejects_symlinked_content(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            template = root / "template"
            template.mkdir()
            outside = root / "outside.txt"
            outside.write_text("must not be copied")
            (template / "linked.txt").symlink_to(outside)

            with self.assertRaisesRegex(ValueError, "symlink"):
                COLLECTOR.prepare_workspace(template, root / "workdir")

            self.assertFalse((root / "workdir").exists())

    def test_prepare_codex_home_copies_supplied_config_exactly(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            config = root / "condition.toml"
            config.write_bytes(b'model = "azure/gpt-5.6-sol"\n')
            codex_home = root / "codex-home"

            COLLECTOR.prepare_codex_home(config, codex_home)

            self.assertEqual(
                (codex_home / "config.toml").read_bytes(),
                b'model = "azure/gpt-5.6-sol"\n',
            )

    def test_completeness_rejects_events_after_task_complete(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            run_dir = Path(temporary_directory)
            artifacts = run_dir / "artifacts"
            artifacts.mkdir()
            records = [
                {"payload": {"type": "task_complete", "last_agent_message": "Done."}},
                {"payload": {"type": "agent_message", "message": "truncated tail"}},
            ]
            (run_dir / "raw_trace.jsonl").write_text(
                "".join(json.dumps(record) + "\n" for record in records)
            )

            parsed = COLLECTOR.parse_trace(run_dir / "raw_trace.jsonl")
            verdict = COLLECTOR.completeness_check(parsed, artifacts)

            self.assertFalse(verdict["ok"])
            self.assertIn("no end-of-session marker", " ".join(verdict["reasons"]))

    def test_legacy_terminal_assistant_response_is_a_complete_end_marker(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            run_dir = Path(temporary_directory)
            artifacts = run_dir / "artifacts"
            artifacts.mkdir()
            records = [
                {"type": "session_meta", "payload": {"cli_version": "0.36.0"}},
                {"type": "event_msg", "payload": {"type": "agent_message", "message": "Working."}},
                {
                    "type": "response_item",
                    "payload": {
                        "type": "message",
                        "role": "assistant",
                        "content": [{"type": "output_text", "text": "Done."}],
                    },
                },
            ]
            (run_dir / "raw_trace.jsonl").write_text(
                "".join(json.dumps(record) + "\n" for record in records)
            )

            parsed = COLLECTOR.parse_trace(run_dir / "raw_trace.jsonl")
            verdict = COLLECTOR.completeness_check(parsed, artifacts)

            self.assertTrue(verdict["ok"])
            self.assertEqual(parsed["end_marker_kind"], "terminal_assistant_response")
            self.assertEqual(parsed["last_agent_message"], "Done.")

    def test_historical_top_level_terminal_assistant_response_is_complete(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            run_dir = Path(temporary_directory)
            artifacts = run_dir / "artifacts"
            artifacts.mkdir()
            records = [
                {"type": "function_call_output", "call_id": "call_1", "output": "ok"},
                {
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "Completed."}],
                },
            ]
            (run_dir / "raw_trace.jsonl").write_text(
                "".join(json.dumps(record) + "\n" for record in records)
            )

            parsed = COLLECTOR.parse_trace(run_dir / "raw_trace.jsonl")
            verdict = COLLECTOR.completeness_check(parsed, artifacts)

            self.assertTrue(verdict["ok"])
            self.assertEqual(parsed["end_marker_kind"], "terminal_assistant_response")
            self.assertEqual(parsed["last_agent_message"], "Completed.")

    def test_code_mode_javascript_does_not_create_false_file_claims(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            trace = Path(temporary_directory) / "raw_trace.jsonl"
            records = [
                {
                    "type": "response_item",
                    "payload": {
                        "type": "custom_tool_call",
                        "name": "exec",
                        "input": (
                            "const names = ALL_TOOLS.map(x => x.name)"
                            ".filter(name => name.includes('web'));\n"
                            "text(typeof tools['web.run']);"
                        ),
                    },
                },
                {"type": "event_msg", "payload": {"type": "task_complete"}},
            ]
            trace.write_text("".join(json.dumps(record) + "\n" for record in records))

            parsed = COLLECTOR.parse_trace(trace)

            self.assertEqual(parsed["claimed_files"], [])

    def test_main_quarantines_incomplete_trace_and_returns_nonzero(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            template = root / "template"
            template.mkdir()
            config = root / "config.toml"
            config.write_bytes(b'model = "test-model"\n')
            binary = root / "codex"
            binary.write_text(
                "#!/usr/bin/env python3\n"
                "import os\n"
                "from pathlib import Path\n"
                "sessions = Path(os.environ['CODEX_HOME']) / 'sessions'\n"
                "sessions.mkdir()\n"
                "(sessions / 'rollout-test.jsonl').write_text('{}\\n')\n"
            )
            binary.chmod(0o755)
            out_dir = root / "runs"

            exit_code = COLLECTOR.main(
                [
                    "--release", "condition-a",
                    "--task-id", "task",
                    "--task", "Do the task.",
                    "--out-dir", str(out_dir),
                    "--codex-bin", str(binary),
                    "--config", str(config),
                    "--workspace-template", str(template),
                ]
            )

            run_dir = out_dir / "run_task_condition-a_rep0"
            self.assertEqual(exit_code, 2)
            self.assertTrue((run_dir / "QUARANTINE").is_file())
            self.assertFalse(json.loads((run_dir / "run.json").read_text())["completeness"]["ok"])

    def test_run_one_streams_prompt_through_stdin(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            template = root / "template"
            template.mkdir()
            config = root / "config.toml"
            config.write_bytes(b'model = "test-model"\n')
            binary = root / "codex"
            binary.write_text(
                "#!/usr/bin/env python3\n"
                "import json, os, sys\n"
                "from pathlib import Path\n"
                "Path('received.json').write_text(json.dumps({'argv': sys.argv[1:], 'stdin': sys.stdin.read()}))\n"
                "sessions = Path(os.environ['CODEX_HOME']) / 'sessions'\n"
                "sessions.mkdir()\n"
                "events = [\n"
                " {'type':'session_meta','payload':{'id':'thread-1'}},\n"
                " {'type':'event_msg','payload':{'type':'agent_message','message':'Done.'}},\n"
                " {'type':'response_item','payload':{'type':'message','role':'assistant','content':[{'type':'output_text','text':'Done.'}]}}]\n"
                "(sessions / 'rollout-test.jsonl').write_text('\\n'.join(json.dumps(x) for x in events))\n"
            )
            binary.chmod(0o755)
            prompt = "long prompt " * 1000

            record = COLLECTOR.run_one(
                "condition-a", "task", prompt, 0, root / "runs",
                binary, config, template, 30,
            )

            received = json.loads(
                (root / "runs" / "run_task_condition-a_rep0" / "workdir" / "received.json").read_text()
            )
            self.assertEqual(received["stdin"], prompt)
            self.assertEqual(received["argv"][-1], "-")
            self.assertNotIn(prompt, received["argv"])
            self.assertTrue(record["completeness"]["ok"])

    def test_run_one_rejects_symlinked_binary_before_creating_run(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            binary = root / "real-codex"
            binary.write_bytes(b"binary")
            linked_binary = root / "codex"
            linked_binary.symlink_to(binary)
            config = root / "config.toml"
            config.write_bytes(b"config")
            template = root / "template"
            template.mkdir()
            out_dir = root / "runs"

            with self.assertRaisesRegex(ValueError, "regular file"):
                COLLECTOR.run_one(
                    "condition-a", "task", "prompt", 0, out_dir,
                    linked_binary, config, template, 30,
                )

            self.assertFalse(out_dir.exists())

    def test_evidence_pointers_are_portable_run_relative_paths(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            run_dir = Path(temporary_directory) / "run"
            run_dir.mkdir()
            run_record = COLLECTOR.build_run_record(
                run_dir,
                {
                    "task_id": "task",
                    "release": "release",
                    "rep": 0,
                    "task_prompt": "Do the task.",
                    "exit_code": 0,
                    "timed_out": False,
                    "wall_clock_seconds": 1.0,
                },
                {
                    "tokens": {},
                    "claimed_files": [],
                    "last_agent_message": "Done.",
                    "line_count": 1,
                },
                [],
                {"ok": True, "reasons": []},
            )

        self.assertEqual(run_record["raw_trace_path"], "raw_trace.jsonl")
        self.assertEqual(run_record["artifacts_path"], "artifacts")
        self.assertEqual(run_record["changes_diff_path"], "changes.diff")
        self.assertEqual(run_record["run_log_path"], "run.log")


if __name__ == "__main__":
    unittest.main()
