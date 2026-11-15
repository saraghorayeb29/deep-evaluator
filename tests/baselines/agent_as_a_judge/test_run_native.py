from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import experiments.baselines.agent_as_a_judge.run_native as NATIVE
import experiments.baselines.agent_as_a_judge.evaluate as EVALUATOR

UPSTREAM = Path(os.environ.get("AAAJ_UPSTREAM_ROOT", "/tmp/aaaj-src")).expanduser()


class NativeAgentAsAJudgeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary_directory.name)

    def tearDown(self) -> None:
        self.temporary_directory.cleanup()

    def make_judge_input(self, name: str = "judge-input") -> Path:
        source = self.root / name
        (source / "artifacts" / "nested").mkdir(parents=True)
        (source / "task.txt").write_bytes(b"Build it exactly.\n")
        (source / "requirements.json").write_text(json.dumps([
            {"id": "base", "description": "Create the binary.", "prerequisites": []},
            {"id": "child", "description": "Use the binary.", "prerequisites": ["base"]},
        ]))
        events = [
            {"ordinal": 0, "type": "message", "payload": {"role": "user", "text": "build"}},
            {"ordinal": 1, "type": "tool", "payload": {"result": "done"}},
        ]
        (source / "raw_trace.jsonl").write_text("".join(json.dumps(event) + "\n" for event in events))
        (source / "artifacts" / "nested" / "result.bin").write_bytes(b"\x00\xffresult")
        return source

    def make_common_run(self) -> Path:
        run = self.root / "run"
        judge_input = self.make_judge_input("run-evidence")
        run.mkdir()
        for filename in ("raw_trace.jsonl", "requirements.json"):
            (run / filename).write_bytes((judge_input / filename).read_bytes())
        os.replace(judge_input / "artifacts", run / "artifacts")
        (run / "changes.diff").write_text("SECRET_DIFF")
        (run / "benchmark_result.json").write_text(json.dumps({
            "scorer": "native", "scorer_revision": "secret", "score": 1,
        }))
        (run / "run.json").write_text(json.dumps({
            "task_id": "task-1",
            "release": "release-A",
            "task_prompt": "Build it exactly.\n",
            "final_agent_message": "Finished.\n",
            "raw_trace_path": "raw_trace.jsonl",
            "artifacts_path": "artifacts",
            "changes_diff_path": "changes.diff",
            "exit_code": 0,
            "timed_out": False,
            "completeness": {"ok": True, "reasons": []},
        }))
        return run

    @staticmethod
    def write_fixture_runner(upstream: Path) -> None:
        # Emit a deterministic MIX of satisfied labels keyed by requirement id so
        # the dependency-aware roll-up in evaluate.py is exercised against a
        # non-trivial case: the prerequisite `base` is UNSATISFIED while its
        # dependent `child` is independently satisfied. A correct roll-up must
        # therefore report `child` as NOT dependency-aware satisfied.
        script = upstream / "scripts" / "run_aaaj.py"
        script.parent.mkdir(parents=True)
        script.write_text(
            "import json, os, pathlib, sys\n"
            "instance = pathlib.Path('benchmark/devai/instances/instance.json')\n"
            "data = json.loads(instance.read_text())\n"
            "SATISFIED = {'base': False, 'child': True}\n"
            "for requirement in data['requirements']:\n"
            "    satisfied = SATISFIED[requirement['requirement_id']]\n"
            "    ratio = 1.0 if satisfied else 0.0\n"
            "    requirement.update({'satisfied': satisfied, 'confidence': 1.0, "
            "'satisfied_ratio': ratio, 'majority_vote': 1, 'critical_threshold': 0.5})\n"
            "data['judge_stats'] = []\n"
            "for i, requirement in enumerate(data['requirements']):\n"
            "    satisfied = requirement['satisfied']\n"
            "    ratio = 1.0 if satisfied else 0.0\n"
            "    stats = {'satisfied': satisfied, 'reason': ['native'], 'confidence': 1.0, "
            "'satisfied_ratio': ratio, 'majority_vote': 1, 'critical_threshold': 0.5}\n"
            "    data['judge_stats'].append({'requirement_index': i, 'criteria': requirement['criteria'], "
            "'satisfied': satisfied, 'llm_stats': stats, 'total_time': 0.0})\n"
            "data['fixture'] = {'argv': sys.argv[1:], 'cwd': str(pathlib.Path.cwd()), "
            "'model': os.environ['DEFAULT_LLM'], 'base': os.environ['OPENAI_API_BASE']}\n"
            "out = pathlib.Path('benchmark/judgment/candidate/agent_as_a_judge/gray_box/instance.json')\n"
            "out.write_text(json.dumps(data))\n"
        )

    @unittest.skipUnless(UPSTREAM.is_dir(), f"pinned Agent-as-a-Judge checkout not found: {UPSTREAM}")
    def test_verifies_clean_pinned_checkout_and_prompt_hashes(self) -> None:
        verified = NATIVE.verify_upstream_source(UPSTREAM)
        self.assertEqual(verified["git_commit"], NATIVE.SOURCE_COMMIT)
        self.assertTrue(verified["git_clean"])
        self.assertEqual(
            verified["files"]["scripts/run_aaaj.py"],
            "f558a7aee23d8b6c6f60a8ba8c499f2be6d0e5d17f07c841b0cd368ce89dd735",
        )
        self.assertEqual(
            verified["files"]["agent_as_a_judge/module/prompt/prompt_judge.py"],
            "7a7a94fcae0981a5d7cc3f93a974746f036427187907d9caba3e5b17d95ebaaa",
        )

    def test_stages_lossless_released_devai_tree_with_stable_paths(self) -> None:
        source = self.make_judge_input()
        staged = NATIVE.stage_judge_input(source, self.root / "execution")
        self.assertEqual(staged.root, (self.root / "execution").resolve())
        self.assertEqual(staged.benchmark_dir.relative_to(staged.root).as_posix(), "benchmark")
        self.assertEqual(
            staged.workspace.relative_to(staged.root).as_posix(),
            "benchmark/workspaces/candidate/instance",
        )
        self.assertEqual(
            staged.trajectory_file.relative_to(staged.root).as_posix(),
            "benchmark/trajectories/candidate/instance.json",
        )
        self.assertEqual((staged.workspace / "nested" / "result.bin").read_bytes(), b"\x00\xffresult")
        instance = json.loads(staged.instance_file.read_text())
        self.assertEqual(instance["query"], "Build it exactly.\n")
        self.assertEqual(instance["requirements"][1]["prerequisites"], ["base"])
        trajectory = json.loads(staged.trajectory_file.read_text())
        source_events = [json.loads(step["source_event_json"]) for step in trajectory]
        expected_events = [json.loads(line) for line in (source / "raw_trace.jsonl").read_text().splitlines()]
        self.assertEqual(source_events, expected_events)

    def test_maps_source_events_to_distinct_semantic_channels_without_truncating(self) -> None:
        long_thought = "reasoning-" + "x" * 1000
        long_observation = "observation-" + "y" * 2000
        long_argument = "argument-" + "z" * 1000
        events = [
            {
                "type": "response_item",
                "payload": {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "Run the analysis."}],
                },
            },
            {
                "type": "response_item",
                "payload": {
                    "type": "message",
                    "role": "assistant",
                    "model": "model-alpha",
                    "content": [{"type": "output_text", "text": long_thought}],
                },
            },
            {
                "type": "response_item",
                "payload": {
                    "type": "custom_tool_call",
                    "name": "shell",
                    "input": {"command": long_argument},
                    "agent_name": "worker-one",
                },
            },
            {
                "type": "response_item",
                "payload": {
                    "type": "custom_tool_call_output",
                    "output": [{"type": "input_text", "text": long_observation}],
                    "model_name": "model-beta",
                },
            },
            {
                "type": "tool",
                "payload": {
                    "name": "inspect",
                    "arguments": {"path": "artifact.txt"},
                    "result": "artifact contents",
                },
            },
        ]
        raw_trace = self.root / "semantic-trace.jsonl"
        raw_trace.write_text(
            "".join(json.dumps(event, ensure_ascii=False) + "\n" for event in events),
            encoding="utf-8",
        )

        trajectory = NATIVE.convert_raw_trace(raw_trace)

        self.assertEqual(trajectory[0]["user_message"], "Run the analysis.")
        self.assertEqual(trajectory[1]["agent"]["thought"], long_thought)
        self.assertIsNone(trajectory[1]["agent"]["action"])
        self.assertEqual(
            trajectory[2]["agent"]["action"],
            f'shell({{"command":"{long_argument}"}})',
        )
        self.assertEqual(trajectory[3]["environment"], long_observation)
        self.assertEqual(trajectory[1]["agent"]["agent_name"], "model-alpha")
        self.assertEqual(trajectory[2]["agent"]["agent_name"], "worker-one")
        self.assertEqual(trajectory[3]["agent"]["agent_name"], "model-beta")
        self.assertEqual(trajectory[4]["agent"]["action"], 'inspect({"path":"artifact.txt"})')
        self.assertEqual(trajectory[4]["environment"], "artifact contents")
        self.assertNotEqual(trajectory[4]["agent"]["action"], trajectory[4]["environment"])
        self.assertEqual([json.loads(step["source_event_json"]) for step in trajectory], events)

    def test_unwraps_native_log_lines_and_records_pinned_upstream_budgets(self) -> None:
        native_events = [
            {
                "type": "assistant",
                "message": {
                    "model": "claude-agent",
                    "content": [
                        {"type": "text", "text": "I should inspect the report."},
                        {"type": "tool_use", "name": "read", "input": {"path": "report.md"}},
                    ],
                },
            },
            {
                "type": "user",
                "message": {
                    "content": [
                        {"type": "tool_result", "content": "complete report contents"},
                    ],
                },
            },
        ]
        wrappers = [
            {"sequence": index, "harness": "claude", "raw": json.dumps(event) + "\n"}
            for index, event in enumerate(native_events, 1)
        ]
        raw_trace = self.root / "wrapped-trace.jsonl"
        raw_trace.write_text("".join(json.dumps(event) + "\n" for event in wrappers), encoding="utf-8")

        trajectory = NATIVE.convert_raw_trace(raw_trace)

        self.assertEqual(trajectory[0]["agent"]["thought"], "I should inspect the report.")
        self.assertEqual(trajectory[0]["agent"]["action"], 'read({"path":"report.md"})')
        self.assertEqual(trajectory[0]["agent"]["agent_name"], "claude-agent")
        self.assertIsNone(trajectory[1]["user_message"])
        self.assertEqual(trajectory[1]["environment"], "complete report contents")
        self.assertEqual(trajectory[1]["agent"]["agent_name"], "claude")
        self.assertEqual(
            NATIVE.UPSTREAM_CHANNEL_TOKEN_BUDGETS,
            {"user_message": 300, "agent.action": 50, "agent.thought": 100, "environment": 100},
        )
        self.assertEqual([json.loads(step["source_event_json"]) for step in trajectory], wrappers)

    def test_native_command_has_only_frozen_author_arguments(self) -> None:
        command = NATIVE.build_native_command(UPSTREAM)
        self.assertEqual(command[0], sys.executable)
        self.assertEqual(Path(command[1]).resolve(), (UPSTREAM / "scripts/run_aaaj.py").resolve())
        self.assertEqual(command[2:], [
            "--developer_agent", "candidate",
            "--setting", "gray_box",
            "--planning", "efficient (no planning)",
            "--benchmark_dir", "benchmark",
            "--majority_vote", "1",
            "--critical_threshold", "0.5",
        ])

    def test_environment_selects_opus_48_through_loopback_bifrost(self) -> None:
        environment = NATIVE.native_environment({
            "DEFAULT_LLM": "openai/vertex/claude-opus-4-8",
            "OPENAI_API_BASE": "http://127.0.0.1:18080/v1",
            "OPENAI_API_KEY": "local-bifrost",
        })
        self.assertEqual(environment["DEFAULT_LLM"], "openai/vertex/claude-opus-4-8")
        for changed in (
            {"DEFAULT_LLM": "openai/other"},
            {"OPENAI_API_BASE": "https://remote.example/v1"},
            {"OPENAI_API_KEY": ""},
        ):
            invalid = dict(environment)
            invalid.update(changed)
            with self.subTest(changed=changed), self.assertRaises(NATIVE.ContractError):
                NATIVE.native_environment(invalid)

    def test_common_run_executes_unchanged_runner_and_returns_native_json(self) -> None:
        run = self.make_common_run()
        upstream = self.root / "upstream"
        self.write_fixture_runner(upstream)
        environment = {
            "DEFAULT_LLM": "openai/vertex/claude-opus-4-8",
            "OPENAI_API_BASE": "http://127.0.0.1:18080/v1",
            "OPENAI_API_KEY": "fixture",
        }
        with patch.object(
            NATIVE, "verify_upstream_source", return_value={"git_commit": NATIVE.SOURCE_COMMIT}
        ) as verified:
            result = NATIVE.judge_run(
                run,
                upstream_root=upstream,
                environment=environment,
                timeout=5,
                staging_parent=self.root,
            )
        # The pinned checkout is verified twice on purpose: once before the
        # subprocess runs and once after, so any mutation the author code makes
        # to the frozen source fails closed (N1 in the review — deliberate).
        self.assertEqual(verified.call_count, 2)
        # The fixture emitted a deterministic MIX (base unsatisfied, child
        # satisfied), so a trivial all-True assertion cannot pass. Assert the
        # native labels arrived intact, then feed the native judgment through the
        # downstream dependency-aware roll-up to check the non-trivial case:
        # `child` is independently satisfied but its prerequisite `base` failed,
        # so it must NOT count as dependency-aware satisfied (evaluate.py met()).
        native_satisfied = {
            item["requirement_id"]: item["satisfied"] for item in result["requirements"]
        }
        self.assertEqual(native_satisfied, {"base": False, "child": True})
        frozen = json.loads((run / "requirements.json").read_text())
        comparison = EVALUATOR.compare_upstream_judgments(frozen, result, result)
        scored = comparison["executions"][0]
        self.assertEqual(comparison["verdict"], "no_clear_difference")
        self.assertEqual(scored["independent_completion"]["met"], 1)
        self.assertEqual(scored["dependency_aware_completion"]["met"], 0)
        by_id = {req["requirement_id"]: req for req in scored["requirements"]}
        self.assertTrue(by_id["child"]["independently_satisfied"])
        self.assertFalse(by_id["child"]["dependency_aware_satisfied"])
        self.assertFalse(by_id["base"]["dependency_aware_satisfied"])
        self.assertEqual(result["fixture"]["model"], "openai/vertex/claude-opus-4-8")
        self.assertTrue(result["fixture"]["cwd"].endswith("/execution"))
        self.assertNotIn("release-A", json.dumps(result))
        self.assertNotIn("SECRET_DIFF", json.dumps(result))


if __name__ == "__main__":
    unittest.main()
