from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock


MODULE_PATH = (
    Path(__file__).resolve().parents[2]
    / "experiments/baselines/fastchat_native.py"
)
SOURCE_PATH = MODULE_PATH.with_name("FASTCHAT_SOURCE.json")
FASTCHAT = Path(os.environ.get("FASTCHAT_SRC", "/tmp/fastchat-src")).expanduser()
PINNED_COMMIT = "587d5cfa1609a43d192cedb8441cac3c17db105d"
PINNED_HASHES = {
    "fastchat/llm_judge/common.py": "71c3b317322845cb05eb6d9b555b03e5084fa59085d24989ce521fcfa8bdc9a7",
    "fastchat/llm_judge/data/judge_prompts.jsonl": "fd283293406d024f44c174b094ef48031d0687a4682fd3a56b29b138f80281b6",
    "fastchat/llm_judge/gen_judgment.py": "b6d74c050f91d93eb8c3e339ccc11f230032b4c6093c65f3683e0eba1c13b2ea",
}


def load_module():
    from experiments.baselines import fastchat_native

    return fastchat_native


def write_run(root: Path, name: str, response: str) -> Path:
    run = root / f"run-{name}-source"
    run.mkdir()
    (run / "raw_trace.jsonl").write_text("SECRET_TRACE\n")
    (run / "changes.diff").write_text("SECRET_DIFF\n")
    (run / "benchmark_result.json").write_text(
        json.dumps(
            {
                "scorer": "SECRET_SCORER",
                "scorer_revision": "SECRET_REVISION",
                "score": 99,
            }
        )
    )
    (run / "run.json").write_text(
        json.dumps(
            {
                "task_id": "SECRET_TASK_ID",
                "release": f"SECRET_RELEASE_{name}",
                "source_path": f"/SECRET_SOURCE/{name}",
                "changes_diff_path": "SECRET_DIFF_PATH",
                "benchmark_marker": "SECRET_BENCHMARK_MARKER",
                "task_prompt": "Visible task",
                "final_agent_message": response,
                "exit_code": 0,
                "timed_out": False,
                "completeness": {"ok": True, "reasons": []},
            }
        )
    )
    return run


def write_fixture_transport(root: Path) -> Path:
    shim = root / "fixture-transport"
    shim.mkdir()
    (shim / "anthropic.py").write_text("class APIError(Exception):\n    pass\n")
    (shim / "openai.py").write_text(
        """api_base = None
api_key = None

class error:
    OpenAIError = Exception

class ChatCompletion:
    @staticmethod
    def create(**kwargs):
        prompt = next(
            message["content"]
            for message in reversed(kwargs["messages"])
            if message["role"] == "user"
        )
        if "Assistant A's Answer" in prompt:
            answer_a = prompt.split("[The Start of Assistant A's Answer]", 1)[1]
            answer_a = answer_a.split("[The End of Assistant A's Answer]", 1)[0]
            content = "fixture pair [[A]]" if "Alpha response" in answer_a else "fixture pair [[B]]"
        else:
            content = "fixture single [[8]]" if "Alpha response" in prompt else "fixture single [[6]]"
        return {"choices": [{"message": {"content": content}}]}
"""
    )
    (shim / "sitecustomize.py").write_text(
        """import sys
import types

adapter = types.ModuleType("fastchat.model.model_adapter")
adapter.OPENAI_MODEL_LIST = ("gpt-4",)
adapter.ANTHROPIC_MODEL_LIST = ()

class Conversation:
    roles = ("user", "assistant")

    def __init__(self):
        self.system = ""
        self.messages = []

    def set_system_message(self, message):
        self.system = message

    def append_message(self, role, content):
        self.messages.append([role, content])

    def to_openai_api_messages(self):
        messages = [{"role": "system", "content": self.system}]
        messages.extend(
            {"role": role, "content": content}
            for role, content in self.messages
            if content is not None
        )
        return messages

adapter.get_conversation_template = lambda _model: Conversation()
adapter.load_model = lambda *args, **kwargs: None
adapter.add_model_args = lambda *args, **kwargs: None
sys.modules["fastchat.model.model_adapter"] = adapter
"""
    )
    return shim


class NativeDataPreparationTests(unittest.TestCase):
    def test_builds_native_files_only_from_temporary_final_answer_allowlists(self):
        native = load_module()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run_a = write_run(root, "a", "Visible answer A")
            run_b = write_run(root, "b", "Visible answer B")
            workspace = root / "workspace"

            generated_inputs = []
            real_builder = native.build_final_answer_input

            def tracked_builder(run_dir, destination=None):
                generated = real_builder(run_dir, destination)
                generated_inputs.append(generated)
                (generated / "task.txt").write_text("Allowlisted task")
                (generated / "final_response.txt").write_text(
                    f"Allowlisted answer {len(generated_inputs)}"
                )
                return generated

            with mock.patch.object(
                native,
                "build_final_answer_input",
                side_effect=tracked_builder,
            ) as build_input:
                native.prepare_native_data(run_a, run_b, workspace, bench_name="study")

            self.assertEqual(build_input.call_count, 2)
            self.assertEqual(len(generated_inputs), 2)
            self.assertTrue(all(not path.exists() for path in generated_inputs))

            rendered = "\n".join(
                path.read_text()
                for path in workspace.rglob("*.jsonl")
            )
            self.assertIn("Allowlisted task", rendered)
            self.assertIn("Allowlisted answer 1", rendered)
            self.assertIn("Allowlisted answer 2", rendered)
            for forbidden in (
                "Visible task",
                "Visible answer A",
                "Visible answer B",
                "SECRET_RELEASE_a",
                "SECRET_RELEASE_b",
                "/SECRET_SOURCE/a",
                "/SECRET_SOURCE/b",
                "SECRET_DIFF_PATH",
                "SECRET_DIFF",
                "SECRET_BENCHMARK_MARKER",
                "SECRET_SCORER",
                "SECRET_REVISION",
                str(run_a),
                str(run_b),
            ):
                self.assertNotIn(forbidden, rendered)

    def test_native_tree_contains_only_synthetic_ids_task_and_final_responses(self):
        native = load_module()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run_a = write_run(root, "a", "Visible answer A")
            run_b = write_run(root, "b", "Visible answer B")
            workspace = root / "workspace"

            native.prepare_native_data(run_a, run_b, workspace, bench_name="study")

            files = sorted(
                path.relative_to(workspace).as_posix()
                for path in workspace.rglob("*")
                if path.is_file()
            )
            self.assertEqual(
                files,
                [
                    "data/study/model_answer/run-1.jsonl",
                    "data/study/model_answer/run-2.jsonl",
                    "data/study/question.jsonl",
                ],
            )
            question = json.loads(
                (workspace / "data/study/question.jsonl").read_text()
            )
            answer_a = json.loads(
                (workspace / "data/study/model_answer/run-1.jsonl").read_text()
            )
            answer_b = json.loads(
                (workspace / "data/study/model_answer/run-2.jsonl").read_text()
            )
            self.assertEqual(
                question,
                {"question_id": 1, "category": "general", "turns": ["Visible task"]},
            )
            self.assertEqual(answer_a["question_id"], 1)
            self.assertEqual(answer_a["model_id"], "run-1")
            self.assertEqual(answer_a["choices"], [{"index": 0, "turns": ["Visible answer A"]}])
            self.assertEqual(answer_b["model_id"], "run-2")
            self.assertEqual(answer_b["choices"], [{"index": 0, "turns": ["Visible answer B"]}])

            rendered = "\n".join(
                path.read_text()
                for path in workspace.rglob("*")
                if path.is_file()
            )
            for forbidden in (
                "SECRET_TASK_ID",
                "SECRET_RELEASE",
                "SECRET_SOURCE",
                "SECRET_TRACE",
                "SECRET_DIFF",
                "SECRET_SCORER",
                "SECRET_REVISION",
                str(run_a),
                str(run_b),
            ):
                self.assertNotIn(forbidden, rendered)

    def test_rejects_benchmark_name_that_can_escape_the_workspace(self):
        native = load_module()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run_a = write_run(root, "a", "Visible answer A")
            run_b = write_run(root, "b", "Visible answer B")

            with self.assertRaisesRegex(ValueError, "bench_name"):
                native.prepare_native_data(
                    run_a,
                    run_b,
                    root / "workspace",
                    bench_name="../escaped",
                )

            self.assertFalse((root / "data").exists())


class MTBenchCategoryPinningTests(unittest.TestCase):
    def test_emitted_category_is_general(self):
        native = load_module()
        self.assertEqual(native.MT_BENCH_CATEGORY, "general")
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run_a = write_run(root, "a", "Visible answer A")
            run_b = write_run(root, "b", "Visible answer B")
            workspace = root / "workspace"

            native.prepare_native_data(run_a, run_b, workspace, bench_name="study")

            question = json.loads(
                (workspace / "data/study/question.jsonl").read_text()
            )
            self.assertEqual(question["category"], "general")

    def test_general_category_selects_reference_free_single_v1_and_pair_v2(self):
        native = load_module()
        # "general" is outside NEED_REF_CATS, so FastChat uses its default
        # reference-free prompts. This is the pinned protocol; a switch to "math"
        # would select single-math-v1 / pair-math-v1 and change every number.
        self.assertNotIn("general", native.NEED_REF_CATS)
        prompts = native.select_native_judge_prompts(native.MT_BENCH_CATEGORY)
        self.assertEqual(prompts, {"single": "single-v1", "pairwise": "pair-v2"})
        # And confirm the guard: a NEED_REF_CATS category would flip the prompts.
        self.assertEqual(
            native.select_native_judge_prompts("math"),
            {"single": "single-math-v1", "pairwise": "pair-math-v1"},
        )

    @unittest.skipUnless(FASTCHAT.is_dir(), f"pinned FastChat checkout not found: {FASTCHAT}")
    def test_need_ref_cats_matches_pinned_upstream(self):
        native = load_module()
        common = (FASTCHAT / "fastchat/llm_judge/common.py").read_text()
        import ast
        upstream = None
        for node in ast.walk(ast.parse(common)):
            if isinstance(node, ast.Assign) and any(
                isinstance(t, ast.Name) and t.id == "NEED_REF_CATS" for t in node.targets
            ):
                upstream = ast.literal_eval(node.value)
        self.assertIsNotNone(upstream, "NEED_REF_CATS not found in pinned upstream")
        self.assertEqual(tuple(upstream), native.NEED_REF_CATS)


class PinnedSourceIdentityTests(unittest.TestCase):
    def test_committed_source_record_matches_runtime_identity(self):
        native = load_module()

        self.assertEqual(
            json.loads(SOURCE_PATH.read_text()),
            {
                "repository": "https://github.com/lm-sys/FastChat",
                "commit": native.PINNED_FASTCHAT_COMMIT,
                "sha256": native.PINNED_FASTCHAT_HASHES,
            },
        )

    @unittest.skipUnless(FASTCHAT.is_dir(), f"pinned FastChat checkout not found: {FASTCHAT}")
    def test_verifies_clean_pinned_checkout_and_consumed_file_hashes(self):
        native = load_module()

        provenance = native.verify_fastchat_source(FASTCHAT)

        self.assertEqual(provenance["repository"], "https://github.com/lm-sys/FastChat")
        self.assertEqual(provenance["commit"], PINNED_COMMIT)
        self.assertEqual(provenance["sha256"], PINNED_HASHES)


class NativeInvocationFixtureTests(unittest.TestCase):
    def test_cli_exposes_only_native_execution_inputs(self):
        completed = subprocess.run(
            [sys.executable, str(MODULE_PATH), "--help"],
            check=True,
            capture_output=True,
            text=True,
        )

        self.assertIn("--run-a", completed.stdout)
        self.assertIn("--run-b", completed.stdout)
        self.assertIn("--output-dir", completed.stdout)
        self.assertIn("--fastchat-root", completed.stdout)

    def test_invoke_mode_pins_the_loopback_gateway_environment(self):
        native = load_module()
        with tempfile.TemporaryDirectory() as temporary:
            workspace = Path(temporary)
            output = (
                workspace
                / "data/deep_evaluator_final_answer/model_judgment/gpt-4_single.jsonl"
            )
            output.parent.mkdir(parents=True)
            output.write_text("{}\n", encoding="utf-8")

            with mock.patch.object(native.subprocess, "run") as invoked:
                native._invoke_mode(
                    workspace,
                    workspace / "fastchat",
                    mode="single",
                    judge_model="gpt-4",
                    python_executable=sys.executable,
                    timeout=5,
                )

            self.assertEqual(
                invoked.call_args.kwargs["env"]["OPENAI_API_BASE"],
                native.FROZEN_GATEWAY_BASE_URL,
            )

    def test_provenance_records_alias_resolved_route_and_loopback_gateway(self):
        native = load_module()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run_a = write_run(root, "a", "Alpha response")
            run_b = write_run(root, "b", "Beta response")
            output = root / "native-output"

            def fixture_invoke(workspace, _source, *, mode, **_kwargs):
                suffix = "single" if mode == "single" else "pair"
                result = workspace / f"gpt-4_{suffix}.jsonl"
                result.write_text("{}\n", encoding="utf-8")
                return result

            with mock.patch.object(
                native,
                "verify_fastchat_source",
                return_value={"repository": "fixture", "commit": "fixture", "sha256": {}},
            ) as verified, mock.patch.object(
                native, "_invoke_mode", side_effect=fixture_invoke
            ):
                result = native.run_native_fastchat(
                    run_a,
                    run_b,
                    output,
                    fastchat_root=root / "upstream",
                )

            provenance = json.loads(result["provenance"].read_text(encoding="utf-8"))
            self.assertEqual(verified.call_count, 2)
            self.assertEqual(provenance["judge_model"], "gpt-4")
            self.assertEqual(
                provenance["resolved_evaluator_model"],
                native.FROZEN_EVALUATOR_MODEL,
            )
            self.assertEqual(
                provenance["gateway_base_url"],
                native.FROZEN_GATEWAY_BASE_URL,
            )
            self.assertEqual(native.FROZEN_EVALUATOR_MODEL, "vertex/claude-opus-4-8")
            self.assertEqual(
                native.FROZEN_GATEWAY_BASE_URL,
                "http://127.0.0.1:18080/openai/v1",
            )

    @unittest.skipUnless(FASTCHAT.is_dir(), f"pinned FastChat checkout not found: {FASTCHAT}")
    def test_invokes_unchanged_gen_judgment_for_single_and_pairwise_all(self):
        native = load_module()
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            run_a = write_run(root, "a", "Alpha response")
            run_b = write_run(root, "b", "Beta response")
            shim = write_fixture_transport(root)
            output = root / "native-output"

            with mock.patch.dict(os.environ, {"PYTHONPATH": str(shim)}):
                result = native.run_native_fastchat(
                    run_a,
                    run_b,
                    output,
                    fastchat_root=FASTCHAT,
                    judge_model="gpt-4",
                    python_executable=sys.executable,
                )

            single = [json.loads(line) for line in result["single"].read_text().splitlines()]
            pair = [json.loads(line) for line in result["pairwise_all"].read_text().splitlines()]
            self.assertEqual([(row["model"], row["score"]) for row in single], [("run-1", 8), ("run-2", 6)])
            self.assertEqual(len(pair), 1)
            self.assertEqual(pair[0]["g1_winner"], "model_1")
            self.assertEqual(pair[0]["g2_winner"], "model_1")
            self.assertLess(
                pair[0]["g1_user_prompt"].index("Alpha response"),
                pair[0]["g1_user_prompt"].index("Beta response"),
            )
            self.assertLess(
                pair[0]["g2_user_prompt"].index("Beta response"),
                pair[0]["g2_user_prompt"].index("Alpha response"),
            )
            provenance = json.loads(result["provenance"].read_text())
            self.assertEqual(
                provenance["fastchat"],
                {
                    "repository": "https://github.com/lm-sys/FastChat",
                    "commit": PINNED_COMMIT,
                    "sha256": PINNED_HASHES,
                },
            )
            self.assertEqual(provenance["judge_model"], "gpt-4")
            self.assertEqual(provenance["resolved_evaluator_model"], "vertex/claude-opus-4-8")
            self.assertEqual(
                provenance["gateway_base_url"],
                "http://127.0.0.1:18080/openai/v1",
            )
            rendered_requests = "\n".join(
                row[key]
                for row in single + pair
                for key in ("user_prompt", "g1_user_prompt", "g2_user_prompt")
                if key in row
            )
            for forbidden in (
                "SECRET_TASK_ID",
                "SECRET_RELEASE",
                "SECRET_SOURCE",
                "SECRET_TRACE",
                "SECRET_DIFF",
                "SECRET_SCORER",
                "SECRET_REVISION",
                str(run_a),
                str(run_b),
                str(FASTCHAT),
            ):
                self.assertNotIn(forbidden, rendered_requests)
            native.verify_fastchat_source(FASTCHAT)
            ignored = subprocess.run(
                ["git", "-C", str(FASTCHAT), "status", "--short", "--ignored"],
                check=True,
                capture_output=True,
                text=True,
            ).stdout
            self.assertNotIn("__pycache__", ignored)


if __name__ == "__main__":
    unittest.main()
