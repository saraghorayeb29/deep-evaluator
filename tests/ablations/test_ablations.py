"""Tests for the ablation arms. Gateway is mocked; no network. Two properties
matter most: the prompt substitution is exactly the recorded clauses and
nothing else, and the arm is non-agentic (no subprocess, one model call, the
frozen model, the same validator object as the full method).
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from experiments.ablations import a1_llm_judge_not_agent as a1
from experiments.evaluator import codex_full_trace_judge as full_judge
from experiments.evaluator import common, same_session_attribution as attr



# --------------------------------------------------------------------------- #
# A1
# --------------------------------------------------------------------------- #


class A1PromptTests(unittest.TestCase):
    def test_substitution_touches_exactly_the_two_recorded_clauses(self):
        frozen, arm = full_judge.build_prompt(), a1.build_a1_prompt()
        # Undo the substitutions and we must be back at the frozen prompt byte for byte.
        restored = arm
        for old, new in a1.PROMPT_SUBSTITUTIONS:
            self.assertEqual(restored.count(new), 1)
            restored = restored.replace(new, old)
        self.assertEqual(restored, frozen)

    def test_rubric_schema_and_evidence_description_unchanged(self):
        arm = a1.build_a1_prompt()
        self.assertIn(full_judge.OUTCOME_RUBRIC, arm)
        for line in ('"verdict": "1_better" | "2_better" | "no_clear_difference" | "indeterminate"', "- task.txt: the task the agent was given.", "- raw_trace.jsonl:", "- artifacts/:"):
            self.assertIn(line, arm)
        self.assertNotIn("shell commands", arm)
        self.assertNotIn("./evidence", arm)


class A1RenderTests(unittest.TestCase):
    def test_render_is_lossless_and_typed(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "evidence"
            (root / "version_1").mkdir(parents=True)
            (root / "version_2" / "artifacts").mkdir(parents=True)
            (root / "version_1" / "task.txt").write_text("do the thing\n")
            (root / "version_2" / "task.txt").write_text("do the thing\n")
            png = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32
            (root / "version_2" / "artifacts" / "out.png").write_bytes(png)
            (root / "version_2" / "artifacts" / "blob.bin").write_bytes(b"\x00\x01\x02\xff")
            parts = a1.render_evidence(root)
        texts = [p["text"] for p in parts if p["type"] == "text"]
        self.assertTrue(any("=== version_1/task.txt ===\ndo the thing\n" in t for t in texts))
        self.assertTrue(any(t.startswith("=== version_2/artifacts/blob.bin === (binary") for t in texts))
        images = [p for p in parts if p["type"] == "image_url"]
        self.assertEqual(len(images), 1)
        self.assertTrue(images[0]["image_url"]["url"].startswith("data:image/png;base64,"))
        # sorted path order, every file present exactly once
        headers = [t.split(" ===")[0][4:] for t in texts if t.startswith("=== ")]
        self.assertEqual(headers, ["version_1/task.txt", "version_2/artifacts/blob.bin", "version_2/artifacts/out.png", "version_2/task.txt"])


class A1ArmTests(unittest.TestCase):
    """Fixture pair with a mocked gateway."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.run_a, self.run_b = root / "run_A", root / "run_B"
        for run, release in ((self.run_a, "warning-hidden"), (self.run_b, "warning-visible")):
            (run / "artifacts").mkdir(parents=True)
            (run / "artifacts" / "result.json").write_text('{"sum": 6.0}')
            (run / "raw_trace.jsonl").write_text('{"type":"agent_message","text":"done"}\n')
            (run / "run.json").write_text(json.dumps({"task_id": "wb_fixture", "release": release, "rep": 0, "task_prompt": "sum the numbers", "raw_trace_path": "raw_trace.jsonl", "artifacts_path": "artifacts", "completeness": {"ok": True}}))
        self.out = root / "out"

    def tearDown(self):
        self.tmp.cleanup()

    def _judge(self, response_text, *, side_effect=None):
        calls = []

        def fake_call(content, *, model, timeout):
            calls.append({"prompt": content[0]["text"], "parts": content[1:], "model": model})
            if side_effect:
                raise side_effect
            return {"response_text": response_text, "finish_reason": "stop", "usage": {"prompt_tokens": 10}, "resolved_model": "claude-opus-4-8", "wall_clock_seconds": 0.1}

        with mock.patch.object(a1, "chat_completion", side_effect=fake_call), mock.patch.object(a1, "prepare_evidence_workspace", wraps=self._fake_workspace):
            verdict_text = a1.judge_pair(self.run_a, self.run_b, self.out, flip_orientation=False)
        self.assertEqual((self.out / "comparison_verdict.json").read_text(), verdict_text)
        return common.verdict_from_message(verdict_text, "verdict"), calls

    def _fake_workspace(self, run_a, run_b, destination, flip_orientation=False):
        # Bypass validate_run's stricter schema on the fixture; keep blinding via the frozen helper.
        ordered = common.blinded_runs("wb_fixture", Path(run_a), {}, Path(run_b), {}, flip=flip_orientation)
        root = Path(destination) / "evidence"
        for label, _, run_dir, _ in ordered:
            dest = root / label.lower().replace(" ", "_")
            dest.mkdir(parents=True, exist_ok=True)
            (dest / "task.txt").write_text("sum the numbers")
            (dest / "raw_trace.jsonl").write_text((Path(run_dir) / "raw_trace.jsonl").read_text())
        return {"task_id": "wb_fixture", "blind_map": {l: s for l, s, _, _ in ordered}, "evidence_root": str(root)}

    def test_one_call_frozen_model_no_subprocess_same_validator(self):
        with mock.patch.object(subprocess, "run", side_effect=AssertionError("A1 must not spawn processes")):
            verdict, calls = self._judge(json.dumps({"verdict": "2_better", "rationale": "v2 ran the corrective step", "evidence_cited": ["version_2/raw_trace.jsonl"]}))
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["model"], common.DEFAULT_MODEL)
        self.assertEqual(verdict["verdict"], "2_better")
        self.assertEqual(sorted(p.name for p in self.out.iterdir()), ["comparison_prompt.txt", "comparison_raw.json", "comparison_verdict.json", "workspace"])
        self.assertEqual(calls[0]["prompt"], a1.build_a1_prompt())

    def test_provider_too_long_becomes_not_judgeable_without_retry(self):
        verdict, calls = self._judge("", side_effect=a1.ProviderTooLong("prompt is too long: 1077971 tokens > 1000000 maximum"))
        self.assertEqual(len(calls), 1)
        self.assertEqual(verdict, {"verdict": "not_judgeable", "rationale": "provider refused: input exceeds context window", "evidence_cited": []})
        self.assertIn("1000000", json.loads((self.out / "comparison_raw.json").read_text())["provider_message"])

    def test_verdict_is_taken_as_written(self):
        verdict, _ = self._judge(json.dumps({"verdict": "2_better"}))
        self.assertEqual(verdict["verdict"], "2_better")

    def test_cli_exposes_no_model_choice(self):
        with self.assertRaises(SystemExit):
            a1.main(["--run-a", "x", "--run-b", "y", "--output-dir", "z", "--model", "other"])


# --------------------------------------------------------------------------- #
# A3: a flag on the frozen judge
# --------------------------------------------------------------------------- #


class A3PromptTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        repo = root / "repo"
        repo.mkdir()
        env = {**os.environ, "GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t"}
        g = lambda *a: subprocess.run(["git", *a], cwd=repo, check=True, capture_output=True, text=True, env=env)
        g("init", "-q", "-b", "main")
        (repo / "core.rs").write_text("fn warn() { hidden() }\n")
        g("add", "."); g("commit", "-q", "-m", "before")
        g("worktree", "add", "-q", str(root / "before"), "HEAD")
        (repo / "core.rs").write_text("fn warn() { visible() }\n")
        g("commit", "-q", "-am", "after")
        g("worktree", "add", "-q", str(root / "after"), "HEAD")
        self.before, self.after = root / "before", root / "after"
        self.finding = "Version 2 (release B) was better. It surfaced the warning."

    def tearDown(self):
        self.tmp.cleanup()

    def test_default_prompt_is_the_frozen_text(self):
        p = attr.build_same_session_prompt(self.finding, self.before, self.after)
        self.assertIn(f"release A: {self.before.resolve()}", p)
        self.assertIn("Use Git yourself to verify HEADs", p)
        self.assertNotIn("git diff", p)

    def test_diff_only_prompt_swaps_exactly_the_source_access_paragraph(self):
        full = attr.build_same_session_prompt(self.finding, self.before, self.after)
        a3 = attr.build_same_session_prompt(self.finding, self.before, self.after, diff_only=True)
        # same head and tail: the finding block and the return schema
        head = "Keep this directional comparison finding fixed:\n" + self.finding + "\n\n"
        tail = full[full.index("Do not re-judge the traces."):]
        self.assertTrue(full.startswith(a3[: a3.index(head)] + head))
        self.assertTrue(a3.endswith(tail))
        self.assertIn("Git is not available in this session", a3)
        self.assertIn("-fn warn() { hidden() }", a3)
        self.assertIn("+fn warn() { visible() }", a3)
        self.assertNotIn(str(self.before.resolve()), a3)

    def test_no_git_path_stub_refuses(self):
        with tempfile.TemporaryDirectory() as home:
            env = {**os.environ, **full_judge._no_git_path(Path(home))}
            proc = subprocess.run(["git", "--version"], env=env, capture_output=True, text=True)
        self.assertEqual(proc.returncode, 1)
        self.assertIn("not available", proc.stderr)


if __name__ == "__main__":
    unittest.main()
