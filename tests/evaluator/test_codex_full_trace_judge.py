import json
import tempfile
import json
import unittest
import subprocess
from pathlib import Path
import experiments.evaluator.codex_full_trace_judge as JUDGE


def make_run(root: Path, release: str, trace_text: str = "trace") -> Path:
    run = root / f"run_{release}"
    run.mkdir()
    (run / "raw_trace.jsonl").write_text(trace_text)
    (run / "changes.diff").write_text(f"diff for {release}\n")
    (run / "benchmark_result.json").write_text(json.dumps({
        "scorer": "official", "scorer_revision": "SECRET_SCORE", "score": 1,
    }))
    (run / "artifacts").mkdir()
    (run / "artifacts" / "answer.txt").write_text("neutral artifact\n")
    run_record = {
        "task_id": "task-1",
        "release": release,
        "task_prompt": "Produce the requested artifact",
        "final_agent_message": f"completed by {release} at {run}",
        "exit_code": 0,
        "timed_out": False,
        "raw_trace_path": "raw_trace.jsonl",
        "artifacts_path": "artifacts",
        "changes_diff_path": "changes.diff",
        "completeness": {"ok": True, "reasons": []},
    }
    (run / "run.json").write_text(json.dumps(run_record))
    return run


class EvidenceWorkspaceTests(unittest.TestCase):
    def test_uses_frozen_evaluator_route(self):
        self.assertEqual(JUDGE.DEFAULT_MODEL, "vertex/claude-opus-4-8")

    def test_uses_read_only_evaluator_sandbox(self):
        config = JUDGE.config_toml(JUDGE.DEFAULT_MODEL)
        self.assertIn('sandbox_mode = "read-only"', config)
        self.assertNotIn("danger-full-access", config)

    def test_prepares_anonymized_workspace_from_relocated_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_a = make_run(root, "release-A", "neutral trace A")
            run_b = make_run(root, "release-B", "neutral trace B")
            destination = root / "judge"

            package = JUDGE.prepare_evidence_workspace(run_a, run_b, destination)

            self.assertEqual(package["task_id"], "task-1")
            self.assertEqual(set(package["blind_map"]), {"Version 1", "Version 2"})
            for label in ("version_1", "version_2"):
                evidence = destination / "evidence" / label
                self.assertTrue((evidence / "raw_trace.jsonl").is_file())
                self.assertTrue((evidence / "artifacts" / "answer.txt").is_file())
                self.assertEqual(
                    sorted(path.relative_to(evidence).as_posix() for path in evidence.rglob("*")),
                    ["artifacts", "artifacts/answer.txt", "raw_trace.jsonl", "task.txt"],
                )
                rendered = "\n".join(
                    p.read_text(errors="replace")
                    for p in evidence.rglob("*") if p.is_file()
                )
                self.assertNotIn("diff for", rendered)
                self.assertNotIn("SECRET_SCORE", rendered)
                self.assertNotIn("release-A", rendered)
                self.assertNotIn("release-B", rendered)
                self.assertNotIn("/stale/", rendered)

    def test_rejects_incomplete_input_before_creating_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_a = make_run(root, "release-A")
            run_b = make_run(root, "release-B")
            data = json.loads((run_b / "run.json").read_text())
            data["completeness"] = {"ok": False, "reasons": ["missing final response"]}
            (run_b / "run.json").write_text(json.dumps(data))

            with self.assertRaisesRegex(JUDGE.InputRefusal, "missing final response"):
                JUDGE.prepare_evidence_workspace(run_a, run_b, root / "judge")

    def test_rejects_missing_completeness_attestation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_a = make_run(root, "release-A")
            run_b = make_run(root, "release-B")
            data = json.loads((run_b / "run.json").read_text())
            data.pop("completeness")
            (run_b / "run.json").write_text(json.dumps(data))

            with self.assertRaisesRegex(JUDGE.InputRefusal, "completeness must be an object"):
                JUDGE.prepare_evidence_workspace(run_a, run_b, root / "judge")

    def test_removes_stale_evidence_before_preparing_workspace(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_a = make_run(root, "release-A")
            run_b = make_run(root, "release-B")
            stale = root / "judge" / "evidence" / "version_1" / "artifacts" / "stale.txt"
            stale.parent.mkdir(parents=True)
            stale.write_text("stale")

            JUDGE.prepare_evidence_workspace(run_a, run_b, root / "judge")

            self.assertFalse(stale.exists())

    def test_rejects_symlinked_artifact(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_a = make_run(root, "release-A")
            run_b = make_run(root, "release-B")
            outside = root / "outside.txt"
            outside.write_text("not part of evidence")
            (run_a / "artifacts" / "link.txt").symlink_to(outside)

            with self.assertRaisesRegex(JUDGE.InputRefusal, "symlink"):
                JUDGE.prepare_evidence_workspace(run_a, run_b, root / "judge")

    def test_verdict_schemas_match_the_contracts(self):
        comparison = json.loads((JUDGE.SCHEMAS / "comparison.json").read_text())
        self.assertEqual(set(comparison["required"]), {"verdict", "rationale", "evidence_cited"})
        self.assertEqual(set(comparison["properties"]["verdict"]["enum"]), JUDGE.VALID_VERDICTS)
        attribution = json.loads((JUDGE.SCHEMAS / "attribution.json").read_text())
        self.assertEqual(set(attribution["required"]), {"attribution", "attributed_files", "attributed_change", "causal_strength", "verification_performed", "evidence_cited"})

    def test_accepts_indeterminate_as_a_source_protocol_verdict(self):
        self.assertIn("indeterminate", JUDGE.VALID_VERDICTS)

    def test_comparison_prompt_is_the_frozen_text(self):
        # The frozen behavioral prompt (EXPERIMENTS.md, "Frozen protocol, 2026-09-07") is the exact
        # text every 2026-09-06 judgment received; it is checked in beside this test so the runner
        # cannot drift from it silently.
        frozen = (Path(__file__).parent / "frozen_behavioral_prompt.txt").read_text(encoding="utf-8")
        self.assertEqual(JUDGE.build_prompt(), frozen)


class CodexProcessTests(unittest.TestCase):
    def test_directional_review_resumes_verified_comparison_session_for_worktree_attribution(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repository = root / "repository"
            repository.mkdir()
            subprocess.run(["git", "init", "-q"], cwd=repository, check=True)
            subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=repository, check=True)
            subprocess.run(["git", "config", "user.name", "Test"], cwd=repository, check=True)
            (repository / "value.txt").write_text("A\n")
            subprocess.run(["git", "add", "value.txt"], cwd=repository, check=True)
            subprocess.run(["git", "commit", "-q", "-m", "A"], cwd=repository, check=True)
            commit_a = subprocess.run(
                ["git", "rev-parse", "HEAD"], cwd=repository, check=True,
                capture_output=True, text=True,
            ).stdout.strip()
            (repository / "value.txt").write_text("B\n")
            subprocess.run(["git", "commit", "-qam", "B"], cwd=repository, check=True)
            worktree_a = root / "worktree-a"
            subprocess.run(
                ["git", "worktree", "add", "-q", "--detach", str(worktree_a), commit_a],
                cwd=repository, check=True,
            )

            fake = root / "fake-codex"
            fake.write_text(
                "#!/usr/bin/env python3\n"
                "import json, os, sys\n"
                "from pathlib import Path\n"
                "home=Path(os.environ['CODEX_HOME']); sessions=home/'sessions'/'2026'/'09'/'02'; sessions.mkdir(parents=True, exist_ok=True)\n"
                "resuming='resume' in sys.argv\n"
                "session='thread-verified-123'\n"
                "(home/'argv.log').open('a').write(json.dumps(sys.argv[1:])+'\\n')\n"
                "if resuming:\n"
                " final={'attribution':'supported_connection','attributed_files':['value.txt'],'attributed_change':'value changed','causal_strength':'plausible_mechanism','verification_performed':'git diff','evidence_cited':['value.txt:1']}\n"
                " command='git -C /worktree diff HEAD~1 HEAD'\n"
                " name='rollout-attribution.jsonl'\n"
                "else:\n"
                " final={'verdict':'2_better','rationale':'Version 2 completed the task.','evidence_cited':['evidence/version_2/final_response.txt']}\n"
                " command='find evidence -type f'\n"
                " name='rollout-comparison.jsonl'\n"
                "events=[{'type':'session_meta','payload':{'id':session}}, {'type':'response_item','payload':{'type':'custom_tool_call','name':'exec','input':json.dumps({'cmd':command})}}, {'type':'response_item','payload':{'type':'message','role':'assistant','content':[{'type':'output_text','text':json.dumps(final)}]}}]\n"
                "(sessions/name).write_text('\\n'.join(json.dumps(x) for x in events))\n"
                "if '--output-last-message' in sys.argv: Path(sys.argv[sys.argv.index('--output-last-message')+1]).write_text(json.dumps(final))\n"
                "print(json.dumps({'type':'thread.started','thread_id':session}))\n"
                "print(json.dumps({'type':'turn.completed'}))\n"
            )
            fake.chmod(0o755)
            workdir = root / "workdir"
            workdir.mkdir()

            result = JUDGE.run_codex_review(
                codex_bin=fake,
                model="test-model",
                workdir=workdir,
                codex_home=root / "codex-home",
                comparison_prompt="inspect blinded evidence",
                output_dir=root / "output",
                worktree_a=worktree_a,
                worktree_b=repository,
                blind_map={"Version 1": "A", "Version 2": "B"},
                timeout=30,
            )

            self.assertEqual(result["comparison"]["session_id"], "thread-verified-123")
            self.assertEqual(result["attribution"]["session_id"], "thread-verified-123")
            self.assertEqual(result["attribution"]["comparison_verdict"], "2_better")
            self.assertEqual(
                result["comparison"]["raw_result"]["verdict"], "2_better"
            )
            self.assertEqual(
                result["attribution"]["raw_result"]["attribution"],
                "supported_connection",
            )
            self.assertTrue(Path(result["comparison"]["raw_result_path"]).is_file())
            self.assertTrue(Path(result["comparison"]["trace_path"]).is_file())
            argv_log = [json.loads(line) for line in (root / "codex-home" / "argv.log").read_text().splitlines()]
            for argv, record in zip(argv_log, ("comparison", "attribution")):
                self.assertEqual(argv[argv.index("--output-schema") + 1], str(JUDGE.SCHEMAS / f"{record}.json"))
                self.assertTrue(argv[argv.index("--output-last-message") + 1].endswith(f"{record}_verdict.json"))
            self.assertTrue((root / "output" / "comparison_verdict.json").is_file())
            self.assertTrue((root / "output" / "attribution_verdict.json").is_file())
            self.assertFalse((root / "output" / "review.json").exists())
            self.assertFalse((root / "output" / "result.json").exists())
            self.assertTrue(result["comparison"]["tool_commands"])
            self.assertTrue(Path(result["attribution"]["raw_result_path"]).is_file())
            self.assertTrue(Path(result["attribution"]["trace_path"]).is_file())
            self.assertTrue(result["attribution"]["tool_commands"])
            invocations = [json.loads(line) for line in (root / "codex-home" / "argv.log").read_text().splitlines()]
            self.assertNotIn("resume", invocations[0])
            self.assertIn("--json", invocations[0])
            self.assertEqual(invocations[1][0:3], ["exec", "resume", "thread-verified-123"])
            self.assertIn("--json", invocations[1])
            attribution_prompt = (root / "output" / "attribution_prompt.txt").read_text()
            self.assertIn("Version 2 completed the task.", attribution_prompt)
            self.assertIn(str(worktree_a), attribution_prompt)
            self.assertIn(str(repository), attribution_prompt)
            self.assertNotIn("diff --git", attribution_prompt)
            self.assertFalse((root / "output" / "release.diff").exists())

    def test_tie_with_revision_splits_revision_keys_and_leaves_comparison_verdict_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            repository = root / "repository"
            repository.mkdir()
            subprocess.run(["git", "init", "-q"], cwd=repository, check=True)
            subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=repository, check=True)
            subprocess.run(["git", "config", "user.name", "T"], cwd=repository, check=True)
            (repository / "value.txt").write_text("A\n")
            subprocess.run(["git", "add", "value.txt"], cwd=repository, check=True)
            subprocess.run(["git", "commit", "-q", "-m", "A"], cwd=repository, check=True)
            commit_a = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repository, check=True, capture_output=True, text=True).stdout.strip()
            (repository / "value.txt").write_text("B\n")
            subprocess.run(["git", "commit", "-qam", "B"], cwd=repository, check=True)
            worktree_a = root / "worktree-a"
            subprocess.run(["git", "worktree", "add", "-q", "--detach", str(worktree_a), commit_a], cwd=repository, check=True)

            fake = root / "fake-codex"
            fake.write_text(
                "#!/usr/bin/env python3\n"
                "import json, os, sys\n"
                "from pathlib import Path\n"
                "home=Path(os.environ['CODEX_HOME']); sessions=home/'sessions'/'2026'/'09'/'23'; sessions.mkdir(parents=True, exist_ok=True)\n"
                "resuming='resume' in sys.argv\n"
                "session='thread-tie-456'\n"
                "(home/'argv.log').open('a').write(json.dumps(sys.argv[1:])+'\\n')\n"
                "if resuming:\n"
                " final={'attribution':'supported_connection','attributed_files':['value.txt'],'attributed_change':'value changed','causal_strength':'plausible_mechanism','verification_performed':'git diff','evidence_cited':['value.txt:1'],'verdict_after_code_attribution':'2_better','verdict_change_reason':'the code shows one arm rewrites the tool return'}\n"
                " command='git -C /worktree diff HEAD~1 HEAD'\n"
                " name='rollout-attribution.jsonl'\n"
                "else:\n"
                " final={'verdict':'no_clear_difference','rationale':'Both returned a number; cannot tell which is right.','evidence_cited':[]}\n"
                " command='find evidence -type f'\n"
                " name='rollout-comparison.jsonl'\n"
                "events=[{'type':'session_meta','payload':{'id':session}}, {'type':'response_item','payload':{'type':'custom_tool_call','name':'exec','input':json.dumps({'cmd':command})}}, {'type':'response_item','payload':{'type':'message','role':'assistant','content':[{'type':'output_text','text':json.dumps(final)}]}}]\n"
                "(sessions/name).write_text('\\n'.join(json.dumps(x) for x in events))\n"
                "if '--output-last-message' in sys.argv: Path(sys.argv[sys.argv.index('--output-last-message')+1]).write_text(json.dumps(final))\n"
                "print(json.dumps({'type':'thread.started','thread_id':session}))\n"
                "print(json.dumps({'type':'turn.completed'}))\n"
            )
            fake.chmod(0o755)
            workdir = root / "workdir"
            workdir.mkdir()
            output = root / "output"

            frozen = JUDGE.run_codex_review(
                codex_bin=fake, model="test-model", workdir=workdir, codex_home=root / "codex-home-frozen",
                comparison_prompt="inspect", output_dir=root / "output-frozen",
                worktree_a=worktree_a, worktree_b=repository, blind_map={"Version 1": "A", "Version 2": "B"}, timeout=30,
            )
            self.assertEqual(frozen["comparison"]["raw_result"]["verdict"], "no_clear_difference")
            self.assertIsNone(frozen["attribution"], "frozen method never attributes a tie")

            result = JUDGE.run_codex_review(
                codex_bin=fake, model="test-model", workdir=workdir, codex_home=root / "codex-home",
                comparison_prompt="inspect", output_dir=output,
                worktree_a=worktree_a, worktree_b=repository, blind_map={"Version 1": "A", "Version 2": "B"}, timeout=30,
                revise_after_attribution=True,
            )
            comparison_bytes = (output / "comparison_verdict.json").read_bytes()
            self.assertEqual(result["attribution"]["comparison_verdict"], "no_clear_difference")
            self.assertEqual(result["attribution"]["attribution"], "supported_connection")
            self.assertEqual(result["attribution"]["revision"], {
                "verdict_after_code_attribution": "2_better",
                "verdict_change_reason": "the code shows one arm rewrites the tool return",
            })
            self.assertEqual(json.loads((output / "revision_verdict.json").read_text()), result["attribution"]["revision"])
            self.assertEqual((output / "comparison_verdict.json").read_bytes(), comparison_bytes)
            self.assertEqual(json.loads(comparison_bytes)["verdict"], "no_clear_difference")
            argv_log = [json.loads(line) for line in (root / "codex-home" / "argv.log").read_text().splitlines()]
            self.assertEqual(len(argv_log), 2, "two turns, no third")
            self.assertEqual(argv_log[1][argv_log[1].index("--output-schema") + 1], str(JUDGE.SCHEMAS / "attribution_with_revision.json"))
            prompt = (output / "attribution_prompt.txt").read_text()
            self.assertIn("No clear difference", prompt)
            self.assertIn("verdict_after_code_attribution", prompt)

    def test_resolves_executable_from_path(self):
        self.assertTrue(JUDGE.resolve_executable("python3").is_file())


if __name__ == "__main__":
    unittest.main()
