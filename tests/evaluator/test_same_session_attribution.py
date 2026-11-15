import subprocess
import tempfile
import json
import unittest
from pathlib import Path
import experiments.evaluator.same_session_attribution as ATTRIBUTION


class SameSessionAttributionTests(unittest.TestCase):
    def _make_worktrees(self, root: Path) -> tuple[Path, Path]:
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
        return worktree_a, repository

    def test_prompt_exposes_verified_worktree_paths_but_no_precomputed_diff(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            worktree_a, worktree_b = self._make_worktrees(root)

            prompt = ATTRIBUTION.build_same_session_prompt(
                "Version 2 completed the task.", worktree_a, worktree_b
            )

            self.assertIn(str(worktree_a), prompt)
            self.assertIn(str(worktree_b), prompt)
            self.assertIn("Use Git yourself", prompt)
            self.assertNotIn("release.diff", prompt)
            self.assertNotIn("diff -ru", prompt)

    def test_attribution_schema_names_the_three_states(self):
        schema = json.loads((Path(ATTRIBUTION.__file__).parent / "schemas" / "attribution.json").read_text())
        self.assertEqual(set(schema["properties"]["attribution"]["enum"]), {"supported_connection", "no_supported_connection", "insufficient_evidence"})

    @staticmethod
    def _result(verdict: str) -> dict:
        return {
            "attribution": verdict,
            "attributed_files": ["value.txt"],
            "attributed_change": "The value changed.",
            "causal_strength": "plausible_mechanism",
            "verification_performed": "Inspected both revisions with Git.",
            "evidence_cited": ["value.txt:1"],
        }


if __name__ == "__main__":
    unittest.main()
