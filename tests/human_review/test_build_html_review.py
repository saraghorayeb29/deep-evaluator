from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from experiments.human_review.build_html_review import build_review_package


class BuildHtmlReviewTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.reviews = self.root / "reviews"
        self.source_manifest = self.root / "source-manifest.json"
        entries = []
        for feature, task in (("feature_alpha", "task_one"), ("feature_beta", "task_two")):
            pair = self.reviews / feature / task
            evidence = pair / "workspace" / "evidence"
            for version in ("version_1", "version_2"):
                arm = evidence / version
                (arm / "artifacts").mkdir(parents=True)
                (arm / "task.txt").write_text("Complete the requested task using https://example.org.\n", encoding="utf-8")
                (arm / "raw_trace.jsonl").write_text(
                    '{"type":"message","text":"done"}\n', encoding="utf-8"
                )
                (arm / "artifacts" / "report.txt").write_text(
                    "completed report\n", encoding="utf-8"
                )
                (arm / "artifacts" / "result.json").write_text('{"task_output":true}\n')
                (arm / "artifacts" / "image.png").write_bytes(b"\x89PNG\r\n\x1a\nfixture")
            (pair / "result.json").write_text('{"preferred":"treatment"}', encoding="utf-8")
            entries.append(
                {
                    "feature": feature,
                    "task_id": task,
                    "run_a": f"/private/run_{task}_before",
                    "run_b": f"/private/run_{task}_after",
                    "worktree_a": "/private/worktree-before",
                    "worktree_b": "/private/worktree-after",
                }
            )
        self.source_manifest.write_text(json.dumps({"entries": entries}), encoding="utf-8")
        self.output = self.root / "public"
        self.private = self.root / "private"

    def tearDown(self) -> None:
        self.temp.cleanup()

    def test_builds_offline_blinded_review_package(self) -> None:
        summary = build_review_package(
            review_root=self.reviews,
            source_manifest=self.source_manifest,
            output_dir=self.output,
            private_dir=self.private,
            seed="fixed-test-seed",
        )

        self.assertEqual(summary["pair_count"], 2)
        self.assertTrue((self.output / "index.html").is_file())
        self.assertFalse((self.output / "ballot-tool.html").exists())
        self.assertTrue((self.output / "REVIEWER-GUIDE.html").is_file())
        public_manifest = json.loads((self.output / "manifest.json").read_text())
        self.assertEqual(len(public_manifest["pairs"]), 2)
        self.assertEqual(
            sorted((group["benchmark"], group["pair_count"]) for group in public_manifest["groups"]),
            [("Benchmark Alpha", 1), ("Benchmark Beta", 1)],
        )
        landing_page = (self.output / "index.html").read_text()
        self.assertIn("Benchmark Alpha", landing_page)
        self.assertIn("Benchmark Beta", landing_page)
        self.assertNotIn("feature_alpha", json.dumps(public_manifest))
        self.assertNotIn("task_one", json.dumps(public_manifest))
        self.assertNotIn("Reviewer code", landing_page)
        self.assertNotIn("ballot collection", landing_page.lower())
        for row in public_manifest["pairs"]:
            pair = self.output / "pairs" / row["pair_id"]
            self.assertTrue((pair / "index.html").is_file())
            pair_page = (pair / "index.html").read_text()
            self.assertNotIn("Reviewer code", pair_page)
            self.assertIn("Save review", pair_page)
            for arm in ("execution_x", "execution_y"):
                self.assertTrue((pair / arm / "trace.html").is_file())
                self.assertTrue((pair / arm / "artifacts" / "index.html").is_file())
                self.assertEqual(
                    (pair / arm / "artifacts" / "result.json").read_text(),
                    '{"task_output":true}\n',
                )
                self.assertEqual(
                    (pair / arm / "artifacts" / "image.png").read_bytes(),
                    b"\x89PNG\r\n\x1a\nfixture",
                )

        rendered = "\n".join(
            path.read_text(encoding="utf-8")
            for path in self.output.rglob("*")
            if path.is_file() and path.suffix in {".html", ".json", ".css", ".js"}
        )
        for forbidden in (
            "feature_alpha",
            "feature_beta",
            "task_one",
            "task_two",
            "/private/run_",
            "treatment",
            "preferred",
        ):
            self.assertNotIn(forbidden, rendered)
        self.assertIn("https://example.org", rendered)
        self.assertNotRegex(rendered, r'(?i)(?:src|href)=["\']https?://')

    def test_private_crosswalk_is_separate_and_hashes_are_correct(self) -> None:
        build_review_package(
            review_root=self.reviews,
            source_manifest=self.source_manifest,
            output_dir=self.output,
            private_dir=self.private,
            seed="fixed-test-seed",
        )
        self.assertFalse((self.output / "private-crosswalk.json").exists())
        crosswalk = json.loads((self.private / "private-crosswalk.json").read_text())
        self.assertEqual(len(crosswalk["pairs"]), 2)
        self.assertIn("feature_alpha", json.dumps(crosswalk))

        manifest = json.loads((self.output / "manifest.json").read_text())
        for record in manifest["files"]:
            data = (self.output / record["path"]).read_bytes()
            self.assertEqual(record["sha256"], hashlib.sha256(data).hexdigest())
            self.assertEqual(record["bytes"], len(data))

    def test_inverted_edition_keeps_pair_ids_and_reverses_every_arm(self) -> None:
        output_a = self.root / "public-a"
        private_a = self.root / "private-a"
        output_b = self.root / "public-b"
        private_b = self.root / "private-b"
        build_review_package(
            review_root=self.reviews,
            source_manifest=self.source_manifest,
            output_dir=output_a,
            private_dir=private_a,
            seed="fixed-test-seed",
        )
        build_review_package(
            review_root=self.reviews,
            source_manifest=self.source_manifest,
            output_dir=output_b,
            private_dir=private_b,
            seed="fixed-test-seed",
            invert_orientation=True,
            reviewer_label="Reviewer 2",
        )
        manifest_a = json.loads((output_a / "manifest.json").read_text())
        manifest_b = json.loads((output_b / "manifest.json").read_text())
        self.assertEqual(manifest_a["pairs"], manifest_b["pairs"])
        crosswalk_a = {
            row["pair_id"]: row
            for row in json.loads((private_a / "private-crosswalk.json").read_text())["pairs"]
        }
        crosswalk_b = {
            row["pair_id"]: row
            for row in json.loads((private_b / "private-crosswalk.json").read_text())["pairs"]
        }
        for pair_id, row_a in crosswalk_a.items():
            row_b = crosswalk_b[pair_id]
            self.assertEqual(row_a["execution_x"], row_b["execution_y"])
            self.assertEqual(row_a["execution_y"], row_b["execution_x"])

    def test_refuses_existing_output_and_mismatched_tasks(self) -> None:
        self.output.mkdir()
        with self.assertRaises(FileExistsError):
            build_review_package(
                review_root=self.reviews,
                source_manifest=self.source_manifest,
                output_dir=self.output,
                private_dir=self.private,
                seed="fixed-test-seed",
            )
        self.output.rmdir()
        mismatched = self.reviews / "feature_alpha" / "task_one" / "workspace" / "evidence" / "version_2" / "task.txt"
        mismatched.write_text("Different task.\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "task mismatch"):
            build_review_package(
                review_root=self.reviews,
                source_manifest=self.source_manifest,
                output_dir=self.output,
                private_dir=self.private,
                seed="fixed-test-seed",
            )


if __name__ == "__main__":
    unittest.main()
