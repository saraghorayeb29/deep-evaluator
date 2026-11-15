"""Cross-method blinding test.

Every judge-input builder (final answer for MT-Bench, full trace for the Codex judge and the
ablations, requirement for Agent-as-a-Judge) goes through the one blinding rule in
``experiments.judge_input``: study paths masked identically for both arms, then any remaining
arm tell refuses the evidence with ``ArmTellError``. A bare commit hash is not a tell.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from experiments.evaluator.common import ArmTellError
from experiments.judge_input import build_final_answer_input, build_full_trace_input, build_requirement_input

RELEASE = "external-tool-search-deferred"
COMMIT = "95da8fd251930b1c0d5f0e4a7c2b1a9e8d3f6c47"
BUILDERS = {
    "final_answer": build_final_answer_input,
    "full_trace": build_full_trace_input,
    "requirement": build_requirement_input,
}


def _write_run(root: Path, *, tell: str) -> Path:
    run_dir = root / "run_probe_x_rep0"
    (run_dir / "artifacts").mkdir(parents=True)
    trace = json.dumps({"type": "message", "role": "assistant", "content": f"done {tell}"})
    (run_dir / "raw_trace.jsonl").write_text(trace + "\n")
    (run_dir / "run.json").write_text(json.dumps({
        "task_id": "probe", "task_prompt": "Do the thing.", "final_agent_message": f"done {tell}",
        "release": RELEASE, "rep": 0, "raw_trace_path": "raw_trace.jsonl", "artifacts_path": "artifacts",
        "completeness": {"ok": True, "reasons": []},
        "provenance": {"source_commit": COMMIT},
    }))
    (run_dir / "requirements.json").write_text(json.dumps([{"id": "R1", "description": "thing done", "prerequisites": []}]))
    return run_dir


class CrossMethodBlinding(unittest.TestCase):
    def test_every_builder_refuses_an_arm_tell(self) -> None:
        for name, builder in BUILDERS.items():
            with self.subTest(builder=name), tempfile.TemporaryDirectory() as tmp:
                run_dir = _write_run(Path(tmp), tell=RELEASE)
                with self.assertRaises(ArmTellError):
                    builder(run_dir, Path(tmp) / "evidence")
                self.assertFalse((Path(tmp) / "evidence").exists())

    def test_every_builder_stages_a_clean_run(self) -> None:
        for name, builder in BUILDERS.items():
            with self.subTest(builder=name), tempfile.TemporaryDirectory() as tmp:
                run_dir = _write_run(Path(tmp), tell=f"commit {COMMIT}")
                out = builder(run_dir, Path(tmp) / "evidence")
                self.assertTrue((out / "task.txt").is_file())
                self.assertFalse((out / "run.json").exists())


if __name__ == "__main__":
    unittest.main()
