#!/usr/bin/env python3
"""Invoke the pinned FastChat MT-Bench judge on final-answer-only inputs."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


from experiments.judge_input import build_final_answer_input
from experiments.validate_run import load_pair


_SOURCE_RECORD = json.loads(
    (Path(__file__).resolve().with_name("FASTCHAT_SOURCE.json")).read_text(encoding="utf-8")
)
PINNED_FASTCHAT_COMMIT = _SOURCE_RECORD["commit"]
PINNED_FASTCHAT_HASHES = _SOURCE_RECORD["sha256"]
FROZEN_FASTCHAT_JUDGE_MODEL = "gpt-4"
FROZEN_EVALUATOR_MODEL = "vertex/claude-opus-4-8"
FROZEN_GATEWAY_BASE_URL = "http://127.0.0.1:18080/openai/v1"
_BENCH_NAME = "deep_evaluator_final_answer"
_SAFE_MODEL_NAME = re.compile(r"^[A-Za-z0-9._-]+$")
_SAFE_BENCH_NAME = re.compile(r"^[A-Za-z0-9_-]+$")

# FastChat routes a question to reference-guided prompts when its category is in
# NEED_REF_CATS (fastchat/llm_judge/common.py:31 at the pinned commit). This copy
# exists so an upstream bump is caught by the pinning test rather than silently
# changing which prompt judges the study.
NEED_REF_CATS = ("math", "reasoning", "coding", "arena-hard-200")
# The study tasks carry mathematical content, but they are NOT MT-Bench "math"
# questions: they have no gold reference answer for FastChat's reference-guided
# math prompt to compare against, and the pinned protocol (EXPERIMENTS.md) is the
# reference-free single-v1 / pair-v2 comparison. "general" is not in NEED_REF_CATS,
# so it keeps the pinned prompts in play. Do NOT change this to "math": that would
# silently switch FastChat to reference-guided prompts and move every baseline
# number in the paper.
MT_BENCH_CATEGORY = "general"


def select_native_judge_prompts(category: str) -> dict[str, str]:
    """Return the single/pairwise judge prompt names FastChat selects for a category.

    Mirrors the upstream NEED_REF_CATS gate: a category outside NEED_REF_CATS uses
    the default reference-free prompts (single-v1 / pair-v2), while a category in
    NEED_REF_CATS uses the reference-guided math prompts. Pure function so the
    prompt selection for MT_BENCH_CATEGORY can be asserted without a live checkout.
    """
    if category in NEED_REF_CATS:
        return {"single": "single-math-v1", "pairwise": "pair-math-v1"}
    return {"single": "single-v1", "pairwise": "pair-v2"}


def verify_fastchat_source(fastchat_root: str | Path) -> dict:
    """Fail unless the checkout is the clean, byte-exact pinned source."""
    root = Path(fastchat_root).resolve()
    head = subprocess.run(
        ["git", "-C", str(root), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if head != PINNED_FASTCHAT_COMMIT:
        raise RuntimeError(f"FastChat HEAD is {head}, expected {PINNED_FASTCHAT_COMMIT}")
    status = subprocess.run(
        ["git", "-C", str(root), "status", "--porcelain=v1", "--untracked-files=all"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    if status:
        raise RuntimeError("FastChat checkout is not clean")
    actual_hashes = {
        relative: hashlib.sha256((root / relative).read_bytes()).hexdigest()
        for relative in PINNED_FASTCHAT_HASHES
    }
    if actual_hashes != PINNED_FASTCHAT_HASHES:
        raise RuntimeError("FastChat consumed-file hashes do not match the pinned source")
    return {
        "repository": _SOURCE_RECORD["repository"],
        "commit": PINNED_FASTCHAT_COMMIT,
        "sha256": actual_hashes,
    }


def _write_jsonl(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, ensure_ascii=False) + "\n", encoding="utf-8")


def prepare_native_data(
    run_a: str | Path,
    run_b: str | Path,
    workspace: str | Path,
    *,
    bench_name: str,
) -> Path:
    """Build the minimal native FastChat question and answer files."""
    if not _SAFE_BENCH_NAME.fullmatch(bench_name):
        raise ValueError("bench_name must contain only letters, numbers, underscores, or hyphens")
    # Validate pair eligibility, then immediately discard the run records. Native
    # model inputs below are read only from the generated final-answer allowlists.
    load_pair(
        run_a,
        run_b,
        required_pointers=(),
        include_requirements=False,
    )
    root = Path(workspace)
    answer_dir = root / "data" / bench_name / "model_answer"
    with tempfile.TemporaryDirectory(prefix="fastchat-final-answer-inputs-") as temporary:
        allowlist_root = Path(temporary)
        input_a = build_final_answer_input(run_a, allowlist_root / "run-1")
        input_b = build_final_answer_input(run_b, allowlist_root / "run-2")
        task = (input_a / "task.txt").read_text(encoding="utf-8")
        responses = (
            ("run-1", (input_a / "final_response.txt").read_text(encoding="utf-8")),
            ("run-2", (input_b / "final_response.txt").read_text(encoding="utf-8")),
        )
        question = {
            "question_id": 1,
            "category": MT_BENCH_CATEGORY,
            "turns": [task],
        }
        _write_jsonl(root / "data" / bench_name / "question.jsonl", question)
        for model_id, response in responses:
            _write_jsonl(
                answer_dir / f"{model_id}.jsonl",
                {
                    "question_id": 1,
                    "model_id": model_id,
                    "choices": [{"index": 0, "turns": [response]}],
                },
            )
    return root


def _invoke_mode(
    workspace: Path,
    fastchat_root: Path,
    *,
    mode: str,
    judge_model: str,
    python_executable: str,
    timeout: int,
) -> Path:
    environment = os.environ.copy()
    python_path = [str(fastchat_root)]
    if environment.get("PYTHONPATH"):
        python_path.append(environment["PYTHONPATH"])
    environment["PYTHONPATH"] = os.pathsep.join(python_path)
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    environment["OPENAI_API_BASE"] = FROZEN_GATEWAY_BASE_URL
    command = [
        python_executable,
        str(fastchat_root / "fastchat/llm_judge/gen_judgment.py"),
        "--bench-name",
        _BENCH_NAME,
        "--judge-file",
        str(fastchat_root / "fastchat/llm_judge/data/judge_prompts.jsonl"),
        "--judge-model",
        judge_model,
        "--mode",
        mode,
        "--model-list",
        "run-1",
        "run-2",
        "--parallel",
        "1",
    ]
    subprocess.run(
        command,
        cwd=workspace,
        env=environment,
        input="\n",
        text=True,
        capture_output=True,
        check=True,
        timeout=timeout,
    )
    suffix = "single" if mode == "single" else "pair"
    output = (
        workspace
        / "data"
        / _BENCH_NAME
        / "model_judgment"
        / f"{judge_model}_{suffix}.jsonl"
    )
    if not output.is_file():
        raise RuntimeError(f"FastChat did not create its native {mode} JSONL output")
    return output


def run_native_fastchat(
    run_a: str | Path,
    run_b: str | Path,
    output_dir: str | Path,
    *,
    fastchat_root: str | Path = "/tmp/fastchat-src",
    judge_model: str = FROZEN_FASTCHAT_JUDGE_MODEL,
    python_executable: str = sys.executable,
    timeout: int = 600,
) -> dict[str, Path]:
    """Run unchanged FastChat single and pairwise-all judging and collect JSONL."""
    if not _SAFE_MODEL_NAME.fullmatch(judge_model):
        raise ValueError("judge_model must be a filename-safe FastChat model name")
    destination = Path(output_dir).resolve()
    if destination.exists():
        raise FileExistsError(f"output directory already exists: {destination}")
    source = Path(fastchat_root).resolve()
    # Bracket execution so generated files or other source-tree mutations fail closed.
    provenance = verify_fastchat_source(source)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="fastchat-native-") as temporary:
        workspace = Path(temporary)
        prepare_native_data(run_a, run_b, workspace, bench_name=_BENCH_NAME)
        native_single = _invoke_mode(
            workspace,
            source,
            mode="single",
            judge_model=judge_model,
            python_executable=python_executable,
            timeout=timeout,
        )
        native_pair = _invoke_mode(
            workspace,
            source,
            mode="pairwise-all",
            judge_model=judge_model,
            python_executable=python_executable,
            timeout=timeout,
        )
        destination.mkdir()
        single = destination / native_single.name
        pair = destination / native_pair.name
        shutil.copyfile(native_single, single)
        shutil.copyfile(native_pair, pair)
    provenance_path = destination / "fastchat_provenance.json"
    provenance_path.write_text(
        json.dumps(
            {
                "fastchat": provenance,
                "entry_point": "fastchat/llm_judge/gen_judgment.py",
                "modes": ["single", "pairwise-all"],
                "judge_model": judge_model,
                "resolved_evaluator_model": FROZEN_EVALUATOR_MODEL,
                "gateway_base_url": FROZEN_GATEWAY_BASE_URL,
                "model_ids": ["run-1", "run-2"],
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    verify_fastchat_source(source)
    return {"single": single, "pairwise_all": pair, "provenance": provenance_path}


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run unchanged pinned FastChat on two validated final responses"
    )
    parser.add_argument("--run-a", required=True)
    parser.add_argument("--run-b", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--fastchat-root",
        default=os.environ.get("FASTCHAT_SRC", "/tmp/fastchat-src"),
    )
    parser.add_argument("--judge-model", default=FROZEN_FASTCHAT_JUDGE_MODEL)
    # Pinned FastChat needs openai 0.28, which conflicts with Agent-as-a-Judge; keep it in its own venv.
    parser.add_argument(
        "--python-executable",
        default=os.environ.get("FASTCHAT_PYTHON", sys.executable),
    )
    parser.add_argument("--timeout", type=int, default=600)
    args = parser.parse_args()
    outputs = run_native_fastchat(
        args.run_a,
        args.run_b,
        args.output_dir,
        fastchat_root=args.fastchat_root,
        judge_model=args.judge_model,
        python_executable=args.python_executable,
        timeout=args.timeout,
    )
    print(json.dumps({name: str(path) for name, path in outputs.items()}, indent=2))


if __name__ == "__main__":
    main()
