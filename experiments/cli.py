"""deep-evaluator: one command line for the frozen judge, on any harness, with either backend.

    deep-evaluator judge --backend codex|claude --run-a DIR --run-b DIR \\
        (--worktree-a DIR --worktree-b DIR | --source-a DIR --source-b DIR | --repo DIR --rev-a REV --rev-b REV) \\
        --out DIR [--repeats 3] [--model NAME]
    deep-evaluator check RUN_DIR [RUN_DIR]
    deep-evaluator adapt codex|claude|hermes|inspect TRACE OUT_DIR [--task TEXT] [--task-id ID] [--artifacts DIR] [--session-id ID] [--sample-id ID] [--epoch N]

``judge`` runs ``--repeats`` fresh judgments (3 in the method, presentation orders 2:1, seeded as
in ``build_schedule``), each in ``<out>/slot<k>/`` with the layout of a study slot, and writes
``<out>/summary.json`` with each verdict in release terms and the 2-of-3 majority.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import random
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from experiments.evaluator import codex_full_trace_judge as judge
from experiments.evaluator.build_schedule import CONSENSUS_RULE, SEED_BASE
from experiments.harness_runs import HARNESSES, REQUIRED_POINTERS, ContractError, adapt, check_pair, check_run

SUBSTANTIVE = {"A_better", "B_better", "no_clear_difference"}


def orders(repeats: int) -> list[str]:
    """Presentation orders: one canonical judgment, or three with orders 2:1 shuffled by the study seed."""
    if repeats == 1:
        return ["ab"]
    chosen = ["ab", "ab", "ba"]
    random.Random(SEED_BASE).shuffle(chosen)
    return chosen


def release_label(verdict: str | None, blind_map: dict) -> str:
    """A blind verdict in release terms: Version 1/2 mapped back to release A/B."""
    if verdict in {"1_better", "2_better"}:
        return f"{blind_map['Version 1' if verdict == '1_better' else 'Version 2']}_better"
    return verdict or "error"


def majority(labels: list[str]) -> str:
    """One judgment: its label. Three: the substantive label of at least two, else no_consensus."""
    if len(labels) == 1:
        return labels[0]
    for label in sorted(SUBSTANTIVE):
        if labels.count(label) >= 2:
            return label
    return "no_consensus"


def _git(cwd: Path, *args: str) -> str:
    env = {**os.environ, "GIT_AUTHOR_NAME": "release", "GIT_AUTHOR_EMAIL": "release@example.invalid",
           "GIT_COMMITTER_NAME": "release", "GIT_COMMITTER_EMAIL": "release@example.invalid", "GIT_TERMINAL_PROMPT": "0"}
    return subprocess.run(["git", *args], cwd=cwd, env=env, check=True, capture_output=True, text=True).stdout.strip()


def _validate_worktree_args(args) -> None:
    if not ((args.worktree_a and args.worktree_b) or (args.source_a and args.source_b) or (args.repo and args.rev_a and args.rev_b)):
        raise SystemExit("give --worktree-a/--worktree-b, --source-a/--source-b, or --repo with --rev-a/--rev-b")


def worktrees(args, out: Path) -> tuple[Path, Path]:
    """The two verified worktrees: given, built from two source trees, or checked out from one repository."""
    if args.worktree_a and args.worktree_b:
        return Path(args.worktree_a), Path(args.worktree_b)
    root = out / "source"
    repo, heads = root / "repo", []
    if args.source_a and args.source_b:
        repo.mkdir(parents=True)
        _git(repo, "init", "-q", "-b", "main")
        for source, label in ((args.source_a, "A"), (args.source_b, "B")):
            for entry in repo.iterdir():
                if entry.name != ".git":
                    shutil.rmtree(entry) if entry.is_dir() else entry.unlink()
            shutil.copytree(source, repo, dirs_exist_ok=True, ignore=shutil.ignore_patterns(".git"))
            _git(repo, "add", "-A")
            _git(repo, "commit", "-q", "--allow-empty", "-m", f"release {label}")
            heads.append(_git(repo, "rev-parse", "HEAD"))
    elif args.repo and args.rev_a and args.rev_b:
        root.mkdir(parents=True)
        _git(root, "clone", "-q", "--no-checkout", str(Path(args.repo).resolve()), str(repo))
        heads = [_git(repo, "rev-parse", f"{rev}^{{commit}}") for rev in (args.rev_a, args.rev_b)]
    else:
        raise SystemExit("give --worktree-a/--worktree-b, --source-a/--source-b, or --repo with --rev-a/--rev-b")
    pair = root / "release_a", root / "release_b"
    for path, head in zip(pair, heads):
        _git(repo, "worktree", "add", "-q", "--detach", str(path), head)
    return pair


def _comparison_stage(backend, args, slot: int, order: str, out: Path, neutral_dir: Path) -> dict:
    """Stage 1: run blinded comparison in a neutral cwd before any worktree exists on disk."""
    dest = out / f"slot{slot}"
    dest.mkdir(parents=True)
    package = judge.prepare_evidence_workspace(args.run_a, args.run_b, neutral_dir, order == "ba",
                                               required_pointers=REQUIRED_POINTERS)
    state = {"slot": slot, "order": order, "blind_map": package["blind_map"], "dest": dest, "neutral": neutral_dir}
    try:
        comparison = judge.run_comparison(
            backend, args.model or backend.default_model, neutral_dir, dest / backend.home_name,
            judge.build_prompt(), dest, args.timeout,
        )
        return {**state, "comparison": comparison, "error": None}
    except Exception as error:  # one failed judgment is recorded; it never counts toward the majority
        return {**state, "comparison": None, "error": str(error)}


def _attribution_stage(backend, args, state: dict, worktree_a: Path | None, worktree_b: Path | None) -> dict:
    """Stage 2: attribute only after Stage 1 recorded a directional verdict and worktrees were staged."""
    row = {"slot": state["slot"], "order": state["order"], "blind_map": state["blind_map"]}
    if state["error"] is not None or state["comparison"] is None:
        return {**row, "verdict": "error", "label": "error", "error": state["error"]}
    comparison = state["comparison"]
    verdict = comparison.get("verdict")
    attribution: dict = {}
    if verdict in {"1_better", "2_better"} and worktree_a is not None and worktree_b is not None:
        attribution = judge.attribute_in_session(
            backend, state["neutral"], state["dest"] / backend.home_name, state["dest"],
            worktree_a, worktree_b, state["blind_map"], verdict, comparison.get("rationale", ""),
            comparison["session_id"], args.timeout,
        )
    return {
        **row, "verdict": verdict, "label": release_label(verdict, state["blind_map"]),
        "rationale": comparison.get("rationale"), "session_id": comparison.get("session_id"),
        "comparison_tool_calls": len(comparison.get("tool_commands", [])), "comparison_turns": comparison.get("turns"),
        "attribution": attribution.get("attribution"), "attributed_change": attribution.get("attributed_change"),
        "attributed_files": attribution.get("attributed_files"), "attribution_reason": attribution.get("reason"),
        "attribution_session_id": attribution.get("session_id"),
        "attribution_tool_calls": len(attribution.get("tool_commands", [])), "attribution_turns": attribution.get("turns"),
    }


def judge_slot(backend, args, slot: int, order: str, worktree_a: Path, worktree_b: Path, out: Path) -> dict:
    """One fresh judgment in ``<out>/slot<k>``: two-stage comparison then conditional attribution."""
    with judge.neutral_workspace(out / f"slot{slot}" / "workspace") as neutral:
        state = _comparison_stage(backend, args, slot, order, out, neutral)
        return _attribution_stage(backend, args, state, worktree_a, worktree_b)


def run_judge(args) -> int:
    try:
        check_pair(args.run_a, args.run_b)
    except ContractError as error:
        print(f"cannot_judge, model not called: {error}", file=sys.stderr)
        return 3
    _validate_worktree_args(args)
    out = Path(args.out).resolve()
    if out.exists() and any(out.glob("slot*")):
        raise SystemExit(f"{out} already holds judgments; choose a fresh --out")
    out.mkdir(parents=True, exist_ok=True)
    backend = judge.make_backend(args.backend, args.codex_bin)
    plan = orders(args.repeats)
    with contextlib.ExitStack() as stack:
        neutrals = [stack.enter_context(judge.neutral_workspace(out / f"slot{slot}" / "workspace"))
                    for slot in range(1, len(plan) + 1)]
        # Stage 1: run all blinded comparisons before staging any release worktree on disk.
        with ThreadPoolExecutor(len(plan)) as pool:
            states = list(pool.map(
                lambda item: _comparison_stage(backend, args, item[0], item[1], out, item[2]),
                [(slot, order, neutral) for slot, (order, neutral) in enumerate(zip(plan, neutrals), start=1)],
            ))
        # Stage 2: stage release worktrees only after directional verdicts are recorded.
        has_directional = any(s["comparison"] and s["comparison"].get("verdict") in {"1_better", "2_better"} for s in states)
        worktree_a, worktree_b = worktrees(args, out) if has_directional else (None, None)
        with ThreadPoolExecutor(len(plan)) as pool:
            rows = list(pool.map(lambda s: _attribution_stage(backend, args, s, worktree_a, worktree_b), states))
    consensus = majority([row["label"] for row in rows])
    summary = {"backend": backend.name, "model": args.model or backend.default_model, "repeats": args.repeats,
               "consensus_rule": CONSENSUS_RULE if args.repeats == 3 else "single judgment", "majority": consensus,
               "judgments": rows}
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    for row in rows:
        print(f"slot{row['slot']} order={row['order']} verdict={row['verdict']} label={row['label']} attribution={row.get('attribution')}")
    print(f"majority={consensus}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="deep-evaluator", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("judge", help="judge two runs of the same task")
    run.add_argument("--backend", choices=["codex", "claude"], required=True)
    run.add_argument("--run-a", required=True, help="run directory of release A")
    run.add_argument("--run-b", required=True, help="run directory of release B")
    run.add_argument("--worktree-a"); run.add_argument("--worktree-b")
    run.add_argument("--source-a", help="plain source tree of release A"); run.add_argument("--source-b")
    run.add_argument("--repo", help="Git repository holding both releases"); run.add_argument("--rev-a"); run.add_argument("--rev-b")
    run.add_argument("--out", required=True)
    run.add_argument("--repeats", type=int, choices=[1, 3], default=3)
    run.add_argument("--model", help="judge model (default: vertex/claude-opus-4-8 for codex, claude-opus-4-8 for claude)")
    run.add_argument("--timeout", type=int, default=1800, help="seconds per turn")
    run.add_argument("--codex-bin", default=judge.DEFAULT_CODEX_BIN)
    check = commands.add_parser("check", help="check run directories against the input contract")
    check.add_argument("runs", nargs="+")
    check.add_argument("--forbidden-pattern", action="append", default=[],
                       help="extra case-insensitive regex that must not appear in blinded judge evidence (repeatable)")
    convert = commands.add_parser("adapt", help="write a run directory from a harness's native trace")
    convert.add_argument("harness", choices=HARNESSES)
    convert.add_argument("trace"); convert.add_argument("out")
    convert.add_argument("--task"); convert.add_argument("--task-id"); convert.add_argument("--artifacts")
    convert.add_argument("--session-id"); convert.add_argument("--sample-id"); convert.add_argument("--epoch", type=int)
    args = parser.parse_args(argv)
    try:
        if args.command == "judge":
            return run_judge(args)
        if args.command == "check":
            extra = tuple(args.forbidden_pattern)
            check_pair(*args.runs, forbidden_patterns=extra) if len(args.runs) == 2 else [check_run(run, forbidden_patterns=extra) for run in args.runs]
            print("ok: " + ", ".join(args.runs))
            return 0
        print(adapt(args.harness, args.trace, args.out, task=args.task, task_id=args.task_id,
                    artifacts=args.artifacts, session_id=args.session_id,
                    sample_id=args.sample_id, epoch=args.epoch))
        return 0
    except ContractError as error:
        print(f"contract: {error}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
