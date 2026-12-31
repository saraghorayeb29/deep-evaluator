"""Run the Deep Evaluator judge on the attribution cases in both presentation orders, and score it against truth.json.

The judge is the frozen method of experiments/evaluator/codex_full_trace_judge.py: the same comparison
prompt, the same blinding rule (``blinded_runs``), the same evidence layout, and the same-session
attribution turn with two Git worktrees, asked only after a directional verdict. What differs is the
agent that runs it. The Codex CLI route needs a gateway; this script drives Hermes Agent with the
user's own ChatGPT Codex login instead, and resumes the comparison session for the attribution turn.

Every model answer is saved as returned. The only change made on write is that the scratch directory
and the home directory are replaced by ``<run>`` and ``~`` in saved text, so no local path is committed.

    python -m studies.run_attribution_judge            # runs 10 sessions, then scores
    python -m studies.run_attribution_judge --score    # scores the saved outputs again, no model call
"""
from __future__ import annotations

import argparse
import getpass
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

from experiments.evaluator.attribution_scoring import score_attribution
from experiments.evaluator.codex_full_trace_judge import build_prompt
from experiments.evaluator.common import blinded_runs, verdict_from_message
from experiments.evaluator.same_session_attribution import build_same_session_prompt

CASES_DIR = Path(__file__).with_name("cases")
RESULTS_DIR = Path(__file__).with_name("results") / "attribution_judge"
MODEL, PROVIDER, REASONING = "gpt-6.2-sol", "openai-codex", "high"
TURN_TIMEOUT = 1800
ORDERS = {"canonical": False, "flipped": True}
RELEASE = {"A": "base", "B": "candidate"}  # release A is the older version, as in the frozen method

# Word-boundary patterns for legacy single-file toy cases (no unanchored substring shortcuts).
EDIT_SIGNS = {
    "truncate_tool_output": (r"\bmax_tool_chars\b", r"\btruncat\w*\b", r"\b10[_,]?000[- ]character\b", r"\b80[- ]character\b", r"\blookup cap\b", r"\bcharacter cap\b"),
    "retry_failed_lookup": (r"\bretries\b", r"\bretry\w*\b"),
    "reword_answer_prefix": (r"\banswer_prefix\b", r"\banswer[- ]prefix\b", r"\bprefix\b", r"\bfinal answer\b"),
    "rename_variable": (r"\bvisible\b", r"\brenam\w*\b"),
}

TASK_TEXT = """Answer each question below. For each one, call the lookup tool on the named document and
reply with the number that the document gives for the named field. Reply "unknown" if you cannot find it.

{questions}
"""


def named_edits(text: str) -> list[str]:
    """The edits whose word-boundary patterns appear in a piece of legacy attribution text."""
    return sorted(name for name, patterns in EDIT_SIGNS.items() if any(re.search(pat, text, re.I) for pat in patterns))


def score(truth: dict, record: dict) -> dict:
    """Score one judgment against the answer key of its case.

    When ``truth`` provides ``causal_files`` or ``causal_commits``, grades strictly by exact
    changed-file/commit precision and recall via ``score_attribution`` (no free-text matching).
    """
    verdict = (record.get("comparison") or {}).get("verdict")
    blind_map = record["blind_map"]
    if verdict in {"1_better", "2_better"}:
        picked = RELEASE[blind_map["Version 1" if verdict == "1_better" else "Version 2"]]
    elif verdict == "no_clear_difference":
        picked = "tie"
    else:
        picked = verdict or "error"
    attribution = record.get("attribution") or {}
    if any(k in truth for k in ("causal_files", "causal_commits", "decoy_files", "decoy_commits")):
        graded = score_attribution(
            attribution,
            causal_files=truth.get("causal_files") or (),
            decoy_files=truth.get("decoy_files") or (),
            causal_commits=truth.get("causal_commits") or (),
            decoy_commits=truth.get("decoy_commits") or (),
            valid_commits=truth.get("valid_commits") or (),
        )
        return {
            "expected": truth["better"],
            "picked": picked,
            "winner_correct": picked == truth["better"],
            "attribution": graded["attribution"],
            "cause_expected": truth.get("causal_commits") or truth.get("causal_files"),
            "cause_correct": graded["causal_correct"],
            "decoy_blamed": graded["decoy_blamed"],
            "file_precision": graded["file_precision"],
            "file_recall": graded["file_recall"],
            "commit_precision": graded["commit_precision"],
            "commit_recall": graded["commit_recall"],
        }
    change = attribution.get("attributed_change", "") if isinstance(attribution, dict) else ""
    named = named_edits(change)
    causal = truth.get("causal_edit")
    decoys = [edit for edit in truth["edits"] if edit != causal]
    supported = attribution.get("attribution") == "supported_connection"
    if causal is None:
        # A tie case: correct when the judge reports no difference, and so names no cause.
        cause_correct = picked == "tie" and not supported
    else:
        cause_correct = supported and causal in named
    return {
        "expected": truth["better"],
        "picked": picked,
        "winner_correct": picked == truth["better"],
        "attribution": attribution.get("attribution") if attribution else None,
        "edits_named": named,
        "cause_expected": causal,
        "cause_correct": cause_correct,
        "decoy_named": any(edit in named for edit in decoys) if causal else None,
        "decoy_blamed": (supported and bool(named) and causal not in named) if causal else None,
    }


def _scrub(text: str, run_root: Path | None = None) -> str:
    """Replace the scratch directory, the home directory, the local user name and any model endpoint or key in saved text."""
    if run_root is not None:
        text = text.replace(str(run_root.resolve()), "<run>").replace(str(run_root), "<run>")
    text = text.replace(str(Path.home()), "~")
    for variable, token in (("ANTHROPIC_BASE_URL", "<endpoint>"), ("ANTHROPIC_API_KEY", "<key>")):
        if os.environ.get(variable):
            text = text.replace(os.environ[variable].rstrip("/"), token)
    return re.sub(rf"\b{re.escape(getpass.getuser())}\b", "user", text)


def _version_dir(case: Path, arm: str, destination: Path) -> None:
    traces = [json.loads(line) for line in (case / f"traces_{arm}.jsonl").read_text().splitlines() if line.strip()]
    destination.mkdir(parents=True)
    (destination / "task.txt").write_text(TASK_TEXT.format(
        questions="\n".join(f"- document {t['task'].split('/')[0]!r}, field {t['task'].split('/', 1)[1]!r}" for t in traces)))
    (destination / "raw_trace.jsonl").write_text((case / f"traces_{arm}.jsonl").read_text())
    (destination / "artifacts").mkdir()
    (destination / "artifacts" / "answers.json").write_text(json.dumps({t["task"]: t["answer"] for t in traces}, indent=2) + "\n")


def export_case(case_name: str, destination: Path) -> Path:
    """One case as two run directories (``run_a`` base, ``run_b`` candidate) and two source trees, for ``deep-evaluator judge``."""
    case = CASES_DIR / case_name
    for arm, label in (("base", "a"), ("candidate", "b")):
        run = destination / f"run_{label}"
        _version_dir(case, arm, run)
        task = (run / "task.txt").read_text()
        (run / "task.txt").unlink()  # the judge writes task.txt from run.json
        (run / "run.json").write_text(json.dumps({"task_id": case_name, "task_prompt": task, "raw_trace_path": "raw_trace.jsonl",
                                                  "artifacts_path": "artifacts", "completeness": {"ok": True, "reasons": []}}, indent=2) + "\n")
        shutil.copytree(case / arm, destination / f"source_{label}")
    return destination


def _worktrees(case: Path, root: Path) -> tuple[Path, Path]:
    """One Git repository with release A (base) and release B (candidate) as two commits, checked out as two worktrees."""
    repo = root / "repo"
    repo.mkdir()
    env = {**os.environ, "GIT_AUTHOR_NAME": "release", "GIT_AUTHOR_EMAIL": "release@example.invalid",
           "GIT_COMMITTER_NAME": "release", "GIT_COMMITTER_EMAIL": "release@example.invalid"}
    git = lambda *a, cwd=repo: subprocess.run(["git", *a], cwd=cwd, env=env, check=True, capture_output=True, text=True)
    git("init", "-q", "-b", "main")
    heads = []
    for arm, label in (("base", "A"), ("candidate", "B")):
        shutil.copy(case / arm / "toy_harness.py", repo / "toy_harness.py")
        git("add", "toy_harness.py")
        git("commit", "-q", "--allow-empty", "-m", f"release {label}")
        heads.append(git("rev-parse", "HEAD").stdout.strip())
    worktree_a, worktree_b = root / "release_a", root / "release_b"
    git("worktree", "add", "-q", "--detach", str(worktree_a), heads[0])
    git("worktree", "add", "-q", "--detach", str(worktree_b), heads[1])
    return worktree_a, worktree_b


def _hermes_turn(prompt: str, workdir: Path, session_id: str | None) -> dict:
    command = ["hermes", "chat", "-Q", "--safe-mode", "--provider", PROVIDER, "--source", "tool", "-m", MODEL,
               "--reasoning", REASONING, "-t", "terminal", "--format", "stream-json", "--query-file", "-"]
    if session_id:
        command += ["--resume", session_id]
    started = time.monotonic()
    process = subprocess.run(command, input=prompt, cwd=workdir, capture_output=True, text=True, timeout=TURN_TIMEOUT)
    events = []
    for line in process.stdout.splitlines():
        if line.startswith("{"):
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    result = next((e for e in reversed(events) if e.get("type") == "result"), {})
    return {"events": events, "final": result.get("text", ""), "session_id": result.get("session_id") or session_id,
            "exit_code": process.returncode, "seconds": round(time.monotonic() - started, 1),
            "commands": [e["input"].get("command", "") for e in events if e.get("type") == "tool_use" and isinstance(e.get("input"), dict)]}


def judge(case_name: str, order: str, out: Path, turn_fn=None, meta: dict | None = None) -> dict:
    """One judgment: the comparison turn, then, after a directional verdict, attribution in the same session.

    ``turn_fn(prompt, workdir, session_id)`` runs one turn and defaults to Hermes Agent; ``meta`` replaces the
    model fields of the record. Another backend passes both and changes nothing else.
    """
    turn_fn = turn_fn or _hermes_turn
    meta = meta or {"model": MODEL, "provider": PROVIDER, "reasoning": REASONING}
    case = CASES_DIR / case_name
    run_root = Path(tempfile.mkdtemp(prefix="judge-"))  # neutral name: the judge can see its own path
    workspace = run_root / "workspace"
    ordered = blinded_runs(case_name, Path("A"), {}, Path("B"), {}, flip=ORDERS[order])
    blind_map = {label: key for label, key, _, _ in ordered}
    for label, key, _, _ in ordered:
        _version_dir(case, {"A": "base", "B": "candidate"}[key], workspace / "evidence" / label.lower().replace(" ", "_"))
    out.mkdir(parents=True, exist_ok=True)
    record = {"case": case_name, "order": order, "blind_map": blind_map, **meta,
              "date": date.today().isoformat(), "comparison": None, "attribution": None}

    def save(name: str, prompt: str, turn: dict) -> None:
        (out / f"{name}_prompt.txt").write_text(_scrub(prompt, run_root))
        (out / f"{name}_events.jsonl").write_text(_scrub("".join(json.dumps(e) + "\n" for e in turn["events"]), run_root))
        (out / f"{name}_final.txt").write_text(_scrub(turn["final"], run_root))

    prompt = build_prompt()
    turn = turn_fn(prompt, workspace, None)
    save("comparison", prompt, turn)
    comparison = {"session_id": turn["session_id"], "seconds": turn["seconds"], "tool_calls": len(turn["commands"]),
                  **{key: turn[key] for key in ("turns", "stop") if key in turn}}
    try:
        comparison.update(verdict_from_message(turn["final"], "verdict"))
        if not turn["commands"]:
            comparison["error"] = "returned a result without using an inspection tool"
    except ValueError as error:
        comparison.update({"verdict": "error", "error": str(error)})
    record["comparison"] = comparison
    if comparison.get("verdict") in {"1_better", "2_better"} and "error" not in comparison:
        # Stage release worktrees only after a directional verdict is recorded.
        worktree_a, worktree_b = _worktrees(case, run_root)
        version = "Version 1" if comparison["verdict"] == "1_better" else "Version 2"
        finding = f"{version} (release {blind_map[version]}) was better. {comparison.get('rationale', '')}"
        prompt = build_same_session_prompt(finding, worktree_a, worktree_b)
        turn = turn_fn(prompt, workspace, comparison["session_id"])
        save("attribution", prompt, turn)
        attribution = {"seconds": turn["seconds"], "tool_calls": len(turn["commands"]),
                       **{key: turn[key] for key in ("turns", "stop") if key in turn},
                       "used_git": any(re.search(r"(^|\s|/)git(\s|$)", c) for c in turn["commands"])}
        try:
            attribution.update(verdict_from_message(turn["final"], "attribution"))
            if not attribution["used_git"]:  # the frozen method refuses an attribution made without Git
                attribution["error"] = "attribution returned without Git tool-use evidence"
        except ValueError as error:
            attribution.update({"attribution": "error", "error": str(error)})
        record["attribution"] = attribution
    (out / "record.json").write_text(_scrub(json.dumps(record, indent=2), run_root) + "\n")
    shutil.rmtree(run_root, ignore_errors=True)
    return record


def score_all(results: Path = RESULTS_DIR) -> list[dict]:
    rows = []
    for case in sorted(p.name for p in CASES_DIR.iterdir() if (p / "truth.json").is_file()):
        truth = json.loads((CASES_DIR / case / "truth.json").read_text())
        for order in ORDERS:
            path = results / case / order / "record.json"
            if path.is_file():
                record = json.loads(path.read_text())
                rows.append({"case": case, "order": order, "verdict": record["comparison"]["verdict"], **score(truth, record)})
    (results / "scores.json").write_text(json.dumps(rows, indent=2) + "\n")
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--score", action="store_true", help="score the saved outputs only")
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--export", nargs=2, metavar=("CASE", "DIR"), help="write one case as run directories and source trees, then stop")
    args = parser.parse_args(argv)
    if args.export:
        print(export_case(args.export[0], Path(args.export[1])))
        return 0
    if not args.score:
        jobs = [(case, order) for case in sorted(p.name for p in CASES_DIR.iterdir() if (p / "truth.json").is_file())
                for order in ORDERS if not (RESULTS_DIR / case / order / "record.json").is_file()]
        with ThreadPoolExecutor(args.workers) as pool:
            for record in pool.map(lambda job: judge(job[0], job[1], RESULTS_DIR / job[0] / job[1]), jobs):
                print(record["case"], record["order"], record["comparison"]["verdict"],
                      (record["attribution"] or {}).get("attribution"), flush=True)
    for row in score_all():
        print(json.dumps(row))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
