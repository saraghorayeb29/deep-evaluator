#!/usr/bin/env python3
"""Same-session Git-worktree attribution for Deep Evaluator.

A directional comparison continues in its existing judge session. The resumed
judge receives only the directional finding and paths to two verified worktrees;
it must inspect the revisions with Git and return the three-state attribution
result defined by the study protocol.
"""

from __future__ import annotations

import os
import subprocess
from pathlib import Path


_PROMPT_TEMPLATE = """Continue this same evaluation session with code attribution.

Keep this directional comparison finding fixed:
{directional_finding}

{source_access}Do not re-judge the traces. Return only one JSON object with exactly these keys:
{{
  "attribution": "supported_connection" | "no_supported_connection" | "insufficient_evidence",
  "attributed_files": ["<repo-relative path>", ...],
  "attributed_change": "<short mechanism or reason no mechanism is supported>",
  "causal_strength": "single_change_causal" | "plausible_mechanism" | "none",
  "verification_performed": "<Git inspection and any targeted check performed>",
  "evidence_cited": ["<file:line, commit, or command output>", ...]
}}
"""

#: Attribution with revision (2026-09-23). Same turn, same session; the
#: judge returns the six attribution keys plus two revision keys. On disk the caller splits
#: them: the six go to ``attribution_verdict.json``, the two to ``revision_verdict.json``.
#: ``comparison_verdict.json`` is never changed, so the blind verdict and the code-informed
#: verdict are both reported. Why revision exists at all: a blind tie can hide a regression
#: the traces cannot resolve (playcount smoke, 2026-09-10: the same tool returned different
#: numbers in the two arms, indistinguishable from noise without the code). The condition is
#: therefore narrow: the code must explain a trace event the judge could not interpret blind.
#: A commit message stating intent is not such a mechanism.
_REVISION_PROMPT_TEMPLATE = """Continue this same evaluation session with code attribution.

Your comparison verdict on the traces was:
{directional_finding}

{source_access}Code attribution supports the trace comparison; it is not a judgment of code
quality. First decide whether the source difference explains what you saw in the traces.
Then, and only then, decide whether to revise the comparison verdict: revise if and only if
the code reveals a mechanism behind something in the traces that you could not interpret
before, and that new interpretation changes the comparison. Otherwise write "unchanged".
You may re-read the traces.

Return only one JSON object with exactly these eight keys, all present:
{{
  "attribution": "supported_connection" | "no_supported_connection" | "insufficient_evidence",
  "attributed_files": ["<repo-relative path>", ...],
  "attributed_change": "<short mechanism or reason no mechanism is supported>",
  "causal_strength": "single_change_causal" | "plausible_mechanism" | "none",
  "verification_performed": "<Git inspection and any targeted check performed>",
  "evidence_cited": ["<file:line, commit, or command output>", ...],
  "verdict_after_code_attribution": "unchanged" | "1_better" | "2_better" | "no_clear_difference",
  "verdict_change_reason": "<what in the code changed the reading of the traces; write 'unchanged' when the verdict is unchanged>"
}}
"""

REVISION_KEYS = ("verdict_after_code_attribution", "verdict_change_reason")

#: The frozen method: worktree paths, Git allowed.
_WORKTREE_ACCESS = """Inspect exactly these verified Git worktrees from the same repository:
  release A: {worktree_a}
  release B: {worktree_b}

No source copy or precomputed diff is provided. Use Git yourself to verify HEADs,
compare revisions, inspect relevant files, and test a mechanism when warranted.
"""

#: Ablation A3 "Diff only, no Git access": the same agent, the diff inlined, Git unavailable.
_DIFF_ACCESS = """The complete source difference between the two releases is given below as a
unified diff (release A is the old side, release B the new side):
  release A HEAD: {head_a}
  release B HEAD: {head_b}

Git is not available in this session. Work from the finding and this diff.

=== git diff {head_a}..{head_b} ===
{diff_text}
=== end of diff ===
"""


def _git(worktree: Path, *arguments: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *arguments],
        cwd=worktree,
        capture_output=True,
        text=True,
        env={**os.environ, "GIT_TERMINAL_PROMPT": "0"},
    )


def _worktree_info(path: str | Path) -> tuple[Path, str, Path]:
    worktree = Path(path).expanduser().resolve()
    if not worktree.is_dir():
        raise FileNotFoundError(f"missing Git worktree: {worktree}")
    inside = _git(worktree, "rev-parse", "--is-inside-work-tree")
    if inside.returncode or inside.stdout.strip() != "true":
        raise ValueError(f"not a Git worktree: {worktree}")
    head = _git(worktree, "rev-parse", "HEAD")
    common = _git(worktree, "rev-parse", "--path-format=absolute", "--git-common-dir")
    if head.returncode or common.returncode:
        raise ValueError(f"cannot resolve Git identity for worktree: {worktree}")
    return worktree, head.stdout.strip(), Path(common.stdout.strip()).resolve()


def _verify_worktree_pair(
    worktree_a: str | Path, worktree_b: str | Path
) -> tuple[tuple[Path, str, Path], tuple[Path, str, Path]]:
    first = _worktree_info(worktree_a)
    second = _worktree_info(worktree_b)
    if first[2] != second[2]:
        raise ValueError("source paths must be Git worktrees from the same repository")
    return first, second


_COMMITS_PROMPT_TEMPLATE = """Continue this same evaluation session with code attribution.

Keep this directional comparison finding fixed:
{directional_finding}

{source_access}Do not re-judge the traces. Distinguish causal commits from non-causal or decoy commits. Return only one JSON object with exactly these keys:
{{
  "attribution": "supported_connection" | "no_supported_connection" | "insufficient_evidence",
  "attributed_files": ["<repo-relative path>", ...],
  "attributed_commits": ["<commit SHA from git log/diff that caused the behavioral difference>", ...],
  "ruled_out_commits": ["<commit SHA inspected and ruled out as non-causal>", ...],
  "attributed_change": "<short mechanism or reason no mechanism is supported>",
  "causal_strength": "single_change_causal" | "plausible_mechanism" | "none",
  "verification_performed": "<Git inspection and any targeted check performed>",
  "evidence_cited": ["<file:line, commit, or command output>", ...]
}}
"""


def build_same_session_prompt(directional_finding: str, worktree_a: str | Path, worktree_b: str | Path, *, diff_only: bool = False, with_revision: bool = False, with_commits: bool = False) -> str:
    """Attribution prompt from the finding and the two verified worktrees.

    ``diff_only=False`` is the frozen method (worktree paths, Git allowed).
    ``diff_only=True`` is ablation A3: the mechanical ``git diff`` between the two
    HEADs is inlined and the prompt says Git is unavailable; everything else,
    including the finding and the return schema, is the same text.
    ``with_revision=True`` uses the eight-key template: attribution plus a possible
    revision of the comparison verdict, in one turn.
    ``with_commits=True`` adds ``attributed_commits`` and ``ruled_out_commits`` for multi-commit studies.
    """
    first, second = _verify_worktree_pair(worktree_a, worktree_b)
    if diff_only:
        diff = _git(first[0], "diff", "--no-color", "--no-ext-diff", f"{first[1]}..{second[1]}")
        if diff.returncode:
            raise RuntimeError(f"git diff failed: {diff.stderr.strip()}")
        if with_commits:
            log = _git(first[0], "log", "--oneline", f"{first[1]}..{second[1]}")
            diff_text = (f"Commits ({first[1][:12]}..{second[1][:12]}):\n{log.stdout}\n" if not log.returncode and log.stdout.strip() else "") + diff.stdout
        else:
            diff_text = diff.stdout
        access = _DIFF_ACCESS.format(head_a=first[1], head_b=second[1], diff_text=diff_text)
    else:
        access = _WORKTREE_ACCESS.format(worktree_a=first[0], worktree_b=second[0])
    if with_revision:
        template = _REVISION_PROMPT_TEMPLATE
    elif with_commits:
        template = _COMMITS_PROMPT_TEMPLATE
    else:
        template = _PROMPT_TEMPLATE
    return template.format(directional_finding=directional_finding.strip(), source_access=access)


