#!/usr/bin/env python3
"""Shared evaluator primitives used by every judging method.

Blinding, verdict parsing, verdict validation, and rollout-command parsing are
correctness properties of the experiment. They must have exactly one definition
so a fix or an audit lands in one place. This module is that place; the sibling
judge modules import from here rather than re-implementing them.

Blinding is one rule in ``experiments.judge_input``: study paths are masked identically for
both arms and any remaining arm tell refuses the evidence (``ArmTellError``). Re-exported
here so every method and the leakage tests reference one definition.
"""

from __future__ import annotations

import os

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from experiments.judge_input import ArmTellError, blind_text

__all__ = [
    "DEFAULT_MODEL",
    "VALID_VERDICTS",
    "blinded_runs",
    "verdict_from_message",
    "extract_tool_commands",
    "ArmTellError",
    "blind_text",
]

# Frozen evaluator model, shared across every model-based method (EXPERIMENTS.md
# Fixed roles). The exact gateway route is vertex/claude-opus-4-8.
# JUDGE_MODEL_OVERRIDE allows a monitoring/measurement run to retarget the judge
# without changing the frozen default used by real experiments.
DEFAULT_MODEL = os.environ.get("JUDGE_MODEL_OVERRIDE", "vertex/claude-opus-4-8")

# The four comparison verdict states (EXPERIMENTS.md core algorithm step 4).
VALID_VERDICTS = {"1_better", "2_better", "no_clear_difference", "indeterminate"}


def verdict_from_message(text: str, key: str) -> dict:
    """The judgment object inside the judge's final message.

    ``--output-last-message`` writes the final message as the model wrote it, which may carry a
    sentence or two around the JSON. Every JSON object in the message is decoded via
    ``json.JSONDecoder().raw_decode`` (handling braces inside quoted strings cleanly) and the last
    object carrying ``key`` (``"verdict"`` or ``"attribution"``) is returned.
    """
    if not text or not text.strip():
        raise ValueError("empty final message")
    stripped = text.strip()
    try:
        whole = json.loads(stripped)
        if isinstance(whole, dict) and key in whole:
            return whole
    except json.JSONDecodeError:
        pass
    decoder = json.JSONDecoder()
    found = None
    pos = 0
    while True:
        start = text.find("{", pos)
        if start < 0:
            break
        try:
            candidate, end = decoder.raw_decode(text, start)
        except json.JSONDecodeError:
            pos = start + 1
            continue
        if isinstance(candidate, dict) and key in candidate:
            found = candidate
        pos = end
    if found is None:
        raise ValueError(f"no JSON object with {key!r} in the final message: {text[:200]!r}")
    return found


def blinded_runs(
    task_id: str,
    run_a: Path,
    run_record_a: dict,
    run_b: Path,
    run_record_b: dict,
    flip: bool = False,
) -> list[tuple[str, str, Path, dict]]:
    """Deterministically assign the two runs to Version 1 / Version 2.

    Orientation is a pure function of the task_id hash parity so every method and
    every repeated judge session sees the same order for a task (blinding parity
    from task_id alone; EXPERIMENTS.md N4). ``flip`` inverts that canonical
    orientation; the repeated-judgment schedule uses it to counterbalance
    presentation order within a pair. Returns
    ``[(label, source_key, run_dir, run_record), ...]``.
    """
    parity = int(hashlib.sha256(task_id.encode()).hexdigest()[-1], 16) % 2
    if flip:
        parity = 1 - parity
    if parity == 0:
        return [("Version 1", "A", run_a, run_record_a), ("Version 2", "B", run_b, run_record_b)]
    return [("Version 1", "B", run_b, run_record_b), ("Version 2", "A", run_a, run_record_a)]






def extract_tool_commands(rollout: Path) -> list[dict]:
    """Parse tool invocations from a Codex rollout.

    Precedence for reading the command is arguments-first, then the ``input``
    string, then the structured ``action`` object. This is the precedence the
    live path needs: ``_has_raw_tool_evidence`` counts a judge session toward the
    denominator only when this parser recovers at least one command, so the
    parser must recover the same command the evaluator actually ran. Tested
    explicitly in tests/evaluator/test_codex_full_trace_judge.py.
    """
    commands = []
    for line in rollout.read_text(errors="replace").splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if event.get("type") != "response_item":
            continue
        payload = event.get("payload") or {}
        if payload.get("type") not in {"function_call", "local_shell_call", "custom_tool_call"}:
            continue
        command = None
        arguments = payload.get("arguments")
        if isinstance(arguments, str):
            try:
                parsed = json.loads(arguments)
                command = parsed.get("cmd") or parsed.get("command")
            except json.JSONDecodeError:
                command = arguments
        tool_input = payload.get("input")
        if command is None and isinstance(tool_input, str):
            match = re.search(r'"(?:cmd|command)"\s*:\s*("(?:\\.|[^"\\])*")', tool_input)
            if match:
                try:
                    command = json.loads(match.group(1))
                except json.JSONDecodeError:
                    command = match.group(1).strip('"')
        action = payload.get("action")
        if command is None and isinstance(action, dict):
            command = action.get("command")
        if isinstance(command, list):
            command = " ".join(str(item) for item in command)
        if command:
            commands.append({"tool": payload.get("name") or payload.get("type"), "command": command})
    return commands
