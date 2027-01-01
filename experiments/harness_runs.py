"""The input contract of a run directory, and thin adapters that write one from a harness's native output.

A run directory is what the judge reads for one agent execution:

    run.json          {"task_id", "task_prompt", "completeness": {"ok": true, "reasons": []}, ...}
    raw_trace.jsonl   the complete trace, verbatim, in the harness's own format
    artifacts/        the agent's working directory when it finished (may be empty)

The judge sees only ``task.txt`` (written from ``task_prompt``), ``raw_trace.jsonl`` and
``artifacts/``; ``run.json`` is an index and is never shown. No score may reach the judge:
``benchmark_result.json``, ``run.json`` and ``changes.diff`` inside ``artifacts/`` refuse the run,
as do symlinks and any text that names a study arm. Two runs are judged as a pair only when
``task_id`` and ``task_prompt`` are identical. ``check_run`` applies exactly the checks the judge
applies before any model call.

Adapters, one per harness format; each copies the trace verbatim and derives the task, the final
message and completeness from it:

- ``codex``: a Codex CLI rollout (``~/.codex/sessions/.../rollout-*.jsonl``);
- ``claude``: a Claude Code session transcript (``~/.claude/projects/<dir>/<session>.jsonl``),
  ``claude -p --output-format stream-json`` output, or Claude Agent SDK messages saved one per line;
- ``hermes``: a Hermes Agent session export (``hermes sessions export --session-id ID out.jsonl``),
  one session per line; the trace is its messages, one per line, without the session header
  (which carries the system prompt and the billing endpoint);
- ``inspect``: a UK AISI Inspect AI ``.eval`` archive or ``.json`` log; the trace is the selected
  sample's messages, one per line, with scores, targets, metadata and log headers stripped so no
  ground truth or release label reaches the judge.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
import zipfile
from pathlib import Path

from experiments.judge_input import JudgeInputError, build_full_trace_input
from experiments.validate_run import RunValidationError, load_pair, load_run

#: The run.json pointers the judge needs; ``changes.diff`` is optional for harness runs.
REQUIRED_POINTERS = frozenset({"raw_trace_path", "artifacts_path"})
HARNESSES = ("codex", "claude", "hermes", "inspect")


class ContractError(ValueError):
    """A run directory, or a pair of them, does not meet the input contract."""


def check_run(run_dir: str | Path, *, forbidden_patterns: tuple[str, ...] = ()) -> dict:
    """Load one run directory and build its judge evidence in a scratch folder; raise ContractError on any failure."""
    run_dir = Path(run_dir)
    extra = tuple((pattern, "custom forbidden pattern") for pattern in forbidden_patterns)
    try:
        record = load_run(run_dir, required_pointers=REQUIRED_POINTERS, include_requirements=False)
        with tempfile.TemporaryDirectory() as scratch:
            build_full_trace_input(run_dir, Path(scratch) / "evidence", extra_patterns=extra)
    except (RunValidationError, JudgeInputError, OSError) as error:
        raise ContractError(f"{run_dir}: {error}") from error
    return record


def check_pair(run_a: str | Path, run_b: str | Path, *, forbidden_patterns: tuple[str, ...] = ()) -> None:
    """Both runs meet the contract and share task_id and task_prompt."""
    check_run(run_a, forbidden_patterns=forbidden_patterns)
    check_run(run_b, forbidden_patterns=forbidden_patterns)
    try:
        load_pair(run_a, run_b, required_pointers=REQUIRED_POINTERS, include_requirements=False)
    except RunValidationError as error:
        raise ContractError(f"{run_a} and {run_b}: {error}") from error


def _jsonl(path: Path) -> list:
    rows = []
    for number, line in enumerate(path.read_text(errors="replace").splitlines(), start=1):
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ContractError(f"{path}: line {number} is not JSON: {error}") from error
    return rows


def _text(content) -> str:
    """The text of a message body: a string, or the text blocks of a content list."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(block.get("text", "") for block in content
                         if isinstance(block, dict) and block.get("type") in {"text", "input_text", "output_text"})
    return ""


def from_codex(trace: Path) -> tuple[str, str, list[str]]:
    """Task, final message and incompleteness reasons of a Codex rollout (the study's own checks)."""
    from experiments.trace_collection.collect_trace import parse_trace
    parsed = parse_trace(trace)
    events = _jsonl(trace)
    task = next((e["payload"].get("message", "") for e in events
                 if e.get("type") == "event_msg" and (e.get("payload") or {}).get("type") == "user_message"), "")
    if not task:  # newer rollouts: the first user message that is not injected context such as <environment_context>
        task = next((text for e in events if e.get("type") == "response_item"
                     and (e.get("payload") or {}).get("role") == "user"
                     for text in [_text(e["payload"].get("content"))] if text.strip() and not text.lstrip().startswith("<")), "")
    reasons = []
    if not parsed["parses_ok"]:
        reasons.append(f"trace does not parse as JSONL ({parsed['parse_error']})")
    if not parsed["has_end_marker"]:
        reasons.append("no end-of-session marker (event_msg/task_complete): trace may be truncated")
    return task, parsed["last_agent_message"] or "", reasons


def from_claude(trace: Path) -> tuple[str, str, list[str]]:
    """Task, final message and incompleteness reasons of a Claude Code transcript, stream-json or SDK message dump.

    A final answer given through the ``StructuredOutput`` tool (``--json-schema``) counts as the final message.
    """
    rows = [row for row in _jsonl(trace) if isinstance(row, dict)]
    task, final, reasons, last_kind, answered = "", "", [], None, set()
    for row in rows:
        kind = row.get("type")
        if kind in {"user", "assistant"} and isinstance(row.get("message"), dict) and not row.get("isSidechain"):
            content = row["message"].get("content")
            if kind == "user" and not task and not row.get("isMeta") and _text(content).strip():
                task = _text(content)
            blocks = [b for b in content if isinstance(b, dict)] if isinstance(content, list) else []
            answers = [b for b in blocks if b.get("type") == "tool_use" and b.get("name") == "StructuredOutput"]
            answered |= {b.get("id") for b in answers}
            if kind == "assistant" and (_text(content).strip() or answers):
                final, last_kind = json.dumps(answers[-1].get("input")) if answers else _text(content), "text"
            elif any(b.get("type") == "tool_use" or (b.get("type") == "tool_result" and b.get("tool_use_id") not in answered) for b in blocks):
                last_kind = "tool"
        elif kind == "AssistantMessage":
            texts = [b.get("text", "") for b in row.get("content") or [] if b.get("block") == "TextBlock"]
            if any(t.strip() for t in texts):
                final, last_kind = "\n".join(texts), "text"
            elif any(b.get("block") == "ToolUseBlock" for b in row.get("content") or []):
                last_kind = "tool"
        elif kind in {"result", "ResultMessage"}:
            final = row.get("result") or final
            last_kind = "error" if row.get("is_error") else "text"
    if last_kind == "error":
        reasons.append("the session ended with an error result")
    elif last_kind != "text":
        reasons.append("the trace does not end with a final assistant message: it may be truncated")
    return task, final, reasons


def from_hermes(trace: Path, session_id: str | None = None) -> tuple[str, str, list[str], list[dict]]:
    """Task, final message, incompleteness reasons and messages of one session in a Hermes export."""
    sessions = [row for row in _jsonl(trace) if isinstance(row, dict) and "messages" in row]
    if session_id:
        sessions = [row for row in sessions if row.get("id") == session_id]
    if len(sessions) != 1:
        raise ContractError(f"{trace}: expected one Hermes session{f' with id {session_id}' if session_id else ''}, found {len(sessions)}; pass --session-id")
    messages = sessions[0]["messages"]
    task = next((_text(m.get("content")) for m in messages if m.get("role") == "user" and _text(m.get("content")).strip()), "")
    finals = [m for m in messages if m.get("role") == "assistant" and _text(m.get("content")).strip()]
    reasons = []
    if not messages or messages[-1].get("role") != "assistant" or not _text(messages[-1].get("content")).strip():
        reasons.append("the session does not end with a final assistant message: it may be truncated")
    return task, _text(finals[-1]["content"]) if finals else "", reasons, messages


def _load_inspect_samples(trace: Path) -> list[dict]:
    """Read sample dicts from an Inspect AI ``.eval`` zip archive or ``.json`` log."""
    if zipfile.is_zipfile(trace):
        samples = []
        with zipfile.ZipFile(trace) as archive:
            names = sorted(n for n in archive.namelist() if n.startswith("samples/") and n.endswith(".json"))
            for name in names:
                try:
                    data = json.loads(archive.read(name).decode("utf-8", errors="replace"))
                except json.JSONDecodeError as error:
                    raise ContractError(f"{trace}:{name}: invalid JSON: {error}") from error
                if isinstance(data, dict):
                    samples.append(data)
        return samples
    try:
        data = json.loads(trace.read_text(errors="replace"))
    except json.JSONDecodeError as error:
        raise ContractError(f"{trace}: invalid JSON: {error}") from error
    if isinstance(data, dict) and isinstance(data.get("samples"), list):
        return [s for s in data["samples"] if isinstance(s, dict)]
    if isinstance(data, dict) and isinstance(data.get("messages"), list):
        return [data]
    raise ContractError(f"{trace}: expected an Inspect AI .eval archive or JSON log with samples")


def from_inspect(trace: Path, sample_id: str | None = None,
                 epoch: int | None = None) -> tuple[str, str, list[str], list[dict]]:
    """Task, final message, incompleteness reasons and messages of one Inspect AI sample.

    Only the sample's conversation messages are emitted; scores, targets, metadata and
    eval headers are excluded so no score or release identifier can leak to the judge.
    """
    samples = _load_inspect_samples(trace)
    if sample_id is not None:
        samples = [s for s in samples if str(s.get("id")) == str(sample_id)]
    if epoch is not None:
        samples = [s for s in samples if s.get("epoch") == epoch]
    if len(samples) != 1:
        hint = "pass --sample-id" if sample_id is None else "pass --sample-id and --epoch"
        raise ContractError(f"{trace}: expected one Inspect sample, found {len(samples)}; {hint}")
    sample = samples[0]
    messages = [m for m in (sample.get("messages") or []) if isinstance(m, dict)]
    raw_input = sample.get("input")
    if isinstance(raw_input, str):
        task = raw_input
    elif isinstance(raw_input, list):
        task = "\n".join(_text(m.get("content")) for m in raw_input if isinstance(m, dict) and _text(m.get("content")).strip())
    else:
        task = ""
    if not task.strip():
        task = next((_text(m.get("content")) for m in messages if m.get("role") == "user" and _text(m.get("content")).strip()), "")
    output = sample.get("output")
    raw_completion = output.get("completion") if isinstance(output, dict) else None
    completion = raw_completion if isinstance(raw_completion, str) else ""
    finals = [m for m in messages if m.get("role") == "assistant" and _text(m.get("content")).strip()]
    final = completion if completion.strip() else (_text(finals[-1]["content"]) if finals else "")
    reasons = []
    if sample.get("error"):
        reasons.append("the Inspect sample recorded an execution error")
    elif not final.strip() or (messages and messages[-1].get("role") != "assistant"):
        reasons.append("the sample does not end with a final assistant message: it may be truncated")
    return task, final, reasons, messages


def adapt(harness: str, trace: str | Path, out: str | Path, *, task: str | None = None, task_id: str | None = None,
          artifacts: str | Path | None = None, session_id: str | None = None,
          sample_id: str | None = None, epoch: int | None = None) -> Path:
    """Write a run directory at ``out`` from one native trace, then check it against the contract."""
    trace, out = Path(trace), Path(out)
    if harness not in HARNESSES:
        raise ContractError(f"unknown harness {harness!r}; choose one of {', '.join(HARNESSES)}")
    if not trace.is_file():
        raise ContractError(f"trace file not found: {trace}")
    if out.exists():
        raise ContractError(f"output run directory already exists: {out}")
    if harness == "hermes":
        derived_task, final, reasons, messages = from_hermes(trace, session_id)
        raw = "".join(json.dumps(message) + "\n" for message in messages)
    elif harness == "inspect":
        derived_task, final, reasons, messages = from_inspect(trace, sample_id, epoch)
        raw = "".join(json.dumps(message) + "\n" for message in messages)
    else:
        derived_task, final, reasons = (from_codex if harness == "codex" else from_claude)(trace)
        raw = trace.read_text(errors="replace")
    task = task if task is not None else derived_task
    if not task.strip():
        raise ContractError(f"{trace}: no task text found in the trace; pass --task")
    out.mkdir(parents=True)
    (out / "raw_trace.jsonl").write_text(raw)
    if artifacts is not None:
        shutil.copytree(artifacts, out / "artifacts", symlinks=True, ignore=shutil.ignore_patterns(".git"))
    else:
        (out / "artifacts").mkdir()
    record = {
        "task_id": task_id or "task-" + hashlib.sha256(task.encode()).hexdigest()[:12],
        "task_prompt": task,
        "final_agent_message": final,
        "harness": harness,
        "raw_trace_path": "raw_trace.jsonl",
        "artifacts_path": "artifacts",
        "completeness": {"ok": not reasons, "reasons": reasons},
    }
    (out / "run.json").write_text(json.dumps(record, indent=2) + "\n")
    check_run(out)
    return out
