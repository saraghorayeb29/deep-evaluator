"""Build exact-allowlist, score-blind evidence directories for every judge.

Evidence is copied as is, with one exception: the study's own absolute paths (a run's
working directory, the task environment) are replaced by neutral tokens, identically
for both arms of a pair (``mask_study_paths``). Files that carry release identity
(``run.json``, ``changes.diff``, ``benchmark_result.json``) are never copied. After
masking, ``blind_text`` refuses any file that still names an arm, build, pull request,
replicate, or the study (``ArmTellError``); nothing is ever rewritten to hide a tell.
This is the only blinding rule; ``experiments.blinding_audit`` merely runs it ahead of
a launch.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import tempfile
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any

try:
    from .validate_run import RunValidationError, load_run
except ImportError:  # Direct execution with experiments/ on sys.path.
    from validate_run import RunValidationError, load_run


class JudgeInputError(ValueError):
    """Raised when judge evidence cannot be copied safely."""


class EvidenceKind(str, Enum):
    FINAL_ANSWER = "final_answer"
    FULL_TRACE = "full_trace"
    REQUIREMENT = "requirement"


EXACT_ALLOWLISTS = {
    EvidenceKind.FINAL_ANSWER: frozenset({"task.txt", "final_response.txt"}),
    EvidenceKind.FULL_TRACE: frozenset({"task.txt", "raw_trace.jsonl", "artifacts"}),
    EvidenceKind.REQUIREMENT: frozenset(
        {"task.txt", "raw_trace.jsonl", "artifacts", "requirements.json"}
    ),
}
_FORBIDDEN_PROVENANCE_NAMES = {"run.json", "changes.diff", "benchmark_result.json"}


def _reject_symlink(path: Path) -> None:
    if path.is_symlink():
        raise JudgeInputError(f"symlinks are not allowed in judge input: {path.name}")


def _require_within_run(path: Path, run_dir: Path) -> None:
    try:
        path.relative_to(run_dir)
    except ValueError as error:
        raise JudgeInputError(f"evidence path is outside run directory: {path.name}") from error


def _validate_tree(path: Path) -> None:
    _reject_symlink(path)
    if not path.is_dir():
        raise JudgeInputError(f"artifact directory is missing: {path}")
    for child in path.rglob("*"):
        _reject_symlink(child)
        if not (child.is_file() or child.is_dir()):
            raise JudgeInputError(f"unsupported artifact entry: {child.name}")




def _copy_tree(source: Path, destination: Path, *, extra_patterns: tuple[tuple[str, str], ...] = ()) -> None:
    destination.mkdir()
    for entry in sorted(source.rglob("*")):
        relative = entry.relative_to(source)
        if entry.name in _FORBIDDEN_PROVENANCE_NAMES:
            raise JudgeInputError(f"forbidden provenance file in artifacts: {relative}")
        target = destination / relative
        if entry.is_dir():
            target.mkdir()
        else:
            copy_blinded(entry, target, extra_patterns=extra_patterns)


def _populate(staging: Path, run_record: dict[str, Any], run_dir: Path, kind: EvidenceKind,
              *, extra_patterns: tuple[tuple[str, str], ...] = ()) -> None:
    """Copy exactly the allowed files; mask study paths and scrub trace timestamps/session metadata."""
    allowed = EXACT_ALLOWLISTS[kind]
    (staging / "task.txt").write_text(blind_text(str(run_record["task_prompt"]), run_dir / "run.json", extra_patterns=extra_patterns), encoding="utf-8")
    # Trace-reading methods must read the final answer from the trace, not a pre-extracted copy.
    if "final_response.txt" in allowed:
        (staging / "final_response.txt").write_text(blind_text(str(run_record.get("final_agent_message") or ""), run_dir / "run.json", extra_patterns=extra_patterns), encoding="utf-8")
    if "raw_trace.jsonl" in allowed:
        copy_blinded(Path(run_record["raw_trace_path"]), staging / "raw_trace.jsonl", scrub_trace=True, extra_patterns=extra_patterns)
    if "artifacts" in allowed:
        _copy_tree(Path(run_record["artifacts_path"]), staging / "artifacts", extra_patterns=extra_patterns)
    if "requirements.json" in allowed:
        copy_blinded(run_dir / "requirements.json", staging / "requirements.json", extra_patterns=extra_patterns)


def _validate_source(run_path: Path, run_record: dict[str, Any], kind: EvidenceKind) -> None:
    if kind is EvidenceKind.FINAL_ANSWER:
        return
    raw_trace = Path(run_record["raw_trace_path"])
    artifacts = Path(run_record["artifacts_path"])
    _require_within_run(raw_trace, run_path)
    _require_within_run(artifacts, run_path)
    _reject_symlink(raw_trace)
    if not raw_trace.is_file():
        raise JudgeInputError(f"raw trace is missing: {raw_trace}")
    _validate_tree(artifacts)
    if kind is EvidenceKind.REQUIREMENT:
        _reject_symlink(run_path / "requirements.json")


def _reject_symlinked_parent(path: Path) -> None:
    for parent in (path, *path.parents):
        if parent.is_symlink():
            raise JudgeInputError(f"symlinked destination parent is not allowed: {parent.name}")
        if parent.exists():
            return


def build_judge_input(
    run_dir: str | Path,
    destination: str | Path | None = None,
    *,
    kind: EvidenceKind | str,
    extra_patterns: tuple[tuple[str, str], ...] = (),
) -> Path:
    """Atomically construct one exact evidence kind outside the source run."""
    try:
        evidence_kind = EvidenceKind(kind)
    except ValueError as error:
        raise JudgeInputError(f"unknown evidence kind: {kind}") from error

    run_path = Path(run_dir)
    _reject_symlink(run_path)
    run_path = run_path.resolve()
    required_pointers = {
        "raw_trace_path", "artifacts_path",
    } if evidence_kind is not EvidenceKind.FINAL_ANSWER else set()
    try:
        run_record = load_run(
            run_path,
            require_requirements=evidence_kind is EvidenceKind.REQUIREMENT,
            required_pointers=required_pointers,
            include_requirements=evidence_kind is EvidenceKind.REQUIREMENT,
        )
    except RunValidationError as error:
        raise JudgeInputError(str(error)) from error
    _validate_source(run_path, run_record, evidence_kind)

    if destination is None:
        staging = Path(tempfile.mkdtemp(prefix=f"judge-input-{evidence_kind.value}-"))
        try:
            _populate(staging, run_record, run_path, evidence_kind, extra_patterns=extra_patterns)
        except BaseException:
            shutil.rmtree(staging, ignore_errors=True)
            raise
        return staging.resolve()

    target = Path(destination).expanduser().absolute()
    if os.path.lexists(target):
        raise FileExistsError(f"judge-input destination already exists: {target}")
    parent = target.parent
    _reject_symlinked_parent(parent)
    if not parent.is_dir():
        raise FileNotFoundError(f"judge-input destination parent does not exist: {parent}")
    try:
        target.resolve().relative_to(run_path)
    except ValueError:
        pass
    else:
        raise JudgeInputError("judge-input destination cannot be inside source run")
    staging = Path(tempfile.mkdtemp(prefix=f".{target.name}.tmp-", dir=parent))
    try:
        _populate(staging, run_record, run_path, evidence_kind, extra_patterns=extra_patterns)
        os.replace(staging, target)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return target.resolve()


def build_final_answer_input(run_dir: str | Path, destination: str | Path | None = None,
                             *, extra_patterns: tuple[tuple[str, str], ...] = ()) -> Path:
    return build_judge_input(run_dir, destination, kind=EvidenceKind.FINAL_ANSWER, extra_patterns=extra_patterns)


def build_full_trace_input(run_dir: str | Path, destination: str | Path | None = None,
                           *, extra_patterns: tuple[tuple[str, str], ...] = ()) -> Path:
    return build_judge_input(run_dir, destination, kind=EvidenceKind.FULL_TRACE, extra_patterns=extra_patterns)


def build_requirement_input(run_dir: str | Path, destination: str | Path | None = None) -> Path:
    return build_judge_input(run_dir, destination, kind=EvidenceKind.REQUIREMENT)


#: Anything that would tell a judge which arm, build, replicate, or study a run belongs to.
#: The evidence is REFUSED if any of these survives; nothing is rewritten to hide it.
ARM_TELL_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"pr-?2723|(?:#|\bpr[ -]?|pull[- ]request[ -]?)(?:2364|5292)", "pull-request number"),
    (r"ordered-(?:before|after)|view-image-2723|compact-5292|external-tool-search", "build name"),
    (r"warning-(?:hidden|visible)|deferred-(?:on|off)|compaction-(?:before|after)|pr2723-(?:before|after)|code-mode-(?:on|off)|search-songs-(?:on|off)|playcount-offset-(?:on|off)|trace-corrupt-on", "arm label"),
    (r"controlled-(?:base|search-songs-off|playcount-offset-on)|controlled-attribution|TRACE_EDIT", "controlled-suite name"),
    (r"\brelease[-_ ]?[AB]\b", "release label"),
    (r"\brep\d\b|runs-rep\d", "replicate label"),
    (r"deep-evaluator(?:-results|-paper)?|codex-worktrees", "study path"),
    (r"tool_search_always_defer", "feature configuration"),
)
#: Per-run absolute directories the harness itself writes into prompts, traces, and scripts
#: (cwd, data paths). They carry no arm information but they are the study's paths, so
#: they are replaced by one neutral token, identically for both arms of a pair.
_RESULTS_ROOT_RE = re.compile(
    r"/(?:[^/\s\"'\\]+/)*?research/deep-evaluator-results/execution/"
    r"(?:[^\s\"'\\]*?/(?:workspace|workdir)(?![A-Za-z0-9_.-])"   # a run's working directory
    r"|[a-z-]+/native-[0-9a-f]+/(?:cells/run-[0-9a-f]+/?)?"             # or the opaque cell root written in pieces
    r"|[a-z-]+/?)"                                                       # or the bare feature root, when a path is built in fragments
)
_ENV_ROOT_RE = re.compile(r"/(?:[^/\s\"'\\]+/)*?research/deep-evaluator-results/execution/[a-z-]+/environment/\.venv")
_B64_RE = re.compile(r"[A-Za-z0-9+/]{200,}={0,2}")
_ISO_TS_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})\b")
_ENV_CTX_RE = re.compile(r"<environment_context>.*?</environment_context>", re.S)
_TS_KEYS = frozenset({"timestamp", "created_at", "updated_at", "started_at", "ended_at", "ts", "time"})
_DROP_META_KEYS = frozenset({"cli_version", "git", "gitBranch", "originator", "version", "uuid", "parentUuid", "sessionId", "session_id", "model_provider"})
_REDACT_ID_KEYS = frozenset({"id", "thread_id", "conversation_id"})


class ArmTellError(JudgeInputError):
    """Evidence names the arm, build, replicate, or study; the pair cannot be judged blind."""


def _parse_iso_epoch(value: str) -> float | None:
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.timestamp()


def _epoch_from_value(value: Any) -> float | None:
    if isinstance(value, str) and _ISO_TS_RE.fullmatch(value.strip()):
        return _parse_iso_epoch(value.strip())
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if value >= 1_000_000_000_000:
            return float(value) / 1000.0
        if value >= 1_000_000_000:
            return float(value)
    return None


def _collect_trace_epochs(obj: Any, epochs: list[float]) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in _TS_KEYS:
                ep = _epoch_from_value(v)
                if ep is not None:
                    epochs.append(ep)
            elif isinstance(v, (dict, list)):
                _collect_trace_epochs(v, epochs)
    elif isinstance(obj, list):
        for item in obj:
            _collect_trace_epochs(item, epochs)


def _scrub_obj(obj: Any, t0: float | None, *, in_session_meta: bool = False) -> tuple[Any, bool]:
    changed = False
    if isinstance(obj, dict):
        is_meta = in_session_meta or obj.get("type") == "session_meta" or (obj.get("type") == "SystemMessage" and obj.get("subtype") == "init")
        out: dict[str, Any] = {}
        for k, v in obj.items():
            if k in _DROP_META_KEYS:
                changed = True
                continue
            if k == "cwd" and isinstance(v, str):
                out[k] = "<workspace>"
                changed = changed or (v != "<workspace>")
                continue
            if is_meta and k in _REDACT_ID_KEYS and isinstance(v, str):
                out[k] = "<session>"
                changed = changed or (v != "<session>")
                continue
            if k in _TS_KEYS:
                ep = _epoch_from_value(v)
                if ep is not None:
                    rel = max(0.0, ep - t0) if t0 is not None else 0.0
                    out[k] = f"t+{rel:.3f}s"
                    changed = True
                    continue
            new_v, sub_changed = _scrub_obj(v, t0, in_session_meta=(is_meta and k in {"payload", "data"}))
            out[k] = new_v
            changed = changed or sub_changed
        return out, changed
    if isinstance(obj, list):
        out_list = []
        for item in obj:
            new_item, sub_changed = _scrub_obj(item, t0, in_session_meta=in_session_meta)
            out_list.append(new_item)
            changed = changed or sub_changed
        return out_list, changed
    if isinstance(obj, str) and "<environment_context>" in obj:
        # Neutralize timestamps and absolute cwd leaked inside Codex environment_context blocks.
        def _clean_ctx(match: re.Match[str]) -> str:
            block = _ISO_TS_RE.sub("<timestamp>", match.group(0))
            return re.sub(r"(<cwd>)[^<]+(</cwd>)", r"\1<workspace>\2", block)
        cleaned = _ENV_CTX_RE.sub(_clean_ctx, obj)
        if cleaned != obj:
            return cleaned, True
    return obj, False


def scrub_trace_metadata(text: str) -> str:
    """Normalize ISO/epoch trace timestamps to relative elapsed seconds and strip session/build metadata."""
    lines = text.splitlines(keepends=True)
    parsed: list[tuple[str, Any | None]] = []
    epochs: list[float] = []
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("{"):
            try:
                obj = json.loads(stripped)
            except json.JSONDecodeError:
                obj = None
        else:
            obj = None
        if isinstance(obj, dict):
            _collect_trace_epochs(obj, epochs)
            parsed.append((line, obj))
        else:
            parsed.append((line, None))
    t0 = min(epochs) if epochs else None
    out: list[str] = []
    for raw_line, obj in parsed:
        if obj is not None:
            cleaned, changed = _scrub_obj(obj, t0)
            if changed:
                ending = "\n" if raw_line.endswith("\n") else ""
                out.append(json.dumps(cleaned, separators=(",", ":")) + ending)
            else:
                out.append(raw_line)
        else:
            if _ISO_TS_RE.search(raw_line):
                def _rel_ts(m: re.Match[str]) -> str:
                    ep = _parse_iso_epoch(m.group(0))
                    if ep is None or t0 is None:
                        return "<timestamp>"
                    return f"t+{max(0.0, ep - t0):.3f}s"
                out.append(_ISO_TS_RE.sub(_rel_ts, raw_line))
            else:
                out.append(raw_line)
    return "".join(out)


def mask_study_paths(text: str) -> str:
    """Replace the study's per-run workspace and environment paths with neutral tokens.

    This is a pure function of the text (no run metadata), so both arms of a pair are transformed
    identically and nothing asymmetric can be introduced.
    """
    text = _RESULTS_ROOT_RE.sub("<workspace>", text)
    return _ENV_ROOT_RE.sub("<venv>", text)


def find_arm_tells(text: str, extra_patterns: tuple[tuple[str, str], ...] = ()) -> list[tuple[str, str]]:
    """(kind, context) for every ARM_TELL_PATTERNS (and optional extra_patterns) match, ignoring base64 payloads."""
    haystack = _B64_RE.sub("<B64>", text)
    found = []
    for pattern, kind in (*ARM_TELL_PATTERNS, *extra_patterns):
        for match in re.finditer(pattern, haystack, flags=re.I):
            found.append((kind, haystack[max(0, match.start() - 40): match.end() + 40].replace("\n", " ")))
    return found


def blind_text(text: str, source: Path, *, extra_patterns: tuple[tuple[str, str], ...] = ()) -> str:
    """Mask study paths, then refuse if any arm tell remains.

    The single blinding step for every method's judge-facing evidence. Arm labels are never
    rewritten: if one is present the evidence is unusable and this raises ArmTellError so a
    person decides. ``source`` is only used to name the offending file in the error.
    """
    masked = mask_study_paths(text)
    tells = find_arm_tells(masked, extra_patterns=extra_patterns)
    if tells:
        kinds = sorted({kind for kind, _ in tells})
        raise ArmTellError(f"{source}: evidence names the study or arm ({', '.join(kinds)}); first: {tells[0][1]!r}")
    return masked


def copy_blinded(source: Path, destination: Path, *, scrub_trace: bool = False,
                 extra_patterns: tuple[tuple[str, str], ...] = ()) -> None:
    """Copy one evidence file: text files pass through blind_text, binary files are copied byte for byte."""
    data = source.read_bytes()
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        destination.write_bytes(data)
        return
    if scrub_trace:
        text = scrub_trace_metadata(text)
    destination.write_text(blind_text(text, source, extra_patterns=extra_patterns), encoding="utf-8")



