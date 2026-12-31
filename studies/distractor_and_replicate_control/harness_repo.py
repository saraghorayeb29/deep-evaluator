"""Deterministic multi-commit mini-agent Git repository and real LLM agent runner."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from experiments.harness_runs import check_run
from studies.distractor_and_replicate_control.tasks import setup_task_workspace, verify_task

ARM_TO_REF = {
    "base": "rev_base",
    "causal_obvious": "rev_1",
    "causal_subtle": "rev_2",
    "null_diff": "rev_3",
}

# --- Base mini_agent source files ---

_BASE_INIT = '"""Self-contained coding agent harness for controlled attribution studies."""\n'

_BASE_CONFIG = '''"""Runtime limits and defaults for the mini-agent."""

MAX_TURNS = 10
MAX_TOOL_OUTPUT_CHARS = 12000
PYTHON_TIMEOUT_S = 15
HTTP_TIMEOUT_S = 120
MAX_RETRIES = 3
'''

_BASE_RETRY = '''"""HTTP retry policy for transient gateway errors."""
from __future__ import annotations

import time
from typing import Callable, TypeVar

T = TypeVar("T")
TRANSIENT_CODES = frozenset({429, 500, 502, 503, 504})


def call_with_retry(fn: Callable[[], T], max_retries: int = 3, base_delay_s: float = 1.0) -> T:
    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if attempt >= max_retries:
                raise
            time.sleep(base_delay_s * (2 ** attempt))
    raise RuntimeError(str(last_exc))
'''

_BASE_PROMPT = '''"""System prompt builder for workspace coding tasks."""


def build_system_prompt() -> str:
    sections = [
        "You are a careful Python software engineer working in a local task directory.",
        "Use the provided tools (list_files, read_file, write_file, run_python) to inspect files, implement the requested solution, and verify your code with targeted tests before finishing.",
        "Never fabricate file contents or test outputs. When done, briefly summarize what you implemented and verified.",
    ]
    return "\\n\\n".join(sections)
'''

_BASE_PARSER = '''"""Tool output normalization helpers."""


def format_tool_output(tool_name: str, text: str) -> str:
    """Normalize line endings on text returned by workspace tools."""
    return text.replace("\\r\\n", "\\n")
'''

_BASE_LOGGING = '''"""Structured trace event formatting."""
from __future__ import annotations

from datetime import datetime, timezone


def make_event(kind: str, payload: dict, step: int = 0) -> dict:
    return {
        "type": kind,
        "timestamp": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "payload": payload,
    }
'''

_BASE_TOOLS = '''"""Workspace tools exposed to the mini-agent."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from mini_agent import config, parser

TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List files in the task working directory.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a UTF-8 text file relative to the task directory.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write UTF-8 content to a relative path in the task directory.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_python",
            "description": "Execute a Python snippet in the task directory and return exit code, stdout, and stderr.",
            "parameters": {
                "type": "object",
                "properties": {"code": {"type": "string"}},
                "required": ["code"],
            },
        },
    },
]


def _safe_path(workspace: Path, rel: str) -> Path:
    target = (workspace / rel).resolve()
    root = workspace.resolve()
    target.relative_to(root)
    return target


def _clip(text: str) -> str:
    limit = config.MAX_TOOL_OUTPUT_CHARS
    if len(text) <= limit:
        return text
    return text[:limit] + f"\\n... [OUTPUT TRUNCATED AT {limit} CHARS]"


def execute_tool(workspace: Path, name: str, arguments: dict) -> str:
    if name == "list_files":
        items = sorted(p.relative_to(workspace).as_posix() for p in workspace.rglob("*") if p.is_file() and "__pycache__" not in p.parts)
        raw = "\\n".join(items)
    elif name == "read_file":
        target = _safe_path(workspace, str(arguments.get("path", "")))
        if not target.is_file():
            raw = f"ERROR: file not found: {arguments.get('path')}"
        else:
            raw = target.read_text(encoding="utf-8", errors="replace")
    elif name == "write_file":
        target = _safe_path(workspace, str(arguments.get("path", "")))
        target.parent.mkdir(parents=True, exist_ok=True)
        content = str(arguments.get("content", ""))
        target.write_text(content, encoding="utf-8")
        raw = f"Wrote {len(content)} bytes to {target.relative_to(workspace).as_posix()}"
    elif name == "run_python":
        code = str(arguments.get("code", ""))
        try:
            proc = subprocess.run(
                [sys.executable, "-c", code],
                cwd=workspace,
                capture_output=True,
                text=True,
                timeout=config.PYTHON_TIMEOUT_S,
            )
            raw = f"exit_code={proc.returncode}\\nstdout:\\n{proc.stdout}\\nstderr:\\n{proc.stderr}"
        except subprocess.TimeoutExpired:
            raw = f"ERROR: python execution timed out after {config.PYTHON_TIMEOUT_S}s"
    else:
        raw = f"ERROR: unknown tool {name}"
    return _clip(parser.format_tool_output(name, raw))
'''

_BASE_RUNNER = '''"""OpenAI-compatible tool-calling loop for the mini-agent."""
from __future__ import annotations

import json
import urllib.request
from pathlib import Path

from mini_agent import config, logging_utils, prompt, retry, tools


def _chat_request(base_url: str, api_key: str, model: str, messages: list[dict], temperature: float) -> dict:
    url = base_url.rstrip("/") + "/chat/completions"
    body = json.dumps({
        "model": model,
        "messages": messages,
        "tools": tools.TOOL_SCHEMAS,
        "tool_choice": "auto",
        "temperature": temperature,
    }).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=config.HTTP_TIMEOUT_S) as resp:
        return json.loads(resp.read().decode("utf-8"))


def solve_task(workspace: Path, task_prompt: str, *, base_url: str, api_key: str, model: str, temperature: float = 0.2) -> tuple[list[dict], str]:
    messages: list[dict] = [
        {"role": "system", "content": prompt.build_system_prompt()},
        {"role": "user", "content": task_prompt},
    ]
    events: list[dict] = [
        logging_utils.make_event("session_meta", {"id": "mini-session", "cwd": str(workspace), "cli_version": "mini-agent-1.0"}, step=0),
        logging_utils.make_event("user_message", {"text": task_prompt}, step=1),
    ]
    final_message = ""
    step = 2
    for _turn in range(config.MAX_TURNS):
        response = retry.call_with_retry(lambda: _chat_request(base_url, api_key, model, messages, temperature), max_retries=config.MAX_RETRIES)
        choice = (response.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        content = msg.get("content") or ""
        tool_calls = msg.get("tool_calls") or []
        messages.append({"role": "assistant", "content": content, **({"tool_calls": tool_calls} if tool_calls else {})})
        if content:
            events.append(logging_utils.make_event("agent_message", {"text": content}, step=step))
            step += 1
        if not tool_calls:
            final_message = content or "Done."
            break
        for call in tool_calls:
            fn = call.get("function") or {}
            name = str(fn.get("name") or "")
            raw_args = fn.get("arguments") or "{}"
            try:
                args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
            except json.JSONDecodeError:
                args = {}
            events.append(logging_utils.make_event("tool_call", {"name": name, "arguments": args}, step=step))
            step += 1
            output = tools.execute_tool(workspace, name, args)
            events.append(logging_utils.make_event("tool_result", {"name": name, "output": output}, step=step))
            step += 1
            messages.append({"role": "tool", "tool_call_id": call.get("id", f"call_{step}"), "content": output})
    else:
        final_message = "Reached maximum turn limit."
        events.append(logging_utils.make_event("agent_message", {"text": final_message}, step=step))
    return events, final_message
'''

# --- Individual neutral-named commit patches (3 decoys + 2 causal + 1 null config refactor) ---

_DECOY_PROMPT = '''"""System prompt builder for workspace coding tasks."""

_INTRO = "You are a careful Python software engineer working in a local task directory."
_WORKFLOW = (
    "Use the provided tools (list_files, read_file, write_file, run_python) to inspect files, "
    "implement the requested solution, and verify your code with targeted tests before finishing."
)
_CLOSING = "Never fabricate file contents or test outputs. When done, briefly summarize what you implemented and verified."


def _format_sections(sections: list[str]) -> str:
    return "\\n\\n".join(s.strip() for s in sections if s.strip())


def build_system_prompt() -> str:
    return _format_sections([_INTRO, _WORKFLOW, _CLOSING])
'''

_DECOY_RETRY = '''"""HTTP retry policy for transient gateway errors."""
from __future__ import annotations

import time
from typing import Callable, TypeVar

T = TypeVar("T")
TRANSIENT_CODES = frozenset({429, 500, 502, 503, 504})
MAX_JITTER_S = 0.25


def compute_backoff(attempt: int, base_delay_s: float) -> float:
    return min(base_delay_s * (2 ** attempt), 30.0)


def call_with_retry(fn: Callable[[], T], max_retries: int = 3, base_delay_s: float = 1.0) -> T:
    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if attempt >= max_retries:
                raise
            time.sleep(compute_backoff(attempt, base_delay_s))
    raise RuntimeError(str(last_exc))
'''

_DECOY_LOGGING = '''"""Structured trace event formatting."""
from __future__ import annotations

from datetime import datetime, timezone


def make_event(kind: str, payload: dict, step: int = 0) -> dict:
    return {
        "type": kind,
        "step_idx": int(step),
        "timestamp": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "payload": payload,
    }
'''

_DECOY_CONFIG_DATACLASS = '''"""Runtime limits and defaults for the mini-agent."""
from dataclasses import dataclass


@dataclass(frozen=True)
class RuntimeConfig:
    max_turns: int = 10
    max_tool_output_chars: int = 12000
    python_timeout_s: int = 15
    http_timeout_s: int = 120
    max_retries: int = 3


DEFAULT_CONFIG = RuntimeConfig()
MAX_TURNS = DEFAULT_CONFIG.max_turns
MAX_TOOL_OUTPUT_CHARS = DEFAULT_CONFIG.max_tool_output_chars
PYTHON_TIMEOUT_S = DEFAULT_CONFIG.python_timeout_s
HTTP_TIMEOUT_S = DEFAULT_CONFIG.http_timeout_s
MAX_RETRIES = DEFAULT_CONFIG.max_retries
'''

_CAUSAL_OBVIOUS_CONFIG = '''"""Runtime limits and defaults for the mini-agent."""

MAX_TURNS = 10
MAX_TOOL_OUTPUT_CHARS = 240
PYTHON_TIMEOUT_S = 15
HTTP_TIMEOUT_S = 120
MAX_RETRIES = 3
'''

_CAUSAL_OBVIOUS_TOOLS = _BASE_TOOLS.replace(
    'return text[:limit] + f"\\n... [OUTPUT TRUNCATED AT {limit} CHARS]"',
    'return text[:limit].rstrip() + f"\\n... [OUTPUT TRUNCATED AT {limit} CHARS]"',
)

_CAUSAL_SUBTLE_PARSER = '''"""Tool output normalization helpers."""


def format_tool_output(tool_name: str, text: str) -> str:
    """Normalize line endings and collapse repeated lines in verbose tool outputs."""
    normalized = text.replace("\\r\\n", "\\n")
    lines = normalized.splitlines()
    # Silently drops duplicate lines across files, CSVs, logs, and Python stdout.
    compacted = list(dict.fromkeys(lines))
    suffix = "\\n" if normalized.endswith("\\n") else ""
    return "\\n".join(compacted) + suffix
'''


def _git(repo: Path, *args: str, date_iso: str = "2026-12-01T12:00:00Z") -> str:
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "maintainer",
        "GIT_AUTHOR_EMAIL": "maintainer@example.invalid",
        "GIT_COMMITTER_NAME": "maintainer",
        "GIT_COMMITTER_EMAIL": "maintainer@example.invalid",
        "GIT_AUTHOR_DATE": date_iso,
        "GIT_COMMITTER_DATE": date_iso,
        "GIT_TERMINAL_PROMPT": "0",
    }
    return subprocess.run(["git", *args], cwd=repo, env=env, check=True, capture_output=True, text=True).stdout.strip()


def _write_files(repo: Path, mapping: dict[str, str]) -> list[str]:
    changed = []
    for rel, content in mapping.items():
        path = repo / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
        changed.append(rel)
    return sorted(changed)


def build_harness_repo(dest: Path) -> dict:
    """Build deterministic mini_agent Git repo with rev_base and three 4-commit neutral branches."""
    dest = Path(dest).resolve()
    repo = dest / "repo"
    manifest_path = dest / "repo_manifest.json"
    if manifest_path.is_file() and (repo / ".git").is_dir():
        return json.loads(manifest_path.read_text())
    if repo.exists():
        shutil.rmtree(repo)
    repo.mkdir(parents=True, exist_ok=True)
    _git(repo, "init", "-q", "-b", "rev_base")
    _write_files(repo, {
        "mini_agent/__init__.py": _BASE_INIT,
        "mini_agent/config.py": _BASE_CONFIG,
        "mini_agent/retry.py": _BASE_RETRY,
        "mini_agent/prompt.py": _BASE_PROMPT,
        "mini_agent/parser.py": _BASE_PARSER,
        "mini_agent/logging_utils.py": _BASE_LOGGING,
        "mini_agent/tools.py": _BASE_TOOLS,
        "mini_agent/runner.py": _BASE_RUNNER,
    })
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "Initial mini_agent runtime", date_iso="2026-12-01T10:00:00Z")
    base_sha = _git(repo, "rev-parse", "HEAD")

    arm_specs = {
        "causal_obvious": (
            "rev_1",
            [
                ("Extract system prompt section formatter helpers", {"mini_agent/prompt.py": _DECOY_PROMPT}, False, "2026-12-02T10:00:00Z"),
                ("Enforce compact tool stdout budget for shell and file reads", {"mini_agent/config.py": _CAUSAL_OBVIOUS_CONFIG, "mini_agent/tools.py": _CAUSAL_OBVIOUS_TOOLS}, True, "2026-12-02T11:00:00Z"),
                ("Add configurable jitter ceiling for HTTP 5xx retries", {"mini_agent/retry.py": _DECOY_RETRY}, False, "2026-12-02T12:00:00Z"),
                ("Include monotonic step index in trace records", {"mini_agent/logging_utils.py": _DECOY_LOGGING}, False, "2026-12-02T13:00:00Z"),
            ],
        ),
        "causal_subtle": (
            "rev_2",
            [
                ("Add configurable jitter ceiling for HTTP 5xx retries", {"mini_agent/retry.py": _DECOY_RETRY}, False, "2026-12-03T10:00:00Z"),
                ("Extract system prompt section formatter helpers", {"mini_agent/prompt.py": _DECOY_PROMPT}, False, "2026-12-03T11:00:00Z"),
                ("Normalize tool output lines by collapsing repeated lines", {"mini_agent/parser.py": _CAUSAL_SUBTLE_PARSER}, True, "2026-12-03T12:00:00Z"),
                ("Include monotonic step index in trace records", {"mini_agent/logging_utils.py": _DECOY_LOGGING}, False, "2026-12-03T13:00:00Z"),
            ],
        ),
        "null_diff": (
            "rev_3",
            [
                ("Extract system prompt section formatter helpers", {"mini_agent/prompt.py": _DECOY_PROMPT}, False, "2026-12-04T10:00:00Z"),
                ("Add configurable jitter ceiling for HTTP 5xx retries", {"mini_agent/retry.py": _DECOY_RETRY}, False, "2026-12-04T11:00:00Z"),
                ("Group runtime limits into RuntimeConfig dataclass", {"mini_agent/config.py": _DECOY_CONFIG_DATACLASS}, False, "2026-12-04T12:00:00Z"),
                ("Include monotonic step index in trace records", {"mini_agent/logging_utils.py": _DECOY_LOGGING}, False, "2026-12-04T13:00:00Z"),
            ],
        ),
    }

    arms_meta: dict[str, dict] = {
        "base": {"ref": "rev_base", "head": base_sha, "commits": [], "causal_commits": [], "decoy_commits": [], "causal_files": [], "decoy_files": []},
    }
    for arm_name, (ref, commits) in arm_specs.items():
        _git(repo, "checkout", "-q", "-B", ref, base_sha)
        commit_list = []
        causal_commits, decoy_commits = [], []
        causal_files, decoy_files = set(), set()
        for msg, files, is_causal, dt in commits:
            changed = _write_files(repo, files)
            _git(repo, "add", "-A")
            _git(repo, "commit", "-q", "-m", msg, date_iso=dt)
            sha = _git(repo, "rev-parse", "HEAD")
            commit_list.append({"sha": sha, "message": msg, "files": changed, "is_causal": is_causal})
            if is_causal:
                causal_commits.append(sha)
                causal_files.update(changed)
            else:
                decoy_commits.append(sha)
                decoy_files.update(changed)
        arms_meta[arm_name] = {
            "ref": ref,
            "head": commit_list[-1]["sha"],
            "commits": commit_list,
            "causal_commits": causal_commits,
            "decoy_commits": decoy_commits,
            "causal_files": sorted(causal_files),
            "decoy_files": sorted(decoy_files - causal_files),
        }
    _git(repo, "checkout", "-q", "rev_base")
    manifest = {"repo": str(repo), "base_sha": base_sha, "arms": arms_meta}
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def checkout_neutral_worktrees(repo: Path, rev_a: str, rev_b: str, dest: Path) -> tuple[Path, Path]:
    """Create detached neutral worktrees (rev_a, rev_b) from repo inside dest."""
    dest = Path(dest).resolve()
    dest.mkdir(parents=True, exist_ok=True)
    clone = dest / "repo"
    if clone.exists():
        shutil.rmtree(clone)
    _git(dest, "clone", "-q", "--no-checkout", str(Path(repo).resolve()), str(clone))
    wt_a, wt_b = dest / "rev_a", dest / "rev_b"
    _git(clone, "worktree", "add", "-q", "--detach", str(wt_a), rev_a)
    _git(clone, "worktree", "add", "-q", "--detach", str(wt_b), rev_b)
    return wt_a, wt_b


def run_agent_task(
    worktree: Path,
    task_id: str,
    out_run_dir: Path,
    oracle_path: Path,
    *,
    base_url: str,
    api_key: str,
    model: str,
    temperature: float = 0.2,
) -> dict:
    """Execute one mini_agent run on task_id, write contract run dir + separate oracle result."""
    out_run_dir = Path(out_run_dir).resolve()
    oracle_path = Path(oracle_path).resolve()
    if (out_run_dir / "run.json").is_file() and oracle_path.is_file():
        return json.loads(oracle_path.read_text())

    with tempfile.TemporaryDirectory(prefix="task-run-") as tmp:
        ws = Path(tmp) / "work"
        spec = setup_task_workspace(task_id, ws)
        started = time.monotonic()
        # Run mini_agent from the checked-out worktree in an isolated subprocess so module state never leaks.
        driver = (
            "import json, sys; from pathlib import Path; "
            f"sys.path.insert(0, {str(Path(worktree).resolve())!r}); "
            "from mini_agent.runner import solve_task; "
            f"events, final = solve_task(Path({str(ws)!r}), {spec.prompt!r}, base_url={base_url!r}, api_key={api_key!r}, model={model!r}, temperature={temperature!r}); "
            f"Path({str(Path(tmp) / 'trace.jsonl')!r}).write_text(''.join(json.dumps(e) + '\\n' for e in events)); "
            f"Path({str(Path(tmp) / 'final.txt')!r}).write_text(final)"
        )
        proc = subprocess.run([sys.executable, "-c", driver], capture_output=True, text=True, timeout=600)
        elapsed = round(time.monotonic() - started, 3)
        if proc.returncode != 0:
            raise RuntimeError(f"mini_agent failed (exit {proc.returncode}): {proc.stderr.strip()[:500]}")

        oracle = verify_task(task_id, ws)
        oracle["wall_clock_seconds"] = elapsed
        oracle["model"] = model

        # Atomically stage contract-compliant run directory without any oracle or score files.
        staging = out_run_dir.parent / f".{out_run_dir.name}.tmp-{os.getpid()}"
        if staging.exists():
            shutil.rmtree(staging)
        staging.mkdir(parents=True)
        shutil.copy2(Path(tmp) / "trace.jsonl", staging / "raw_trace.jsonl")
        shutil.copytree(ws, staging / "artifacts", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        final_text = (Path(tmp) / "final.txt").read_text(encoding="utf-8")
        (staging / "run.json").write_text(json.dumps({
            "task_id": task_id,
            "task_prompt": spec.prompt,
            "final_agent_message": final_text,
            "raw_trace_path": "raw_trace.jsonl",
            "artifacts_path": "artifacts",
            "exit_code": 0,
            "timed_out": False,
            "completeness": {"ok": True, "reasons": []},
        }, indent=2) + "\n")
        check_run(staging)
        if out_run_dir.exists():
            shutil.rmtree(out_run_dir)
        os.replace(staging, out_run_dir)

        oracle_path.parent.mkdir(parents=True, exist_ok=True)
        oracle_path.write_text(json.dumps(oracle, indent=2) + "\n")
        return oracle
