"""The Claude Agent SDK backend of the judge: the same turns as the Codex CLI, run by Claude Code.

``codex_full_trace_judge`` owns the method; this module only runs one turn. The comparison turn is a
fresh session; the attribution turn resumes it (``resume=<session id>``) and must keep its id. Bash is
the only tool, permissions are bypassed (the container is the sandbox), user settings are not read,
and the final answer is constrained to the same JSON schema Codex gets with ``--output-schema``.

On disk a turn writes the files a Codex turn writes: ``<record>_raw.jsonl`` (the SDK messages),
``<record>_stderr.log``, ``<record>_trace.jsonl`` (Claude Code's own session transcript) and
``<record>_verdict.json`` (the final answer). Two edits are made on write: the opaque signature of
each thinking block reads ``<removed>``, and the endpoint and key values read ``<endpoint>`` and
``<key>``. The endpoint comes only from the environment: ``ANTHROPIC_BASE_URL`` plus
``ANTHROPIC_API_KEY`` or ``ANTHROPIC_AUTH_TOKEN``.
"""
from __future__ import annotations

import asyncio
import dataclasses
import json
import os
import time
from pathlib import Path

from experiments.evaluator.common import verdict_from_message

DEFAULT_CLAUDE_MODEL = "claude-opus-4-8"
TOOLS = ("Bash",)
_SECRETS = (("ANTHROPIC_BASE_URL", "<endpoint>"), ("ANTHROPIC_API_KEY", "<key>"), ("ANTHROPIC_AUTH_TOKEN", "<key>"))


def endpoint_env() -> dict[str, str]:
    """The endpoint variables for the CLI subprocess, read from this process's environment only."""
    env = {name: os.environ[name] for name, _ in _SECRETS if os.environ.get(name)}
    if "ANTHROPIC_BASE_URL" not in env or not ({"ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"} & env.keys()):
        raise RuntimeError("set ANTHROPIC_BASE_URL and ANTHROPIC_API_KEY or ANTHROPIC_AUTH_TOKEN for the claude backend")
    return env


def scrub(text: str) -> str:
    """Replace the endpoint and key values in saved text."""
    for name, token in _SECRETS:
        value = os.environ.get(name, "").rstrip("/")
        if len(value) >= 8:  # a placeholder key such as "none" is no secret, and replacing it would corrupt answers
            text = text.replace(value, token)
    return text


def drop_signatures(event: dict) -> dict:
    """The event with the opaque signature of each thinking block replaced by a marker; nothing else changes."""
    for block in event.get("content") or []:
        if isinstance(block, dict) and block.get("block") == "ThinkingBlock" and block.get("signature"):
            block["signature"] = "<removed>"
    return event


def as_event(message) -> dict:
    """One SDK message as a JSON-ready dict, with its class name as ``type`` and thinking signatures removed."""
    body = dataclasses.asdict(message) if dataclasses.is_dataclass(message) else {"value": repr(message)}
    content = getattr(message, "content", None)
    if isinstance(content, list):
        body["content"] = [{"block": type(block).__name__, **(dataclasses.asdict(block) if dataclasses.is_dataclass(block) else {"value": repr(block)})}
                           for block in content]
    return drop_signatures({"type": type(message).__name__, **body})


def bash_commands(events: list[dict]) -> list[str]:
    """The shell commands the agent ran, in order."""
    return [block["input"].get("command", "") for event in events if event["type"] == "AssistantMessage"
            for block in event.get("content") or [] if block.get("block") == "ToolUseBlock" and block.get("name") == "Bash"]


def transcript_without_signatures(text: str) -> str:
    """A Claude Code transcript with each thinking-block signature replaced by ``<removed>``."""
    lines = []
    for line in text.splitlines():
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            lines.append(line)
            continue
        content = (entry.get("message") or {}).get("content") if isinstance(entry, dict) else None
        for block in content if isinstance(content, list) else []:
            if isinstance(block, dict) and block.get("type") == "thinking" and block.get("signature"):
                block["signature"] = "<removed>"
        lines.append(json.dumps(entry))
    return "".join(line + "\n" for line in lines)


class ClaudeBackend:
    """Claude Code through ``claude-agent-sdk``: one fresh session, resumed for attribution."""

    name, home_name, home_label, default_model = "claude", "claude_home", "CLAUDE_CONFIG_DIR", DEFAULT_CLAUDE_MODEL

    def __init__(self, sdk=None):
        self.sdk = sdk
        self.model = DEFAULT_CLAUDE_MODEL

    def prepare_home(self, home: Path, model: str) -> None:
        self.model = model

    def options(self, workdir: Path, home: Path, session_id, extra_env, schema: dict, stderr_lines: list):
        env = {**endpoint_env(), **(extra_env or {}), "CLAUDE_CONFIG_DIR": str(home), "ANTHROPIC_MODEL": self.model,
               "ANTHROPIC_SMALL_FAST_MODEL": self.model, "ANTHROPIC_DEFAULT_HAIKU_MODEL": self.model,
               "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1", "DISABLE_AUTOUPDATER": "1"}
        return self.sdk.ClaudeAgentOptions(
            model=self.model, cwd=str(workdir), tools=list(TOOLS), allowed_tools=list(TOOLS),
            permission_mode="bypassPermissions", setting_sources=[], resume=session_id, env=env,
            output_format={"type": "json_schema", "schema": schema}, stderr=stderr_lines.append,
        )

    def turn(
        self, workdir, home, prompt, output_dir, record_name, timeout,
        session_id=None, extra_env=None, schema_name=None, require_tool_use: bool = True,
    ) -> dict:
        from experiments.evaluator.codex_full_trace_judge import SCHEMAS
        if self.sdk is None:
            import claude_agent_sdk
            self.sdk = claude_agent_sdk
        workdir, home, output_dir = Path(workdir), Path(home), Path(output_dir)
        schema = json.loads((SCHEMAS / f"{schema_name or record_name}.json").read_text())
        stderr_lines: list[str] = []
        opts = self.options(workdir, home, session_id, extra_env, schema, stderr_lines)

        async def collect() -> list[dict]:
            return [as_event(message) async for message in self.sdk.query(prompt=prompt, options=opts)]

        started = time.monotonic()
        error = None
        try:
            events = asyncio.run(asyncio.wait_for(collect(), timeout))
        except asyncio.TimeoutError:
            events, error = [], f"Claude timed out after {timeout} seconds"
        except Exception as exc:  # a failed turn is recorded, then raised below
            events, error = [], f"{type(exc).__name__}: {exc}"
        raw_path = output_dir / f"{record_name}_raw.jsonl"
        raw_path.write_text(scrub("".join(json.dumps(event, default=str) + "\n" for event in events)))
        (output_dir / f"{record_name}_stderr.log").write_text(scrub("\n".join(stderr_lines + ([error] if error else []))))
        if error:
            raise RuntimeError(scrub(error))
        result = next((event for event in reversed(events) if event["type"] == "ResultMessage"), None)
        if result is None:
            raise RuntimeError("Claude returned no result message")
        stdout_session = result.get("session_id")
        if session_id and stdout_session != session_id:
            raise RuntimeError(f"resumed Claude session changed from {session_id} to {stdout_session}")
        saved_trace = output_dir / f"{record_name}_trace.jsonl"
        transcripts = sorted((home / "projects").glob(f"*/{stdout_session}.jsonl"))
        if len(transcripts) != 1:
            raise RuntimeError(f"expected exactly one transcript for session {stdout_session}, found {len(transcripts)}")
        saved_trace.write_text(scrub(transcript_without_signatures(transcripts[0].read_text(errors="replace"))))
        tool_commands = [{"tool": "Bash", "command": command} for command in bash_commands(events)]
        if require_tool_use and not tool_commands:
            raise RuntimeError("Claude returned a result without using an inspection tool")
        final = json.dumps(result["structured_output"]) if result.get("structured_output") is not None else (result.get("result") or "")
        verdict_path = output_dir / f"{record_name}_verdict.json"
        if not final.strip():
            raise RuntimeError("Claude finished without a final response")
        verdict_path.write_text(scrub(final))
        raw_result = verdict_from_message(verdict_path.read_text(), "attribution" if record_name == "attribution" else "verdict")
        return {
            "session_id": stdout_session,
            "raw_result": raw_result,
            "raw_result_path": str(raw_path.resolve()),
            "trace_path": str(saved_trace.resolve()),
            "tool_commands": tool_commands,
            "exit_code": 1 if result.get("is_error") else 0,
            "timed_out": False,
            "wall_clock_seconds": round(time.monotonic() - started, 3),
            "turns": result.get("num_turns"),
        }

    def slot_session(self, output_dir: Path) -> str:
        events = [json.loads(line) for line in (Path(output_dir) / "comparison_raw.jsonl").read_text().splitlines() if line.strip()]
        sessions = {event.get("session_id") for event in events if event.get("type") == "ResultMessage" and event.get("session_id")}
        if len(sessions) != 1:
            raise RuntimeError("Claude output needs exactly one session identifier")
        return sessions.pop()
