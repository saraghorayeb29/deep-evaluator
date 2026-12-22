"""Run the same judge on the attribution cases with the Claude Agent SDK, and score it with the same scorer.

Everything but the agent is shared with ``run_attribution_judge``: the frozen comparison prompt, the
blinding rule, the evidence layout, the two Git worktrees, the same-session attribution turn asked only
after a directional verdict, the checks that the comparison used a tool and the attribution used Git,
the scrubbing of saved text, and the scorer. The agent is the Claude Code CLI driven through the
``claude-agent-sdk`` Python package, with one tool (Bash, the counterpart of the Hermes terminal tool),
at most ``MAX_TURNS`` turns per prompt, and the attribution turn resumed in the comparison session.

Saved events keep every message as returned, except that the signature of each thinking block, an
opaque encrypted string with no readable content, is replaced by ``<removed>``.

The endpoint comes from ``ANTHROPIC_BASE_URL`` and ``ANTHROPIC_API_KEY`` in the environment of this
process; they are handed to the CLI subprocess and never written to disk. Claude Code reads no user
settings: its configuration folder is a fresh folder inside the run's scratch directory.

    ANTHROPIC_BASE_URL=... ANTHROPIC_API_KEY=... uv run --with claude-agent-sdk python -m studies.run_attribution_judge_claude
    python -m studies.run_attribution_judge_claude --score    # scores the saved outputs again, no model call
"""
from __future__ import annotations

import argparse
import asyncio
import dataclasses
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from studies import run_attribution_judge as shared

RESULTS_DIR = Path(__file__).with_name("results") / "attribution_judge_claude"
MODEL, PROVIDER, MAX_TURNS, TOOLS = "claude-opus-4-8", "claude-agent-sdk", 16, ("Bash",)
META = {"model": MODEL, "provider": PROVIDER, "max_turns": MAX_TURNS, "tools": list(TOOLS)}


def endpoint() -> dict[str, str]:
    """The endpoint variables for the CLI subprocess, read from this process's environment."""
    missing = [name for name in ("ANTHROPIC_BASE_URL", "ANTHROPIC_API_KEY") if not os.environ.get(name)]
    if missing:
        raise SystemExit(f"set {' and '.join(missing)} for this command; nothing is read from files")
    return {"ANTHROPIC_BASE_URL": os.environ["ANTHROPIC_BASE_URL"], "ANTHROPIC_API_KEY": os.environ["ANTHROPIC_API_KEY"]}


def options(workdir: Path, session_id: str | None, sdk=None):
    """Options of one turn: one model, Bash only, a turn cap, no user settings, and resume for the second turn."""
    if sdk is None:
        import claude_agent_sdk as sdk
    config_dir = workdir.parent / "claude-config"
    config_dir.mkdir(exist_ok=True)
    env = {**endpoint(), "CLAUDE_CONFIG_DIR": str(config_dir), "ANTHROPIC_MODEL": MODEL, "ANTHROPIC_SMALL_FAST_MODEL": MODEL,
           "ANTHROPIC_DEFAULT_HAIKU_MODEL": MODEL, "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1", "DISABLE_AUTOUPDATER": "1"}
    return sdk.ClaudeAgentOptions(model=MODEL, cwd=str(workdir), tools=list(TOOLS), allowed_tools=list(TOOLS),
                                  permission_mode="bypassPermissions", max_turns=MAX_TURNS, setting_sources=[],
                                  resume=session_id, env=env)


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


async def _collect(prompt: str, opts, sdk) -> list[dict]:
    return [as_event(message) async for message in sdk.query(prompt=prompt, options=opts)]


def claude_turn(prompt: str, workdir: Path, session_id: str | None, sdk=None) -> dict:
    """One turn through the Claude Agent SDK, in the shape ``run_attribution_judge.judge`` expects."""
    if sdk is None:
        import claude_agent_sdk as sdk
    started = time.monotonic()
    try:
        events = asyncio.run(_collect(prompt, options(workdir, session_id, sdk), sdk))
        error = None
    except Exception as exc:  # a failed turn is recorded, not retried
        events, error = [], f"{type(exc).__name__}: {exc}"
    result = next((e for e in reversed(events) if e["type"] == "ResultMessage"), {})
    return {"events": events + ([{"type": "error", "text": error}] if error else []), "final": result.get("result") or "",
            "session_id": result.get("session_id") or session_id, "exit_code": 1 if error or result.get("is_error") else 0,
            "seconds": round(time.monotonic() - started, 1), "commands": bash_commands(events),
            "turns": result.get("num_turns"), "stop": result.get("subtype") or error}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--score", action="store_true", help="score the saved outputs only")
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args(argv)
    if not args.score:
        endpoint()
        jobs = [(case, order) for case in sorted(p.name for p in shared.CASES_DIR.iterdir() if (p / "truth.json").is_file())
                for order in shared.ORDERS if not (RESULTS_DIR / case / order / "record.json").is_file()]
        with ThreadPoolExecutor(args.workers) as pool:
            for record in pool.map(lambda job: shared.judge(job[0], job[1], RESULTS_DIR / job[0] / job[1], claude_turn, META), jobs):
                print(record["case"], record["order"], record["comparison"]["verdict"], (record["attribution"] or {}).get("attribution"), flush=True)
    for row in shared.score_all(RESULTS_DIR):
        print(json.dumps(row))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
