"""Tests for the Claude Agent SDK backend of the attribution judge. A fake SDK stands in, so no model is called."""
import json
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from studies import run_attribution_judge as shared
from studies import run_attribution_judge_claude as claude


@dataclass
class ClaudeAgentOptions:
    model: str = ""
    cwd: str = ""
    tools: list = field(default_factory=list)
    allowed_tools: list = field(default_factory=list)
    permission_mode: str = ""
    max_turns: int = 0
    setting_sources: list = field(default_factory=list)
    resume: str | None = None
    env: dict = field(default_factory=dict)


@dataclass
class ToolUseBlock:
    id: str
    name: str
    input: dict


@dataclass
class TextBlock:
    text: str


@dataclass
class AssistantMessage:
    content: list
    model: str = "claude-opus-4-8"


@dataclass
class ResultMessage:
    subtype: str
    is_error: bool
    num_turns: int
    session_id: str
    result: str


class FakeSDK:
    """Replays one scripted conversation per call and keeps the options it was given."""

    ClaudeAgentOptions = ClaudeAgentOptions

    def __init__(self, scripts):
        self.scripts, self.calls = list(scripts), []

    def query(self, prompt, options):
        self.calls.append((prompt, options))
        messages = self.scripts.pop(0)

        async def stream():
            for message in messages:
                yield message
        return stream()


@pytest.fixture
def endpoint_env(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://endpoint.invalid:4000")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test-key-not-real")


def test_options_fix_the_model_the_tool_and_the_turn_cap(tmp_path, endpoint_env):
    workdir = tmp_path / "workspace"
    workdir.mkdir()
    first = claude.options(workdir, None, FakeSDK([]))
    second = claude.options(workdir, "session-1", FakeSDK([]))
    assert (first.model, first.tools, first.allowed_tools, first.max_turns) == ("claude-opus-4-8", ["Bash"], ["Bash"], 16)
    assert first.setting_sources == [] and first.permission_mode == "bypassPermissions" and first.cwd == str(workdir)
    assert first.resume is None and second.resume == "session-1"
    assert first.env["ANTHROPIC_BASE_URL"] == "http://endpoint.invalid:4000" and first.env["CLAUDE_CONFIG_DIR"] == str(tmp_path / "claude-config")


def test_a_missing_endpoint_stops_before_any_call(tmp_path, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_BASE_URL", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(SystemExit):
        claude.options(tmp_path, None, FakeSDK([]))


def test_turn_reads_the_commands_the_answer_and_the_session(tmp_path, endpoint_env):
    (tmp_path / "workspace").mkdir()
    sdk = FakeSDK([[AssistantMessage([TextBlock("looking"), ToolUseBlock("t1", "Bash", {"command": "git diff --stat"})]),
                    ResultMessage("success", False, 3, "session-9", '{"verdict": "1_better"}')]])
    turn = claude.claude_turn("prompt", tmp_path / "workspace", None, sdk)
    assert turn["commands"] == ["git diff --stat"] and turn["final"] == '{"verdict": "1_better"}'
    assert (turn["session_id"], turn["exit_code"], turn["turns"], turn["stop"]) == ("session-9", 0, 3, "success")
    assert [event["type"] for event in turn["events"]] == ["AssistantMessage", "ResultMessage"]


def test_a_turn_that_hits_the_cap_is_an_error_with_no_answer(tmp_path, endpoint_env):
    (tmp_path / "workspace").mkdir()
    sdk = FakeSDK([[ResultMessage("error_max_turns", True, 16, "session-2", "")]])
    turn = claude.claude_turn("prompt", tmp_path / "workspace", None, sdk)
    assert (turn["final"], turn["exit_code"], turn["stop"]) == ("", 1, "error_max_turns")


def verdict(version: str) -> str:
    return json.dumps({"verdict": f"{version}_better", "rationale": "fewer correct answers", "evidence_cited": ["answers.json"]})


def attribution(change: str) -> str:
    return json.dumps({"attribution": "supported_connection", "attributed_change": change, "attributed_files": ["toy_harness.py"],
                       "causal_strength": "single_change_causal", "rationale": "the diff", "evidence_cited": ["git diff"]})


def test_judge_runs_both_turns_in_one_session_and_scores_with_the_shared_scorer(tmp_path, endpoint_env, monkeypatch):
    def turn_fn(prompt, workdir, session_id):
        if session_id is None:
            assert Path(workdir, "evidence", "version_1", "raw_trace.jsonl").is_file()
            sdk = FakeSDK([[AssistantMessage([ToolUseBlock("t", "Bash", {"command": "ls evidence"})]),
                            ResultMessage("success", False, 2, "s-1", verdict("1"))]])
        else:
            sdk = FakeSDK([[AssistantMessage([ToolUseBlock("t", "Bash", {"command": "git -C ../release_a diff HEAD ../release_b"})]),
                            ResultMessage("success", False, 2, "s-1", attribution("MAX_TOOL_CHARS truncation"))]])
        return claude.claude_turn(prompt, workdir, session_id, sdk)

    record = shared.judge("regression", "canonical", tmp_path / "out", turn_fn, claude.META)
    assert record["model"] == "claude-opus-4-8" and record["provider"] == "claude-agent-sdk" and record["max_turns"] == 16
    assert record["comparison"]["session_id"] == "s-1" and record["attribution"]["used_git"] is True
    saved = "".join(path.read_text() for path in (tmp_path / "out").iterdir())
    assert "endpoint.invalid" not in saved and "test-key-not-real" not in saved
    truth = json.loads((shared.CASES_DIR / "regression" / "truth.json").read_text())
    scored = shared.score(truth, record)
    assert scored["cause_correct"] is True and scored["winner_correct"] == (record["blind_map"]["Version 1"] == "A")


def test_saved_text_hides_the_endpoint_and_the_key(endpoint_env):
    assert shared._scrub("calling http://endpoint.invalid:4000/v1/messages with test-key-not-real") == "calling <endpoint>/v1/messages with <key>"


def test_results_go_to_their_own_folder():
    assert claude.RESULTS_DIR.name == "attribution_judge_claude" and claude.RESULTS_DIR != shared.RESULTS_DIR


def test_thinking_signatures_are_removed_and_nothing_else():
    event = {"type": "AssistantMessage", "content": [{"block": "ThinkingBlock", "thinking": "plan", "signature": "opaque"}, {"block": "TextBlock", "text": "answer"}]}
    assert claude.drop_signatures(event)["content"] == [{"block": "ThinkingBlock", "thinking": "plan", "signature": "<removed>"}, {"block": "TextBlock", "text": "answer"}]
