"""The two backends run the same method: same prompts, same checks, same output layout. No model is called.

The Codex backend runs a fake ``codex`` script; the Claude backend runs a fake ``claude_agent_sdk``.
"""
import json
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import pytest

import experiments.evaluator.codex_full_trace_judge as JUDGE
from experiments.evaluator.claude_backend import ClaudeBackend

COMPARISON = {"verdict": "2_better", "rationale": "Version 2 completed the task.", "evidence_cited": ["evidence/version_2/raw_trace.jsonl:3"]}
ATTRIBUTION = {"attribution": "supported_connection", "attributed_files": ["value.txt"], "attributed_change": "value changed",
               "causal_strength": "plausible_mechanism", "verification_performed": "git diff", "evidence_cited": ["value.txt:1"]}

FAKE_CODEX = """#!/usr/bin/env python3
import json, os, sys
from pathlib import Path
home = Path(os.environ['CODEX_HOME']); sessions = home / 'sessions' / '2026' / '12' / '22'; sessions.mkdir(parents=True, exist_ok=True)
resuming = 'resume' in sys.argv
(home / 'prompts.log').open('a').write(json.dumps(sys.argv[-1]) + '\\n')
final = json.loads(os.environ['FAKE_ATTRIBUTION' if resuming else 'FAKE_COMPARISON'])
command = os.environ['FAKE_GIT_COMMAND'] if resuming else 'find evidence -type f'
name = 'rollout-attribution.jsonl' if resuming else 'rollout-comparison.jsonl'
events = [{'type': 'session_meta', 'payload': {'id': 'thread-1'}},
          {'type': 'response_item', 'payload': {'type': 'custom_tool_call', 'name': 'exec', 'input': json.dumps({'cmd': command})}}]
(sessions / name).write_text('\\n'.join(json.dumps(x) for x in events))
Path(sys.argv[sys.argv.index('--output-last-message') + 1]).write_text(json.dumps(final))
print(json.dumps({'type': 'thread.started', 'thread_id': 'thread-1'}))
"""


class Options:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


@dataclass
class ToolUseBlock:
    id: str
    name: str
    input: dict


@dataclass
class ThinkingBlock:
    thinking: str
    signature: str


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
    structured_output: dict | None = None
    usage: dict = field(default_factory=dict)


class FakeSDK:
    """One scripted turn per call; writes the session transcript where Claude Code would, and keeps the options."""

    ClaudeAgentOptions = Options

    def __init__(self, git_command="git -C /w diff HEAD~1 HEAD", session="sess-1", resumed_session=None):
        self.calls, self.git_command, self.session, self.resumed_session = [], git_command, session, resumed_session

    def query(self, prompt, options):
        self.calls.append((prompt, options))
        resuming = options.resume is not None
        session = (self.resumed_session or options.resume) if resuming else self.session
        final = ATTRIBUTION if resuming else COMPARISON
        command = self.git_command if resuming else "find evidence -type f"
        project = Path(options.env["CLAUDE_CONFIG_DIR"]) / "projects" / "-work"
        project.mkdir(parents=True, exist_ok=True)
        with (project / f"{session}.jsonl").open("a") as transcript:
            transcript.write(json.dumps({"type": "assistant", "sessionId": session, "message": {"role": "assistant", "content": [
                {"type": "thinking", "thinking": "look", "signature": "SIGNATURE"},
                {"type": "tool_use", "name": "Bash", "input": {"command": command}}]}}) + "\n")
        options.stderr(f"connected to {options.env['ANTHROPIC_BASE_URL']}")

        async def messages():
            yield AssistantMessage([ThinkingBlock("look", "SIGNATURE"), ToolUseBlock("t1", "Bash", {"command": command})])
            yield ResultMessage("success", False, 2, session, json.dumps(final), structured_output=final)
        return messages()


@pytest.fixture
def worktrees(tmp_path):
    repository = tmp_path / "repository"
    repository.mkdir()
    git = lambda *a: subprocess.run(["git", *a], cwd=repository, check=True, capture_output=True, text=True).stdout.strip()
    git("init", "-q")
    git("config", "user.email", "t@example.com")
    git("config", "user.name", "T")
    (repository / "value.txt").write_text("A\n")
    git("add", "value.txt")
    git("commit", "-q", "-m", "A")
    commit_a = git("rev-parse", "HEAD")
    (repository / "value.txt").write_text("B\n")
    git("commit", "-qam", "B")
    worktree_a = tmp_path / "worktree-a"
    git("worktree", "add", "-q", "--detach", str(worktree_a), commit_a)
    return worktree_a, repository


@pytest.fixture(autouse=True)
def endpoint(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://gateway.invalid:4000")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "secret-key-value")
    monkeypatch.setenv("FAKE_COMPARISON", json.dumps(COMPARISON))
    monkeypatch.setenv("FAKE_ATTRIBUTION", json.dumps(ATTRIBUTION))
    monkeypatch.setenv("FAKE_GIT_COMMAND", "git -C /w diff HEAD~1 HEAD")


def review(backend, root: Path, worktrees, **kwargs):
    workdir = root / "workdir"
    workdir.mkdir(parents=True)
    return JUDGE.run_review(backend, "test-model", workdir, root / "out" / backend.home_name, JUDGE.build_prompt(), root / "out",
                            worktrees[0], worktrees[1], {"Version 1": "A", "Version 2": "B"}, timeout=30, **kwargs)


def codex_backend(tmp_path):
    fake = tmp_path / "fake-codex"
    fake.write_text(FAKE_CODEX)
    fake.chmod(0o755)
    return JUDGE.CodexBackend(fake)


def layout(out: Path, home_name: str) -> list[str]:
    return sorted(p.name for p in out.iterdir() if p.name != home_name)


def test_both_backends_receive_byte_identical_prompts_and_write_the_same_layout(tmp_path, worktrees):
    codex, claude_sdk = codex_backend(tmp_path), FakeSDK()
    codex_result = review(codex, tmp_path / "codex", worktrees)
    claude_result = review(ClaudeBackend(sdk=claude_sdk), tmp_path / "claude", worktrees)

    codex_prompts = [json.loads(line) for line in (tmp_path / "codex" / "out" / "codex_home" / "prompts.log").read_text().splitlines()]
    claude_prompts = [prompt for prompt, _ in claude_sdk.calls]
    assert len(codex_prompts) == 2
    assert [p.encode() for p in codex_prompts] == [p.encode() for p in claude_prompts]
    assert codex_prompts[0] == JUDGE.build_prompt()
    for name in ("comparison_prompt.txt", "attribution_prompt.txt"):
        assert (tmp_path / "codex" / "out" / name).read_bytes() == (tmp_path / "claude" / "out" / name).read_bytes()

    assert layout(tmp_path / "codex" / "out", "codex_home") == layout(tmp_path / "claude" / "out", "claude_home") == [
        "attribution_prompt.txt", "attribution_raw.jsonl", "attribution_stderr.log", "attribution_trace.jsonl", "attribution_verdict.json",
        "comparison_prompt.txt", "comparison_raw.jsonl", "comparison_stderr.log", "comparison_trace.jsonl", "comparison_verdict.json"]
    for result in (codex_result, claude_result):
        assert result["comparison"]["verdict"] == "2_better"
        assert result["attribution"]["attribution"] == "supported_connection"
        assert result["attribution"]["session_id"] == result["comparison"]["session_id"]
    for name in ("comparison_verdict.json", "attribution_verdict.json"):
        assert json.loads((tmp_path / "codex" / "out" / name).read_text()) == json.loads((tmp_path / "claude" / "out" / name).read_text())


def test_claude_resumes_the_comparison_session_with_the_codex_schemas_and_bash_only(tmp_path, worktrees):
    sdk = FakeSDK()
    review(ClaudeBackend(sdk=sdk), tmp_path, worktrees)
    (_, first), (_, second) = sdk.calls
    assert first.resume is None and second.resume == "sess-1"
    assert first.output_format == {"type": "json_schema", "schema": json.loads((JUDGE.SCHEMAS / "comparison.json").read_text())}
    assert second.output_format["schema"] == json.loads((JUDGE.SCHEMAS / "attribution.json").read_text())
    assert first.tools == first.allowed_tools == ["Bash"] and first.setting_sources == []
    assert first.model == "test-model" and first.env["CLAUDE_CONFIG_DIR"] == str((tmp_path / "out" / "claude_home").resolve())


def test_claude_saved_text_hides_endpoint_key_and_thinking_signatures(tmp_path, worktrees):
    review(ClaudeBackend(sdk=FakeSDK()), tmp_path, worktrees)
    saved = "".join(p.read_text() for p in (tmp_path / "out").iterdir() if p.is_file())
    assert "gateway.invalid" not in saved and "secret-key-value" not in saved and "SIGNATURE" not in saved
    assert "<endpoint>" in (tmp_path / "out" / "comparison_stderr.log").read_text()
    assert "<removed>" in (tmp_path / "out" / "comparison_trace.jsonl").read_text()


@pytest.mark.parametrize("make", ["codex", "claude"])
def test_attribution_without_git_is_an_error_on_both_backends(tmp_path, worktrees, monkeypatch, make):
    monkeypatch.setenv("FAKE_GIT_COMMAND", "cat value.txt")
    backend = codex_backend(tmp_path) if make == "codex" else ClaudeBackend(sdk=FakeSDK(git_command="cat value.txt"))
    result = review(backend, tmp_path / make, worktrees)
    assert result["attribution"]["attribution"] == "error"
    assert result["attribution"]["reason"] == "attribution returned without Git tool-use evidence"


def test_claude_refuses_a_resumed_turn_in_another_session(tmp_path, worktrees):
    result = review(ClaudeBackend(sdk=FakeSDK(resumed_session="sess-2")), tmp_path, worktrees)
    assert result["attribution"]["attribution"] == "error"
    assert "changed from sess-1 to sess-2" in result["attribution"]["reason"]


def test_claude_needs_an_endpoint_from_the_environment(tmp_path, worktrees, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    with pytest.raises(RuntimeError, match="ANTHROPIC_BASE_URL and ANTHROPIC_API_KEY or ANTHROPIC_AUTH_TOKEN"):
        review(ClaudeBackend(sdk=FakeSDK()), tmp_path, worktrees)


def test_make_backend_names_and_codex_path():
    assert JUDGE.make_backend("claude").name == "claude"
    assert JUDGE.make_backend("codex", "python3").name == "codex"
    assert JUDGE.make_backend("python3").codex_bin.is_file()  # a binary path still means Codex, as before


def test_a_placeholder_key_is_not_scrubbed_out_of_answers(monkeypatch):
    from experiments.evaluator.claude_backend import scrub
    monkeypatch.setenv("ANTHROPIC_API_KEY", "none")
    assert scrub('{"causal_strength": "none"} http://gateway.invalid:4000/v1') == '{"causal_strength": "none"} <endpoint>/v1'
