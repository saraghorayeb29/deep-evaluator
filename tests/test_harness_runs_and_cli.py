"""The run-directory contract, the three harness adapters, and the deep-evaluator command line. No model is called."""
import json
import os
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

from experiments import cli
from experiments.harness_runs import ContractError, adapt, check_pair, check_run

TASK = "Write the answer to answer.txt"


def write_jsonl(path: Path, rows: list) -> Path:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return path


def codex_rollout(path: Path, final: str = "Done.") -> Path:
    return write_jsonl(path, [
        {"type": "session_meta", "payload": {"id": "s1"}},
        {"type": "response_item", "payload": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "<environment_context>cwd</environment_context>"}]}},
        {"type": "response_item", "payload": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": TASK}]}},
        {"type": "response_item", "payload": {"type": "function_call", "name": "shell", "arguments": json.dumps({"command": ["bash", "-lc", "echo 4 > answer.txt"]})}},
        {"type": "event_msg", "payload": {"type": "task_complete", "last_agent_message": final}},
    ])


def claude_transcript(path: Path, final: bool = True) -> Path:
    rows = [
        {"type": "summary", "summary": "title"},
        {"type": "user", "message": {"role": "user", "content": TASK}},
        {"type": "assistant", "message": {"role": "assistant", "content": [{"type": "thinking", "thinking": "x", "signature": "s"}]}},
        {"type": "assistant", "message": {"role": "assistant", "content": [{"type": "tool_use", "id": "t", "name": "Bash", "input": {"command": "echo 4 > answer.txt"}}]}},
        {"type": "user", "message": {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t", "content": ""}]}},
    ]
    if final:
        rows.append({"type": "assistant", "message": {"role": "assistant", "content": [{"type": "text", "text": "Wrote 4."}]}})
    return write_jsonl(path, rows)


def claude_sdk_messages(path: Path) -> Path:
    return write_jsonl(path, [
        {"type": "SystemMessage", "subtype": "init", "data": {}},
        {"type": "AssistantMessage", "content": [{"block": "ToolUseBlock", "id": "t", "name": "Bash", "input": {"command": "ls"}}]},
        {"type": "AssistantMessage", "content": [{"block": "TextBlock", "text": "Wrote 4."}]},
        {"type": "ResultMessage", "subtype": "success", "is_error": False, "result": "Wrote 4.", "session_id": "s"},
    ])


def hermes_export(path: Path, sessions: int = 1) -> Path:
    return write_jsonl(path, [{
        "id": f"session-{n}", "system_prompt": "private", "billing_base_url": "http://endpoint.invalid", "messages": [
            {"role": "user", "content": TASK},
            {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "terminal", "arguments": "{\"command\": \"echo 4\"}"}}]},
            {"role": "tool", "content": "{\"output\": \"4\"}", "tool_name": "terminal"},
            {"role": "assistant", "content": "The answer is 4.", "finish_reason": "stop"},
        ]} for n in range(sessions)])


def test_codex_adapter_keeps_the_trace_verbatim_and_reads_task_and_final(tmp_path):
    trace = codex_rollout(tmp_path / "rollout.jsonl")
    artifacts = tmp_path / "work"
    artifacts.mkdir()
    (artifacts / "answer.txt").write_text("4\n")
    run = adapt("codex", trace, tmp_path / "run", artifacts=artifacts)
    record = json.loads((run / "run.json").read_text())
    assert (run / "raw_trace.jsonl").read_bytes() == trace.read_bytes()
    assert record["task_prompt"] == TASK and record["final_agent_message"] == "Done."
    assert record["completeness"] == {"ok": True, "reasons": []}
    assert (run / "artifacts" / "answer.txt").read_text() == "4\n"


@pytest.mark.parametrize("make", [claude_transcript, claude_sdk_messages])
def test_claude_adapter_reads_transcripts_and_sdk_messages(tmp_path, make):
    run = adapt("claude", make(tmp_path / "t.jsonl"), tmp_path / "run", task=TASK)
    record = json.loads((run / "run.json").read_text())
    assert record["final_agent_message"] == "Wrote 4." and record["completeness"]["ok"]
    assert (run / "raw_trace.jsonl").read_bytes() == (tmp_path / "t.jsonl").read_bytes()


def test_claude_adapter_counts_a_structured_output_answer_as_the_final_message(tmp_path):
    trace = claude_transcript(tmp_path / "t.jsonl", final=False)
    with trace.open("a") as handle:
        handle.write(json.dumps({"type": "assistant", "message": {"role": "assistant", "content": [
            {"type": "tool_use", "id": "so", "name": "StructuredOutput", "input": {"verdict": "1_better"}}]}}) + "\n")
        handle.write(json.dumps({"type": "user", "message": {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "so", "content": "Structured output provided successfully"}]}}) + "\n")
        handle.write(json.dumps({"type": "cost-state", "totalCostUSD": 0}) + "\n")
    record = json.loads((adapt("claude", trace, tmp_path / "run") / "run.json").read_text())
    assert record["final_agent_message"] == json.dumps({"verdict": "1_better"}) and record["completeness"]["ok"]


def test_claude_adapter_takes_the_task_from_the_first_user_message(tmp_path):
    run = adapt("claude", claude_transcript(tmp_path / "t.jsonl"), tmp_path / "run")
    assert json.loads((run / "run.json").read_text())["task_prompt"] == TASK


def test_a_truncated_trace_fails_the_contract_with_its_reason(tmp_path):
    with pytest.raises(ContractError, match="does not end with a final assistant message"):
        adapt("claude", claude_transcript(tmp_path / "t.jsonl", final=False), tmp_path / "run")


def test_hermes_adapter_writes_messages_without_the_session_header(tmp_path):
    run = adapt("hermes", hermes_export(tmp_path / "export.jsonl"), tmp_path / "run")
    raw = (run / "raw_trace.jsonl").read_text()
    assert len(raw.splitlines()) == 4 and "private" not in raw and "endpoint.invalid" not in raw
    record = json.loads((run / "run.json").read_text())
    assert record["task_prompt"] == TASK and record["final_agent_message"] == "The answer is 4."


def test_hermes_adapter_needs_a_session_id_when_the_export_holds_several(tmp_path):
    export = hermes_export(tmp_path / "export.jsonl", sessions=2)
    with pytest.raises(ContractError, match="found 2; pass --session-id"):
        adapt("hermes", export, tmp_path / "run")
    assert adapt("hermes", export, tmp_path / "run", session_id="session-1").is_dir()


def _inspect_sample(sample_id: str = "1", epoch: int = 1, error: dict | None = None) -> dict:
    sample = {
        "id": sample_id,
        "epoch": epoch,
        "input": TASK,
        "target": "SECRET_GROUND_TRUTH",
        "scores": {"match": {"value": "C", "answer": "4"}},
        "metadata": {"arm": "release_candidate"},
        "messages": [
            {"role": "user", "content": TASK},
            {"role": "assistant", "content": [{"type": "text", "text": "Checking files."}],
             "tool_calls": [{"id": "c1", "function": "bash", "arguments": {"cmd": "echo 4 > answer.txt"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": ""},
            {"role": "assistant", "content": "The answer is 4."},
        ],
        "output": {"completion": "The answer is 4."},
    }
    if error is not None:
        sample["error"] = error
    return sample


def inspect_eval_archive(path: Path, samples: list[dict]) -> Path:
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("header.json", json.dumps({"eval": {"model": "secret-release-name"}}))
        for sample in samples:
            archive.writestr(f"samples/{sample['id']}_epoch_{sample['epoch']}.json", json.dumps(sample))
    return path


def test_inspect_adapter_reads_eval_archive_and_strips_scores_and_headers(tmp_path):
    log = inspect_eval_archive(tmp_path / "run.eval", [_inspect_sample("1", 1)])
    run = adapt("inspect", log, tmp_path / "run")
    raw = (run / "raw_trace.jsonl").read_text()
    assert len(raw.splitlines()) == 4
    for leaked in ("SECRET_GROUND_TRUTH", "secret-release-name", "release_candidate", "scores"):
        assert leaked not in raw
    record = json.loads((run / "run.json").read_text())
    assert record["task_prompt"] == TASK
    assert record["final_agent_message"] == "The answer is 4."
    assert record["completeness"] == {"ok": True, "reasons": []}


def test_inspect_adapter_reads_json_log_and_selects_by_sample_id_and_epoch(tmp_path):
    log = tmp_path / "log.json"
    log.write_text(json.dumps({
        "eval": {"model": "secret-release-name"},
        "samples": [_inspect_sample("1", 1), _inspect_sample("1", 2), _inspect_sample("2", 1)],
    }))
    with pytest.raises(ContractError, match="found 3; pass --sample-id"):
        adapt("inspect", log, tmp_path / "run_all")
    with pytest.raises(ContractError, match="found 2; pass --sample-id and --epoch"):
        adapt("inspect", log, tmp_path / "run_id", sample_id="1")
    out = adapt("inspect", log, tmp_path / "run_ok", sample_id="1", epoch=2)
    assert json.loads((out / "run.json").read_text())["final_agent_message"] == "The answer is 4."


def test_inspect_adapter_rejects_errored_sample_and_works_via_cli(tmp_path):
    bad = inspect_eval_archive(tmp_path / "bad.eval", [_inspect_sample("1", 1, error={"message": "timeout"})])
    with pytest.raises(ContractError, match="execution error"):
        adapt("inspect", bad, tmp_path / "run_bad")
    good = inspect_eval_archive(tmp_path / "good.eval", [_inspect_sample("7", 1)])
    out_dir = tmp_path / "cli_run"
    assert cli.main(["adapt", "inspect", str(good), str(out_dir), "--sample-id", "7", "--epoch", "1"]) == 0
    assert cli.main(["check", str(out_dir)]) == 0


def test_the_same_task_gives_the_same_task_id_across_harnesses(tmp_path):
    a = adapt("codex", codex_rollout(tmp_path / "a.jsonl"), tmp_path / "a")
    b = adapt("hermes", hermes_export(tmp_path / "b.jsonl"), tmp_path / "b")
    check_pair(a, b)


def test_contract_refuses_a_score_in_the_artifacts_and_a_missing_run_json(tmp_path):
    run = adapt("codex", codex_rollout(tmp_path / "r.jsonl"), tmp_path / "run")
    (run / "artifacts" / "benchmark_result.json").write_text("{\"score\": 1}")
    with pytest.raises(ContractError, match="forbidden provenance file"):
        check_run(run)
    with pytest.raises(ContractError, match="run.json is not readable"):
        check_run(tmp_path)


def test_contract_refuses_a_pair_with_different_tasks(tmp_path):
    a = adapt("codex", codex_rollout(tmp_path / "a.jsonl"), tmp_path / "a")
    b = adapt("hermes", hermes_export(tmp_path / "b.jsonl"), tmp_path / "b", task="another task", task_id=json.loads((a / "run.json").read_text())["task_id"])
    with pytest.raises(ContractError, match="task_prompt differs"):
        check_pair(a, b)


def test_check_command_rejects_custom_forbidden_pattern(tmp_path):
    run = adapt("codex", codex_rollout(tmp_path / "r.jsonl", final="Built with internal-branch-v9."), tmp_path / "run")
    assert cli.main(["check", str(run)]) == 0
    assert cli.main(["check", str(run), "--forbidden-pattern", r"internal-branch-v\d+"]) == 3


def test_orders_are_two_to_one_and_seeded():
    assert cli.orders(1) == ["ab"]
    assert sorted(cli.orders(3)) == ["ab", "ab", "ba"] and cli.orders(3) == cli.orders(3)


def test_majority_needs_two_of_three_substantive_labels():
    assert cli.majority(["A_better", "A_better", "B_better"]) == "A_better"
    assert cli.majority(["A_better", "indeterminate", "error"]) == "no_consensus"
    assert cli.majority(["no_clear_difference", "error", "no_clear_difference"]) == "no_clear_difference"
    assert cli.majority(["B_better"]) == "B_better"


def test_release_label_undoes_the_blinding():
    assert cli.release_label("1_better", {"Version 1": "B", "Version 2": "A"}) == "B_better"
    assert cli.release_label("2_better", {"Version 1": "B", "Version 2": "A"}) == "A_better"
    assert cli.release_label("no_clear_difference", {}) == "no_clear_difference"


FAKE_CODEX = """#!/usr/bin/env python3
import json, os, sys
from pathlib import Path
home = Path(os.environ['CODEX_HOME']); sessions = home / 'sessions'; sessions.mkdir(exist_ok=True)
resuming = 'resume' in sys.argv
final = ({'attribution': 'supported_connection', 'attributed_files': ['answer.py'], 'attributed_change': 'c', 'causal_strength': 'plausible_mechanism', 'verification_performed': 'git diff', 'evidence_cited': []}
         if resuming else {'verdict': '1_better', 'rationale': 'r', 'evidence_cited': []})
command = 'git diff' if resuming else 'ls evidence'
(sessions / ('rollout-b.jsonl' if resuming else 'rollout-a.jsonl')).write_text('\\n'.join(json.dumps(x) for x in [
    {'type': 'session_meta', 'payload': {'id': 'thread-1'}},
    {'type': 'response_item', 'payload': {'type': 'function_call', 'name': 'shell', 'arguments': json.dumps({'command': command})}}]))
Path(sys.argv[sys.argv.index('--output-last-message') + 1]).write_text(json.dumps(final))
print(json.dumps({'type': 'thread.started', 'thread_id': 'thread-1'}))
"""


def test_judge_command_runs_three_judgments_from_source_trees_and_writes_a_summary(tmp_path, capsys):
    fake = tmp_path / "codex"
    fake.write_text(FAKE_CODEX)
    fake.chmod(0o755)
    runs = [adapt("codex", codex_rollout(tmp_path / f"{x}.jsonl", final=f"Done {x}."), tmp_path / f"run_{x}") for x in "ab"]
    sources = []
    for x in "ab":
        (tmp_path / f"src_{x}").mkdir()
        (tmp_path / f"src_{x}" / "answer.py").write_text(f"VALUE = {x!r}\n")
        sources.append(tmp_path / f"src_{x}")
    code = cli.main(["judge", "--backend", "codex", "--codex-bin", str(fake), "--run-a", str(runs[0]), "--run-b", str(runs[1]),
                     "--source-a", str(sources[0]), "--source-b", str(sources[1]), "--out", str(tmp_path / "out")])
    assert code == 0
    summary = json.loads((tmp_path / "out" / "summary.json").read_text())
    assert [row["order"] for row in summary["judgments"]] == cli.orders(3)
    # "1_better" maps to whichever release was shown first, so the 2:1 orders give A twice and B once, or the reverse.
    labels = sorted(row["label"] for row in summary["judgments"])
    assert labels in (["A_better", "A_better", "B_better"], ["A_better", "B_better", "B_better"])
    assert summary["majority"] == max(set(labels), key=labels.count)
    assert all(row["attribution"] == "supported_connection" for row in summary["judgments"])
    for slot in (1, 2, 3):
        assert (tmp_path / "out" / f"slot{slot}" / "comparison_verdict.json").is_file()
        assert (tmp_path / "out" / f"slot{slot}" / "codex_home" / "config.toml").is_file()
    assert "majority=" in capsys.readouterr().out


def test_judge_command_refuses_a_run_outside_the_contract_before_any_model_call(tmp_path, capsys):
    run = adapt("codex", codex_rollout(tmp_path / "a.jsonl"), tmp_path / "run_a")
    (tmp_path / "run_b").mkdir()
    code = cli.main(["judge", "--backend", "claude", "--run-a", str(run), "--run-b", str(tmp_path / "run_b"),
                     "--source-a", str(tmp_path), "--source-b", str(tmp_path), "--out", str(tmp_path / "out")])
    assert code == 3
    assert "cannot_judge, model not called" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_console_script_is_registered():
    text = (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text()
    assert 'deep-evaluator = "experiments.cli:main"' in text
