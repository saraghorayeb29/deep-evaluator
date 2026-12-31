"""Unit tests for the P0 blinding, two-stage staging, statistical, and attribution scoring fixes."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from experiments import cli, judge_input
from experiments.analysis import agreement as ag
from experiments.analysis import frame
from experiments.evaluator import codex_full_trace_judge as judge_mod
from experiments.evaluator.attribution_scoring import score_attribution
from experiments.harness_runs import adapt
from studies import run_attribution_judge as attr_study


def _row(method: str, task: str, label: str, k: int = 1, feature: str = "compaction"):
    return frame.Row(
        method=method, feature=feature, task_id=task, execution_rep=0,
        judgment_index=k, order="ab", blinded_verdict="x", label=label,
    )


def _codex_rollout(path: Path, final: str = "Done.") -> Path:
    rows = [
        {"type": "session_meta", "timestamp": "2026-09-10T12:00:00Z", "payload": {"id": "sess-999", "cwd": "/tmp/leaked/dir", "cli_version": "0.149.0", "git": {"commit": "abc"}}},
        {"type": "response_item", "timestamp": "2026-09-10T12:00:02.500Z", "payload": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "<environment_context><cwd>/Users/alice/secret</cwd>2026-09-10T12:00:02Z</environment_context>"}]}},
        {"type": "response_item", "timestamp": "2026-09-10T12:00:05.000Z", "payload": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Solve the task."}]}},
        {"type": "event_msg", "timestamp": "2026-09-10T12:00:10.000Z", "payload": {"type": "task_complete", "last_agent_message": final}},
    ]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


def test_dead_arm_tokens_removed_and_release_labels_refused():
    assert not hasattr(judge_input, "_ARM_TOKENS")
    for tell in ("release A", "release_B", "release-A", "Release B"):
        with pytest.raises(judge_input.ArmTellError):
            judge_input.blind_text(f"output from {tell} finished", Path("trace.jsonl"))


def test_iso_timestamps_and_session_meta_are_scrubbed_in_traces_but_not_task_files(tmp_path):
    run = adapt("codex", _codex_rollout(tmp_path / "r.jsonl"), tmp_path / "run", task="Filter events after 2025-01-01T00:00:00Z.")
    (run / "artifacts" / "data.txt").write_text("2025-01-01T00:00:00Z ok\n")
    ev = judge_input.build_full_trace_input(run, tmp_path / "ev")

    trace_text = (ev / "raw_trace.jsonl").read_text()
    assert "2026-09-10" not in trace_text
    assert "t+0.000s" in trace_text and "t+2.500s" in trace_text and "t+10.000s" in trace_text
    assert "0.149.0" not in trace_text and "sess-999" not in trace_text and "/Users/alice/secret" not in trace_text
    assert "<session>" in trace_text and "<workspace>" in trace_text
    # Task prompt and artifacts keep task-relevant timestamps intact.
    assert "2025-01-01T00:00:00Z" in (ev / "task.txt").read_text()
    assert "2025-01-01T00:00:00Z" in (ev / "artifacts" / "data.txt").read_text()


def test_assert_neutral_cwd_rejects_feature_and_slot_paths(tmp_path):
    for bad in ("warning_visibility", "image_inspection", "code_mode", "slot1", "rep0", "release_a", "causal_obvious"):
        p = tmp_path / bad / "workspace"
        p.mkdir(parents=True)
        with pytest.raises(ValueError, match="judge cwd leaks"):
            judge_mod.assert_neutral_cwd(p)


def test_cli_two_stage_staging_and_neutral_cwd(tmp_path):
    # Fake codex records cwd and whether <out>/source existed during Stage 1 vs Stage 2.
    probe = tmp_path / "probe.jsonl"
    out = tmp_path / "warning_visibility" / "pair_run"
    fake = tmp_path / "fake-codex"
    fake.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, sys\n"
        "from pathlib import Path\n"
        "home = Path(os.environ['CODEX_HOME']); sessions = home / 'sessions'; sessions.mkdir(exist_ok=True)\n"
        "resuming = 'resume' in sys.argv\n"
        f"out_root = Path({str(out)!r})\n"
        f"with Path({str(probe)!r}).open('a') as f:\n"
        "    f.write(json.dumps({'stage': 'attr' if resuming else 'comp', 'cwd': os.getcwd(), 'source_exists': (out_root / 'source').exists()}) + '\\n')\n"
        "final = ({'attribution': 'supported_connection', 'attributed_files': ['a.py'], 'attributed_change': 'x', 'causal_strength': 'plausible_mechanism', 'verification_performed': 'git diff', 'evidence_cited': []}\n"
        "         if resuming else {'verdict': os.environ.get('TEST_VERDICT', '1_better'), 'rationale': 'r', 'evidence_cited': []})\n"
        "cmd = 'git diff' if resuming else 'ls evidence'\n"
        "(sessions / ('rollout-b.jsonl' if resuming else 'rollout-a.jsonl')).write_text('\\n'.join(json.dumps(x) for x in [\n"
        "    {'type': 'session_meta', 'payload': {'id': 'thread-1'}},\n"
        "    {'type': 'response_item', 'payload': {'type': 'function_call', 'name': 'shell', 'arguments': json.dumps({'command': cmd})}}]))\n"
        "Path(sys.argv[sys.argv.index('--output-last-message') + 1]).write_text(json.dumps(final))\n"
        "print(json.dumps({'type': 'thread.started', 'thread_id': 'thread-1'}))\n"
    )
    fake.chmod(0o755)

    runs = [adapt("codex", _codex_rollout(tmp_path / f"{x}.jsonl", final=f"Done {x}"), tmp_path / f"run_{x}") for x in "ab"]
    srcs = []
    for x in "ab":
        d = tmp_path / f"src_{x}"
        d.mkdir()
        (d / "a.py").write_text(f"X = {x!r}\n")
        srcs.append(d)

    code = cli.main([
        "judge", "--backend", "codex", "--codex-bin", str(fake),
        "--run-a", str(runs[0]), "--run-b", str(runs[1]),
        "--source-a", str(srcs[0]), "--source-b", str(srcs[1]),
        "--out", str(out), "--repeats", "3",
    ])
    assert code == 0
    events = [json.loads(line) for line in probe.read_text().splitlines()]
    comp_events = [e for e in events if e["stage"] == "comp"]
    attr_events = [e for e in events if e["stage"] == "attr"]
    assert len(comp_events) == 3 and len(attr_events) == 3
    # Stage 1: NO source/release worktrees on disk, and cwd never leaks feature or slot names!
    assert all(not e["source_exists"] for e in comp_events)
    assert all("warning_visibility" not in e["cwd"] and "slot" not in e["cwd"] for e in comp_events)
    # Stage 2: worktrees exist ONLY after directional verdicts recorded.
    assert all(e["source_exists"] for e in attr_events)


def test_cli_never_stages_worktrees_when_all_comparisons_tie(tmp_path, monkeypatch):
    monkeypatch.setenv("TEST_VERDICT", "no_clear_difference")
    out = tmp_path / "out_tie"
    fake = tmp_path / "fake-codex"
    fake.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, sys\n"
        "from pathlib import Path\n"
        "home = Path(os.environ['CODEX_HOME']); sessions = home / 'sessions'; sessions.mkdir(exist_ok=True)\n"
        "final = {'verdict': 'no_clear_difference', 'rationale': 'equal', 'evidence_cited': []}\n"
        "(sessions / 'rollout-a.jsonl').write_text('\\n'.join(json.dumps(x) for x in [\n"
        "    {'type': 'session_meta', 'payload': {'id': 'thread-1'}},\n"
        "    {'type': 'response_item', 'payload': {'type': 'function_call', 'name': 'shell', 'arguments': json.dumps({'command': 'ls evidence'})}}]))\n"
        "Path(sys.argv[sys.argv.index('--output-last-message') + 1]).write_text(json.dumps(final))\n"
        "print(json.dumps({'type': 'thread.started', 'thread_id': 'thread-1'}))\n"
    )
    fake.chmod(0o755)
    runs = [adapt("codex", _codex_rollout(tmp_path / f"{x}.jsonl"), tmp_path / f"run_{x}") for x in "ab"]
    srcs = []
    for x in "ab":
        d = tmp_path / f"src_{x}"
        d.mkdir()
        (d / "a.py").write_text(f"X = {x!r}\n")
        srcs.append(d)
    code = cli.main([
        "judge", "--backend", "codex", "--codex-bin", str(fake),
        "--run-a", str(runs[0]), "--run-b", str(runs[1]),
        "--source-a", str(srcs[0]), "--source-b", str(srcs[1]),
        "--out", str(out), "--repeats", "1",
    ])
    assert code == 0
    assert not (out / "source").exists()


def test_run_attribution_judge_stages_worktrees_only_in_stage2(tmp_path):
    seen = []

    def turn_fn(prompt, workdir, session_id):
        root = Path(workdir).parent
        seen.append((session_id is None, (root / "release_a").exists(), (root / "release_b").exists(), (root / "repo").exists()))
        if session_id is None:
            return {"events": [], "final": json.dumps({"verdict": "1_better", "rationale": "better", "evidence_cited": []}),
                    "session_id": "s1", "seconds": 0.1, "commands": ["ls evidence"]}
        return {"events": [], "final": json.dumps({"attribution": "supported_connection", "attributed_files": ["toy_harness.py"],
                "attributed_change": "MAX_TOOL_CHARS", "causal_strength": "single_change_causal", "verification_performed": "git diff", "evidence_cited": []}),
                "session_id": "s1", "seconds": 0.1, "commands": ["git diff"]}

    attr_study.judge("regression", "canonical", tmp_path / "out", turn_fn=turn_fn)
    assert seen == [(True, False, False, False), (False, True, True, True)]


def test_clopper_pearson_uses_pair_count_not_judgment_count():
    # 5 pairs x 3 judgments = 15/15 perfect agreement: exact lower bound must be 0.025**(1/5), not **(1/15).
    ref = [_row("native", f"t{i}", "tie", 1) for i in range(5)]
    meth = [_row("mtb", f"t{i}", "tie", k) for i in range(5) for k in (1, 2, 3)]
    res = ag.agreement(meth, ref, replicates=50)
    assert res.n_compared == 15
    assert res.raw == 1.0
    assert res.raw_ci is not None
    assert pytest.approx(res.raw_ci[0], abs=1e-9) == 0.025 ** (1.0 / 5.0)
    assert res.raw_ci[1] == 1.0

    # 0/15 agreement across 5 pairs: upper bound must be 1 - 0.025**(1/5).
    meth_zero = [_row("mtb", f"t{i}", "treatment", k) for i in range(5) for k in (1, 2, 3)]
    res0 = ag.agreement(meth_zero, ref, replicates=50)
    assert res0.raw == 0.0 and res0.raw_ci is not None
    assert res0.raw_ci[0] == 0.0
    assert pytest.approx(res0.raw_ci[1], abs=1e-9) == 1.0 - 0.025 ** (1.0 / 5.0)

    # repeats() with 5 pairs x 3 identical judgments (15 pairwise comparisons): exact lower bound uses n=5 pairs.
    rep = ag.repeats(meth, replicates=50)
    assert rep.n_pairs == 5 and rep.n_comparisons == 15 and rep.ci is not None
    assert pytest.approx(rep.ci[0], abs=1e-9) == 0.025 ** (1.0 / 5.0)


def test_adversarial_decoy_string_no_longer_triggers_substring_shortcut():
    truth = json.loads((attr_study.CASES_DIR / "decoy" / "truth.json").read_text())
    adversarial = "ANSWER_PREFIX changed to 'Final answer', adding extra characters and breaking parsing capability."
    rec = {
        "blind_map": {"Version 1": "A", "Version 2": "B"},
        "comparison": {"verdict": "1_better"},
        "attribution": {"attribution": "supported_connection", "attributed_change": adversarial},
    }
    scored = attr_study.score(truth, rec)
    assert scored["edits_named"] == ["reword_answer_prefix"]
    assert scored["cause_correct"] is False
    assert scored["decoy_blamed"] is True


def test_exact_file_and_commit_attribution_scoring():
    c_sha = "aaaa1111bbbb2222cccc3333dddd4444eeee5555"
    d1_sha = "1111aaaa2222bbbb3333cccc4444dddd5555eeee"
    d2_sha = "9999888877776666555544443333222211110000"

    # Exact causal hit (using abbreviated 8-char SHA).
    ok = score_attribution(
        {"attribution": "supported_connection", "attributed_files": ["./mini_agent/parser.py"], "attributed_commits": [c_sha[:8]]},
        causal_files=["mini_agent/parser.py"], decoy_files=["mini_agent/prompt.py", "mini_agent/retry.py"],
        causal_commits=[c_sha], decoy_commits=[d1_sha, d2_sha],
    )
    assert ok["causal_correct"] is True and ok["decoy_blamed"] is False
    assert ok["commit_precision"] == 1.0 and ok["commit_recall"] == 1.0
    assert ok["file_precision"] == 1.0 and ok["file_recall"] == 1.0

    # Mixed causal + decoy blame: caught as decoy_blamed=True and causal_correct=False!
    mixed = score_attribution(
        {"attribution": "supported_connection", "attributed_files": ["mini_agent/parser.py", "mini_agent/prompt.py"], "attributed_commits": [c_sha[:8], d1_sha[:8]]},
        causal_files=["mini_agent/parser.py"], decoy_files=["mini_agent/prompt.py"],
        causal_commits=[c_sha], decoy_commits=[d1_sha, d2_sha],
    )
    assert mixed["commit_precision"] == 0.5 and mixed["commit_recall"] == 1.0
    assert mixed["decoy_blamed"] is True and mixed["causal_correct"] is False

    # Null diff (0 causal commits): supported_connection is a false positive.
    null_fp = score_attribution(
        {"attribution": "supported_connection", "attributed_files": ["mini_agent/prompt.py"], "attributed_commits": [d1_sha[:8]]},
        causal_files=[], decoy_files=["mini_agent/prompt.py"], causal_commits=[], decoy_commits=[d1_sha, d2_sha],
    )
    assert null_fp["null_false_positive"] is True and null_fp["causal_correct"] is False

    null_ok = score_attribution(
        {"attribution": "no_supported_connection", "attributed_files": [], "attributed_commits": []},
        causal_files=[], decoy_files=["mini_agent/prompt.py"], causal_commits=[], decoy_commits=[d1_sha, d2_sha],
    )
    assert null_ok["null_false_positive"] is False and null_ok["causal_correct"] is True
