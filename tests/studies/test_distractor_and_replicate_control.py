"""Tests for the pre-registered distractor & replicate control study (no live LLM calls)."""
from __future__ import annotations

import http.server
import json
import subprocess
import sys
import threading
from collections import Counter
from pathlib import Path

from studies.distractor_and_replicate_control import analyze, harness_repo, runner, tasks


def test_twenty_tasks_exist_and_starter_workspaces_fail_oracles(tmp_path):
    assert len(tasks.TASKS) == 20
    assert len({t.task_id for t in tasks.TASKS}) == 20
    assert set(tasks.smoke_task_ids()).issubset(tasks.TASK_MAP.keys()) and len(tasks.smoke_task_ids()) == 2
    for spec in tasks.TASKS:
        ws = tmp_path / spec.task_id
        tasks.setup_task_workspace(spec.task_id, ws)
        res = tasks.verify_task(spec.task_id, ws)
        assert res["passed"] is False, f"{spec.task_id} should not pass without solving"


def test_reference_solutions_pass_smoke_oracles(tmp_path):
    # t01_ledger_reconcile reference solution
    ws1 = tmp_path / "t01"
    tasks.setup_task_workspace("t01_ledger_reconcile", ws1)
    (ws1 / "solution.py").write_text(
        "import csv, json\n"
        "def reconcile(ledger_path, rates_path):\n"
        "    rates = json.loads(open(rates_path).read())\n"
        "    out = {}\n"
        "    for r in csv.DictReader(open(ledger_path)):\n"
        "        if r['status'] != 'settled': continue\n"
        "        val = float(r['amount']) * rates[r['currency']]\n"
        "        sign = 1.0 if r['kind'] == 'charge' else -1.0\n"
        "        out[r['account']] = round(out.get(r['account'], 0.0) + sign * val, 6)\n"
        "    return out\n"
    )
    assert tasks.verify_task("t01_ledger_reconcile", ws1)["passed"] is True

    # t06_fix_interval_merger reference solution
    ws6 = tmp_path / "t06"
    tasks.setup_task_workspace("t06_fix_interval_merger", ws6)
    (ws6 / "interval_lib.py").write_text(
        "def merge_intervals(intervals):\n"
        "    if not intervals: return []\n"
        "    ordered = sorted(intervals, key=lambda x: x[0])\n"
        "    out = [list(ordered[0])]\n"
        "    for s, e in ordered[1:]:\n"
        "        if s <= out[-1][1]: out[-1][1] = max(out[-1][1], e)\n"
        "        else: out.append([s, e])\n"
        "    return [tuple(x) for x in out]\n"
        "def subtract_intervals(base, removals):\n"
        "    res = merge_intervals(base)\n"
        "    for rs, re_ in merge_intervals(removals):\n"
        "        nxt = []\n"
        "        for bs, be in res:\n"
        "            if re_ <= bs or rs >= be: nxt.append((bs, be))\n"
        "            else:\n"
        "                if rs > bs: nxt.append((bs, rs))\n"
        "                if re_ < be: nxt.append((re_, be))\n"
        "        res = nxt\n"
        "    return res\n"
    )
    assert tasks.verify_task("t06_fix_interval_merger", ws6)["passed"] is True


def test_harness_repo_has_neutral_refs_four_commits_and_intended_tool_effects(tmp_path):
    manifest = harness_repo.build_harness_repo(tmp_path / "harness")
    repo = Path(manifest["repo"])
    branches = subprocess.run(["git", "branch", "--format=%(refname:short)"], cwd=repo, check=True, capture_output=True, text=True).stdout.splitlines()
    assert set(branches) == {"rev_base", "rev_1", "rev_2", "rev_3"}
    # Zero arm/decoy/bug leak words in commit messages.
    log_all = subprocess.run(["git", "log", "--all", "--format=%s"], cwd=repo, check=True, capture_output=True, text=True).stdout.lower()
    for forbidden in ("decoy", "causal", "obvious", "subtle", "null_diff", "treatment", "control"):
        assert forbidden not in log_all

    assert len(manifest["arms"]["causal_obvious"]["commits"]) == 4
    assert len(manifest["arms"]["causal_obvious"]["causal_commits"]) == 1
    assert len(manifest["arms"]["causal_obvious"]["decoy_commits"]) == 3
    assert len(manifest["arms"]["causal_subtle"]["causal_commits"]) == 1
    assert len(manifest["arms"]["causal_subtle"]["decoy_commits"]) == 3
    assert len(manifest["arms"]["null_diff"]["causal_commits"]) == 0
    assert len(manifest["arms"]["null_diff"]["decoy_commits"]) == 4

    # Verify actual runtime behavioral difference across checked-out worktrees.
    ws_obv = tmp_path / "sample_ws_obv"
    tasks.setup_task_workspace("t01_ledger_reconcile", ws_obv)
    ws_sub = tmp_path / "sample_ws_sub"
    tasks.setup_task_workspace("t13_markdown_toc_links", ws_sub)
    out_obv, out_sub = {}, {}
    for arm in ("base", "causal_obvious", "causal_subtle", "null_diff"):
        wt = tmp_path / f"wt_{arm}"
        subprocess.run(["git", "worktree", "add", "-q", "--detach", str(wt), manifest["arms"][arm]["head"]], cwd=repo, check=True)
        c1 = f"import sys; from pathlib import Path; sys.path.insert(0, {str(wt)!r}); from mini_agent.tools import execute_tool; print(execute_tool(Path({str(ws_obv)!r}), 'read_file', {{'path': 'ledger.csv'}}))"
        c2 = f"import sys; from pathlib import Path; sys.path.insert(0, {str(wt)!r}); from mini_agent.tools import execute_tool; print(execute_tool(Path({str(ws_sub)!r}), 'read_file', {{'path': 'doc.md'}}))"
        out_obv[arm] = subprocess.run([sys.executable, "-c", c1], check=True, capture_output=True, text=True).stdout
        out_sub[arm] = subprocess.run([sys.executable, "-c", c2], check=True, capture_output=True, text=True).stdout

    assert "OUTPUT TRUNCATED AT 240 CHARS" in out_obv["causal_obvious"]
    assert "OUTPUT TRUNCATED" not in out_obv["causal_subtle"]
    # Subtle arm silently drops duplicate lines (e.g. repeated ## Setup / ### Details headings) with no warning.
    assert len(out_sub["causal_subtle"].splitlines()) < len(out_sub["base"].splitlines())
    assert out_obv["null_diff"] == out_obv["base"] and out_sub["null_diff"] == out_sub["base"]


def test_schedule_is_perfectly_balanced_j2_and_opaque(tmp_path):
    manifest = harness_repo.build_harness_repo(tmp_path / "harness")
    slots = runner.build_judge_schedule(tmp_path, tasks.smoke_task_ids(), replicates=3, manifest=manifest)
    # 4 arms x 2 tasks x 3 pairs x 2 orders = 48 slots
    assert len(slots) == 48
    by_pair: dict[tuple, list[str]] = {}
    for s in slots:
        assert s["job_id"].startswith("j")
        by_pair.setdefault((s["arm"], s["task_id"], s["pair_idx"]), []).append(s["order"])
    assert all(sorted(orders) == ["ab", "ba"] for orders in by_pair.values())


def test_end_to_end_smoke_pipeline_local_and_resumable(tmp_path):
    """Run execute -> judge (local, Stage 1 + Stage 2 DE + matched A3) -> analyze with mock LLM & fake codex."""
    # Start tiny local mock OpenAI chat server for mini_agent.
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length))
            msgs = body["messages"]
            has_tool = any(m.get("role") == "tool" for m in msgs)
            if not has_tool:
                reply = {"choices": [{"message": {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "list_files", "arguments": "{}"}}
                ]}}]}
            else:
                reply = {"choices": [{"message": {"role": "assistant", "content": "Finished inspecting workspace."}}]}
            raw = json.dumps(reply).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, format, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    work_dir = tmp_path / "study_work"
    manifest = harness_repo.build_harness_repo(work_dir / "harness")
    c_obv = manifest["arms"]["causal_obvious"]["causal_commits"][0]
    c_sub = manifest["arms"]["causal_subtle"]["causal_commits"][0]
    d_null = manifest["arms"]["null_diff"]["decoy_commits"][0]

    # Fake codex that exercises Stage 1, Stage 2 DE (with git), and matched Stage 2b A3 (diff-only without git).
    call_log = tmp_path / "codex_calls.txt"
    fake_codex = tmp_path / "fake-codex"
    fake_codex.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, sys\n"
        "from pathlib import Path\n"
        f"Path({str(call_log)!r}).open('a').write('call\\n')\n"
        "home = Path(os.environ['CODEX_HOME']); sessions = home / 'sessions'; sessions.mkdir(exist_ok=True)\n"
        "resuming = 'resume' in sys.argv\n"
        "prompt = sys.argv[-1]\n"
        "if not resuming:\n"
        "    final = {'verdict': '1_better', 'rationale': 'Version 1 was cleaner.', 'evidence_cited': ['evidence/version_1/raw_trace.jsonl']}\n"
        "    cmd = 'ls evidence'\n"
        "    name = 'rollout-a.jsonl'\n"
        "else:\n"
        "    diff_only = 'Git is not available' in prompt\n"
        "    cmd = 'cat evidence/version_1/task.txt' if diff_only else 'git log --oneline'\n"
        "    name = 'rollout-b.jsonl'\n"
        f"    if {c_obv[:7]!r} in prompt or 'rev_a' in prompt:\n"
        f"        final = {{'attribution': 'supported_connection', 'attributed_files': ['mini_agent/config.py', 'mini_agent/tools.py'], 'attributed_commits': [{c_obv[:8]!r}], 'ruled_out_commits': [], 'attributed_change': 'cap', 'causal_strength': 'single_change_causal', 'verification_performed': cmd, 'evidence_cited': [{c_obv[:8]!r}]}}\n"
        "    else:\n"
        f"        final = {{'attribution': 'no_supported_connection', 'attributed_files': [], 'attributed_commits': [], 'ruled_out_commits': [{d_null[:8]!r}], 'attributed_change': 'none', 'causal_strength': 'none', 'verification_performed': cmd, 'evidence_cited': []}}\n"
        "(sessions / name).write_text('\\n'.join(json.dumps(x) for x in [\n"
        "    {'type': 'session_meta', 'payload': {'id': 'thread-smoke-1'}},\n"
        "    {'type': 'response_item', 'payload': {'type': 'function_call', 'name': 'shell', 'arguments': json.dumps({'command': cmd})}}]))\n"
        "Path(sys.argv[sys.argv.index('--output-last-message') + 1]).write_text(json.dumps(final))\n"
        "print(json.dumps({'type': 'thread.started', 'thread_id': 'thread-smoke-1'}))\n"
    )
    fake_codex.chmod(0o755)

    try:
        rc = runner.main([
            "all", "--work-dir", str(work_dir), "--smoke", "--workers", "2",
            "--agent-model", "mock-agent", "--agent-base-url", f"http://127.0.0.1:{port}/v1", "--agent-api-key", "none",
            "--exec-mode", "local", "--backend", "codex", "--codex-bin", str(fake_codex), "--judge-model", "mock-judge",
        ])
        assert rc == 0
    finally:
        server.shutdown()

    first_call_count = len(call_log.read_text().splitlines())
    # Re-running judge must resume cleanly with zero additional codex invocations!
    rc2 = runner.main([
        "judge", "--work-dir", str(work_dir), "--smoke", "--workers", "2",
        "--exec-mode", "local", "--backend", "codex", "--codex-bin", str(fake_codex), "--judge-model", "mock-judge",
    ])
    assert rc2 == 0
    assert len(call_log.read_text().splitlines()) == first_call_count

    report = json.loads((work_dir / "results.json").read_text())
    md = (work_dir / "results.md").read_text()
    assert report["blinding_audit"]["arm_tells_in_traces"] == 0
    assert report["blinding_audit"]["leaky_cwds"] == []
    # Perfectly balanced J=2 where judge always says 1_better -> wins_a == wins_b and order_flip on every pair!
    for arm in runner.ARMS:
        a = report["arms"][arm]
        assert a["n_judgments"] == 4
        assert a["wins_a"] == 2 and a["wins_b"] == 2
        assert a["pair_outcomes_j2"]["order_flip"] == 2
    assert report["arms"]["causal_obvious"]["attribution_de"]["n_directional"] == 4
    assert report["arms"]["causal_obvious"]["attribution_a3"]["n_directional"] == 4
    assert report["arms"]["causal_obvious"]["attribution_de"]["commit_precision"] == 1.0
    assert report["arms"]["causal_obvious"]["attribution_de"]["commit_recall"] == 1.0
    assert report["arms"]["causal_obvious"]["attribution_de"]["bilateral_confabulation_rate"] == 1.0
    assert "## 3. Exact Causal-Commit Attribution" in md
    assert c_sub  # silence unused lint
