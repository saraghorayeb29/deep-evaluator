"""Tests for the Codex harness-feature study: the committed tables regenerate from the committed frame, and the frame is clean."""
import csv
import json
import re

from experiments.analysis import figures, frame
from studies import codex_features


def test_committed_tables_regenerate_from_the_committed_frame():
    assert codex_features.check() == []


def test_frame_holds_every_judgment_and_no_local_path():
    rows = list(csv.DictReader(codex_features.FRAME.open(newline="")))
    counts = {m: sum(r["method"] == m for r in rows) for m in ("native", "deep_evaluator", "a1", "a3", "mtbench_pair", "aaj")}
    assert counts == {"native": 85, "deep_evaluator": 255, "a1": 255, "a3": 255, "mtbench_pair": 255, "aaj": 255}
    assert all(r["source_path"].startswith(("execution/", "judging/", "baselines/")) or r["source_path"] == "" for r in rows), {r["source_path"].split("/")[0] for r in rows}
    assert not re.search(r"/(?:Users|home)/", codex_features.FRAME.read_text())


def test_summary_reports_the_numbers_in_the_readme():
    data = json.loads((codex_features.RESULTS / "summary.json").read_text())
    pooled = {r["method"]: r for r in data["agreement"] if r["feature"] == "all"}
    de = pooled["deep_evaluator_majority"]
    assert (round(de["raw"], 2), round(de["kappa"], 2), de["n_compared"]) == (0.75, 0.46, 83)
    assert data["abstentions"]["a1"]["abstained"] == 63 and data["abstentions"]["a1"]["pairs_without_majority"] == 22
    table2 = {r["method"]: r for r in data["attribution"]}
    assert (table2["deep_evaluator"]["not_explained"], table2["deep_evaluator"]["n_with_attribution"]) == (9, 92)
    assert (table2["a3"]["not_explained"], table2["a3"]["n_with_attribution"]) == (28, 99)
    code_mode = next(r for r in data["toggled_feature_attribution"] if r["method"] == "deep_evaluator" and r["feature"] == "code_mode")
    assert (code_mode["directional"], code_mode["with_attribution"], code_mode["names_only_changed_files"]) == (23, 22, 22)


def test_attribution_table_has_no_columns_without_data():
    md = figures.render_table2_markdown(figures.table2_data(frame.read_csv(codex_features.FRAME)))
    assert md.splitlines()[0] == "| Method | Attribution | Directional N | Not explained X/N | Within-pair label agreement |"


def test_toggled_feature_count_needs_a_file_from_the_diff():
    def row(label, files):
        return frame.Row(method="deep_evaluator", feature="code_mode", task_id=files or "none", execution_rep=0, judgment_index=1, order="ab",
                         blinded_verdict="", label="treatment", attribution_label=label, attribution_files=files)

    diffs = {"features": {f: {"changed_files": ["codex-rs/features/src/lib.rs"]} for f in codex_features.FEATURES}}
    rows = [row("supported_connection", "codex-rs/features/src/lib.rs"), row("supported_connection", "codex-rs/core/src/codex.rs"),
            row("supported_connection", "codex-rs/features/src/lib.rs;other.rs"), row("no_supported_connection", "")]
    out = next(r for r in codex_features.toggled_feature_attribution(rows, diffs) if r["method"] == "deep_evaluator" and r["feature"] == "code_mode")
    assert (out["directional"], out["supported_connection"], out["names_changed_file"], out["names_only_changed_files"], out["not_explained"]) == (4, 3, 2, 1, 1)


def test_relative_source_paths_refuses_a_path_outside_the_root():
    r = frame.Row(method="native", feature="f", task_id="t", execution_rep=0, judgment_index=1, order="", blinded_verdict="", label="tie", source_path="/x/results/execution/a.json")
    assert frame.relative_source_paths([r], "/x/results")[0].source_path == "execution/a.json"
    try:
        frame.relative_source_paths([r], "/y")
    except ValueError:
        return
    raise AssertionError("expected ValueError")
