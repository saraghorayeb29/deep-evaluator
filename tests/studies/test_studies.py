"""Tests for the studies. They use hand-made inputs and the committed toy cases, so they need no download and no model."""
import json
from pathlib import Path

import numpy as np

from experiments.analysis import figures
from studies import attribution_cases, failure_taxonomy, judge_against_humans, stats

CASES = Path(attribution_cases.__file__).with_name("cases")


def test_cohens_kappa_matches_a_hand_computed_value():
    # 10 decisions: both yes on 4, both no on 4, 2 disagreements. Observed 0.8; each rater says yes on half, so chance is 0.5; kappa 0.6.
    first = np.array([1, 1, 1, 1, 0, 0, 0, 0, 1, 0], dtype=bool)
    second = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 1], dtype=bool)
    assert np.isclose(stats.cohens_kappa(first, second), 0.6)
    assert np.isnan(stats.cohens_kappa(np.ones(4, dtype=bool), np.ones(4, dtype=bool)))


def test_jaccard_is_the_share_of_items_with_either_label_that_have_both():
    assert stats.jaccard(np.array([1, 1, 0, 0], dtype=bool), np.array([1, 0, 1, 0], dtype=bool)) == 1 / 3


def test_judge_summary_reports_the_baseline_of_the_more_common_human_label():
    human = np.array([1, 0, 0, 0, 0, 0, 0, 0, 0, 0], dtype=bool)
    judge = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 1], dtype=bool)
    row = judge_against_humans.summarise(human, judge)
    assert row["alignment"] == 80.0 and row["baseline"] == 90.0  # the judge is below a judge that always says no
    assert row["kappa"] < 0
    assert (row["judge_says_yes_human_no"], row["judge_says_no_human_yes"]) == (1, 1)


def record(round_name, rows):
    return {"round": round_name, "annotations": [{"failure mode": mode, "annotator_1": a, "annotator_2": b, "annotator_3": c} for mode, a, b, c in rows]}


def test_granularity_merges_failure_modes_into_categories_and_into_one_flag_per_trace():
    labels, categories = failure_taxonomy.human_labels(record("Round 3", [
        ("1.1 first", True, False, False), ("1.2 second", False, True, False), ("2.1 third", False, False, False), ("2.2 dropped", True, float("nan"), True)]))
    assert labels.shape == (3, 3) and categories == ["1", "1", "2"]
    assert failure_taxonomy.at_granularity(labels, categories, "category").tolist() == [[True, True, False], [False, False, False]]
    assert failure_taxonomy.at_granularity(labels, categories, "trace").tolist() == [[True, True, False]]


def test_annotators_who_disagree_on_the_mode_can_agree_on_the_category():
    rows = [record("Round 1", [("1.1 a", True, False, True), ("1.2 b", False, True, False), ("2.1 c", False, False, False)]),
            record("Round 1", [("1.1 a", False, False, False), ("1.2 b", False, False, False), ("2.1 c", True, True, True)])]
    found = next(row for row in failure_taxonomy.human_agreement(rows) if row["round"] == "Round 1")
    assert found["mode"]["raw"] < 100 and found["category"]["raw"] == 100
    assert found["distinct_label_blocks"] == 2


def test_failure_rate_depends_on_the_definition_and_can_swap_the_order_of_two_systems():
    codes = ["1.1", "2.1", "3.1"]
    labels = np.array([[1, 0, 0], [1, 0, 0], [0, 0, 0], [0, 0, 1], [0, 0, 1], [0, 0, 1]], dtype=bool)
    rates = failure_taxonomy.system_rates(labels, codes, ["a", "a", "a", "b", "b", "b"])
    assert np.allclose(rates["a"]["rates"], [200 / 3, 200 / 3, 0, 0]) and rates["b"]["rates"] == [100, 0, 0, 100]
    swaps = {row["definition"]: row["swapped"] for row in failure_taxonomy.order_changes(rates)}
    assert swaps == {"a specification failure (1.x)": 1, "an inter-agent failure (2.x)": 0, "a verification failure (3.x)": 0}


def test_committed_cases_are_what_the_generator_writes(tmp_path):
    attribution_cases.write(tmp_path)
    fresh = sorted(path.relative_to(tmp_path) for path in tmp_path.rglob("*") if path.is_file())
    assert fresh == sorted(path.relative_to(CASES) for path in CASES.rglob("*") if path.is_file())
    assert all((tmp_path / path).read_text() == (CASES / path).read_text() for path in fresh)


def test_the_causal_edit_alone_reproduces_the_candidate_and_every_other_edit_alone_reproduces_the_base():
    for name, (edits, cause, _) in attribution_cases.CASES.items():
        key = json.loads((CASES / name / "truth.json").read_text())
        for edit in edits:
            if cause is None:  # a control case: no result changes, so each edit alone matches both versions
                assert key["edit_alone_reproduces_candidate"][edit] and key["edit_alone_reproduces_base"][edit], (name, edit)
            else:
                assert key["edit_alone_reproduces_candidate"][edit] is (edit == cause), (name, edit)
                assert key["edit_alone_reproduces_base"][edit] is (edit != cause), (name, edit)


def test_control_cases_change_no_result_and_the_refactor_changes_no_trace():
    for name in ("refactor", "cosmetic"):
        assert json.loads((CASES / name / "truth.json").read_text())["better"] == "tie"
    assert (CASES / "refactor/traces_base.jsonl").read_text() == (CASES / "refactor/traces_candidate.jsonl").read_text()
    assert (CASES / "cosmetic/traces_base.jsonl").read_text() != (CASES / "cosmetic/traces_candidate.jsonl").read_text()


def test_trace_files_hold_no_score():
    for path in CASES.rglob("traces_*.jsonl"):
        assert all(set(json.loads(line)) == {"task", "answer", "trace"} for line in path.read_text().splitlines())


def test_study_figure_command_writes_the_three_figures(tmp_path, monkeypatch):
    # Hand-made files in the layout of the two public sources; the fetch of each source is replaced, so nothing is downloaded.
    for system in judge_against_humans.SYSTEMS:
        for judge, verdicts in (("human_as_a_judge", [True, False, False, True]), ("agent_as_a_judge/gray_box", [True, False, True, True])):
            folder = tmp_path / "data/agent-as-a-judge/benchmark/judgment" / system / judge
            folder.mkdir(parents=True)
            (folder / "task.json").write_text(json.dumps({"requirements": [{"requirement_id": i, "satisfied": v} for i, v in enumerate(verdicts)]}))
    codes = ["1.1", "2.1", "3.1"]
    traces = [{"mas_name": name, "mast_annotation": dict(zip(codes, row))} for name, row in
              (("a", [1, 0, 0]), ("a", [1, 0, 0]), ("a", [0, 0, 0]), ("b", [0, 0, 1]), ("b", [0, 1, 1]), ("b", [0, 0, 1]))]
    (tmp_path / "data/mast").mkdir(parents=True)
    (tmp_path / "data/mast/traces.json").write_text(json.dumps(traces))
    monkeypatch.setattr(judge_against_humans, "fetch", lambda source: None)
    monkeypatch.setattr(failure_taxonomy, "fetch", lambda data_dir, name: data_dir / "traces.json")
    assert figures.main(["--studies", "--data", str(tmp_path / "data"), "--out", str(tmp_path / "figures")]) == 0
    assert sorted(path.name for path in (tmp_path / "figures").iterdir()) == sorted(figures.STUDY_FIGURES)
    assert all((tmp_path / "figures" / name).stat().st_size > 10_000 for name in figures.STUDY_FIGURES)
