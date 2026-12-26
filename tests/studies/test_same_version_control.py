"""Tests for the same-version control: the committed results recompute from the committed judgments, and the record is complete."""
import csv
import re
from collections import Counter

from studies import codex_features
from studies.same_version_control import analyze, run

DIRECTION = {"A": "control", "B": "treatment"}


def test_committed_results_recompute_from_the_csv(monkeypatch):
    monkeypatch.setattr("sys.argv", ["analyze", "--check"])
    assert analyze.main() == 0


def test_study_page_gives_the_committed_shares():
    page = (analyze.HERE.parents[1] / "docs" / "STUDY.md").read_text()
    table = analyze.markdown(analyze.compute()).split("## New run")[1].split("Verdicts by position")[0]
    assert all(line in page for line in table.splitlines() if line.startswith("| "))


def test_every_pair_has_three_judgments_in_two_orders():
    rows = analyze.load("judgments.csv")
    assert Counter(r["condition"] for r in rows) == {"same": 120, "different": 60}
    assert len({r["task_id"] for r in rows}) == 20
    pairs = {}
    for r in rows:
        pairs.setdefault((r["condition"], r["task_id"], r["version"]), []).append(r["shown_first"])
        assert r["verdict"] in run.VERDICTS and r["winner"] == run.winner(r["verdict"], r["shown_first"])
    assert len(pairs) == 60 and all(sorted(Counter(p).values()) == [1, 2] for p in pairs.values())


def test_earlier_different_version_judgments_are_the_published_ones():
    earlier = {(r["task_id"], r["judgment"]): (r["verdict"], DIRECTION.get(r["winner"], "tie")) for r in analyze.load("earlier_judgments.csv") if r["condition"] == "different"}
    published = {(r["task_id"], r["judgment_index"]): (r["blinded_verdict"], r["label"]) for r in csv.DictReader(codex_features.FRAME.open(newline=""))
                 if r["method"] == "deep_evaluator" and r["feature"] == "image_inspection"}
    assert earlier == published


def test_majority_counts_the_run_not_the_position():
    rows = [{"task_id": "t", "version": "", "winner": run.winner(v, first)} for v, first in (("1_better", "A"), ("2_better", "B"), ("1_better", "B"))]
    assert analyze.majorities(rows) == {("t", ""): "A"}


def test_committed_files_hold_no_local_path():
    for path in analyze.HERE.iterdir():
        if path.is_file():
            assert not re.search(r"/(?:Users|home)/", path.read_text()), path.name
