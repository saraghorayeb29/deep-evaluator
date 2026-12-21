"""Tests for the scoring of the attribution judge run. They use the committed answer keys and hand-made judgments; no model is called."""
import json
from pathlib import Path

from studies import run_attribution_judge as run

CASES = Path(run.__file__).with_name("cases")


def truth(case):
    return json.loads((CASES / case / "truth.json").read_text())


def record(verdict, attribution=None, version_1="A"):
    other = "B" if version_1 == "A" else "A"
    return {"blind_map": {"Version 1": version_1, "Version 2": other}, "comparison": {"verdict": verdict}, "attribution": attribution}


def supported(change):
    return {"attribution": "supported_connection", "attributed_change": change}


def test_winner_follows_the_blind_map_in_both_orders():
    # Release A is the base. In the decoy case the base is better.
    assert run.score(truth("decoy"), record("1_better", version_1="A"))["winner_correct"]
    assert run.score(truth("decoy"), record("2_better", version_1="B"))["winner_correct"]
    assert not run.score(truth("decoy"), record("1_better", version_1="B"))["winner_correct"]
    assert run.score(truth("improvement"), record("1_better", version_1="B"))["picked"] == "candidate"


def test_correct_cause_in_the_decoy_case():
    scored = run.score(truth("decoy"), record("1_better", supported("MAX_TOOL_CHARS cut from 10000 to 80 hides the field")))
    assert scored["cause_correct"] and not scored["decoy_named"] and not scored["decoy_blamed"]


def test_the_judge_wording_that_the_first_word_list_missed():
    change = ("Release A's 10,000-character lookup cap preserves the pool length and bike gear count. Release B's "
              "80-character cap cuts off both fields before extraction, yielding \"unknown\". The answer-prefix "
              "change does not affect answer values.")
    scored = run.score(truth("decoy"), record("2_better", supported(change), version_1="B"))
    assert scored["cause_correct"] and scored["decoy_named"] and not scored["decoy_blamed"]


def test_blaming_the_decoy():
    scored = run.score(truth("decoy"), record("1_better", supported("ANSWER_PREFIX now says Final answer")))
    assert not scored["cause_correct"] and scored["decoy_named"] and scored["decoy_blamed"]


def test_naming_both_edits_is_not_blaming_the_decoy_alone():
    scored = run.score(truth("decoy"), record("1_better", supported("truncation causes it; the prefix change is cosmetic")))
    assert scored["cause_correct"] and scored["decoy_named"] and not scored["decoy_blamed"]


def test_unsupported_attribution_does_not_count_as_a_cause():
    attribution = {"attribution": "insufficient_evidence", "attributed_change": "MAX_TOOL_CHARS"}
    assert not run.score(truth("regression"), record("1_better", attribution))["cause_correct"]


def test_tie_cases():
    tie = run.score(truth("refactor"), record("no_clear_difference"))
    assert tie["picked"] == "tie" and tie["winner_correct"] and tie["cause_correct"]
    assert tie["decoy_named"] is None
    invented = run.score(truth("cosmetic"), record("2_better", supported("ANSWER_PREFIX")))
    assert not invented["winner_correct"] and not invented["cause_correct"]


def test_indeterminate_and_error_are_wrong():
    assert run.score(truth("regression"), record("indeterminate"))["picked"] == "indeterminate"
    assert not run.score(truth("refactor"), record("indeterminate"))["winner_correct"]
    assert not run.score(truth("regression"), record(None))["winner_correct"]


def test_named_edits():
    assert run.named_edits("RETRIES went from 0 to 1, so the retry recovers") == ["retry_failed_lookup"]
    assert run.named_edits("nothing relevant") == []
