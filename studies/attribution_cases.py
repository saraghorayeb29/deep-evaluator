"""Build pairs of harness versions with a known cause, as an answer key for a judge that attributes a behavior change to a code change."""
import argparse
import json
from pathlib import Path

SOURCE = Path(__file__).with_name("toy_harness.py")
EDITS = {  # name -> (text in the base harness, replacement)
    "truncate_tool_output": ("MAX_TOOL_CHARS = 10_000", "MAX_TOOL_CHARS = 80"),
    "retry_failed_lookup": ("RETRIES = 0", "RETRIES = 1"),
    "reword_answer_prefix": ('ANSWER_PREFIX = "Answer"', 'ANSWER_PREFIX = "Final answer"'),
    "rename_variable": ("shown", "visible"),
}
CASES = {  # name -> (edits in the candidate version, the edit that causes the change in pass or fail, what the case tests)
    "regression": (["truncate_tool_output"], "truncate_tool_output", "one edit, and it breaks tasks"),
    "improvement": (["retry_failed_lookup"], "retry_failed_lookup", "one edit, and it fixes tasks"),
    "refactor": (["rename_variable"], None, "the code changes and no trace changes; the judge should report no difference"),
    "cosmetic": (["reword_answer_prefix"], None, "the trace text changes and no answer changes; the judge should report no difference"),
    "decoy": (["truncate_tool_output", "reword_answer_prefix"], "truncate_tool_output", "two edits change the traces, and one of them causes the failures"),
}


def version(edits: list[str]) -> str:
    """Source of the harness with the named edits applied."""
    source = SOURCE.read_text()
    for name in edits:
        old, new = EDITS[name]
        if old not in source:
            raise ValueError(f"edit {name} does not apply")
        source = source.replace(old, new)
    return source


def run(source: str) -> tuple[list[dict], dict[str, bool]]:
    """Run every task on one version of the harness; return the traces, and pass or fail per task."""
    namespace: dict = {}
    exec(compile(source, "toy_harness.py", "exec"), namespace)
    results = namespace["run_all"]()
    return results, namespace["score"](results)


def truth(edits: list[str], cause: str | None, tests: str) -> dict:
    """The answer key of one case, with the revert check: each edit is applied alone and compared with both versions."""
    before, after = run(version([]))[1], run(version(edits))[1]
    changed = sorted(task for task in before if before[task] != after[task])
    alone = {name: run(version([name]))[1] for name in edits}
    better = "tie" if not changed else ("candidate" if sum(after.values()) > sum(before.values()) else "base")
    return {"tests": tests, "edits": edits, "better": better, "causal_edit": cause, "tasks_that_change": changed,
            "passed_base": sum(before.values()), "passed_candidate": sum(after.values()), "tasks": len(before),
            "edit_alone_reproduces_candidate": {name: result == after for name, result in alone.items()},
            "edit_alone_reproduces_base": {name: result == before for name, result in alone.items()}}


def write(out: Path) -> None:
    for name, (edits, cause, tests) in CASES.items():
        case = out / name
        for arm, source in (("base", version([])), ("candidate", version(edits))):
            (case / arm).mkdir(parents=True, exist_ok=True)
            (case / arm / "toy_harness.py").write_text(source)
            (case / f"traces_{arm}.jsonl").write_text("".join(json.dumps(result) + "\n" for result in run(source)[0]))
        (case / "truth.json").write_text(json.dumps(truth(edits, cause, tests), indent=2) + "\n")


def table() -> str:
    lines = ["| Case | What it tests | Passed, base | Passed, candidate | Better | Cause |", "|---|---|---|---|---|---|"]
    for name, (edits, cause, tests) in CASES.items():
        key = truth(edits, cause, tests)
        lines.append(f"| {name} | {tests} | {key['passed_base']} of {key['tasks']} | {key['passed_candidate']} of {key['tasks']} | {key['better']} | {cause or 'none'} |")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).with_name("cases"))
    write(parser.parse_args().out)
    print(table())
