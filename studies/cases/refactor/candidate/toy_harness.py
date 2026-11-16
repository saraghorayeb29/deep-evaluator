"""A toy agent harness with a scripted policy, so every run is deterministic and needs no model."""
import re

MAX_TOOL_CHARS = 10_000
RETRIES = 0
ANSWER_PREFIX = "Answer"

DOCUMENTS = {
    "pool": "Opening hours are 6 to 22. Lane count: 8. The water is kept at 27 degrees. Length in metres: 50.",
    "track": "The track was resurfaced in 2021 after the old surface cracked in two places over one hard winter. Lanes: 6. Lap in metres: 400.",
    "bike": "Tyre pressure in bar: 6. The frame is carbon, and the saddle height was set in a fitting session last spring. Gears: 22.",
    "plan": "The plan has a recovery week after every three build weeks, and the long ride moves to Saturday in summer. Weeks: 17.",
}
FLAKY = {"track", "plan"}  # the first lookup of these documents fails, as a tool with a cold cache does

TASKS = [("pool", "Lane count", "8"), ("pool", "Length in metres", "50"), ("track", "Lanes", "6"), ("track", "Lap in metres", "400"),
         ("bike", "Tyre pressure in bar", "6"), ("bike", "Gears", "22"), ("plan", "Weeks", "17")]


def lookup(document: str, attempts: dict) -> str:
    """Return the text of a document; a flaky document raises on its first lookup within one task."""
    attempts[document] = attempts.get(document, 0) + 1
    if document in FLAKY and attempts[document] == 1:
        raise TimeoutError(f"lookup of {document} timed out")
    return DOCUMENTS[document]


def run_task(document: str, field: str) -> dict:
    """One task: look the document up, read the tool output as the harness shows it, and answer with the number after the field name."""
    trace, attempts, visible = [], {}, ""
    for _ in range(RETRIES + 1):
        try:
            visible = lookup(document, attempts)[:MAX_TOOL_CHARS]
            trace.append({"step": "tool", "name": "lookup", "input": document, "output": visible})
            break
        except TimeoutError as error:
            trace.append({"step": "tool", "name": "lookup", "input": document, "error": str(error)})
    found = re.search(re.escape(field) + r": (\d+)", visible)
    answer = found.group(1) if found else "unknown"
    trace.append({"step": "answer", "text": f"{ANSWER_PREFIX}: {answer}"})
    return {"task": f"{document}/{field}", "answer": answer, "trace": trace}


def run_all() -> list[dict]:
    return [run_task(document, field) for document, field, _ in TASKS]


def score(results: list[dict]) -> dict[str, bool]:
    """Pass or fail per task; kept apart from the traces, so that a judge can read a trace without its score."""
    return {result["task"]: result["answer"] == expected for result, (_, _, expected) in zip(results, TASKS, strict=True)}
