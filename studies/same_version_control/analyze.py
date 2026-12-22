"""Recompute the same-version control results from the two committed CSV files.

    python -m studies.same_version_control.analyze           # writes results.json and results.md
    python -m studies.same_version_control.analyze --check   # exits 1 if the committed files differ
"""
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SEED, REPLICATES = 20261223, 10_000
NAMES = {"same": "Same version", "different": "Different versions"}


def load(name: str) -> list[dict]:
    return list(csv.DictReader((HERE / name).open(newline="")))


def names_winner(row: dict) -> bool:
    return row["winner"] in {"A", "B"}


def majorities(rows: list[dict]) -> dict:
    """(task, version) -> the label at least 2 of the 3 judgments share, or 'none'. A direction is a run, not a position."""
    votes = defaultdict(Counter)
    for r in rows:
        votes[r["task_id"], r["version"]][r["winner"]] += 1
    return {pair: next((label for label, n in c.items() if n >= 2), "none") for pair, c in votes.items()}


def counts(rows: list[dict]) -> dict:
    v = Counter(r["verdict"] for r in rows)
    named = v["1_better"] + v["2_better"]
    return {"judgments": len(rows), "name_a_winner": named, "share": named / len(rows), "1_better": v["1_better"], "2_better": v["2_better"],
            "no_clear_difference": v["no_clear_difference"], "indeterminate": v["indeterminate"], "position_1_share_of_winners": v["1_better"] / named}


def pair_counts(rows: list[dict]) -> dict:
    m = Counter(majorities(rows).values())
    n = sum(m.values())
    return {"pairs": n, "directional_majority": m["A"] + m["B"], "share": (m["A"] + m["B"]) / n,
            "tie_majority": m["no_clear_difference"], "no_majority": m["none"], "indeterminate_majority": m["indeterminate"]}


def bootstrap(hits: dict, tasks: list) -> dict:
    """Shares and their difference, with 95% percentile intervals from resampling tasks. hits: condition -> [(task, 0 or 1)]."""
    draw = np.random.default_rng(SEED).integers(len(tasks), size=(REPLICATES, len(tasks)))
    point, boot = {}, {}
    for condition, items in hits.items():
        k = np.array([sum(h for t, h in items if t == task) for task in tasks])
        n = np.array([sum(t == task for t, _ in items) for task in tasks])
        point[condition], boot[condition] = k.sum() / n.sum(), k[draw].sum(1) / n[draw].sum(1)
    point["difference"], boot["difference"] = point["different"] - point["same"], boot["different"] - boot["same"]
    return {c: {"share": float(point[c]), "ci95": [float(x) for x in np.percentile(boot[c], [2.5, 97.5])]} for c in point}


def compute() -> dict:
    new, old = load("judgments.csv"), load("earlier_judgments.csv")
    split = {c: [r for r in new if r["condition"] == c] for c in NAMES}
    tasks = sorted({r["task_id"] for r in new})
    return {
        "new_run": {
            "judgments": {c: counts(rows) for c, rows in split.items()},
            "pairs": {c: pair_counts(rows) for c, rows in split.items()},
            "judgment_share": bootstrap({c: [(r["task_id"], names_winner(r)) for r in rows] for c, rows in split.items()}, tasks),
            "pair_share": bootstrap({c: [(t, m in {"A", "B"}) for (t, _), m in majorities(rows).items()] for c, rows in split.items()}, tasks),
            "tasks": len(tasks), "bootstrap": {"seed": SEED, "replicates": REPLICATES},
            "failed_sessions_rerun": sum(int(r["failed_tries"]) for r in new),
        },
        "earlier_judgments": {
            "judgments": {c: counts([r for r in old if r["condition"] == c]) for c in NAMES},
            "pairs": {"different": pair_counts([r for r in old if r["condition"] == "different"])},
        },
    }


def interval(s: dict) -> str:
    return f"{s['share']:.2f} [{s['ci95'][0]:.2f}, {s['ci95'][1]:.2f}]"


def markdown(r: dict) -> str:
    new, old = r["new_run"], r["earlier_judgments"]
    out = ["# Same-version control: results", "", "Written by `python -m studies.same_version_control.analyze`. Plan: [`PLAN.md`](PLAN.md).", "",
           "## New run", "", f"Intervals are 95% percentile intervals from {REPLICATES:,} resamples of the {new['tasks']} tasks.", "",
           "| | Judgments that name a winner | Share [95% CI] | Pairs with a directional 2-of-3 majority | Share [95% CI] |", "|---|---|---|---|---|"]
    for c, name in NAMES.items():
        j, p = new["judgments"][c], new["pairs"][c]
        out.append(f"| {name} | {j['name_a_winner']} of {j['judgments']} | {interval(new['judgment_share'][c])} | {p['directional_majority']} of {p['pairs']} | {interval(new['pair_share'][c])} |")
    out.append(f"| Different minus same | | {interval(new['judgment_share']['difference'])} | | {interval(new['pair_share']['difference'])} |")

    def verdicts(block: dict) -> list[str]:
        lines = ["| | 1_better | 2_better | no_clear_difference | indeterminate | Position 1 among the winners |", "|---|---|---|---|---|---|"]
        return lines + [f"| {NAMES[c]} | {j['1_better']} | {j['2_better']} | {j['no_clear_difference']} | {j['indeterminate']} | {j['position_1_share_of_winners']:.2f} |" for c, j in block.items()]

    out += ["", "Verdicts by position:", "", *verdicts(new["judgments"]), "",
            "Pairs without a directional majority: " + "; ".join(
                f"{NAMES[c].lower()}, {p['tie_majority']} tie, {p['no_majority']} no majority, {p['indeterminate_majority']} indeterminate" for c, p in new["pairs"].items()) + ".", "",
            f"Sessions that failed for infrastructure reasons and ran again: {new['failed_sessions_rerun']}.", "",
            "## Earlier judgments, not pooled with the new run", "", "| | Judgments that name a winner | Share |", "|---|---|---|"]
    out += [f"| {NAMES[c]} | {j['name_a_winner']} of {j['judgments']} | {j['share']:.2f} |" for c, j in old["judgments"].items()]
    p = old["pairs"]["different"]
    out += ["", *verdicts(old["judgments"]), "",
            f"The same-version pairs had one judgment each, so they have no majority. Of the {p['pairs']} different-version pairs, {p['directional_majority']} had a directional majority."]
    return "\n".join(out) + "\n"


def main() -> int:
    r = compute()
    files = {HERE / "results.json": json.dumps(r, indent=1) + "\n", HERE / "results.md": markdown(r)}
    if "--check" in sys.argv:
        stale = [p.name for p, text in files.items() if p.read_text() != text]
        print("differs:" if stale else "ok", *stale)
        return int(bool(stale))
    for path, text in files.items():
        path.write_text(text)
    print(markdown(r))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
