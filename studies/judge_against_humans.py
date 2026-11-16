"""Recompute how far Agent-as-a-Judge agrees with human judges, from the judgments its authors released, and add two checks the paper omits."""
import argparse
import json
import subprocess
from pathlib import Path

import numpy as np

from studies import stats

REPOSITORY = "https://github.com/metauto-ai/agent-as-a-judge.git"
COMMIT = "43c2fa7b84ef0c1522e8250576e6798bace29dd0"
SYSTEMS = ["MetaGPT", "GPT-Pilot", "OpenHands"]
# Alignment rate with the human majority, in percent, from Table 3 of Zhuge et al. 2024 (arXiv 2410.10934), gray-box setting.
PAPER_AGENT_JUDGE = {"MetaGPT": 92.07, "GPT-Pilot": 86.61, "OpenHands": 90.16}
PAPER_LLM_JUDGE = {"MetaGPT": 68.86, "GPT-Pilot": 71.85, "OpenHands": 70.76}


def fetch(source: Path) -> None:
    """Clone only the judgment files at the pinned commit; stop if the checkout is any other commit."""
    if not source.exists():
        subprocess.run(["git", "clone", "--quiet", "--filter=blob:none", "--no-checkout", REPOSITORY, str(source)], check=True)
        subprocess.run(["git", "-C", str(source), "sparse-checkout", "set", "benchmark/judgment"], check=True, capture_output=True)
    subprocess.run(["git", "-C", str(source), "checkout", "--quiet", COMMIT], check=True)
    head = subprocess.run(["git", "-C", str(source), "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()
    if head != COMMIT:
        raise SystemExit(f"agent-as-a-judge is at {head}, expected {COMMIT}")


def load(source: Path, system: str) -> tuple[np.ndarray, np.ndarray, int]:
    """Human and judge labels per requirement, matched by task file and requirement id; also the number of tasks."""
    root = source / "benchmark/judgment" / system
    human, judge, tasks = [], [], sorted((root / "human_as_a_judge").glob("*.json"))
    for path in tasks:
        judged = {item["requirement_id"]: item["satisfied"] for item in json.loads((root / "agent_as_a_judge/gray_box" / path.name).read_text())["requirements"]}
        for item in json.loads(path.read_text())["requirements"]:
            human.append(bool(item["satisfied"]))
            judge.append(bool(judged[item["requirement_id"]]))
    return np.array(human), np.array(judge), len(tasks)


def summarise(human: np.ndarray, judge: np.ndarray) -> dict:
    """Percentages, except kappa. The baseline is a judge that gives every requirement the more common human label."""
    return {"requirements": len(human), "alignment": 100 * stats.raw_agreement(human, judge), "kappa": stats.cohens_kappa(human, judge),
            "human_satisfied": 100 * float(human.mean()), "baseline": 100 * float(max(human.mean(), 1 - human.mean())),
            "judge_says_yes_human_no": int((judge & ~human).sum()), "judge_says_no_human_yes": int((~judge & human).sum())}


def table(rows: dict[str, dict]) -> str:
    lines = ["| System judged | Requirements | Humans say satisfied | Agent judge, paper | Agent judge, recomputed | Cohen's kappa | A judge that always says no | LLM judge, paper |",
             "|---|---|---|---|---|---|---|---|"]
    for system, row in rows.items():
        lines.append(f"| {system} | {row['requirements']} | {row['human_satisfied']:.1f}% | {PAPER_AGENT_JUDGE[system]:.2f}% | {row['alignment']:.2f}% | "
                     f"{row['kappa']:.2f} | {row['baseline']:.2f}% | {PAPER_LLM_JUDGE[system]:.2f}% |")
    lines += ["", "| System judged | Judge says satisfied, humans say no | Judge says not satisfied, humans say yes |", "|---|---|---|",
              *[f"| {system} | {row['judge_says_yes_human_no']} | {row['judge_says_no_human_yes']} |" for system, row in rows.items()]]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("data/agent-as-a-judge"))
    parser.add_argument("--out", type=Path, default=Path("studies/results/judge_against_humans.md"))
    args = parser.parse_args()
    fetch(args.source)
    rows = {system: summarise(*load(args.source, system)[:2]) for system in SYSTEMS}
    text = "# Agent-as-a-Judge against human judges, recomputed\n\nWritten by `python -m studies.judge_against_humans`.\n\n" + table(rows) + "\n"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text)
    print(text)
    off = {system: (row["alignment"], PAPER_AGENT_JUDGE[system]) for system, row in rows.items() if abs(row["alignment"] - PAPER_AGENT_JUDGE[system]) > 0.011}
    raise SystemExit(f"alignment differs from the paper: {off}" if off else 0)


if __name__ == "__main__":
    main()
