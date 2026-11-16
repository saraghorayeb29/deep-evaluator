"""How much a failure verdict depends on the taxonomy and its granularity, measured on the public MAST traces."""
import argparse
import hashlib
import json
import urllib.request
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

from studies import stats

REVISION = "95118ac951421753cf1deb87ddea3b01e693c41b"
BASE = f"https://huggingface.co/datasets/mcemri/MAST-Data/resolve/{REVISION}/"
FILES = {"human": ("MAD_human_labelled_dataset.json", "30a0c4075078e9a1b8c39bc608d2b5156cc64c6bda1f6fd262786eb81ff4a286"),
         "full": ("MAD_full_dataset.json", "d636ac63dfc1c6af2d312e862f4b7d383b62d3898d431ccd0e7a79d21d85406f")}  # 2.7 MB and 200 MB
ANNOTATORS = ["annotator_1", "annotator_2", "annotator_3"]
ROUNDS = ["Round 1", "Round 2", "Round 3", "Generlazability"]  # the last name is spelled this way in the file
PAPER_KAPPA = {"final rounds of taxonomy development": 0.88, "unseen systems": 0.79}  # Cemri et al. 2025 (arXiv 2503.13657), section 3
DEFINITIONS = ["any failure mode", "a specification failure (1.x)", "an inter-agent failure (2.x)", "a verification failure (3.x)"]


def fetch(data_dir: Path, name: str) -> Path:
    """Download one file once and stop if its SHA-256 differs from the pin."""
    filename, expected = FILES[name]
    path = data_dir / filename
    if not path.exists():
        data_dir.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(BASE + filename, path)
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise SystemExit(f"{path} has SHA-256 {digest.hexdigest()}, expected {expected}")
    return path


def human_labels(record: dict) -> tuple[np.ndarray, list[str]]:
    """Labels of one trace as an array indexed by failure mode, annotator, and the category digit of each mode; a mode with a missing label is dropped."""
    rows = [(item["failure mode"][0], [item[name] for name in ANNOTATORS]) for item in record["annotations"]]
    kept = [(category, labels) for category, labels in rows if all(isinstance(label, bool) for label in labels)]
    return np.array([labels for _, labels in kept], dtype=bool), [category for category, _ in kept]


def at_granularity(labels: np.ndarray, categories: list[str], level: str) -> np.ndarray:
    """One row per failure mode, per category (any mode of the category) or per trace (any mode at all)."""
    if level == "mode":
        return labels
    if level == "category":
        return np.stack([labels[[c == category for c in categories]].any(axis=0) for category in sorted(set(categories))])
    return labels.any(axis=0, keepdims=True)


def human_agreement(records: list[dict]) -> list[dict]:
    """Per annotation round: traces, distinct label blocks, and the mean pairwise agreement of the three annotators at each granularity."""
    rows = []
    for name in ROUNDS:
        parsed = [human_labels(record) for record in records if record["round"] == name]
        if not parsed:
            continue
        row = {"round": name, "traces": len(parsed), "distinct_label_blocks": len({labels.tobytes() for labels, _ in parsed})}
        for level in ("mode", "category", "trace"):
            decisions = np.vstack([at_granularity(labels, categories, level) for labels, categories in parsed])
            row[level] = {"decisions": len(decisions), "yes": 100 * float(decisions.mean()),
                          "raw": 100 * stats.mean_pairwise(decisions, stats.raw_agreement), "kappa": stats.mean_pairwise(decisions, stats.cohens_kappa)}
        rows.append(row)
    return rows


def annotated_traces(records: list[dict]) -> tuple[np.ndarray, list[str], list[str]]:
    """Labels of the LLM annotator as an array indexed by trace, failure mode; also the mode codes and the system of each trace."""
    codes = list(records[0]["mast_annotation"])
    complete = [record for record in records if all(record["mast_annotation"].get(code) in (0, 1) for code in codes)]
    return np.array([[record["mast_annotation"][code] for code in codes] for record in complete], dtype=bool), codes, [record["mas_name"] for record in complete]


def flags(labels: np.ndarray, codes: list[str]) -> np.ndarray:
    """Whether each trace fails under each entry of DEFINITIONS."""
    by_category = [labels[:, [code.startswith(digit) for code in codes]].any(axis=1) for digit in "123"]
    return np.stack([labels.any(axis=1), *by_category], axis=1)


def system_rates(labels: np.ndarray, codes: list[str], systems: list[str]) -> dict[str, dict]:
    """Per system: traces, the failure rate in percent under each definition, and the mean number of failure modes per trace."""
    flagged, index = flags(labels, codes), defaultdict(list)
    for position, system in enumerate(systems):
        index[system].append(position)
    return {system: {"traces": len(rows), "rates": (100 * flagged[rows].mean(axis=0)).tolist(), "modes_per_trace": float(labels[rows].sum(axis=1).mean())}
            for system, rows in sorted(index.items())}


def order_changes(rates: dict[str, dict]) -> list[dict]:
    """For each definition: how many pairs of systems swap order against the 'any failure mode' definition."""
    pairs = list(combinations(rates, 2))
    def sign(first: str, second: str, position: int) -> int:
        return int(np.sign(rates[first]["rates"][position] - rates[second]["rates"][position]))
    return [{"definition": DEFINITIONS[position], "pairs": len(pairs),
             "swapped": sum(sign(a, b, 0) * sign(a, b, position) < 0 for a, b in pairs)} for position in range(1, len(DEFINITIONS))]


def top_overlaps(labels: np.ndarray, codes: list[str], count: int = 5) -> list[tuple[str, str, float]]:
    """The pairs of failure modes that most often occur in the same trace, by Jaccard overlap."""
    pairs = [(codes[a], codes[b], stats.jaccard(labels[:, a], labels[:, b])) for a, b in combinations(range(len(codes)), 2)]
    return sorted(pairs, key=lambda pair: -pair[2])[:count]


def report(human: list[dict], full: tuple | None) -> str:
    lines = ["# Failure taxonomy: what the granularity does to agreement and to the verdict", "",
             "Written by `python -m studies.failure_taxonomy`. Data: the MAST traces of Cemri et al. (2025), CC-BY-4.0.", "",
             "## 1. Human agreement by granularity", "",
             "Three annotators label each trace with every failure mode of the taxonomy. Agreement is the mean over the three pairs of annotators. "
             "Kappa is Cohen's kappa. 'n/a' means that every annotator gave the same answer to every decision, so kappa is undefined.", "",
             "| Round | Traces | Distinct label blocks | Failure mode: decisions, raw, kappa | Category: decisions, raw, kappa | Trace failed at all: decisions, raw, kappa |", "|---|---|---|---|---|---|"]
    def cell(level: dict) -> str:
        kappa = "n/a" if np.isnan(level["kappa"]) else f"{level['kappa']:.2f}"
        return f"{level['decisions']}, {level['raw']:.0f}%, {kappa}"
    for row in human:
        lines.append(f"| {row['round']} | {row['traces']} | {row['distinct_label_blocks']} | {cell(row['mode'])} | {cell(row['category'])} | {cell(row['trace'])} |")
    lines += ["", f"The paper reports kappa {PAPER_KAPPA['final rounds of taxonomy development']} for the final rounds of taxonomy development "
              f"and {PAPER_KAPPA['unseen systems']} on unseen systems."]
    if full is None:
        return "\n".join(lines + ["", "Sections 2 and 3 need the 200 MB file. Run with `--full`.", ""])
    labels, codes, systems = full
    flagged, rates = flags(labels, codes), system_rates(labels, codes, systems)
    lines += ["", "## 2. The same traces under four definitions of failure", "",
              f"{len(labels)} traces with all {len(codes)} failure modes labeled by the LLM annotator of the authors. "
              f"A trace has {labels.sum(axis=1).mean():.2f} failure modes on average, and {len({row.tobytes() for row in labels})} distinct combinations occur.", "",
              "| A trace fails when it has | Traces that fail | Share of the traces that fail under 'any failure mode' |", "|---|---|---|",
              *[f"| {DEFINITIONS[position]} | {100 * flagged[:, position].mean():.1f}% | {100 * flagged[:, position].sum() / flagged[:, 0].sum():.0f}% |" for position in range(len(DEFINITIONS))],
              "", "The five pairs of failure modes that most often occur together:", "",
              "| Failure modes | Overlap (Jaccard) |", "|---|---|", *[f"| {a} and {b} | {overlap:.2f} |" for a, b, overlap in top_overlaps(labels, codes)],
              "", "## 3. Does the definition change which system looks worse?", "",
              "Failure rate per system under each definition. The systems ran different benchmarks, so this compares the rows of this dataset and is not a ranking of the systems.", "",
              "| System | Traces | " + " | ".join(DEFINITIONS) + " | Failure modes per trace |", "|---|---|" + "---|" * (len(DEFINITIONS) + 1),
              *[f"| {system} | {row['traces']} | " + " | ".join(f"{rate:.0f}%" for rate in row["rates"]) + f" | {row['modes_per_trace']:.2f} |" for system, row in rates.items()],
              "", "| Definition, against 'any failure mode' | Pairs of systems | Pairs that swap order |", "|---|---|---|",
              *[f"| {row['definition']} | {row['pairs']} | {row['swapped']} |" for row in order_changes(rates)], ""]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/mast"))
    parser.add_argument("--full", action="store_true", help="also download the 200 MB file of LLM-annotated traces, for sections 2 and 3")
    parser.add_argument("--out", type=Path, default=Path("studies/results/failure_taxonomy.md"))
    args = parser.parse_args()
    human = human_agreement(json.loads(fetch(args.data, "human").read_text()))
    full = annotated_traces(json.loads(fetch(args.data, "full").read_text())) if args.full else None
    text = report(human, full)
    if args.full:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
