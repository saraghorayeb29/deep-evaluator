#!/usr/bin/env python3
"""Lay out the blinded evidence tree that the reviewer package is built from."""

# The evidence workspaces are normally a by-product of a judging run, so rebuilding the
# reviewer package used to mean re-judging the cohort. Nothing about the human study needs
# a judge: the reviewers read task.txt, raw_trace.jsonl and the artifacts, which
# prepare_evidence_workspace writes on its own. This script calls just that step, so the
# package can be rebuilt from raw runs without spending a single model call and without
# reading a reviews tree that a live judging job may still be writing into.

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.evaluator.codex_full_trace_judge import InputRefusal, prepare_evidence_workspace


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="schedule manifest with the pair entries")
    parser.add_argument("output", type=Path, help="review root to create; must not exist")
    parser.add_argument("--features", nargs="*", default=None, help="limit to these features")
    args = parser.parse_args()

    if args.output.exists():
        raise SystemExit(f"refusing to overwrite existing review root: {args.output}")

    entries = json.loads(args.manifest.read_text(encoding="utf-8"))["entries"]
    if args.features:
        entries = [entry for entry in entries if entry["feature"] in set(args.features)]
    if not entries:
        raise SystemExit("no entries selected")

    # Orientation is left unflipped here. The reviewer package applies its own seeded
    # execution_x/execution_y swap on top, so flipping twice would only obscure which
    # layer a given presentation order came from.
    written, refused = [], []
    for entry in entries:
        feature, task_id = entry["feature"], entry["task_id"]
        destination = args.output / feature / task_id / "workspace"
        destination.mkdir(parents=True, exist_ok=True)
        try:
            result = prepare_evidence_workspace(entry["run_a"], entry["run_b"], destination)
        except (InputRefusal, FileNotFoundError) as error:
            refused.append((f"{feature}/{task_id}", str(error)))
            continue
        written.append({"feature": feature, "task_id": task_id, "blind_map": result["blind_map"]})
        print(f"{feature}/{task_id}", flush=True)

    (args.output / "review-root.json").write_text(
        json.dumps(
            {
                "schema": "human-trace-review-root-v1",
                "manifest": str(args.manifest),
                "pair_count": len(written),
                "pairs": written,
                "refused": [{"pair": pair, "reason": reason} for pair, reason in refused],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    for pair, reason in refused:
        print(f"REFUSED {pair}: {reason}", file=sys.stderr)
    print(f"wrote {len(written)} pairs to {args.output}" + (f", refused {len(refused)}" if refused else ""))
    if refused:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
