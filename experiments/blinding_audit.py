#!/usr/bin/env python3
"""Stage every run of a replicate through the judge-input builder and report which pairs it refused.

No rule lives here. The blinding rule is experiments/judge_input.py (mask_study_paths, then find_arm_tells,
refusing on any tell); this script only runs that builder ahead of a launch so refusals are seen before
judging starts instead of during it. Report and exit non-zero on any refusal; never rewrite.

    python -m experiments.blinding_audit <results_root> <feature>:<rep> [...]
"""
from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path

from experiments.judge_input import ArmTellError, build_full_trace_input


def main(argv: list[str]) -> int:
    root = Path(argv[0])
    refused: list[tuple[str, str]] = []
    total = 0
    for spec in argv[1:]:
        feature, rep = spec.split(":")
        for run in sorted((root / "execution" / feature / f"runs-rep{rep}").glob("run_*")):
            total += 1
            tmp = Path(tempfile.mkdtemp())
            try:
                build_full_trace_input(run, tmp / "evidence")
            except ArmTellError as error:
                refused.append((run.name, str(error)))
            finally:
                shutil.rmtree(tmp, ignore_errors=True)
    print(f"{total} runs staged, {len(refused)} refused")
    for name, reason in refused:
        print(f"  {name}: {reason[-200:]}")
    return 1 if refused else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
