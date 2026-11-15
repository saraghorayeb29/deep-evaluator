#!/usr/bin/env python3
"""Frozen Agent-as-a-Judge pins, defined once and imported by both stages.

These six values pin the Agent-as-a-Judge baseline to the exact upstream
configuration the paper reports. A reviewer greps for them to confirm the
experiment was frozen, so they must have a single definition: a duplicated pin
that drifts between the run stage and the compare stage is a credibility problem
out of proportion to the effort of avoiding it. ``run_native.py`` (which invokes
the author code) and ``evaluate.py`` (which scores its output) both import from
here.
"""

from __future__ import annotations

# Pinned upstream checkout (metauto-ai/agent-as-a-judge).
SOURCE_COMMIT = "43c2fa7b84ef0c1522e8250576e6798bace29dd0"
# gray_box evidence setting with efficient (no-planning) judging (EXPERIMENTS.md).
SETTING = "gray_box"
PLANNING = "efficient (no planning)"
# One vote per requirement; agreement ratio is therefore always 1.0 (EXPERIMENTS.md).
MAJORITY_VOTE = 1
CRITICAL_THRESHOLD = 0.5
# Frozen evaluator model, shared with every other method (EXPERIMENTS.md Fixed roles).
FROZEN_EVALUATOR_MODEL = "vertex/claude-opus-4-8"

__all__ = [
    "SOURCE_COMMIT",
    "SETTING",
    "PLANNING",
    "MAJORITY_VOTE",
    "CRITICAL_THRESHOLD",
    "FROZEN_EVALUATOR_MODEL",
]
