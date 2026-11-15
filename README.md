# Deep Evaluator

Experiment code for Deep Evaluator, a method that compares two versions of an agent harness and explains the difference.

When a harness changes (a prompt, a tool, memory, context handling), a benchmark score says whether the result moved. It does not say how the agent's behavior changed or which code change caused it. Deep Evaluator answers both questions in two steps:

1. **Blinded behavioral review.** A tool-using judge receives the complete traces of both versions on the same task, with version labels removed. It investigates the evidence with its own shell and returns a verdict.
2. **Attribution.** After a directional verdict, the same judge session receives both source trees and states which code change explains what it saw.

Each pair is judged three times in fresh sessions, and a verdict needs a 2-of-3 majority.

This repository holds the code. The paper is in preparation, and the study protocol, the results and the benchmark-derived inputs are released with it.

## What is here

| Path | Contents |
|---|---|
| `experiments/evaluator/` | The frozen judge, the attribution turn, the schedule builder and the judging driver |
| `experiments/judge_input.py`, `experiments/blinding_audit.py` | Score-blind judge inputs, and the audit that checks no version label or source path reaches the judge |
| `experiments/analysis/agreement.py` | Agreement with a reference: raw agreement, Cohen's kappa, and a seeded task-cluster bootstrap |
| `experiments/analysis/rep0_assumption_checks.py` | Checks on repeated judgments: order effects, ties, and how far judgments of one pair agree |
| `experiments/scoring/` | Native scorers for AppWorld, LongBench v2, SciVisAgentBench and a warning-visibility task set |
| `experiments/baselines/` | MT-Bench pairwise judging (FastChat) and Agent-as-a-Judge, run as unchanged pinned upstream code |
| `experiments/ablations/` | The judge without tools; the judge without Git is a flag on the frozen judge |
| `experiments/human_review/` | A blinded two-reviewer package for collecting human reference labels |
| `experiments/infra_audit.py`, `experiments/validate_run.py` | Outcome-blind checks that exclude runs broken by infrastructure faults |
| `tests/` | 165 tests that make no model calls |

Code layout and run commands are in [`experiments/README.md`](experiments/README.md).

## Design choices

- **The judge sees evidence, never labels.** Model inputs are allowlisted copies that exclude scores, diffs, release labels and source paths. `blinding_audit.py` checks the copies.
- **Behavior first, code second.** The judge gives its behavioral verdict before it sees any source code, so the diff cannot bias the verdict.
- **Baselines run as their authors wrote them.** The FastChat and Agent-as-a-Judge code is pinned by commit and file hash. Tests check the pins when the upstream checkouts are present.
- **Infrastructure faults are not results.** A run that failed on a transport error or a missing artifact is excluded on both arms, and the reason is recorded.
- **Statistics respect the design.** Uncertainty comes from resampling tasks, because judgments of one task are not independent.

## Tests

```bash
python -m pip install -e . pytest
python -m pytest -q
```

Six tests skip without the pinned FastChat and Agent-as-a-Judge checkouts, an archived schedule, or matplotlib. [`experiments/README.md`](experiments/README.md) explains how to supply the checkouts.

## Benchmark data

No benchmark data is in this repository. The AppWorld authors ask that their tasks and API documentation stay out of plain text online, so every file derived from them is left out. To use the human review package on AppWorld runs, generate `tool_descriptions.json` from your own AppWorld installation with `experiments/human_review/extract_tool_descriptions.py`.

## License

MIT. See [`LICENSE`](LICENSE).
