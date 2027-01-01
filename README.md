# Deep Evaluator

Deep Evaluator compares two versions of a coding agent on the same task. It reads the full execution trace of each version, judges which version performed better, and then inspects both source trees and Git diffs to isolate the code change responsible for the behavioural difference.

Benchmark pass rates show whether a release moved a score, not how behaviour changed or which commit caused it.

![Two runs of the same task go to three blinded reviews, and each review inspects the source code only after its verdict](studies/results/codex_features/figures/pipeline.png)

## Design

The judge runs as an agent with shell access so it can search long traces and inspect generated files. Release labels are stripped before comparison, and the judge commits to a verdict before viewing any source code so diff knowledge cannot bias the comparison.

When the judge records a directional difference, the same session receives read access to both Git worktrees to identify the responsible change, or report that no code change explains the difference. Each pair runs across repeated blinded reviews in swapped orders, and the majority label determines the outcome.

## Repository layout

- `experiments/` contains the CLI (`cli.py`), trace adapters (`harness_runs.py` for Codex, Claude Code, Hermes Agent, and Inspect AI `.eval`/`.json` logs), and the two-stage evaluator (`evaluator/`).
- `studies/` holds the study runners, distraction controls, and figure scripts.
- `tests/` contains the unit and contract test suite.
- `docs/STUDY.md` documents the experimental setup, quantitative results, and limitations.

## Findings in brief

Across Codex CLI feature pairs and a controlled agent with one planted fault among unrelated edits, the judge identified clear regressions reliably and subtle faults less often. When it missed a fault, it reported no causal change rather than blaming an unrelated diff. Because agent runs vary from one trial to the next, a release decision requires repeated runs of each version rather than a single pair.

## Quickstart

Install the package locally to convert traces (Codex, Claude Code, Hermes Agent, or Inspect AI `.eval`/`.json` logs) and validate run directories:

```bash
pip install -e .
deep-evaluator adapt inspect path/to/run.eval runs/run_a --sample-id 1
deep-evaluator check runs/run_a runs/run_b
```

To run the sandboxed judge against two runs and two source trees, build and run the container (Claude Agent SDK or Codex CLI backend):

```bash
docker build -t deep-evaluator .
mkdir -p judgments
docker run --rm \
  -e ANTHROPIC_BASE_URL -e ANTHROPIC_API_KEY \
  -v "$PWD/runs:/in:ro" -v "$PWD/judgments:/out" \
  deep-evaluator judge --backend claude \
    --run-a /in/run_a --run-b /in/run_b --source-a /in/source_a --source-b /in/source_b \
    --out /out/my-pair
```

Full backend flags, input contracts, and study reproduction commands live in [docs/STUDY.md](docs/STUDY.md#run-the-judge-on-your-own-harness).
