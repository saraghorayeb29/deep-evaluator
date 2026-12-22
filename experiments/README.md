# Deep Evaluator implementation

This README covers code layout and execution. Code comments that cite `EXPERIMENTS.md` refer to the study protocol, which is released with the paper.

## Layout

```text
cli.py                          the deep-evaluator command: judge, check, adapt
harness_runs.py                 run-directory contract and the Codex, Claude and Hermes trace adapters
validate_run.py                 validate one preserved execution
judge_input.py                  build score-blind model inputs
infra_audit.py                  outcome-blind infra gate over packaged runs
trace_collection/               capture execution traces and artifacts
adapters/                       convert native benchmark outputs (warning_visibility is current;
                                asi_bench and autoresearch_eval belong to the retired 2026-09-02 pilot)
baselines/                      external methods run as pinned author code (FastChat, Agent-as-a-Judge)
evaluator/                      Deep Evaluator: frozen judge (Codex CLI or Claude Agent SDK backend),
                                attribution, schedule builder, judging driver
ablations/                      A1 (no agent); A3 (no Git) is a flag on the frozen judge
analysis/                       verdict frame, agreement statistics, figures (no model calls)
human_review/                   two-reviewer blinded review package
```

Each run directory contains `run.json`, `raw_trace.jsonl`, `artifacts/`, `changes.diff`, optional frozen `requirements.json`, and `benchmark_result.json`. Model judges never receive the source run directory. `judge_input.py` creates method-specific allowlisted copies that exclude `run.json`, benchmark results, diffs, release labels, provenance and source paths.

External methods are native FastChat pairwise judging and Agent-as-a-Judge, invoked as unchanged pinned upstream code. Deep Evaluator is blinded full-trace review by a tool-using judge, three fresh sessions per pair with a 2-of-3 majority, and same-session Git-worktree attribution after a directional verdict. The judge model is Claude Opus 4.8 through a pinned local OpenAI-compatible gateway route.

## Running a cohort

```bash
python -m experiments.infra_audit <results_root> warning:0 image:0 deferred:0
python -m experiments.evaluator.build_schedule <results_root> <worktree_root> 0
python -m experiments.evaluator.run_schedule full <results_root>/judging/schedule-rep0-x3.json <results_root>/judging/reviews-rep0-x3
python -m experiments.evaluator.run_schedule a1   <schedule> <out>
python -m experiments.evaluator.run_schedule a3   <schedule> <out>
python -m experiments.analysis.frame --results-root <results_root> --out frame.csv
python -m experiments.analysis.figures --frame frame.csv --out figures/
```

Generated runs, judgments and figures live outside the repository.

## Tests

All tests live under `tests/`, grouped by area, and make no model calls. The experiment code is a package (`experiments`); install it once in editable mode:

```bash
python3 -m pip install -e .
python3 -m unittest discover -s tests -t . -p 'test*.py'
python3 -m compileall -q experiments tests
git diff --check
```

Two source-conformance fixture integrations require clean pinned upstream checkouts. Set `FASTCHAT_SRC` and `AAAJ_UPSTREAM_ROOT` to override their defaults, `/tmp/fastchat-src` and `/tmp/aaaj-src`. If a checkout is absent, only its source-dependent tests are skipped; if present, revision, cleanliness, hashes, and the fixture invocation are checked. Run in an isolated Python 3.11 environment with `numpy`, `tqdm` and `matplotlib`:

```bash
uv venv /tmp/deep-evaluator-tests --python 3.11
uv pip install --python /tmp/deep-evaluator-tests/bin/python numpy tqdm matplotlib
/tmp/deep-evaluator-tests/bin/python -m pip install -e .
FASTCHAT_SRC=/tmp/fastchat-src AAAJ_UPSTREAM_ROOT=/tmp/aaaj-src PYTHONDONTWRITEBYTECODE=1 \
  /tmp/deep-evaluator-tests/bin/python -m unittest discover -s tests -t . -p 'test*.py'
```

`PYTHONDONTWRITEBYTECODE=1` keeps the upstream checkouts free of generated `__pycache__` files.
