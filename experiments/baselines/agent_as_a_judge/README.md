# Agent-as-a-Judge requirement-completion baseline

This baseline directly invokes the authors' unchanged `scripts/run_aaaj.py` from `metauto-ai/agent-as-a-judge` commit `43c2fa7b84ef0c1522e8250576e6798bace29dd0`. It judges one validated common run at a time. Pairwise comparison is separate downstream analysis.

## Native execution

`run_native.py` verifies that the upstream root is a clean checkout at the pinned commit and checks SHA-256 hashes for the entrypoint, executed modules, prompts, configuration, provider, truncation utility, and DevAI trajectory schema. The CLI reads `AAAJ_UPSTREAM_ROOT` and defaults to `/tmp/aaaj-src`; `--upstream-root` overrides it. It verifies the checkout again after execution and sets `PYTHONDONTWRITEBYTECODE=1`; the pinned source is never edited.

For each run, it uses the shared requirement-input builder to create the exact score-blind allowlist:

```text
judge_input/
├── task.txt
├── final_response.txt
├── raw_trace.jsonl
├── requirements.json
└── artifacts/
```

It then creates one temporary released DevAI structure:

```text
benchmark/
├── devai/instances/instance.json
├── workspaces/candidate/instance/
├── trajectories/candidate/instance.json
└── judgment/candidate/agent_as_a_judge/gray_box/instance.json
```

The mapping preserves the allowed task text, requirement IDs, descriptions and prerequisite lists, all trace events, and all workspace artifact bytes. Every trace event is mapped by source semantics: user text to `user_message`, assistant text to `agent.thought`, tool name and arguments to `agent.action`, tool results and observations to `environment`, and a source agent or model identity to `agent_name` when present. The full event is also retained losslessly as audit-only `source_event_json`, which the upstream code does not read. The same deterministic conversion is applied independently to both comparison arms. Stable relative paths are exposed to the author code while each physical execution remains isolated in a new temporary directory. Run metadata, release identity, diffs, benchmark scores, and other non-allowlisted evidence are not staged.

The conversion neither truncates nor summarizes source content. The unchanged pinned `text_retrieve.py` remains the only truncation mechanism and applies independent middle-drop limits of 300 tokens for `user_message`, 50 for `agent.action`, 100 for `agent.thought`, and 100 for `environment`.

The subprocess command is fixed to:

```text
python /tmp/aaaj-src/scripts/run_aaaj.py \
  --developer_agent candidate \
  --setting gray_box \
  --planning 'efficient (no planning)' \
  --benchmark_dir benchmark \
  --majority_vote 1 \
  --critical_threshold 0.5
```

No provider, prompt, reader, workflow, parser, or scoring code is patched or reimplemented. The subprocess writes the native judgment JSON, which `run_native.py` returns unchanged.

## Environment

Install the pinned repository into an isolated environment without modifying its checkout:

```bash
uv venv /tmp/aaaj-venv --python 3.11
uv pip install --python /tmp/aaaj-venv/bin/python /tmp/aaaj-src
```

The unchanged author provider reads these required variables:

```bash
export DEFAULT_LLM='openai/vertex/claude-opus-4-8'
export OPENAI_API_BASE='http://127.0.0.1:18080/openai/v1'
export OPENAI_API_KEY='local-bifrost'
```

`run_native.py` rejects any other model or non-loopback endpoint. Run one validated common execution as follows:

```bash
/tmp/aaaj-venv/bin/python experiments/baselines/agent_as_a_judge/run_native.py \
  --run /path/to/common-run \
  --upstream-root /tmp/aaaj-src \
  --out /path/to/native-judgment.json
```

## Downstream comparison

`evaluate.py` contains no judgment implementation. After two common runs have independently produced native judgment JSON files, it validates their native requirement and `judge_stats` metadata, computes independent completion as a diagnostic, applies frozen prerequisite closure for dependency-aware completion, and compares the two dependency-aware totals.

```bash
python experiments/baselines/agent_as_a_judge/evaluate.py \
  --requirements /path/to/frozen-requirements.json \
  --judgment-a /path/to/A-native.json \
  --judgment-b /path/to/B-native.json \
  --out /path/to/comparison.json
```

Malformed, incomplete, or mismatched native outputs produce `cannot_judge`. The comparison never invokes the baseline and never places both executions in one author-code run.

The subprocess integration test uses a deterministic fixture entrypoint. It verifies command, staging, environment, isolation, and native-output collection without making a model call. A live acceptance run is separate evidence and is not part of the unit-test suite.
