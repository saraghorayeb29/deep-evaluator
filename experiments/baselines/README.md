# External evaluator baselines

MT-Bench model-facing inputs are generated as temporary native FastChat data files; source run directories are never exposed.

| Method | Pinned source | Preserved behavior | Study adaptation |
|---|---|---|---|
| MT-Bench absolute | FastChat `587d5cfa1609a43d192cedb8441cac3c17db105d`, `single-v1` | Unchanged `gen_judgment.py` in `single` mode; native JSONL retained | Native scores may be compared only in downstream analysis |
| MT-Bench pairwise | Same FastChat revision, `pair-v2` | Unchanged `gen_judgment.py` in `pairwise-all` mode, including both answer orders; native JSONL retained | Any release-label reconciliation is downstream analysis |
| Agent-as-a-Judge | `metauto-ai/agent-as-a-judge` `43c2fa7b84ef0c1522e8250576e6798bace29dd0` | Gray-box efficient workflow, exact upstream prompts, locate/read/retrieve/judge sequence, requirement-level labels | Compare dependency-aware Requirements Met; independent Requirements Met is diagnostic |

For MT-Bench, the loopback OpenAI-compatible transport maps FastChat's supported `gpt-4` judge name to the frozen `vertex/claude-opus-4-8` Bifrost route at `http://127.0.0.1:18080/openai/v1`. FastChat source, prompts, parsing, scoring and ordering remain unchanged. There is no model fallback. The provenance artifact retains the FastChat-side `judge_model` alias and separately records the resolved evaluator route and gateway base URL.

## Evidence and outputs

- MT-Bench methods see final responses only.
- MT-Bench questions are emitted with category `general`, not `math`. FastChat routes a question to its reference-guided prompts only when the category is in `NEED_REF_CATS` (`math`, `reasoning`, `coding`, `arena-hard-200`; `common.py` at the pinned commit). The study tasks carry mathematical content but have no gold reference answer for the reference-guided math prompt to compare against, and the pinned protocol is the reference-free comparison, so `general` keeps the pinned `single-v1` / `pair-v2` prompts in play. Categorising these tasks as `math` would silently switch FastChat to `single-math-v1` / `pair-math-v1` and move every baseline number. The category is a named constant (`MT_BENCH_CATEGORY`) with a pinning test.
- Agent-as-a-Judge sees one execution's frozen requirements, trace and artifacts at a time; A and B are staged separately.
- Agent-as-a-Judge receives the identical deterministic trajectory conversion for both arms. Source user text, assistant text, tool calls, tool observations, and agent/model identity map to the released `user_message`, `agent.thought`, `agent.action`, `environment`, and `agent_name` channels. The complete source event remains in the audit-only `source_event_json` field.
- Conversion does not truncate or summarize channel content. The unchanged upstream `text_retrieve.py` applies its own middle-drop budgets independently: 300 tokens for `user_message`, 50 for `agent.action`, 100 for `agent.thought`, and 100 for `environment`.
- Benchmark outcomes, source differences, release identity and source paths remain hidden.
- Malformed or incomplete common runs fail before FastChat is invoked.

## Native MT-Bench execution

`fastchat_native.py` validates the common run pair, writes only a synthetic question ID, the task and the two final responses into a temporary native `data/<bench>/` tree, verifies the clean pinned checkout and source hashes, invokes the pinned `gen_judgment.py` for `single` and `pairwise-all`, and collects the native JSONL files plus provenance.

```bash
python experiments/baselines/fastchat_native.py \
  --run-a /path/to/run-a \
  --run-b /path/to/run-b \
  --output-dir /external/results/mtbench-pair
```

The output directory must not already exist. The checkout defaults to `/tmp/fastchat-src`; set `FASTCHAT_SRC` to change the CLI default or pass `--fastchat-root` explicitly. Install the pinned revision's `model_worker,llm_judge` dependencies in the selected Python environment and configure the external compatibility transport before a live run. `FASTCHAT_SOURCE.json` is the immutable revision and consumed-file hash record.

Agent-as-a-Judge's detailed source hashes, staging contract and CLI are documented beside its implementation in `agent_as_a_judge/README.md`.
