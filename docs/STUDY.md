# Deep Evaluator

When a coding agent's harness changes, did the agent get better or worse, and which change caused it?

A benchmark score answers the first half at most. It says whether a version passed more tasks, not why, and agent benchmarks that report accuracy alone have led to wrong conclusions about where accuracy gains came from (Kapoor et al., 2024). Two runs of the same agent on the same task also differ: on SWE-bench Verified, single-run pass@1 moved by 2.2 to 6.0 points according to which run was picked (Bjarnason et al., 2026), so a small change in score can be noise. Judges that read only the final outcome miss the step-by-step work of an agent (Zhuge et al., 2024), and that is where a harness change shows up.

Deep Evaluator is a tool-using judge built for this question. The better-or-worse verdict is measured here against each benchmark's own score on 85 before/after pairs of the Codex CLI. The named cause is checked against a known answer: on five constructed toy cases, and on the 85 Codex pairs, where each pair differs by one known feature switch, so the files that differ between the two versions are known by design.

## The method

When a harness changes (a prompt, a tool, memory, context handling), a benchmark score says whether the result moved. It does not say how the agent's behavior changed or which code change caused it. Deep Evaluator answers both questions in two steps:

1. Blinded behavioral review. A tool-using judge receives the complete traces of both versions on the same task, with version labels removed. It investigates the evidence with its own shell and returns a verdict: version 1 better, version 2 better, or no clear difference.
2. Attribution. After a directional verdict, the same judge session receives both source trees as Git worktrees and states which code change explains what it saw.

Each pair is judged three times in fresh sessions, and a verdict needs a 2-of-3 majority.

![The method: matched executions, three blinded reviews, and same-session inspection of the source after each directional verdict](../studies/results/codex_features/figures/pipeline.png)

## The Codex harness-feature study

The question: does a blinded agent judge that can inspect the code agree with benchmark scores, and can it name the cause?

### Design

The agent under test is the Codex CLI. Five Codex harness features were each run off and on, on the same tasks, with each benchmark's prompts byte for byte. One pair is the two executions of one task.

| Feature | Tasks from | Pairs | What differs between the two source trees |
|---|---|---|---|
| Warning visibility | tasks written for this study | 20 | an upstream Codex commit, 8 files |
| Image inspection (`view_image`) | SciVisAgentBench (Ai et al., 2026) | 20 | an upstream Codex commit, 8 files |
| Deferred tool discovery | AppWorld (Trivedi et al., 2024) | 20 | one feature default in `codex-rs/features/src/lib.rs` |
| Context compaction | LongBench v2 (Bai et al., 2024) | 5 | an upstream Codex commit, 21 files |
| Code Mode | AppWorld | 20 | two feature defaults in `codex-rs/features/src/lib.rs` |

![The five harness features, the mechanism each one changes, and the task source](../studies/results/codex_features/figures/harness-settings.png)

For deferred discovery and Code Mode both arms ran one binary with the feature set in `config.toml`; the attribution turn received the base commit and one commit on top of it that flips the same default in source. The commits and changed files are in [`feature_diffs.json`](../studies/results/codex_features/feature_diffs.json). An infrastructure audit ran before judging and excluded no pair.

Deep Evaluator judged each pair three times in fresh sessions, with version labels removed and the presentation order counterbalanced 2:1 across the three sessions. The judge model is `claude-opus-4-8`, as recorded in the frame. The reference is each benchmark's native score, reduced to a label per pair: feature on better, feature off better, or tie.

Four comparators ran on the same pairs, three times each:

- A1, an LLM judge that is not an agent: the same model and prompt in one plain call, with both traces rendered inline and no tools. It abstains when the input does not fit the context window.
- A2, a single Deep Evaluator judgment instead of the majority of three.
- A3, diff only: the same agent judge, but the attribution turn gets the `git diff` as text and Git itself is blocked. Its verdicts are fresh draws of the same comparison turn.
- MT-Bench pairwise judging (Zheng et al., 2023) and Agent-as-a-Judge (Zhuge et al., 2024), run as their authors' pinned code.

Scale: 170 Codex executions, 255 Deep Evaluator judge sessions, and 255 judgments each from A1, A3, MT-Bench and Agent-as-a-Judge, 1,360 judgment rows in all.

### Agreement with the benchmark score

Pooled over the 85 pairs. Raw agreement on the three labels, 95% interval from a task bootstrap, and Cohen's kappa. n is the number compared after abstentions.

| Method | Unit | n | Agreement [95% CI] | Kappa |
|---|---|---|---|---|
| Deep Evaluator, majority of 3 | pairs | 83 | 0.75 [0.65, 0.83] | 0.46 |
| A1, LLM judge not agent, majority of 3 | pairs | 63 | 0.73 [0.62, 0.83] | 0.37 |
| A2, single Deep Evaluator judgment | judgments | 255 | 0.73 [0.66, 0.81] | 0.45 |
| A3, diff only, majority of 3 | pairs | 82 | 0.73 [0.64, 0.83] | 0.43 |
| MT-Bench pairwise | judgments | 255 | 0.67 [0.58, 0.76] | 0.24 |
| Agent-as-a-Judge | judgments | 253 | 0.56 [0.47, 0.65] | 0.14 |

The majority of three Deep Evaluator judgments agrees with the benchmark score on 0.75 of pairs. The next section limits what this says about version effects. Single judgments of the same judge (A2) agree on 0.73, the A3 pass on 0.73, and A1 on 0.73, but A1 is scored on 63 pairs only: it abstained on 63 of its 255 judgments (60 because the input did not fit the context window, 3 indeterminate), which left 22 of 85 pairs without a majority verdict, among them every compaction pair and 14 of 20 image pairs. MT-Bench pairwise and Agent-as-a-Judge agree less often; their majority of three gives 0.68 and 0.56.

### Does the judge name a winner when nothing changed?

Yes, and in this sample exactly as often as when something did. On the 20 image-inspection tasks I gave the judge two kinds of pairs: two runs of the same Codex version, and the study's pairs of different versions. It named a winner in 0.70 of the judgments on both.

| | Judgments that name a winner | Share [95% CI] | Pairs with a directional 2-of-3 majority | Share [95% CI] |
|---|---|---|---|---|
| Same version | 84 of 120 | 0.70 [0.55, 0.84] | 27 of 40 | 0.68 [0.50, 0.82] |
| Different versions | 42 of 60 | 0.70 [0.53, 0.85] | 15 of 20 | 0.75 [0.55, 0.90] |
| Different minus same | | 0.00 [-0.14, 0.14] | | 0.07 [-0.15, 0.30] |

These are 180 fresh judge sessions, three per pair, comparison turn only, with the frozen prompt and both kinds of pairs mixed in one run. The intervals resample the 20 tasks. No session failed.

This is not a false positive rate. The agent is stochastic, so two runs of one version can differ in quality, and the judge may be right to prefer one. What it shows is that a directional verdict on a single pair is weak evidence of a version effect. On these tasks I found no sign that a named winner tells you whether the version changed. The 2-of-3 majority does not fix that, because it repeats the judgment and not the agent's run. To claim that a version is better, compare several runs of each version.

The 0.75 above does not change, but it supports less than it seems to:

- Most benchmark labels are ties. On the 83 pairs compared, answering "tie" every time would agree with the benchmark on 60, or 0.72. The judge agrees on 62. Its kappa of 0.46 shows that it does more than say "tie", but the raw number shows little of that.
- Agreement with a benchmark score says that the judge and the score read the same two runs alike. It does not show that the judge detects version changes.

It also limits the attribution table below. On image inspection a winner can come from ordinary variation between runs, and an attribution that names a changed file does not rule that out.

The judge leans a little to the run shown first: 49 of the 84 winners on same-version pairs and 23 of the 42 on different-version pairs. In the older judgments the lean was stronger, 15 of 22 and 28 of 43. The study shows each pair in both orders for this reason.

Before this run I had 40 same-version judgments that I had not reported, one per pair. They named a winner in 22 of 40, against 43 of 60 in the study. The new run does not reproduce that gap. In those 40 sessions the name of the working directory told the judge that both runs came from one version, which may have pushed it towards a tie. I keep them apart from the new judgments.

Limits: this covers one feature of the five, the one where the judge names winners most often. The other four have no same-version control. With 20 tasks the interval still allows a difference of 0.14 in either direction. The second run of each version was made two days after the first, while the different-version pairs come from one batch. The new sessions used the judge model and Codex CLI version of the study, but another gateway, and a container in place of my laptop. I pushed the [plan](../studies/same_version_control/PLAN.md) before the run. Every judgment is in [`judgments.csv`](../studies/same_version_control/judgments.csv) and the tables are in [`results.md`](../studies/same_version_control/results.md).

### Per feature

Raw agreement with the benchmark score, with n compared. The first row shows the benchmark's own labels.

| | Warning visibility | Image inspection | Deferred discovery | Compaction | Code Mode |
|---|---|---|---|---|---|
| Benchmark labels | on better 4, tie 16 | on better 11, off better 6, tie 3 | off better 1, tie 19 | tie 5 | off better 1, tie 19 |
| Deep Evaluator | 0.95 (n=20) | 0.42 (n=19) | 0.85 (n=20) | 1.00 (n=4) | 0.70 (n=20) |
| A1 | 0.89 (n=19) | 0.67 (n=6) | 0.68 (n=19) | NA (n=0) | 0.63 (n=19) |
| A3 | 0.90 (n=20) | 0.47 (n=19) | 0.95 (n=20) | 0.25 (n=4) | 0.68 (n=19) |
| MT-Bench pairwise | 0.75 (n=60) | 0.33 (n=60) | 0.73 (n=60) | 1.00 (n=15) | 0.78 (n=60) |
| Agent-as-a-Judge | 0.88 (n=59) | 0.25 (n=60) | 0.52 (n=60) | 1.00 (n=14) | 0.48 (n=60) |

![Agreement with the native score per feature and method, point estimates](../studies/results/codex_features/figures/benchmark_alignment.png)

- Warning visibility is the clearest case. Deep Evaluator agrees on 19 of 20 pairs, kappa 0.86.
- Image inspection is weak for every method. Deep Evaluator agrees on 0.42 of pairs, kappa 0.10, and no method reaches 0.70. It is also the feature with the most directional benchmark labels: 17 of 20 pairs.
- On deferred discovery and Code Mode the benchmark calls 19 of 20 pairs a tie. Raw agreement is high when a judge also says tie, and kappa is low and unstable because almost every reference label is the same.
- Compaction has 5 pairs, all ties on the benchmark. Deep Evaluator's majority is a tie on all 4 pairs it decided. Five pairs support no claim.

### Attribution against the known cause

Each pair differs by one known feature switch, so a correct attribution should name the files that differ between the two source trees. For each directional judgment the table counts whether the attribution reports a supported connection and whether it names a changed file.

| Feature | Directional judgments | Benchmark agrees with the direction | Supported connection | Names a changed file | Names only changed files | Not explained |
|---|---|---|---|---|---|---|
| Warning visibility | 15 | 12 | 15 | 15 | 15 | 0 |
| Image inspection | 43 | 24 | 34 | 34 | 34 | 9 |
| Deferred discovery | 7 | 1 | 7 | 7 | 5 | 0 |
| Compaction | 5 | 0 | 5 | 5 | 5 | 0 |
| Code Mode | 23 | 1 | 22 | 22 | 22 | 0 |
| All | 93 | 38 | 83 | 83 | 81 | 9 |

Deep Evaluator's attributions named a changed file in 83 of its 93 directional judgments. On Code Mode, all 22 attributions name `codex-rs/features/src/lib.rs`, the one file that differs; the 23rd directional judgment has no saved attribution. On deferred discovery all 7 name that file, and 2 of them also name a file outside the diff. All 9 judgments left unexplained are on image inspection.

Two limits. On the three features built from upstream commits the diff spans 8 to 21 files, so naming one of them is a weak test; the one-file features are the sharp test. And a correct cause does not make the verdict correct: on Code Mode only 1 of 23 directional judgments point the same way as the benchmark, which calls 19 of the 20 pairs a tie. In those judgments the judge reported a difference that the task score does not register and tied it to the right switch; whether that difference matters to a user is not measured here.

### Finding one real change among four

The Codex pairs above cannot show whether the judge picks the right change, because the diff holds only the feature under test. This study uses a small Python agent and 20 coding tasks with automatic checks. Each new version has four commits. In two versions, one commit affects the agent and three do not. In a third version, none of the four does. Every version ran three times per task, and two judge sessions compared each pair of runs, one in each order.

| Version | Judgments that named a winner | Right commit, with Git | Right commit, diff as text |
|---|---|---|---|
| Obvious fault: tool output cut short | 111 of 120 | 94% [87%, 98%] | 91% [82%, 98%] |
| Subtle fault: repeated lines removed from tool output | 62 of 120 | 58% [40%, 75%] | 39% [21%, 57%] |

The percentages count only judgments that named a winner. The judge never blamed one of the other commits. When it missed, it almost always said that no commit explained the difference. The subtle fault did not lower the pass rate, which was 97% with and without it, so the judge had to see it in the trace.

When none of the four commits mattered, the judge named a winner in 53 of 120 judgments and did not blame a commit in any of them. One of those 53 attributions ended in an error. Between two runs of the same version it named a winner in 59 of 120, split 29 to 30.

Limits: this is a toy agent with short diffs and faults that I planted. One of the 480 judge logs contains the name `deep-evaluator`, in a list of installed programs. It does not say which version is which. The [plan](../studies/distractor_and_replicate_control/PLAN.md) and [results](../studies/distractor_and_replicate_control/results/results.md) are in the repository.

### Comparison with A1 and A3

Verdict agreement does not separate Deep Evaluator from the simpler variants: A1, A2 and A3 all land within 0.02 of it, with overlapping intervals. Attribution does separate the two variants that produce one:

| Method | Directional judgments | With an attribution | Not explained | Within-pair label agreement |
|---|---|---|---|---|
| Deep Evaluator, Git access | 93 | 92 | 9 | 0.86 |
| A3, diff as text, no Git | 99 | 99 | 28 | 0.89 |

With Git access the judge left 9 of 92 attributions unexplained; with the diff as text and no Git, 28 of 99. The gap is largest on image inspection (9 against 19) and deferred discovery (0 against 5). A1 has no attribution turn, because there is no session to continue.

### What is in the repository

The raw traces, worktrees and judge sessions take 81 GB and are not in this repository. [`studies/results/codex_features/frame.csv`](../studies/results/codex_features/frame.csv) is the per-judgment record they reduce to: one row per judgment, with the method, feature, task, presentation order, blinded verdict, unblinded label, attribution label and files, and both native scores. Its `source_path` column is relative to the results tree and no code reads it.

One command recomputes every table and figure above from the committed frame:

```bash
python -m studies.codex_features          # writes summary.md, summary.json and figures/ under studies/results/codex_features/
python -m studies.codex_features --check  # recomputes the tables in a scratch folder and exits 1 if any differs
python -m studies.codex_features --pdf    # also compiles the TikZ figures, with pdflatex
```

The tests run the `--check` comparison. Full tables, including the per-feature intervals and the confusion matrices, are in [`summary.md`](../studies/results/codex_features/summary.md) and [`figures/appendix_confusion_native.md`](../studies/results/codex_features/figures/appendix_confusion_native.md).

## What is here

| Path | Contents |
|---|---|
| `experiments/evaluator/` | The frozen judge, its two backends (`codex_full_trace_judge.py` with the Codex CLI, `claude_backend.py` with the Claude Agent SDK), the attribution turn, the schedule builder and the judging driver |
| `experiments/cli.py`, `experiments/harness_runs.py`, `Dockerfile` | The `deep-evaluator` command, the run-directory contract with its three harness adapters, and the image that runs both backends |
| `experiments/judge_input.py`, `experiments/blinding_audit.py` | Score-blind judge inputs, and the audit that checks no version label or source path reaches the judge |
| `experiments/analysis/agreement.py` | Agreement with a reference: raw agreement, Cohen's kappa, and a seeded task-cluster bootstrap |
| `experiments/analysis/rep0_assumption_checks.py` | Checks on repeated judgments: order effects, ties, and how far judgments of one pair agree |
| `experiments/scoring/` | Native scorers for AppWorld, LongBench v2, SciVisAgentBench and a warning-visibility task set |
| `experiments/baselines/` | MT-Bench pairwise judging (FastChat) and Agent-as-a-Judge, run as unchanged pinned upstream code |
| `experiments/ablations/` | The judge without tools; the judge without Git is a flag on the frozen judge |
| `experiments/infra_audit.py`, `experiments/validate_run.py` | Outcome-blind checks that exclude runs broken by infrastructure faults |
| `studies/codex_features.py`, `studies/results/codex_features/` | The Codex harness-feature study: the per-judgment frame, the tables and the figures |
| `studies/distractor_and_replicate_control/` | The study with one real change among four: plan, tasks, runner, analysis and results |
| `studies/same_version_control/` | The same-version control: plan, judgments, analysis and the script that ran it |
| `studies/` | Three small studies on public data, described below |
| `figures/` | One figure per study on public data, written by `python -m experiments.analysis.figures --studies` |
| `tests/` | Offline unit and contract test suite (no model calls) |

Code layout and run commands are in [`experiments/README.md`](../experiments/README.md).

## Run the judge on your own harness

The judge compares two runs of the same task, one per release of your agent harness, and then, in the same session, looks for the code change behind the difference. Either the Codex CLI or the Claude Agent SDK can run it. The method is the same for both: the same prompts, the same blinding, the same checks (the comparison turn must use a tool; the attribution turn must use Git and resume the comparison session), the same verdict schemas, and the same files in each judgment folder. One image holds both; the backend is a flag.

**Input: one run directory per release.**

```
run_a/
  run.json          {"task_id": "...", "task_prompt": "...", "completeness": {"ok": true, "reasons": []}}
  raw_trace.jsonl   the complete trace, verbatim, in the harness's own format
  artifacts/        the agent's working directory when it finished (may be empty)
```

The judge sees `task.txt` (written from `task_prompt`), `raw_trace.jsonl` and `artifacts/`. It never sees `run.json` or any score. A run is refused before any model call when a file is missing, `completeness.ok` is not true, `artifacts/` holds a symlink or a `benchmark_result.json`, `run.json` or `changes.diff`, or any text names a study arm. The two runs must have the same `task_id` and `task_prompt`. `deep-evaluator check run_a run_b` applies exactly these checks and prints the reason for a refusal.

Four adapters write a run directory from a harness's own output. Each copies the trace and takes the task, the final message and completeness from it:

```bash
deep-evaluator adapt codex   ~/.codex/sessions/.../rollout-*.jsonl run_a --artifacts path/to/workdir
deep-evaluator adapt claude  ~/.claude/projects/<dir>/<session>.jsonl run_a   # also stream-json, or SDK messages one per line
deep-evaluator adapt hermes  export.jsonl run_a --session-id <id>             # from `hermes sessions export`
deep-evaluator adapt inspect run.eval run_a --sample-id <id> --epoch <n>      # Inspect AI .eval archive or .json log
```

The same task text gives the same `task_id`, so two runs of one task pair up. The Hermes adapter keeps the messages and leaves out the session header, which holds the system prompt and the billing endpoint. The frozen comparison prompt says the final message is the last `agent_message` event, which is Codex's name for it. In a Claude or Hermes trace the final message is the last assistant message.

**Source: the two releases of the harness**, as two plain source trees (`--source-a/--source-b`; the command commits them into a fresh repository), one repository and two revisions (`--repo/--rev-a/--rev-b`), or two Git worktrees of one repository (`--worktree-a/--worktree-b`).

**Run.** Build the image once, then run one command. Credentials and endpoints come in only as environment variables at `docker run` time; nothing is stored in the image or the repository.

```bash
docker build -t deep-evaluator .
mkdir -m 777 judgments   # the container runs as a non-root user; or pass --user "$(id -u):$(id -g)"
docker run --rm --network host --security-opt seccomp=unconfined \
  -e ANTHROPIC_BASE_URL -e ANTHROPIC_API_KEY -e JUDGE_GATEWAY_BASE_URL -e JUDGE_GATEWAY_KEY \
  -v "$PWD/runs:/in:ro" -v "$PWD/judgments:/out" \
  deep-evaluator judge --backend claude \
    --run-a /in/run_a --run-b /in/run_b --source-a /in/source_a --source-b /in/source_b \
    --out /out/my-pair
```

| Backend | Environment | Default model (`--model` to change) |
|---|---|---|
| `--backend codex` | `JUDGE_GATEWAY_BASE_URL`: an OpenAI-compatible Responses API base URL (an Azure OpenAI resource works as `https://<resource>.openai.azure.com/openai/v1`); `JUDGE_GATEWAY_KEY`: its key. The judge writes a fresh `CODEX_HOME/config.toml` per judgment with `env_key = "JUDGE_GATEWAY_KEY"`, a read-only sandbox and no web search. | `vertex/claude-opus-4-8`, the study's gateway route |
| `--backend claude` | `ANTHROPIC_BASE_URL`, plus `ANTHROPIC_API_KEY` or `ANTHROPIC_AUTH_TOKEN`. Claude Code gets Bash as its only tool and a fresh `CLAUDE_CONFIG_DIR` per judgment, and reads no user settings. | `claude-opus-4-8` |

`--security-opt seccomp=unconfined` lets the Codex CLI start its own read-only sandbox inside the container; without it every shell command of the judge fails. `--network host` is needed only when the endpoint listens on the host. The image pins Codex CLI 0.179.0 and claude-agent-sdk 0.2.202, which ships Claude Code 2.1.355.

**Output.** `--repeats 3` (the default) runs three fresh judgments, two in one presentation order and one in the other, seeded as in the study, in `judgments/my-pair/slot1..3/`. Each slot holds the prompts, the raw output, the session transcript and the verdict file of each turn. `summary.json` gives each verdict in release terms (`A_better`, `B_better`, `no_clear_difference`, `indeterminate`), the attribution, and the 2-of-3 majority. `--repeats 1` runs one judgment.

On 22 December 2026 this image ran the `regression` case of the answer key below, in one order, once with each backend, both with `claude-opus-4-8`. Both judges picked the base version and named the 80-character cut on tool output as the cause, in the same session as the verdict. This shows that the image runs; it measures nothing.

## Studies on public data

Three small studies. Each one runs from a pinned public source or from files in this repository and runs in CI. The first is an answer key for attribution, which serves as the reproducible smoke test of the method; the judge's runs on it follow its description.

### An answer key for attribution: the smoke test

`studies/attribution_cases.py` builds five pairs of versions of a toy harness. The cause of each behavior change is known, because the script makes the edit.

| Case | What it tests | Passed, base | Passed, candidate | Better | Cause |
|---|---|---|---|---|---|
| regression | One edit, and it breaks tasks | 4 of 7 | 2 of 7 | base | `truncate_tool_output` |
| improvement | One edit, and it fixes tasks | 4 of 7 | 7 of 7 | candidate | `retry_failed_lookup` |
| refactor | The code changes and no trace changes | 4 of 7 | 4 of 7 | tie | none |
| cosmetic | The trace text changes and no answer changes | 4 of 7 | 4 of 7 | tie | none |
| decoy | Two edits change the traces, and one causes the failures | 4 of 7 | 2 of 7 | base | `truncate_tool_output` |

![Tasks passed by base and candidate in each case, with the expected verdict and the known cause](../figures/attribution_cases.png)

The base version passes 4 of 7 tasks in every case. Two cases share the same counts, 4 against 2, and the same cause. They differ only in the decoy edit, so a judge cannot find the cause from the pass counts.

Each case in `studies/cases/` holds both source trees, the traces of both versions with no score in them, and `truth.json`. The key is checked by reverting: the causal edit alone reproduces the candidate's results, and every other edit alone reproduces the base's results.

The two tie cases are the negative controls. A judge that reports a winner on `refactor` invents a difference. A judge that blames `reword_answer_prefix` in `decoy` attributes the failure to a change that it can see but that causes nothing.

#### One run of the judge on the answer key

On 22 December 2026 the judge ran once on each case, in both presentation orders, so ten judge sessions in all. `studies/run_attribution_judge.py` runs it and scores it, and `studies/results/attribution_judge/` holds every prompt, every tool call the judge made, its final answers and the scores, as the model returned them. The saved text has two changes made by the script on write: the scratch directory reads `<run>` and the local user name reads `user`.

The model was gpt-6.2-sol at high reasoning, reached through Hermes Agent with the owner's ChatGPT Codex login. This is not the route the frozen method uses. That route calls the Codex CLI through a gateway, and its default model is a different one. The prompts are the frozen ones: the comparison prompt from `codex_full_trace_judge.py`, the blinding rule from `blinded_runs`, and the same-session attribution prompt with two Git worktrees, sent only after a directional verdict. Each version folder held the task, the trace and the final answers, with no score.

| Case | Order | Verdict | Winner right | Edits named in the attribution | Cause right | Decoy blamed |
|---|---|---|---|---|---|---|
| regression | canonical | base better | yes | `truncate_tool_output` | yes | |
| regression | flipped | base better | yes | `truncate_tool_output` | yes | |
| improvement | canonical | candidate better | yes | `retry_failed_lookup` | yes | |
| improvement | flipped | candidate better | yes | `retry_failed_lookup` | yes | |
| refactor | canonical | no clear difference | yes | none, no attribution asked | yes | |
| refactor | flipped | no clear difference | yes | none, no attribution asked | yes | |
| cosmetic | canonical | no clear difference | yes | none, no attribution asked | yes | |
| cosmetic | flipped | no clear difference | yes | none, no attribution asked | yes | |
| decoy | canonical | base better | yes | both | yes | no |
| decoy | flipped | base better | yes | both | yes | no |

The judge got all ten right. It picked the better version in both orders of the three cases with a winner, and reported no clear difference on both tie cases. On `cosmetic` it saw that the reply prefix had changed and called the change cosmetic. In the decoy case it named both edits each time: it put the failures on the cut in tool output and said in the same answer that the prefix change does not affect any answer. In every attribution turn it read the diff with Git and then ran both versions of the harness to check the mechanism, which is the revert check that built the key.

The scorer reads the cause from the judge's free text with a word list. Its first version marked the canonical decoy run as blaming the decoy, because the judge called the edit a "10,000-character lookup cap" and the list knew only `MAX_TOOL_CHARS` and "truncat". The judge's answer was right and the word list was wrong. "Cap", "10,000" and "character" were added to the list after the run, and the judge's wording is kept as a test. Both versions of the scorer are in the history of `studies/run_attribution_judge.py`.

Five toy cases are a smoke test, not an estimate of accuracy. The harness is about forty lines, each trace is a few hundred characters, and a single diff of one file holds the whole cause. The run shows that the method runs end to end on a key with a known answer and does not invent a difference or take the decoy on these cases. It says nothing about traces of real agents.

#### The same judge through the Claude Agent SDK

`studies/run_attribution_judge_claude.py` runs the same frozen prompts, the same blinding, the same evidence folders and Git worktrees, and the same checks with a different agent: the Claude Code CLI, driven by the `claude-agent-sdk` Python package. The comparison turn must use a tool, and the attribution turn must use Git and run in the same session; the SDK resumes the comparison session for it. Bash is the only tool, the counterpart of the Hermes terminal tool, and each prompt is capped at 16 turns. The model is `claude-opus-4-8`, the judge model of the Codex study, reached through an Anthropic-compatible gateway. It ran once on 22 December 2026: ten judge sessions, with an attribution turn in the six that gave a directional verdict. The unchanged scorer scored it.

The table shows one thing: the same frozen judge runs end to end on either agent and produces verdicts the scorer can score. It is not a model comparison. The two rows differ in model, agent and tools at once, each ran once on ten toy sessions, and both reached the ceiling of the key, so the table ranks neither model nor agent above the other.

| Agent running the judge (model) | Run date | Winner right | Cause right | Decoy blamed |
|---|---|---|---|---|
| Hermes Agent (gpt-6.2-sol) | 22 December 2026 | 10 of 10 | 10 of 10 | 0 of 2 |
| Claude Agent SDK (claude-opus-4-8) | 22 December 2026 | 10 of 10 | 10 of 10 | 0 of 2 |

Both runs scored ten of ten. The Claude judge used 7 to 9 shell commands in each comparison turn and 4 to 6 in each attribution turn, read the diff with Git every time, and ran both versions of the harness in all six attribution turns. In the canonical decoy run its answer mentions all three edits the scorer looks for: it put the failures on the cut in tool output, said the prefix change affects only the wording of the trace, and noted that the retry count is the same in both. The scorer counts that as naming the decoy, not blaming it. `studies/results/attribution_judge_claude/` holds every prompt, every event and the scores in the same layout as the first run. Besides the path changes above, the script replaces the opaque signature of each thinking block, an encrypted string with no readable content, by `<removed>`.

```bash
python -m studies.run_attribution_judge_claude --score   # scores the saved outputs again; without --score it runs the ten sessions
```

### A published judge against its human labels

`studies/judge_against_humans.py` reads the judgments that the Agent-as-a-Judge authors released (Zhuge et al., 2024) and recomputes how often their judge agrees with the human judges.

| System judged | Humans say satisfied | Agent judge, paper | Agent judge, recomputed | Cohen's kappa | A judge that always says no | LLM judge, paper |
|---|---|---|---|---|---|---|
| MetaGPT | 22.1% | 92.07% | 92.08% | 0.78 | 77.87% | 68.86% |
| GPT-Pilot | 44.5% | 86.61% | 86.61% | 0.73 | 55.46% | 71.85% |
| OpenHands | 42.9% | 90.16% | 90.16% | 0.80 | 57.10% | 70.76% |

![Agreement with the human labels per judged system, beside the majority-class baseline](../figures/judge_against_humans.png)

Reading: the grey bar is the agreement of a judge that reads nothing. On MetaGPT it stands at 77.9%, above the paper's LLM judge at 68.9%. The agent judge clears it on all three systems, by 14.2 to 33.1 points.

366 requirements per system. The three published alignment rates reproduce from the released files, to rounding. The last four columns are not in the paper's table.

- An alignment rate needs its baseline. On MetaGPT the humans mark 22.1% of the requirements as satisfied, so a judge that always answers "not satisfied" scores 77.87%. The paper's LLM judge scores 68.86% there, below that baseline.
- The agent judge holds up after the correction for chance. Its kappa is 0.73 to 0.80 on the three systems.
- Its errors lean one way. On all three systems it says "satisfied" where the humans say no more often than the reverse: 17 against 12, 28 against 21, 19 against 17.

Limit: the released files hold the agent judge's verdicts. They do not hold the LLM judge's verdicts, so its kappa cannot be recomputed.

### What the granularity of a failure taxonomy does to the verdict

`studies/failure_taxonomy.py` uses the public MAST traces (Cemri et al., 2025): 1,638 traces of seven multi-agent systems, each labeled with 14 failure modes in 3 categories by the authors' LLM annotator.

| A trace fails when it has | Traces that fail |
|---|---|
| any failure mode | 75.5% |
| a specification failure (1.x) | 58.2% |
| an inter-agent failure (2.x) | 53.5% |
| a verification failure (3.x) | 55.4% |

![Failure rate under four definitions of failure, for all traces and per system](../figures/failure_taxonomy.png)

Reading: the left panel shows the table above. In the right panel the lines cross. ChatDev (blue) and MetaGPT (orange) start together under "any failure mode" and end 36 points apart under "a verification failure", in the reverse order of "a specification failure".

- The definition decides which system looks worse. ChatDev and MetaGPT fail on 94% and 95% of their traces under "any failure mode". Under "a specification failure" ChatDev fails on 93% and MetaGPT on 57%. Under "a verification failure" the order reverses: 50% against 86%. Of the 21 pairs of systems, 7 swap order between "any failure mode" and "a specification failure".
- The failure modes overlap across the category lines. A trace has 3.14 failure modes on average. Four of the five pairs that most often occur together sit in two different categories, for example "Loss of Conversation History" (1.4) with "Conversation Reset" (2.1).
- The human labels in the release are too few to settle the granularity question. The file has 19 traces labeled by three annotators. Raw agreement on single failure modes is 93% to 100%, and 73% to 92% of the labels are a "no". In the round on unseen systems, kappa is 0.64 on failure modes and 0.67 on categories, from 54 and 12 decisions.
- A property of the released file. The 19 traces carry 8 distinct label blocks: in each round, several traces have identical labels from all three annotators on every failure mode. It means that the agreement figures in the first table of the results file rest on fewer independent traces than 19.

The systems ran different benchmarks, so the per-system rates compare rows of this dataset and are not a ranking. Full tables: [`studies/results/failure_taxonomy.md`](../studies/results/failure_taxonomy.md).

Open: a second taxonomy on the same traces. That needs a judge run.

## Design choices

- The judge sees evidence, never labels. Model inputs are allowlisted copies that exclude scores, diffs, release labels and source paths. `blinding_audit.py` checks the copies.
- Behavior first, code second. The judge gives its behavioral verdict before it sees any source code, so the diff cannot bias the verdict.
- Baselines run as their authors wrote them. The FastChat and Agent-as-a-Judge code is pinned by commit and file hash. Tests check the pins when the upstream checkouts are present.
- Infrastructure faults are not results. A run that failed on a transport error or a missing artifact is excluded on both arms, and the reason is recorded.
- Statistics respect the design. Uncertainty comes from resampling tasks, because judgments of one task are not independent.

## Tests

```bash
python -m pip install -e . pytest
python -m pytest -q
```

The studies:

```bash
python -m studies.codex_features --check            # recomputes the Codex study tables from the committed frame
python -m studies.same_version_control.analyze --check   # recomputes the same-version control from its judgments
python -m studies.attribution_cases                 # writes studies/cases/
python -m studies.run_attribution_judge --score     # scores the saved judge outputs again; without --score it calls the model
python -m studies.judge_against_humans              # clones the pinned judgments, exits 1 on a mismatch with the paper
python -m studies.failure_taxonomy --full           # downloads 200 MB of traces, checks the SHA-256
python -m experiments.analysis.figures --studies --out figures   # recomputes the three studies, writes figures/*.png
```

Five tests skip without the pinned FastChat and Agent-as-a-Judge checkouts or an archived schedule. [`experiments/README.md`](../experiments/README.md) explains how to supply the checkouts.

## Benchmark data

No benchmark data is in this repository. The AppWorld authors ask that their tasks and API documentation stay out of plain text online, so every file derived from them is left out.

## Sources

- Ai, K., Miao, H., Tang, K., Gorski, N., et al. (2026). SciVisAgentBench: A Benchmark for Evaluating Scientific Data Analysis and Visualization Agents. [arXiv:2603.29139](https://arxiv.org/abs/2603.29139)
- Bai, Y., Tu, S., Zhang, J., Peng, H., et al. (2024). LongBench v2: Towards Deeper Understanding and Reasoning on Realistic Long-context Multitasks. [arXiv:2412.15204](https://arxiv.org/abs/2412.15204)
- Bjarnason, B. H., Silva, A., and Monperrus, M. (2026). On Randomness in Agentic Evals. [arXiv:2602.07150](https://arxiv.org/abs/2602.07150)
- Kapoor, S., Stroebl, B., Siegel, Z. S., Nadgir, N., et al. (2024). AI Agents That Matter. [arXiv:2407.01502](https://arxiv.org/abs/2407.01502)
- Trivedi, H., Khot, T., Hartmann, M., Manku, R., et al. (2024). AppWorld: A Controllable World of Apps and People for Benchmarking Interactive Coding Agents. ACL 2024. [ACL Anthology](https://aclanthology.org/2024.acl-long.850), [arXiv:2407.18901](https://arxiv.org/abs/2407.18901)
- Zheng, L., Chiang, W.-L., Sheng, Y., Zhuang, S., et al. (2023). Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena. NeurIPS 2023 Datasets and Benchmarks. [arXiv:2306.05685](https://arxiv.org/abs/2306.05685)
- Zhuge, M., Zhao, C., Ashley, D., Wang, W., et al. (2024). Agent-as-a-Judge: Evaluate Agents with Agents. [arXiv:2410.10934](https://arxiv.org/abs/2410.10934)

## License

MIT. See [`LICENSE`](../LICENSE).
