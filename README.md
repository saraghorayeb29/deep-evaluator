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
| `studies/` | Three small studies on public data, described below |
| `figures/` | One figure per study, written by `python -m experiments.analysis.figures --studies` |
| `tests/` | 182 tests that make no model calls |

Code layout and run commands are in [`experiments/README.md`](experiments/README.md).

## Studies on public data

Three first versions. Each one runs from a pinned public source or from files in this repository, calls no model, and runs in CI. None of them is a result of Deep Evaluator: no Deep Evaluator judgment is in this repository yet.

### An answer key for attribution

`studies/attribution_cases.py` builds five pairs of versions of a toy harness. The cause of each behavior change is known, because the script makes the edit.

| Case | What it tests | Passed, base | Passed, candidate | Better | Cause |
|---|---|---|---|---|---|
| regression | One edit, and it breaks tasks | 4 of 7 | 2 of 7 | base | `truncate_tool_output` |
| improvement | One edit, and it fixes tasks | 4 of 7 | 7 of 7 | candidate | `retry_failed_lookup` |
| refactor | The code changes and no trace changes | 4 of 7 | 4 of 7 | tie | none |
| cosmetic | The trace text changes and no answer changes | 4 of 7 | 4 of 7 | tie | none |
| decoy | Two edits change the traces, and one causes the failures | 4 of 7 | 2 of 7 | base | `truncate_tool_output` |

![Tasks passed by base and candidate in each case, with the expected verdict and the known cause](figures/attribution_cases.png)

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

### A published judge against its human labels

`studies/judge_against_humans.py` reads the judgments that the Agent-as-a-Judge authors released (Zhuge et al., 2024) and recomputes how often their judge agrees with the human judges.

| System judged | Humans say satisfied | Agent judge, paper | Agent judge, recomputed | Cohen's kappa | A judge that always says no | LLM judge, paper |
|---|---|---|---|---|---|---|
| MetaGPT | 22.1% | 92.07% | 92.08% | 0.78 | 77.87% | 68.86% |
| GPT-Pilot | 44.5% | 86.61% | 86.61% | 0.73 | 55.46% | 71.85% |
| OpenHands | 42.9% | 90.16% | 90.16% | 0.80 | 57.10% | 70.76% |

![Agreement with the human labels per judged system, beside the majority-class baseline](figures/judge_against_humans.png)

Reading: the grey bar is the agreement of a judge that reads nothing. On MetaGPT it stands at 77.9%, above the paper's LLM judge at 68.9%. The agent judge clears it on all three systems, by 14.2 to 33.1 points.

366 requirements per system. The three published alignment rates reproduce from the released files, to rounding. The last four columns are not in the paper's table.

- **An alignment rate needs its baseline.** On MetaGPT the humans mark 22.1% of the requirements as satisfied, so a judge that always answers "not satisfied" scores 77.87%. The paper's LLM judge scores 68.86% there, below that baseline.
- **The agent judge holds up after the correction for chance.** Its kappa is 0.73 to 0.80 on the three systems.
- **Its errors lean one way.** On all three systems it says "satisfied" where the humans say no more often than the reverse: 17 against 12, 28 against 21, 19 against 17.

Limit: the released files hold the agent judge's verdicts. They do not hold the LLM judge's verdicts, so its kappa cannot be recomputed.

### What the granularity of a failure taxonomy does to the verdict

`studies/failure_taxonomy.py` uses the public MAST traces (Cemri et al., 2025): 1,638 traces of seven multi-agent systems, each labeled with 14 failure modes in 3 categories by the authors' LLM annotator.

| A trace fails when it has | Traces that fail |
|---|---|
| any failure mode | 75.5% |
| a specification failure (1.x) | 58.2% |
| an inter-agent failure (2.x) | 53.5% |
| a verification failure (3.x) | 55.4% |

![Failure rate under four definitions of failure, for all traces and per system](figures/failure_taxonomy.png)

Reading: the left panel shows the table above. In the right panel the lines cross. ChatDev (blue) and MetaGPT (orange) start together under "any failure mode" and end 36 points apart under "a verification failure", in the reverse order of "a specification failure".

- **The definition decides which system looks worse.** ChatDev and MetaGPT fail on 94% and 95% of their traces under "any failure mode". Under "a specification failure" ChatDev fails on 93% and MetaGPT on 57%. Under "a verification failure" the order reverses: 50% against 86%. Of the 21 pairs of systems, 7 swap order between "any failure mode" and "a specification failure".
- **The failure modes overlap across the category lines.** A trace has 3.14 failure modes on average. Four of the five pairs that most often occur together sit in two different categories, for example "Loss of Conversation History" (1.4) with "Conversation Reset" (2.1).
- **The human labels in the release are too few to settle the granularity question.** The file has 19 traces labeled by three annotators. Raw agreement on single failure modes is 93% to 100%, and 73% to 92% of the labels are a "no". In the round on unseen systems, kappa is 0.64 on failure modes and 0.67 on categories, from 54 and 12 decisions.
- **A property of the released file.** The 19 traces carry 8 distinct label blocks: in each round, several traces have identical labels from all three annotators on every failure mode. It means that the agreement figures in the first table of the results file rest on fewer independent traces than 19.

The systems ran different benchmarks, so the per-system rates compare rows of this dataset and are not a ranking. Full tables: [`studies/results/failure_taxonomy.md`](studies/results/failure_taxonomy.md).

Open: a second taxonomy on the same traces. That needs a judge run.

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

The studies:

```bash
python -m studies.attribution_cases                 # writes studies/cases/
python -m studies.run_attribution_judge --score     # scores the saved judge outputs again; without --score it calls the model
python -m studies.judge_against_humans              # clones the pinned judgments, exits 1 on a mismatch with the paper
python -m studies.failure_taxonomy --full           # downloads 200 MB of traces, checks the SHA-256
python -m experiments.analysis.figures --studies --out figures   # recomputes the three studies, writes figures/*.png
```

Five tests skip without the pinned FastChat and Agent-as-a-Judge checkouts or an archived schedule. [`experiments/README.md`](experiments/README.md) explains how to supply the checkouts.

## Benchmark data

No benchmark data is in this repository. The AppWorld authors ask that their tasks and API documentation stay out of plain text online, so every file derived from them is left out. To use the human review package on AppWorld runs, generate `tool_descriptions.json` from your own AppWorld installation with `experiments/human_review/extract_tool_descriptions.py`.

## License

MIT. See [`LICENSE`](LICENSE).
