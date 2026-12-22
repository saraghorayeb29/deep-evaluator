# Plan: how often does the judge name a winner when nothing changed?

Written on 23 December 2026, before any new judge session of this control.

## Question

Deep Evaluator compares two runs of one task and answers "version 1 better", "version 2 better" or "no clear difference". In the Codex study it named a winner in 43 of 60 judgments on the image-inspection pairs, where the two runs come from different Codex versions. How often does it name a winner when both runs come from the same version?

## What a winner means on a same-version pair

The coding agent is stochastic. Two runs of one version can differ in quality, and then the judge is right to prefer one. So a directional verdict on a same-version pair is not automatically a judge error, and I will not call its rate a false positive rate. It does mean this: a directional verdict on a single pair is weak evidence of a version effect, because the judge also names winners when there is no version effect to find.

## What I had already seen

I am not blind to the likely answer. Forty same-version judgments from 10 September 2026 were on disk and not reported: 20 image tasks, two versions, the first run of a version against its second run, one judgment per pair. I counted them before I wrote this plan: 15 "1_better", 7 "2_better" and 18 "no_clear_difference", so 22 of 40 name a winner. In the published study the 60 different-version judgments on the same tasks are 28, 15 and 17, so 43 of 60 name a winner. Both sets are in `earlier_judgments.csv`.

The older 40 have a flaw. The judge's working directory was named after the replicate comparison and the version, and Codex tells the model its working directory. In all 40 sessions the model could read that both runs came from one version. The working directory of the 60 study sessions named no version. This is one reason for a new run in which both conditions look the same to the judge.

## New run

- Pairs: 40 same-version pairs (20 image tasks, two versions, run 1 against run 2 of the version) and the 20 different-version image pairs of the study. All runs exist already; no coding agent runs again.
- Judgments: three fresh sessions per pair, 180 in all. Comparison turn only, no attribution turn.
- Judge: the frozen comparison prompt, unchanged, `claude-opus-4-8`, Codex CLI 0.149.0 as in the study.
- Order: the study's schedule builder, two sessions in one order and one in the other, alternating by pair.
- Blinding: the study's evidence builder, which copies the task, the trace and the artifacts, removes study paths and refuses any text that names a version. Each session runs in its own container that holds only its evidence, under a path that is the same for every session.
- Both conditions run interleaved in one seeded random order, with the same image, the same model endpoint and at most 6 sessions at a time.
- If this Codex route does not work with the endpoint, all 180 sessions use the repository's Claude Agent SDK backend, and I will say so.

Two pairs, one per condition, run first as a check of the setup. If the setup is unchanged after them, their judgments count.

A session that ends without a verdict, or without a single tool call, is an infrastructure failure. It runs again and I report the count. A session with a verdict never runs again, whatever the verdict is.

## What I report

1. The share of judgments that name a winner, for same-version and different-version pairs.
2. The share of pairs with a directional majority: at least two of the three judgments name the same run.
3. For both, the difference between the conditions with a 95% bootstrap interval that resamples the 20 tasks.
4. The split between "1_better" and "2_better" in each condition, because the older judgments lean to position 1.
5. The older 40 and 60 judgments in their own table. They are never pooled with the new ones.

"indeterminate" counts as not naming a winner and stays in the denominator. There is no pass or fail threshold and no other measure.
