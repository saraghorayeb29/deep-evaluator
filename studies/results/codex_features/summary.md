# Codex harness-feature study, replicate 0

85 pairs: Warning visibility 20, Image inspection 20, Deferred discovery 20, Compaction 5, Code Mode 20.

## Agreement with the native score

Raw agreement on treatment / control / tie, 95% task-bootstrap interval, Cohen's kappa; n is the number compared after abstentions.

| Method | Unit | All pairs | Warning visibility | Image inspection | Deferred discovery | Compaction | Code Mode |
|---|---|---|---|---|---|---|---|
| Deep Evaluator, majority of 3 | pairs | 0.75 [0.65, 0.83], kappa 0.46, n=83 | 0.95 [0.85, 1.00], kappa 0.86, n=20 | 0.42 [0.21, 0.63], kappa 0.10, n=19 | 0.85 [0.70, 1.00], kappa 0.22, n=20 | 1.00 [0.40, 1.00], kappa NA, n=4 | 0.70 [0.50, 0.90], kappa 0.10, n=20 |
| A1 LLM judge, not agent, majority of 3 | pairs | 0.73 [0.62, 0.83], kappa 0.37, n=63 | 0.89 [0.74, 1.00], kappa 0.75, n=19 | 0.67 [0.20, 1.00], kappa 0.43, n=6 | 0.68 [0.47, 0.89], kappa NA, n=19 | NA, kappa NA, n=0 | 0.63 [0.41, 0.84], kappa NA, n=19 |
| A2 single Deep Evaluator judgment | judgments | 0.73 [0.66, 0.81], kappa 0.45, n=255 | 0.95 [0.87, 1.00], kappa 0.86, n=60 | 0.47 [0.28, 0.65], kappa 0.17, n=60 | 0.90 [0.80, 1.00], kappa 0.38, n=60 | 0.67 [0.47, 0.87], kappa NA, n=15 | 0.63 [0.50, 0.77], kappa 0.11, n=60 |
| A3 diff only, no Git access, majority of 3 | pairs | 0.73 [0.64, 0.83], kappa 0.43, n=82 | 0.90 [0.75, 1.00], kappa 0.75, n=20 | 0.47 [0.25, 0.68], kappa 0.20, n=19 | 0.95 [0.85, 1.00], kappa 0.49, n=20 | 0.25 [0.00, 0.75], kappa NA, n=4 | 0.68 [0.47, 0.89], kappa 0.10, n=19 |
| MT-Bench pairwise, single judgment | judgments | 0.67 [0.58, 0.76], kappa 0.24, n=255 | 0.75 [0.57, 0.92], kappa 0.28, n=60 | 0.33 [0.15, 0.52], kappa 0.08, n=60 | 0.73 [0.55, 0.90], kappa -0.05, n=60 | 1.00 [0.78, 1.00], kappa NA, n=15 | 0.78 [0.62, 0.92], kappa 0.28, n=60 |
| MT-Bench pairwise, majority of 3 | pairs | 0.68 [0.59, 0.78], kappa 0.28, n=85 | 0.75 [0.55, 0.90], kappa 0.32, n=20 | 0.40 [0.20, 0.60], kappa 0.16, n=20 | 0.70 [0.50, 0.90], kappa -0.05, n=20 | 1.00 [0.48, 1.00], kappa NA, n=5 | 0.80 [0.60, 0.95], kappa 0.30, n=20 |
| Agent-as-a-Judge, single judgment | judgments | 0.56 [0.47, 0.65], kappa 0.14, n=253 | 0.88 [0.75, 0.98], kappa 0.60, n=59 | 0.25 [0.10, 0.42], kappa -0.01, n=60 | 0.52 [0.33, 0.72], kappa 0.02, n=60 | 1.00 [0.77, 1.00], kappa NA, n=14 | 0.48 [0.32, 0.65], kappa 0.02, n=60 |
| Agent-as-a-Judge, majority of 3 | pairs | 0.56 [0.45, 0.67], kappa 0.12, n=80 | 0.94 [0.82, 1.00], kappa 0.77, n=18 | 0.21 [0.05, 0.41], kappa -0.06, n=19 | 0.50 [0.30, 0.75], kappa 0.01, n=20 | 1.00 [0.48, 1.00], kappa NA, n=5 | 0.50 [0.27, 0.72], kappa NA, n=18 |

## Abstentions

| Method | Judgments | Abstained | Reasons | Pairs without a majority verdict |
|---|---|---|---|---|
| A2 single judgment | 255 | 0 | none | 2 of 85 |
| A1 LLM judge, not agent | 255 | 63 | indeterminate 3, not_judgeable 60 | 22 of 85 |
| A3 diff only, no Git access | 255 | 0 | none | 3 of 85 |
| MT-Bench pairwise | 255 | 0 | none | 0 of 85 |
| Agent-as-a-Judge | 255 | 2 | missing 2 | 5 of 85 |

## Attribution

| Method | Attribution | Directional N | Not explained X/N | Within-pair label agreement |
|---|---|---|---|---|
| Deep Evaluator | yes | 93 | 9 / 92 | 0.86 |
| A3 diff only, no Git access | yes | 99 | 28 / 99 | 0.89 |
| A1 LLM judge, not agent | none | 81 | none | none |
| MT-Bench pairwise | none | 70 | none | none |
| Agent-as-a-Judge | none | 103 | none | none |
| Native scorer | none | 23 | none | none |

## Attribution against the toggled feature

Directional judgments; native score agrees = the benchmark score points the same way; supported = the attribution reports a supported connection; named = it also names at least one file that differs between the two source trees.

| Method | Feature | Directional | Native score agrees | With attribution | Supported | Named a changed file | Named only changed files | Not explained |
|---|---|---|---|---|---|---|---|---|
| Deep Evaluator | Warning visibility | 15 | 12 | 15 | 15 | 15 | 15 | 0 |
| Deep Evaluator | Image inspection | 43 | 24 | 43 | 34 | 34 | 34 | 9 |
| Deep Evaluator | Deferred discovery | 7 | 1 | 7 | 7 | 7 | 5 | 0 |
| Deep Evaluator | Compaction | 5 | 0 | 5 | 5 | 5 | 5 | 0 |
| Deep Evaluator | Code Mode | 23 | 1 | 22 | 22 | 22 | 22 | 0 |
| A3 diff only, no Git access | Warning visibility | 19 | 12 | 19 | 16 | 16 | 16 | 3 |
| A3 diff only, no Git access | Image inspection | 41 | 21 | 41 | 22 | 22 | 22 | 19 |
| A3 diff only, no Git access | Deferred discovery | 6 | 1 | 6 | 1 | 1 | 1 | 5 |
| A3 diff only, no Git access | Compaction | 10 | 0 | 10 | 10 | 10 | 10 | 0 |
| A3 diff only, no Git access | Code Mode | 23 | 0 | 23 | 22 | 22 | 22 | 1 |
