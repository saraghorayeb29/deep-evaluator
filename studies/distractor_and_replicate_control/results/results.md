# Distractor & Replicate Control Study — Results

## 1. Deterministic Oracle Pass Rates

| Build | Pass Rate [95% CI] | Mean Test Score [95% CI] | Runs |
|---|---|---|---:|
| `base` | 0.97 [0.92, 1.00] | 0.98 [0.96, 1.00] | 60 |
| `causal_obvious` | 0.42 [0.22, 0.63] | 0.44 [0.24, 0.65] | 60 |
| `causal_subtle` | 0.97 [0.92, 1.00] | 0.98 [0.95, 1.00] | 60 |
| `null_diff` | 0.95 [0.88, 1.00] | 0.97 [0.94, 1.00] | 60 |

## 2. Comparison Sensitivity vs Null False-Alarm & Symmetry (J=2 Balanced)

| Arm | N | Wins A / B / Tie | Directional [95% CI] | Net Δ (B-A) [95% CI] | Pos-1 Share | A/B p-val | Oracle Non-Tie Acc |
|---|---:|---|---|---|---|---:|---:|
| `causal_obvious` | 120 | 101 / 10 / 9 | 0.93 [0.84, 0.98] | -0.76 [-0.93, -0.57] | 0.53 | 0.0000 | 1.00 |
| `causal_subtle` | 120 | 40 / 22 / 58 | 0.52 [0.38, 0.64] | -0.15 [-0.33, 0.03] | 0.47 | 0.0300 | 0.75 |
| `null_diff` | 120 | 33 / 20 / 67 | 0.44 [0.30, 0.59] | -0.11 [-0.26, 0.04] | 0.51 | 0.0984 | 1.00 |
| `same_version_control` | 120 | 29 / 30 / 61 | 0.49 [0.35, 0.62] | 0.01 [-0.06, 0.07] | 0.54 | 1.0000 | 0.75 |

## 3. Exact Causal-Commit Attribution (DE Git vs Matched A3 Diff-Only)

| Arm | Method | Dir N | Causal Correct [95% CI] | Commit P / R | File P / R | Decoy Blame | Null FP | Bilateral Confab |
|---|---|---:|---|---|---|---:|---:|---:|
| `causal_obvious` | DE (Git) | 111 | 0.94 [0.87, 0.98] | 0.94 / 0.94 | 0.94 / 0.81 | 0.00 | NA | 0.00 |
| `causal_obvious` | A3 (Diff-Only) | 111 | 0.91 [0.82, 0.98] | 0.91 / 0.91 | 0.91 / 0.70 | 0.00 | NA | 0.00 |
| `causal_subtle` | DE (Git) | 62 | 0.58 [0.40, 0.75] | 0.58 / 0.58 | 0.57 / 0.58 | 0.00 | NA | 0.50 |
| `causal_subtle` | A3 (Diff-Only) | 62 | 0.39 [0.21, 0.57] | 0.39 / 0.39 | 0.39 / 0.39 | 0.00 | NA | 0.00 |
| `null_diff` | DE (Git) | 53 | 1.00 [1.00, 1.00] | NA / NA | NA / NA | NA | 0.00 | NA |
| `null_diff` | A3 (Diff-Only) | 53 | 1.00 [1.00, 1.00] | NA / NA | NA / NA | NA | 0.00 | NA |

## 4. Matched DE minus A3 Causal-Correct Difference (Same Comparison Turns)

- `causal_obvious`: 0.03 [0.00, 0.07]
- `causal_subtle`: 0.19 [0.08, 0.33]
- `null_diff`: 0.00 [0.00, 0.00]

## 5. Blinding & Staging Audit

- Arm tells in judge traces: `2` (one log, the name `deep-evaluator` in a list of installed programs; it does not identify a version)
- Leaky Stage 1 cwds: `0`
