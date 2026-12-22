# Same-version control: results

Written by `python -m studies.same_version_control.analyze`. Plan: [`PLAN.md`](PLAN.md).

## New run

Intervals are 95% percentile intervals from 10,000 resamples of the 20 tasks.

| | Judgments that name a winner | Share [95% CI] | Pairs with a directional 2-of-3 majority | Share [95% CI] |
|---|---|---|---|---|
| Same version | 84 of 120 | 0.70 [0.55, 0.84] | 27 of 40 | 0.68 [0.50, 0.82] |
| Different versions | 42 of 60 | 0.70 [0.53, 0.85] | 15 of 20 | 0.75 [0.55, 0.90] |
| Different minus same | | 0.00 [-0.14, 0.14] | | 0.07 [-0.15, 0.30] |

Verdicts by position:

| | 1_better | 2_better | no_clear_difference | indeterminate | Position 1 among the winners |
|---|---|---|---|---|---|
| Same version | 49 | 35 | 36 | 0 | 0.58 |
| Different versions | 23 | 19 | 18 | 0 | 0.55 |

Pairs without a directional majority: same version, 11 tie, 2 no majority, 0 indeterminate; different versions, 5 tie, 0 no majority, 0 indeterminate.

Sessions that failed for infrastructure reasons and ran again: 0.

## Earlier judgments, not pooled with the new run

| | Judgments that name a winner | Share |
|---|---|---|
| Same version | 22 of 40 | 0.55 |
| Different versions | 43 of 60 | 0.72 |

| | 1_better | 2_better | no_clear_difference | indeterminate | Position 1 among the winners |
|---|---|---|---|---|---|
| Same version | 15 | 7 | 18 | 0 | 0.68 |
| Different versions | 28 | 15 | 17 | 0 | 0.65 |

The same-version pairs had one judgment each, so they have no majority. Of the 20 different-version pairs, 14 had a directional majority.
