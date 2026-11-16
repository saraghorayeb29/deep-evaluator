# Agent-as-a-Judge against human judges, recomputed

Written by `python -m studies.judge_against_humans`.

| System judged | Requirements | Humans say satisfied | Agent judge, paper | Agent judge, recomputed | Cohen's kappa | A judge that always says no | LLM judge, paper |
|---|---|---|---|---|---|---|---|
| MetaGPT | 366 | 22.1% | 92.07% | 92.08% | 0.78 | 77.87% | 68.86% |
| GPT-Pilot | 366 | 44.5% | 86.61% | 86.61% | 0.73 | 55.46% | 71.85% |
| OpenHands | 366 | 42.9% | 90.16% | 90.16% | 0.80 | 57.10% | 70.76% |

| System judged | Judge says satisfied, humans say no | Judge says not satisfied, humans say yes |
|---|---|---|
| MetaGPT | 17 | 12 |
| GPT-Pilot | 28 | 21 |
| OpenHands | 19 | 17 |
