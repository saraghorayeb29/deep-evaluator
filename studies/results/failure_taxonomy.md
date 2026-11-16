# Failure taxonomy: what the granularity does to agreement and to the verdict

Written by `python -m studies.failure_taxonomy`. Data: the MAST traces of Cemri et al. (2025), CC-BY-4.0.

## 1. Human agreement by granularity

Three annotators label each trace with every failure mode of the taxonomy. Agreement is the mean over the three pairs of annotators. Kappa is Cohen's kappa. 'n/a' means that every annotator gave the same answer to every decision, so kappa is undefined.

| Round | Traces | Distinct label blocks | Failure mode: decisions, raw, kappa | Category: decisions, raw, kappa | Trace failed at all: decisions, raw, kappa |
|---|---|---|---|---|---|
| Round 1 | 5 | 2 | 90, 100%, 1.00 | 20, 100%, 1.00 | 5, 100%, n/a |
| Round 2 | 5 | 2 | 85, 100%, 1.00 | 15, 100%, 1.00 | 5, 100%, n/a |
| Round 3 | 5 | 2 | 85, 94%, 0.81 | 15, 91%, 0.73 | 5, 100%, n/a |
| Generlazability | 4 | 2 | 54, 93%, 0.64 | 12, 83%, 0.67 | 4, 100%, 1.00 |

The paper reports kappa 0.88 for the final rounds of taxonomy development and 0.79 on unseen systems.

## 2. The same traces under four definitions of failure

1638 traces with all 14 failure modes labeled by the LLM annotator of the authors. A trace has 3.14 failure modes on average, and 452 distinct combinations occur.

| A trace fails when it has | Traces that fail | Share of the traces that fail under 'any failure mode' |
|---|---|---|
| any failure mode | 75.5% | 100% |
| a specification failure (1.x) | 58.2% | 77% |
| an inter-agent failure (2.x) | 53.5% | 71% |
| a verification failure (3.x) | 55.4% | 73% |

The five pairs of failure modes that most often occur together:

| Failure modes | Overlap (Jaccard) |
|---|---|
| 1.3 and 1.5 | 0.60 |
| 2.6 and 3.3 | 0.51 |
| 1.4 and 2.1 | 0.46 |
| 2.6 and 3.2 | 0.45 |
| 1.1 and 2.3 | 0.44 |

## 3. Does the definition change which system looks worse?

Failure rate per system under each definition. The systems ran different benchmarks, so this compares the rows of this dataset and is not a ranking of the systems.

| System | Traces | any failure mode | a specification failure (1.x) | an inter-agent failure (2.x) | a verification failure (3.x) | Failure modes per trace |
|---|---|---|---|---|---|---|
| AG2 | 597 | 48% | 36% | 36% | 30% | 1.55 |
| AppWorld | 30 | 97% | 47% | 77% | 87% | 3.67 |
| ChatDev | 326 | 94% | 93% | 63% | 50% | 4.66 |
| HyperAgent | 30 | 90% | 83% | 80% | 73% | 6.17 |
| Magentic | 195 | 78% | 64% | 60% | 66% | 4.08 |
| MetaGPT | 430 | 95% | 57% | 63% | 86% | 3.42 |
| OpenManus | 30 | 97% | 97% | 77% | 57% | 4.33 |

| Definition, against 'any failure mode' | Pairs of systems | Pairs that swap order |
|---|---|---|
| a specification failure (1.x) | 21 | 7 |
| an inter-agent failure (2.x) | 21 | 4 |
| a verification failure (3.x) | 21 | 5 |
