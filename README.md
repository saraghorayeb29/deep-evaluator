# Deep Evaluator

Deep Evaluator compares two versions of a coding agent. It reads what each version did on the same task, says which one did better, and then looks for the code change that explains the difference.

I built it because a benchmark score tells you whether a new version passed more tasks, but not what the agent did differently or which change was responsible.

![Two runs of the same task go to three blinded reviews, and each review inspects the source code only after its verdict](studies/results/codex_features/figures/pipeline.png)

The judge is an agent with its own shell. It gets both runs with the version names removed, and it has to give its verdict before it sees any source code. Each pair is judged three times and the majority counts.

## What I found

I tested it on 85 pairs of Codex CLI runs, where one feature was on in one run and off in the other.

- It agreed with the benchmark score on 75% of pairs, against 68% and 56% for two published judging methods. Most pairs were ties, so always answering "tie" would already reach 72%.
- On the image tasks, it picked a winner just as often between two runs of the same version. A single pair is weak evidence, so compare several runs of each version.

I then tested whether it finds the right cause. In a small test agent, I mixed one code change that affects the agent with three that do not. When the judge picked a winner, it named the right change in 94% of judgments for an obvious fault and 58% for a subtle one. It never blamed one of the other three.

The [full study](docs/STUDY.md) has the method, every table and the limits.

## Try it

You need one run from each version, and the source code of both. Traces from Codex, Claude Code and Hermes Agent can be converted with `deep-evaluator adapt`.

```bash
docker build -t deep-evaluator .
mkdir -m 777 judgments
docker run --rm --network host --security-opt seccomp=unconfined \
  -e ANTHROPIC_BASE_URL -e ANTHROPIC_API_KEY \
  -v "$PWD/runs:/in:ro" -v "$PWD/judgments:/out" \
  deep-evaluator judge --backend claude \
    --run-a /in/run_a --run-b /in/run_b --source-a /in/source_a --source-b /in/source_b \
    --out /out/my-pair
```

The judge can also run on the Codex CLI. [Input format and options](docs/STUDY.md#run-the-judge-on-your-own-harness).
