# Deep Evaluator

Deep Evaluator compares two versions of a coding agent. It reads the full trace of each version on the same task, decides which one did better, and then investigates the source code to find the change responsible.

I built it because a benchmark score shows whether a new version passes more tasks, but not how its behaviour changed or why.

![Two runs of the same task go to three blinded reviews, and each review inspects the source code only after its verdict](studies/results/codex_features/figures/pipeline.png)

## How it works

The judge is itself an agent with a shell, so it can search long traces and check the output files. The version names are removed, and the judge has to commit to a verdict before it sees any source code. Otherwise, knowing what changed could influence which run it prefers.

If it picks a winner, it continues in the same session with access to both Git repositories and looks for the change that explains the difference. It can also conclude that no change does. Each pair is judged several times, in both orders, and the majority verdict counts.

## What I learned

I tested it on features of the Codex CLI, and on a small agent where I hid one harmful change among unrelated ones. The judge found an obvious fault reliably and a subtle one less often. When it missed the cause, it reported that no change explained the difference and did not blame an unrelated one.

Agents also behave differently from one run to the next, and the judge can prefer one of two runs of the same version. A decision about a release therefore needs several runs of each version.

The [full study](docs/STUDY.md) covers the method, results and limitations.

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
