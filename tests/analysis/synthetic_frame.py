"""Test fixture: synthetic verdict frame for exercising the analysis pipeline end to end.

Lives under ``tests/``; not part of the ``experiments`` package. Produces rows
for every method the paper will report, with made-up labels, so Figure 1,
Figure 2, Table 2 and the appendix tables can be rendered before the comparator
runs, ablations and human ballots exist. Every row carries
``model="SYNTHETIC"`` and ``source_path="synthetic://..."``. Nothing produced
here is study evidence.

Real rows can be mixed in (``--real``) so the real Deep Evaluator and native
rows are plotted next to synthetic comparators.
"""

from __future__ import annotations

import random
from pathlib import Path

from experiments.analysis.frame import Row, build_frame, write_csv

FEATURES = {"warning_visibility": 20, "image_inspection": 20, "deferred_discovery": 20, "compaction": 9}
LABELS = ("treatment", "control", "tie")


def _draw(rng: random.Random, truth: str, p_match: float) -> str:
    if rng.random() < p_match:
        return truth
    return rng.choice([l for l in LABELS if l != truth])


def synthetic_rows(seed: int = 1, *, execution_reps: int = 3, include_real: bool = False, results_root: Path | None = None) -> list[Row]:
    rng = random.Random(seed)
    rows: list[Row] = []
    real = build_frame((results_root or Path.home() / "research" / "deep-evaluator-results") / "judging" / "rep0") if include_real else []
    rows += real
    real_tasks = {(r.feature, r.task_id) for r in real}

    # per-pair hidden truth, biased per feature the way rep 0 looks
    bias = {"warning_visibility": [0.7, 0.05, 0.25], "image_inspection": [0.85, 0.05, 0.10], "deferred_discovery": [0.15, 0.15, 0.70], "compaction": [0.34, 0.33, 0.33]}
    truth: dict[tuple[str, str], str] = {}
    for feat, n in FEATURES.items():
        tasks = sorted({t for f, t in real_tasks if f == feat}) or [f"{feat[:3]}_{i:02d}" for i in range(n)]
        for t in tasks:
            truth[(feat, t)] = rng.choices(LABELS, weights=bias[feat])[0]

    def mk(method, feat, task, k, label, rep=0, attr=None, order="ab", model="SYNTHETIC"):
        return Row(
            method=method,
            feature=feat,
            task_id=task,
            execution_rep=rep,
            judgment_index=k,
            order=order,
            blinded_verdict="synthetic",
            label=label,
            model=model,
            attribution_label=(attr or ""),
            attribution_files=("a.rs;b.rs" if attr else ""),
            causal_strength=("single_change_causal" if attr else ""),
            native_score_treatment=1.0 if label == "treatment" else 0.5,
            native_score_control=0.5,
            source_path=f"synthetic://{method}/{feat}/{task}/{rep}/{k}",
        )

    # method -> probability of matching the hidden truth
    quality = {"deep_evaluator": 0.85, "a1": 0.70, "panel": 0.82, "mtbench_pair": 0.60, "aaj": 0.65, "human_r1": 0.90, "human_r2": 0.88, "native": 0.75}

    for (feat, task), tr in truth.items():
        # humans, one row each
        for h in ("human_r1", "human_r2"):
            rows.append(mk(h, feat, task, 1, _draw(rng, tr, quality[h])))
        # comparators, one judgment each
        rows.append(mk("mtbench_pair", feat, task, 1, _draw(rng, tr, quality["mtbench_pair"])))
        rows.append(mk("aaj", feat, task, 1, _draw(rng, tr, quality["aaj"])))
        # A1 and panel, three judgments each
        for k, order in ((1, "ab"), (2, "ba"), (3, "ab")):
            rows.append(mk("a1", feat, task, k, _draw(rng, tr, quality["a1"]), order=order))
            rows.append(mk("panel", feat, task, k, _draw(rng, tr, quality["panel"]), order=order))
        if (feat, task) not in real_tasks:
            # synthetic Deep Evaluator and native for rep 0 when not mixing in real rows
            for k, order in ((1, "ab"), (2, "ba"), (3, "ab")):
                lab = _draw(rng, tr, quality["deep_evaluator"])
                attr = None if lab == "tie" else rng.choices(["supported_connection", "no_supported_connection"], weights=[0.85, 0.15])[0]
                rows.append(mk("deep_evaluator", feat, task, k, lab, order=order, attr=attr))
            rows.append(mk("native", feat, task, 1, _draw(rng, tr, quality["native"]), order=""))
        # execution replicates 1.. for the agent bar: full method (three judgments) per rep
        for rep in range(1, execution_reps):
            tr_rep = _draw(rng, tr, 0.75)  # the agent redraw moves the truth sometimes
            for k, order in ((1, "ab"), (2, "ba"), (3, "ab")):
                lab = _draw(rng, tr_rep, quality["deep_evaluator"])
                attr = None if lab == "tie" else "supported_connection"
                rows.append(mk("deep_evaluator", feat, task, k, lab, rep=rep, order=order, attr=attr))
    return rows


def main(argv: list[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--execution-reps", type=int, default=3)
    p.add_argument("--real", action="store_true", help="mix in the real rep-0 Deep Evaluator and native rows")
    a = p.parse_args(argv)
    n = write_csv(synthetic_rows(a.seed, execution_reps=a.execution_reps, include_real=a.real), a.out)
    print(f"wrote {n} synthetic rows to {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
