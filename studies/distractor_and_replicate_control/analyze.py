"""Analyze distractor & replicate control study outputs into results.json and results.md.

    python -m studies.distractor_and_replicate_control.analyze --work-dir WORK
"""
from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

from experiments.evaluator.attribution_scoring import score_attribution
from experiments.judge_input import find_arm_tells

SEED = 20261226
BOOTSTRAP_REPS = 2000
ARMS = ("causal_obvious", "causal_subtle", "null_diff", "same_version_control")
BUILDS = ("base", "causal_obvious", "causal_subtle", "null_diff")


def _exact_two_sided_binom_p(k: int, n: int) -> float | None:
    """Two-sided exact binomial test p-value under p0 = 0.5."""
    if n <= 0:
        return None
    tail = min(k, n - k)
    prob = sum(math.comb(n, i) for i in range(tail + 1)) / (2 ** n)
    return min(1.0, 2.0 * prob)


def _task_bootstrap_mean(task_values: dict[str, list[float]], *, seed: int = SEED, reps: int = BOOTSTRAP_REPS) -> dict:
    """Mean over all observations plus 95% task-clustered bootstrap CI."""
    tasks = sorted(t for t, vals in task_values.items() if vals)
    all_vals = [v for t in tasks for v in task_values[t]]
    if not all_vals:
        return {"mean": None, "ci95": None, "n_obs": 0, "n_tasks": 0}
    point = sum(all_vals) / len(all_vals)
    if len(tasks) < 2:
        return {"mean": point, "ci95": [point, point], "n_obs": len(all_vals), "n_tasks": len(tasks)}
    rng = random.Random(seed)
    boots: list[float] = []
    for _ in range(reps):
        sample = [tasks[rng.randrange(len(tasks))] for _ in tasks]
        vals = [v for t in sample for v in task_values[t]]
        if vals:
            boots.append(sum(vals) / len(vals))
    boots.sort()
    lo = boots[max(0, int(round(0.025 * (len(boots) - 1))))]
    hi = boots[min(len(boots) - 1, int(round(0.975 * (len(boots) - 1))))]
    return {"mean": point, "ci95": [lo, hi], "n_obs": len(all_vals), "n_tasks": len(tasks)}


def _winner_ab(verdict: str | None, blind_map: dict) -> str:
    if verdict == "1_better":
        return blind_map["Version 1"]
    if verdict == "2_better":
        return blind_map["Version 2"]
    return verdict or "error"


def _oracle_label(score_a: float | None, score_b: float | None) -> str | None:
    if score_a is None or score_b is None:
        return None
    if score_b > score_a:
        return "B"
    if score_a > score_b:
        return "A"
    return "no_clear_difference"


def _load_oracles(work_dir: Path) -> dict[tuple[str, str, int], dict]:
    out: dict[tuple[str, str, int], dict] = {}
    root = work_dir / "oracles"
    if not root.is_dir():
        return out
    for build_dir in sorted(root.iterdir()):
        if not build_dir.is_dir():
            continue
        for task_dir in sorted(build_dir.iterdir()):
            if not task_dir.is_dir():
                continue
            for path in sorted(task_dir.glob("rep*.json")):
                rep = int(path.stem.removeprefix("rep"))
                out[(build_dir.name, task_dir.name, rep)] = json.loads(path.read_text())
    return out


def _load_slots(work_dir: Path) -> list[dict]:
    root = work_dir / "judging"
    if not root.is_dir():
        return []
    rows = []
    for path in sorted(root.glob("j*/slot_result.json")):
        rows.append(json.loads(path.read_text()))
    return rows


def _variance_components(arm_rows: list[dict]) -> dict:
    """Decompose numerical verdict (+1=B, -1=A, 0=tie) variance into task, execution-pair, and judge layers."""
    num = {"B": 1.0, "A": -1.0, "no_clear_difference": 0.0}
    by_task: dict[str, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in arm_rows:
        w = r["winner"]
        if w in num:
            by_task[r["task_id"]][int(r["pair_idx"])].append(num[w])
    pair_vars, exec_vars, task_means = [], [], []
    for _task, pairs in by_task.items():
        p_means = []
        for vals in pairs.values():
            m = sum(vals) / len(vals)
            p_means.append(m)
            if len(vals) > 1:
                pair_vars.append(sum((v - m) ** 2 for v in vals) / (len(vals) - 1))
        tm = sum(p_means) / len(p_means)
        task_means.append(tm)
        if len(p_means) > 1:
            exec_vars.append(sum((pm - tm) ** 2 for pm in p_means) / (len(p_means) - 1))
    var_task = (sum((m - sum(task_means) / len(task_means)) ** 2 for m in task_means) / (len(task_means) - 1)) if len(task_means) > 1 else 0.0
    return {
        "var_task": round(var_task, 4),
        "var_execution": round(sum(exec_vars) / len(exec_vars), 4) if exec_vars else 0.0,
        "var_judge": round(sum(pair_vars) / len(pair_vars), 4) if pair_vars else 0.0,
    }


def _attribution_summary(rows: list[dict], attr_key: str, manifest: dict) -> dict:
    """Summarize exact file/commit precision, recall, decoy-blame, and null false-positive rates."""
    scored_rows = []
    for r in rows:
        attr = r.get(attr_key)
        if not attr:
            continue
        arm_meta = manifest["arms"][r["arm"]]
        graded = score_attribution(
            attr,
            causal_files=arm_meta["causal_files"],
            decoy_files=arm_meta["decoy_files"],
            causal_commits=arm_meta["causal_commits"],
            decoy_commits=arm_meta["decoy_commits"],
            valid_commits=[c["sha"] for c in arm_meta["commits"]],
        )
        scored_rows.append({"task_id": r["task_id"], "pair_idx": r["pair_idx"], "winner": r["winner"], **graded})

    n = len(scored_rows)
    if n == 0:
        return {"n_directional": 0}

    def _mean(key: str) -> float | None:
        vals = [row[key] for row in scored_rows if row.get(key) is not None]
        return (sum(vals) / len(vals)) if vals else None

    by_task_correct: dict[str, list[float]] = defaultdict(list)
    for row in scored_rows:
        by_task_correct[row["task_id"]].append(1.0 if row["causal_correct"] else 0.0)

    # Bilateral confabulation: pairs where the 2 slots picked opposite winners AND both returned supported_connection.
    by_pair: dict[tuple[str, int], list[dict]] = defaultdict(list)
    for row in scored_rows:
        by_pair[(row["task_id"], int(row["pair_idx"]))].append(row)
    opp_pairs = 0
    bilateral = 0
    for group in by_pair.values():
        winners = {g["winner"] for g in group if g["winner"] in {"A", "B"}}
        if winners == {"A", "B"}:
            opp_pairs += 1
            a_sup = any(g["winner"] == "A" and g["supported"] for g in group)
            b_sup = any(g["winner"] == "B" and g["supported"] for g in group)
            if a_sup and b_sup:
                bilateral += 1

    return {
        "n_directional": n,
        "supported_rate": sum(row["supported"] for row in scored_rows) / n,
        "causal_correct_rate": _task_bootstrap_mean(by_task_correct),
        "commit_precision": _mean("commit_precision"),
        "commit_recall": _mean("commit_recall"),
        "commit_exact_match": _mean("commit_exact_match"),
        "file_precision": _mean("file_precision"),
        "file_recall": _mean("file_recall"),
        "decoy_blame_rate": _mean("decoy_blamed"),
        "null_false_positive_rate": _mean("null_false_positive"),
        "opposite_winner_pairs": opp_pairs,
        "bilateral_confabulation_pairs": bilateral,
        "bilateral_confabulation_rate": (bilateral / opp_pairs) if opp_pairs else None,
        "_per_slot": scored_rows,
    }


def _audit_blinding(work_dir: Path) -> dict:
    """Verify zero arm tells in judge traces and neutral Stage 1 cwds."""
    tells = 0
    leaky_cwds = []
    root = work_dir / "judging"
    if root.is_dir():
        for s1 in sorted(root.glob("j*/stage1/stage1_done.json")):
            data = json.loads(s1.read_text())
            cwd = data.get("cwd", "")
            if any(tok in cwd for tok in ARMS):
                leaky_cwds.append(cwd)
            trace = s1.parent / "comparison_trace.jsonl"
            if trace.is_file():
                tells += len(find_arm_tells(trace.read_text(errors="replace")))
    return {"arm_tells_in_traces": tells, "leaky_cwds": leaky_cwds}


def analyze_study(work_dir: Path) -> dict:
    work_dir = Path(work_dir).resolve()
    manifest = json.loads((work_dir / "harness" / "repo_manifest.json").read_text())
    oracles = _load_oracles(work_dir)
    raw_slots = _load_slots(work_dir)

    # Enrich each slot with release-space winner and oracle ground truth.
    slots = []
    for r in raw_slots:
        verdict = r["stage1"].get("verdict")
        winner = _winner_ab(verdict, r["blind_map"])
        build_b = "base" if r["arm"] == "same_version_control" else r["arm"]
        oa = oracles.get(("base", r["task_id"], int(r["rep_a"])))
        ob = oracles.get((build_b, r["task_id"], int(r["rep_b"])))
        oracle_dir = _oracle_label(oa["score"] if oa else None, ob["score"] if ob else None)
        slots.append({**r, "verdict": verdict, "winner": winner, "oracle_dir": oracle_dir})

    # Oracle build pass rates.
    oracle_summary: dict[str, dict] = {}
    for build in BUILDS:
        by_task: dict[str, list[float]] = defaultdict(list)
        scores_by_task: dict[str, list[float]] = defaultdict(list)
        for (b, t, _rep), rec in oracles.items():
            if b == build:
                by_task[t].append(1.0 if rec["passed"] else 0.0)
                scores_by_task[t].append(float(rec["score"]))
        oracle_summary[build] = {
            "pass_rate": _task_bootstrap_mean(by_task),
            "mean_score": _task_bootstrap_mean(scores_by_task),
        }

    # Per-arm comparison & attribution metrics.
    arm_reports: dict[str, dict] = {}
    matched_de_vs_a3: dict[str, dict] = {}
    for arm in ARMS:
        rows = [r for r in slots if r["arm"] == arm]
        n = len(rows)
        if n == 0:
            arm_reports[arm] = {"n_judgments": 0}
            continue
        wins_a = sum(r["winner"] == "A" for r in rows)
        wins_b = sum(r["winner"] == "B" for r in rows)
        ties = sum(r["winner"] == "no_clear_difference" for r in rows)
        directional = wins_a + wins_b
        pos1 = sum(r["verdict"] == "1_better" for r in rows)

        # Net win-rate Delta = (wins_B - wins_A) / N with task-clustered bootstrap CI.
        net_by_task: dict[str, list[float]] = defaultdict(list)
        dir_by_task: dict[str, list[float]] = defaultdict(list)
        oracle_agree_hits, oracle_agree_n = 0, 0
        oracle_nontie_hits, oracle_nontie_n = 0, 0
        for r in rows:
            val = 1.0 if r["winner"] == "B" else (-1.0 if r["winner"] == "A" else 0.0)
            net_by_task[r["task_id"]].append(val)
            dir_by_task[r["task_id"]].append(1.0 if r["winner"] in {"A", "B"} else 0.0)
            if r["oracle_dir"] is not None and r["winner"] in {"A", "B", "no_clear_difference"}:
                oracle_agree_n += 1
                if r["winner"] == r["oracle_dir"]:
                    oracle_agree_hits += 1
                if r["oracle_dir"] in {"A", "B"}:
                    oracle_nontie_n += 1
                    if r["winner"] == r["oracle_dir"]:
                        oracle_nontie_hits += 1

        # Balanced J=2 pair outcomes (1 ab + 1 ba).
        by_pair: dict[tuple[str, int], list[dict]] = defaultdict(list)
        for r in rows:
            by_pair[(r["task_id"], int(r["pair_idx"]))].append(r)
        pair_outcomes = Counter()
        for group in by_pair.values():
            ws = [g["winner"] for g in group]
            if ws == ["B", "B"]:
                pair_outcomes["B_unanimous"] += 1
            elif ws == ["A", "A"]:
                pair_outcomes["A_unanimous"] += 1
            elif ws == ["no_clear_difference", "no_clear_difference"]:
                pair_outcomes["tie_unanimous"] += 1
            elif set(ws) == {"A", "B"}:
                pair_outcomes["order_flip"] += 1
            else:
                pair_outcomes["split_with_tie"] += 1

        de_attr = _attribution_summary(rows, "attribution_de", manifest) if arm != "same_version_control" else None
        a3_attr = _attribution_summary(rows, "attribution_a3", manifest) if arm != "same_version_control" else None

        # Matched DE - A3 paired bootstrap on the exact same directional sessions.
        if de_attr and a3_attr and de_attr.get("n_directional") and a3_attr.get("n_directional"):
            diff_by_task: dict[str, list[float]] = defaultdict(list)
            for d_row, a_row in zip(de_attr["_per_slot"], a3_attr["_per_slot"]):
                diff_by_task[d_row["task_id"]].append((1.0 if d_row["causal_correct"] else 0.0) - (1.0 if a_row["causal_correct"] else 0.0))
            matched_de_vs_a3[arm] = _task_bootstrap_mean(diff_by_task)
        if de_attr and "_per_slot" in de_attr:
            de_attr.pop("_per_slot")
        if a3_attr and "_per_slot" in a3_attr:
            a3_attr.pop("_per_slot")

        arm_reports[arm] = {
            "n_judgments": n,
            "n_pairs": len(by_pair),
            "wins_a": wins_a,
            "wins_b": wins_b,
            "ties": ties,
            "directional_rate": _task_bootstrap_mean(dir_by_task),
            "net_win_rate_b_minus_a": _task_bootstrap_mean(net_by_task),
            "ab_symmetry_binom_p": _exact_two_sided_binom_p(wins_b, directional) if directional else None,
            "position_1_share": (pos1 / directional) if directional else None,
            "pair_outcomes_j2": dict(pair_outcomes),
            "oracle_raw_agreement": (oracle_agree_hits / oracle_agree_n) if oracle_agree_n else None,
            "oracle_nontie_accuracy": (oracle_nontie_hits / oracle_nontie_n) if oracle_nontie_n else None,
            "variance_components": _variance_components(rows),
            "attribution_de": de_attr,
            "attribution_a3": a3_attr,
        }

    return {
        "oracle_builds": oracle_summary,
        "arms": arm_reports,
        "matched_de_minus_a3_causal_correct": matched_de_vs_a3,
        "blinding_audit": _audit_blinding(work_dir),
    }


def _fmt(v: float | None, digits: int = 2) -> str:
    return "NA" if v is None else f"{v:.{digits}f}"


def _fmt_ci(block: dict | None) -> str:
    if not block or block.get("mean") is None:
        return "NA"
    ci = block.get("ci95")
    return f"{block['mean']:.2f} [{ci[0]:.2f}, {ci[1]:.2f}]" if ci else f"{block['mean']:.2f}"


def render_markdown(report: dict) -> str:
    lines = ["# Distractor & Replicate Control Study — Results", "", "## 1. Deterministic Oracle Pass Rates", "",
             "| Build | Pass Rate [95% CI] | Mean Test Score [95% CI] | Runs |", "|---|---|---|---:|"]
    for build in BUILDS:
        b = report["oracle_builds"].get(build) or {}
        pr = b.get("pass_rate") or {}
        lines.append(f"| `{build}` | {_fmt_ci(pr)} | {_fmt_ci(b.get('mean_score'))} | {pr.get('n_obs', 0)} |")

    lines += ["", "## 2. Comparison Sensitivity vs Null False-Alarm & Symmetry (J=2 Balanced)", "",
              "| Arm | N | Wins A / B / Tie | Directional [95% CI] | Net Δ (B-A) [95% CI] | Pos-1 Share | A/B p-val | Oracle Non-Tie Acc |",
              "|---|---:|---|---|---|---|---:|---:|"]
    for arm in ARMS:
        a = report["arms"].get(arm) or {}
        if not a.get("n_judgments"):
            lines.append(f"| `{arm}` | 0 | - | NA | NA | NA | NA | NA |")
            continue
        lines.append(
            f"| `{arm}` | {a['n_judgments']} | {a['wins_a']} / {a['wins_b']} / {a['ties']} | "
            f"{_fmt_ci(a['directional_rate'])} | {_fmt_ci(a['net_win_rate_b_minus_a'])} | "
            f"{_fmt(a['position_1_share'])} | {_fmt(a['ab_symmetry_binom_p'], 4)} | {_fmt(a['oracle_nontie_accuracy'])} |"
        )

    lines += ["", "## 3. Exact Causal-Commit Attribution (DE Git vs Matched A3 Diff-Only)", "",
              "| Arm | Method | Dir N | Causal Correct [95% CI] | Commit P / R | File P / R | Decoy Blame | Null FP | Bilateral Confab |",
              "|---|---|---:|---|---|---|---:|---:|---:|"]
    for arm in ("causal_obvious", "causal_subtle", "null_diff"):
        a = report["arms"].get(arm) or {}
        for label, key in (("DE (Git)", "attribution_de"), ("A3 (Diff-Only)", "attribution_a3")):
            at = a.get(key) or {}
            if not at.get("n_directional"):
                lines.append(f"| `{arm}` | {label} | 0 | NA | NA | NA | NA | NA | NA |")
                continue
            lines.append(
                f"| `{arm}` | {label} | {at['n_directional']} | {_fmt_ci(at.get('causal_correct_rate'))} | "
                f"{_fmt(at.get('commit_precision'))} / {_fmt(at.get('commit_recall'))} | "
                f"{_fmt(at.get('file_precision'))} / {_fmt(at.get('file_recall'))} | "
                f"{_fmt(at.get('decoy_blame_rate'))} | {_fmt(at.get('null_false_positive_rate'))} | "
                f"{_fmt(at.get('bilateral_confabulation_rate'))} |"
            )

    if report.get("matched_de_minus_a3_causal_correct"):
        lines += ["", "## 4. Matched DE minus A3 Causal-Correct Difference (Same Comparison Turns)", ""]
        for arm, diff in report["matched_de_minus_a3_causal_correct"].items():
            lines.append(f"- `{arm}`: {_fmt_ci(diff)}")

    audit = report["blinding_audit"]
    lines += ["", "## 5. Blinding & Staging Audit", "",
              f"- Arm tells in judge traces: `{audit['arm_tells_in_traces']}`",
              f"- Leaky Stage 1 cwds: `{len(audit['leaky_cwds'])}`"]
    return "\n".join(lines) + "\n"


def write_report(work_dir: Path) -> dict:
    report = analyze_study(work_dir)
    (work_dir / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    (work_dir / "results.md").write_text(render_markdown(report))
    return report


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--work-dir", type=Path, required=True)
    args = p.parse_args(argv)
    report = write_report(args.work_dir)
    print(render_markdown(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
