"""Build the pair manifest and the three-judgment schedule for one execution replicate.

Schema ``judging-schedule-v1``, byte-compatible with the files that drove the
study (``judging/manifest-rep<N>-pairs.json``, ``judging/schedule-rep<N>-x3.json``):

- one pair per task with both arms present and neither run excluded by the
  infra audit (``execution/infra-audit-rep<N>-<feature>.json``);
- three judgments per pair, presentation orders 2:1 within the pair and
  alternating by pair index (even pairs ab,ab,ba; odd pairs ba,ba,ab), the
  three assigned to slots in seeded random order; launch order seeded too;
- seed = 20260907 + rep, so every replicate is order-matched to rep 0.

Feature table: judging feature name, control release, treatment release, and
the two verified worktrees the attribution stage inspects. Deferred discovery
and Code Mode are configuration flags at run time; their attribution worktrees
are the base commit and one commit that flips the flag's default (2026-09-10).

    python -m experiments.evaluator.build_schedule <results_root> <worktree_root> <rep> [--features warning image deferred]

Same-version pairs (no-change control). ``--same-version <rep_a> <rep_b>`` pairs
each task's run of one release at ``rep_a`` with the same release at ``rep_b``,
for both releases. The code is identical on both sides, so a directional verdict
is not evidence of a version effect: it is judge noise or a real difference
between two runs of a stochastic agent. Any ``supported_connection`` is a false positive.
The pair id carries the release so the two arms stay separate downstream.
Files are ``manifest-same-rep<a>v<b>-pairs.json`` and
``schedule-same-rep<a>v<b>-x3.json``; seed = SEED_BASE + 1000 + rep_a.

    python -m experiments.evaluator.build_schedule <results_root> <worktree_root> 0 --features image --same-version 0 1
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

SCHEMA_MANIFEST = "judging-manifest-v1"
SCHEMA_SCHEDULE = "judging-schedule-v1"
JUDGE_MODEL = "vertex/claude-opus-4-8"
SEED_BASE = 20260907
JUDGMENTS_PER_PAIR = 3
CONSENSUS_RULE = ">=2 of 3 valid slots on the same substantive label; indeterminate/invalid never lower the threshold"
ORDER_RULE = "ab = canonical task-hash orientation; ba = canonical orientation inverted via --flip-orientation. 2:1 within pair, alternating by pair index."

#: execution dir -> (feature, control release, treatment release, worktree A, worktree B)
FEATURES: dict[str, tuple[str, str, str, str, str]] = {
    "warning": ("warning_visibility", "warning-hidden", "warning-visible", "ordered-output-before", "ordered-output-after"),
    "image": ("image_inspection", "pr2723-before", "pr2723-after", "view-image-2723-before", "view-image-2723-after"),
    "deferred": ("deferred_discovery", "deferred-off", "deferred-on", "deferred-off", "deferred-on"),
    "compaction": ("compaction", "compaction-before", "compaction-after", "compact-5292-before", "compact-5292-after"),
    "code-mode": ("code_mode", "code-mode-off", "code-mode-on", "code-mode-off", "code-mode-on"),
    # Controlled attribution suite (execution/controlled-attribution/<experiment>/runs-rep<N>/).
    # Positive arms: control is the unchanged deferred revision (controlled-base), treatment is one
    # commit on top of it. Negative arm: both worktrees identical; the treatment run is a trace copy
    # with one tool result blanked (corrupt_trace.py), so the diff is empty by construction.
    "controlled-attribution/search-songs": ("controlled_search_songs", "search-songs-on", "search-songs-off", "controlled-base", "controlled-search-songs-off"),
    "controlled-attribution/playcount-offset": ("controlled_playcount_offset", "playcount-offset-off", "playcount-offset-on", "controlled-base", "controlled-playcount-offset-on"),
    "controlled-attribution/trace-corrupt": ("controlled_trace_corrupt", "deferred-off", "trace-corrupt-on", "controlled-base", "controlled-base"),
}


def pairs_for(results_root: Path, worktree_root: Path, execution_dir: str, rep: int) -> list[dict]:
    feature, control, treatment, wa, wb = FEATURES[execution_dir]
    runs_dir = results_root / "execution" / execution_dir / f"runs-rep{rep}"
    audit_path = results_root / "execution" / f"infra-audit-rep{rep}-{execution_dir}.json"
    excluded = set(json.loads(audit_path.read_text())["infra_excluded"]) if audit_path.exists() else set()
    runs = {p.name: p for p in list(runs_dir.glob("run_*")) + list(runs_dir.glob("*/run_*")) if p.is_dir()}
    suffix = f"_{control}_rep{rep}"
    tasks = sorted(n[len("run_"):].rsplit(suffix, 1)[0] for n in runs if n.endswith(suffix))
    out = []
    for task in tasks:
        a, b = f"run_{task}_{control}_rep{rep}", f"run_{task}_{treatment}_rep{rep}"
        if a not in runs or b not in runs or a in excluded or b in excluded:
            continue
        out.append({
            "feature": feature, "task_id": task, "run_a": str(runs[a]), "run_b": str(runs[b]),
            "worktree_a": str(worktree_root / wa), "worktree_b": str(worktree_root / wb),
        })
    return out


def same_version_pairs_for(results_root: Path, worktree_root: Path, execution_dir: str, rep_a: int, rep_b: int,
                           ignore_infra_signals: frozenset[str] = frozenset()) -> list[dict]:
    """``ignore_infra_signals`` names infra-audit signals that do not exclude a run here. Only
    ``missing_files`` is meaningful: it fires on an absent ``benchmark_result.json``, which the
    judge never sees; the native score can be written after judging. Every other signal excludes."""
    feature, control, treatment, wa, wb = FEATURES[execution_dir]
    out = []
    for release, wt in ((control, wa), (treatment, wb)):
        dirs, excluded = {}, set()
        for rep in (rep_a, rep_b):
            runs_dir = results_root / "execution" / execution_dir / f"runs-rep{rep}"
            audit_path = results_root / "execution" / f"infra-audit-rep{rep}-{execution_dir}.json"
            if audit_path.exists():
                audit = json.loads(audit_path.read_text())
                for name, cell in audit["cells"].items():
                    if set(cell["infra"]) - ignore_infra_signals:
                        excluded.add(name)
            dirs[rep] = {p.name: p for p in list(runs_dir.glob("run_*")) + list(runs_dir.glob("*/run_*")) if p.is_dir()}
        suffix = f"_{release}_rep{rep_a}"
        tasks = sorted(n[len("run_"):].rsplit(suffix, 1)[0] for n in dirs[rep_a] if n.endswith(suffix))
        for task in tasks:
            a, b = f"run_{task}_{release}_rep{rep_a}", f"run_{task}_{release}_rep{rep_b}"
            if a not in dirs[rep_a] or b not in dirs[rep_b] or a in excluded or b in excluded:
                continue
            out.append({
                "feature": feature, "task_id": f"{task}__{release}", "run_a": str(dirs[rep_a][a]), "run_b": str(dirs[rep_b][b]),
                "worktree_a": str(worktree_root / wt), "worktree_b": str(worktree_root / wt),
                "same_version": True, "release": release,
            })
    return out


def build(results_root: Path, worktree_root: Path, rep: int, features: list[str], same_version: tuple[int, int] | None = None,
          ignore_infra_signals: frozenset[str] = frozenset(), judgments_per_pair: int = JUDGMENTS_PER_PAIR) -> tuple[dict, dict]:
    """``judgments_per_pair`` is 3 for the study (2-of-3 consensus). A same-version pilot may use 1:
    one slot per pair, order alternating by pair index (no counterbalancing inside a pair is possible)."""
    if judgments_per_pair not in (1, 3):
        raise ValueError("judgments_per_pair must be 1 or 3")
    if judgments_per_pair == 1 and not same_version:
        raise ValueError("single-judgment schedules are for same-version pilots only")
    if same_version:
        entries = [e for f in features for e in same_version_pairs_for(results_root, worktree_root, f, *same_version, ignore_infra_signals=ignore_infra_signals)]
        seed = SEED_BASE + 1000 + same_version[0]
    else:
        entries = [e for f in features for e in pairs_for(results_root, worktree_root, f, rep)]
        seed = SEED_BASE + rep
    manifest = {
        "schema": SCHEMA_MANIFEST, "rep": rep, "judge_model": JUDGE_MODEL, "shared_outcome_taxonomy": True,
        "same_version": list(same_version) if same_version else None,
        "ignored_infra_signals": sorted(ignore_infra_signals),
        "pair_count": len(entries),
        "counts": {f: sum(e["feature"] == f for e in entries) for f in sorted({e["feature"] for e in entries})},
        "entries": entries,
    }
    rng = random.Random(seed)
    slots = []
    for i, e in enumerate(entries):
        majority = "ab" if i % 2 == 0 else "ba"
        minority = "ba" if majority == "ab" else "ab"
        orders = [majority] if judgments_per_pair == 1 else [majority, majority, minority]
        rng.shuffle(orders)
        for s, order in enumerate(orders, start=1):
            slots.append({"pair": f"{e['feature']}/{e['task_id']}", "feature": e["feature"], "task_id": e["task_id"], "slot": s, "order": order,
                          "launch_index": 0, "run_a": e["run_a"], "run_b": e["run_b"], "worktree_a": e["worktree_a"], "worktree_b": e["worktree_b"]})
    rng.shuffle(slots)
    for k, s in enumerate(slots, start=1):
        s["launch_index"] = k
    schedule = {
        "schema": SCHEMA_SCHEDULE, "seed": seed, "judge_model": JUDGE_MODEL, "pairs": len(entries),
        "slots_per_pair": judgments_per_pair, "slots": len(slots),
        "consensus_rule": CONSENSUS_RULE if judgments_per_pair == 3 else "none: single judgment per pair (pilot, no consensus)",
        "order_rule": ORDER_RULE if judgments_per_pair == 3 else "ab/ba alternating by pair index; one slot per pair",
        "slots_list": slots,
    }
    return manifest, schedule


def write(manifest: dict, schedule: dict, judging_dir: Path, rep: int, same_version: tuple[int, int] | None = None,
          judgments_per_pair: int = JUDGMENTS_PER_PAIR) -> tuple[Path, Path]:
    judging_dir.mkdir(parents=True, exist_ok=True)
    tag = f"same-rep{same_version[0]}v{same_version[1]}" if same_version else f"rep{rep}"
    mp = judging_dir / f"manifest-{tag}-pairs.json"
    mp.write_text(json.dumps(manifest, indent=1) + "\n")
    schedule = {**schedule, "manifest": mp.name, "manifest_sha256": hashlib.sha256(mp.read_bytes()).hexdigest()}
    sp = judging_dir / f"schedule-{tag}-x{judgments_per_pair}.json"
    sp.write_text(json.dumps(schedule, indent=1) + "\n")
    return mp, sp


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Build manifest and three-judgment schedule for one replicate.")
    ap.add_argument("results_root", type=Path)
    ap.add_argument("worktree_root", type=Path)
    ap.add_argument("rep", type=int)
    ap.add_argument("--features", nargs="+", default=["warning", "image", "deferred"], choices=sorted(FEATURES))
    ap.add_argument("--same-version", nargs=2, type=int, metavar=("REP_A", "REP_B"),
                    help="pair each release with itself across two replicates (no-change control)")
    ap.add_argument("--ignore-infra-signal", action="append", default=[], choices=["missing_files"],
                    help="same-version only: infra-audit signal that does not exclude a run (recorded in the manifest)")
    ap.add_argument("--judgments-per-pair", type=int, default=JUDGMENTS_PER_PAIR, choices=[1, 3],
                    help="1 is allowed for same-version pilots only")
    a = ap.parse_args(argv)
    sv = tuple(a.same_version) if a.same_version else None
    if a.ignore_infra_signal and not sv:
        ap.error("--ignore-infra-signal applies to --same-version schedules only")
    manifest, schedule = build(a.results_root, a.worktree_root, a.rep, a.features, sv, frozenset(a.ignore_infra_signal), a.judgments_per_pair)
    mp, sp = write(manifest, schedule, a.results_root / "judging", a.rep, sv, a.judgments_per_pair)
    print(f"{'same-version ' + str(sv) if sv else 'rep' + str(a.rep)}: pairs {manifest['pair_count']} {manifest['counts']} | slots {schedule['slots']} | {mp.name}, {sp.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
