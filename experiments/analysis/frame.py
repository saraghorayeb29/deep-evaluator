"""Verdict frame: one row per judgment, every method, one shape.

The analysis layer reads this frame and nothing else. Readers here open the
files each method wrote to disk and produce rows of a single shape; they make
no model calls and perform no aggregation (majority votes, agreement, kappa are
computed downstream from these rows).

Unblinding is a pure function of on-disk files. For scheduled judgments the
blind map ("Version 1" -> "A"/"B") is recomputed with ``blinded_runs`` from the
task id and the schedule's presentation order, where A is ``run_a`` and B is
``run_b`` from the pair manifest. Which of A/B is the treatment is read from
each run's ``release`` field through the explicit table ``TREATMENT_RELEASES``
below; nothing is inferred from directory names.

Vocabulary (EXPERIMENTS.md): a *pair* is the two executions of one task under
the two conditions; a *judgment* is one independent verdict on a pair; a
*label* is the unblinded verdict on the three-label scale
``treatment`` / ``control`` / ``tie``, or ``abstain`` with a reason.
"""

from __future__ import annotations

import csv
import json

from experiments.evaluator.common import verdict_from_message
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Iterable, Iterator

from experiments.evaluator.common import DEFAULT_MODEL as JUDGE_MODEL, VALID_VERDICTS, blinded_runs

# --------------------------------------------------------------------------- #
# Constants
# --------------------------------------------------------------------------- #

LABELS = ("treatment", "control", "tie", "abstain")

#: Verdict text the judge emits -> label, before orientation is applied.
#: ``1_better`` / ``2_better`` are resolved with the blind map.
VERDICT_TO_TIE_OR_ABSTAIN = {
    "no_clear_difference": "tie",
    "indeterminate": "abstain",
}

#: ``release`` values that denote the treatment arm, per feature. Every other
#: release string seen in a run.json for that feature is the control arm. A
#: release not listed in either set is an error, never a guess.
TREATMENT_RELEASES: dict[str, set[str]] = {
    "warning_visibility": {"warning-visible"},
    "image_inspection": {"pr2723-after"},
    "deferred_discovery": {"deferred-on"},
    "compaction": {"compaction-after"},
    "code_mode": {"code-mode-on"},
}
CONTROL_RELEASES: dict[str, set[str]] = {
    "warning_visibility": {"warning-hidden"},
    "image_inspection": {"pr2723-before"},
    "deferred_discovery": {"deferred-off"},
    "compaction": {"compaction-before"},
    "code_mode": {"code-mode-off"},
}

#: Abstention reasons the frame distinguishes. ``missing`` means the judgment
#: was scheduled and no result file exists; ``invalid`` means a result exists
#: but its verdict is outside VALID_VERDICTS (malformed model output).
ABSTAIN_REASONS = ("indeterminate", "not_judgeable", "missing", "invalid", "no_consensus", "")


# --------------------------------------------------------------------------- #
# Row
# --------------------------------------------------------------------------- #


@dataclass
class Row:
    method: str
    feature: str
    task_id: str
    execution_rep: int
    judgment_index: int
    order: str  # "ab" canonical, "ba" flipped, "" where order does not apply
    blinded_verdict: str  # exactly what the method emitted
    label: str  # treatment / control / tie / abstain
    abstain_reason: str = ""
    model: str = ""
    attribution_label: str = ""
    attribution_files: str = ""  # ";"-joined
    causal_strength: str = ""
    native_score_treatment: float | None = None
    native_score_control: float | None = None
    source_path: str = ""

    def __post_init__(self) -> None:
        if self.label not in LABELS:
            raise ValueError(f"label {self.label!r} not in {LABELS}")
        if self.abstain_reason not in ABSTAIN_REASONS:
            raise ValueError(f"abstain_reason {self.abstain_reason!r} not in {ABSTAIN_REASONS}")
        if (self.label == "abstain") != bool(self.abstain_reason):
            raise ValueError("abstain label and abstain_reason must appear together")


COLUMNS = [f.name for f in fields(Row)]


# --------------------------------------------------------------------------- #
# Orientation
# --------------------------------------------------------------------------- #


def arm_of_release(feature: str, release: str) -> str:
    """Return 'treatment' or 'control' for a run's release string."""
    if release in TREATMENT_RELEASES.get(feature, set()):
        return "treatment"
    if release in CONTROL_RELEASES.get(feature, set()):
        return "control"
    raise ValueError(f"unknown release {release!r} for feature {feature!r}")


def unblind(verdict: str, blind_map: dict[str, str], arm_of_source: dict[str, str]) -> tuple[str, str]:
    """Map a blinded verdict to (label, abstain_reason).

    ``blind_map`` is the judge's ``{"Version 1": "A", "Version 2": "B"}``;
    ``arm_of_source`` maps "A"/"B" to "treatment"/"control".
    """
    if verdict in VERDICT_TO_TIE_OR_ABSTAIN:
        label = VERDICT_TO_TIE_OR_ABSTAIN[verdict]
        return (label, "indeterminate") if label == "abstain" else (label, "")
    if verdict == "not_judgeable":
        return "abstain", "not_judgeable"
    if verdict not in VALID_VERDICTS:
        return "abstain", "invalid"
    version = "Version 1" if verdict == "1_better" else "Version 2"
    return arm_of_source[blind_map[version]], ""


def canonical_order(task_id: str, flipped: bool) -> str:
    """'ab' if Version 1 is run_a under this presentation, else 'ba'.

    Uses the frozen ``blinded_runs`` so the frame and the judge cannot drift.
    """
    ordered = blinded_runs(task_id, Path("a"), {}, Path("b"), {}, flip=flipped)
    return "ab" if ordered[0][1] == "A" else "ba"


# --------------------------------------------------------------------------- #
# Manifest and run records
# --------------------------------------------------------------------------- #


def load_manifest(path: Path) -> list[dict]:
    data = json.loads(Path(path).read_text())
    return list(data["entries"])


def _run_record(run_dir: Path) -> dict:
    return json.loads((Path(run_dir) / "run.json").read_text())


def _arms_for_pair(entry: dict) -> tuple[dict[str, str], dict[str, Path]]:
    """Return ({"A": arm, "B": arm}, {"treatment": run_dir, "control": run_dir})."""
    feature = entry["feature"]
    arm_a = arm_of_release(feature, _run_record(entry["run_a"])["release"])
    arm_b = arm_of_release(feature, _run_record(entry["run_b"])["release"])
    if arm_a == arm_b:
        raise ValueError(f"pair {entry['task_id']}: both runs are {arm_a}")
    return {"A": arm_a, "B": arm_b}, {arm_a: Path(entry["run_a"]), arm_b: Path(entry["run_b"])}


def _native_score(run_dir: Path) -> float | None:
    p = Path(run_dir) / "benchmark_result.json"
    if not p.exists():
        return None
    value = json.loads(p.read_text()).get("score")
    return None if value is None else float(value)


# --------------------------------------------------------------------------- #
# Readers
# --------------------------------------------------------------------------- #


def _judgment_row(
    slot_dir: Path,
    entry: dict,
    *,
    method: str,
    judgment_index: int,
    flipped: bool,
    execution_rep: int,
) -> Row:
    """One row from a judgment slot: the two final-message files the judge wrote, nothing else.

    The blind map ("Version 1" -> "A"/"B") is recomputed with the same rule the driver used
    (``blinded_runs`` on task id and presentation order), so no driver record is needed.
    """
    arm_of_source, run_of_arm = _arms_for_pair(entry)
    verdict_path = slot_dir / "comparison_verdict.json"
    common: dict[str, Any] = dict(
        method=method,
        feature=entry["feature"],
        task_id=entry["task_id"],
        execution_rep=execution_rep,
        judgment_index=judgment_index,
        order=canonical_order(entry["task_id"], flipped),
        native_score_treatment=_native_score(run_of_arm["treatment"]),
        native_score_control=_native_score(run_of_arm["control"]),
        source_path=str(verdict_path),
    )
    if not verdict_path.is_file():
        return Row(blinded_verdict="", label="abstain", abstain_reason="missing", **common)
    try:
        verdict_record = verdict_from_message(verdict_path.read_text(), "verdict")
    except ValueError:
        return Row(blinded_verdict=verdict_path.read_text()[:80], label="abstain", abstain_reason="invalid", **common)
    record_a, record_b = _run_record(entry["run_a"]), _run_record(entry["run_b"])
    blind_map = {label: source for label, source, _, _ in blinded_runs(
        record_a["task_id"], Path(entry["run_a"]), record_a, Path(entry["run_b"]), record_b, flip=flipped)}
    verdict = str(verdict_record.get("verdict") or "")
    label, reason = unblind(verdict, blind_map, arm_of_source)
    attribution: dict = {}
    attribution_path = slot_dir / "attribution_verdict.json"
    if attribution_path.is_file():
        try:
            attribution = verdict_from_message(attribution_path.read_text(), "attribution")
        except ValueError:
            attribution = {}
    return Row(
        blinded_verdict=verdict,
        label=label,
        abstain_reason=reason,
        model=JUDGE_MODEL,
        attribution_label=str(attribution.get("attribution") or ""),
        attribution_files=";".join(attribution.get("attributed_files") or []) if isinstance(attribution.get("attributed_files"), list) else str(attribution.get("attributed_files") or ""),
        causal_strength=str(attribution.get("causal_strength") or ""),
        **common,
    )


def read_scheduled(reviews_root: Path, schedule_path: Path, manifest_path: Path, *, method: str, execution_rep: int = 0) -> Iterator[Row]:
    """One row per scheduled judgment for any arm that writes ``comparison_verdict.json`` per slot.

    Used for the full method (``deep_evaluator``), A1 and A3, which all write the
    same verdict files on the same schedule; a ``not_judgeable`` verdict (A1)
    becomes an abstention with that reason. Directory names still say
    ``slot<k>``; the frame calls it ``judgment_index``.
    """
    entries = {(e["feature"], e["task_id"]): e for e in load_manifest(manifest_path)}
    schedule = json.loads(Path(schedule_path).read_text())
    for slot in schedule["slots_list"]:
        entry = entries[(slot["feature"], slot["task_id"])]
        slot_dir = Path(reviews_root) / slot["feature"] / slot["task_id"] / f"slot{slot['slot']}"
        yield _judgment_row(
            slot_dir,
            entry,
            method=method,
            judgment_index=int(slot["slot"]),
            flipped=(slot["order"] == "ba"),
            execution_rep=execution_rep,
        )



def read_native(manifest_path: Path, *, tie_band: float = 0.0, execution_rep: int = 0) -> Iterator[Row]:
    """Native scorer as a method row: sign of (treatment - control) with a tie band.

    ``tie_band`` is the frozen per-feature band once scores are frozen; until
    then the default 0.0 treats any nonzero difference as directional.
    """
    for entry in load_manifest(manifest_path):
        _, run_of_arm = _arms_for_pair(entry)
        t, c = _native_score(run_of_arm["treatment"]), _native_score(run_of_arm["control"])
        common: dict[str, Any] = dict(
            method="native",
            feature=entry["feature"],
            task_id=entry["task_id"],
            execution_rep=execution_rep,
            judgment_index=1,
            order="",
            native_score_treatment=t,
            native_score_control=c,
            source_path=str(run_of_arm["treatment"] / "benchmark_result.json"),
        )
        if t is None or c is None:
            yield Row(blinded_verdict="", label="abstain", abstain_reason="missing", **common)
            continue
        diff = t - c
        label = "tie" if abs(diff) <= tie_band else ("treatment" if diff > 0 else "control")
        yield Row(blinded_verdict=f"{diff:+.6f}", label=label, **common)


# --------------------------------------------------------------------------- #
# Assembly and I/O
# --------------------------------------------------------------------------- #


def relative_source_paths(rows: Iterable[Row], root: Path | str) -> list[Row]:
    """Rows with ``source_path`` rewritten relative to the results root, so a frame carries no local paths."""
    root_text = str(Path(root)).rstrip("/") + "/"
    out = []
    for row in rows:
        if not row.source_path.startswith(root_text):
            raise ValueError(f"source_path outside {root_text}: {row.source_path}")
        out.append(Row(**{**asdict(row), "source_path": row.source_path[len(root_text):]}))
    return out


def write_csv(rows: Iterable[Row], path: Path) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow(asdict(row))
            n += 1
    return n


def read_csv(path: Path) -> list[Row]:
    out = []
    with Path(path).open(newline="") as fh:
        for rec in csv.DictReader(fh):
            for k in ("execution_rep", "judgment_index"):
                rec[k] = int(rec[k])
            for k in ("native_score_treatment", "native_score_control"):
                rec[k] = float(rec[k]) if rec[k] not in ("", "None") else None
            out.append(Row(**rec))
    return out


SCHEDULED_METHODS = ("deep_evaluator", "a1", "a3")


def build_frame(judging_dir: Path, *, execution_rep: int = 0) -> list[Row]:
    """Every method present under one judging directory, e.g. ``judging/rep0``.

    Beside it: ``schedule-rep<N>-x3.json`` (naming its manifest). Inside it, one folder per
    method: ``deep_evaluator``, ``a1``, ``a3`` (scheduled, three judgments per pair),
    ``mtbench`` and ``aaj`` (one output per pair). Absent folders are skipped.
    """
    judging_dir = Path(judging_dir)
    # A replicate may be judged from several schedule files (the four original features in
    # schedule-rep<N>-x3.json, later features in schedule-rep<N>-<feature>-x3.json); each names
    # its own manifest. A pair may appear in more than one (compaction was re-scheduled on its own
    # after the main file); the first file in sorted order that carries a pair owns it.
    schedules = sorted(judging_dir.parent.glob(f"schedule-rep{execution_rep}-*x3.json"))
    rows: list[Row] = []
    seen: set[tuple[str, str, str, int]] = set()

    def keep(new_rows):
        for r in new_rows:
            key = (r.method, r.feature, r.task_id, r.judgment_index)
            if key not in seen:
                seen.add(key)
                rows.append(r)

    for schedule in schedules:
        manifest = judging_dir.parent / json.loads(schedule.read_text())["manifest"]
        keep(read_native(manifest, execution_rep=execution_rep))
        for method in SCHEDULED_METHODS:
            if (judging_dir / method).is_dir():
                keep(read_scheduled(judging_dir / method, schedule, manifest, method=method, execution_rep=execution_rep))
    manifests = [judging_dir.parent / json.loads(s.read_text())["manifest"] for s in schedules]
    # Comparators: first pass in ``mtbench/`` and ``aaj/`` (the authors' single-pass protocol),
    # repeat passes in ``<method>-j2/`` and ``<method>-j3/`` (added 2026-09-11 so every method
    # carries three judgments per pair). Judgment index follows the folder.
    for method, reader in (("mtbench", read_mtbench), ("aaj", read_agent_as_a_judge)):
        for index, folder in ((1, method), (2, f"{method}-j2"), (3, f"{method}-j3")):
            if (judging_dir / folder).is_dir():
                for manifest in manifests:
                    keep(reader(judging_dir / folder, manifest, execution_rep=execution_rep, judgment_index=index))
    return rows


def _pair_common(method: str, entry: dict, source_path: Path, execution_rep: int, judgment_index: int = 1) -> dict[str, Any]:
    arm_of_source, run_of_arm = _arms_for_pair(entry)
    return dict(method=method, feature=entry["feature"], task_id=entry["task_id"], execution_rep=execution_rep,
                judgment_index=judgment_index, order="", native_score_treatment=_native_score(run_of_arm["treatment"]),
                native_score_control=_native_score(run_of_arm["control"]), source_path=str(source_path)), arm_of_source


def read_mtbench(root: Path, manifest_path: Path, *, execution_rep: int = 0, judgment_index: int = 1) -> Iterator[Row]:
    """FastChat pairwise: run-1 is run_a. A winner only when both presentation orders agree (FastChat's rule)."""
    for entry in load_manifest(manifest_path):
        path = Path(root) / entry["feature"] / entry["task_id"] / "gpt-4_pair.jsonl"
        common, arm_of_source = _pair_common("mtbench_pair", entry, path, execution_rep, judgment_index)
        if not path.is_file():
            yield Row(blinded_verdict="", label="abstain", abstain_reason="missing", **common)
            continue
        record = json.loads(path.read_text().splitlines()[0])
        g1, g2 = record.get("g1_winner"), record.get("g2_winner")
        blinded = f"{g1}/{g2}"
        if "error" in (g1, g2):
            yield Row(blinded_verdict=blinded, label="abstain", abstain_reason="invalid", **common)
        elif g1 == g2 and g1 in ("model_1", "model_2"):
            yield Row(blinded_verdict=blinded, label=arm_of_source["A" if g1 == "model_1" else "B"], **common)
        else:
            yield Row(blinded_verdict=blinded, label="tie", **common)


def read_agent_as_a_judge(root: Path, manifest_path: Path, *, execution_rep: int = 0, judgment_index: int = 1) -> Iterator[Row]:
    """Agent-as-a-Judge grades each run against its requirements; the pair label is the sign of the
    difference in the fraction satisfied (equal fractions are a tie)."""
    for entry in load_manifest(manifest_path):
        folder = Path(root) / entry["feature"] / entry["task_id"]
        common, arm_of_source = _pair_common("aaj", entry, folder, execution_rep, judgment_index)
        scores: dict[str, float] = {}
        for source in ("a", "b"):
            path = folder / f"{source}.json"
            if path.is_file():
                stats = json.loads(path.read_text())["judge_stats"]
                scores[source] = sum(1 for item in stats if str(item.get("satisfied")) == "True") / max(1, len(stats))
        if len(scores) != 2:
            yield Row(blinded_verdict="", label="abstain", abstain_reason="missing", **common)
            continue
        blinded = f"a={scores['a']:.2f} b={scores['b']:.2f}"
        if scores["a"] == scores["b"]:
            yield Row(blinded_verdict=blinded, label="tie", **common)
        else:
            yield Row(blinded_verdict=blinded, label=arm_of_source["A" if scores["a"] > scores["b"] else "B"], **common)


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--judging-dir", type=Path, required=True, help="e.g. <results>/judging/rep0")
    parser.add_argument("--rep", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--relative-to", type=Path, help="results root; source_path is written relative to it")
    args = parser.parse_args(argv)
    rows = build_frame(args.judging_dir, execution_rep=args.rep)
    if args.relative_to:
        rows = relative_source_paths(rows, args.relative_to)
    n = write_csv(rows, args.out)
    by_method: dict[str, int] = {}
    for r in rows:
        by_method[r.method] = by_method.get(r.method, 0) + 1
    print(f"wrote {n} rows to {args.out}: {by_method}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
