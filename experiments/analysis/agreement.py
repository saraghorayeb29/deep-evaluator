"""Agreement statistics between a method and a reference, on the same pairs.

Everything here is computed from ``frame.Row`` objects; no file I/O and no
model calls. Definitions follow "Analysis layer and reported figures, decided
2026-09-08" in EXPERIMENTS.md:

- three-label scale ``treatment`` / ``control`` / ``tie``; ``abstain`` is
  counted in coverage and excluded from the confusion table, never recoded;
- raw agreement = fraction of covered pairs where method and reference labels
  match, pair by pair;
- Cohen's kappa on the three labels; NA when either side is constant;
- tie-excluded agreement as a sensitivity row (MT-Bench setup S2);
- uncertainty from a seeded task-cluster bootstrap (resample pairs, keep the
  judgments of one pair together), 2,000 replicates, 95% percentile interval;
  exact binomial interval when the observed proportion is 0 or 1.

The ``reference`` is any set of rows on the same pairs (human, native, another
method). One pair may carry several method rows (three judgments) and one
reference row; every method row is compared with the pair's reference label,
so a pair with three judgments contributes three comparisons. Pair-level
majority is a separate reducer (``majority_rows``) applied before calling
``agreement`` when the unit of analysis is the pair.
"""

from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Iterable, Sequence

from experiments.analysis.frame import Row

SUBSTANTIVE = ("treatment", "control", "tie")
PairKey = tuple[str, str, int]  # (feature, task_id, execution_rep)


def pair_key(r: Row) -> PairKey:
    return (r.feature, r.task_id, r.execution_rep)


# --------------------------------------------------------------------------- #
# Reducers
# --------------------------------------------------------------------------- #


def majority_rows(rows: Iterable[Row], *, threshold: int = 2, method: str | None = None) -> list[Row]:
    """Reduce several judgments per pair to one row per pair by the frozen rule.

    At least ``threshold`` valid judgments on the same substantive label;
    abstentions never lower the threshold; otherwise ``abstain`` with reason
    ``no_consensus``. Raw scores and source paths are carried from the first
    judgment of the pair.
    """
    by_pair: dict[PairKey, list[Row]] = defaultdict(list)
    for r in rows:
        by_pair[pair_key(r)].append(r)
    out: list[Row] = []
    for key, group in sorted(by_pair.items()):
        group = sorted(group, key=lambda r: r.judgment_index)
        votes = Counter(r.label for r in group if r.label in SUBSTANTIVE)
        top = votes.most_common(1)
        first = group[0]
        if top and top[0][1] >= threshold:
            label, reason = top[0][0], ""
        else:
            label, reason = "abstain", "no_consensus"
        out.append(
            Row(
                method=method or f"{first.method}_majority",
                feature=first.feature,
                task_id=first.task_id,
                execution_rep=first.execution_rep,
                judgment_index=0,
                order="",
                blinded_verdict="|".join(r.blinded_verdict for r in group),
                label=label,
                abstain_reason=reason,
                model=first.model,
                native_score_treatment=first.native_score_treatment,
                native_score_control=first.native_score_control,
                source_path=first.source_path,
            )
        )
    return out


def reference_labels(reference_rows: Iterable[Row]) -> dict[PairKey, str]:
    """One label per pair from the reference rows; refuses duplicates."""
    out: dict[PairKey, str] = {}
    for r in reference_rows:
        k = pair_key(r)
        if k in out:
            raise ValueError(f"reference has more than one row for pair {k}; reduce it first")
        out[k] = r.label
    return out


# --------------------------------------------------------------------------- #
# Statistics
# --------------------------------------------------------------------------- #


@dataclass
class Confusion:
    """3x3 table, rows = reference label, columns = method label."""

    counts: dict[tuple[str, str], int] = field(default_factory=Counter)

    def add(self, ref: str, method: str) -> None:
        self.counts[(ref, method)] = self.counts.get((ref, method), 0) + 1

    @property
    def n(self) -> int:
        return sum(self.counts.values())

    def cell(self, ref: str, method: str) -> int:
        return self.counts.get((ref, method), 0)

    def row_totals(self) -> dict[str, int]:
        return {a: sum(self.cell(a, b) for b in SUBSTANTIVE) for a in SUBSTANTIVE}

    def col_totals(self) -> dict[str, int]:
        return {b: sum(self.cell(a, b) for a in SUBSTANTIVE) for b in SUBSTANTIVE}

    def matrix(self) -> list[list[int]]:
        return [[self.cell(a, b) for b in SUBSTANTIVE] for a in SUBSTANTIVE]


def raw_agreement(c: Confusion) -> float | None:
    if c.n == 0:
        return None
    return sum(c.cell(a, a) for a in SUBSTANTIVE) / c.n


def cohens_kappa(c: Confusion) -> float | None:
    """Kappa on the three labels. NA (None) when n == 0 or either side is constant."""
    n = c.n
    if n == 0:
        return None
    rows, cols = c.row_totals(), c.col_totals()
    if sum(1 for v in rows.values() if v) <= 1 or sum(1 for v in cols.values() if v) <= 1:
        return None
    po = sum(c.cell(a, a) for a in SUBSTANTIVE) / n
    pe = sum(rows[a] * cols[a] for a in SUBSTANTIVE) / (n * n)
    if pe >= 1.0:
        return None
    return (po - pe) / (1.0 - pe)


def tie_excluded_agreement(c: Confusion) -> float | None:
    """Setup S2: pairs where both sides gave a direction; agreement on direction."""
    both = [(a, b) for a in ("treatment", "control") for b in ("treatment", "control")]
    n = sum(c.cell(a, b) for a, b in both)
    if n == 0:
        return None
    return (c.cell("treatment", "treatment") + c.cell("control", "control")) / n


# --------------------------------------------------------------------------- #
# Intervals
# --------------------------------------------------------------------------- #


def _clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Exact binomial interval, used when the observed proportion is 0 or 1."""
    if n == 0:
        return (math.nan, math.nan)
    if k == 0:
        return (0.0, 1.0 - (alpha / 2) ** (1.0 / n))
    if k == n:
        return ((alpha / 2) ** (1.0 / n), 1.0)
    raise ValueError("exact interval is only used at 0 or n")


def _percentile(values: Sequence[float], q: float) -> float:
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
    return s[idx]


# --------------------------------------------------------------------------- #
# Main entry
# --------------------------------------------------------------------------- #


@dataclass
class Agreement:
    method: str
    reference: str
    feature: str  # a feature name or "all"
    n_pairs_method: int  # pairs the method has any row for
    n_pairs_reference: int
    n_pairs_both: int  # pairs present on both sides
    n_compared: int  # comparisons entering the table (method rows with a covered pair)
    coverage_method: float  # fraction of method rows that are not abstentions
    coverage_reference: float  # fraction of reference pairs that are not abstentions
    confusion: list[list[int]]
    raw: float | None
    raw_ci: tuple[float, float] | None
    kappa: float | None
    kappa_ci: tuple[float, float] | None
    tie_excluded: float | None
    n_tie_excluded: int
    seed: int
    replicates: int

    def as_dict(self) -> dict:
        d = self.__dict__.copy()
        d["labels"] = list(SUBSTANTIVE)
        return d


def _build(method_rows: list[Row], ref: dict[PairKey, str]) -> Confusion:
    c = Confusion()
    for r in method_rows:
        k = pair_key(r)
        if k not in ref:
            continue
        a, b = ref[k], r.label
        if a in SUBSTANTIVE and b in SUBSTANTIVE:
            c.add(a, b)
    return c


def agreement(
    method_rows: Iterable[Row],
    reference_rows: Iterable[Row],
    *,
    feature: str = "all",
    seed: int = 20260908,
    replicates: int = 2000,
) -> Agreement:
    """Agreement of ``method_rows`` with ``reference_rows`` on shared pairs.

    ``feature`` filters both sides; "all" uses every row. The bootstrap resamples
    pairs (task clusters), so a pair's three judgments stay together.
    """
    mrows = [r for r in method_rows if feature == "all" or r.feature == feature]
    rrows = [r for r in reference_rows if feature == "all" or r.feature == feature]
    if not mrows:
        raise ValueError(f"no method rows for feature {feature!r}")
    ref = reference_labels(rrows)
    method_name = mrows[0].method
    reference_name = rrows[0].method if rrows else "none"

    m_pairs = {pair_key(r) for r in mrows}
    both = sorted(m_pairs & set(ref))
    c = _build(mrows, ref)

    # coverage
    cov_m = sum(1 for r in mrows if r.label in SUBSTANTIVE) / len(mrows)
    cov_r = (sum(1 for k in ref if ref[k] in SUBSTANTIVE) / len(ref)) if ref else 0.0

    raw = raw_agreement(c)
    kappa = cohens_kappa(c)
    tie_ex = tie_excluded_agreement(c)
    n_tie_ex = sum(c.cell(a, b) for a in ("treatment", "control") for b in ("treatment", "control"))

    raw_ci = kappa_ci = None
    if both and c.n > 0:
        rng = random.Random(seed)
        by_pair: dict[PairKey, list[Row]] = defaultdict(list)
        for r in mrows:
            if pair_key(r) in ref:
                by_pair[pair_key(r)].append(r)
        keys = sorted(by_pair)
        raws: list[float] = []
        kappas: list[float] = []
        for _ in range(replicates):
            sample = [keys[rng.randrange(len(keys))] for _ in keys]
            rows_s = [r for k in sample for r in by_pair[k]]
            cs = _build(rows_s, ref)
            rv, kv = raw_agreement(cs), cohens_kappa(cs)
            if rv is not None:
                raws.append(rv)
            if kv is not None:
                kappas.append(kv)
        hits = sum(c.cell(a, a) for a in SUBSTANTIVE)
        compared_pairs = {
            pair_key(r)
            for r in mrows
            if pair_key(r) in ref and ref[pair_key(r)] in SUBSTANTIVE and r.label in SUBSTANTIVE
        }
        if hits in (0, c.n):
            n_pairs = len(compared_pairs)
            raw_ci = _clopper_pearson(0 if hits == 0 else n_pairs, n_pairs)
        elif raws:
            raw_ci = (_percentile(raws, 0.025), _percentile(raws, 0.975))
        if kappa is not None and kappas:
            kappa_ci = (_percentile(kappas, 0.025), _percentile(kappas, 0.975))

    return Agreement(
        method=method_name,
        reference=reference_name,
        feature=feature,
        n_pairs_method=len(m_pairs),
        n_pairs_reference=len(ref),
        n_pairs_both=len(both),
        n_compared=c.n,
        coverage_method=cov_m,
        coverage_reference=cov_r,
        confusion=c.matrix(),
        raw=raw,
        raw_ci=raw_ci,
        kappa=kappa,
        kappa_ci=kappa_ci,
        tie_excluded=tie_ex,
        n_tie_excluded=n_tie_ex,
        seed=seed,
        replicates=replicates,
    )


# --------------------------------------------------------------------------- #
# Agreement between repeats (Figure 2)
# --------------------------------------------------------------------------- #


@dataclass
class Repeats:
    method: str
    feature: str
    n_pairs: int
    n_comparisons: int
    agreement: float | None
    ci: tuple[float, float] | None
    seed: int
    replicates: int


def repeats(rows: Iterable[Row], *, feature: str = "all", seed: int = 20260908, replicates: int = 2000) -> Repeats:
    """Fraction of (draw i, draw j) pairs within one pair whose labels match.

    Abstentions count as their own label, so two abstentions agree and an
    abstention never agrees with a substantive label. This is the Figure 2
    quantity for both the judge (three judgments of one pair) and the agent
    (verdicts of the execution replicates of one task; pass rows whose
    ``execution_rep`` differs and key on task only via ``group_by_task=True``
    upstream by setting execution_rep to 0 before calling).
    """
    rs = [r for r in rows if feature == "all" or r.feature == feature]
    if not rs:
        raise ValueError(f"no rows for feature {feature!r}")
    by_pair: dict[PairKey, list[str]] = defaultdict(list)
    for r in rs:
        by_pair[pair_key(r)].append(r.label)

    def comparisons(keys: Sequence[PairKey]) -> list[bool]:
        out: list[bool] = []
        for k in keys:
            labels = by_pair[k]
            for i in range(len(labels)):
                for j in range(i + 1, len(labels)):
                    out.append(labels[i] == labels[j])
        return out

    keys = sorted(by_pair)
    comps = comparisons(keys)
    if not comps:
        return Repeats(rs[0].method, feature, len(keys), 0, None, None, seed, replicates)
    point = sum(comps) / len(comps)
    rng = random.Random(seed)
    boots: list[float] = []
    for _ in range(replicates):
        sample = [keys[rng.randrange(len(keys))] for _ in keys]
        cs = comparisons(sample)
        if cs:
            boots.append(sum(cs) / len(cs))
    compared_keys = [k for k in keys if len(by_pair[k]) >= 2]
    hits = sum(comps)
    if hits in (0, len(comps)):
        n_pairs = len(compared_keys)
        ci = _clopper_pearson(0 if hits == 0 else n_pairs, n_pairs)
    else:
        ci = (_percentile(boots, 0.025), _percentile(boots, 0.975))
    return Repeats(rs[0].method, feature, len(keys), len(comps), point, ci, seed, replicates)
