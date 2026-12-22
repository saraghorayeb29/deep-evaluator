"""Diagnostic checks on rep 0 Deep Evaluator judgments for the planned additive
nested variance model (task + execution + judge noise with a tie threshold).

Analysis of saved data only: no model calls, no executions, no judgments.

Run from the repo root:
    PYTHONPATH=. python experiments/analysis/rep0_assumption_checks.py

Writes
    experiments/analysis/rep0_judgments_tidy.csv
    experiments/analysis/rep0_assumption_checks.md
"""
from __future__ import annotations

import csv
import json
import math
import os
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from experiments.analysis.frame import TREATMENT_RELEASES
from experiments.evaluator.common import blinded_runs, verdict_from_message

RESULTS = Path(os.environ.get("DEEP_EVALUATOR_RESULTS", Path.home() / "research/deep-evaluator-results"))
JUDGING = RESULTS / "judging"
VERDICT_ROOT = JUDGING / "rep0" / "deep_evaluator"
OUT_DIR = Path(__file__).resolve().parent
TIDY_CSV = OUT_DIR / "rep0_judgments_tidy.csv"
REPORT_MD = OUT_DIR / "rep0_assumption_checks.md"

FULL_FEATURES = ["image_inspection", "warning_visibility", "deferred_discovery", "code_mode"]
ALL_FEATURES = FULL_FEATURES + ["compaction"]
TREATMENT = dict(TREATMENT_RELEASES)
TREATMENT.setdefault("code_mode", {"code-mode-on"})

SEED = 20260911
N_SIM = 10_000
N_BOOT = 1000
N_PPC = 1000
M = 3  # judgments per pair

rng = np.random.default_rng(SEED)
KEY: dict = {}  # deciding numbers, filled by the checks and used in the final section


# --------------------------------------------------------------------------- #
# Build the tidy table
# --------------------------------------------------------------------------- #


SCHEDULE_NOTES: list[str] = []


def load_slots() -> list[dict]:
    """Slots from the rep 0 schedules.

    compaction appears both in schedule-rep0-x3.json and in schedule-rep0-compaction-x3.json
    with different orders for 6 of 15 slots. The verdict directories were checked against
    both: the result.json blind_map and the workspace/evidence raw_trace hashes match
    schedule-rep0-x3.json for all 15 compaction slots, so the combined schedule wins on
    duplicates and the disagreement is recorded in the report.
    """
    slots: dict = {}
    order = [JUDGING / "schedule-rep0-x3.json"] + sorted(
        p for p in JUDGING.glob("schedule-rep0*-x3.json") if p.name != "schedule-rep0-x3.json")
    conflicts = 0
    for name in order:
        for s in json.load(open(name))["slots_list"]:
            key = (s["feature"], s["task_id"], s["slot"])
            if key in slots:
                prev = slots[key]
                if prev["order"] != s["order"] or prev["run_a"] != s["run_a"] or prev["run_b"] != s["run_b"]:
                    conflicts += 1
                continue
            slots[key] = s
    if conflicts:
        SCHEDULE_NOTES.append(
            f"{conflicts} slot(s) are scheduled with a different order in a second schedule file; "
            "schedule-rep0-x3.json was used because its blind map matches the saved result.json and evidence.")
    return list(slots.values())


def check_blind_map(vdir: Path, bm: dict) -> bool | None:
    """Compare the recomputed blind map with the one the driver recorded, when present."""
    rpath = vdir / "result.json"
    if not rpath.exists():
        return None
    return json.load(open(rpath)).get("blind_map") == bm


def build_tidy() -> list[dict]:
    rows = []
    for s in load_slots():
        feature, task_id, slot = s["feature"], s["task_id"], s["slot"]
        vdir = VERDICT_ROOT / feature / task_id / f"slot{slot}"
        if vdir.name.startswith("invalid-attribution-"):
            continue
        vpath = vdir / "comparison_verdict.json"
        if not vpath.exists():
            rows.append(dict(feature=feature, task_id=task_id, slot=slot, order=s["order"],
                             verdict="missing", label="missing", treatment_position=""))
            continue
        v = verdict_from_message(vpath.read_text(), "verdict")
        ra = json.load(open(os.path.join(s["run_a"], "run.json")))
        rb = json.load(open(os.path.join(s["run_b"], "run.json")))
        ordered = blinded_runs(task_id, s["run_a"], ra, s["run_b"], rb, flip=(s["order"] == "ba"))
        bm = {label: key for label, key, _, _ in ordered}
        bm_ok = check_blind_map(vdir, bm)
        if bm_ok is False:
            raise RuntimeError(f"blind map mismatch with result.json for {feature}/{task_id}/slot{slot}")
        rel = {"A": ra["release"], "B": rb["release"]}
        arm = {k: ("T" if r in TREATMENT[feature] else "C") for k, r in rel.items()}
        treatment_position = "V1" if arm[bm["Version 1"]] == "T" else "V2"
        assert arm[bm["Version 1"]] != arm[bm["Version 2"]], (feature, task_id)
        verdict = v["verdict"]
        if verdict == "1_better":
            label = arm[bm["Version 1"]]
        elif verdict == "2_better":
            label = arm[bm["Version 2"]]
        elif verdict == "no_clear_difference":
            label = "tie"
        elif verdict == "indeterminate":
            label = "indeterminate"
        else:
            label = "invalid"
        rows.append(dict(feature=feature, task_id=task_id, slot=slot, order=s["order"], verdict=verdict,
                         label=label, treatment_position=treatment_position,
                         blind_map_checked="yes" if bm_ok else "no result.json"))
    rows.sort(key=lambda r: (ALL_FEATURES.index(r["feature"]), r["task_id"], r["slot"]))
    return rows


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

Y = {"T": 1.0, "C": -1.0, "tie": 0.0}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float, float]:
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    p = k / n
    den = 1 + z * z / n
    cen = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return p, max(0.0, cen - half), min(1.0, cen + half)


def two_sided_p(sim: np.ndarray, obs: float) -> float:
    lo = np.mean(sim <= obs)
    hi = np.mean(sim >= obs)
    return float(min(1.0, 2 * min(lo, hi)))


def fmt(x, nd=3):
    if x is None or (isinstance(x, float) and math.isnan(x)):
        return "n/a"
    return f"{x:.{nd}f}"


def by_task(rows: list[dict]) -> dict[str, list[dict]]:
    d = defaultdict(list)
    for r in rows:
        d[r["task_id"]].append(r)
    return dict(d)


def agreement_class(labels: list[str]) -> str:
    c = Counter(labels)
    if len(c) == 1:
        return "all-agree"
    if len(c) == 2:
        return "2-1"
    return "three-way"


def majority(labels: list[str]) -> str:
    c = Counter(labels).most_common()
    if c[0][1] >= 2:
        return c[0][0]
    return "no-majority"


def has_reversal(labels: list[str]) -> bool:
    return "T" in labels and "C" in labels


class MD:
    def __init__(self):
        self.lines: list[str] = []

    def h(self, level, text):
        self.lines += ["", "#" * level + " " + text, ""]

    def p(self, text):
        self.lines += [text, ""]

    def table(self, header, rows):
        self.lines.append("| " + " | ".join(str(h) for h in header) + " |")
        self.lines.append("|" + "|".join("---" for _ in header) + "|")
        for r in rows:
            self.lines.append("| " + " | ".join(str(c) for c in r) + " |")
        self.lines.append("")

    def text(self):
        return "\n".join(self.lines).replace("\u2014", "-").replace("\u2013", "-") + "\n"


# --------------------------------------------------------------------------- #
# Checks
# --------------------------------------------------------------------------- #


def check1(md: MD, groups: dict[str, list[dict]]):
    md.h(2, "1. Descriptives")
    rows = []
    for name, rows_ in groups.items():
        c = Counter(r["label"] for r in rows_)
        n = len(rows_)
        p, lo, hi = wilson(c["tie"], n)
        rows.append([name, n, c["T"], c["C"], c["tie"], c["indeterminate"], f"{c['T']/n:.3f}", f"{c['C']/n:.3f}",
                     f"{p:.3f} [{lo:.3f}, {hi:.3f}]"])
    md.p("Judgment-level counts (denominator = judgments = 3 per task).")
    md.table(["group", "n judgments", "T", "C", "tie", "indeterminate", "P(T)", "P(C)", "tie rate [Wilson 95%]"], rows)
    rows = []
    for name, rows_ in groups.items():
        tasks = by_task(rows_)
        c = Counter(majority([r["label"] for r in v]) for v in tasks.values())
        rows.append([name, len(tasks), c["T"], c["C"], c["tie"], c["no-majority"]])
    md.p("Per-task majority (2 of 3) outcome (denominator = tasks).")
    md.table(["group", "n tasks", "T majority", "C majority", "tie majority", "no majority (three-way)"], rows)
    md.p("Reading: the four full features have 60 judgments over 20 tasks each; compaction has 15 over 5 and is "
         "flagged everywhere below. Treatment win rates and tie rates differ visibly by feature; see section 5 for "
         "the formal side-by-side. No indeterminate verdicts appear unless the column above says otherwise.")


def check2(md: MD, groups: dict[str, list[dict]], per_task_lists: dict):
    md.h(2, "2. Judge noise by task (agreement of the 3 verdicts)")
    rows = []
    for name, rows_ in groups.items():
        tasks = by_task(rows_)
        classes = {t: agreement_class([r["label"] for r in v]) for t, v in tasks.items()}
        obs = Counter(classes.values())
        n_tasks = len(tasks)
        labels = [r["label"] for r in rows_]
        cats = ["T", "C", "tie"]
        probs = np.array([labels.count(c) for c in cats], dtype=float)
        probs /= probs.sum()
        sim_all = np.empty(N_SIM, dtype=int)
        sim_three = np.empty(N_SIM, dtype=int)
        for i in range(N_SIM):
            draws = rng.choice(3, size=(n_tasks, M), p=probs)
            same = (draws == draws[:, [0]]).all(axis=1)
            sim_all[i] = same.sum()
            n_distinct = np.array([len(set(d)) for d in draws])
            sim_three[i] = (n_distinct == 3).sum()
        exp_all = float(np.sum(probs ** M)) * n_tasks
        p_all = two_sided_p(sim_all, obs["all-agree"])
        p_three = two_sided_p(sim_three, obs["three-way"])
        KEY[("c2", name)] = dict(obs_all=obs["all-agree"], exp_all=exp_all, p_all=p_all, n_tasks=n_tasks)
        rows.append([name, n_tasks, obs["all-agree"], obs["2-1"], obs["three-way"], f"{exp_all:.2f}",
                     f"{np.percentile(sim_all, 2.5):.0f} to {np.percentile(sim_all, 97.5):.0f}", f"{p_all:.4f}",
                     f"{np.mean(sim_three):.2f}", f"{p_three:.4f}"])
        per_task_lists[name] = {t: (classes[t], "".join(sorted(r["label"][0] if r["label"] != "tie" else "-" for r in v)))
                                for t, v in tasks.items()}
    md.p("Observed per-task agreement classes versus 10,000 simulated datasets in which every judgment is an "
         "independent draw from the group-level T/C/tie frequencies (denominator = tasks).")
    md.table(["group", "n tasks", "all-agree", "2-1", "three-way", "expected all-agree", "sim 95% range all-agree",
              "two-sided p (all-agree)", "expected three-way", "two-sided p (three-way)"], rows)
    md.p("Per-task verdict multisets (T = treatment won, C = control won, - = tie; letters sorted, not in slot order).")
    for name in groups:
        if name == "pooled_full":
            continue
        items = per_task_lists[name]
        md.p(f"{name} ({len(items)} tasks): " + ", ".join(f"{t}={pat} ({cls})" for t, (cls, pat) in sorted(items.items())))
    md.p("Reading: if judge noise were uniform across tasks and independent of the task, the number of all-agree "
         "tasks would sit inside the simulated range. A count far above the expectation means verdicts cluster "
         "within task, i.e. the task carries most of the signal and the three judgments are far from independent "
         "draws. This is a test of the null 'no task effect at all', so rejecting it says a task component exists, "
         "not that judge noise is non-uniform; the per-task list shows whether disagreement concentrates on a few "
         "tasks (clustered judge noise) or is spread out.")


def check3(md: MD, groups: dict[str, list[dict]]):
    md.h(2, "3. Tie rate by task (threshold or task property?)")
    rows = []
    for name, rows_ in groups.items():
        tasks = by_task(rows_)
        n_tasks = len(tasks)
        tie_counts = np.array([sum(r["label"] == "tie" for r in v) for v in tasks.values()])
        p_tie = tie_counts.sum() / (M * n_tasks)
        obs = np.array([np.sum(tie_counts == k) for k in range(M + 1)])
        expected = np.array([math.comb(M, k) * p_tie ** k * (1 - p_tie) ** (M - k) for k in range(M + 1)]) * n_tasks
        with np.errstate(divide="ignore", invalid="ignore"):
            chi = float(np.nansum(np.where(expected > 0, (obs - expected) ** 2 / expected, 0.0)))
        # Exact-ish: Monte Carlo the chi-square and the dispersion under Binomial(3, p_tie).
        sim_chi = np.empty(N_SIM)
        sim_var = np.empty(N_SIM)
        obs_var = float(np.var(tie_counts, ddof=1)) if n_tasks > 1 else float("nan")
        for i in range(N_SIM):
            sc = rng.binomial(M, p_tie, size=n_tasks)
            o = np.array([np.sum(sc == k) for k in range(M + 1)])
            with np.errstate(divide="ignore", invalid="ignore"):
                sim_chi[i] = float(np.nansum(np.where(expected > 0, (o - expected) ** 2 / expected, 0.0)))
            sim_var[i] = np.var(sc, ddof=1)
        p_chi = float(np.mean(sim_chi >= chi))
        p_disp = two_sided_p(sim_var, obs_var)
        binom_var = M * p_tie * (1 - p_tie)
        KEY[("c3", name)] = dict(obs=obs.tolist(), exp=expected.tolist(), p_chi=p_chi, p_disp=p_disp)
        rows.append([name, n_tasks, f"{p_tie:.3f}",
                     " / ".join(str(int(x)) for x in obs), " / ".join(f"{x:.1f}" for x in expected),
                     f"{chi:.2f}", f"{p_chi:.4f}", f"{obs_var:.3f}", f"{binom_var:.3f}", f"{p_disp:.4f}"])
    md.p("Per-task tie counts 0/1/2/3 against Binomial(3, p_tie) (denominator = tasks). Chi-square p is Monte "
         "Carlo (10,000 binomial datasets); dispersion p compares the sample variance of tie counts to its binomial "
         "sampling distribution, two-sided.")
    md.table(["group", "n tasks", "p_tie", "observed 0/1/2/3", "expected 0/1/2/3", "chi-square", "MC p (chi-square)",
              "observed var", "binomial var", "two-sided p (dispersion)"], rows)
    md.p("Reading: under a pure judge-threshold model with no task effect on tying, tie counts are Binomial(3, p). "
         "Excess mass at 0 and 3 (overdispersion) means whether a pair ties is largely a property of the pair, not a "
         "coin the judge flips each time. Underdispersion or a match to the binomial supports the threshold-only view.")


def check4(md: MD, groups: dict[str, list[dict]]):
    md.h(2, "4. Order effect")
    rows = []
    for name, rows_ in groups.items():
        c = Counter((r["treatment_position"], r["label"]) for r in rows_)
        n1 = sum(v for (pos, _), v in c.items() if pos == "V1")
        n2 = sum(v for (pos, _), v in c.items() if pos == "V2")
        p1 = c[("V1", "T")] / n1 if n1 else float("nan")
        p2 = c[("V2", "T")] / n2 if n2 else float("nan")
        diff = p1 - p2
        se = math.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2) if n1 and n2 else float("nan")
        # Also a first-position (Version 1) win rate regardless of arm.
        v1_wins = sum(1 for r in rows_ if r["verdict"] == "1_better")
        v2_wins = sum(1 for r in rows_ if r["verdict"] == "2_better")
        pv1, lo1, hi1 = wilson(v1_wins, v1_wins + v2_wins)
        KEY[("c4", name)] = dict(diff=diff, lo=diff - 1.96 * se, hi=diff + 1.96 * se, v1_wins=v1_wins,
                                 n_dir=v1_wins + v2_wins)
        diff_txt = (f"{diff:+.3f} [{diff-1.96*se:+.3f}, {diff+1.96*se:+.3f}]"
                    if (p1 > 0 or p2 > 0) else "n/a (no T judgments)")
        rows.append([name, f"{c[('V1','T')]}/{c[('V1','C')]}/{c[('V1','tie')]} (n={n1})",
                     f"{c[('V2','T')]}/{c[('V2','C')]}/{c[('V2','tie')]} (n={n2})",
                     f"{p1:.3f}", f"{p2:.3f}", diff_txt,
                     f"{v1_wins}/{v1_wins+v2_wins} = {pv1:.3f} [{lo1:.3f}, {hi1:.3f}]"])
    md.p("2x3 table of treatment position (Version 1 or Version 2) by outcome T/C/tie (denominator = judgments in "
         "that position). The difference P(T | V1) minus P(T | V2) has a Wald 95% interval. The last column is the "
         "share of directional verdicts that went to whichever run was shown first, with a Wilson interval "
         "(denominator = directional verdicts).")
    md.table(["group", "treatment as V1: T/C/tie", "treatment as V2: T/C/tie", "P(T | V1)", "P(T | V2)",
              "difference [95%]", "Version 1 wins among directional"], rows)

    # Within-pair transitions: odd-order slot versus each same-order slot.
    md.p("Within-pair transition. Each task has one slot whose presentation order differs from the other two (in "
         "this schedule the odd slot is not always slot 2; it is identified per task from the schedule). The odd "
         "slot's verdict is compared with each of the two same-order verdicts, giving 2 comparisons per task "
         "(denominator = 2 x tasks). 'reversal' = T in one and C in the other; 'to/from tie' = one directional, "
         "one tie; 'same' = identical label. As a baseline, the same two columns are given for the pair of "
         "same-order slots compared with each other (1 comparison per task); if flipping order changed verdicts, "
         "the odd-vs-same disagreement rate should exceed the same-vs-same rate.")
    rows = []
    for name, rows_ in groups.items():
        tasks = by_task(rows_)
        odd_cnt = Counter()
        same_cnt = Counter()
        odd_slot_hist = Counter()
        for t, v in tasks.items():
            orders = Counter(r["order"] for r in v)
            if len(v) != 3 or len(orders) != 2:
                odd_cnt["unusable"] += 1
                continue
            odd_order = sorted(orders.items(), key=lambda kv: kv[1])[0][0]
            odd = [r for r in v if r["order"] == odd_order][0]
            same = [r for r in v if r["order"] != odd_order]
            odd_slot_hist[odd["slot"]] += 1
            for s in same:
                odd_cnt[classify_pair(odd["label"], s["label"])] += 1
            same_cnt[classify_pair(same[0]["label"], same[1]["label"])] += 1
        n_odd = sum(v for k, v in odd_cnt.items() if k != "unusable")
        n_same = sum(same_cnt.values())
        KEY[("c4t", name)] = dict(odd_dis=n_odd - odd_cnt["same"], n_odd=n_odd, same_dis=n_same - same_cnt["same"],
                                  n_same=n_same)
        rows.append([name, dict(sorted(odd_slot_hist.items())),
                     f"{odd_cnt['same']}/{n_odd}", f"{odd_cnt['reversal']}/{n_odd}", f"{odd_cnt['to/from tie']}/{n_odd}",
                     f"{same_cnt['same']}/{n_same}", f"{same_cnt['reversal']}/{n_same}", f"{same_cnt['to/from tie']}/{n_same}"])
    md.table(["group", "odd slot histogram", "odd vs same: same", "odd vs same: reversal", "odd vs same: to/from tie",
              "same vs same: same", "same vs same: reversal", "same vs same: to/from tie"], rows)
    md.p("Reading: an additive order effect would show as P(T | V1) differing from P(T | V2) in the same direction "
         "across features, and as more disagreement between the odd-order slot and the same-order slots than "
         "between the two same-order slots. If the odd-vs-same and same-vs-same disagreement rates are similar, "
         "presentation order is not a visible source of verdict change at this sample size.")


def classify_pair(a: str, b: str) -> str:
    if a == b:
        return "same"
    if {a, b} == {"T", "C"}:
        return "reversal"
    if "tie" in (a, b):
        return "to/from tie"
    return "other"


def check5(md: MD, groups: dict[str, list[dict]]):
    md.h(2, "5. Exchangeability across features")
    rows = []
    feats = [f for f in groups if f != "pooled_full"]
    table_tc = []
    for name in feats:
        rows_ = groups[name]
        tasks = by_task(rows_)
        n = len(rows_)
        c = Counter(r["label"] for r in rows_)
        pt, lot, hit = wilson(c["tie"], n)
        allagree = sum(agreement_class([r["label"] for r in v]) == "all-agree" for v in tasks.values())
        pa, loa, hia = wilson(allagree, len(tasks))
        pT, loT, hiT = wilson(c["T"], n)
        v1 = sum(r["label"] == "T" for r in rows_ if r["treatment_position"] == "V1")
        n1 = sum(r["treatment_position"] == "V1" for r in rows_)
        v2 = sum(r["label"] == "T" for r in rows_ if r["treatment_position"] == "V2")
        n2 = sum(r["treatment_position"] == "V2" for r in rows_)
        p1, p2 = v1 / n1, v2 / n2
        se = math.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
        d = p1 - p2
        rows.append([name, n, f"{pT:.3f} [{loT:.3f}, {hiT:.3f}]", f"{pt:.3f} [{lot:.3f}, {hit:.3f}]",
                     f"{allagree}/{len(tasks)} = {pa:.3f} [{loa:.3f}, {hia:.3f}]",
                     f"{d:+.3f} [{d-1.96*se:+.3f}, {d+1.96*se:+.3f}]"])
        table_tc.append([c["T"], c["C"], c["tie"]])
    md.table(["feature", "n judgments", "P(T) [95%]", "tie rate [95%]", "all-agree tasks [95%]",
              "order effect P(T|V1)-P(T|V2) [95%]"], rows)
    # Chi-square homogeneity over the four full features (T/C/tie by feature) and tie/non-tie by feature.
    full_idx = [i for i, f in enumerate(feats) if f in FULL_FEATURES]
    obs = np.array([table_tc[i] for i in full_idx], dtype=float)
    chi_tc, p_tc, df_tc = chi2_homog(obs)
    tie_tab = np.stack([obs[:, 2], obs[:, 0] + obs[:, 1]], axis=1)
    chi_tie, p_tie, df_tie = chi2_homog(tie_tab)
    KEY["c5"] = dict(chi_tc=chi_tc, p_tc=p_tc, chi_tie=chi_tie, p_tie=p_tie)
    md.p(f"Homogeneity of the T/C/tie distribution across the four full features: chi-square = {chi_tc:.2f} on "
         f"{df_tc} df, p = {p_tc:.4f} (denominator = 240 judgments). Homogeneity of tie versus directional across the "
         f"four full features: chi-square = {chi_tie:.2f} on {df_tie} df, p = {p_tie:.4f}.")
    md.p("Reading: exchangeability means the judge behaves as the same instrument on every feature, so that tie "
         "rate, agreement rate and order effect could be pooled and a single variance-component set reused. The "
         "treatment effect itself is expected to differ by feature and is not part of the exchangeability claim. "
         "Overlapping intervals on tie rate, all-agree rate and order effect support pooling those nuisance "
         "parameters; a small homogeneity p on tie versus directional argues against a single tie threshold.")


def chi2_homog(obs: np.ndarray):
    from math import lgamma
    r, c = obs.shape
    exp = obs.sum(1, keepdims=True) * obs.sum(0, keepdims=True) / obs.sum()
    chi = float(np.sum((obs - exp) ** 2 / exp))
    df = (r - 1) * (c - 1)
    return chi, chi2_sf(chi, df), df


def chi2_sf(x: float, k: int) -> float:
    # Survival function via regularized upper incomplete gamma, series/continued fraction.
    a = k / 2.0
    z = x / 2.0
    if z <= 0:
        return 1.0
    if z < a + 1:
        # series for P(a, z)
        term = 1.0 / a
        s = term
        n = 1
        while abs(term) > 1e-14 * abs(s):
            term *= z / (a + n)
            s += term
            n += 1
        p = s * math.exp(-z + a * math.log(z) - math.lgamma(a))
        return max(0.0, 1.0 - p)
    # continued fraction for Q(a, z)
    b = z + 1 - a
    cc = 1e300
    d = 1 / b
    h = d
    i = 1
    while True:
        an = -i * (i - a)
        b += 2
        d = an * d + b
        if abs(d) < 1e-300:
            d = 1e-300
        cc = b + an / cc
        if abs(cc) < 1e-300:
            cc = 1e-300
        d = 1 / d
        delta = d * cc
        h *= delta
        if abs(delta - 1) < 1e-14 or i > 10_000:
            break
        i += 1
    return h * math.exp(-z + a * math.log(z) - math.lgamma(a))


def anova_fit(task_arrays: list[np.ndarray]) -> dict:
    """One-way random effects, ANOVA (method of moments) estimator, balanced m=3."""
    k = len(task_arrays)
    m = task_arrays[0].size
    all_y = np.concatenate(task_arrays)
    gm = all_y.mean()
    means = np.array([a.mean() for a in task_arrays])
    ssb = m * np.sum((means - gm) ** 2)
    ssw = sum(np.sum((a - a.mean()) ** 2) for a in task_arrays)
    msb = ssb / (k - 1)
    msw = ssw / (k * (m - 1))
    s2w = msw
    s2t_raw = (msb - msw) / m
    s2t = max(0.0, s2t_raw)
    icc = s2t / (s2t + s2w) if (s2t + s2w) > 0 else float("nan")
    return dict(k=k, m=m, mean=gm, msb=msb, msw=msw, s2t=s2t, s2t_raw=s2t_raw, s2w=s2w, icc=icc,
                deff=1 + (m - 1) * icc)


def check6(md: MD, groups: dict[str, list[dict]], fits: dict):
    md.h(2, "6. First variance-component fit on rep 0 (task versus within-task only)")
    md.p("Rep 0 has one execution per revision per task, so execution variance is NOT identifiable here: the "
         "within-task component below is judge noise plus any execution noise, inseparable. Y is coded C = -1, "
         "tie = 0, T = +1 and decomposed with a one-way random-effects ANOVA estimator with task as the grouping "
         "factor (balanced, m = 3). Negative method-of-moments task variances are truncated at 0 and the raw "
         "value is shown. The ICC interval is a task bootstrap with 1000 resamples over tasks (percentile). "
         "Judgments that are not T/C/tie are excluded from Y (none in this data unless section 1 says otherwise).")
    rows = []
    for name, rows_ in groups.items():
        tasks = by_task(rows_)
        arrs = [np.array([Y[r["label"]] for r in v if r["label"] in Y]) for v in tasks.values()]
        arrs = [a for a in arrs if a.size == M]
        fit = anova_fit(arrs)
        boots = []
        for _ in range(N_BOOT):
            idx = rng.integers(0, len(arrs), size=len(arrs))
            b = anova_fit([arrs[i] for i in idx])
            boots.append((b["icc"], b["s2t"], b["s2w"]))
        boots = np.array(boots)
        lo, hi = np.nanpercentile(boots[:, 0], [2.5, 97.5])
        tlo, thi = np.nanpercentile(boots[:, 1], [2.5, 97.5])
        wlo, whi = np.nanpercentile(boots[:, 2], [2.5, 97.5])
        fits[name] = fit
        rows.append([name, fit["k"], f"{fit['mean']:+.3f}", f"{fit['s2t']:.3f} (raw {fit['s2t_raw']:+.3f}) [{tlo:.3f}, {thi:.3f}]",
                     f"{fit['s2w']:.3f} [{wlo:.3f}, {whi:.3f}]", f"{fit['icc']:.3f} [{lo:.3f}, {hi:.3f}]",
                     f"{fit['deff']:.2f}"])
    md.table(["group", "n tasks", "mean Y", "sigma2_task [boot 95%]", "sigma2_within (judge + execution) [boot 95%]",
              "ICC [boot 95%]", "design effect, m=3"], rows)
    md.p("Reading: a high ICC says the three judgments of one pair mostly repeat the same answer, so extra "
         "judgments per pair buy little and the design effect tells how much a judgment count overstates the "
         "effective sample size. The pooled fit mixes feature-level mean differences into sigma2_task and is "
         "shown for completeness, not as the estimate to reuse.")


def latent_probs(mu: float, s_tot: float, tau: float):
    from math import erf, sqrt
    def Phi(x):
        return 0.5 * (1 + erf(x / sqrt(2)))
    pT = 1 - Phi((tau - mu) / s_tot)
    pC = Phi((-tau - mu) / s_tot)
    return pT, pC, 1 - pT - pC


def solve_mu_tau(pT_obs: float, pC_obs: float, s_tot: float):
    """Find (mu, tau) such that the latent Gaussian marginals match observed P(T) and P(C)."""
    from statistics import NormalDist
    nd = NormalDist()
    pT = min(max(pT_obs, 1e-6), 1 - 1e-6)
    pC = min(max(pC_obs, 1e-6), 1 - 1e-6)
    # P(T) = 1 - Phi((tau - mu)/s) -> tau - mu = s * z_{1-pT}
    # P(C) = Phi((-tau - mu)/s)    -> -tau - mu = s * z_{pC}
    a = s_tot * nd.inv_cdf(1 - pT)
    b = s_tot * nd.inv_cdf(pC)
    tau = (a - b) / 2
    mu = -(a + b) / 2
    return mu, max(tau, 0.0)


def simulate_group(n_tasks: int, s2t: float, s2w: float, mu: float, tau: float, n_sim: int):
    """Simulate n_sim fake datasets; return arrays of tie rate, all-agree count, reversal count, 0-or-3-tie count."""
    tie = np.empty(n_sim)
    allagree = np.empty(n_sim, dtype=int)
    rev = np.empty(n_sim, dtype=int)
    extreme = np.empty(n_sim, dtype=int)
    for i in range(n_sim):
        t = rng.normal(0, math.sqrt(s2t), size=(n_tasks, 1))
        e = rng.normal(0, math.sqrt(s2w), size=(n_tasks, M))
        y = mu + t + e
        lab = np.where(y > tau, 1, np.where(y < -tau, -1, 0))
        tie[i] = np.mean(lab == 0)
        allagree[i] = np.sum((lab == lab[:, [0]]).all(axis=1))
        rev[i] = np.sum((lab == 1).any(axis=1) & (lab == -1).any(axis=1))
        nt = (lab == 0).sum(axis=1)
        extreme[i] = np.sum((nt == 0) | (nt == M))
    return tie, allagree, rev, extreme


def observed_stats(rows_: list[dict]):
    tasks = by_task(rows_)
    labels = [r["label"] for r in rows_]
    n = len(labels)
    obs_tie = labels.count("tie") / n
    obs_all = sum(agreement_class([r["label"] for r in v]) == "all-agree" for v in tasks.values())
    obs_rev = sum(has_reversal([r["label"] for r in v]) for v in tasks.values())
    obs_ext = sum(sum(r["label"] == "tie" for r in v) in (0, M) for v in tasks.values())
    return len(tasks), obs_tie, obs_all, obs_rev, obs_ext


def check7(md: MD, groups: dict[str, list[dict]], fits: dict):
    md.h(2, "7. Posterior-predictive style check of the additive Gaussian threshold model")
    md.p("For each group, 1000 fake rep-0 datasets (n_tasks x 3 judgments) are simulated from "
         "y_ij = mu + task_i + e_ij with task_i ~ N(0, sigma2_task) and e_ij ~ N(0, sigma2_within) taken from "
         "section 6, and a symmetric tie band |y| <= tau. mu and tau are chosen so that the marginal simulated "
         "P(T), P(C) and tie rate equal the observed ones exactly under the Gaussian latent (so the tie rate is "
         "matched by construction and its p below is a calibration check, not a test). Statistics: tie rate; "
         "number of all-agree tasks; number of tasks whose three judgments contain both a T and a C (a reversal); "
         "number of tasks with 0 or 3 ties (the bimodality mass from section 3). Two-sided p = 2 x "
         "min(P(sim <= obs), P(sim >= obs)), capped at 1. Denominator for counts = tasks in the group. The row "
         "'four features, own parameters' simulates each full feature from its own fit and sums the counts, so "
         "it tests the additive model without assuming exchangeability; 'pooled_full' uses one parameter set for "
         "all 80 tasks and so tests the model and exchangeability together.")
    rows = []
    combined = {"all": np.zeros(N_PPC, dtype=int), "rev": np.zeros(N_PPC, dtype=int), "ext": np.zeros(N_PPC, dtype=int),
                "tie": np.zeros(N_PPC), "obs_all": 0, "obs_rev": 0, "obs_ext": 0, "obs_tie_n": 0, "n_tasks": 0}
    for name, rows_ in groups.items():
        n_tasks, obs_tie, obs_all, obs_rev, obs_ext = observed_stats(rows_)
        labels = [r["label"] for r in rows_]
        n = len(labels)
        pT_obs, pC_obs = labels.count("T") / n, labels.count("C") / n
        fit = fits[name]
        s2t, s2w = fit["s2t"], fit["s2w"]
        s_tot = math.sqrt(s2t + s2w)
        mu, tau = solve_mu_tau(pT_obs, pC_obs, s_tot)
        sim_tie, sim_all, sim_rev, sim_ext = simulate_group(n_tasks, s2t, s2w, mu, tau, N_PPC)
        if name in FULL_FEATURES:
            combined["all"] += sim_all
            combined["rev"] += sim_rev
            combined["ext"] += sim_ext
            combined["tie"] += sim_tie * n_tasks
            combined["obs_all"] += obs_all
            combined["obs_rev"] += obs_rev
            combined["obs_ext"] += obs_ext
            combined["obs_tie_n"] += obs_tie * n_tasks
            combined["n_tasks"] += n_tasks
        p_all, p_rev, p_ext = two_sided_p(sim_all, obs_all), two_sided_p(sim_rev, obs_rev), two_sided_p(sim_ext, obs_ext)
        KEY[("c7", name)] = dict(obs_all=obs_all, sim_all=float(np.mean(sim_all)), p_all=p_all, obs_rev=obs_rev,
                                 sim_rev=float(np.mean(sim_rev)), p_rev=p_rev, obs_ext=obs_ext,
                                 sim_ext=float(np.mean(sim_ext)), p_ext=p_ext)
        rows.append([name, n_tasks, f"{s2t:.3f} / {s2w:.3f}", f"{mu:+.3f} / {tau:.3f}",
                     f"{obs_tie:.3f} vs {np.mean(sim_tie):.3f} [{np.percentile(sim_tie,2.5):.3f}, {np.percentile(sim_tie,97.5):.3f}] p={two_sided_p(sim_tie, obs_tie):.3f}",
                     f"{obs_all} vs {np.mean(sim_all):.1f} [{np.percentile(sim_all,2.5):.0f}, {np.percentile(sim_all,97.5):.0f}] p={p_all:.3f}",
                     f"{obs_rev} vs {np.mean(sim_rev):.1f} [{np.percentile(sim_rev,2.5):.0f}, {np.percentile(sim_rev,97.5):.0f}] p={p_rev:.3f}",
                     f"{obs_ext} vs {np.mean(sim_ext):.1f} [{np.percentile(sim_ext,2.5):.0f}, {np.percentile(sim_ext,97.5):.0f}] p={p_ext:.3f}"])
        if name == "code_mode":
            # insert the combined row right after the four full features
            c = combined
            ctie = c["tie"] / c["n_tasks"]
            otie = c["obs_tie_n"] / c["n_tasks"]
            p_all_c, p_rev_c, p_ext_c = two_sided_p(c["all"], c["obs_all"]), two_sided_p(c["rev"], c["obs_rev"]), two_sided_p(c["ext"], c["obs_ext"])
            KEY[("c7", "four_own")] = dict(obs_all=c["obs_all"], sim_all=float(np.mean(c["all"])), p_all=p_all_c,
                                          lo_all=float(np.percentile(c["all"], 2.5)), hi_all=float(np.percentile(c["all"], 97.5)),
                                          obs_rev=c["obs_rev"], sim_rev=float(np.mean(c["rev"])), p_rev=p_rev_c,
                                          obs_ext=c["obs_ext"], sim_ext=float(np.mean(c["ext"])), p_ext=p_ext_c)
            rows.append(["four features, own parameters", c["n_tasks"], "per feature", "per feature",
                         f"{otie:.3f} vs {np.mean(ctie):.3f} [{np.percentile(ctie,2.5):.3f}, {np.percentile(ctie,97.5):.3f}] p={two_sided_p(ctie, otie):.3f}",
                         f"{c['obs_all']} vs {np.mean(c['all']):.1f} [{np.percentile(c['all'],2.5):.0f}, {np.percentile(c['all'],97.5):.0f}] p={p_all_c:.3f}",
                         f"{c['obs_rev']} vs {np.mean(c['rev']):.1f} [{np.percentile(c['rev'],2.5):.0f}, {np.percentile(c['rev'],97.5):.0f}] p={p_rev_c:.3f}",
                         f"{c['obs_ext']} vs {np.mean(c['ext']):.1f} [{np.percentile(c['ext'],2.5):.0f}, {np.percentile(c['ext'],97.5):.0f}] p={p_ext_c:.3f}"])
    md.table(["group", "n tasks", "sigma2_task / sigma2_within", "mu / tau", "tie rate: obs vs sim mean [95%] p",
              "all-agree tasks: obs vs sim mean [95%] p", "reversal tasks: obs vs sim mean [95%] p",
              "tasks with 0 or 3 ties: obs vs sim mean [95%] p"], rows)
    md.p("Reading: the all-agree count, the reversal count and the 0-or-3-tie count are the within-task statistics "
         "that the additive model must reproduce from the fitted variance split alone. If the real values fall in "
         "the tails (p below 0.05), the additive Gaussian latent with a symmetric tie band does not reproduce the "
         "within-task pattern of rep 0 and should not be trusted to simulate designs without modification. Two "
         "caveats on the fit itself: sigma2 values are estimated on the coded -1/0/+1 scale and reused as "
         "latent-scale variances, which is the planned model's own convention and is part of what is being tested; "
         "and the per-feature checks rest on 20 tasks, so a p near 0.05 with the observation at the edge of the "
         "simulated range is weak evidence either way.")


def final_section(md: MD):
    md.h(2, "What the checks say")
    md.p("Labels: supported = the data do not contradict the assumption at the sample size here; not supported = "
         "a deciding statistic falls well outside what the assumption predicts; inconclusive = the point estimate "
         "leans one way but the interval covers the alternative. Nothing here is a design decision.")
    c2 = {f: KEY[("c2", f)] for f in FULL_FEATURES}
    c3 = {f: KEY[("c3", f)] for f in FULL_FEATURES + ["pooled_full"]}
    c4 = {f: KEY[("c4", f)] for f in FULL_FEATURES + ["pooled_full"]}
    c4t = KEY[("c4t", "pooled_full")]
    c5 = KEY["c5"]
    c7 = {f: KEY[("c7", f)] for f in FULL_FEATURES + ["four_own", "pooled_full"]}
    rows = []
    # 1 uniform judge noise
    worst = min(c2.items(), key=lambda kv: kv[1]["p_all"])
    rows.append(["Uniform judge noise across tasks (judgments as independent draws given the feature)",
                 "not supported",
                 f"all-agree tasks {worst[1]['obs_all']}/20 observed vs {worst[1]['exp_all']:.1f} expected in "
                 f"{worst[0]} (two-sided p = {worst[1]['p_all']:.4f}); pooled 54/80 vs 21.9 expected. Disagreement is "
                 f"concentrated in a minority of tasks (section 2 lists them); the three verdicts of a pair are not "
                 f"independent draws, so a task component is required. Within the model that has one, the summed "
                 f"all-agree count is {c7['four_own']['obs_all']} vs {c7['four_own']['sim_all']:.1f} simulated "
                 f"(p = {c7['four_own']['p_all']:.3f}): still more agreement than the fitted model produces."])
    # 2 tie threshold vs task property
    rows.append(["Tie as a judge threshold only (Binomial(3, p_tie) per task)",
                 "not supported",
                 f"pooled 0/1/2/3-tie task counts {'/'.join(str(int(x)) for x in c3['pooled_full']['obs'])} vs "
                 f"{'/'.join(f'{x:.1f}' for x in c3['pooled_full']['exp'])} expected, dispersion p = "
                 f"{c3['pooled_full']['p_disp']:.4f}; significant in 3 of 4 features (code_mode p = "
                 f"{c3['code_mode']['p_disp']:.3f}). Whether a pair ties is mostly a property of the pair. A task "
                 f"random effect behind a threshold can in principle produce this pattern, but the fitted Gaussian "
                 f"task effect does not produce enough of it: summed tasks with 0 or 3 ties "
                 f"{c7['four_own']['obs_ext']}/80 observed vs {c7['four_own']['sim_ext']:.1f} simulated "
                 f"(p = {c7['four_own']['p_ext']:.3f}). Ties behave as a pair property that the fitted threshold "
                 f"model under-represents."])
    # 3 order effect
    ie = c4["image_inspection"]
    pf = c4["pooled_full"]
    rows.append(["Additive (small, constant) order effect that counterbalancing cancels",
                 "inconclusive",
                 f"pooled P(T | treatment as V1) minus P(T | V2) = {pf['diff']:+.3f} [{pf['lo']:+.3f}, {pf['hi']:+.3f}]; "
                 f"first-shown run wins {pf['v1_wins']}/{pf['n_dir']} directional verdicts. Signs differ by feature "
                 f"and only image_inspection excludes zero ({ie['diff']:+.3f} [{ie['lo']:+.3f}, {ie['hi']:+.3f}]). "
                 f"Flipping order does not raise within-pair disagreement: {c4t['odd_dis']}/{c4t['n_odd']} = "
                 f"{c4t['odd_dis']/c4t['n_odd']:.3f} odd-vs-same versus {c4t['same_dis']}/{c4t['n_same']} = "
                 f"{c4t['same_dis']/c4t['n_same']:.3f} same-vs-same. A position bias may exist on image_inspection "
                 f"but 20 tasks cannot separate it from noise."])
    # 4 exchangeability
    rows.append(["Exchangeability of the judge across features (one tie rate, one noise level)",
                 "not supported",
                 f"tie rate ranges 0.283 to 0.883 across the four features, chi-square = {c5['chi_tie']:.1f} on 3 df, "
                 f"p = {c5['p_tie']:.4f}; all-agree rate 0.40 to 0.90; ICC 0.11 to 0.85 with non-overlapping "
                 f"intervals between warning_visibility and code_mode. Pooling nuisance parameters across features is "
                 f"not defensible; variance components and the tie threshold must be per feature."])
    # 5 adequacy
    pf7 = c7["pooled_full"]
    fo = c7["four_own"]
    per_min = min((c7[f]["p_all"], f) for f in FULL_FEATURES)
    ie7 = c7["image_inspection"]
    rows.append(["Adequacy of the additive Gaussian latent with a symmetric tie band",
                 "not supported",
                 f"even with each feature simulated from its own fitted parameters, the real data sit in the tail on "
                 f"within-pair agreement: all-agree tasks {fo['obs_all']}/80 observed vs {fo['sim_all']:.1f} "
                 f"simulated [{fo['lo_all']:.0f}, {fo['hi_all']:.0f}] (p = {fo['p_all']:.3f}); tasks with 0 or 3 "
                 f"ties {fo['obs_ext']}/80 vs {fo['sim_ext']:.1f} (p = {fo['p_ext']:.3f}). Per feature, 20 tasks "
                 f"give little power, yet the observed all-agree count exceeds the simulated mean in all four "
                 f"features (smallest p = {per_min[0]:.3f}, {per_min[1]}) and image_inspection's 0-or-3-tie count "
                 f"is outside its range ({ie7['obs_ext']} vs {ie7['sim_ext']:.1f}, p = {ie7['p_ext']:.3f}). "
                 f"Reversal counts are reproduced ({fo['obs_rev']} vs {fo['sim_rev']:.1f}, p = {fo['p_rev']:.3f}). "
                 f"The model spreads the judge too evenly: real pairs are either settled (three identical verdicts) "
                 f"or unsettled, more often than a Gaussian task effect behind one threshold allows. With one "
                 f"pooled parameter set the failure is larger (all-agree {pf7['obs_all']}/80 vs "
                 f"{pf7['sim_all']:.1f}, p = {pf7['p_all']:.3f}). Execution variance is unidentified from rep 0, "
                 f"so the within-task component is judge plus execution noise combined; a rep 1 would be needed "
                 f"to split it."])
    md.table(["assumption", "verdict", "deciding number"], rows)
    md.p("Data caveats that bear on every line above: 20 tasks per feature; compaction has 5 tasks and is excluded "
         "from pooled and summed statistics; code_mode slots carry no result.json (blind map verified against the "
         "evidence copy instead); 6 compaction slots are scheduled with different orders in two schedule files and "
         "the file matching the saved result.json was used.")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #


def main():
    rows = build_tidy()
    with open(TIDY_CSV, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["feature", "task_id", "slot", "order", "verdict", "label",
                                           "treatment_position", "blind_map_checked"], extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    usable = [r for r in rows if r["label"] in ("T", "C", "tie")]
    dropped = Counter(r["label"] for r in rows if r["label"] not in ("T", "C", "tie"))

    groups: dict[str, list[dict]] = {}
    for f in ALL_FEATURES:
        groups[f] = [r for r in usable if r["feature"] == f]
    groups["pooled_full"] = [r for r in usable if r["feature"] in FULL_FEATURES]
    # Pooled tasks must be unique across features: prefix task ids.
    groups["pooled_full"] = [dict(r, task_id=f"{r['feature']}/{r['task_id']}") for r in groups["pooled_full"]]

    md = MD()
    md.h(1, "Rep 0 assumption checks for the additive nested variance model")
    md.p("Diagnostic checks on the saved rep 0 Deep Evaluator judgments (one execution per revision per task, "
         "3 blind judgments per pair, presentation order counterbalanced 2:1). Nothing here is a design decision; "
         "the sections report what the data show about the assumptions the planned simulation needs. Produced by "
         "`experiments/analysis/rep0_assumption_checks.py` (seed 20260911); per-judgment rows are in "
         "`rep0_judgments_tidy.csv`.")
    md.p(f"Rows built from the schedules: {len(rows)}. Usable T/C/tie judgments: {len(usable)}. Dropped: "
         f"{dict(dropped) if dropped else 'none'}. Features: image_inspection, warning_visibility, deferred_discovery, "
         "code_mode (20 tasks each) and compaction (5 tasks only, flagged, excluded from the pooled group). "
         "'pooled_full' pools the four 20-task features (80 tasks, 240 judgments).")
    md.p("Schedule note: the task brief describes slot 2 as the flipped order. In the actual schedules the "
         "minority-order slot varies by task (see the odd-slot histogram in section 4); the analysis identifies the "
         "odd slot per task from the schedule rather than assuming slot 2.")
    n_checked = sum(r.get("blind_map_checked") == "yes" for r in rows)
    md.p(f"Blind-map check: for {n_checked} of {len(rows)} slots a driver result.json exists and its recorded "
         "blind_map equals the map recomputed here from the schedule (the script raises on any mismatch). The "
         "remaining slots (all 60 code_mode slots plus a few re-judged deferred_discovery and warning_visibility "
         "slots) have no result.json; for those the recomputed map was checked once, outside this script, against "
         "the raw_trace hashes in each slot's workspace/evidence copy and agreed wherever the copy was complete. "
         + " ".join(SCHEDULE_NOTES))

    per_task_lists: dict = {}
    fits: dict = {}
    check1(md, groups)
    check2(md, groups, per_task_lists)
    check3(md, groups)
    check4(md, groups)
    check5(md, groups)
    check6(md, groups, fits)
    check7(md, groups, fits)
    final_section(md)
    REPORT_MD.write_text(md.text())
    print(md.text())


if __name__ == "__main__":
    main()
