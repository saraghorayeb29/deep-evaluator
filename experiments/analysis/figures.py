"""Figures and tables from the verdict frame. Layout fixed 2026-09-08 (EXPERIMENTS.md).

- Figure 1: agreement with a reference. One panel per feature plus "all";
  one row per method; orange = raw pairwise agreement with interval, blue =
  kappa, grey bar between; dashed line = human-vs-human agreement (ceiling).
  A second column of panels against the native reference when requested.
- Figure 2: agreement between repeats. Two bars on all pairs (judge, agent).
- Table 2: attribution.
- Appendix: one 3x3 confusion table per method per feature.
- Study figures: one figure per study under ``studies/``, written by ``--studies``.

Every plotted number is computed here from ``frame.Row`` objects through
``agreement.py`` and written next to the figure as JSON, so a reader can
recompute any dot from the table it came from. Nothing in this module reads
result files directly and nothing calls a model.

Method display order and names are fixed in ``DISPLAY`` so every figure
lists rows the same way. Methods absent from the frame are simply skipped, so
the same code runs today (Deep Evaluator, native) and when comparators and
ablations arrive.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
from typing import Iterable, Sequence

from experiments.analysis import agreement as ag
from experiments.analysis.frame import Row

FEATURES = ("warning_visibility", "image_inspection", "deferred_discovery", "compaction")
FEATURE_TITLES = {
    "warning_visibility": "Warning visibility",
    "image_inspection": "Image inspection",
    "deferred_discovery": "Deferred discovery",
    "compaction": "Compaction",
    "all": "All pairs",
}

#: Frame method name -> display name. Dict order is the row order in every figure and table.
DISPLAY: dict[str, str] = {
    "deep_evaluator_majority": "Deep Evaluator",
    "deep_evaluator": "A2 single judgment",
    "deep_evaluator_first_run": "A2 first-run judgment",
    "a1_majority": "A1 LLM judge, not agent",
    "a3_majority": "A3 diff only, no Git access",
    "panel_majority": "Panel, three families",
    "mtbench_pair": "MT-Bench pairwise",
    "aaj": "Agent-as-a-Judge",
    "native": "Native scorer",
    # judgment-level names used by Table 2 (attribution is per judgment, not per majority)
    "a1": "A1 LLM judge, not agent",
    "a3": "A3 diff only, no Git access",
    "panel": "Panel, three families",
}
#: Rows of Figure 1, in order.
FIGURE1_METHODS = ("deep_evaluator_majority", "a1_majority", "deep_evaluator", "deep_evaluator_first_run", "a3_majority", "panel_majority", "mtbench_pair", "aaj", "native")
#: Rows of Table 2, in order: judgment-level methods, the full method first.
TABLE2_METHODS = ("deep_evaluator", "a3", "deep_evaluator_first_run", "a1", "panel", "mtbench_pair", "aaj", "native")

HUMAN_METHODS = ("human_r1", "human_r2")
HUMAN_REFERENCE = "human"

ORANGE, BLUE, GREY = "#e07b39", "#3b6ea8", "#b0b0b0"


# --------------------------------------------------------------------------- #
# Reference construction
# --------------------------------------------------------------------------- #


def human_reference_rows(rows: Iterable[Row]) -> list[Row]:
    """Two reviewers -> one reference row per pair.

    Placeholder for the frozen human-reference rule: both reviewers on the same
    substantive label, else ``abstain`` / ``no_consensus``. That is the panel's
    majority rule with two voters and threshold two, so it is the same reducer.
    """
    human = [r for r in rows if r.method in HUMAN_METHODS]
    return ag.majority_rows(human, threshold=2, method=HUMAN_REFERENCE) if human else []


def human_vs_human(rows: Iterable[Row], feature: str) -> ag.Agreement | None:
    r1 = [r for r in rows if r.method == "human_r1"]
    r2 = [r for r in rows if r.method == "human_r2"]
    if not r1 or not r2:
        return None
    try:
        return ag.agreement(r1, r2, feature=feature)
    except ValueError:
        return None


def method_rows(rows: list[Row]) -> dict[str, list[Row]]:
    """Frame rows grouped by method, with majority reductions added.

    Any method that has more than one judgment per pair gets a ``<method>_majority``
    entry; the raw per-judgment rows stay under the original name (that is the
    A2 single-judgment arm for ``deep_evaluator``).
    """
    by: dict[str, list[Row]] = defaultdict(list)
    for r in rows:
        by[r.method].append(r)
    out: dict[str, list[Row]] = dict(by)
    for name, rs in by.items():
        if name in HUMAN_METHODS or name == HUMAN_REFERENCE:
            continue
        per_pair = Counter(ag.pair_key(r) for r in rs)
        if max(per_pair.values()) > 1:
            out[f"{name}_majority"] = ag.majority_rows(rs)
    return out


# --------------------------------------------------------------------------- #
# Figure 1
# --------------------------------------------------------------------------- #


def figure1_data(rows: list[Row], *, reference: str = "human", features: Sequence[str] = FEATURES, replicates: int = 2000) -> dict:
    """All numbers behind Figure 1, as a JSON-serialisable dict."""
    groups = method_rows(rows)
    if reference == "human":
        ref_rows = human_reference_rows(rows)
    elif reference == "native":
        ref_rows = groups.get("native", [])
    else:
        raise ValueError(reference)
    panels = []
    for feat in list(features) + ["all"]:
        panel = {"feature": feat, "title": FEATURE_TITLES.get(feat, feat), "rows": [], "ceiling": None}
        if reference == "human":
            hh = human_vs_human(rows, feat)
            if hh and hh.raw is not None:
                panel["ceiling"] = {"raw": hh.raw, "raw_ci": hh.raw_ci, "kappa": hh.kappa, "n": hh.n_compared}
        for key in FIGURE1_METHODS:
            display = DISPLAY[key]
            if key not in groups or not ref_rows:
                continue
            if reference == "native" and key == "native":
                continue
            try:
                a = ag.agreement(groups[key], ref_rows, feature=feat, replicates=replicates)
            except ValueError:
                continue
            panel["rows"].append({"method": key, "display": display, **a.as_dict()})
        panels.append(panel)
    return {"reference": reference, "panels": panels}


def plot_figure1(data: dict, out_png: Path, *, title: str | None = None) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = [p for p in data["panels"] if p["rows"]]
    if not panels:
        raise ValueError("Figure 1 has no panels with data")
    displays: list[str] = []
    for p in panels:
        for r in p["rows"]:
            if r["display"] not in displays:
                displays.append(r["display"])
    ypos = {d: len(displays) - 1 - i for i, d in enumerate(displays)}
    fig, axes = plt.subplots(1, len(panels), figsize=(2.9 * len(panels), 0.45 * len(displays) + 1.6), sharey=True, squeeze=False)
    for ax, p in zip(axes[0], panels):
        for r in p["rows"]:
            y = ypos[r["display"]]
            raw, kappa = r["raw"], r["kappa"]
            if raw is None:
                ax.text(0.02, y, f"NA (n={r['n_compared']})", va="center", fontsize=7, color="0.4")
                continue
            if kappa is not None:
                ax.plot([kappa, raw], [y, y], color=GREY, lw=2.5, zorder=1)
                ax.plot(kappa, y, "o", color=BLUE, ms=5, zorder=3)
            if r["raw_ci"]:
                lo, hi = r["raw_ci"]
                ax.errorbar(raw, y, xerr=[[raw - lo], [hi - raw]], fmt="o", color=ORANGE, ms=5, capsize=2, zorder=4)
            else:
                ax.plot(raw, y, "o", color=ORANGE, ms=5, zorder=4)
        if p["ceiling"]:
            ax.axvline(p["ceiling"]["raw"], color="k", ls="--", lw=1)
        ax.set_yticks(list(ypos.values()))
        ax.set_yticklabels(list(ypos.keys()), fontsize=8)
        ax.set_xlim(-0.05, 1.02)
        ax.set_title(p["title"], fontsize=9)
        ax.set_xlabel(f"agreement with {data['reference']} reference", fontsize=8)
        ax.grid(axis="x", alpha=0.3)
    axes[0][0].plot([], [], "o", color=ORANGE, label="raw pairwise agreement, 95% task-bootstrap CI")
    axes[0][0].plot([], [], "o", color=BLUE, label="Cohen's kappa")
    if data["reference"] == "human":
        axes[0][0].plot([], [], "k--", label="human vs human")
    fig.legend(loc="lower center", ncol=3, fontsize=8, frameon=False, bbox_to_anchor=(0.5, -0.02))
    if title:
        fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close(fig)
    out_png.with_suffix(".json").write_text(json.dumps(data, indent=1, default=str))
    return out_png


# --------------------------------------------------------------------------- #
# Figure 2
# --------------------------------------------------------------------------- #


def figure2_data(rows: list[Row], *, judge_method: str = "deep_evaluator", judge_rep: int = 0, replicates: int = 2000) -> dict:
    """Judge bar from repeated judgments on ``judge_rep``; agent bar from full-method verdicts per execution replicate.

    Judge side: the three judgments of each pair on the replicate that carries
    the human reference (rep 0). Agent side: the majority verdict of each
    (task, execution_rep) is one draw; draws of the same task across reps are
    compared. Empty when only one rep is judged.
    """
    judge_all = [r for r in rows if r.method == judge_method]
    judge = [r for r in judge_all if r.execution_rep == judge_rep]
    out: dict = {"judge": None, "agent": None, "per_feature": {}}
    if judge:
        j = ag.repeats(judge, replicates=replicates)
        out["judge"] = asdict(j)
        out["per_feature"]["judge"] = {f: asdict(ag.repeats(judge, feature=f, replicates=replicates)) for f in FEATURES if any(r.feature == f for r in judge)}
    maj = ag.majority_rows(judge_all) if judge_all else []
    reps_per_task = Counter((r.feature, r.task_id) for r in maj)
    if maj and max(reps_per_task.values()) > 1:
        collapsed = [Row(**{**asdict(r), "execution_rep": 0, "judgment_index": r.execution_rep}) for r in maj]
        a = ag.repeats(collapsed, replicates=replicates)
        out["agent"] = asdict(a)
        out["per_feature"]["agent"] = {f: asdict(ag.repeats(collapsed, feature=f, replicates=replicates)) for f in FEATURES if any(r.feature == f for r in collapsed)}
    return out


def plot_figure2(data: dict, out_png: Path, *, title: str | None = None) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5.6, 2.6))
    labels = ["judge: two judgments\nof the same pair agree", "agent: two executions\nof the same task agree"]
    ax.set_ylim(-0.7, 1.5)
    for y, key, color in ((1, "judge", BLUE), (0, "agent", ORANGE)):
        d = data.get(key)
        if not d or d["agreement"] is None:
            ax.text(0.02, y, "not yet available", va="center", fontsize=8, color=color)
            continue
        v = d["agreement"]
        ax.barh(y, v, color=color, height=0.5)
        if d["ci"]:
            lo, hi = d["ci"]
            ax.errorbar(v, y, xerr=[[v - lo], [hi - v]], fmt="none", ecolor="k", capsize=4)
        unit = "pairs" if key == "judge" else "tasks"
        ax.text(0.02, y - 0.36, f"{v:.2f} [{d['ci'][0]:.2f}, {d['ci'][1]:.2f}]  {d['n_pairs']} {unit}, {d['n_comparisons']} comparisons", va="center", fontsize=7, color="0.25")
    ax.set_yticks([1, 0])
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlim(0, 1)
    ax.set_xlabel("agreement between repeats, all pairs, 95% task-bootstrap CI", fontsize=8)
    ax.grid(axis="x", alpha=0.3)
    if title:
        ax.set_title(title, fontsize=9)
    fig.tight_layout()
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close(fig)
    out_png.with_suffix(".json").write_text(json.dumps(data, indent=1, default=str))
    return out_png


# --------------------------------------------------------------------------- #
# Table 2 (attribution) and appendix confusion tables
# --------------------------------------------------------------------------- #


def table2_data(rows: list[Row]) -> list[dict]:
    """Attribution table rows, one per method at the judgment level.

    Attribution exists per directional judgment, so the unit here is the raw
    judgment row, not the majority row; the Deep Evaluator entry therefore reads
    the ``deep_evaluator`` rows and is displayed under the full-method name.
    Comparators without an attribution stage read 'none'.
    """
    groups = method_rows(rows)
    out = []
    for key in TABLE2_METHODS:
        display = "Deep Evaluator" if key == "deep_evaluator" else DISPLAY[key]
        if key not in groups:
            continue
        rs = groups[key]
        directional = [r for r in rs if r.label in ("treatment", "control")]
        with_attr = [r for r in directional if r.attribution_label]
        if not with_attr:
            out.append({"method": key, "display": display, "produces_attribution": "no", "n_directional": len(directional)})
            continue
        labels = Counter(r.attribution_label for r in with_attr)
        not_explained = sum(v for k, v in labels.items() if k in ("no_supported_connection", "insufficient_evidence"))
        # within-pair agreement of attribution labels
        by_pair: dict[tuple, list[str]] = defaultdict(list)
        for r in with_attr:
            by_pair[ag.pair_key(r)].append(r.attribution_label)
        comps = [a == b for ls in by_pair.values() for i, a in enumerate(ls) for b in ls[i + 1 :]]
        out.append(
            {
                "method": key,
                "display": display,
                "produces_attribution": "yes",
                "n_directional": len(directional),
                "n_with_attribution": len(with_attr),
                "not_explained": not_explained,
                "labels": dict(labels),
                "within_pair_label_agreement": (sum(comps) / len(comps)) if comps else None,
                "causal_strength": dict(Counter(r.causal_strength for r in with_attr)),
                "human_rating": None,
                "controlled_suite": None,
            }
        )
    return out


def render_table2_markdown(table: list[dict]) -> str:
    head = "| Method | Attribution | Directional N | Not explained X/N | Within-pair label agreement | Human rating | Controlled suite |\n|---|---|---|---|---|---|---|\n"
    lines = []
    for r in table:
        if r["produces_attribution"] == "no":
            lines.append(f"| {r['display']} | none | {r['n_directional']} | none | none | none | none |")
        else:
            wp = r["within_pair_label_agreement"]
            lines.append(
                f"| {r['display']} | yes | {r['n_directional']} | {r['not_explained']} / {r['n_with_attribution']} | "
                f"{'NA' if wp is None else f'{wp:.2f}'} | {r['human_rating'] or 'pending rubric'} | {r['controlled_suite'] or 'pending suite'} |"
            )
    return head + "\n".join(lines) + "\n"


def appendix_confusion(rows: list[Row], *, reference: str = "human", replicates: int = 500) -> list[dict]:
    groups = method_rows(rows)
    ref_rows = human_reference_rows(rows) if reference == "human" else groups.get("native", [])
    out = []
    for key in FIGURE1_METHODS:
        display = DISPLAY[key]
        if key not in groups or (reference == "native" and key == "native"):
            continue
        for feat in FEATURES:
            try:
                a = ag.agreement(groups[key], ref_rows, feature=feat, replicates=replicates)
            except ValueError:
                continue
            out.append({"method": key, "display": display, "feature": feat, **a.as_dict()})
    return out


def render_confusion_markdown(entries: list[dict]) -> str:
    parts = []
    for e in entries:
        m = e["confusion"]
        raw = "NA" if e["raw"] is None else f"{e['raw']:.2f}"
        kap = "NA" if e["kappa"] is None else f"{e['kappa']:.2f}"
        parts.append(
            f"**{e['display']} vs {e['reference']}, {FEATURE_TITLES[e['feature']]}** (n={e['n_compared']}, raw {raw}, kappa {kap}, "
            f"coverage method {e['coverage_method']:.2f}, reference {e['coverage_reference']:.2f})\n\n"
            "| reference \\ method | treatment | control | tie |\n|---|---|---|---|\n"
            + "\n".join(f"| {lab} | {m[i][0]} | {m[i][1]} | {m[i][2]} |" for i, lab in enumerate(ag.SUBSTANTIVE))
            + "\n"
        )
    return "\n".join(parts)


# --------------------------------------------------------------------------- #
# Figures for the three studies on public data (studies/)
# --------------------------------------------------------------------------- #

#: Palette of the study figures. Figure 1 and Figure 2 keep the paper palette above.
INK, STUDY_BLUE, GREEN, STUDY_GREY, GRID = "#1f2933", "#2f6fde", "#2e9e6b", "#9aa5b1", "#e4e7eb"
STUDY_WIDTH = 7.2
STUDY_FIGURES = ("attribution_cases.png", "judge_against_humans.png", "failure_taxonomy.png")
HIGHLIGHTED_SYSTEMS = {"ChatDev": STUDY_BLUE, "MetaGPT": ORANGE}  # the pair that the README reads out


def study_pyplot():
    """matplotlib.pyplot with the style of the study figures."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left",
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white", "figure.constrained_layout.use": True,
        "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": INK, "xtick.color": INK, "ytick.color": INK,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "axes.grid.axis": "y", "axes.axisbelow": True,
        "grid.color": GRID, "grid.linewidth": 0.8, "legend.frameon": False, "lines.linewidth": 1.6, "lines.markersize": 4.5,
    })
    return plt


def save_study_figure(figure, out_dir: Path, name: str) -> Path:
    """Write one PNG at 200 dpi without the software tag, so the same data gives the same file."""
    out_dir.mkdir(parents=True, exist_ok=True)
    figure.savefig(out_dir / name, dpi=200, metadata={"Software": None})
    figure.clear()
    return out_dir / name


def label_heights(values: list[float], gap: float) -> list[float]:
    """Heights for the labels at the line ends: the values, pushed apart until neighbours are at least `gap` apart."""
    order = sorted(range(len(values)), key=lambda index: values[index])
    heights = list(values)
    for below, above in zip(order, order[1:]):
        heights[above] = max(heights[above], heights[below] + gap)
    return heights


def plot_attribution_cases(keys: dict[str, dict], out_dir: Path) -> Path:
    """Tasks passed by base and candidate in each case, with the expected verdict and the known cause under each case."""
    plt = study_pyplot()
    figure, axes = plt.subplots(figsize=(STUDY_WIDTH, 4.2))
    tasks = next(iter(keys.values()))["tasks"]
    for position, key in enumerate(keys.values()):
        if key["better"] == "tie":
            axes.axvspan(position - 0.46, position + 0.46, color=GRID, linewidth=0)
            axes.text(position, tasks + 1.0, "negative control", ha="center", va="center", fontsize=8)
        for offset, colour, passed in ((-0.2, STUDY_BLUE, key["passed_base"]), (0.2, ORANGE, key["passed_candidate"])):
            axes.bar(position + offset, passed, 0.36, color=colour)
            axes.annotate(str(passed), (position + offset, passed), xytext=(0, 3), textcoords="offset points", ha="center")
    handles = [plt.Rectangle((0, 0), 1, 1, color=colour) for colour in (STUDY_BLUE, ORANGE)]
    labels = [f"{name}\nexpected verdict:\n{key['better']}\ncause: {(key['causal_edit'] or 'none').replace('_', ' ')}".replace("cause: truncate", "cause: truncate\n").replace("cause: retry", "cause: retry\n")
              for name, key in keys.items()]
    axes.set_xticks(range(len(keys)), labels, fontsize=8)
    axes.tick_params(axis="x", length=0)
    axes.set_ylim(0, tasks + 1.6)
    axes.set_yticks(range(tasks + 1))
    axes.set_ylabel(f"Tasks passed (of {tasks})")
    axes.set_title("Attribution answer key: tasks passed, expected verdict and known cause per case")
    axes.legend(handles, ["Base version", "Candidate version"], loc="upper left", bbox_to_anchor=(0, 1.0), ncols=1)
    return save_study_figure(figure, out_dir, STUDY_FIGURES[0])


def plot_judge_against_humans(rows: dict[str, dict], paper_llm_judge: dict[str, float], out_dir: Path) -> Path:
    """Per judged system: agreement of the agent judge, of the paper's LLM judge and of a judge that gives every requirement the more common human label."""
    plt = study_pyplot()
    figure, axes = plt.subplots(figsize=(STUDY_WIDTH, 4.2))
    series = (("Agent judge (recomputed)", STUDY_BLUE, [row["alignment"] for row in rows.values()]),
              ("LLM judge (value from the paper)", ORANGE, [paper_llm_judge[system] for system in rows]),
              ("Baseline: always the more common human label", STUDY_GREY, [row["baseline"] for row in rows.values()]))
    for index, (label, colour, values) in enumerate(series):
        positions = [position + 0.27 * (index - 1) for position in range(len(rows))]
        axes.bar(positions, values, 0.25, color=colour, label=label)
        for position, value in zip(positions, values):
            axes.annotate(f"{value:.1f}", (position, value), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8)
    for position, row in enumerate(rows.values()):
        axes.annotate(f"kappa {row['kappa']:.2f}", (position - 0.27, row["alignment"]), xytext=(0, 14), textcoords="offset points", ha="center", fontsize=8, color=STUDY_BLUE)
    axes.set_xticks(range(len(rows)), [f"{system}\nhumans say satisfied: {row['human_satisfied']:.1f}%" for system, row in rows.items()])
    axes.tick_params(axis="x", length=0)
    axes.set_ylim(0, 132)
    axes.set_yticks(range(0, 101, 20))
    axes.set_ylabel("Agreement with the human labels (%)")
    axes.set_title("Agreement with the human labels needs the majority-class baseline beside it")
    axes.legend(loc="upper left", ncols=1)
    return save_study_figure(figure, out_dir, STUDY_FIGURES[1])


def plot_failure_taxonomy(definitions: list[str], shares: list[float], rates: dict[str, dict], swaps: list[dict], out_dir: Path) -> Path:
    """Left: share of all traces that fail under each definition. Right: the failure rate of each system under each definition."""
    plt = study_pyplot()
    figure, (left, right) = plt.subplots(1, 2, figsize=(STUDY_WIDTH, 4.8), width_ratios=[1, 2.1])
    figure.get_layout_engine().set(h_pad=0.1)
    short = [definition.replace("a specification failure", "specification").replace("an inter-agent failure", "inter-agent")
             .replace("a verification failure", "verification").replace("failure mode", "failure\nmode").replace(" (", "\n(") for definition in definitions]
    left.bar(range(len(shares)), shares, 0.7, color=[STUDY_BLUE] + [STUDY_GREY] * (len(shares) - 1))
    for position, share in enumerate(shares):
        left.annotate(f"{share:.1f}", (position, share), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8)
    left.set_xticks(range(len(shares)), short, fontsize=8, rotation=90)
    left.set_ylim(0, 100)
    left.set_ylabel("Traces that fail (%)")
    left.set_title("All traces", fontweight="normal")
    last = [row["rates"][-1] for row in rates.values()]
    for (system, row), height in zip(rates.items(), label_heights(last, 4.2)):
        colour = HIGHLIGHTED_SYSTEMS.get(system, STUDY_GREY)
        right.plot(range(len(definitions)), row["rates"], "o-", color=colour, zorder=3 if system in HIGHLIGHTED_SYSTEMS else 2)
        right.annotate(f"{system} ({row['traces']})", (len(definitions) - 0.85, height), va="center", fontsize=8, color=colour if system in HIGHLIGHTED_SYSTEMS else INK)
    swapped = {row["definition"]: f"{row['swapped']} of {row['pairs']}\npairs swap" for row in swaps}
    right.set_xticks(range(len(definitions)), [label + ("\n" + swapped[definition] if definition in swapped else "") for label, definition in zip(short, definitions)], fontsize=7.5)
    right.set_xlim(-0.3, len(definitions) + 0.75)
    right.set_ylim(0, max(100, max(label_heights(last, 4.2)) + 4))
    right.set_yticks(range(0, 101, 20))
    right.set_title("Per system (traces); swaps are against 'any failure mode'", fontweight="normal")
    figure.suptitle("Failure rate under four definitions of failure, on the same traces", x=0.01, ha="left", fontsize=10, fontweight="bold")
    return save_study_figure(figure, out_dir, STUDY_FIGURES[2])


def render_studies(out_dir: Path, judge_source: Path = Path("data/agent-as-a-judge"), mast_dir: Path = Path("data/mast")) -> list[Path]:
    """Recompute the three studies with their own code and write one figure each; the two public sources are fetched and checked against their pins."""
    from studies import attribution_cases, failure_taxonomy, judge_against_humans

    keys = {name: attribution_cases.truth(edits, cause, tests) for name, (edits, cause, tests) in attribution_cases.CASES.items()}
    judge_against_humans.fetch(judge_source)
    judged = {system: judge_against_humans.summarise(*judge_against_humans.load(judge_source, system)[:2]) for system in judge_against_humans.SYSTEMS}
    labels, codes, systems = failure_taxonomy.annotated_traces(json.loads(failure_taxonomy.fetch(mast_dir, "full").read_text()))
    rates = failure_taxonomy.system_rates(labels, codes, systems)
    shares = (100 * failure_taxonomy.flags(labels, codes).mean(axis=0)).tolist()
    return [plot_attribution_cases(keys, Path(out_dir)), plot_judge_against_humans(judged, judge_against_humans.PAPER_LLM_JUDGE, Path(out_dir)),
            plot_failure_taxonomy(failure_taxonomy.DEFINITIONS, shares, rates, failure_taxonomy.order_changes(rates), Path(out_dir))]


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #


def render_all(rows: list[Row], out_dir: Path, *, replicates: int = 2000, title_prefix: str = "") -> dict[str, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}
    have_human = any(r.method in HUMAN_METHODS for r in rows)
    if have_human:
        written["figure1_human"] = plot_figure1(figure1_data(rows, reference="human", replicates=replicates), out_dir / "figure1_human.png", title=f"{title_prefix}Figure 1: agreement with the human reference")
    if any(r.method == "native" for r in rows):
        written["figure1_native"] = plot_figure1(figure1_data(rows, reference="native", replicates=replicates), out_dir / "figure1_native.png", title=f"{title_prefix}Figure 1 (native column): agreement with the native reference")
    written["figure2"] = plot_figure2(figure2_data(rows, replicates=replicates), out_dir / "figure2_repeats.png", title=f"{title_prefix}Figure 2: agreement between repeats")
    t2 = table2_data(rows)
    (out_dir / "table2_attribution.md").write_text(render_table2_markdown(t2))
    (out_dir / "table2_attribution.json").write_text(json.dumps(t2, indent=1))
    written["table2"] = out_dir / "table2_attribution.md"
    if have_human:
        ce = appendix_confusion(rows, reference="human", replicates=min(replicates, 500))
        (out_dir / "appendix_confusion_human.md").write_text(render_confusion_markdown(ce))
        (out_dir / "appendix_confusion_human.json").write_text(json.dumps(ce, indent=1, default=str))
        written["appendix_human"] = out_dir / "appendix_confusion_human.md"
    if any(r.method == "native" for r in rows):
        ce = appendix_confusion(rows, reference="native", replicates=min(replicates, 500))
        (out_dir / "appendix_confusion_native.md").write_text(render_confusion_markdown(ce))
        (out_dir / "appendix_confusion_native.json").write_text(json.dumps(ce, indent=1, default=str))
        written["appendix_native"] = out_dir / "appendix_confusion_native.md"
    return written


def main(argv: list[str] | None = None) -> int:
    import argparse

    from experiments.analysis.frame import read_csv

    p = argparse.ArgumentParser(description="Render Figure 1, Figure 2, Table 2 and appendix tables from a frame CSV, or the three study figures with --studies.")
    p.add_argument("--frame", type=Path)
    p.add_argument("--studies", action="store_true", help="write the figures of the three studies on public data instead; needs no frame")
    p.add_argument("--data", type=Path, default=Path("data"), help="directory of the downloaded public data, for --studies")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--replicates", type=int, default=2000)
    p.add_argument("--title-prefix", default="")
    a = p.parse_args(argv)
    if a.studies:
        for path in render_studies(a.out, a.data / "agent-as-a-judge", a.data / "mast"):
            print(path)
        return 0
    if a.frame is None:
        p.error("--frame is required without --studies")
    written = render_all(read_csv(a.frame), a.out, replicates=a.replicates, title_prefix=a.title_prefix)
    for k, v in written.items():
        print(f"{k}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
