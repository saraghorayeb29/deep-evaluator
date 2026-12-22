"""One figure for replicate 0: every method, every feature, verdicts and agreement side by side.

    python -m experiments.analysis.overview --frame <frame.csv> --out <overview.png>

Left block: per method and feature, the share of pairs labelled treatment, control, tie,
abstain (stacked bars; majority of three for methods with repeated judgments).
Right block: raw agreement with the native reference (orange, task-bootstrap CI) and Cohen's
kappa (blue), same rows. Numbers come from ``frame.py`` rows and ``agreement.py``; nothing is
computed here that is not computed there.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from experiments.analysis import agreement as ag
from experiments.analysis.figures import BLUE, DISPLAY, FEATURE_TITLES, FEATURES, GREY, ORANGE, method_rows
from experiments.analysis.frame import read_csv

METHODS = ("deep_evaluator_majority", "a1_majority", "deep_evaluator", "a3_majority", "mtbench_pair", "aaj", "native")
LABEL_COLOURS = {"treatment": "#2b8a3e", "control": "#c0392b", "tie": "#d0d0d0", "abstain": "#f2f2f2"}


def label_shares(rows) -> dict[str, float]:
    counts = Counter(r.label for r in rows)
    total = sum(counts.values()) or 1
    return {label: counts.get(label, 0) / total for label in LABEL_COLOURS}


def build(frame_csv: Path, out_png: Path, *, replicates: int = 2000) -> Path:
    rows = read_csv(frame_csv)
    groups = method_rows(rows)
    native = groups["native"]
    features = list(FEATURES) + ["all"]
    methods = [m for m in METHODS if m in groups]
    fig, axes = plt.subplots(len(features), 2, figsize=(11, 2.1 * len(features)), gridspec_kw={"width_ratios": [1.15, 1]})
    for row_index, feat in enumerate(features):
        ax_share, ax_agree = axes[row_index]
        ypos = list(range(len(methods)))[::-1]
        for y, method in zip(ypos, methods):
            mrows = [r for r in groups[method] if feat == "all" or r.feature == feat]
            shares = label_shares(mrows)
            left = 0.0
            for label, colour in LABEL_COLOURS.items():
                ax_share.barh(y, shares[label], left=left, color=colour, edgecolor="white", height=0.7)
                left += shares[label]
            ax_share.text(1.02, y, f"n={len({ag.pair_key(r) for r in mrows})}", va="center", fontsize=7, color="#555")
            if method == "native":
                continue
            try:
                a = ag.agreement(groups[method], native, feature=feat, replicates=replicates)
            except ValueError:
                continue
            if a.raw is None:
                ax_agree.text(0.02, y, "NA", va="center", fontsize=7, color="#888")
                continue
            lo, hi = a.raw_ci if a.raw_ci else (a.raw, a.raw)
            ax_agree.plot([lo, hi], [y, y], color=ORANGE, lw=1)
            if a.kappa is not None:
                ax_agree.plot([min(a.kappa, a.raw), max(a.kappa, a.raw)], [y, y], color=GREY, lw=4, solid_capstyle="butt", zorder=1)
                ax_agree.plot(a.kappa, y, "o", color=BLUE, ms=5, zorder=3)
            ax_agree.plot(a.raw, y, "o", color=ORANGE, ms=5, zorder=3)
        for ax in (ax_share, ax_agree):
            ax.set_yticks(ypos)
            ax.set_ylim(-0.7, len(methods) - 0.3)
            ax.grid(axis="x", alpha=0.3)
            ax.tick_params(labelsize=7)
        ax_share.set_yticklabels([DISPLAY.get(m, m) for m in methods], fontsize=7)
        ax_agree.set_yticklabels([])
        ax_share.set_xlim(0, 1)
        ax_agree.set_xlim(-0.05, 1.02)
        ax_share.set_ylabel(FEATURE_TITLES.get(feat, feat), fontsize=8, rotation=0, ha="right", va="center", labelpad=6)
        if row_index == 0:
            ax_share.set_title("Share of pairs by label (majority of 3 where repeated)", fontsize=8)
            ax_agree.set_title("Agreement with native reference", fontsize=8)
        if row_index == len(features) - 1:
            ax_share.set_xlabel("share of pairs", fontsize=7)
            ax_agree.set_xlabel("raw agreement (orange, 95% task-bootstrap CI) and Cohen's kappa (blue)", fontsize=7)
    handles = [Rectangle((0, 0), 1, 1, color=c) for c in LABEL_COLOURS.values()]
    fig.legend(handles, [f"{l} (feature on)" if l == "treatment" else f"{l} (feature off)" if l == "control" else l for l in LABEL_COLOURS],
               loc="lower center", ncol=4, fontsize=7, frameon=False, bbox_to_anchor=(0.3, -0.01))
    fig.suptitle(f"Replicate 0: {len({ag.pair_key(r) for r in native})} pairs, every method", fontsize=9)
    fig.tight_layout(rect=(0, 0.03, 1, 0.98))
    out_png = Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out_png


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--frame", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--replicates", type=int, default=2000)
    args = parser.parse_args(argv)
    print(build(args.frame, args.out, replicates=args.replicates))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
