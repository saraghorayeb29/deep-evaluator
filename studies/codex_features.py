"""The Codex harness-feature study: every table and figure, recomputed from the committed frame.

    python -m studies.codex_features            # rewrites studies/results/codex_features/
    python -m studies.codex_features --check    # recomputes into a scratch folder, exits 1 if a table differs
    python -m studies.codex_features --pdf      # also compiles the TikZ figures (needs pdflatex)

Input: ``frame.csv`` (one row per judgment, written by ``experiments.analysis.frame``) and
``feature_diffs.json`` (the files that differ between the two source trees of each feature).
Nothing here calls a model or reads the raw traces.
"""

from __future__ import annotations

import argparse
import filecmp
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

from experiments.analysis import agreement as ag
from experiments.analysis import figures, overview
from experiments.analysis.frame import Row, read_csv

RESULTS = Path(__file__).resolve().parent / "results" / "codex_features"
FRAME = RESULTS / "frame.csv"
DIFFS = RESULTS / "feature_diffs.json"
FEATURES = ("warning_visibility", "image_inspection", "deferred_discovery", "compaction", "code_mode")
TITLES = {**figures.FEATURE_TITLES, "all": "All pairs"}
#: Rows of the agreement table: frame method, display name, unit.
TABLE_METHODS = (
    ("deep_evaluator_majority", "Deep Evaluator, majority of 3", "pairs"),
    ("a1_majority", "A1 LLM judge, not agent, majority of 3", "pairs"),
    ("deep_evaluator", "A2 single Deep Evaluator judgment", "judgments"),
    ("a3_majority", "A3 diff only, no Git access, majority of 3", "pairs"),
    ("mtbench_pair", "MT-Bench pairwise, single judgment", "judgments"),
    ("mtbench_pair_majority", "MT-Bench pairwise, majority of 3", "pairs"),
    ("aaj", "Agent-as-a-Judge, single judgment", "judgments"),
    ("aaj_majority", "Agent-as-a-Judge, majority of 3", "pairs"),
)
#: Rows of the alignment figure, as in the paper figure: frame method, short label.
ALIGNMENT_METHODS = (("deep_evaluator_majority", "DE"), ("a1_majority", "A1"), ("deep_evaluator", "A2*"),
                     ("a3_majority", "A3"), ("mtbench_pair_majority", "MTB"), ("aaj_majority", "AaJ"))
JUDGMENT_DISPLAY = {"deep_evaluator": "Deep Evaluator", "a3": "A3 diff only, no Git access"}
NOT_EXPLAINED = ("no_supported_connection", "insufficient_evidence")
TABLES = ("summary.json", "summary.md", "figures/table2_attribution.md", "figures/table2_attribution.json",
          "figures/appendix_confusion_native.md", "figures/appendix_confusion_native.json",
          "figures/figure1_native.json", "figures/figure2_repeats.json", "figures/benchmark_alignment.json",
          "figures/benchmark_alignment.tex")
TEX_SOURCES = ("figure-style.tex", "harness-settings.tex", "pipeline.tex")


def agreement_table(rows: list[Row], replicates: int = 2000) -> list[dict]:
    """Agreement with the native score per method and feature, with a task-bootstrap interval and Cohen's kappa."""
    groups = figures.method_rows(rows)
    out = []
    for method, display, unit in TABLE_METHODS:
        for feature in ("all",) + FEATURES:
            a = ag.agreement(groups[method], groups["native"], feature=feature, replicates=replicates)
            out.append({"method": method, "display": display, "unit": unit, "feature": feature, "n_compared": a.n_compared,
                        "raw": a.raw, "raw_ci": a.raw_ci, "kappa": a.kappa})
    return out


def abstentions(rows: list[Row]) -> dict:
    """Abstentions per method: judgments by reason and feature, and pairs left without a majority verdict."""
    groups = figures.method_rows(rows)
    pairs = {ag.pair_key(r) for r in groups["native"]}
    out = {}
    for method in ("deep_evaluator", "a1", "a3", "mtbench_pair", "aaj"):
        judged = [r for r in groups[method] if r.label == "abstain"]
        majority = [r for r in groups[f"{method}_majority"] if r.label == "abstain"]
        out[method] = {"judgments": len(groups[method]), "abstained": len(judged),
                       "by_reason": dict(Counter(r.abstain_reason for r in judged)),
                       "by_feature": dict(Counter(r.feature for r in judged)),
                       "pairs": len(pairs), "pairs_without_majority": len(majority)}
    return out


def toggled_feature_attribution(rows: list[Row], diffs: dict) -> list[dict]:
    """Per method and feature: directional judgments, and how many attributions name a file of the toggled change."""
    native = {ag.pair_key(r): r.label for r in rows if r.method == "native"}
    out = []
    for method in ("deep_evaluator", "a3"):
        for feature in FEATURES:
            changed = set(diffs["features"][feature]["changed_files"])
            directional = [r for r in rows if r.method == method and r.feature == feature and r.label in ("treatment", "control")]
            supported = [r for r in directional if r.attribution_label == "supported_connection"]
            named = [r for r in supported if changed & set(filter(None, r.attribution_files.split(";")))]
            only = [r for r in named if set(filter(None, r.attribution_files.split(";"))) <= changed]
            out.append({"method": method, "feature": feature, "directional": len(directional),
                        "native_agrees": sum(native.get(ag.pair_key(r)) == r.label for r in directional),
                        "with_attribution": sum(bool(r.attribution_label) for r in directional),
                        "supported_connection": len(supported), "names_changed_file": len(named), "names_only_changed_files": len(only),
                        "not_explained": sum(r.attribution_label in NOT_EXPLAINED for r in directional),
                        "files_named": dict(Counter(f for r in directional for f in filter(None, r.attribution_files.split(";"))))})
    return out


def summary(rows: list[Row], diffs: dict, replicates: int = 2000) -> dict:
    """Everything the README reports, in one JSON-serialisable dict."""
    native = [r for r in rows if r.method == "native"]
    return {"frame_sha256": hashlib.sha256(FRAME.read_bytes()).hexdigest() if FRAME.is_file() else None,
            "rows": dict(Counter(r.method for r in rows)), "pairs": len(native),
            "pairs_per_feature": {f: sum(r.feature == f for r in native) for f in FEATURES},
            "native_labels": {f: dict(Counter(r.label for r in native if r.feature == f)) for f in FEATURES},
            "judge_sessions": {m: sum(r.method == m for r in rows) for m in ("deep_evaluator", "a1", "a3")},
            "agreement": agreement_table(rows, replicates), "abstentions": abstentions(rows),
            "attribution": figures.table2_data(rows), "toggled_feature_attribution": toggled_feature_attribution(rows, diffs)}


def fmt(value, digits: int = 2) -> str:
    return "NA" if value is None else f"{value:.{digits}f}"


def render_markdown(data: dict) -> str:
    """The summary as Markdown tables."""
    lines = [f"# Codex harness-feature study, replicate 0\n", f"{data['pairs']} pairs: " +
             ", ".join(f"{TITLES[f]} {n}" for f, n in data["pairs_per_feature"].items()) + ".\n",
             "## Agreement with the native score\n",
             "Raw agreement on treatment / control / tie, 95% task-bootstrap interval, Cohen's kappa; n is the number compared after abstentions.\n",
             "| Method | Unit | " + " | ".join(TITLES[f] for f in ("all",) + FEATURES) + " |",
             "|---|---|" + "---|" * (len(FEATURES) + 1)]
    for method, display, unit in TABLE_METHODS:
        cells = []
        for row in (r for r in data["agreement"] if r["method"] == method):
            ci = f" [{fmt(row['raw_ci'][0])}, {fmt(row['raw_ci'][1])}]" if row["raw_ci"] else ""
            cells.append(f"{fmt(row['raw'])}{ci}, kappa {fmt(row['kappa'])}, n={row['n_compared']}")
        lines.append(f"| {display} | {unit} | " + " | ".join(cells) + " |")
    lines += ["\n## Abstentions\n", "| Method | Judgments | Abstained | Reasons | Pairs without a majority verdict |", "|---|---|---|---|---|"]
    for method, a in data["abstentions"].items():
        reasons = ", ".join(f"{k} {v}" for k, v in sorted(a["by_reason"].items())) or "none"
        lines.append(f"| {figures.DISPLAY.get(method, method)} | {a['judgments']} | {a['abstained']} | {reasons} | {a['pairs_without_majority']} of {a['pairs']} |")
    lines += ["\n## Attribution\n", figures.render_table2_markdown(data["attribution"]),
              "## Attribution against the toggled feature\n",
              "Directional judgments; native score agrees = the benchmark score points the same way; supported = the attribution reports a supported connection; named = it also names at least one file that differs between the two source trees.\n",
              "| Method | Feature | Directional | Native score agrees | With attribution | Supported | Named a changed file | Named only changed files | Not explained |", "|---|---|---|---|---|---|---|---|---|"]
    for row in data["toggled_feature_attribution"]:
        lines.append(f"| {JUDGMENT_DISPLAY[row['method']]} | {TITLES[row['feature']]} | {row['directional']} | {row['native_agrees']} | {row['with_attribution']} | {row['supported_connection']} | "
                     f"{row['names_changed_file']} | {row['names_only_changed_files']} | {row['not_explained']} |")
    return "\n".join(lines) + "\n"


def alignment_figure(rows: list[Row]) -> tuple[dict, str]:
    """Data and TikZ source of the paper's benchmark-alignment figure: point estimates per feature and method."""
    groups = figures.method_rows(rows)
    native = groups["native"]
    panels = []
    for feature in FEATURES + ("all",):
        ref = [r for r in native if feature == "all" or r.feature == feature]
        panel = {"feature": feature, "title": TITLES[feature], "pairs": len(ref), "reference_labels": dict(Counter(r.label for r in ref)), "rows": []}
        for method, display in ALIGNMENT_METHODS:
            result = ag.agreement(groups[method], native, feature=feature, replicates=0)
            total = sum(feature == "all" or r.feature == feature for r in groups[method])
            panel["rows"].append({"method": method, "display": display, "n_compared": result.n_compared, "total": total,
                                  "hits": sum(result.confusion[i][i] for i in range(3)), "raw": result.raw, "kappa": result.kappa})
        panels.append(panel)
    tex = [r"\documentclass[border=3pt]{standalone}", r"\input{figure-style}", r"\begin{document}", r"\begin{tikzpicture}",
           r"\path[use as bounding box] (0,0) rectangle (165,116);",
           r"\node[title,anchor=west] at (0,112) {Agreement with the native benchmark score, replicate 0, %d pairs};" % len(native),
           r"\node[small,anchor=west] at (0,107) {Three-judgment majority; A2* uses single judgments. Point estimates.};"]
    for i, panel in enumerate(panels):
        tex.append(r"\begin{scope}[shift={(%s,%s)}]" % ((i % 3) * 56, 61 if i < 3 else 15))
        tex.append(r"\node[heading] at (0,40) {%s};" % panel["title"])
        tex.append(r"\node[tinylabel,anchor=west] at (0,35.5) {%s pairs};" % panel["pairs"])
        tex.append(r"\node[tinylabel,anchor=east] at (52,35.5) {Assessed};")
        for val, lab in ((-0.1, "-0.1"), (0, "0"), (0.5, "0.5"), (1, "1")):
            xx = 13 + 27 * val
            tex.append(r"\draw[gridline] (%.3f,2) -- (%.3f,32);" % (xx, xx))
            tex.append(r"\node[tinylabel] at (%.3f,-1) {%s};" % (xx, lab))
        tex.append(r"\draw[axis] (10.3,2) -- (40,2);")
        for j, row in enumerate(panel["rows"]):
            yy = 30 - j * 5
            tex.append(r"\node[tinylabel,anchor=east] at (8.5,%s) {%s};" % (yy, row["display"]))
            tex.append(r"\node[tinylabel,anchor=east] at (52,%s) {%s/%s};" % (yy, row["n_compared"], row["total"]))
            if row["raw"] is None:
                tex.append(r"\node[tinylabel,anchor=west] at (14,%s) {No decision};" % yy)
                continue
            raw_x = 13 + 27 * row["raw"]
            if row["kappa"] is not None:
                kappa_x = 13 + 27 * max(row["kappa"], -0.1)
                tex.append(r"\draw[draw=rule,line width=1.6pt] (%.4f,%s) -- (%.4f,%s);" % (kappa_x, yy, raw_x, yy))
                tex.append(r"\fill[blue] (%.4f,%.2f) rectangle (%.4f,%.2f);" % (kappa_x - .75, yy - .75, kappa_x + .75, yy + .75))
            tex.append(r"\fill[orange] (%.4f,%s) circle (.8);" % (raw_x, yy))
        tex.append(r"\end{scope}")
    tex += [r"\fill[orange] (1,7.5) circle (.8);", r"\node[tinylabel,anchor=west] at (3.5,7.5) {Raw agreement};",
            r"\fill[blue] (37,6.75) rectangle (38.5,8.25);", r"\node[tinylabel,anchor=west] at (41,7.5) {Cohen's $\kappa$; omitted when undefined};",
            r"\node[tinylabel,anchor=west] at (0,2) {Assessed/total keeps abstentions. A2* counts judgments; all other rows count pairs.};",
            r"\end{tikzpicture}", r"\end{document}"]
    return {"frame_rows": len(rows), "reference_pairs": len(native), "panels": panels}, "\n".join(tex) + "\n"


def write_all(out: Path, *, replicates: int = 2000, pngs: bool = True) -> None:
    """Write every table, and with ``pngs`` every matplotlib figure, from the committed frame into ``out``."""
    rows = read_csv(FRAME)
    diffs = json.loads(DIFFS.read_text())
    out.mkdir(parents=True, exist_ok=True)
    data = summary(rows, diffs, replicates)
    (out / "summary.json").write_text(json.dumps(data, indent=1, default=str) + "\n")
    (out / "summary.md").write_text(render_markdown(data))
    fig_dir = out / "figures"
    if pngs:
        figures.render_all(rows, fig_dir, replicates=replicates)
        overview.build(FRAME, fig_dir / "overview.png", replicates=replicates)
    else:
        fig_dir.mkdir(parents=True, exist_ok=True)
        t2 = figures.table2_data(rows)
        (fig_dir / "table2_attribution.md").write_text(figures.render_table2_markdown(t2))
        (fig_dir / "table2_attribution.json").write_text(json.dumps(t2, indent=1))
        ce = figures.appendix_confusion(rows, reference="native", replicates=min(replicates, 500))
        (fig_dir / "appendix_confusion_native.md").write_text(figures.render_confusion_markdown(ce))
        (fig_dir / "appendix_confusion_native.json").write_text(json.dumps(ce, indent=1, default=str))
        (fig_dir / "figure1_native.json").write_text(json.dumps(figures.figure1_data(rows, reference="native", replicates=replicates), indent=1, default=str))
        (fig_dir / "figure2_repeats.json").write_text(json.dumps(figures.figure2_data(rows, replicates=replicates), indent=1, default=str))
    alignment, tex = alignment_figure(rows)
    (fig_dir / "benchmark_alignment.json").write_text(json.dumps(alignment, indent=1) + "\n")
    (fig_dir / "benchmark_alignment.tex").write_text(tex)


def compile_pdfs(fig_dir: Path) -> None:
    """Compile the TikZ figures with pdflatex in a scratch folder; copy the PDFs, and PNGs when a rasteriser is present."""
    with tempfile.TemporaryDirectory() as tmp:
        for name in TEX_SOURCES:
            shutil.copy(fig_dir / "tex" / name, tmp)
        shutil.copy(fig_dir / "benchmark_alignment.tex", tmp)
        for name in ("harness-settings.tex", "pipeline.tex", "benchmark_alignment.tex"):
            subprocess.run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", name], cwd=tmp, check=True, capture_output=True)
            shutil.copy(Path(tmp) / name.replace(".tex", ".pdf"), fig_dir)
            png = fig_dir / name.replace(".tex", ".png")
            if shutil.which("pdftoppm"):
                subprocess.run(["pdftoppm", "-png", "-r", "250", "-singlefile", name.replace(".tex", ".pdf"), str(png.with_suffix(""))], cwd=tmp, check=True)
            elif shutil.which("qlmanage"):
                subprocess.run(["qlmanage", "-t", "-s", "2000", "-o", tmp, name.replace(".tex", ".pdf")], cwd=tmp, check=True, capture_output=True)
                shutil.copy(Path(tmp) / (name.replace(".tex", ".pdf") + ".png"), png)


def check(replicates: int = 2000) -> list[str]:
    """Recompute every table into a scratch folder; return the committed files that differ."""
    with tempfile.TemporaryDirectory() as tmp:
        write_all(Path(tmp), replicates=replicates, pngs=False)
        return [name for name in TABLES if not filecmp.cmp(Path(tmp) / name, RESULTS / name, shallow=False)]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Recompute the Codex harness-feature study from the committed frame.")
    parser.add_argument("--check", action="store_true", help="recompute the tables and compare with the committed ones")
    parser.add_argument("--pdf", action="store_true", help="also compile the TikZ figures with pdflatex")
    parser.add_argument("--out", type=Path, default=RESULTS)
    args = parser.parse_args(argv)
    if args.check:
        differ = check()
        print("differ: " + ", ".join(differ) if differ else f"all {len(TABLES)} tables match")
        return 1 if differ else 0
    write_all(args.out)
    if args.pdf:
        compile_pdfs(args.out / "figures")
    print(render_markdown(json.loads((args.out / "summary.json").read_text())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
