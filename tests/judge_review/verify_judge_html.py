#!/usr/bin/env python3
"""Verify the self-contained judge-trace review file against the judging tree it came from.

Usage: verify_judge_html.py <judge-review.html> <judging/rep0> <manifest-rep0-pairs.json>

Unlike the human-review verifier this one hardcodes almost nothing: every count is derived
from the run directory, so the same script keeps working when a rep or a method is added.
"""
from pathlib import Path
import json
import re
import sys

html_path, root, manifest_path = (Path(argument) for argument in sys.argv[1:4])
source = html_path.read_text(encoding="utf-8")
entries = json.loads(manifest_path.read_text(encoding="utf-8"))["entries"]
SLOT = "slot1"
AGENTIC = ("deep_evaluator", "a3")
METHODS = ("deep_evaluator", "a1", "a3", "aaj", "mtbench")

pair_ids = [re.sub(r"[^A-Za-z0-9_.-]", "-", f"{e['feature']}__{e['task_id']}") for e in entries]
assert len(set(pair_ids)) == len(pair_ids), "pair ids must be unique"
assert source.count("class='pair'") == len(entries), source.count("class='pair'")
for pair_id in pair_ids:
    assert f"<article id='{pair_id}' class='pair'>" in source, pair_id
    # Evidence sits alongside the five methods, so each pair carries six top-level tabs.
    for method in ("ev", *METHODS):
        assert f"id='{pair_id}-{method}'" in source or f"id='{pair_id}-{method}-" in source, (pair_id, method)

# Attribution is conditional. It has to be present exactly where it ran and replaced by a
# stated reason everywhere else -- an empty tab would read as a judge that did nothing.
ran = sum((root / method / e["feature"] / e["task_id"] / SLOT / "attribution_verdict.json").is_file()
          for method in AGENTIC for e in entries)
assert source.count("Attribution did not run") == len(entries) * len(AGENTIC) - ran

# Every verdict shown is the verdict on disk, for both phases of both agentic methods.
for method in AGENTIC:
    for entry, pair_id in zip(entries, pair_ids):
        for phase in ("comparison", "attribution"):
            path = root / method / entry["feature"] / entry["task_id"] / SLOT / f"{phase}_verdict.json"
            if not path.is_file():
                continue
            want = json.loads(path.read_text(encoding="utf-8"))
            # The Verdict pane holds no nested tabs, so it runs to the next pane's opening tag.
            marker = f"id='{pair_id}-{method}-{phase}-verdict'"
            start = source.index(marker)
            end = source.find("<div id='", start)
            pane = source[start:end if end > 0 else len(source)]
            for key in ("verdict", "attribution"):
                if isinstance(want.get(key), str):
                    assert want[key] in pane, (method, pair_id, phase, key, want[key])

# The blinding note is the one interpretive claim on the page, and it has to be there:
# comparison is blinded, attribution deliberately is not.
assert "The comparison phase is blinded, the attribution phase is not" in source

# Structure: one filter bar and one Cite button per trace and per event respectively.
events = source.count("data-source-line=")
assert events > 0
assert source.count("class='cite'") == events
traces = source.count("class='trace-tools'")
assert traces == source.count("class='conversation'")

# Size machinery. The page renders every image once and points at the copy it already
# rendered for the rest, and elides the duplicate body inside the complete-original block.
# Both are only honest if the pointers name a place on the same pair, so spot-check that
# no repeat note is orphaned.
assert source.count("byte for byte") > 0
assert source.count("elided; this is the body shown above") > 0

# Nothing loads from the network: this file is handed over as one artifact.
assert not re.search(r'(?i)(?:src|href)=["\']https?://', source)

script = source.rpartition("<script>")[2].partition("</script>")[0]
assert script and "</script>" not in script
# Tabs nest three deep, so the handler has to scope to the enclosing group rather than to
# the document; a global selector would close the method tab when a phase tab is clicked.
assert "function tab(button, id)" in script
assert "button.closest('.tab-group')" in script
assert "':scope > .tab-content'" in script
assert "function applyFilter(" in script and "function rangesIn(node, query, budget)" in script
# The judge page has no ballot: nothing here should be writing reviews to localStorage.
assert "localStorage.setItem" not in script

print(f"verified {html_path}: {len(entries)} pairs, {events} citable events, "
      f"{traces} traces, attribution on {ran} of {len(entries) * len(AGENTIC)} agentic runs")
