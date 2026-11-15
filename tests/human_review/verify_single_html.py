#!/usr/bin/env python3
"""Verify a self-contained Deep Evaluator reviewer HTML file."""
from pathlib import Path
import re
import sys

path = Path(sys.argv[1])
source = path.read_text(encoding="utf-8")

# Cohort facts for the rep0 run: 60 pairs over three features. Compaction is absent
# because every rep0 compaction run was a model no-op. Counts that follow from the pair
# count are written as arithmetic on it, so only the measured facts need touching when
# the cohort changes.
PAIRS = 60
ARMS = 2 * PAIRS
FOLDS = 152
SOURCE_LINES = 8501

assert source.count('class="pair" data-benchmark=') == PAIRS
assert source.count('Save review') == PAIRS
assert "Download all completed reviews" in source
assert source.count("class='conversation'") == ARMS
assert source.count("event tool-call") > 0
assert source.count("event tool-result") > 0
assert source.count("event tool-search") == 78
assert source.count("event search-results") == 78
assert "Tool search" in source and "Search results" in source
assert "Reviewer code" not in source
assert "ballot-tool" not in source
assert not re.search(r'(?i)(?:src|href)=["\']https?://', source)

# Ergonomics: one Cite button per event, a filter and a labelled trace panel per arm,
# active-state tabs, and a submit panel outside the hidden per-pair articles.
events = source.count("data-source-line=")
assert events > 0
assert source.count("class='cite'") == events
assert source.count("class='trace-tools'") == ARMS
assert source.count("class='trace-nav'") == 2 * ARMS
assert source.count("class='trace-matches-only'") == ARMS
assert "::highlight(trace-hit)" in source and "::highlight(trace-hit-current)" in source
assert source.count("class='tab-content active' data-pair=") == ARMS
assert source.count("onclick=\"tab(this,'") == 3 * ARMS  # Trace, Tools and Artifacts per arm
assert "id='submit'" in source and "id='submit-missing'" in source
assert "id='storage-warning'" in source

# Tools tab: one per arm, listing only the tools that arm actually called. Listing tools
# merely *available* would unblind the deferred-discovery condition, so the totals the
# panels report have to add up to the tool-call cards in the traces and no more.
assert source.count("class='tool-list'") == ARMS
assert source.count("-tools' class='tab-content'") == ARMS
panels = []
at = 0
while (at := source.find("<div class='tool-list'>", at)) >= 0:
    panels.append(source[at:source.index("</div>", at)])
    at += 1
assert len(panels) == ARMS
assert all("available" not in panel.lower() for panel in panels), "Tools tab must list calls, not availability"
reported = sum(int(n.replace(",", "")) for panel in panels
               for n in re.findall(r"<p class='muted'>([\d,]+) calls? to ", panel))
assert reported == source.count("class='event tool-call'"), (reported, source.count("class='event tool-call'"))

# Every tool call carries a visible one-liner: a summary of the command for the command
# tools, the benchmark's own description for the rest. A tool with neither would fail here.
assert source.count("<div class='event-sub'>") == source.count("class='event tool-call'")

# Codex logs each assistant message, user message and reasoning summary twice: once as the
# streamed event_msg its terminal printed, once as the canonical response_item. Both are
# kept, folded onto one card, or the reviewer reads every final answer twice.
assert source.count("Complete original event · Source lines ") == FOLDS
assert events == SOURCE_LINES - FOLDS, events

# Long bodies open collapsed. A handful of events run past a million characters and would
# otherwise bury the rest of the run.
collapsed = source.count("<details class='long'>")
assert collapsed > 0
assert source.count("<summary>Show body · ") == collapsed

# Behaviour assertions run against the embedded script only. Trace text legitimately
# contains sequences like a literal backslash-n that would otherwise trip them.
script = source.rpartition("<script>")[2].partition("</script>")[0]
assert script and "</script>" not in script
assert "localStorage.setItem(key" in script
assert "human-trace-review-v2" in script
assert "human-trace-review-bundle-v2" in script
assert "human-trace-review-v1" not in script and "human-trace-review-bundle-v1" not in script
assert "function tab(button, pairId, arm, name)" in script

# Trace search: range highlighting where the browser has it, DOM marks where it does not.
# Marking a megabyte-long <pre> costs ~600ms of reflow, so the fast path must stay reachable.
assert "const HIGHLIGHTS = !!(window.CSS && CSS.highlights && window.Highlight);" in script
assert "function rangesIn(node, query, budget)" in script
assert "function markNode(node, query, budget)" in script
assert "function repaint()" in script
assert "function step(tools, delta)" in script

# A collapsed body is primary content, so it is searched on every query and opened when a
# hit lands in it. The complete-original-event copy stays a fallback, or every hit in a
# card would be counted twice.
assert ":scope > pre, :scope > details.long > pre" in script
assert "':scope > details.technical > pre'" in script
assert "function reveal(node)" in script
assert "details[data-auto-open]" in script

# Evidence citations must split on real newlines, not on a literal backslash-n.
assert "state.evidence.split(/\\n+/)" in script
assert "\\\\n" not in script

# Data safety: drafts, a guarded store, and an import path back in.
assert "const draftKey = storageKey + '-drafts';" in script
assert "function commitDraft(id)" in script
assert "function importProgress(file)" in script

# Edition provenance, so a bundle can never be attributed to the wrong presentation order.
edition = re.search(r"const EDITION = (\{.*?\});", script)
assert edition, "edition constant missing"
assert re.search(r'"package_manifest_sha256": "[0-9a-f]{64}"', edition.group(1))
assert f'"pair_count": {PAIRS}' in edition.group(1)

for benchmark, count in {
    "AppWorld": 20,
    "Warning-visibility benchmark": 20,
    "SciVisAgentBench": 20,
}.items():
    assert source.count(f'data-benchmark="{benchmark}"') == count
print(f"verified {path}: {PAIRS} pairs, {events} citable events, drafts, import, one combined export")
