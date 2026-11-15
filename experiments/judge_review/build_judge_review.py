#!/usr/bin/env python3
"""Collapse one repetition of the judging tree into a single reviewable HTML file.

The human review report shows what the *agents* did. This shows what the *judges* did with
that same material: for every pair, what each method was asked, what it was fed, how it
reasoned, which tools it called, and what it finally wrote out. The pair is the spine and
the methods are tabs above it, so one pair can be read across all five without leaving the
page.

Everything about rendering a Codex rollout is imported from the human review builder rather
than copied: the judge traces use the same vocabulary as the agent traces, down to the
streamed-echo double logging.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import html
import json
import re
import sys
from collections import Counter
from pathlib import Path

if __package__ in (None, ""):  # running the file directly rather than as a module
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.human_review.build_single_html_review import (  # noqa: E402
    STYLE,
    _content_text,
    _pretty,
    _trace_events,
    artifact_view,
    text,
    tools_view,
    trace_tools,
)

SLOT = "slot1"

# (directory, tab label, shape). The shape decides which renderer runs: "agentic" methods
# leave a Codex rollout behind, the other three leave their own bespoke files.
METHODS: list[tuple[str, str, str]] = [
    ("deep_evaluator", "Deep Evaluator", "agentic"),
    ("a1", "A1 · single shot", "single"),
    ("a3", "A3 · agentic ablation", "agentic"),
    ("aaj", "AAJ · other paper", "aaj"),
    ("mtbench", "MT-Bench · other paper", "mtbench"),
]

VERDICT_LABELS = {
    "1_better": "Version 1 better",
    "2_better": "Version 2 better",
    "no_clear_difference": "No clear difference",
    "indeterminate": "Indeterminate",
    "not_judgeable": "Not judgeable",
}

# A judge spends most of its run reading the evidence files, which this page already shows
# in full in the Evidence tab. Outputs above this length are checked against the evidence
# and, only when they are a re-read of it, shortened to a head and a tail.

EXTRA_STYLE = """
.summary{border-collapse:collapse;font-size:12px;width:100%;background:#fff;border:1px solid #dfe4ea;border-radius:7px}.summary th,.summary td{text-align:left;padding:6px 10px;border-bottom:1px solid #eceff3;vertical-align:top}.summary tr:last-child td{border-bottom:0}.summary th{font-size:11px;text-transform:uppercase;letter-spacing:.05em;color:#5f6b79;font-weight:600}.summary td.method{font-weight:600;white-space:nowrap}
.verdict{display:inline-block;border-radius:5px;padding:1px 8px;font-size:12px;font-weight:700;background:#eef2f7;color:#2b3644}.verdict.v1{background:#e5efff;color:#1245a8}.verdict.v2{background:#fdeee4;color:#94480a}.verdict.none{background:#e9f6ee;color:#19723a}.verdict.gap{background:#f3eefb;color:#5b3a9e}.verdict.miss{background:#f7e9e9;color:#96322f}
.tab-group{margin:0 0 6px}.tab-group > .tabs{margin-bottom:6px}.methods > .tabs button{font-weight:600}.phase{border:1px solid #e3e7ec;border-radius:8px;padding:12px;margin-top:4px;background:#fbfcfd}
.note{margin:0 0 10px;color:#52606d;font-size:.92rem;line-height:1.45}
.rationale{white-space:pre-wrap;line-height:1.5;background:#fff;border:1px solid #dfe4ea;border-radius:7px;padding:12px;margin:0 0 12px}
.cited{margin:0 0 12px;padding-left:20px;font:12px/1.6 ui-monospace,SFMono-Regular,Menlo,monospace}
.files{border-collapse:collapse;font-size:12px;background:#fff;border:1px solid #dfe4ea;border-radius:7px;width:100%}.files td,.files th{text-align:left;padding:5px 9px;border-bottom:1px solid #eceff3}.files tr:last-child td{border-bottom:0}.files td.size{text-align:right;color:#5f6b79;white-space:nowrap}.files td.path{font-family:ui-monospace,SFMono-Regular,Menlo,monospace}
.crit{border-collapse:collapse;font-size:12px;background:#fff;border:1px solid #dfe4ea;width:100%}.crit td,.crit th{text-align:left;padding:6px 9px;border-bottom:1px solid #eceff3;vertical-align:top}.crit th{font-size:11px;text-transform:uppercase;letter-spacing:.05em;color:#5f6b79}.crit td.ok{color:#19723a;font-weight:700;white-space:nowrap}.crit td.no{color:#96322f;font-weight:700;white-space:nowrap}
.missing{color:#5f6b79;background:#f7f8fa;border:1px dashed #ccd5df;border-radius:7px;padding:14px;line-height:1.5}
"""

SCRIPT = r"""
const ids = __IDS__;
let current = 0;

function show(id) {
  document.querySelectorAll('.pair').forEach(x => x.classList.remove('active'));
  document.querySelectorAll('.pair-button').forEach(x => x.classList.toggle('active', x.dataset.pair === id));
  const pair = document.getElementById(id);
  pair.classList.add('active');
  current = ids.indexOf(id);
  history.replaceState(null, '', '#' + id);
  /* Inlined images settle after layout, so a trace can otherwise open scrolled past its
     first events. Start every trace at the top, then let a live search jump. */
  pair.querySelectorAll('.conversation').forEach(x => { x.scrollTop = 0; });
  pair.querySelectorAll('.trace-tools').forEach(applyFilter);
  window.scrollTo(0, 0);
}
function move(n) {
  show(ids[(current + n + ids.length) % ids.length]);
}
/* Tabs nest three deep here: method, then phase, then section. Scoping to the enclosing
   group is what lets the same function drive all three levels. */
function tab(button, id) {
  const group = button.closest('.tab-group');
  group.querySelectorAll(':scope > .tab-content').forEach(x => x.classList.remove('active'));
  const holder = document.getElementById(id);
  holder.classList.add('active');
  Array.from(button.parentElement.children).forEach(b => b.classList.toggle('active', b === button));
  holder.querySelectorAll('.conversation').forEach(x => { x.scrollTop = 0; });
  holder.querySelectorAll('.trace-tools').forEach(applyFilter);
}
document.addEventListener('keydown', e => {
  if (e.key === 'Enter' && e.target.classList.contains('trace-search')) {
    e.preventDefault();
    const tools = e.target.closest('.trace-tools');
    /* Enter during the debounce means the reader is ahead of us: search now, then jump. */
    if (timers.has(tools)) { clearTimeout(timers.get(tools)); timers.delete(tools); applyFilter(tools); }
    else { step(tools, e.shiftKey ? -1 : 1); }
    return;
  }
  if (e.metaKey || e.ctrlKey || e.altKey) return;
  const tag = e.target.tagName;
  if (e.target.isContentEditable || tag === 'TEXTAREA' || tag === 'INPUT' || tag === 'SELECT') return;
  if (e.key === '[') { move(-1); } else if (e.key === ']') { move(1); }
});

/* ---- per-trace search, lifted from the human review report ----
   Event bodies here reach 1,000,000+ characters, so hiding non-matching cards only shrinks
   the haystack. Every occurrence is wrapped and the reader steps through them. */
const HIT_BUDGET = 400;
const HIGHLIGHTS = !!(window.CSS && CSS.highlights && window.Highlight);
const plain = new WeakMap();
const lowered = new WeakMap();
const hits = new WeakMap();
const timers = new WeakMap();

function original(node) {
  if (!plain.has(node)) plain.set(node, node.textContent);
  return plain.get(node);
}
function haystack(card) {
  if (!lowered.has(card)) lowered.set(card, card.textContent.toLowerCase());
  return lowered.get(card);
}
function markable(card) {
  const nodes = [];
  const title = card.querySelector('.event-head span');
  if (title) nodes.push(title);
  const sub = card.querySelector(':scope > .event-sub');
  if (sub) nodes.push(sub);
  card.querySelectorAll(':scope > pre, :scope > details.long > pre').forEach(n => nodes.push(n));
  return nodes;
}
function buried(card) {
  return Array.from(card.querySelectorAll(':scope > details.technical > pre'));
}
function reveal(node) {
  const holder = node.closest('details');
  if (holder && !holder.open) { holder.open = true; holder.dataset.autoOpen = '1'; }
}
function unmark(node) {
  if (node.dataset.marked) { node.textContent = original(node); delete node.dataset.marked; }
}
function markNode(node, query, budget) {
  const text = original(node);
  const lower = text.toLowerCase();
  let at = lower.indexOf(query);
  if (at < 0) return [];
  const made = [];
  const parts = document.createDocumentFragment();
  let last = 0;
  while (at >= 0 && made.length < budget) {
    parts.append(text.slice(last, at));
    const hit = document.createElement('mark');
    hit.className = 'hit';
    hit.textContent = text.slice(at, at + query.length);
    parts.append(hit);
    made.push(hit);
    last = at + query.length;
    at = lower.indexOf(query, last);
  }
  parts.append(text.slice(last));
  node.textContent = '';
  node.append(parts);
  node.dataset.marked = '1';
  return made;
}
function rangesIn(node, query, budget) {
  const walker = document.createTreeWalker(node, NodeFilter.SHOW_TEXT);
  const found = [];
  let text;
  while ((text = walker.nextNode()) && found.length < budget) {
    const lower = text.data.toLowerCase();
    let at = lower.indexOf(query);
    while (at >= 0 && found.length < budget) {
      const range = new Range();
      range.setStart(text, at);
      range.setEnd(text, at + query.length);
      found.push(range);
      at = lower.indexOf(query, at + query.length);
    }
  }
  return found;
}
function repaint() {
  if (!HIGHLIGHTS) return;
  const all = [], selected = [];
  document.querySelectorAll('.trace-tools').forEach(tools => {
    const state = hits.get(tools);
    if (state) state.marks.forEach((range, i) => (i === state.index ? selected : all).push(range));
  });
  CSS.highlights.set('trace-hit', new Highlight(...all));
  const current = new Highlight(...selected);
  current.priority = 1;
  CSS.highlights.set('trace-hit-current', current);
}
function report(tools) {
  const state = hits.get(tools) || { marks: [], index: -1, capped: false, cards: 0 };
  const cards = tools.closest('.tab-content').querySelectorAll('.conversation > .event');
  const shown = Array.from(cards).filter(card => !card.hidden).length;
  const label = tools.querySelector('.trace-count');
  if (!tools.querySelector('.trace-search').value.trim()) {
    label.textContent = shown === cards.length ? cards.length + ' events' : shown + ' of ' + cards.length + ' events';
  } else if (!state.marks.length) {
    label.textContent = 'no matches';
  } else {
    label.textContent = (state.index + 1) + '/' + state.marks.length + (state.capped ? '+' : '')
      + ' matches in ' + state.cards + ' event' + (state.cards === 1 ? '' : 's');
  }
}
function step(tools, delta) {
  const state = hits.get(tools);
  if (!state || !state.marks.length) return;
  const previous = state.marks[state.index];
  if (previous && !HIGHLIGHTS) previous.classList.remove('current');
  state.index = (state.index + delta + state.marks.length) % state.marks.length;
  const hit = state.marks[state.index];
  if (HIGHLIGHTS) repaint(); else hit.classList.add('current');
  const conversation = tools.closest('.tab-content').querySelector('.conversation');
  if (conversation.clientHeight) {
    const offset = hit.getBoundingClientRect().top - conversation.getBoundingClientRect().top;
    conversation.scrollTop += offset - conversation.clientHeight / 2;
  }
  report(tools);
}
function applyFilter(tools) {
  const conversation = tools.closest('.tab-content').querySelector('.conversation');
  if (!conversation) return;
  const query = tools.querySelector('.trace-search').value.trim().toLowerCase();
  const type = tools.querySelector('.trace-type').value;
  const only = tools.querySelector('.trace-matches-only').checked;
  const cards = conversation.querySelectorAll(':scope > .event');
  const state = { marks: [], index: -1, capped: false, cards: 0 };
  let budget = HIT_BUDGET;
  conversation.querySelectorAll('details[data-auto-open]').forEach(d => { d.open = false; delete d.dataset.autoOpen; });
  const take = node => {
    if (budget <= 0) return 0;
    const made = HIGHLIGHTS ? rangesIn(node, query, budget) : markNode(node, query, budget);
    budget -= made.length;
    state.marks.push(...made);
    return made.length;
  };
  cards.forEach(card => {
    const nodes = markable(card), deep = buried(card);
    if (!HIGHLIGHTS) { nodes.forEach(unmark); deep.forEach(unmark); }
    const found = !!query && haystack(card).includes(query);
    const keep = (!type || card.classList.contains(type)) && (!only || !query || found);
    card.hidden = !keep;
    if (!keep || !found) return;
    state.cards += 1;
    let got = 0;
    nodes.forEach(node => { if (take(node)) { got += 1; reveal(node); } });
    if (!got) deep.forEach(node => { if (take(node)) reveal(node); });
  });
  state.capped = budget <= 0;
  hits.set(tools, state);
  tools.querySelectorAll('.trace-nav').forEach(button => { button.disabled = !state.marks.length; });
  if (state.marks.length) { step(tools, 1); } else { repaint(); report(tools); }
}
function queueFilter(tools) {
  clearTimeout(timers.get(tools));
  timers.set(tools, setTimeout(() => { timers.delete(tools); applyFilter(tools); }, 200));
}

/* ---- wiring ---- */
document.addEventListener('input', e => {
  if (e.target.classList.contains('trace-search')) queueFilter(e.target.closest('.trace-tools'));
});
document.addEventListener('change', e => {
  const tools = e.target.closest('.trace-tools');
  if (tools) applyFilter(tools);
});
document.addEventListener('click', e => {
  const nav = e.target.closest('.trace-nav');
  if (nav) { step(nav.closest('.trace-tools'), Number(nav.dataset.step)); return; }
  const cite = e.target.closest('.cite');
  if (cite) {
    /* No ballot on this page, so Cite copies the reference instead of filing it. */
    const card = cite.closest('.event');
    const wrapper = cite.closest('.tab-content');
    const reference = (wrapper.dataset.label || 'trace') + ' · source line ' + card.dataset.sourceLine;
    if (navigator.clipboard) navigator.clipboard.writeText(reference).catch(() => {});
    cite.textContent = 'Copied';
    setTimeout(() => { cite.textContent = 'Cite'; }, 900);
    return;
  }
  const jump = e.target.closest('.pair-button');
  if (jump) show(jump.dataset.pair);
});

const requested = location.hash.slice(1);
show(ids.includes(requested) ? requested : ids[0]);
"""


# ---------------------------------------------------------------- reading the judging tree


def _load_json(path: Path) -> object | None:
    if not path.is_file():
        return None
    try:
        return json.loads(text(path))
    except json.JSONDecodeError:
        return None


def _load_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    rows = []
    for line in text(path).splitlines():
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def evidence_root(root: Path, feature: str, task_id: str) -> Path | None:
    """The evidence workspace the judges were pointed at.

    Every agentic method copies the same two versions into its own sandbox, so any of them
    will do. Preferring deep_evaluator only makes the choice deterministic.
    """
    for method, _, shape in METHODS:
        if shape not in {"agentic", "single"}:
            continue
        candidate = root / method / feature / task_id / SLOT / "workspace" / "evidence"
        if (candidate / "version_1").is_dir():
            return candidate
    return None


# The complete-original block under each event repeats the event body verbatim, which on a
# page carrying five methods and the evidence they read is the difference between a file
# that opens and one that does not. Long strings in it are replaced by their length; the
# text itself is the card body directly above.
CONDENSE_OVER = 1_200


def condense(envelope: object) -> object:
    if isinstance(envelope, str):
        if len(envelope) <= CONDENSE_OVER:
            return envelope
        what = "image data" if envelope.startswith("data:") else "characters"
        return f"… {len(envelope):,} {what} elided; this is the body shown above …"
    if isinstance(envelope, list):
        return [condense(item) for item in envelope]
    if isinstance(envelope, dict):
        return {key: condense(value) for key, value in envelope.items()}
    return envelope


_PAYLOAD = re.compile(r"base64,\s*([A-Za-z0-9+/=\s]+)")


def _picture(payload: str) -> str:
    """Identify an image by its decoded bytes, not by the text it arrived in.

    The judge's copy of an artifact is the same PNG the Evidence tab holds, but it travelled
    through a JSON data URL and comes back wrapped differently. Hashing the pixels rather
    than the encoding is what makes the two recognisable as one picture.
    """
    try:
        return hashlib.sha256(base64.b64decode(payload, validate=False)).hexdigest()
    except (ValueError, TypeError):
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class ImagePool:
    """Show each distinct image once per pair.

    A judge that opens an artifact is looking at bytes the Evidence tab already carries, and
    an image inspection pair can carry the same render through four methods.
    """

    def __init__(self) -> None:
        self.seen: dict[str, str] = {}

    def _key(self, url: str) -> str:
        found = _PAYLOAD.search(url)
        return _picture(found.group(1)) if found else hashlib.sha256(url.encode("utf-8")).hexdigest()

    def register(self, rendered: str, where: str) -> None:
        """Record images already on the page, so later copies of them are not written again."""
        for payload in _PAYLOAD.findall(rendered):
            self.seen.setdefault(_picture(payload), where)

    def image(self, url: str) -> str | None:
        key = self._key(url)
        if key not in self.seen:
            self.seen[key] = "this trace"
            return None
        return (f"<p class='muted repeat'>The same image, byte for byte, as one already on "
                f"this pair under {html.escape(self.seen[key])}. Shown there rather than again here.</p>")


# ------------------------------------------------------------------------------ rendering


def esc(value: object) -> str:
    return html.escape(str(value))


def block(body: str, cls: str = "artifact-text") -> str:
    return f"<pre class='{cls}'>{esc(body)}</pre>"


def note(body: str) -> str:
    return f"<p class='note'>{esc(body)}</p>"


def missing(reason: str) -> str:
    return f"<div class='missing'>{esc(reason)}</div>"


def verdict_badge(value: str) -> str:
    kind = {"1_better": "v1", "2_better": "v2", "no_clear_difference": "none",
            "indeterminate": "gap", "not_judgeable": "miss"}.get(value, "")
    return f"<span class='verdict {kind}'>{esc(VERDICT_LABELS.get(value, value or '—'))}</span>"


def tabbed(base: str, entries: list[tuple[str, str, str]], extra: str = "") -> str:
    buttons, panes = [], []
    for index, (name, label, body) in enumerate(entries):
        tid = f"{base}-{name}"
        on = " active" if index == 0 else ""
        buttons.append(f"<button type='button' class='{on.strip()}' onclick=\"tab(this,'{tid}')\">{esc(label)}</button>")
        panes.append(f"<div id='{tid}' class='tab-content{on}'>{body}</div>")
    return f"<div class='tab-group {extra}'><div class='tabs'>{''.join(buttons)}</div>{''.join(panes)}</div>"


def file_table(root: Path) -> str:
    rows = []
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        rows.append(f"<tr><td class='path'>{esc(path.relative_to(root).as_posix())}</td>"
                    f"<td class='size'>{path.stat().st_size:,} bytes</td></tr>")
    if not rows:
        return "<p class='muted'>Nothing in the workspace.</p>"
    return ("<table class='files'><tr><th>Path under evidence/</th><th class='size'>Size</th></tr>"
            + "".join(rows) + "</table>")


def verdict_view(payload: object, heading: str) -> str:
    if payload is None:
        return missing("No verdict file was written.")
    chunks = [f"<h4>{esc(heading)}</h4>"]
    if isinstance(payload, dict):
        if "verdict" in payload:
            chunks.append(f"<p>{verdict_badge(str(payload.get('verdict')))}</p>")
        if "attribution" in payload:
            chunks.append(f"<p><span class='verdict'>{esc(payload.get('attribution'))}</span> "
                          f"<span class='muted'>{esc(payload.get('causal_strength', ''))}</span></p>")
        for key in ("rationale", "attributed_change", "verification", "reasoning"):
            if isinstance(payload.get(key), str) and payload[key].strip():
                chunks.append(f"<p class='muted'>{esc(key.replace('_', ' '))}</p>"
                              f"<div class='rationale'>{esc(payload[key])}</div>")
        for key in ("evidence_cited", "attributed_files"):
            items = payload.get(key)
            if isinstance(items, list) and items:
                chunks.append(f"<p class='muted'>{esc(key.replace('_', ' '))}</p><ul class='cited'>"
                              + "".join(f"<li>{esc(item)}</li>" for item in items) + "</ul>")
    chunks.append("<details class='technical'><summary>Complete verdict file</summary>"
                  f"<pre>{esc(_pretty(payload))}</pre></details>")
    return "".join(chunks)


def judge_trace(path: Path, pool: ImagePool) -> tuple[str, Counter]:
    if not path.is_file():
        return missing("No trace was recorded."), Counter()
    return _trace_events(text(path), condense=condense, image=pool.image, fold_items=True)


def phase_view(base: str, directory: Path, phase: str, label: str, evidence: Path | None,
               pool: ImagePool) -> str:
    """One judging phase: what it was asked, what it was given, how it ran, what it wrote."""
    prompt = directory / f"{phase}_prompt.txt"
    trace = directory / f"{phase}_trace.jsonl"
    verdict = directory / f"{phase}_verdict.json"
    if not prompt.is_file() and not trace.is_file():
        if phase == "attribution":
            return missing(
                "Attribution did not run for this pair. The phase is conditional: it only "
                "follows a comparison that found one version better, so a "
                "no_clear_difference or indeterminate verdict ends the session.")
        return missing("This phase left no files.")
    rendered, tools_used = judge_trace(trace, pool)
    fed = (note("The judge worked in a sandbox holding a copy of the two versions. Every file "
                "below is shown in full in the Evidence tab of this pair.")
           + (file_table(evidence) if evidence else missing("Evidence workspace not found.")))
    asked = block(text(prompt)) if prompt.is_file() else missing("No prompt was recorded.")
    stderr = directory / f"{phase}_stderr.log"
    if stderr.is_file() and (body := text(stderr).strip()):
        asked += f"<details class='technical'><summary>Runner stderr</summary><pre>{esc(body)}</pre></details>"
    reasoning = (trace_tools() + rendered) if trace.is_file() else rendered
    return tabbed(f"{base}-{phase}", [
        ("asked", "Asked", asked),
        ("fed", "Fed", fed),
        ("run", "Reasoning & tools", reasoning),
        ("tools", "Tools", tools_view(tools_used)),
        ("verdict", "Verdict", verdict_view(_load_json(verdict), f"{label} verdict")),
    ], extra="phase")


def agentic_view(base: str, directory: Path, evidence: Path | None, pool: ImagePool) -> str:
    if not directory.is_dir():
        return missing("This method produced nothing for this pair.")
    result = _load_json(directory / "result.json")
    head = ""
    if isinstance(result, dict):
        head = note(f"Model {result.get('model', 'unknown')} · harness "
                    f"{result.get('judge_harness', 'unknown')} · method {result.get('method', 'unknown')}")
    return head + tabbed(f"{base}-ph", [
        ("comparison", "Comparison",
         phase_view(base, directory, "comparison", "Comparison", evidence, pool)),
        ("attribution", "Code attribution",
         phase_view(base, directory, "attribution", "Attribution", evidence, pool)),
    ])


def single_view(base: str, directory: Path, evidence: Path | None) -> str:
    """A1: one model call, no tools, the whole evidence pasted into the prompt."""
    if not directory.is_dir():
        return missing("This method produced nothing for this pair.")
    result = _load_json(directory / "result.json") or {}
    raw = _load_json(directory / "comparison_raw.json")
    comparison = result.get("comparison") if isinstance(result, dict) else None
    prompt = directory / "comparison_prompt.txt"
    asked = (block(text(prompt)) if prompt.is_file() else missing("No prompt was recorded."))
    asked = note("The instruction block below is what the driver sends. The evidence files "
                 "are appended to it verbatim at call time, which is why the token count on "
                 "the Response tab is far larger than this text.") + asked
    fed = (note("Inlined into the single prompt, in full, with no chance to read selectively.")
           + (file_table(evidence) if evidence else missing("Evidence workspace not found.")))
    if isinstance(raw, dict):
        usage = raw.get("usage") if isinstance(raw.get("usage"), dict) else {}
        counted = " · ".join(f"{key.replace('_', ' ')} {value:,}" for key, value in usage.items()
                             if isinstance(value, int))
        response = (note(f"{raw.get('resolved_model', 'unknown model')} · {counted} · "
                         f"{raw.get('wall_clock_seconds', '?')} s · finish {raw.get('finish_reason', '?')}")
                    + block(str(raw.get("response_text", ""))))
    elif isinstance(comparison, dict) and comparison.get("provider_message"):
        response = (note("The provider refused the call, so there is no response text.")
                    + block(str(comparison["provider_message"])))
    else:
        response = missing("No raw response was written.")
    # Asked before, on the page rather than in a footnote: there is no trace tab here
    # because there is no trace. A1 is the harness taken away, so nothing happens between
    # the prompt going out and the answer coming back.
    head = note("One model call, no tools and no extended thinking, so this method has no "
                "reasoning trace and no tool calls to show. Everything it produced is the "
                "Response tab; the reasoning it states for itself is the rationale field "
                "inside that response.")
    return head + tabbed(f"{base}-ph", [
        ("asked", "Asked", asked),
        ("fed", "Fed", fed),
        ("response", "Response", response),
        ("verdict", "Verdict", verdict_view(comparison if isinstance(comparison, dict) else None,
                                            "Parsed verdict")),
    ], extra="phase")


def _aaj_arm(payload: object, base: str) -> str:
    if not isinstance(payload, dict):
        return missing("This version was not scored.")
    rows = []
    for entry in payload.get("judge_stats", []) or []:
        if not isinstance(entry, dict):
            continue
        stats = entry.get("llm_stats", {}) if isinstance(entry.get("llm_stats"), dict) else {}
        reason = _content_text(stats.get("reason", "")) or ""
        good = bool(entry.get("satisfied"))
        rows.append(f"<tr><td class='{'ok' if good else 'no'}'>{'met' if good else 'unmet'}</td>"
                    f"<td>{esc(entry.get('criteria', ''))}</td><td>{esc(reason)}</td></tr>")
    met = sum(1 for entry in payload.get("judge_stats", []) or []
              if isinstance(entry, dict) and entry.get("satisfied"))
    total = len(payload.get("judge_stats", []) or [])
    table = ("<table class='crit'><tr><th>Result</th><th>Criterion</th><th>Reason given</th></tr>"
             + "".join(rows) + "</table>") if rows else missing("No criteria were scored.")
    return tabbed(base, [
        ("criteria", f"Criteria · {met}/{total} met", note(f"{met} of {total} requirements judged met.") + table),
        ("query", "Query", block(str(payload.get("query", "")))),
        ("requirements", "Requirements", block(_pretty(payload.get("requirements")))),
        ("prefs", "Preferences", block(_pretty(payload.get("preferences")))),
    ], extra="phase")


def aaj_view(base: str, directory: Path) -> str:
    """AAJ scores each arm on its own against extracted requirements; there is no pair call."""
    if not directory.is_dir():
        return missing("This method produced nothing for this pair.")
    head = note("This method never sees the two versions together. It extracts requirements "
                "from the task, scores each version against them separately, and the "
                "comparison is whatever the two scores imply.")
    return head + tabbed(f"{base}-ph", [
        ("a", "Version 1", _aaj_arm(_load_json(directory / "a.json"), f"{base}-a")),
        ("b", "Version 2", _aaj_arm(_load_json(directory / "b.json"), f"{base}-b")),
    ])


def _mt_grade(row: dict, turn: str) -> str:
    return (note(f"Winner: {row.get(turn + '_winner', '—')}")
            + "<h4>Prompt</h4>" + block(str(row.get(turn + "_user_prompt", "")))
            + "<h4>Judgment</h4>" + block(str(row.get(turn + "_judgment", ""))))


def mtbench_view(base: str, directory: Path) -> str:
    if not directory.is_dir():
        return missing("This method produced nothing for this pair.")
    pair_rows = _load_jsonl(directory / "gpt-4_pair.jsonl")
    single_rows = _load_jsonl(directory / "gpt-4_single.jsonl")
    entries: list[tuple[str, str, str]] = []
    if pair_rows:
        row = pair_rows[0]
        entries.append(("g1", "Pair grading, order 1", _mt_grade(row, "g1")))
        entries.append(("g2", "Pair grading, order 2", _mt_grade(row, "g2")))
    for index, row in enumerate(single_rows):
        entries.append((f"s{index}", f"Single grade · {row.get('model', index)}",
                        note(f"Score {row.get('score', '—')}")
                        + "<h4>Prompt</h4>" + block(str(row.get("user_prompt", "")))
                        + "<h4>Judgment</h4>" + block(str(row.get("judgment", "")))))
    provenance = _load_json(directory / "fastchat_provenance.json")
    if provenance is not None:
        entries.append(("prov", "Provenance", block(_pretty(provenance))))
    if not entries:
        return missing("This method produced nothing for this pair.")
    head = note("FastChat's own pairwise judge, run in both presentation orders, plus its "
                "single-answer grading of each version.")
    return head + tabbed(f"{base}-ph", entries, extra="phase")


# ------------------------------------------------------------------- per-pair verdict line


def method_verdict(root: Path, method: str, shape: str, feature: str, task_id: str) -> tuple[str, str]:
    directory = root / method / feature / task_id
    if shape in {"agentic", "single"}:
        result = _load_json(directory / SLOT / "result.json")
        comparison = result.get("comparison") if isinstance(result, dict) else None
        value = comparison.get("verdict", "") if isinstance(comparison, dict) else ""
        attribution = _load_json(directory / SLOT / "attribution_verdict.json")
        extra = (f"attribution: {attribution.get('attribution')}"
                 if isinstance(attribution, dict) else "no attribution phase")
        return value, extra
    if shape == "aaj":
        counts = []
        for name in ("a.json", "b.json"):
            payload = _load_json(directory / name)
            stats = payload.get("judge_stats", []) if isinstance(payload, dict) else []
            met = sum(1 for entry in stats if isinstance(entry, dict) and entry.get("satisfied"))
            counts.append(f"{met}/{len(stats)}")
        return "", f"requirements met — version 1 {counts[0]}, version 2 {counts[1]}"
    rows = _load_jsonl(directory / "gpt-4_pair.jsonl")
    if not rows:
        return "", "no pair grading"
    row = rows[0]
    return "", f"order 1 {row.get('g1_winner', '—')}, order 2 {row.get('g2_winner', '—')}"


def summary_table(root: Path, feature: str, task_id: str) -> str:
    rows = []
    for method, label, shape in METHODS:
        value, extra = method_verdict(root, method, shape, feature, task_id)
        rows.append(f"<tr><td class='method'>{esc(label)}</td>"
                    f"<td>{verdict_badge(value) if value else ''}</td>"
                    f"<td class='muted'>{esc(extra)}</td></tr>")
    return ("<table class='summary'><tr><th>Method</th><th>Verdict</th><th>Then what</th></tr>"
            + "".join(rows) + "</table>")


# ---------------------------------------------------------------------------------- build


def evidence_view(base: str, root: Path | None, pool: ImagePool) -> str:
    if root is None:
        return missing("The evidence workspace for this pair was not found on disk.")
    task = root / "version_1" / "task.txt"
    arms = []
    for version, label in (("version_1", "Version 1"), ("version_2", "Version 2")):
        arm = root / version
        artifacts = (artifact_view(arm / "artifacts") if (arm / "artifacts").is_dir()
                     else "<p class='muted'>No captured artifacts.</p>")
        pool.register(artifacts, f"Evidence · {label} · Artifacts")
        trace_path = arm / "raw_trace.jsonl"
        rendered, tools_used = (
            _trace_events(text(trace_path), condense=condense, image=pool.image)
            if trace_path.is_file() else (missing("No trace file."), Counter()))
        pool.register(rendered, f"Evidence · {label} · Trace")
        body = tabbed(f"{base}-{version}", [
            ("trace", "Trace", trace_tools() + rendered),
            ("tools", "Tools", tools_view(tools_used)),
            ("artifacts", "Artifacts", artifacts),
        ])
        arms.append(f"<section class='panel'><h3>{label}</h3>"
                    f"<div data-label='{label}'>{body}</div></section>")
    head = ""
    if task.is_file():
        head = f"<section class='panel'><h3>Task given to both agents</h3>{block(text(task), 'task')}</section>"
    return head + f"<div class='arms'>{''.join(arms)}</div>"


def build(root: Path, manifest_path: Path, output: Path, limit: int | None = None) -> None:
    manifest = json.loads(text(manifest_path))
    entries = manifest["entries"][:limit] if limit else manifest["entries"]
    sections, navigation = [], []
    by_feature: dict[str, list[dict]] = {}
    for entry in entries:
        by_feature.setdefault(entry["feature"], []).append(entry)

    ids: list[str] = []
    for feature in sorted(by_feature):
        buttons = []
        for entry in by_feature[feature]:
            task_id = entry["task_id"]
            pair_id = re.sub(r"[^A-Za-z0-9_.-]", "-", f"{feature}__{task_id}")
            ids.append(pair_id)
            buttons.append(f"<button type='button' class='pair-button' data-pair='{pair_id}'>"
                           f"<span>{esc(task_id)}</span></button>")
            evidence = evidence_root(root, feature, task_id)
            pool = ImagePool()
            methods: list[tuple[str, str, str]] = [
                ("evidence", "Evidence", evidence_view(f"{pair_id}-ev", evidence, pool))
            ]
            for method, label, shape in METHODS:
                base = f"{pair_id}-{method}"
                directory = root / method / feature / task_id
                if shape == "agentic":
                    body = agentic_view(base, directory / SLOT, evidence, pool)
                elif shape == "single":
                    body = single_view(base, directory / SLOT, evidence)
                elif shape == "aaj":
                    body = aaj_view(base, directory)
                else:
                    body = mtbench_view(base, directory)
                methods.append((method, label, body))
            sections.append(
                f"<article id='{pair_id}' class='pair'>"
                f"<div class='nav'><button type='button' class='ghost' onclick='move(-1)'>Previous</button>"
                f"<button type='button' class='ghost' onclick='move(1)'>Next</button>"
                f"<span class='muted'>{esc(feature)}</span></div>"
                f"<h2>{esc(task_id)}</h2>"
                f"<section class='panel'><h3>What the judges concluded</h3>{summary_table(root, feature, task_id)}</section>"
                + tabbed(f"{pair_id}-m", methods, extra="methods") + "</article>"
            )
        navigation.append(f"<div class='group'><h3>{esc(feature)} <span class='group-count'>"
                          f"{len(by_feature[feature])}</span></h3>" + "".join(buttons) + "</div>")

    script = "<script>" + SCRIPT.replace("__IDS__", json.dumps(ids)) + "</script>"
    header = (
        "<header class='header'><h1>Judge trace review</h1>"
        f"<p class='muted'>{len(ids)} pairs, repetition {manifest.get('rep', '?')}, first slot of three. "
        f"Judge model {esc(manifest.get('judge_model', 'unknown'))}. Pick a pair, then switch methods "
        "with the tabs. Nothing on this page leaves the file.</p>"
        "<div class='header-actions'><span class='kbd-hint'><kbd>[</kbd> <kbd>]</kbd> previous and next pair</span></div>"
        "<p class='warn-banner'>The comparison phase is blinded, the attribution phase is not: "
        "attribution is told which version is which build so it can name the code change.</p>"
        "</header>"
    )
    document = (
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        f"<title>Judge trace review</title><style>{STYLE}{EXTRA_STYLE}</style></head><body><div class='shell'>"
        f"{header}<div class='layout'><nav class='sidebar panel'>{''.join(navigation)}</nav>"
        f"<main>{''.join(sections)}</main></div></div>{script}</body></html>"
    )
    if re.search(r'(?i)(?:src|href)=["\']https?://', document):
        raise ValueError("remote resource detected")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(document, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="a judging repetition directory, e.g. judging/rep0")
    parser.add_argument("manifest", type=Path, help="judging/manifest-rep0-pairs.json")
    parser.add_argument("output", type=Path)
    parser.add_argument("--limit", type=int, default=None, help="build only the first N pairs")
    args = parser.parse_args()
    build(args.root, args.manifest, args.output, args.limit)


if __name__ == "__main__":
    main()
