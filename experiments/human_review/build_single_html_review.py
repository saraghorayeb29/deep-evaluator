#!/usr/bin/env python3
"""Collapse an offline review directory into one shareable HTML file."""

# Generator contract: one self-contained reviewer HTML with readable traces and browser-local progress.

from __future__ import annotations

import argparse
import base64
import hashlib
import html
import json
import mimetypes
import re
from collections import Counter
from pathlib import Path

# Tool descriptions come from the benchmark's own api_docs; generate the file with extract_tool_descriptions.py.
_TOOLS_FILE = Path(__file__).with_name("tool_descriptions.json")
TOOL_DESCRIPTIONS: dict[str, str] = (
    json.loads(_TOOLS_FILE.read_text(encoding="utf-8"))["tools"] if _TOOLS_FILE.exists() else {}
)

# Plain-language rendering of the behavioral judge prompt. Same requirements, same
# order, same four verdicts. Only the agent scaffolding is dropped: there is no
# ./evidence directory to list, no raw_trace.jsonl to open, and no JSON to return.
# Written unwrapped so the browser wraps it to the panel instead of breaking
# mid-sentence at the old 80-column boundaries.
REVIEW_INSTRUCTIONS = """You are an impartial reviewer of two anonymized executions of the same task. Work only from the evidence on this page.

The shared task is at the top. Each execution has a Trace tab with the complete run, every tool call and every output, and an Artifacts tab with the files it left behind. Read the task, then go through both executions before you decide anything.

Start by turning the task into a checklist: every action it requests, every answer, every constraint, every artifact, every verification step. Assess each execution on its own against that list. The task is the authority, and whether the task got done is the primary criterion.

Only then compare the two, in this order:

1. task effectiveness
2. trajectory quality
3. grounding and information quality
4. robustness and recovery
5. efficiency, and only where task effectiveness is comparable
6. safety and policy compliance, where relevant

Two of the verdicts are easy to mix up. Pick "No clear difference" when the evidence shows neither execution has a material task-relevant advantage. Pick "Indeterminate" when the evidence isn't enough to compare them at all. The first is a finding, the second is a gap.

The form below asks for your checklist, the verdict, the evidence you relied on, and your reasoning. Cite evidence one item per line, naming the execution and the specific trace event or artifact file. Keep the rationale to 150 words or fewer."""


# Card classes emitted by _trace_events, paired with the label shown in the per-arm filter.
EVENT_TYPES = [
    ("input", "Input"),
    ("agent", "Agent"),
    ("reasoning", "Reasoning"),
    ("tool-call", "Tool call"),
    ("tool-search", "Tool search"),
    ("search-results", "Search results"),
    ("tool-result", "Tool result"),
    ("image-input", "Image input"),
    ("compaction", "Compaction"),
    ("final", "Final answer"),
    ("metadata", "Other"),
]


STYLE = """
:root{font-family:Inter,ui-sans-serif,system-ui,sans-serif;color:#18202a;background:#f5f7fa}*{box-sizing:border-box}body{margin:0}.shell{max-width:1500px;margin:auto;padding:24px}.header{position:sticky;top:0;z-index:5;background:#f5f7faf2;padding:12px 0;border-bottom:1px solid #d9e0e8}.layout{display:grid;grid-template-columns:300px 1fr;gap:20px}.sidebar{position:sticky;top:118px;align-self:start;max-height:calc(100vh - 134px);overflow:auto}.panel{background:#fff;border:1px solid #d9e0e8;border-radius:10px;padding:18px;margin:14px 0}h1,h2,h3{margin-top:0}h1{font-size:1.35rem;margin-bottom:4px}.muted{color:#5f6b79}.pair{display:none}.pair.active{display:block}.task,.artifact-text{white-space:pre-wrap;overflow:auto;max-height:55vh;font-family:ui-monospace,SFMono-Regular,Menlo,monospace;font-size:12px;line-height:1.45;background:#f7f8fa;padding:14px;border-radius:7px}.conversation{max-height:65vh;overflow:auto;background:#f7f8fa;padding:12px;border-radius:8px}.event{background:#fff;border:1px solid #dfe4ea;border-left:4px solid #8793a1;border-radius:7px;padding:10px 12px;margin:8px 0}.event.agent{border-left-color:#175cd3}.event.tool-call{border-left-color:#7a4bd3}.event.tool-search{border-left-color:#aa3f9f;background:#fff8fe}.event.search-results{border-left-color:#257f8f;background:#f7feff}.event.tool-result{border-left-color:#22835a}.event.final{border-left-color:#c66a00;background:#fffaf2}.event.input{border-left-color:#596579;background:#fbfcfd}.event.reasoning{border-left-color:#888;background:#fafafa}.event.metadata{border-left-color:#b7bec7;background:#fcfcfc}.event.compaction{border-left-color:#d97706;background:#fffaf0}.event.image-input{border-left-color:#087f5b;background:#f2fff9}.trace-image{display:block;max-width:100%;max-height:720px;margin:12px auto;border:1px solid #ccd5df}.event-head{display:flex;justify-content:space-between;align-items:flex-start;gap:10px;font-weight:700;margin-bottom:6px}.event pre{white-space:pre-wrap;overflow-wrap:anywhere;margin:0;font:12px/1.45 ui-monospace,SFMono-Regular,Menlo,monospace}.technical summary{cursor:pointer;color:#5f6b79;font-size:12px;margin-top:7px}.arms{display:grid;grid-template-columns:1fr 1fr;gap:14px}.tab-content{display:none}.tab-content.active{display:block}textarea{width:100%;min-height:110px;margin:6px 0 14px;padding:10px;font-size:13px;line-height:1.5;font-family:inherit;border:1px solid #c3ccd6;border-radius:7px}.choice{display:block;padding:5px}.artifact{border-top:1px solid #e3e7ec;padding:10px 0}.artifact img{max-width:100%;max-height:520px}.status{min-height:1.2em;color:#19723a;font-size:.92rem}.status.warn{color:#8a5a00}.nav{display:flex;gap:8px;align-items:center}.field-help{margin:4px 0 8px;color:#52606d;font-size:.92rem;line-height:1.45}
button.primary{background:#175cd3;color:#fff;border:0;border-radius:6px;padding:9px 16px;cursor:pointer;font:inherit}button.primary:hover{background:#1245a8}button.ghost{background:#fff;border:1px solid #c3ccd6;border-radius:6px;padding:8px 14px;cursor:pointer;font:inherit;color:#2b3644}button.ghost:hover{background:#eef3f9}
.header-actions{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin:8px 0 0}.header-actions strong{margin-right:4px}.kbd-hint{font-size:12px;color:#5f6b79;margin-left:auto}kbd{background:#e8edf3;border:1px solid #c3ccd6;border-bottom-width:2px;border-radius:4px;padding:0 4px;font:11px ui-monospace,SFMono-Regular,Menlo,monospace}
.warn-banner{background:#fff4e5;border:1px solid #f0b429;border-radius:8px;padding:10px 14px;margin:10px 0 0;color:#7a4b00;font-size:.92rem}
.list-filter{display:flex;gap:4px;margin-bottom:6px}.list-filter button{flex:1;font-size:12px;font-family:inherit;padding:6px 4px;border:1px solid #d9e0e8;background:#fff;border-radius:6px;cursor:pointer;color:#52606d}.list-filter button.active{background:#175cd3;border-color:#175cd3;color:#fff}
.group h3{display:flex;justify-content:space-between;align-items:baseline;gap:8px;font-size:11px;text-transform:uppercase;letter-spacing:.05em;color:#5f6b79;margin:16px 0 4px}.group-count{font-weight:400;color:#8794a1;letter-spacing:0}
.pair-button{display:flex;justify-content:space-between;gap:8px;width:100%;text-align:left;border:0;background:transparent;padding:6px 9px;border-radius:6px;cursor:pointer;font:12px/1.5 ui-monospace,SFMono-Regular,Menlo,monospace;color:#2b3644}.pair-button:hover,.pair-button.active{background:#e8f0ff;color:#1245a8}.pair-button.done{color:#19723a}.mark{font-weight:700;flex:none}
.tabs{display:flex;gap:6px;margin-bottom:2px}.tabs button{border:1px solid #c3ccd6;background:#fff;border-radius:6px;padding:6px 15px;cursor:pointer;font:inherit;color:#2b3644}.tabs button.active{background:#18202a;border-color:#18202a;color:#fff}
.trace-tools{display:flex;flex-wrap:wrap;gap:6px;align-items:center;margin:10px 0 4px}.trace-search,.trace-type{font-size:12px;font-family:inherit;padding:5px 7px;border:1px solid #c3ccd6;border-radius:6px;background:#fff}.trace-search{flex:1;min-width:96px}.trace-count{font-size:11px;color:#5f6b79}.trace-only{font-size:11px;color:#5f6b79;display:flex;align-items:center;gap:3px;cursor:pointer;white-space:nowrap}
.trace-nav{flex:none;border:1px solid #c3ccd6;background:#fff;border-radius:6px;font-size:12px;font-family:inherit;padding:4px 9px;cursor:pointer;color:#2b3644}.trace-nav:hover:not(:disabled){background:#e8f0ff;border-color:#175cd3}.trace-nav:disabled{opacity:.35;cursor:default}
::highlight(trace-hit){background-color:#ffe08a;color:#18202a}::highlight(trace-hit-current){background-color:#e8590c;color:#fff}
mark.hit{background:#ffe08a;color:inherit;border-radius:2px}mark.hit.current{background:#e8590c;color:#fff}
.cite{flex:none;border:1px solid #c3ccd6;background:#fff;color:#52606d;border-radius:5px;font-size:11px;font-family:inherit;padding:2px 8px;cursor:pointer;opacity:.5}.event:hover .cite,.cite:focus{opacity:1}.cite:hover{background:#e8f0ff;border-color:#175cd3;color:#1245a8}
.event-sub{font:12px/1.45 ui-monospace,SFMono-Regular,Menlo,monospace;color:#52606d;margin:-2px 0 7px;overflow-wrap:anywhere}
details.long > summary{cursor:pointer;color:#175cd3;font-size:12px;font-weight:600}details.long[open] > summary{margin-bottom:7px}
.tool-list{max-height:65vh;overflow:auto;background:#f7f8fa;padding:12px;border-radius:8px}.tool-list table{border-collapse:collapse;width:100%;font-size:12px;background:#fff;border:1px solid #dfe4ea;border-radius:7px}.tool-list caption{text-align:left;font-size:11px;text-transform:uppercase;letter-spacing:.05em;color:#5f6b79;margin:12px 0 4px}.tool-list th,.tool-list td{text-align:left;padding:6px 9px;border-bottom:1px solid #eceff3;vertical-align:top}.tool-list tr:last-child td{border-bottom:0}.tool-list th{font-size:11px;text-transform:uppercase;letter-spacing:.05em;color:#5f6b79;font-weight:600}.tool-list td.name{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;white-space:nowrap}.tool-list td.count{text-align:right;color:#5f6b79;white-space:nowrap}.tool-list .undocumented{color:#8794a1}
.judge-prompt{margin:0 0 16px;border:1px solid #ccd5df;border-radius:7px;background:#f7fafc}.judge-prompt summary{padding:12px;font-weight:700;cursor:pointer}.judge-prompt pre{margin:0;padding:14px;border-top:1px solid #ccd5df;white-space:pre-wrap;font-family:inherit;line-height:1.48}
fieldset{border:1px solid #dfe4ea;border-radius:7px;margin:0 0 14px;padding:8px 14px 12px}legend{font-weight:700;padding:0 4px}.review-panel label{font-weight:600}
.submit-panel{border-color:#175cd3}.jump{font:12px ui-monospace,SFMono-Regular,Menlo,monospace;margin:0 6px 6px 0;border:1px solid #c3ccd6;background:#fff;border-radius:5px;padding:4px 8px;cursor:pointer}.jump:hover{background:#e8f0ff;border-color:#175cd3}
@media(max-width:900px){.layout,.arms{grid-template-columns:1fr}.sidebar{position:static;max-height:none}}
"""


# The reviewer-facing behaviour. Kept as a raw string with __TOKEN__ placeholders rather
# than an f-string: brace doubling and backslash doubling inside an f-string is what
# produced the earlier bug where evidence_cited was split on a literal "\n" and exported
# as one glued line. In here, \n means \n.
SCRIPT = r"""
const EDITION = __EDITION__;
const ids = __IDS__;
const reviewer = EDITION.reviewer;
const storageKey = 'deep-evaluator-' + reviewer.replaceAll(' ', '-').toLowerCase();
const draftKey = storageKey + '-drafts';
const flagKey = storageKey + '-instructions';

/* ---- storage, guarded so an unavailable localStorage degrades instead of blanking the page ---- */
let storageOk = true;
function warnStorage() {
  storageOk = false;
  const banner = document.getElementById('storage-warning');
  if (banner) banner.hidden = false;
}
function readStore(key) {
  try {
    return JSON.parse(localStorage.getItem(key) || '{}');
  } catch (err) {
    warnStorage();
    return {};
  }
}
function writeStore(key, value) {
  try {
    localStorage.setItem(key, JSON.stringify(value));
    return true;
  } catch (err) {
    warnStorage();
    return false;
  }
}

let reviews = readStore(storageKey);
let drafts = readStore(draftKey);
let current = 0;
let listFilter = 'all';
let instructionsOpen = false;
try { instructionsOpen = localStorage.getItem(flagKey) === '1'; } catch (err) { /* guarded above */ }

/* ---- form state ---- */
function readForm(id) {
  const picked = document.querySelector('input[name="' + id + '-verdict"]:checked');
  return {
    task_checklist: document.getElementById(id + '-checklist').value,
    verdict: picked ? picked.value : '',
    evidence: document.getElementById(id + '-evidence').value,
    rationale: document.getElementById(id + '-rationale').value
  };
}
function writeForm(id, state) {
  document.getElementById(id + '-checklist').value = state.task_checklist;
  document.getElementById(id + '-evidence').value = state.evidence;
  document.getElementById(id + '-rationale').value = state.rationale;
  document.querySelectorAll('input[name="' + id + '-verdict"]').forEach(x => {
    x.checked = state.verdict === x.value;
  });
}
function savedAsForm(id) {
  const r = reviews[id];
  if (!r) return null;
  return {
    task_checklist: r.task_checklist || '',
    verdict: r.verdict || '',
    evidence: (r.evidence_cited || []).join('\n'),
    rationale: r.rationale || ''
  };
}
function isBlank(state) {
  return !state.task_checklist.trim() && !state.verdict && !state.evidence.trim() && !state.rationale.trim();
}
function matchesSaved(id, state) {
  const saved = savedAsForm(id);
  if (!saved) return false;
  return saved.task_checklist === state.task_checklist && saved.verdict === state.verdict
    && saved.evidence === state.evidence && saved.rationale === state.rationale;
}
function setStatus(id, message, warn) {
  const node = document.getElementById(id + '-status');
  node.textContent = message;
  node.classList.toggle('warn', !!warn);
}
/* Never claim something was stored when the browser refused to store it. */
function showStatus(id, dirty) {
  if (dirty) {
    setStatus(id, storageOk
      ? 'Unsaved changes, kept as a draft in this browser.'
      : 'Unsaved changes, and this browser is not storing them. Do not close the tab.', true);
  } else if (reviews[id]) {
    setStatus(id, storageOk
      ? 'Saved in this browser.'
      : 'Saved on this page only, because this browser is not storing progress.', !storageOk);
  } else {
    setStatus(id, '');
  }
}

/* ---- drafts: everything typed survives navigation and reloads, saved or not ---- */
let draftTimer = null;
let pendingId = null;
function commitDraft(id) {
  const state = readForm(id);
  if (isBlank(state) || matchesSaved(id, state)) { delete drafts[id]; } else { drafts[id] = state; }
  writeStore(draftKey, drafts);
  refresh();
}
function flushDraft() {
  if (!pendingId) return;
  clearTimeout(draftTimer);
  const id = pendingId;
  pendingId = null;
  commitDraft(id);
}
function touch(id) {
  if (pendingId && pendingId !== id) flushDraft();
  const state = readForm(id);
  showStatus(id, !(isBlank(state) || matchesSaved(id, state)));
  pendingId = id;
  clearTimeout(draftTimer);
  draftTimer = setTimeout(() => { pendingId = null; commitDraft(id); }, 300);
}
window.addEventListener('beforeunload', flushDraft);

function restore(id) {
  const draft = drafts[id];
  const state = draft || savedAsForm(id) || { task_checklist: '', verdict: '', evidence: '', rationale: '' };
  writeForm(id, state);
  showStatus(id, !!draft);
}

function saveReview(id) {
  const state = readForm(id);
  if (!state.verdict || !state.evidence.trim() || !state.rationale.trim()) {
    setStatus(id, 'Add a judgment, at least one evidence citation, and a rationale before saving.', true);
    return;
  }
  reviews[id] = {
    schema: 'human-trace-review-v2',
    reviewer: reviewer,
    package_manifest_sha256: EDITION.package_manifest_sha256,
    pair_id: id,
    task_checklist: state.task_checklist.trim(),
    verdict: state.verdict,
    evidence_cited: state.evidence.split(/\n+/).map(s => s.trim()).filter(Boolean),
    rationale: state.rationale.trim(),
    completed_at: new Date().toISOString()
  };
  delete drafts[id];
  if (pendingId === id) { clearTimeout(draftTimer); pendingId = null; }
  writeStore(storageKey, reviews);
  writeStore(draftKey, drafts);
  showStatus(id, false);
  refresh();
}

/* ---- navigation ---- */
function show(id) {
  flushDraft();
  document.querySelectorAll('.pair').forEach(x => x.classList.remove('active'));
  document.querySelectorAll('.pair-button').forEach(x => x.classList.toggle('active', x.dataset.pair === id));
  const pair = document.getElementById(id);
  pair.classList.add('active');
  current = ids.indexOf(id);
  history.replaceState(null, '', '#' + id);
  const notes = pair.querySelector('.judge-prompt');
  if (notes) notes.open = instructionsOpen;
  restore(id);
  /* Inlined images settle after layout, so a trace can otherwise open scrolled past its
     first events. Start every arm at the top of the run, then let a live search jump. */
  pair.querySelectorAll('.conversation').forEach(x => { x.scrollTop = 0; });
  pair.querySelectorAll('.trace-tools').forEach(applyFilter);
  window.scrollTo(0, 0);
}
function move(n) {
  show(ids[(current + n + ids.length) % ids.length]);
}
function tab(button, pairId, arm, name) {
  document.querySelectorAll('[id^="' + pairId + '-' + arm + '-"]').forEach(x => x.classList.remove('active'));
  document.getElementById(pairId + '-' + arm + '-' + name).classList.add('active');
  Array.from(button.parentElement.children).forEach(b => b.classList.toggle('active', b === button));
}
document.addEventListener('keydown', e => {
  if (e.key === 'Enter' && e.target.classList.contains('trace-search')) {
    e.preventDefault();
    const tools = e.target.closest('.trace-tools');
    /* Enter during the debounce means the reviewer is ahead of us: search now, then jump. */
    if (timers.has(tools)) { clearTimeout(timers.get(tools)); timers.delete(tools); applyFilter(tools); }
    else { step(tools, e.shiftKey ? -1 : 1); }
    return;
  }
  if (e.metaKey || e.ctrlKey || e.altKey) return;
  const node = e.target;
  if (node.isContentEditable) return;
  const tag = node.tagName;
  if (tag === 'TEXTAREA' || tag === 'INPUT' || tag === 'SELECT') return;
  if (e.key === '[') { move(-1); } else if (e.key === ']') { move(1); }
});

/* ---- per-arm trace search, scoped to one execution so it never scans the whole document ----
   Event bodies here reach 1,000,000+ characters, so hiding non-matching cards only shrinks the
   haystack. Every occurrence is wrapped in a mark and the reviewer steps through them. */
const HIT_BUDGET = 400;
/* Inserting <mark> elements into a megabyte-long <pre> costs ~600ms of reflow per keystroke on
   the heaviest traces here, and the same again to clear. Range highlighting leaves the DOM
   untouched and measures at 0ms. Older browsers fall back to the marks and pay the reflow. */
const HIGHLIGHTS = !!(window.CSS && CSS.highlights && window.Highlight);
const plain = new WeakMap();      /* node -> its text before any marks were inserted */
const lowered = new WeakMap();    /* card -> lowercased text, so a keystroke never re-lowercases a megabyte */
const hits = new WeakMap();       /* toolbar -> {marks, index, capped} */
const timers = new WeakMap();     /* toolbar -> pending debounce, kept per arm so two arms do not cancel each other */

function original(node) {
  if (!plain.has(node)) plain.set(node, node.textContent);
  return plain.get(node);
}
function haystack(card) {
  /* Marking preserves textContent exactly, so this stays valid once cached. */
  if (!lowered.has(card)) lowered.set(card, card.textContent.toLowerCase());
  return lowered.get(card);
}
function markable(card) {
  /* The card's own content. A body over the collapse threshold sits inside details.long but
     is still the primary text of the event, so it is searched on every query, open or not. */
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
  /* Open a collapsed section so the hit inside it can be seen, and tag it so the next query
     puts it back. Sections the reviewer opened themselves carry no tag and stay open. */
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
  /* The highlight registry is per document, so every arm's hits are painted together. */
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
  const query = tools.querySelector('.trace-search').value.trim().toLowerCase();
  const type = tools.querySelector('.trace-type').value;
  /* Hiding the misses is off by default: it costs a reflow of the whole arm and, worse, it
     hides where in the run a hit falls, which is half of what the reviewer is judging. */
  const only = tools.querySelector('.trace-matches-only').checked;
  const cards = conversation.querySelectorAll(':scope > .event');
  const state = { marks: [], index: -1, capped: false, cards: 0 };
  let budget = HIT_BUDGET;
  /* Reopen nothing the reviewer did not open themselves. */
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
    /* Expanding the complete original event lays out its whole JSON, so only do it when the
       hit is nowhere else in the card and the count would otherwise point at nothing. */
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

/* ---- citing an event straight into the evidence box ---- */
function citeEvent(button) {
  const card = button.closest('.event');
  const wrapper = button.closest('.tab-content');
  if (!card || !wrapper) return;
  const reference = wrapper.dataset.label + ' · source line ' + card.dataset.sourceLine;
  const box = document.getElementById(wrapper.dataset.pair + '-evidence');
  const lines = box.value.split('\n').map(s => s.trim()).filter(Boolean);
  if (!lines.includes(reference)) lines.push(reference);
  box.value = lines.join('\n');
  touch(wrapper.dataset.pair);
  button.textContent = 'Cited';
  setTimeout(() => { button.textContent = 'Cite'; }, 900);
}

/* ---- progress, sidebar, submit panel ---- */
function refresh() {
  const done = ids.filter(id => reviews[id]).length;
  document.getElementById('progress').textContent = done + ' of ' + ids.length + ' completed';
  document.querySelectorAll('.pair-button').forEach(button => {
    const id = button.dataset.pair;
    const saved = !!reviews[id];
    const draft = !saved && !!drafts[id];
    button.querySelector('.mark').textContent = saved ? '✓' : (draft ? '●' : '');
    button.classList.toggle('done', saved);
    const keep = listFilter === 'all' || (listFilter === 'done' && saved) || (listFilter === 'todo' && !saved);
    button.hidden = !keep;
  });
  document.querySelectorAll('.group').forEach(group => {
    const buttons = Array.from(group.querySelectorAll('.pair-button'));
    group.querySelector('.group-count').textContent =
      buttons.filter(b => reviews[b.dataset.pair]).length + '/' + buttons.length;
  });
  renderSubmit();
}
function renderSubmit() {
  const missing = ids.filter(id => !reviews[id]);
  document.getElementById('submit-count').textContent =
    (ids.length - missing.length) + ' of ' + ids.length + ' pairs saved';
  const box = document.getElementById('submit-missing');
  if (!missing.length) {
    box.innerHTML = '<p class="status">Every pair is saved. Download the file and send it back.</p>';
    return;
  }
  box.innerHTML = '<p class="muted">Still open (' + missing.length + '), a dot marks a started draft:</p>'
    + missing.map(id => '<button type="button" class="jump" data-pair="' + id + '">' + id + (drafts[id] ? ' ●' : '') + '</button>').join('');
}

/* ---- export and import ---- */
function downloadAll() {
  flushDraft();
  const completed = ids.filter(id => reviews[id]).map(id => reviews[id]);
  if (!completed.length) { alert('No completed reviews to download yet.'); return; }
  const bundle = {
    schema: 'human-trace-review-bundle-v2',
    reviewer: reviewer,
    package_manifest_sha256: EDITION.package_manifest_sha256,
    completed: completed.length,
    total_pairs: ids.length,
    reviews: completed,
    drafts: drafts,
    exported_at: new Date().toISOString()
  };
  const blob = new Blob([JSON.stringify(bundle, null, 2) + '\n'], { type: 'application/json' });
  const link = document.createElement('a');
  link.href = URL.createObjectURL(blob);
  link.download = reviewer.replaceAll(' ', '-') + '-completed-reviews.json';
  link.click();
  URL.revokeObjectURL(link.href);
}
function importProgress(file) {
  const target = new FileReader();
  target.onload = () => {
    let data;
    try { data = JSON.parse(target.result); } catch (err) { alert('That file is not valid JSON.'); return; }
    if (!data || !Array.isArray(data.reviews)) {
      alert('That does not look like a Deep Evaluator progress file.');
      return;
    }
    if (data.reviewer !== reviewer) {
      alert('That progress file belongs to ' + (data.reviewer || 'an unknown reviewer') + '.\n\nThis page is the ' + reviewer
        + ' edition. The two editions show the executions in opposite orders, so loading it here would record the verdicts the wrong way round. Open it in the matching edition instead.');
      return;
    }
    if (data.package_manifest_sha256 && data.package_manifest_sha256 !== EDITION.package_manifest_sha256
      && !confirm('This progress file came from a different build of the review package. Load it anyway?')) {
      return;
    }
    const incoming = {};
    data.reviews.forEach(row => {
      if (!row || !ids.includes(row.pair_id)) return;
      if (typeof row.evidence_cited === 'string') {
        row.evidence_cited = row.evidence_cited.split(/\n+/).map(s => s.trim()).filter(Boolean);
      }
      incoming[row.pair_id] = row;
    });
    const keys = Object.keys(incoming);
    const replaced = keys.filter(id => reviews[id]).length;
    if (!keys.length) { alert('That file has no reviews for pairs in this package.'); return; }
    if (!confirm('Load ' + keys.length + ' saved review(s)?\n\n' + replaced + ' pair(s) already saved on this page will be replaced.')) return;
    Object.assign(reviews, incoming);
    if (data.drafts && typeof data.drafts === 'object') {
      Object.keys(data.drafts).forEach(id => { if (ids.includes(id)) drafts[id] = data.drafts[id]; });
    }
    writeStore(storageKey, reviews);
    writeStore(draftKey, drafts);
    restore(ids[current]);
    refresh();
    alert('Loaded. ' + ids.filter(id => reviews[id]).length + ' of ' + ids.length + ' pairs are now saved on this page.');
  };
  target.readAsText(file);
}

/* ---- wiring ---- */
document.addEventListener('input', e => {
  /* Only typing is debounced; the select and the checkbox are handled on change. */
  if (e.target.classList.contains('trace-search')) { queueFilter(e.target.closest('.trace-tools')); return; }
  const pair = e.target.closest('.pair');
  if (pair && e.target.matches('textarea')) touch(pair.id);
});
document.addEventListener('change', e => {
  const tools = e.target.closest('.trace-tools');
  if (tools) { applyFilter(tools); return; }
  const pair = e.target.closest('.pair');
  if (pair && e.target.matches('input[type=radio]')) touch(pair.id);
});
document.addEventListener('click', e => {
  const nav = e.target.closest('.trace-nav');
  if (nav) { step(nav.closest('.trace-tools'), Number(nav.dataset.step)); return; }
  const cite = e.target.closest('.cite');
  if (cite) { citeEvent(cite); return; }
  const jump = e.target.closest('.jump, .pair-button');
  if (jump) { show(jump.dataset.pair); return; }
  const filter = e.target.closest('.list-filter button');
  if (filter) {
    listFilter = filter.dataset.filter;
    document.querySelectorAll('.list-filter button').forEach(b => b.classList.toggle('active', b === filter));
    refresh();
  }
});
document.addEventListener('toggle', e => {
  if (e.target.classList && e.target.classList.contains('judge-prompt')) {
    instructionsOpen = e.target.open;
    try { localStorage.setItem(flagKey, instructionsOpen ? '1' : '0'); } catch (err) { /* guarded above */ }
  }
}, true);
document.getElementById('import-file').addEventListener('change', e => {
  if (e.target.files && e.target.files[0]) importProgress(e.target.files[0]);
  e.target.value = '';
});

refresh();
const requested = location.hash.slice(1);
show(ids.includes(requested) ? requested : ids[0]);
"""


def text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def strip_html(source: str) -> str:
    source = re.sub(r"<script\b[^>]*>.*?</script>", "", source, flags=re.I | re.S)
    source = re.sub(r"<style\b[^>]*>.*?</style>", "", source, flags=re.I | re.S)
    source = re.sub(r"<[^>]+>", "", source)
    return html.unescape(source).strip()


def reviewer_name(source: Path) -> str:
    """Read the edition identity from the source package.

    Verdicts are presentation-relative and the two editions present opposite orders, so a
    wrong identity here silently inverts the agreement analysis. Refuse to guess.
    """
    body = strip_html(text(source / "index.html"))
    found = [name for name in ("Reviewer 1", "Reviewer 2") if name in body]
    if len(found) != 1:
        raise ValueError(f"reviewer identity is ambiguous in {source / 'index.html'}: {found or 'no marker found'}")
    return found[0]


def artifact_view(root: Path) -> str:
    chunks = []
    for path in sorted(p for p in root.rglob("*") if p.is_file() and p.name != "index.html"):
        rel = path.relative_to(root).as_posix()
        raw = path.read_bytes()
        mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        heading = f"<h4>{html.escape(rel)} <span class='muted'>({len(raw)} bytes)</span></h4>"
        if mime.startswith("image/"):
            payload = base64.b64encode(raw).decode("ascii")
            body = f'<img src="data:{mime};base64,{payload}" alt="{html.escape(rel)}">'
        else:
            try:
                decoded = raw.decode("utf-8")
            except UnicodeDecodeError:
                body = "<p class='muted'>Binary artifact included in the source package; no inline preview.</p>"
            else:
                body = f"<pre class='artifact-text'>{html.escape(decoded)}</pre>"
        chunks.append(f"<div class='artifact'>{heading}{body}</div>")
    return "".join(chunks) or "<p class='muted'>No captured artifacts.</p>"


def _content_text(value: object) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "\n".join(part for item in value if (part := _content_text(item)))
    if isinstance(value, dict):
        if isinstance(value.get("text"), str):
            return value["text"]
        for key in ("message", "content", "output", "result", "summary"):
            if key in value and (part := _content_text(value[key])):
                return part
    return ""


def _pretty(value: object) -> str:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return value
    return json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True)


# Leading binaries seen across the cohort, glossed so a reviewer can tell what kind of thing
# a command is without parsing it. Anything unlisted is named rather than guessed at.
SHELL_GLOSS = {
    "awk": "Filter text",
    "bash": "Shell command",
    "cat": "Print a file",
    "chmod": "Change file permissions",
    "command": "Check whether a command exists",
    "cp": "Copy files",
    "curl": "Fetch a URL",
    "diff": "Compare files",
    "du": "Measure disk usage",
    "echo": "Print text",
    "env": "Show or set environment variables",
    "find": "Find files",
    "git": "Run git",
    "grep": "Search files",
    "head": "Print the start of a file",
    "jq": "Query JSON",
    "ls": "List a directory",
    "mkdir": "Create a directory",
    "mv": "Move files",
    "nl": "Print a file with line numbers",
    "open": "Open a file with its default application",
    "pip": "Manage Python packages",
    "pip3": "Manage Python packages",
    "printf": "Print text",
    "pvbatch": "Run ParaView in batch",
    "pvpython": "Run ParaView's Python",
    "python": "Run Python",
    "python3": "Run Python",
    "pwd": "Print the working directory",
    "rg": "Search files",
    "rm": "Delete files",
    "sed": "Print or edit file lines",
    "sh": "Shell command",
    "sort": "Sort lines",
    "stat": "Show file details",
    "tail": "Print the end of a file",
    "tee": "Write output to a file and the screen",
    "test": "Test a condition",
    "touch": "Create an empty file",
    "type": "Locate a program",
    "wc": "Count lines",
    "which": "Locate a program",
    "xargs": "Run a command over a list",
    "zsh": "Shell command",
}

# Shell bookkeeping that says nothing about what the command does. Skipped when picking the
# verb, so "set -euo pipefail; python3 run.py" reads as one Python run rather than two steps.
_SCAFFOLD = {"set", "cd", "export", "true", "false", ":", "do", "done", "then", "fi",
             "else", "elif", "esac", "shift", "unset", "local", "eval", "exit", "return"}

# Keywords that wrap a whole block. Glossed as the block they are, rather than having the
# statements inside them counted as separate commands.
_BLOCK = {
    "for": "Loop over a list",
    "while": "Loop while a condition holds",
    "until": "Loop until a condition holds",
    "if": "Conditional check",
    "case": "Branch on a value",
}

_ASSIGNMENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=")
_STATEMENT_BREAK = re.compile(r"[;\n]+|&&|\|\|")
# A heredoc marker means the rest of the script is data, not further statements.
_HEREDOC = re.compile(r"<<-?\s*['\"]?\w+['\"]?")

# Codex patch envelopes. "Move to" is the one header that does not carry the word File.
_PATCH_HEADER = re.compile(r"^\*\*\* (Add File|Update File|Delete File|Move to): (.+)$", re.M)
_PATCH_VERB = {"Add File": "Add file", "Update File": "Update file", "Delete File": "Delete file", "Move to": "Move to"}


def _patch_summary(patch: str) -> str:
    """Name the files a Codex patch writes, read straight off its headers."""
    headers = _PATCH_HEADER.findall(patch)
    if not headers:
        return ""
    named = ", ".join(f"{_PATCH_VERB[kind]} {name.strip()}" for kind, name in headers[:3])
    if len(headers) > 3:
        named += f", and {len(headers) - 3} more"
    added = sum(1 for line in patch.splitlines() if line[:1] == "+" and line[:3] != "+++")
    return f"{named} ({added} line{'' if added == 1 else 's'})" if added else named


def _clip(text: str, limit: int = 100) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def _verb(statement: str) -> str:
    """The program a shell statement runs, with assignment and substitution peeled off.

    `out=$(python3 -c …)` runs Python, and reading the raw first token would call it
    `out=$(python3`, which is the kind of thing that made these summaries useless.
    """
    token = statement.strip().split(None, 1)[0] if statement.strip() else ""
    if _ASSIGNMENT.match(token):
        token = token.split("=", 1)[1]
    return token.lstrip("\"'$(`{").rsplit("/", 1)[-1]


def _statements(script: str) -> list[str]:
    marker = _HEREDOC.search(script)
    head = script[: marker.start()] if marker else script
    return [part for chunk in _STATEMENT_BREAK.split(head) if (part := chunk.strip())]


def _describe_command(script: str) -> str:
    script = script.strip()
    if not script:
        return ""
    if "*** Begin Patch" in script[:400] and (summary := _patch_summary(script)):
        return summary
    steps = [step for step in _statements(script) if _verb(step) not in _SCAFFOLD]
    if not steps:
        return _clip(script.splitlines()[0])
    verb = _verb(steps[0])
    if verb in _BLOCK:
        return f"{_BLOCK[verb]} · {_clip(steps[0])}"
    # Glossing a chain by its first step mislabels the whole line: "pwd; rg …" is not a
    # pwd. Say how many steps there are and show the chain instead.
    if len(steps) > 1:
        return f"{len(steps)} commands · {_clip('; '.join(steps))}"
    shown = _clip(steps[0])
    # A heredoc means the real work is the script fed in on stdin, and the command line on
    # its own says nothing about how much of it there is.
    if _HEREDOC.search(script) and (fed := max(len(script.splitlines()) - 2, 0)):
        shown += f" ({fed}-line inline script)"
    if gloss := SHELL_GLOSS.get(verb):
        return f"{gloss} · {shown}"
    # An unlisted program: name it rather than invent a purpose for it.
    rest = shown[len(verb):].strip() if shown.startswith(verb) else shown
    return f"Run {verb}" + (f" · {rest}" if rest else "")


def shell_summary(arguments: object) -> str:
    """One literal line saying what a shell invocation does.

    Rule-based on purpose. These sit beside the evidence a reviewer is grading, so a
    generated reading of what the agent was *trying* to do would be a thumb on the scale.
    Everything here is read off the command itself.
    """
    payload = arguments
    if isinstance(payload, str):
        try:
            payload = json.loads(payload)
        except json.JSONDecodeError:
            return _describe_command(payload)  # a bare apply_patch envelope
    command = payload.get("command", payload.get("cmd", "")) if isinstance(payload, dict) else payload
    if isinstance(command, str):
        parts = [command]
    elif isinstance(command, list):
        parts = [str(item) for item in command]
    else:
        return ""
    if not parts:
        return ""
    # zsh -lc "<script>" and friends put the whole command in the last element.
    if len(parts) > 1 and parts[0].rsplit("/", 1)[-1] in {"bash", "sh", "zsh"} and parts[1].startswith("-"):
        return _describe_command(parts[-1])
    if len(parts) > 1 and parts[0].rsplit("/", 1)[-1] == "apply_patch":
        return _describe_command(parts[-1])
    return _describe_command(" ".join(parts))


# Bodies past this many characters open collapsed. 120 of the cohort's 17,120 events clear
# it, and between them they hold 84% of all trace text: session metadata, the developer
# preamble, and a handful of million-character inputs. Everything else renders as before.
COLLAPSE_OVER = 10_000

# Tools whose arguments are a command rather than a parameter object.
COMMAND_TOOLS = {"shell", "exec_command", "apply_patch"}

# Codex logs each assistant message, user message and reasoning summary twice: once as the
# streamed event_msg its terminal printed, once as the canonical response_item that went
# back to the model. Same text, usually one line apart. Rendering both showed reviewers
# every final answer twice, so the pair is folded into a single card that keeps both
# envelopes. 423 of the cohort's 17,120 records are one of these echoes.
_STREAMED_ECHO = {"agent_message": "message", "user_message": "message", "agent_reasoning": "reasoning"}


def _image_urls(value: object) -> list[str]:
    """Data URLs carried by a tool result.

    A judge that opens a picture gets it back as a function_call_output whose output is a
    list of input_image parts, rather than as the user-role image message an agent sees.
    """
    found: list[str] = []
    if isinstance(value, list):
        for item in value:
            found.extend(_image_urls(item))
    elif isinstance(value, dict):
        if value.get("type") == "input_image" and isinstance(value.get("image_url"), str):
            found.append(value["image_url"])
        else:
            for nested in value.values():
                found.extend(_image_urls(nested))
    return found


def _echo_text(payload: dict) -> str:
    for key in ("message", "content", "summary", "text"):
        if key in payload and (found := _content_text(payload[key]).strip()):
            return found
    return ""


def _fold_streamed_echoes(records: list[tuple[int, str, object, dict]], items=False) -> dict[int, int]:
    """Pair each canonical record with the streamed echo of it, by index.

    Matching is on the text itself, not on the timestamp: the two envelopes are written by
    different parts of the runner and their clocks do not always agree to the millisecond.

    ``items`` additionally folds ``item_completed`` events, which newer runner builds write
    alongside the canonical record and which carry a second copy of every command's output.
    Those match on the id rather than on the text. Off by default, so the human review
    build, whose traces predate them, renders exactly as before.
    """
    partner: dict[int, int] = {}
    if items:
        canonical: dict[str, int] = {}
        for index, (_, _, envelope, payload) in enumerate(records):
            if not isinstance(envelope, dict) or str(envelope.get("type")) != "response_item":
                continue
            # A command's id names two records, the call and its output. The output is the
            # one worth keeping the echo's envelope against, so it wins the slot.
            for key in ("call_id", "id"):
                if (found := payload.get(key)):
                    if str(found) not in canonical or str(payload.get("type", "")).endswith("_output"):
                        canonical[str(found)] = index
        for index, (_, _, envelope, payload) in enumerate(records):
            if not isinstance(envelope, dict) or str(envelope.get("type")) != "event_msg":
                continue
            if str(payload.get("type")) != "item_completed" or not isinstance(payload.get("item"), dict):
                continue
            twin = canonical.get(str(payload["item"].get("id")))
            if twin is not None and twin not in partner:
                partner[twin] = index
    for index, (_, _, envelope, payload) in enumerate(records):
        if not isinstance(envelope, dict) or str(envelope.get("type")) != "event_msg":
            continue
        wanted = _STREAMED_ECHO.get(str(payload.get("type")))
        if not wanted or not (spoken := _echo_text(payload)):
            continue
        nearby = list(range(index + 1, min(index + 4, len(records)))) + list(range(max(0, index - 3), index))
        for other in nearby:
            if other in partner:
                continue
            _, _, twin, twin_payload = records[other]
            if not isinstance(twin, dict) or str(twin.get("type")) != "response_item":
                continue
            if str(twin_payload.get("type")) == wanted and _echo_text(twin_payload) == spoken:
                partner[other] = index
                break
    return partner


def _trace_events(raw: str, clip=None, condense=None, image=None, fold_items=False) -> tuple[str, Counter]:
    """Render one trace as event cards.

    ``clip`` is an optional hook used by the judge-trace report, where a judge spends most
    of its run reading evidence files that are already shown in full elsewhere on the page.
    It is called as ``clip(tool_name, body)`` for tool-result cards only and returns either
    ``None`` to keep the body whole, or ``(shortened_body, note)``. When it shortens a body
    the complete original event is replaced by the note, since leaving the untouched JSON in
    the technical block would put the full text back on the page. Default off: the human
    review build passes no hook and renders exactly as before.

    Three further options, off by default for the same reason, serve the same report, which
    puts five methods and the evidence they read on one page and cannot afford to write the
    same megabyte three times: ``condense(envelope)`` rewrites an event's envelope before it
    is dumped into the complete-original block, which otherwise repeats the body verbatim;
    ``image(data_url)`` returns replacement HTML for one inline image, or ``None`` for the
    usual ``<img>``; ``fold_items`` folds the ``item_completed`` echoes as well.
    """
    records: list[tuple[int, str, object, dict]] = []
    for number, line in enumerate(raw.splitlines(), 1):
        try:
            envelope = json.loads(line)
        except json.JSONDecodeError:
            records.append((number, line, None, {}))
            continue
        payload = envelope.get("payload") if isinstance(envelope.get("payload"), dict) else envelope
        records.append((number, line, envelope, payload))
    partner = _fold_streamed_echoes(records, items=fold_items)
    echoes = set(partner.values())

    cards: list[str] = []
    pending_calls: dict[str, str] = {}
    tools_used: Counter = Counter()
    for index, (number, line, envelope, payload) in enumerate(records):
        if index in echoes:
            continue
        if not isinstance(envelope, dict):
            cards.append(f"<div class='event metadata' data-source-line='{number}'><div class='event-head'><span>Unparsed trace record</span><button type='button' class='cite'>Cite</button></div><pre>{html.escape(line)}</pre></div>")
            continue
        outer_type = str(envelope.get("type", "trace_event"))
        kind = str(payload.get("type", outer_type))
        role = str(payload.get("role", ""))
        card_class = "metadata"
        title = f"Trace event · {kind}"
        body = ""
        visual_extra = ""
        tool_name = ""
        subtitle = ""
        if kind == "tool_search_call":
            arguments = payload.get("arguments", {})
            query = arguments.get("query", "") if isinstance(arguments, dict) else _content_text(arguments)
            title = "Tool search"
            card_class = "tool-search"
            body = str(query) or _pretty(arguments)
        elif kind == "tool_search_output":
            returned = payload.get("tools", [])
            names: list[str] = []
            if isinstance(returned, list):
                for namespace in returned:
                    if not isinstance(namespace, dict):
                        continue
                    nested = namespace.get("tools", [])
                    if isinstance(nested, list):
                        names.extend(str(tool.get("name")) for tool in nested if isinstance(tool, dict) and tool.get("name"))
                    elif namespace.get("name"):
                        names.append(str(namespace["name"]))
            title = "Search results"
            card_class = "search-results"
            body = f"Discovered {len(names)} tools\n" + "\n".join(names)
        elif kind in {"function_call", "custom_tool_call"}:
            tool = str(payload.get("name") or payload.get("tool_name") or "tool")
            pending_calls[str(payload.get("call_id") or payload.get("id") or number)] = tool
            title = f"Tool call · {tool}"
            card_class = "tool-call"
            tool_name = tool
            tools_used[tool] += 1
            arguments = payload.get("arguments", payload.get("input", {}))
            body = _pretty(arguments)
            if tool in COMMAND_TOOLS:
                subtitle = shell_summary(arguments)
        elif kind in {"function_call_output", "custom_tool_call_output"}:
            tool = pending_calls.get(str(payload.get("call_id") or ""), "tool")
            title = f"Tool result · {tool}"
            card_class = "tool-result"
            tool_name = tool
            body = _content_text(payload.get("output", payload.get("result", ""))) or _pretty(payload)
            # Only with a hook installed, so the human review build is untouched: an image
            # returned to a judge would otherwise be dumped as its base64 text.
            if image is not None and (urls := _image_urls(payload.get("output", payload.get("result")))):
                body = f"{len(urls)} image" + ("s" if len(urls) != 1 else "") + " returned to the judge"
                shown = []
                for url in urls:
                    instead = image(url)
                    shown.append(instead if instead is not None
                                 else f"<img class='trace-image' src='{html.escape(url, quote=True)}' alt='Image returned to the judge'>")
                visual_extra = "".join(shown)
        elif kind == "mcp_tool_call_end":
            invocation = payload.get("invocation", {})
            tool = invocation.get("tool", "MCP tool") if isinstance(invocation, dict) else "MCP tool"
            title = f"Tool completion · {tool}"
            card_class = "tool-result"
            tool_name = str(tool)
            # Not counted: every mcp_tool_call_end in the cohort is the completion of a
            # function_call already counted above, so tallying both doubles each tool.
            body = _pretty(payload.get("result", payload))
        elif kind == "message" and role == "user" and isinstance(payload.get("content"), list) and any(isinstance(item, dict) and item.get("type") == "input_image" for item in payload["content"]):
            images = [item.get("image_url") for item in payload["content"] if isinstance(item, dict) and item.get("type") == "input_image" and item.get("image_url")]
            title = "Image returned to agent"
            card_class = "image-input"
            body = f"{len(images)} image input" + ("s" if len(images) != 1 else "")
            shown = []
            for url in images:
                instead = image(str(url)) if image is not None else None
                shown.append(instead if instead is not None
                             else f"<img class='trace-image' src='{html.escape(str(url), quote=True)}' alt='Image returned to agent'>")
            visual_extra = "".join(shown)
        elif kind == "compacted":
            title = "Context compaction event"
            card_class = "compaction"
            body = _content_text(payload) or _pretty(payload)
        elif kind in {"agent_message", "message"} and (kind == "agent_message" or role == "assistant"):
            phase = str(payload.get("phase", ""))
            title = "Final answer" if phase in {"final", "final_answer"} else "Agent"
            card_class = "final" if title == "Final answer" else "agent"
            body = _content_text(payload.get("message", payload.get("content", payload))) or _pretty(payload)
        elif kind == "message" and role in {"user", "developer", "system"}:
            title = role.capitalize() + " input"
            card_class = "input"
            body = _content_text(payload.get("content", payload)) or _pretty(payload)
        elif kind == "user_message":
            title = "User input"
            card_class = "input"
            body = _content_text(payload.get("message", payload)) or _pretty(payload)
        elif kind == "reasoning":
            title = "Reasoning record"
            card_class = "reasoning"
            body = _content_text(payload.get("summary", "")) or "Encrypted or empty reasoning record"
        else:
            body = _content_text(payload) or _pretty(payload if payload else envelope)
        clipped = ""
        if clip is not None and card_class == "tool-result":
            shortened = clip(tool_name, body)
            if shortened is not None:
                body, clipped = shortened
        timestamp = str(envelope.get("timestamp", ""))
        envelopes = [envelope]
        cited = [number]
        if index in partner:
            echo_number, _, echo_envelope, _ = records[partner[index]]
            envelopes.append(echo_envelope)
            cited.append(echo_number)
            cited.sort()
        where = f"Source line {number}" if len(cited) == 1 else "Source lines " + " and ".join(str(n) for n in cited)
        details = html.escape(where + (f" · {timestamp}" if timestamp else ""))
        if condense is not None:
            envelopes = [condense(item) for item in envelopes]
        complete = (html.escape(clipped) if clipped
                    else html.escape("\n".join(json.dumps(item, ensure_ascii=False, indent=2, sort_keys=True) for item in envelopes)))
        described = TOOL_DESCRIPTIONS.get(tool_name, "")
        tip = f" title='{html.escape(described, quote=True)}'" if described else ""
        # Every tool call carries a visible one-liner. Command tools already have a summary
        # of the command itself, which beats the generic "run a shell command".
        if card_class == "tool-call" and not subtitle:
            subtitle = described
        lede = f"<div class='event-sub'>{html.escape(subtitle)}</div>" if subtitle else ""
        rendered = f"<pre>{html.escape(body)}</pre>"
        if len(body) > COLLAPSE_OVER:
            rendered = (f"<details class='long'><summary>Show body · {len(body):,} characters</summary>"
                        f"{rendered}</details>")
        cards.append(f"<div class='event {card_class}' data-source-line='{number}'><div class='event-head'><span{tip}>{html.escape(title)}</span><button type='button' class='cite'>Cite</button></div>{lede}{rendered}{visual_extra}<details class='technical'><summary>Complete original event · {details}</summary><pre>{complete}</pre></details></div>")
    return "<div class='conversation'>" + "".join(cards) + "</div>", tools_used


def trace_tools() -> str:
    """Search, mark and step through one arm's events.

    Narrowing to a card is not enough on its own: a single event body runs past a million
    characters, so a match has to be highlighted and scrolled to or the reviewer is just
    handed a smaller haystack.
    """
    options = "".join(f"<option value='{value}'>{label}</option>" for value, label in EVENT_TYPES)
    return ("<div class='trace-tools'><input type='search' class='trace-search' placeholder='Find in this trace'>"
            "<button type='button' class='trace-nav' data-step='-1' title='Previous match (Shift+Enter)' disabled>&#8593;</button>"
            "<button type='button' class='trace-nav' data-step='1' title='Next match (Enter)' disabled>&#8595;</button>"
            f"<select class='trace-type'><option value=''>All event types</option>{options}</select>"
            "<label class='trace-only'><input type='checkbox' class='trace-matches-only'>Matches only</label>"
            "<span class='trace-count muted'></span></div>")


def tools_view(tools_used: Counter) -> str:
    """The tools this execution actually called, with the benchmark's own descriptions.

    Called, never available. Which tools an arm can reach is exactly what the deferred
    discovery condition varies, so listing availability here would tell the reviewer which
    arm they were looking at. Every call summarised below is already visible in the trace.
    """
    if not tools_used:
        return "<div class='tool-list'><p class='muted'>This execution made no tool calls.</p></div>"
    groups: dict[str, list[tuple[str, int]]] = {}
    for name, count in tools_used.items():
        app = name.split("__", 1)[0] if "__" in name else "Agent tools"
        groups.setdefault(app, []).append((name, count))
    total = sum(tools_used.values())
    chunks = [f"<p class='muted'>{total:,} call{'' if total == 1 else 's'} to "
              f"{len(tools_used)} tool{'' if len(tools_used) == 1 else 's'}. "
              "Descriptions come from the benchmark's own tool documentation.</p>"]
    for app in sorted(groups, key=lambda a: (a == "Agent tools", a)):
        rows = []
        for name, count in sorted(groups[app], key=lambda row: (-row[1], row[0])):
            described = TOOL_DESCRIPTIONS.get(name)
            cell = (f"<td>{html.escape(described)}</td>" if described
                    else "<td class='undocumented'>No description in the benchmark documentation.</td>")
            rows.append(f"<tr><td class='name'>{html.escape(name)}</td><td class='count'>{count}</td>{cell}</tr>")
        chunks.append(f"<table><caption>{html.escape(app)}</caption>"
                      "<tr><th>Tool</th><th class='count'>Calls</th><th>What it does</th></tr>"
                      + "".join(rows) + "</table>")
    return "<div class='tool-list'>" + "".join(chunks) + "</div>"


def trace_view(path: Path) -> tuple[str, Counter]:
    source = text(path)
    lines = re.findall(r'<span class="lc">(.*?)</span>', source, flags=re.S)
    if lines:
        raw = "\n".join(html.unescape(re.sub(r"<[^>]+>", "", line)) for line in lines)
    else:
        raw = html.unescape(re.sub(r"<[^>]+>", "", source)).strip()
    return _trace_events(raw)


def task_text(path: Path) -> str:
    source = text(path)
    match = re.search(r'<div class="task">(.*?)</div>', source, flags=re.S)
    if not match:
        raise ValueError(f"task not found in {path}")
    return html.unescape(match.group(1)).strip()


def build(source: Path, output: Path) -> None:
    manifest = json.loads(text(source / "manifest.json"))
    reviewer = reviewer_name(source)
    edition = {
        "reviewer": reviewer,
        "package_manifest_sha256": hashlib.sha256((source / "manifest.json").read_bytes()).hexdigest(),
        "pair_count": len(manifest["pairs"]),
    }
    sections = []
    navigation = []
    for group in manifest["groups"]:
        benchmark = group["benchmark"]
        rows = [row for row in manifest["pairs"] if row["benchmark"] == benchmark]
        navigation.append(f"<div class='group'><h3>{html.escape(benchmark)} <span class='group-count'></span></h3>" + "".join(
            f"<button type='button' class='pair-button' data-pair='{row['pair_id']}'><span>{row['pair_id']}</span><span class='mark'></span></button>"
            for row in rows
        ) + "</div>")
        for row in rows:
            pair_id = row["pair_id"]
            pair = source / "pairs" / pair_id
            task = task_text(pair / "index.html")
            arms = []
            for arm, label in (("execution_x", "Execution 1"), ("execution_y", "Execution 2")):
                trace, tools_used = trace_view(pair / arm / "trace.html")
                artifacts = artifact_view(pair / arm / "artifacts")
                arms.append(
                    f"<section class='panel'><h3>{label}</h3>"
                    f"<div class='tabs'><button type='button' class='active' onclick=\"tab(this,'{pair_id}','{arm}','trace')\">Trace</button>"
                    f"<button type='button' onclick=\"tab(this,'{pair_id}','{arm}','tools')\">Tools</button>"
                    f"<button type='button' onclick=\"tab(this,'{pair_id}','{arm}','artifacts')\">Artifacts</button></div>"
                    f"<div id='{pair_id}-{arm}-trace' class='tab-content active' data-pair='{pair_id}' data-arm='{arm}' data-label='{label}'>{trace_tools()}{trace}</div>"
                    f"<div id='{pair_id}-{arm}-tools' class='tab-content'>{tools_view(tools_used)}</div>"
                    f"<div id='{pair_id}-{arm}-artifacts' class='tab-content'>{artifacts}</div></section>"
                )
            sections.append(
                f"""<article id="{pair_id}" class="pair" data-benchmark="{html.escape(benchmark)}">"""
                f"""<div class="nav"><button type="button" class="ghost" onclick="move(-1)">Previous</button><button type="button" class="ghost" onclick="move(1)">Next</button><span class="muted">{html.escape(benchmark)}</span></div>"""
                f"""<h2>{pair_id}</h2>"""
                f"""<section class="panel"><h3>Shared task</h3><pre class="task">{html.escape(task)}</pre></section>"""
                f"""<div class="arms">{''.join(arms)}</div>"""
                f"""<section class="panel review-panel"><h3>Your review</h3>"""
                f"""<details class="judge-prompt"><summary>Review instructions</summary><pre>{html.escape(REVIEW_INSTRUCTIONS)}</pre></details>"""
                f"""<label for="{pair_id}-checklist">Task checklist <span class="muted">(optional)</span></label>"""
                f"""<p class="field-help">Derive this from the shared task, covering every requested action, answer, constraint, artifact, and verification requirement. Use the same checklist for both executions.</p>"""
                f"""<textarea id="{pair_id}-checklist"></textarea>"""
                f"""<fieldset><legend>Overall judgment</legend>"""
                f"""<label class="choice"><input type="radio" name="{pair_id}-verdict" value="1_better"> Execution 1 better</label>"""
                f"""<label class="choice"><input type="radio" name="{pair_id}-verdict" value="2_better"> Execution 2 better</label>"""
                f"""<label class="choice"><input type="radio" name="{pair_id}-verdict" value="no_clear_difference"> No clear difference</label>"""
                f"""<label class="choice"><input type="radio" name="{pair_id}-verdict" value="indeterminate"> Indeterminate</label></fieldset>"""
                f"""<label for="{pair_id}-evidence">Evidence citations, one per line</label>"""
                f"""<p class="field-help">Cite is the quickest route: the button on any trace event drops a reference in here.</p>"""
                f"""<textarea id="{pair_id}-evidence"></textarea>"""
                f"""<label for="{pair_id}-rationale">Concise rationale</label>"""
                f"""<textarea id="{pair_id}-rationale"></textarea>"""
                f"""<button type="button" class="primary" onclick="saveReview('{pair_id}')">Save review</button>"""
                f"""<p id="{pair_id}-status" class="status"></p></section></article>"""
            )
    submit = (
        "<section id='submit' class='panel submit-panel'><h3>Submit your reviews</h3>"
        "<p class='muted'>Everything stays in this browser until you download it. Download the file and send it back "
        "when you are done, or part way through to keep a backup you can load again later.</p>"
        "<p><strong id='submit-count'></strong></p><div id='submit-missing'></div>"
        "<p><button type='button' class='primary' onclick='downloadAll()'>Download all completed reviews</button></p></section>"
    )
    script = (
        "<script>"
        + SCRIPT.replace("__EDITION__", json.dumps(edition)).replace(
            "__IDS__", json.dumps([row["pair_id"] for row in manifest["pairs"]])
        )
        + "</script>"
    )
    header = (
        f"<header class='header'><h1>{reviewer} review</h1>"
        f"<p class='muted'>{len(manifest['pairs'])} blinded pairs, separated by benchmark. Nothing leaves this file: your work is saved in this browser, and you send it back by downloading it.</p>"
        "<div class='header-actions'><strong id='progress'></strong>"
        "<button type='button' class='primary' onclick='downloadAll()'>Download all completed reviews</button>"
        "<button type='button' class='ghost' onclick=\"document.getElementById('import-file').click()\">Load progress file</button>"
        "<button type='button' class='ghost' onclick=\"document.getElementById('submit').scrollIntoView({behavior:'smooth'})\">Submit</button>"
        "<input type='file' id='import-file' accept='application/json,.json' hidden>"
        "<span class='kbd-hint'><kbd>[</kbd> <kbd>]</kbd> previous and next pair</span></div>"
        "<p id='storage-warning' class='warn-banner' hidden>This browser is not storing your progress, so reloading the page will lose it. "
        "Private or incognito windows are the usual cause. Download your reviews often, or reopen this file in a normal window.</p>"
        "</header>"
    )
    document = (
        "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        f"<title>Deep Evaluator human review</title><style>{STYLE}</style></head><body><div class='shell'>"
        f"{header}<div class='layout'><nav class='sidebar panel'>"
        "<div class='list-filter'><button type='button' class='active' data-filter='all'>All</button>"
        "<button type='button' data-filter='todo'>Remaining</button>"
        "<button type='button' data-filter='done'>Completed</button></div>"
        f"{''.join(navigation)}</nav><main>{''.join(sections)}{submit}</main></div></div>{script}</body></html>"
    )
    if re.search(r'(?i)(?:src|href)=["\']https?://', document):
        raise ValueError("remote resource detected")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(document, encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build(args.source, args.output)


if __name__ == "__main__":
    main()
