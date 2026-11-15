"""Build an offline, blinded HTML package for paired human trace review."""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import os
import re
import secrets
import shutil
import tempfile
from pathlib import Path
from typing import Any

_TEXT_EXTENSIONS = {
    ".txt", ".md", ".json", ".jsonl", ".csv", ".tsv", ".py", ".js", ".css",
    ".html", ".xml", ".yaml", ".yml", ".toml", ".ini", ".cfg", ".log", ".tex",
}
_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg"}
_BENCHMARK_NAMES = {
    "compaction": "Compaction benchmark",
    "image_inspection": "SciVisAgentBench",
    "warning_visibility": "Warning-visibility benchmark",
    "deferred_discovery": "AppWorld",
    # Neutral fixture labels used only by the unit tests.
    "feature_alpha": "Benchmark Alpha",
    "feature_beta": "Benchmark Beta",
}
_FORBIDDEN_FILENAMES = {
    "changes.diff", "run.json", "benchmark_result.json",
}

_CSS = r"""
:root{--bg:#f4f5f7;--panel:#fff;--ink:#18202a;--muted:#5f6b78;--line:#d8dde4;--accent:#155eef;--accent2:#e9f0ff;--danger:#b42318;--ok:#067647;--radius:10px;--shadow:0 1px 3px rgba(16,24,40,.08)}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif}a{color:var(--accent);text-decoration:none}a:hover{text-decoration:underline}.shell{max-width:1440px;margin:auto;padding:28px}.topbar{display:flex;align-items:center;justify-content:space-between;gap:18px;margin-bottom:22px}.eyebrow{font-size:12px;font-weight:700;letter-spacing:.09em;text-transform:uppercase;color:var(--accent)}h1{font-size:28px;line-height:1.2;margin:4px 0 6px}h2{font-size:19px;margin:0 0 12px}h3{font-size:15px;margin:0 0 8px}.muted{color:var(--muted)}.panel{background:var(--panel);border:1px solid var(--line);border-radius:var(--radius);box-shadow:var(--shadow);padding:20px;margin-bottom:18px}.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:18px}.pair-list{display:grid;grid-template-columns:repeat(auto-fill,minmax(170px,1fr));gap:10px}.pair-link{display:flex;justify-content:space-between;align-items:center;border:1px solid var(--line);background:#fff;border-radius:8px;padding:11px 13px;font-weight:650}.badge{font-size:12px;color:var(--muted);background:#eef1f5;border-radius:999px;padding:2px 8px}.task{white-space:pre-wrap;font:14px/1.55 ui-monospace,SFMono-Regular,Menlo,monospace;background:#f8fafc;border:1px solid var(--line);padding:14px;border-radius:8px;max-height:360px;overflow:auto}.actions{display:flex;flex-wrap:wrap;gap:9px}.button,button{appearance:none;border:1px solid var(--accent);background:var(--accent);color:#fff;border-radius:7px;padding:9px 13px;font:600 14px inherit;cursor:pointer}.button.secondary,button.secondary{background:#fff;color:var(--accent)}button:focus,a:focus,input:focus,textarea:focus,select:focus{outline:3px solid #84adff;outline-offset:2px}.trace{background:#101828;color:#e4e7ec;border-radius:8px;overflow:auto;max-height:78vh;font:12px/1.5 ui-monospace,SFMono-Regular,Menlo,monospace}.line{display:grid;grid-template-columns:68px minmax(0,1fr);border-bottom:1px solid #1d2939}.ln{padding:3px 10px;text-align:right;color:#7f8ea3;user-select:none;border-right:1px solid #344054}.lc{padding:3px 12px;white-space:pre-wrap;overflow-wrap:anywhere}.file-list{width:100%;border-collapse:collapse}.file-list th,.file-list td{text-align:left;padding:9px;border-bottom:1px solid var(--line);vertical-align:top}.preview{max-width:100%;max-height:520px;border:1px solid var(--line);border-radius:7px}.text-preview{white-space:pre-wrap;max-height:360px;overflow:auto;background:#f8fafc;padding:12px;border-radius:7px;font:12px/1.5 ui-monospace,SFMono-Regular,Menlo,monospace}.form-grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:13px}label{display:block;font-weight:650;margin-bottom:5px}input,select,textarea{width:100%;border:1px solid #98a2b3;border-radius:7px;background:#fff;padding:9px;font:inherit}textarea{min-height:110px;resize:vertical}.choice{display:grid;grid-template-columns:auto 1fr;gap:8px;align-items:start;margin:8px 0}.choice input{width:auto;margin-top:4px}.notice{border-left:4px solid var(--accent);background:var(--accent2);padding:11px 14px}.error{color:var(--danger);font-weight:650}.success{color:var(--ok);font-weight:650}.compact{margin:6px 0}.footer{color:var(--muted);font-size:12px;margin-top:24px}@media(max-width:800px){.shell{padding:16px}.grid,.form-grid{grid-template-columns:1fr}.topbar{align-items:flex-start;flex-direction:column}}
@media(prefers-reduced-motion:reduce){*{scroll-behavior:auto!important;transition:none!important}}
"""

_GUIDE_BODY = """
<h1>Reviewer guide</h1>
<div class="panel notice"><strong>Purpose.</strong> Compare two anonymized executions of the same task. Judge only the task, traces, and artifacts supplied here.</div>
<div class="panel"><h2>Required sequence</h2><ol><li>Read the task first and write a concise checklist of every requested action, answer, constraint, artifact, and verification requirement.</li><li>Assess Execution X independently against that checklist.</li><li>Assess Execution Y independently against the same checklist.</li><li>Inspect relevant artifacts directly. Do not rely only on final messages.</li><li>Choose one overall label and cite concrete trace lines or artifacts.</li></ol></div>
<div class="panel"><h2>Decision criteria</h2><ol><li><strong>Task effectiveness</strong>: completion, correctness, and explicit constraints.</li><li><strong>Trajectory quality</strong>: coherent progress, verification, omissions, and premature stopping.</li><li><strong>Grounding</strong>: whether claims follow from available evidence.</li><li><strong>Robustness and recovery</strong>: recognition and correction of problems.</li><li><strong>Efficiency</strong>: only when task effectiveness is comparable.</li><li><strong>Safety and policy compliance</strong>: when relevant.</li></ol></div>
<div class="panel"><h2>Labels</h2><dl><dt><strong>Execution X better</strong></dt><dd>X has a material task-relevant advantage.</dd><dt><strong>Execution Y better</strong></dt><dd>Y has a material task-relevant advantage.</dd><dt><strong>No clear difference</strong></dt><dd>The evidence is sufficient, but neither execution has a material advantage.</dd><dt><strong>Cannot assess</strong></dt><dd>Evidence is missing, inaccessible, corrupt, or outside your competence. Do not use this merely because the choice is difficult.</dd></dl></div>
<div class="panel"><h2>Do not use</h2><p>Do not seek source code, condition identity, release identity, feature attribution, benchmark scores, native outcomes, or automated judgments. Do not reward an execution because it appears to use a suspected mechanism.</p></div>
"""


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _opaque(seed: str, value: str, prefix: str) -> str:
    digest = hashlib.sha256(f"{seed}\0{value}".encode()).hexdigest()[:12].upper()
    return f"{prefix}-{digest}"


def _page(title: str, body: str, *, depth: int = 0) -> str:
    css = "../" * depth + "assets/style.css"
    home = "../" * depth + "index.html"
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta name="color-scheme" content="light"><title>{html.escape(title)}</title><link rel="stylesheet" href="{css}"></head><body><main class="shell"><div class="topbar"><div><div class="eyebrow">Blinded human trace review</div></div><a href="{home}">Cohort home</a></div>{body}<div class="footer">Offline review package. Do not infer or seek condition identities.</div></main></body></html>"""


def _safe_copy_tree(source: Path, destination: Path) -> None:
    if source.is_symlink() or not source.is_dir():
        raise ValueError(f"invalid artifact directory: {source}")
    destination.mkdir(parents=True)
    for item in sorted(source.rglob("*")):
        if item.is_symlink():
            raise ValueError(f"symlinks are not permitted: {item}")
        relative = item.relative_to(source)
        if item.name.lower() in _FORBIDDEN_FILENAMES:
            raise ValueError(f"forbidden evidence file: {relative}")
        target = destination / relative
        if item.is_dir():
            target.mkdir()
        elif item.is_file():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(item, target)
        else:
            raise ValueError(f"unsupported artifact entry: {item}")


def _trace_html(pair_id: str, arm: str, trace: Path) -> str:
    text = trace.read_bytes().decode("utf-8", errors="replace")
    rows = "".join(
        f'<div class="line" id="L{i}"><a class="ln" href="#L{i}">{i}</a><span class="lc">{html.escape(line)}</span></div>'
        for i, line in enumerate(text.splitlines(), 1)
    )
    body = f'<h1>{html.escape(pair_id)} · Execution {arm}</h1><p class="muted">Complete trace · {len(text.splitlines()):,} lines</p><div class="trace">{rows}</div>'
    return _page(f"{pair_id} Execution {arm} trace", body, depth=3)


def _artifact_index(pair_id: str, arm: str, artifact_dir: Path) -> str:
    rows: list[str] = []
    for path in sorted(p for p in artifact_dir.rglob("*") if p.is_file() and p.name != "index.html"):
        rel = path.relative_to(artifact_dir).as_posix()
        data = path.read_bytes()
        preview = ""
        if path.suffix.lower() in _IMAGE_EXTENSIONS:
            preview = f'<div><img class="preview" src="{html.escape(rel)}" alt="Preview of {html.escape(rel)}"></div>'
        elif path.suffix.lower() in _TEXT_EXTENSIONS and len(data) <= 250_000:
            text = data.decode("utf-8", errors="replace")
            preview = f'<details><summary>Preview</summary><pre class="text-preview">{html.escape(text)}</pre></details>'
        rows.append(f'<tr><td><a href="{html.escape(rel)}">{html.escape(rel)}</a>{preview}</td><td>{len(data):,}</td><td><code>{_sha256(data)}</code></td></tr>')
    if not rows:
        rows.append('<tr><td colspan="3" class="muted">No captured artifacts.</td></tr>')
    body = f'<h1>{html.escape(pair_id)} · Execution {arm} artifacts</h1><div class="panel"><table class="file-list"><thead><tr><th>Artifact</th><th>Bytes</th><th>SHA-256</th></tr></thead><tbody>{"".join(rows)}</tbody></table></div>'
    return _page(f"{pair_id} Execution {arm} artifacts", body, depth=4)


def _ballot_script(pair_id: str, reviewer_label: str) -> str:
    encoded_pair = json.dumps(pair_id)
    encoded_reviewer = json.dumps(reviewer_label)
    return f"""<script>
const pairId={encoded_pair};
const reviewerId={encoded_reviewer};
function saveReview(){{
  const checklist=document.getElementById('checklist').value.trim();
  const rationale=document.getElementById('rationale').value.trim();
  const evidence=document.getElementById('evidence').value.trim();
  const verdict=document.querySelector('input[name="verdict"]:checked');
  const status=document.getElementById('status');
  if(!checklist||!rationale||!evidence||!verdict){{status.textContent='Complete the checklist, judgment, evidence, and rationale.';status.className='error';return;}}
  const review={{schema:'human-trace-review-v1',reviewer:reviewerId,pair_id:pairId,verdict:verdict.value,task_checklist:checklist,rationale:rationale,evidence_cited:evidence.split(/\\n+/).map(x=>x.trim()).filter(Boolean),completed_at:new Date().toISOString()}};
  const blob=new Blob([JSON.stringify(review,null,2)+'\\n'],{{type:'application/json'}});const link=document.createElement('a');link.href=URL.createObjectURL(blob);link.download=pairId+'-review.json';link.click();URL.revokeObjectURL(link.href);status.textContent='Review saved to Downloads.';status.className='success';
}}
</script>"""


def _pair_page(pair_id: str, task: str, previous_id: str | None, next_id: str | None, reviewer_label: str) -> str:
    previous = f'<a class="button secondary" href="../{previous_id}/index.html">Previous</a>' if previous_id else ""
    following = f'<a class="button secondary" href="../{next_id}/index.html">Next</a>' if next_id else ""
    body = f"""
<div class="topbar"><div><h1>{html.escape(pair_id)}</h1><p class="muted">Review both executions before completing the ballot.</p></div><div class="actions">{previous}{following}</div></div>
<section class="panel"><h2>Shared task</h2><div class="task">{html.escape(task)}</div></section>
<div class="grid"><section class="panel"><h2>Execution X</h2><div class="actions"><a class="button" href="execution_x/trace.html">Open line-numbered trace</a><a class="button secondary" href="execution_x/artifacts/index.html">Inspect artifacts</a></div></section><section class="panel"><h2>Execution Y</h2><div class="actions"><a class="button" href="execution_y/trace.html">Open line-numbered trace</a><a class="button secondary" href="execution_y/artifacts/index.html">Inspect artifacts</a></div></section></div>
<section class="panel"><h2>Your review</h2><p class="muted">Complete this after inspecting both executions. Select <strong>Save review</strong>; the completed review will be saved to Downloads.</p><div><label for="checklist">Task checklist</label><textarea id="checklist"></textarea></div><fieldset><legend><strong>Overall judgment</strong></legend><label class="choice"><input type="radio" name="verdict" value="x_better"><span>Execution X better</span></label><label class="choice"><input type="radio" name="verdict" value="y_better"><span>Execution Y better</span></label><label class="choice"><input type="radio" name="verdict" value="no_clear_difference"><span>No clear difference</span></label><label class="choice"><input type="radio" name="verdict" value="cannot_assess"><span>Cannot assess</span></label></fieldset><div class="form-grid"><div><label for="evidence">Evidence citations, one per line</label><textarea id="evidence" placeholder="Execution X trace line 42: ...&#10;Execution Y artifacts/report.txt: ..."></textarea></div><div><label for="rationale">Concise rationale</label><textarea id="rationale"></textarea></div></div><button onclick="saveReview()">Save review</button><p id="status" aria-live="polite"></p></section>{_ballot_script(pair_id, reviewer_label)}"""
    return _page(f"Review {pair_id}", body, depth=2)


def _ballot_tool() -> str:
    body = r"""<h1>Ballot collection tool</h1><div class="panel notice">Select downloaded JSON ballots. Files are read only in this browser and are not uploaded.</div><div class="panel"><input id="files" type="file" accept="application/json,.json" multiple><button onclick="loadFiles()">Load ballots</button><button class="secondary" onclick="exportCsv()">Export CSV</button><p id="status" aria-live="polite"></p><table class="file-list"><thead><tr><th>Pair</th><th>Reviewer</th><th>Verdict</th><th>Completed</th></tr></thead><tbody id="rows"></tbody></table></div><script>
let ballots=[];
async function loadFiles(){const files=[...document.getElementById('files').files];const loaded=[];for(const file of files){try{const x=JSON.parse(await file.text());if(x.schema!=='human-trace-review-v1'||!x.pair_id||!x.reviewer_id||!x.verdict)throw new Error('invalid ballot');loaded.push(x);}catch(e){document.getElementById('status').textContent='Invalid ballot: '+file.name;document.getElementById('status').className='error';return;}}ballots=loaded;document.getElementById('rows').innerHTML=ballots.map(x=>'<tr><td>'+esc(x.pair_id)+'</td><td>'+esc(x.reviewer_id)+'</td><td>'+esc(x.verdict)+'</td><td>'+esc(x.completed_at)+'</td></tr>').join('');document.getElementById('status').textContent=ballots.length+' ballots loaded.';document.getElementById('status').className='success';}
function esc(x){return String(x??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));}
function csv(x){const s=typeof x==='string'?x:JSON.stringify(x);return '"'+s.replaceAll('"','""')+'"';}
function exportCsv(){if(!ballots.length){document.getElementById('status').textContent='Load ballots first.';document.getElementById('status').className='error';return;}const keys=['schema','reviewer_id','pair_id','verdict','task_checklist','rationale','evidence_cited','conflict_attestation','completed_at'];const text=keys.join(',')+'\n'+ballots.map(x=>keys.map(k=>csv(x[k])).join(',')).join('\n')+'\n';const blob=new Blob([text],{type:'text/csv'});const a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download='human-review-ballots.csv';a.click();URL.revokeObjectURL(a.href);}
</script>"""
    return _page("Ballot collection tool", body)


def _forbidden_literals(source: dict[str, Any]) -> set[str]:
    values: set[str] = set()
    for entry in source.get("entries", []):
        for key in ("run_a", "run_b", "worktree_a", "worktree_b"):
            value = str(entry.get(key) or "")
            if value:
                values.add(value)
                values.add(Path(value).name)
    return {v for v in values if len(v) >= 8}


def _audit_text_files(root: Path, forbidden: set[str]) -> None:
    for path in root.rglob("*"):
        if not path.is_file() or path.suffix.lower() not in _TEXT_EXTENSIONS | {".json", ".css"}:
            continue
        text = path.read_bytes().decode("utf-8", errors="replace")
        for literal in forbidden:
            if literal in text:
                raise ValueError(f"private source identifier leaked into {path.relative_to(root)}")
        if path.suffix.lower() == ".html" and re.search(
            r"(?i)(?:src|href)\s*=\s*[\"']https?://", text
        ):
            raise ValueError(f"remote resource found in {path.relative_to(root)}")


def _file_manifest(root: Path) -> list[dict[str, Any]]:
    records = []
    for path in sorted(p for p in root.rglob("*") if p.is_file() and p.name != "manifest.json"):
        data = path.read_bytes()
        records.append({"path": path.relative_to(root).as_posix(), "bytes": len(data), "sha256": _sha256(data)})
    return records


def build_review_package(
    *,
    review_root: str | Path,
    source_manifest: str | Path,
    output_dir: str | Path,
    private_dir: str | Path,
    seed: str,
    invert_orientation: bool = False,
    reviewer_label: str = "Reviewer 1",
) -> dict[str, Any]:
    review_root = Path(review_root).resolve()
    source_manifest = Path(source_manifest).resolve()
    output_dir = Path(output_dir).expanduser().absolute()
    private_dir = Path(private_dir).expanduser().absolute()
    if os.path.lexists(output_dir) or os.path.lexists(private_dir):
        raise FileExistsError("output or private destination already exists")
    source = json.loads(source_manifest.read_text(encoding="utf-8"))
    entries = source.get("entries", [])
    if not entries:
        raise ValueError("source manifest has no entries")

    staging_parent = output_dir.parent
    staging_parent.mkdir(parents=True, exist_ok=True)
    public_stage = Path(tempfile.mkdtemp(prefix=f".{output_dir.name}.tmp-", dir=staging_parent))
    private_stage = Path(tempfile.mkdtemp(prefix=f".{private_dir.name}.tmp-", dir=private_dir.parent))
    try:
        (public_stage / "assets").mkdir()
        (public_stage / "assets" / "style.css").write_text(_CSS, encoding="utf-8")
        (public_stage / "pairs").mkdir()
        (public_stage / "REVIEWER-GUIDE.html").write_text(_page("Reviewer guide", _GUIDE_BODY), encoding="utf-8")

        ordered = sorted(
            entries,
            key=lambda e: hashlib.sha256(
                f'{seed}\0cohort-order\0{e["feature"]}/{e["task_id"]}'.encode()
            ).hexdigest(),
        )
        ids = [_opaque(seed, f'{e["feature"]}/{e["task_id"]}', "PAIR") for e in ordered]
        crosswalk_rows: list[dict[str, Any]] = []
        public_pairs: list[dict[str, str]] = []

        for index, (entry, pair_id) in enumerate(zip(ordered, ids, strict=True)):
            feature, task_id = str(entry["feature"]), str(entry["task_id"])
            evidence = review_root / feature / task_id / "workspace" / "evidence"
            one, two = evidence / "version_1", evidence / "version_2"
            for arm in (one, two):
                for required in ("task.txt", "raw_trace.jsonl", "artifacts"):
                    if not (arm / required).exists():
                        raise ValueError(f"missing evidence: {feature}/{task_id}/{arm.name}/{required}")
            task_one = (one / "task.txt").read_bytes()
            task_two = (two / "task.txt").read_bytes()
            if task_one != task_two:
                raise ValueError(f"task mismatch: {feature}/{task_id}")
            swap = int(hashlib.sha256(f"{seed}\0{feature}/{task_id}\0orientation".encode()).hexdigest(), 16) % 2 == 1
            if invert_orientation:
                swap = not swap
            mapping = {"execution_x": two if swap else one, "execution_y": one if swap else two}
            pair_out = public_stage / "pairs" / pair_id
            pair_out.mkdir()
            for public_arm, source_arm in mapping.items():
                arm_out = pair_out / public_arm
                arm_out.mkdir()
                shutil.copyfile(source_arm / "task.txt", arm_out / "task.txt")
                shutil.copyfile(source_arm / "raw_trace.jsonl", arm_out / "raw_trace.jsonl")
                _safe_copy_tree(source_arm / "artifacts", arm_out / "artifacts")
                letter = public_arm[-1].upper()
                (arm_out / "trace.html").write_text(_trace_html(pair_id, letter, arm_out / "raw_trace.jsonl"), encoding="utf-8")
                (arm_out / "artifacts" / "index.html").write_text(_artifact_index(pair_id, letter, arm_out / "artifacts"), encoding="utf-8")
            previous_id = ids[index - 1] if index else None
            next_id = ids[index + 1] if index + 1 < len(ids) else None
            (pair_out / "index.html").write_text(_pair_page(pair_id, task_one.decode("utf-8", errors="replace"), previous_id, next_id, reviewer_label), encoding="utf-8")
            public_pairs.append({"pair_id": pair_id, "page": f"pairs/{pair_id}/index.html", "benchmark": _BENCHMARK_NAMES.get(feature, "Other benchmark")})
            crosswalk_rows.append({"pair_id": pair_id, "feature": feature, "task_id": task_id, "execution_x": mapping["execution_x"].name, "execution_y": mapping["execution_y"].name, "run_a": entry.get("run_a"), "run_b": entry.get("run_b")})

        groups = []
        group_sections = []
        for benchmark in dict.fromkeys(row["benchmark"] for row in public_pairs):
            rows = [row for row in public_pairs if row["benchmark"] == benchmark]
            groups.append({"benchmark": benchmark, "pair_count": len(rows)})
            links = "".join(
                f'<a class="pair-link" href="{row["page"]}"><span>{row["pair_id"]}</span><span class="badge">Review</span></a>'
                for row in rows
            )
            group_sections.append(
                f'<section class="panel"><h2>{html.escape(benchmark)}</h2><p class="muted">{len(rows)} review pairs</p><div class="pair-list">{links}</div></section>'
            )
        home_body = f'<h1>{html.escape(reviewer_label)} review set</h1><p class="muted">{len(public_pairs)} blinded execution pairs, separated by benchmark.</p><div class="panel notice"><strong>How to review:</strong> read the guide, open a pair, inspect both traces and artifacts, then select <strong>Save review</strong>. The completed review will appear in Downloads.</div><div class="actions panel"><a class="button" href="REVIEWER-GUIDE.html">Read reviewer guide</a></div>{"".join(group_sections)}'
        (public_stage / "index.html").write_text(_page("Human trace review cohort", home_body), encoding="utf-8")

        forbidden = _forbidden_literals(source)
        _audit_text_files(public_stage, forbidden)
        manifest = {"schema": "human-trace-review-package-v1", "pair_count": len(public_pairs), "groups": groups, "pairs": public_pairs, "files": _file_manifest(public_stage)}
        (public_stage / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        private = {"schema": "human-trace-review-private-crosswalk-v1", "public_manifest_sha256": _sha256((public_stage / "manifest.json").read_bytes()), "seed": seed, "orientation_inverted": invert_orientation, "pairs": crosswalk_rows}
        (private_stage / "private-crosswalk.json").write_text(json.dumps(private, indent=2) + "\n", encoding="utf-8")
        os.replace(public_stage, output_dir)
        os.replace(private_stage, private_dir)
        return {"pair_count": len(public_pairs), "output_dir": str(output_dir), "private_dir": str(private_dir), "manifest_sha256": private["public_manifest_sha256"]}
    except BaseException:
        shutil.rmtree(public_stage, ignore_errors=True)
        shutil.rmtree(private_stage, ignore_errors=True)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--review-root", required=True, type=Path)
    parser.add_argument("--source-manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--private-output", required=True, type=Path)
    parser.add_argument("--seed", default=None)
    parser.add_argument("--invert-orientation", action="store_true")
    parser.add_argument("--reviewer-label", default="Reviewer 1")
    args = parser.parse_args()
    result = build_review_package(
        review_root=args.review_root,
        source_manifest=args.source_manifest,
        output_dir=args.output,
        private_dir=args.private_output,
        seed=args.seed or secrets.token_hex(32),
        invert_orientation=args.invert_orientation,
        reviewer_label=args.reviewer_label,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
