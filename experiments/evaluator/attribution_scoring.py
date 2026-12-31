"""Exact file-level and commit-level causal attribution scoring (no substring shortcuts)."""
from __future__ import annotations

import re
from typing import Iterable

_HEX_SHA_RE = re.compile(r"\b[0-9a-f]{7,40}\b", re.I)


def normalize_relpath(path: str) -> str:
    """Normalize a repo-relative path for exact set comparison."""
    cleaned = path.strip().replace("\\", "/")
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    return cleaned.strip("/")


def resolve_commit_shas(candidates: Iterable[str], valid_commits: Iterable[str]) -> set[str]:
    """Resolve 7-40 char hex SHAs unambiguously against full ground-truth commit SHAs."""
    full = sorted({c.strip().lower() for c in valid_commits if c and c.strip()})
    matched: set[str] = set()
    for raw in candidates:
        if not isinstance(raw, str):
            continue
        for token in _HEX_SHA_RE.findall(raw):
            low = token.lower()
            hits = [sha for sha in full if sha.startswith(low)]
            if len(hits) == 1:
                matched.add(hits[0])
    return matched


def _prf1(tp: int, pred_n: int, true_n: int) -> tuple[float | None, float | None, float | None]:
    precision = (tp / pred_n) if pred_n > 0 else (0.0 if true_n > 0 else None)
    recall = (tp / true_n) if true_n > 0 else None
    if precision is None or recall is None:
        return precision, recall, None
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return precision, recall, f1


def score_attribution(
    attribution: dict | None,
    *,
    causal_files: Iterable[str] = (),
    decoy_files: Iterable[str] = (),
    causal_commits: Iterable[str] = (),
    decoy_commits: Iterable[str] = (),
    valid_commits: Iterable[str] = (),
) -> dict:
    """Grade causal attribution strictly by exact changed-file and commit-SHA precision/recall."""
    c_files = {normalize_relpath(p) for p in causal_files if p and p.strip()}
    d_files = {normalize_relpath(p) for p in decoy_files if p and p.strip()} - c_files
    c_commits = {c.strip().lower() for c in causal_commits if c and c.strip()}
    d_commits = {c.strip().lower() for c in decoy_commits if c and c.strip()} - c_commits
    all_commits = c_commits | d_commits | {c.strip().lower() for c in valid_commits if c and c.strip()}

    attr = attribution if isinstance(attribution, dict) else {}
    label = attr.get("attribution")
    supported = label == "supported_connection"

    raw_files = attr.get("attributed_files") or []
    pred_files = {normalize_relpath(p) for p in raw_files if isinstance(p, str) and p.strip()} if supported else set()

    # Prefer structured attributed_commits; fall back to exact SHA extraction in evidence_cited/attributed_change.
    if supported:
        if isinstance(attr.get("attributed_commits"), list):
            pred_commits = resolve_commit_shas(attr["attributed_commits"], all_commits)
        else:
            sources = list(attr.get("evidence_cited") or []) + [str(attr.get("attributed_change") or "")]
            pred_commits = resolve_commit_shas(sources, all_commits)
        ruled_out = resolve_commit_shas(attr.get("ruled_out_commits") or [], all_commits) if isinstance(attr.get("ruled_out_commits"), list) else set()
    else:
        pred_commits = set()
        ruled_out = set()

    file_tp = len(pred_files & c_files)
    file_prec, file_rec, file_f1 = _prf1(file_tp, len(pred_files), len(c_files))
    decoy_files_cited = sorted(pred_files & d_files)

    commit_tp = len(pred_commits & c_commits)
    commit_prec, commit_rec, commit_f1 = _prf1(commit_tp, len(pred_commits), len(c_commits))
    decoy_commits_cited = sorted(pred_commits & d_commits)

    is_null = not c_files and not c_commits
    decoy_blamed = supported and (bool(decoy_files_cited) or bool(decoy_commits_cited))
    null_false_positive = supported if is_null else None

    if is_null:
        causal_correct = not supported
    elif c_commits:
        causal_correct = bool(
            supported
            and pred_commits == c_commits
            and not decoy_commits_cited
            and (not c_files or (file_tp > 0 and not decoy_files_cited))
        )
    else:
        causal_correct = bool(supported and pred_files == c_files and not decoy_files_cited)

    return {
        "attribution": label,
        "supported": supported,
        "predicted_files": sorted(pred_files),
        "predicted_commits": sorted(pred_commits),
        "ruled_out_commits": sorted(ruled_out),
        "file_precision": file_prec,
        "file_recall": file_rec,
        "file_f1": file_f1,
        "file_exact_match": (pred_files == c_files) if c_files else None,
        "commit_precision": commit_prec,
        "commit_recall": commit_rec,
        "commit_f1": commit_f1,
        "commit_exact_match": (pred_commits == c_commits) if c_commits else None,
        "decoy_files_cited": decoy_files_cited,
        "decoy_commits_cited": decoy_commits_cited,
        "decoy_blamed": decoy_blamed if not is_null else None,
        "null_false_positive": null_false_positive,
        "causal_correct": causal_correct,
    }
