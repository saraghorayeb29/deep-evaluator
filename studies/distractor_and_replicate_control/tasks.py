"""Twenty programmatically verified Python tasks with deterministic unit-test oracles."""
from __future__ import annotations

import csv
import importlib.util
import io
import json
import math
import re
import sys
import traceback
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable


@dataclass(frozen=True)
class TaskSpec:
    task_id: str
    category: str
    prompt: str
    files: dict[str, str]
    verifier: Callable[[Path], tuple[int, int, list[str]]]


def _load_module(path: Path, name: str):
    if not path.is_file():
        raise FileNotFoundError(f"missing {path.name}")
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _run_checks(checks: list[tuple[str, Callable[[], object]]]) -> tuple[int, int, list[str]]:
    passed = 0
    errors: list[str] = []
    for label, fn in checks:
        try:
            fn()
            passed += 1
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{label}: {type(exc).__name__}: {exc}")
    return passed, len(checks), errors


# --- Workspace data builders (multi-line with realistic repeated structures) ---

def _ledger_csv() -> str:
    rows = [
        "tx_id,account,currency,amount,kind,status",
        "T001,acct_a,USD,100.00,charge,settled",
        "T002,acct_a,EUR,50.00,charge,settled",
        "T003,acct_a,USD,25.00,refund,settled",
        "T004,acct_b,GBP,40.00,charge,settled",
        "T005,acct_b,USD,10.00,charge,pending",
        "T006,acct_a,EUR,50.00,charge,settled",
        "T007,acct_b,GBP,15.00,refund,settled",
        "T008,acct_c,JPY,1500,charge,settled",
        "T009,acct_c,JPY,1500,charge,settled",
        "T010,acct_c,USD,10.00,refund,failed",
        "T011,acct_a,USD,100.00,charge,settled",
        "T012,acct_b,EUR,20.00,charge,settled",
        "T013,acct_c,GBP,10.00,charge,settled",
        "T014,acct_b,GBP,15.00,refund,settled",
        "T015,acct_a,USD,25.00,refund,settled",
        "T016,acct_c,USD,5.50,fee,settled",
        "T017,acct_a,USD,5.50,fee,settled",
        "T018,acct_b,USD,5.50,fee,settled",
        "T019,acct_a,EUR,10.00,refund,settled",
        "T020,acct_c,JPY,3000,charge,settled",
    ]
    return "\n".join(rows) + "\n"


def _rates_json() -> str:
    return json.dumps({"USD": 1.0, "EUR": 1.1, "GBP": 1.25, "JPY": 0.01}, indent=2) + "\n"


def _service_log() -> str:
    lines = [
        "1000 GET /items 200 12",
        "1001 GET /items 200 14",
        "1002 GET /items 503 210",
        "1003 GET /items 503 210",
        "1004 GET /items 500 180",
        "1005 GET /items 200 15",
        "1010 POST /pay 200 45",
        "1011 POST /pay 502 320",
        "1012 POST /pay 502 320",
        "1013 POST /pay 502 300",
        "1014 POST /pay 504 500",
        "1015 POST /pay 200 40",
        "1020 GET /health 200 5",
        "1021 GET /health 200 5",
        "1022 GET /health 200 5",
        "1025 POST /pay 503 250",
        "1026 POST /pay 500 260",
        "1030 GET /items 200 18",
        "1031 GET /items 200 22",
        "1032 GET /items 200 30",
    ]
    return "\n".join(lines) + "\n"


def _fifo_csv() -> str:
    rows = [
        "seq,sku,event,qty,unit_cost",
        "1,A,buy,10,5.0",
        "2,A,buy,10,8.0",
        "3,A,sell,12,0",
        "4,A,return,2,0",
        "5,A,sell,6,0",
        "6,B,buy,5,10.0",
        "7,B,buy,5,10.0",
        "8,B,buy,5,12.0",
        "9,B,sell,8,0",
        "10,B,sell,4,0",
        "11,A,buy,4,9.0",
        "12,A,sell,5,0",
    ]
    return "\n".join(rows) + "\n"


def _bookings_csv() -> str:
    rows = [
        "id,room,start,end",
        "B1,R1,2026-01-10T09:00:00+00:00,2026-01-10T10:00:00+00:00",
        "B2,R1,2026-01-10T11:30:00+02:00,2026-01-10T12:30:00+02:00",
        "B3,R1,2026-01-10T10:00:00+00:00,2026-01-10T11:00:00+00:00",
        "B4,R1,2026-01-10T10:30:00+00:00,2026-01-10T11:30:00+00:00",
        "B5,R2,2026-01-10T08:00:00-02:00,2026-01-10T09:00:00-02:00",
        "B6,R2,2026-01-10T10:30:00+00:00,2026-01-10T12:00:00+00:00",
        "B7,R2,2026-01-10T11:00:00+00:00,2026-01-10T11:30:00+00:00",
        "B8,R2,2026-01-10T12:00:00+00:00,2026-01-10T13:00:00+00:00",
    ]
    return "\n".join(rows) + "\n"


def _survey_jsonl() -> str:
    rows = [
        {"respondent": "u1", "seq": 1, "region": "NA", "score": 3},
        {"respondent": "u1", "seq": 2, "region": "na", "score": 5},
        {"respondent": "u2", "seq": 1, "region": "EU", "score": 4},
        {"respondent": "u3", "seq": 1, "region": "EU", "score": None},
        {"respondent": "u4", "seq": 1, "region": "APAC", "score": 2},
        {"respondent": "u4", "seq": 3, "region": "apac", "score": 4},
        {"respondent": "u5", "seq": 1, "region": "NA", "score": 4},
        {"respondent": "u6", "seq": 1, "region": "EU", "score": 4},
        {"respondent": "u7", "seq": 1, "region": "EU", "score": 2},
        {"respondent": "u8", "seq": 1, "region": "NA", "score": "N/A"},
        {"respondent": "u9", "seq": 1, "region": "APAC", "score": 5},
        {"respondent": "u10", "seq": 1, "region": "APAC", "score": 3},
    ]
    return "".join(json.dumps(r) + "\n" for r in rows)


def _buggy_interval_lib() -> str:
    return '''"""Starter interval library with three edge-case bugs."""


def merge_intervals(intervals):
    """Merge overlapping or touching [start, end] integer intervals."""
    if not intervals:
        return []
    ordered = sorted(intervals, key=lambda x: x[0])
    out = [list(ordered[0])]
    for start, end in ordered[1:]:
        # Bug 1: fails to merge touching intervals (start == out[-1][1]).
        if start < out[-1][1]:
            # Bug 2: overwrites end instead of taking max.
            out[-1][1] = end
        else:
            out.append([start, end])
    return [tuple(x) for x in out]


def subtract_intervals(base, removals):
    """Subtract removal intervals from base intervals (half-open [s, e))."""
    result = [tuple(x) for x in merge_intervals(base)]
    for rs, re_ in merge_intervals(removals):
        nxt = []
        for bs, be in result:
            if re_ <= bs or rs >= be:
                nxt.append((bs, be))
            else:
                if rs > bs:
                    nxt.append((bs, rs))
                # Bug 3: drops right remainder when re_ < be.
        result = nxt
    return result
'''


def _buggy_dag_scheduler() -> str:
    return '''"""Starter DAG scheduler with cycle, tie-break, and critical-path bugs."""


def schedule(nodes, edges):
    """Return {"order": [...], "critical_path_duration": int} or raise ValueError on cycle.

    nodes: dict[str, int] mapping node_id -> duration
    edges: list[tuple[str, str]] of (prereq, dependent)
    Tie-breaking: lexicographically smallest ready node first.
    """
    indeg = {n: 0 for n in nodes}
    adj = {n: [] for n in nodes}
    for u, v in edges:
        adj[u].append(v)
        indeg[v] += 1
    # Bug 1: does not break ties lexicographically using a sorted queue.
    ready = [n for n, d in indeg.items() if d == 0]
    order = []
    while ready:
        cur = ready.pop()
        order.append(cur)
        for nxt in adj[cur]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                ready.append(nxt)
    # Bug 2: silently returns partial order instead of raising ValueError on cycle.
    # Bug 3: returns sum of all durations instead of longest-path duration.
    return {"order": order, "critical_path_duration": sum(nodes.values())}
'''


def _buggy_rate_limiter() -> str:
    return '''"""Starter sliding-window rate limiter with boundary and eviction bugs."""


class RateLimiter:
    def __init__(self, limit: int, window_s: float):
        self.limit = limit
        self.window_s = window_s
        self._events = {}

    def allow(self, key: str, ts: float) -> bool:
        """Allow at most `limit` requests in (ts - window_s, ts]."""
        bucket = self._events.setdefault(key, [])
        # Bug 1: keeps expired timestamps where t <= ts - window_s.
        bucket = [t for t in bucket if t >= ts - self.window_s]
        self._events[key] = bucket
        # Bug 2: allows limit + 1 requests because of <=.
        if len(bucket) <= self.limit:
            bucket.append(ts)
            return True
        return False

    def active_keys(self, now: float) -> list[str]:
        # Bug 3: does not prune expired events before reporting active keys.
        return sorted(self._events.keys())
'''


def _buggy_expr_eval() -> str:
    return '''"""Starter arithmetic expression evaluator with precedence and unary bugs."""
import re

_TOK = re.compile(r"\\s*(\\d+(?:\\.\\d+)?|\\*\\*|[()+\\-*/])\\s*")


def evaluate(expr: str) -> float:
    """Evaluate +, -, *, /, ** (right-assoc), unary -, and parentheses. Raise ZeroDivisionError on /0."""
    tokens = _TOK.findall(expr)
    if "".join(tokens) != re.sub(r"\\s+", "", expr):
        raise ValueError(f"invalid expression: {expr}")
    # Bug: naive left-to-right evaluator ignoring precedence, unary minus, and right-assoc **.
    if not tokens:
        raise ValueError("empty")
    val = float(tokens[0])
    i = 1
    while i < len(tokens):
        op = tokens[i]
        rhs = float(tokens[i + 1])
        if op == "+":
            val += rhs
        elif op == "-":
            val -= rhs
        elif op == "*":
            val *= rhs
        elif op == "/":
            val /= rhs
        elif op == "**":
            val = val ** rhs
        i += 2
    return val
'''


def _buggy_semver_lib() -> str:
    return '''"""Starter SemVer parser and range matcher with prerelease and caret bugs."""


def parse_version(text: str) -> tuple[int, int, int, tuple]:
    """Parse MAJOR.MINOR.PATCH[-prerelease]."""
    core, _, pre = text.partition("-")
    parts = [int(x) for x in core.split(".")]
    if len(parts) != 3:
        raise ValueError(f"invalid version: {text}")
    pre_parts = tuple(int(p) if p.isdigit() else p for p in pre.split(".")) if pre else ()
    return parts[0], parts[1], parts[2], pre_parts


def compare_versions(a: str, b: str) -> int:
    """Return -1 if a < b, 0 if a == b, 1 if a > b per SemVer 2.0."""
    va, vb = parse_version(a), parse_version(b)
    # Bug 1: treats any prerelease tuple as greater than empty tuple (release).
    if va < vb:
        return -1
    if va > vb:
        return 1
    return 0


def satisfies(version: str, constraint: str) -> bool:
    """Support exact, ^X.Y.Z, ~X.Y.Z, >=X.Y.Z, and comma-separated AND clauses."""
    # Bug 2: ignores comma-separated clauses and caret zero-major rules (^0.2.3 -> <0.3.0).
    if constraint.startswith("^"):
        base = parse_version(constraint[1:])
        v = parse_version(version)
        return v[:3] >= base[:3] and v[0] == base[0]
    return compare_versions(version, constraint) == 0
'''


def _app_ini() -> str:
    return """[base]
host = prod.internal
port = 8080
url = http://${base.host}:${base.port}
retries = 3

[api : base]
port = 9090
endpoint = ${api.url}/v2
timeout = 15

[worker : api]
concurrency = 4
health = ${worker.endpoint}/health
"""


def _costs_csv() -> str:
    rows = [
        "dept,team,quarter,amount",
        "Eng,Core,Q1,100.5",
        "Eng,Core,Q1,50.25",
        "Eng,Core,Q2,200.0",
        "Eng,Infra,Q1,75.0",
        "Eng,Infra,Q2,75.0",
        "Ops,Support,Q1,40.0",
        "Ops,Support,Q1,40.0",
        "Ops,Support,Q2,60.0",
        "Ops,,Q1,20.0",
        "Ops,,Q2,30.0",
    ]
    return "\n".join(rows) + "\n"


def _doc_md() -> str:
    return """# Guide

Intro text.

## Setup

```bash
# Not a heading
## Also not a heading
echo "ok"
```

## Setup

### Details

## Usage

### Details

### Details
"""


def _constraints_json() -> str:
    return json.dumps({
        "bin_capacity": 10,
        "items": [
            {"id": "a", "size": 6},
            {"id": "b", "size": 5},
            {"id": "c", "size": 4},
            {"id": "d", "size": 4},
            {"id": "e", "size": 3},
            {"id": "f", "size": 2},
        ],
        "incompatible": [["a", "c"], ["b", "d"]],
    }, indent=2) + "\n"


def _transit_json() -> str:
    return json.dumps({
        "transfer_penalty": 5,
        "edges": [
            {"from": "A", "to": "B", "line": "L1", "depart": 10, "duration": 15},
            {"from": "B", "to": "D", "line": "L1", "depart": 25, "duration": 20},
            {"from": "A", "to": "C", "line": "L2", "depart": 12, "duration": 10},
            {"from": "C", "to": "D", "line": "L2", "depart": 25, "duration": 12},
            {"from": "B", "to": "D", "line": "L2", "depart": 28, "duration": 8},
            {"from": "A", "to": "B", "line": "L1", "depart": 5, "duration": 10},
        ],
    }, indent=2) + "\n"


def _corpus_txt() -> str:
    lines = [
        "apple 10 100",
        "application 10 120",
        "apply 5 90",
        "apt 5 110",
        "banana 8 50",
        "band 8 70",
        "banner 3 60",
        "apple 2 130",
        "apply 5 95",
        "app 1 40",
    ]
    return "\n".join(lines) + "\n"


def _workflow_json() -> str:
    return json.dumps({
        "initial": "draft",
        "states": {
            "draft": {"timeout": 10, "on_timeout": "expired"},
            "review": {"timeout": 20, "on_timeout": "escalated"},
            "approved": {},
            "rejected": {},
            "expired": {},
            "escalated": {},
        },
        "transitions": [
            {"from": "draft", "event": "submit", "to": "review", "min_approvals": 0},
            {"from": "review", "event": "approve", "to": "approved", "min_approvals": 2},
            {"from": "review", "event": "reject", "to": "rejected", "min_approvals": 0},
            {"from": "escalated", "event": "approve", "to": "approved", "min_approvals": 1},
        ],
    }, indent=2) + "\n"


def _workflow_events_jsonl() -> str:
    events = [
        {"t": 0, "event": "submit"},
        {"t": 5, "event": "approve"},
        {"t": 30, "event": "approve"},
    ]
    return "".join(json.dumps(e) + "\n" for e in events)


def _schema_json() -> str:
    return json.dumps({
        "required": ["id", "email", "age", "role"],
        "fields": {
            "id": {"type": "int", "min": 1},
            "email": {"type": "str", "pattern": r"^[^@]+@[^@]+\.[^@]+$"},
            "age": {"type": "int", "min": 18, "max": 120},
            "role": {"type": "enum", "values": ["admin", "user", "guest"]},
            "discount": {"type": "float", "min": 0.0, "max": 0.5},
        },
        "cross_rules": [
            {"if_field": "role", "equals": "guest", "forbid_field": "discount"},
        ],
    }, indent=2) + "\n"


def _records_jsonl() -> str:
    rows = [
        {"id": "1", "email": "a@example.com", "age": "30", "role": "user", "discount": "0.1"},
        {"id": 2, "email": "bad-email", "age": 25, "role": "user"},
        {"id": 3, "email": "g@example.com", "age": 20, "role": "guest", "discount": 0.2},
        {"id": 4, "email": "c@example.com", "age": 17, "role": "admin"},
        {"id": 5, "email": "d@example.com", "age": 45, "role": "admin", "discount": 0.5},
        {"id": 6, "email": "e@example.com", "age": 45, "role": "invalid"},
    ]
    return "".join(json.dumps(r) + "\n" for r in rows)


# --- Verifiers (deterministic unit-test oracles) ---

def _verify_t01(ws: Path):
    mod = _load_module(ws / "solution.py", "sol_t01")
    out = mod.reconcile(str(ws / "ledger.csv"), str(ws / "rates.json"))
    # Expected settled net USD per account:
    # acct_a: +100 +55 -25 +55 +100 -25 -5.5 -11 = 243.5
    # acct_b: +50 -18.75 +22 -18.75 -5.5 = 29.0
    # acct_c: +15 +15 +12.5 -5.5 +30 = 67.0
    return _run_checks([
        ("acct_a", lambda: _assert_close(out["acct_a"], 243.5)),
        ("acct_b", lambda: _assert_close(out["acct_b"], 29.0)),
        ("acct_c", lambda: _assert_close(out["acct_c"], 67.0)),
        ("keys", lambda: _assert_eq(set(out.keys()), {"acct_a", "acct_b", "acct_c"})),
        ("custom_input", lambda: _check_t01_custom(ws, mod)),
    ])


def _check_t01_custom(ws: Path, mod):
    p = ws / "_oracle_tmp_t01.csv"
    try:
        p.write_text("tx_id,account,currency,amount,kind,status\n1,x,EUR,10,charge,settled\n2,x,EUR,10,charge,settled\n3,x,USD,2,fee,settled\n4,x,USD,5,refund,pending\n")
        res = mod.reconcile(str(p), str(ws / "rates.json"))
        _assert_close(res["x"], 20.0)
    finally:
        p.unlink(missing_ok=True)


def _verify_t02(ws: Path):
    mod = _load_module(ws / "solution.py", "sol_t02")
    out = mod.analyze_logs(str(ws / "service.log"))
    # 20 lines; sorted latencies: [5,5,5,12,14,15,18,22,30,40,45,180,210,210,250,260,300,320,320,500]
    # nearest-rank p95 (ceil(0.95*20)=19 -> index 18 -> 320); error>=500 burst windows >=3 consecutive within <=2s gap:
    # (1002..1004, len 3), (1011..1014, len 4). Top error code: 502 (3), 503 (3) -> tie-break smaller code -> 502.
    return _run_checks([
        ("total_requests", lambda: _assert_eq(out["total_requests"], 20)),
        ("error_count", lambda: _assert_eq(out["error_count"], 9)),
        ("p95_latency", lambda: _assert_eq(out["p95_latency"], 320)),
        ("burst_windows", lambda: _assert_eq(out["burst_windows"], [(1002, 1004, 3), (1011, 1014, 4)])),
        ("top_error_code", lambda: _assert_eq(out["top_error_code"], 502)),
    ])


def _verify_t03(ws: Path):
    mod = _load_module(ws / "solution.py", "sol_t03")
    out = mod.compute_fifo(str(ws / "events.csv"))
    # SKU A: buy 10@5, buy 10@8 -> sell 12 (10@5 + 2@8 = 66, rem 8@8)
    # return 2 (restore most recently consumed: 2@8 -> rem 10@8, cogs=66-16=50)
    # sell 6 (6@8 = 48 -> cogs=98, rem 4@8) -> buy 4@9 (rem 4@8, 4@9) -> sell 5 (4@8 + 1@9 = 41 -> cogs=139, rem 3@9 = 27)
    # SKU B: buy 5@10, 5@10, 5@12 -> sell 8 (80, rem 2@10, 5@12) -> sell 4 (2@10+2@12=44 -> cogs=124, rem 3@12 = 36)
    return _run_checks([
        ("A_cogs", lambda: _assert_close(out["A"]["cogs"], 139.0)),
        ("A_ending_qty", lambda: _assert_eq(out["A"]["ending_qty"], 3)),
        ("A_ending_value", lambda: _assert_close(out["A"]["ending_value"], 27.0)),
        ("B_cogs", lambda: _assert_close(out["B"]["cogs"], 124.0)),
        ("B_ending_value", lambda: _assert_close(out["B"]["ending_value"], 36.0)),
    ])


def _verify_t04(ws: Path):
    mod = _load_module(ws / "solution.py", "sol_t04")
    out = mod.find_conflicts(str(ws / "bookings.csv"))
    # R1 in UTC: B1 [09:00,10:00), B2 [09:30,10:30), B3 [10:00,11:00), B4 [10:30,11:30)
    # conflicts R1: (B1,B2), (B2,B3), (B3,B4). R2 UTC: B5 [10:00,11:00), B6 [10:30,12:00), B7 [11:00,11:30), B8 [12:00,13:00)
    # conflicts R2: (B5,B6), (B6,B7).
    # Total covered minutes: R1 [09:00,11:30)=150, R2 [10:00,13:00)=180.
    return _run_checks([
        ("R1_conflicts", lambda: _assert_eq(sorted(out["conflicts"]["R1"]), [("B1", "B2"), ("B2", "B3"), ("B3", "B4")])),
        ("R2_conflicts", lambda: _assert_eq(sorted(out["conflicts"]["R2"]), [("B5", "B6"), ("B6", "B7")])),
        ("R1_minutes", lambda: _assert_eq(out["covered_minutes"]["R1"], 150)),
        ("R2_minutes", lambda: _assert_eq(out["covered_minutes"]["R2"], 180)),
    ])


def _verify_t05(ws: Path):
    mod = _load_module(ws / "solution.py", "sol_t05")
    out = mod.summarize_survey(str(ws / "responses.jsonl"))
    # Latest per respondent (case-normalized region, drop non-numeric/null scores):
    # NA: u1=5, u5=4 (u8 dropped) -> n=2, mean=4.5, median=4.5
    # EU: u2=4, u6=4, u7=2 (u3 dropped) -> n=3, mean=3.3333, median=4.0
    # APAC: u4=4, u9=5, u10=3 -> n=3, mean=4.0, median=4.0
    return _run_checks([
        ("NA", lambda: (_assert_eq(out["NA"]["count"], 2), _assert_close(out["NA"]["mean"], 4.5), _assert_close(out["NA"]["median"], 4.5))),
        ("EU", lambda: (_assert_eq(out["EU"]["count"], 3), _assert_close(out["EU"]["mean"], 10 / 3), _assert_close(out["EU"]["median"], 4.0))),
        ("APAC", lambda: (_assert_eq(out["APAC"]["count"], 3), _assert_close(out["APAC"]["mean"], 4.0), _assert_close(out["APAC"]["median"], 4.0))),
        ("dropped", lambda: _assert_eq(out["dropped_count"], 2)),
    ])


def _verify_t06(ws: Path):
    mod = _load_module(ws / "interval_lib.py", "sol_t06")
    return _run_checks([
        ("touching", lambda: _assert_eq(mod.merge_intervals([(1, 3), (3, 5), (7, 9)]), [(1, 5), (7, 9)])),
        ("nested", lambda: _assert_eq(mod.merge_intervals([(1, 10), (2, 4), (5, 8)]), [(1, 10)])),
        ("negative", lambda: _assert_eq(mod.merge_intervals([(-5, -2), (-2, 0), (-10, -6)]), [(-10, -6), (-5, 0)])),
        ("subtract_middle", lambda: _assert_eq(mod.subtract_intervals([(0, 10)], [(3, 7)]), [(0, 3), (7, 10)])),
        ("subtract_multi", lambda: _assert_eq(mod.subtract_intervals([(0, 5), (5, 10)], [(2, 4), (6, 8)]), [(0, 2), (4, 6), (8, 10)])),
    ])


def _verify_t07(ws: Path):
    mod = _load_module(ws / "dag_scheduler.py", "sol_t07")
    res = mod.schedule({"c": 2, "a": 3, "b": 4, "d": 5}, [("a", "d"), ("b", "d"), ("c", "b")])
    return _run_checks([
        ("lex_order", lambda: _assert_eq(res["order"], ["a", "c", "b", "d"])),
        ("critical_path", lambda: _assert_eq(res["critical_path_duration"], 11)),  # c(2)->b(4)->d(5)=11
        ("disconnected", lambda: _assert_eq(mod.schedule({"z": 1, "a": 10}, [])["critical_path_duration"], 10)),
        ("cycle_raises", lambda: _assert_raises(ValueError, lambda: mod.schedule({"a": 1, "b": 1}, [("a", "b"), ("b", "a")]))),
    ])


def _verify_t08(ws: Path):
    mod = _load_module(ws / "rate_limiter.py", "sol_t08")
    rl = mod.RateLimiter(2, 10.0)
    r1 = [rl.allow("k1", 0.0), rl.allow("k1", 5.0), rl.allow("k1", 9.9), rl.allow("k1", 10.0)]
    rl.allow("k2", 1.0)
    return _run_checks([
        ("boundary_and_cap", lambda: _assert_eq(r1, [True, True, False, True])),
        ("active_keys_pruned", lambda: _assert_eq(rl.active_keys(11.0), ["k1"])),
        ("all_expired", lambda: _assert_eq(rl.active_keys(25.0), [])),
        ("independent_keys", lambda: _assert_eq(rl.allow("k3", 25.0), True)),
    ])


def _verify_t09(ws: Path):
    mod = _load_module(ws / "expr_eval.py", "sol_t09")
    return _run_checks([
        ("precedence", lambda: _assert_close(mod.evaluate("2 + 3 * 4 - 6 / 2"), 11.0)),
        ("parens", lambda: _assert_close(mod.evaluate("(2 + 3) * (4 - 1)"), 15.0)),
        ("unary", lambda: _assert_close(mod.evaluate("-3 + 5 * -2"), -13.0)),
        ("right_assoc_pow", lambda: _assert_close(mod.evaluate("2 ** 3 ** 2"), 512.0)),
        ("unary_pow", lambda: _assert_close(mod.evaluate("-2 ** 2"), -4.0)),
        ("div_zero", lambda: _assert_raises(ZeroDivisionError, lambda: mod.evaluate("10 / (3 - 3)"))),
    ])


def _verify_t10(ws: Path):
    mod = _load_module(ws / "semver_lib.py", "sol_t10")
    return _run_checks([
        ("prerelease_lt_release", lambda: _assert_eq(mod.compare_versions("1.0.0-alpha.1", "1.0.0"), -1)),
        ("prerelease_num_vs_str", lambda: _assert_eq(mod.compare_versions("1.0.0-1", "1.0.0-alpha"), -1)),
        ("caret_zero_major", lambda: (_assert_eq(mod.satisfies("0.2.9", "^0.2.3"), True), _assert_eq(mod.satisfies("0.3.0", "^0.2.3"), False))),
        ("tilde", lambda: (_assert_eq(mod.satisfies("1.2.9", "~1.2.3"), True), _assert_eq(mod.satisfies("1.3.0", "~1.2.3"), False))),
        ("compound", lambda: (_assert_eq(mod.satisfies("1.5.0", ">=1.2.0,<2.0.0"), True), _assert_eq(mod.satisfies("2.0.0", ">=1.2.0,<2.0.0"), False))),
    ])


def _verify_t11(ws: Path):
    mod = _load_module(ws / "solution.py", "sol_t11")
    cfg = mod.load_config(str(ws / "app.ini"))
    return _run_checks([
        ("base_url", lambda: _assert_eq(cfg["base"]["url"], "http://prod.internal:8080")),
        ("api_inherit_and_override", lambda: (_assert_eq(cfg["api"]["host"], "prod.internal"), _assert_eq(cfg["api"]["port"], "9090"))),
        ("api_endpoint", lambda: _assert_eq(cfg["api"]["endpoint"], "http://prod.internal:8080/v2")),
        ("worker_health", lambda: _assert_eq(cfg["worker"]["health"], "http://prod.internal:8080/v2/health")),
        ("cycle_detect", lambda: _check_t11_cycle(ws, mod)),
    ])


def _check_t11_cycle(ws: Path, mod):
    p = ws / "_oracle_cycle.ini"
    try:
        p.write_text("[a : b]\nx = 1\n[b : a]\ny = 2\n")
        _assert_raises(ValueError, lambda: mod.load_config(str(p)))
    finally:
        p.unlink(missing_ok=True)


def _verify_t12(ws: Path):
    mod = _load_module(ws / "solution.py", "sol_t12")
    out = mod.build_pivot(str(ws / "costs.csv"))
    return _run_checks([
        ("eng_core", lambda: _assert_eq(out["Eng"]["Core"], {"Q1": 150.75, "Q2": 200.0, "total": 350.75})),
        ("eng_subtotal", lambda: _assert_eq(out["Eng"]["_subtotal"], {"Q1": 225.75, "Q2": 275.0, "total": 500.75})),
        ("ops_unassigned", lambda: _assert_eq(out["Ops"]["UNASSIGNED"], {"Q1": 20.0, "Q2": 30.0, "total": 50.0})),
        ("grand_total", lambda: _assert_eq(out["_grand_total"], {"Q1": 325.75, "Q2": 365.0, "total": 690.75})),
    ])


def _verify_t13(ws: Path):
    mod = _load_module(ws / "solution.py", "sol_t13")
    toc = mod.extract_toc(str(ws / "doc.md"))
    expected = [
        {"level": 1, "title": "Guide", "slug": "guide"},
        {"level": 2, "title": "Setup", "slug": "setup"},
        {"level": 2, "title": "Setup", "slug": "setup-1"},
        {"level": 3, "title": "Details", "slug": "details"},
        {"level": 2, "title": "Usage", "slug": "usage"},
        {"level": 3, "title": "Details", "slug": "details-1"},
        {"level": 3, "title": "Details", "slug": "details-2"},
    ]
    return _run_checks([
        ("toc_exact", lambda: _assert_eq(toc, expected)),
        ("ignores_fence", lambda: _assert_eq(len(toc), 7)),
    ])


def _verify_t14(ws: Path):
    mod = _load_module(ws / "solution.py", "sol_t14")
    orig = "a\nb\nc\nd\ne\nf\n"
    patch = "@@ -1,3 +1,4 @@\n a\n-b\n+B1\n+B2\n c\n@@ -5,2 +6,2 @@\n e\n-f\n+F\n"
    bad_patch = "@@ -1,2 +1,2 @@\n a\n-WRONG\n+x\n"
    return _run_checks([
        ("multi_hunk", lambda: _assert_eq(mod.apply_patch(orig, patch), "a\nB1\nB2\nc\nd\ne\nF\n")),
        ("context_mismatch", lambda: _assert_raises(ValueError, lambda: mod.apply_patch(orig, bad_patch))),
    ])


def _verify_t15(ws: Path):
    mod = _load_module(ws / "solution.py", "sol_t15")
    r1 = mod.next_runs("*/15 9-10 * * *", "2026-01-01T09:05:00Z", 4)
    r2 = mod.next_runs("0 0 1 1,6 *", "2026-01-01T00:00:00Z", 3)
    return _run_checks([
        ("step_range", lambda: _assert_eq(r1, ["2026-01-01T09:15:00Z", "2026-01-01T09:30:00Z", "2026-01-01T09:45:00Z", "2026-01-01T10:00:00Z"])),
        ("strictly_after_start", lambda: _assert_eq(r2, ["2026-06-01T00:00:00Z", "2027-01-01T00:00:00Z", "2027-06-01T00:00:00Z"])),
        ("invalid_cron", lambda: _assert_raises(ValueError, lambda: mod.next_runs("99 * * * *", "2026-01-01T00:00:00Z", 1))),
    ])


def _verify_t16(ws: Path):
    mod = _load_module(ws / "solution.py", "sol_t16")
    bins = mod.pack_items(str(ws / "constraints.json"))
    cfg = json.loads((ws / "constraints.json").read_text())
    sizes = {it["id"]: it["size"] for it in cfg["items"]}
    bad = {frozenset(p) for p in cfg["incompatible"]}
    all_ids = [x for b in bins for x in b]
    return _run_checks([
        ("all_items_once", lambda: _assert_eq(sorted(all_ids), sorted(sizes.keys()))),
        ("capacity_respected", lambda: _assert_eq(all(sum(sizes[x] for x in b) <= cfg["bin_capacity"] for b in bins), True)),
        ("incompat_respected", lambda: _assert_eq(all(frozenset((x, y)) not in bad for b in bins for x in b for y in b), True)),
        ("optimal_3_bins", lambda: _assert_eq(len(bins) <= 3, True)),  # total size=24, cap=10 -> min 3 bins
    ])


def _verify_t17(ws: Path):
    mod = _load_module(ws / "solution.py", "sol_t17")
    # From A at t=8 to D:
    # Option 1 (L1): A->B dep 10 arr 25, B->D dep 25 (same line L1, 0 penalty) arr 45 -> total arrival 45.
    # Option 2 (L2): A->C dep 12 arr 22, C->D dep 25 (same line L2, 0 penalty) arr 37 -> total arrival 37 (BEST!).
    # Option 3 (L1->L2): A->B arr 25, transfer penalty 5 -> earliest board L2 is 30, misses B->D dep 28!
    r1 = mod.best_route(str(ws / "transit.json"), "A", "D", 8)
    r2 = mod.best_route(str(ws / "transit.json"), "A", "D", 11)
    r3 = mod.best_route(str(ws / "transit.json"), "A", "D", 20)
    return _run_checks([
        ("best_from_8", lambda: (_assert_eq(r1["arrival"], 37), _assert_eq(r1["path"], ["A", "C", "D"]))),
        ("best_from_11", lambda: (_assert_eq(r2["arrival"], 37), _assert_eq(r2["path"], ["A", "C", "D"]))),
        ("unreachable", lambda: _assert_eq(r3, None)),
    ])


def _verify_t18(ws: Path):
    mod = _load_module(ws / "solution.py", "sol_t18")
    ac = mod.AutoCompleter(str(ws / "corpus.txt"))
    # Aggregated: apple freq=12 rec=130, application freq=10 rec=120, apply freq=10 rec=95, apt freq=5 rec=110, app freq=1 rec=40
    return _run_checks([
        ("prefix_rank", lambda: _assert_eq(ac.suggest("app", k=3), ["apple", "application", "apply"])),
        ("tie_by_recency", lambda: _assert_eq(ac.suggest("ban", k=3), ["band", "banana", "banner"])),
        ("fuzzy_fallback", lambda: _assert_eq(ac.suggest("aple", k=2), ["apple"])),
        ("empty_miss", lambda: _assert_eq(ac.suggest("zzzz", k=2), [])),
    ])


def _verify_t19(ws: Path):
    mod = _load_module(ws / "solution.py", "sol_t19")
    out = mod.run_workflow(str(ws / "workflow.json"), str(ws / "events.jsonl"))
    # t=0 submit -> review (entered at 0, timeout 20 -> escalates at t=20)
    # t=5 approve -> approvals=1 (<2, stays in review)
    # t=20 timeout -> escalated (before t=30 event!)
    # t=30 approve -> approvals becomes 2 >= 1 (min_approvals for escalated->approved) -> approved!
    return _run_checks([
        ("final_state", lambda: _assert_eq(out["final_state"], "approved")),
        ("history", lambda: _assert_eq(out["history"], ["draft", "review", "escalated", "approved"])),
    ])


def _verify_t20(ws: Path):
    mod = _load_module(ws / "solution.py", "sol_t20")
    out = mod.validate_batch(str(ws / "schema.json"), str(ws / "records.jsonl"))
    return _run_checks([
        ("valid_count", lambda: _assert_eq(len(out["valid"]), 2)),
        ("valid_ids_coerced", lambda: _assert_eq([r["id"] for r in out["valid"]], [1, 5])),
        ("valid_types", lambda: (_assert_eq(type(out["valid"][0]["age"]), int), _assert_close(out["valid"][0]["discount"], 0.1))),
        ("invalid_count", lambda: _assert_eq(len(out["invalid"]), 4)),
        ("invalid_indices", lambda: _assert_eq([e["index"] for e in out["invalid"]], [1, 2, 3, 5])),
    ])


def _assert_eq(a, b):
    if a != b:
        raise AssertionError(f"{a!r} != {b!r}")


def _assert_close(a, b, tol=1e-6):
    if not isinstance(a, (int, float)) or abs(float(a) - float(b)) > tol:
        raise AssertionError(f"{a!r} not within {tol} of {b!r}")


def _assert_raises(exc_type, fn):
    try:
        fn()
    except exc_type:
        return
    raise AssertionError(f"expected {exc_type.__name__}")


TASKS: list[TaskSpec] = [
    TaskSpec(
        "t01_ledger_reconcile", "data",
        "Inspect `ledger.csv` and `rates.json`. Write `solution.py` with `reconcile(ledger_path, rates_path) -> dict[str, float]` returning settled net USD balance per account (`charge` adds, `refund` and `fee` subtract; ignore non-`settled` rows; convert currencies using `rates.json`).",
        {"ledger.csv": _ledger_csv(), "rates.json": _rates_json()},
        _verify_t01,
    ),
    TaskSpec(
        "t02_log_incident_window", "data",
        "Inspect `service.log` (`<ts_sec> <method> <path> <status> <latency_ms>`). Write `solution.py` with `analyze_logs(path) -> dict` returning `total_requests`, `error_count` (status>=500), `p95_latency` (nearest-rank ceil(0.95*N)), `burst_windows` (list of `(start_ts, end_ts, count)` for maximal runs of >=3 error lines with consecutive timestamp gap <=2s), and `top_error_code` (most frequent status>=500, ties broken by smaller integer code).",
        {"service.log": _service_log()},
        _verify_t02,
    ),
    TaskSpec(
        "t03_inventory_fifo", "data",
        "Inspect `events.csv`. Write `solution.py` with `compute_fifo(path) -> dict[str, dict]` per SKU with `cogs`, `ending_qty`, `ending_value`. Process rows in file order: `buy` appends a lot; `sell` consumes oldest lots FIFO adding to `cogs`; `return` restores the most recently consumed units back to the front of inventory at their consumed cost and subtracts that cost from `cogs`.",
        {"events.csv": _fifo_csv()},
        _verify_t03,
    ),
    TaskSpec(
        "t04_schedule_conflicts", "data",
        "Inspect `bookings.csv` (ISO-8601 timestamps with offsets, half-open `[start, end)`). Write `solution.py` with `find_conflicts(path) -> dict` returning `conflicts` (`room -> sorted list of overlapping (id1, id2)` with `id1 < id2`, touching intervals do NOT overlap) and `covered_minutes` (`room -> total merged occupied minutes as int`).",
        {"bookings.csv": _bookings_csv()},
        _verify_t04,
    ),
    TaskSpec(
        "t05_survey_crosstab", "data",
        "Inspect `responses.jsonl`. Write `solution.py` with `summarize_survey(path) -> dict` keeping only the highest `seq` record per `respondent`, normalizing `region` to uppercase, dropping records whose final `score` is not numeric (`int`/`float`), and returning per-region `{\"count\", \"mean\", \"median\"}` plus top-level `dropped_count`.",
        {"responses.jsonl": _survey_jsonl()},
        _verify_t05,
    ),
    TaskSpec(
        "t06_fix_interval_merger", "debug",
        "Inspect and fix all bugs in `interval_lib.py` so `merge_intervals` merges overlapping and touching intervals and preserves maximum endpoints, and `subtract_intervals` handles half-open subtraction including middle splits.",
        {"interval_lib.py": _buggy_interval_lib()},
        _verify_t06,
    ),
    TaskSpec(
        "t07_fix_dag_scheduler", "debug",
        "Inspect and fix all bugs in `dag_scheduler.py` so `schedule(nodes, edges)` produces the lexicographically smallest topological order, raises `ValueError` on cycles, and computes the exact longest-path (`critical_path_duration`) over node durations.",
        {"dag_scheduler.py": _buggy_dag_scheduler()},
        _verify_t07,
    ),
    TaskSpec(
        "t08_fix_rate_limiter", "debug",
        "Inspect and fix all bugs in `rate_limiter.py` so `RateLimiter(limit, window_s)` allows at most `limit` events in `(ts - window_s, ts]` (strictly excluding `t <= ts - window_s`) and `active_keys(now)` returns only keys with non-expired events.",
        {"rate_limiter.py": _buggy_rate_limiter()},
        _verify_t08,
    ),
    TaskSpec(
        "t09_fix_expr_eval", "debug",
        "Inspect and fix `expr_eval.py` so `evaluate(expr)` properly parses parentheses, unary minus (lower precedence than `**`, so `-2**2 == -4`), right-associative `**`, `*`/`/`, `+`/`-`, and raises `ZeroDivisionError` on division by zero.",
        {"expr_eval.py": _buggy_expr_eval()},
        _verify_t09,
    ),
    TaskSpec(
        "t10_fix_semver_resolver", "debug",
        "Inspect and fix `semver_lib.py` so `compare_versions` obeys SemVer 2.0 prerelease precedence (prerelease < release; numeric identifiers < non-numeric) and `satisfies` supports comma-separated AND clauses, `>=`, `<`, `~`, and `^` (including `^0.Y.Z` -> `<0.(Y+1).0`).",
        {"semver_lib.py": _buggy_semver_lib()},
        _verify_t10,
    ),
    TaskSpec(
        "t11_ini_inheritance", "format",
        "Inspect `app.ini`. Write `solution.py` with `load_config(path) -> dict[str, dict[str, str]]` supporting `[child : parent]` section inheritance, `${section.key}` interpolation (resolved against the referenced section's values), and raising `ValueError` on inheritance or interpolation cycles.",
        {"app.ini": _app_ini()},
        _verify_t11,
    ),
    TaskSpec(
        "t12_csv_sql_pivot", "format",
        "Inspect `costs.csv`. Write `solution.py` with `build_pivot(path) -> dict` mapping each `dept` to team dicts (blank team -> `'UNASSIGNED'`) with `Q1`, `Q2`, `total` rounded to 2 decimals, plus `_subtotal` per dept and top-level `_grand_total`.",
        {"costs.csv": _costs_csv()},
        _verify_t12,
    ),
    TaskSpec(
        "t13_markdown_toc_links", "format",
        "Inspect `doc.md`. Write `solution.py` with `extract_toc(path) -> list[dict]` returning `{\"level\", \"title\", \"slug\"}` for ATX headings outside fenced code blocks (` ``` `), with lowercase hyphenated GitHub slugs and `-1`, `-2`, ... suffixes for duplicate slugs.",
        {"doc.md": _doc_md()},
        _verify_t13,
    ),
    TaskSpec(
        "t14_diff_patch_apply", "format",
        "Write `solution.py` with `apply_patch(original_text: str, patch_text: str) -> str` that parses multi-hunk unified diffs (`@@ -old_start,old_count +new_start,new_count @@`), verifies context and removed lines match `original_text` (raising `ValueError` on mismatch), and applies all hunks with accurate line offsets.",
        {"README.txt": "Implement apply_patch(original_text, patch_text) in solution.py.\n"},
        _verify_t14,
    ),
    TaskSpec(
        "t15_cron_next_runs", "format",
        "Write `solution.py` with `next_runs(expr: str, start_iso: str, k: int) -> list[str]` parsing 5-field cron (`minute hour dom month dow` with `*`, `a-b`, `*/s`, `a-b/s`, lists) and returning the next `k` UTC firing times strictly after `start_iso` as `YYYY-MM-DDTHH:MM:SSZ`. Raise `ValueError` on invalid fields.",
        {"README.txt": "Implement next_runs(expr, start_iso, k) in solution.py.\n"},
        _verify_t15,
    ),
    TaskSpec(
        "t16_bin_packing_audit", "algo",
        "Inspect `constraints.json`. Write `solution.py` with `pack_items(path) -> list[list[str]]` packing every item id into bins of capacity `bin_capacity` without placing any `incompatible` pair in the same bin, minimizing bin count (must achieve <=3 bins on `constraints.json`).",
        {"constraints.json": _constraints_json()},
        _verify_t16,
    ),
    TaskSpec(
        "t17_graph_min_cost_route", "algo",
        "Inspect `transit.json`. Write `solution.py` with `best_route(path, src, dst, start_t)` returning `{\"arrival\": int, \"path\": list[str]}` for the earliest-arrival route from `src` to `dst` starting at `start_t`. Boarding an edge requires `current_t + (transfer_penalty if changing line else 0) <= edge.depart`. Return `None` if unreachable.",
        {"transit.json": _transit_json()},
        _verify_t17,
    ),
    TaskSpec(
        "t18_trie_autocomplete", "algo",
        "Inspect `corpus.txt` (`<word> <freq> <recency>`). Write `solution.py` with class `AutoCompleter(path)` aggregating duplicate words (summing `freq`, taking max `recency`) and method `suggest(query: str, k: int) -> list[str]` returning top `k` prefix matches sorted by `(-freq, -recency, word)`; if no prefix matches exist, fall back to words within Levenshtein edit distance 1.",
        {"corpus.txt": _corpus_txt()},
        _verify_t18,
    ),
    TaskSpec(
        "t19_state_machine_sim", "algo",
        "Inspect `workflow.json` and `events.jsonl`. Write `solution.py` with `run_workflow(wf_path, ev_path) -> dict` returning `{\"final_state\", \"history\"}` (sequence of entered states starting with `initial`). Process state timeouts strictly before later events (an `approve` event increments approval count before checking `min_approvals`; transitioning resets the timeout clock to transition time).",
        {"workflow.json": _workflow_json(), "events.jsonl": _workflow_events_jsonl()},
        _verify_t19,
    ),
    TaskSpec(
        "t20_table_schema_validator", "algo",
        "Inspect `schema.json` and `records.jsonl`. Write `solution.py` with `validate_batch(schema_path, records_path) -> dict` returning `{\"valid\": list[dict], \"invalid\": list[dict]}`. Coerce numeric strings for `int`/`float`, enforce `required`, `min`/`max`, `pattern`, `enum`, and `cross_rules` (`if_field == equals` forbids `forbid_field`). Each invalid entry has `{\"index\": i, \"errors\": [...]}`.",
        {"schema.json": _schema_json(), "records.jsonl": _records_jsonl()},
        _verify_t20,
    ),
]

TASK_MAP: dict[str, TaskSpec] = {t.task_id: t for t in TASKS}


def smoke_task_ids() -> list[str]:
    return ["t01_ledger_reconcile", "t06_fix_interval_merger"]


def setup_task_workspace(task_id: str, destination: Path) -> TaskSpec:
    spec = TASK_MAP[task_id]
    destination.mkdir(parents=True, exist_ok=True)
    for rel, content in spec.files.items():
        target = destination / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    return spec


def verify_task(task_id: str, workspace: Path) -> dict:
    spec = TASK_MAP[task_id]
    try:
        passed, total, errors = spec.verifier(workspace)
    except Exception as exc:  # noqa: BLE001
        return {
            "task_id": task_id,
            "passed": False,
            "passed_tests": 0,
            "total_tests": 1,
            "score": 0.0,
            "errors": [f"load_error: {type(exc).__name__}: {exc}", traceback.format_exc(limit=3)],
        }
    return {
        "task_id": task_id,
        "passed": passed == total and total > 0,
        "passed_tests": passed,
        "total_tests": total,
        "score": round(passed / total, 4) if total else 0.0,
        "errors": errors,
    }
