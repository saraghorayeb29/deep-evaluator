#!/usr/bin/env python3
"""Regenerate tool_descriptions.json from the AppWorld api_docs.

Run once, by hand, when the benchmark's tool set changes. The reviewer HTML build reads
the committed JSON rather than the api_docs tree, because that tree lives under the
results directory and gets reorganized between runs.

    python3 extract_tool_descriptions.py \\
        ../../../deep-evaluator-results/execution/deferred/appworld/data-root/data/api_docs/function_calling

The names in api_docs are the same `app__api` strings the trace records, so no
normalization happens here or at build time.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

# Codex's own tools, which are not in the AppWorld docs. Worded to match the api_docs
# register: what the tool does, one line, no claim about why the agent used it.
BUILTINS = {
    "shell": "Run a command in the sandbox shell and return its output.",
    "exec_command": "Run a command in the sandbox shell and return its output.",
    "update_plan": "Record or revise the agent's own step-by-step plan for the task.",
    "apply_patch": "Create, modify, or delete files by applying a patch.",
    "view_image": "Load an image file from the sandbox into the agent's context.",
}


def collect(docs: Path) -> dict[str, str]:
    found: dict[str, str] = {}
    for path in sorted(docs.glob("*.json")):
        entries = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(entries, list):
            continue
        for entry in entries:
            function = entry.get("function") if isinstance(entry, dict) else None
            if not isinstance(function, dict):
                continue
            name, description = function.get("name"), function.get("description")
            if not (isinstance(name, str) and isinstance(description, str)):
                continue
            # First line only: a few descriptions carry a trailing usage note.
            found[name] = description.strip().splitlines()[0].strip()
    return found


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("api_docs", type=Path, help="path to api_docs/function_calling")
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("tool_descriptions.json"))
    args = parser.parse_args()

    descriptions = collect(args.api_docs)
    overlap = sorted(set(descriptions) & set(BUILTINS))
    if overlap:
        raise ValueError(f"builtin names collide with api_docs entries: {overlap}")
    descriptions.update(BUILTINS)

    payload = {
        "source": "AppWorld api_docs/function_calling, plus Codex built-in tools",
        "tools": dict(sorted(descriptions.items())),
    }
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {len(descriptions)} descriptions to {args.output}")


if __name__ == "__main__":
    main()
