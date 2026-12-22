"""Ablation A1, "LLM judge, not agent": Deep Evaluator minus the agent harness.

One plain model call per judgment. Everything else is the full method's:
the evidence workspace and blinding (``prepare_evidence_workspace``), the
frozen model, the frozen prompt with two shell-interface clauses substituted,
the same validator, and the same schedule and majority rule downstream. No
attribution, since there is no session to continue.

Evidence is rendered inline, every file, never truncated: UTF-8 as text
headed ``=== <path> ===``; PNG/JPEG/GIF/WebP as native image parts; other
binaries as base64. If the provider refuses the request as too long the
judgment is ``not_judgeable``; nothing is retried with less evidence.

Per judgment on disk, as for the full method: ``comparison_prompt.txt``,
``comparison_raw.json`` (gateway response with token usage) and
``comparison_verdict.json`` (the response text, as the frame reads it for every
method); the evidence sent is ``workspace/evidence/``.
"""

from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

from experiments.evaluator.codex_full_trace_judge import InputRefusal, build_prompt, prepare_evidence_workspace
from experiments.evaluator.common import DEFAULT_MODEL, verdict_from_message

METHOD = "a1_llm_judge_not_agent"
DEFAULT_TIMEOUT = 900
NATIVE_IMAGE_TYPES = {"image/png", "image/jpeg", "image/gif", "image/webp"}

#: (frozen clause, A1 clause). Both concern the shell interface only; a test
#: asserts that undoing these restores ``build_prompt()`` byte for byte.
PROMPT_SUBSTITUTIONS = (
    (
        "Work only from the evidence directory. Inspect\nboth versions with shell commands before deciding.",
        "Work only from the evidence provided below. Read\nboth versions in full before deciding.",
    ),
    (
        "\nThe evidence is under ./evidence. Begin by listing its files, then inspect both versions.",
        "\nThe evidence follows, one file at a time, in the form\n=== <path> ===\n<content>\nfor both versions. Read it all, then answer.",
    ),
)


class ProviderTooLong(RuntimeError):
    """The provider refused the request as exceeding its context window."""


COMPARISON_SCHEMA = json.loads((Path(__file__).resolve().parents[1] / "evaluator" / "schemas" / "comparison.json").read_text())


def build_a1_prompt() -> str:
    prompt = build_prompt()
    for old, new in PROMPT_SUBSTITUTIONS:
        if prompt.count(old) != 1:
            raise RuntimeError(f"frozen prompt no longer contains the clause exactly once: {old!r}")
        prompt = prompt.replace(old, new)
    return prompt


def render_evidence(evidence_root: Path) -> list[dict]:
    """Every file under the evidence root as OpenAI-style content parts, in sorted path order."""
    parts: list[dict] = []
    for path in sorted(p for p in Path(evidence_root).rglob("*") if p.is_file()):
        rel = path.relative_to(evidence_root).as_posix()
        data = path.read_bytes()
        mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        try:
            parts.append({"type": "text", "text": f"=== {rel} ===\n{data.decode('utf-8')}\n"})
        except UnicodeDecodeError:
            b64 = base64.b64encode(data).decode()
            if mime in NATIVE_IMAGE_TYPES:
                parts.append({"type": "text", "text": f"=== {rel} === (image, sent natively below)\n"})
                parts.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}})
            else:
                parts.append({"type": "text", "text": f"=== {rel} === (binary {mime}, base64, {len(data)} bytes)\n{b64}\n"})
    return parts


def chat_completion(content: list[dict], *, model: str, timeout: int) -> dict:
    """One user message to the pinned local gateway, the route the Codex judge uses. No sampling
    parameters are set, matching Codex, which sends none; the provider default applies."""
    base = os.environ.get("JUDGE_GATEWAY_BASE_URL", "http://127.0.0.1:18080/openai/v1").rstrip("/")
    key = os.environ.get("JUDGE_GATEWAY_KEY", "local-gateway-placeholder")
    body = {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        # Same verdict schema the Codex judge passes with --output-schema: the reply is the object.
        "response_format": {"type": "json_schema", "json_schema": {"name": "comparison", "strict": True, "schema": COMPARISON_SCHEMA}},
    }
    request = urllib.request.Request(f"{base}/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    started = time.monotonic()
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            payload = json.loads(response.read())
    except urllib.error.HTTPError as error:
        text = error.read().decode(errors="replace")
        if any(m in text.lower() for m in ("too long", "context_length", "maximum context")):
            raise ProviderTooLong(text[:600]) from error
        raise RuntimeError(f"gateway HTTP {error.code}: {text[:600]}") from error
    choice = (payload.get("choices") or [{}])[0]
    return {
        "response_text": (choice.get("message") or {}).get("content"),
        "finish_reason": choice.get("finish_reason"),
        "usage": payload.get("usage"),
        "resolved_model": payload.get("model"),
        "wall_clock_seconds": round(time.monotonic() - started, 3),
    }


def judge_pair(run_a: Path, run_b: Path, output_dir: Path, *, flip_orientation: bool, timeout: int = DEFAULT_TIMEOUT) -> str:
    """One A1 judgment; writes ``comparison_verdict.json`` and returns its text."""
    output_dir = Path(output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    package = prepare_evidence_workspace(run_a, run_b, output_dir / "workspace", flip_orientation)
    prompt = build_a1_prompt()
    (output_dir / "comparison_prompt.txt").write_text(prompt)
    content = [{"type": "text", "text": prompt}] + render_evidence(Path(package["evidence_root"]))
    try:
        response = chat_completion(content, model=DEFAULT_MODEL, timeout=timeout)
        (output_dir / "comparison_raw.json").write_text(json.dumps(response, indent=1))
        verdict_text = response["response_text"] or ""
    except ProviderTooLong as error:
        (output_dir / "comparison_raw.json").write_text(json.dumps({"provider_message": str(error)}, indent=1))
        verdict_text = json.dumps({"verdict": "not_judgeable", "rationale": "provider refused: input exceeds context window", "evidence_cited": []})
    (output_dir / "comparison_verdict.json").write_text(verdict_text)
    return verdict_text


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="A1: LLM judge, not agent. One inline call per judgment.")
    parser.add_argument("--run-a", required=True)
    parser.add_argument("--run-b", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--flip-orientation", action="store_true")
    parser.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT)
    args = parser.parse_args(argv)
    try:
        verdict_text = judge_pair(Path(args.run_a), Path(args.run_b), Path(args.output_dir), flip_orientation=args.flip_orientation, timeout=args.timeout)
        print(f"{METHOD} verdict={verdict_from_message(verdict_text, 'verdict').get('verdict')}")
        return 0
    except InputRefusal as error:
        print(f"cannot_judge, model not called: {error}")
        return 0
    except Exception as error:  # gateway or parse failure: fail closed, never a defaulted label
        print(f"error: {error}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
