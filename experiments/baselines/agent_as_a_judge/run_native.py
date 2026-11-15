#!/usr/bin/env python3
"""Run one validated common execution through pinned Agent-as-a-Judge author code."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from experiments.baselines.agent_as_a_judge.constants import (
    CRITICAL_THRESHOLD,
    FROZEN_EVALUATOR_MODEL,
    MAJORITY_VOTE,
    PLANNING,
    SETTING,
    SOURCE_COMMIT,
)
from experiments.judge_input import JudgeInputError, build_requirement_input
from experiments.validate_run import RunValidationError, validate_requirements

NATIVE_LITELLM_MODEL = f"openai/{FROZEN_EVALUATOR_MODEL}"
DEVELOPER_AGENT = "candidate"
INSTANCE_NAME = "instance"
JUDGE_INPUT_ALLOWLIST = {
    "artifacts", "raw_trace.jsonl", "requirements.json", "task.txt",
}
# Pinned upstream budgets in agent_as_a_judge/module/text_retrieve.py:78-113.
# Conversion does not enforce them: the unchanged upstream truncator is the only
# mechanism allowed to truncate model-visible trajectory channels.
UPSTREAM_CHANNEL_TOKEN_BUDGETS = {
    "user_message": 300,
    "agent.action": 50,
    "agent.thought": 100,
    "environment": 100,
}
DEFAULT_SOURCE_AGENT = "source-agent"
SOURCE_HASHES = {
    "scripts/run_aaaj.py": "f558a7aee23d8b6c6f60a8ba8c499f2be6d0e5d17f07c841b0cd368ce89dd735",
    "agent_as_a_judge/agent.py": "b3142cac7eabbadeedb3139a7e5e0dd5ca4de39390b17502d3629567e5754b72",
    "agent_as_a_judge/config.py": "a055b8966375c000a0a1f45913eed23c33db6b531e75ba0d74b610df737cac9c",
    "agent_as_a_judge/llm/provider.py": "67e80ede325858b268ed4ec558886241aedb01d76b8ada1ee3678c2b4174af5b",
    "agent_as_a_judge/utils/truncate.py": "f94c5c7598677b7c643f19c4cb951e7f8edf1384d9e64fb8a389f4909d4c4b1d",
    "agent_as_a_judge/module/ask.py": "6bf45ddbd27680c35ea0e71878781d13e078cf515cdfe5fe4f0c89a357c880db",
    "agent_as_a_judge/module/code_search.py": "7f8e69e41ea9d9514b85858e800bb052bfb72843e92832e7e6b45ad31f708c73",
    "agent_as_a_judge/module/graph.py": "3eea7146dbfcf38b11574b858236e7d7597f815bc356c0fd19740b65d24b708d",
    "agent_as_a_judge/module/locate.py": "9bfca1c1afa27988f7d7fa1213356c4ec01cd511140e4d15daa7208b9eed28de",
    "agent_as_a_judge/module/memory.py": "cffca8025146c2c5258c436e51e6e83fc4750c99826dc497856d6721dd2bb4c6",
    "agent_as_a_judge/module/planning.py": "f55c1494a729a9b9578027358dae17b9ee80989a563aa57d9fc0f3a24fc61bbf",
    "agent_as_a_judge/module/read.py": "9504a45504d94880b2f2b115ca93167fa81dd5b73bb13f9d0bab177307b53703",
    "agent_as_a_judge/module/text_retrieve.py": "671ddf26f1fd84c1b68a7aa742d96c47292731cae0df83532df7076a43625aba",
    "agent_as_a_judge/module/prompt/prompt_judge.py": "7a7a94fcae0981a5d7cc3f93a974746f036427187907d9caba3e5b17d95ebaaa",
    "agent_as_a_judge/module/prompt/prompt_locate.py": "cd4133d7840f121f20bc882b0859df87130a720c9d389f63efdec471c0ff28df",
    "agent_as_a_judge/module/prompt/prompt_retrieve.py": "f3249e6f09dcd397042da2d67242f00eb606594877ab0cd375025af81fe8e1ff",
    "agent_as_a_judge/module/prompt/system_prompt_judge.py": "3529f795f8cb4c8aaf038fd2445a5dfc3367cbdf7d2f03712423a3787b83b4da",
    "agent_as_a_judge/module/prompt/system_prompt_locate.py": "5e590d75084f9750496bbe12310291b1af1759b6b2094b9fd207699d7575d31b",
    "agent_as_a_judge/module/prompt/system_prompt_retrieve.py": "7b6e9a71c9853d03116322b0e1f6107dfe0b2488275dfea611f824025dd648c7",
    "benchmark/devai/trajectory-schema.json": "659e557bccf158d0c4737eb2d1225d3441a43a477d61737023970edb7037718f",
}


class ContractError(ValueError):
    """A source, evidence, runtime, or native-output contract was violated."""


@dataclass(frozen=True)
class StagedExecution:
    root: Path
    benchmark_dir: Path
    instance_file: Path
    workspace: Path
    trajectory_file: Path
    judgment_file: Path


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _run_git(root: Path, *arguments: str) -> str:
    try:
        return subprocess.run(
            ["git", *arguments], cwd=root, capture_output=True, text=True, check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError) as error:
        raise ContractError(f"cannot verify pinned upstream Git checkout: {error}") from error


def verify_upstream_source(upstream_root: str | Path) -> dict[str, Any]:
    """Verify the exact clean Git revision plus every executed source/prompt file."""
    root = Path(upstream_root).resolve()
    git_commit = _run_git(root, "rev-parse", "HEAD").strip()
    if git_commit != SOURCE_COMMIT:
        raise ContractError(f"pinned upstream commit mismatch: {git_commit}")
    if _run_git(root, "status", "--porcelain=v1", "--untracked-files=all"):
        raise ContractError("pinned upstream checkout is not clean")
    verified: dict[str, str] = {}
    for relative, expected in SOURCE_HASHES.items():
        path = root / relative
        if not path.is_file():
            raise ContractError(f"pinned upstream file is missing: {relative}")
        actual = _sha256(path)
        if actual != expected:
            raise ContractError(f"pinned upstream hash mismatch: {relative}")
        verified[relative] = actual
    return {"git_commit": git_commit, "git_clean": True, "root": str(root), "files": verified}


def native_environment(environ: dict[str, str]) -> dict[str, str]:
    """Validate environment variables consumed by the unchanged author provider."""
    environment = dict(environ)
    if environment.get("DEFAULT_LLM") != NATIVE_LITELLM_MODEL:
        raise ContractError(f"DEFAULT_LLM must be {NATIVE_LITELLM_MODEL}")
    base_url = environment.get("OPENAI_API_BASE", "")
    if urlsplit(base_url).hostname not in {"127.0.0.1", "localhost", "::1"}:
        raise ContractError("OPENAI_API_BASE must select the loopback Bifrost endpoint")
    if not environment.get("OPENAI_API_KEY"):
        raise ContractError("OPENAI_API_KEY must be configured for the released provider")
    return environment


def _read_json(path: Path, label: str) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ContractError(f"{label} is not readable valid JSON: {error}") from error


def _validate_judge_input(path: Path) -> list[dict[str, Any]]:
    if not path.is_dir() or path.is_symlink():
        raise ContractError("judge_input must be a real directory")
    actual = {entry.name for entry in path.iterdir()}
    if actual != JUDGE_INPUT_ALLOWLIST:
        raise ContractError(f"judge_input top-level entries must be exactly {sorted(JUDGE_INPUT_ALLOWLIST)}")
    for entry in path.rglob("*"):
        if entry.is_symlink():
            raise ContractError(f"judge_input symlinks are forbidden: {entry.relative_to(path)}")
    if not (path / "artifacts").is_dir():
        raise ContractError("judge_input artifacts must be a directory")
    for filename in JUDGE_INPUT_ALLOWLIST - {"artifacts"}:
        if not (path / filename).is_file():
            raise ContractError(f"judge_input missing file: {filename}")
    try:
        return validate_requirements(_read_json(path / "requirements.json", "requirements.json"))
    except RunValidationError as error:
        raise ContractError(str(error)) from error


def _walk_objects(value: Any):
    if isinstance(value, dict):
        yield value
        for nested in value.values():
            yield from _walk_objects(nested)
    elif isinstance(value, list):
        for nested in value:
            yield from _walk_objects(nested)


def _content_text(value: Any, *, excluded_types: frozenset[str] = frozenset()) -> str:
    """Return source text without serialising unrelated metadata."""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "\n".join(
            text for item in value if (text := _content_text(item, excluded_types=excluded_types))
        )
    if not isinstance(value, dict) or str(value.get("type", "")).lower() in excluded_types:
        return ""
    if isinstance(value.get("text"), str):
        return value["text"]
    for key in ("content", "message", "summary", "summary_text", "raw_content"):
        if key in value:
            text = _content_text(value[key], excluded_types=excluded_types)
            if text:
                return text
    return ""


def _render_value(value: Any) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _semantic_event(event: dict[str, Any]) -> dict[str, Any]:
    """Unwrap the lossless native-line envelope used by AutoResearchEval."""
    raw = event.get("raw")
    if isinstance(raw, str):
        try:
            decoded = json.loads(raw)
        except json.JSONDecodeError:
            return event
        if isinstance(decoded, dict):
            return decoded
    return event


def _event_user_message(event: dict[str, Any]) -> str | None:
    for node in _walk_objects(event):
        kind = str(node.get("type", "")).lower()
        role = str(node.get("role", "")).lower()
        if role == "user" or kind in {"user", "usermessage", "user_message"}:
            text = _content_text(node, excluded_types=frozenset({"tool_result", "tool_output"}))
            if text:
                return text
    return None


def _event_thought(event: dict[str, Any]) -> str:
    for node in _walk_objects(event):
        kind = str(node.get("type", "")).lower()
        role = str(node.get("role", "")).lower()
        if role == "assistant" or kind in {
            "assistant", "agentmessage", "agent_message", "reasoning", "thought",
        }:
            text = _content_text(node, excluded_types=frozenset({"tool_use", "tool_call", "function_call"}))
            if text:
                return text
        for key in ("thought", "assistant_text"):
            if isinstance(node.get(key), str) and node[key]:
                return node[key]
    return ""


def _event_action(event: dict[str, Any]) -> str | None:
    actions: list[str] = []
    for node in _walk_objects(event):
        kind = str(node.get("type", "")).lower()
        if kind not in {"tool_use", "tool_call", "custom_tool_call", "function_call"}:
            continue
        name = next(
            (node[key] for key in ("name", "tool_name", "function") if isinstance(node.get(key), str)),
            "tool",
        )
        arguments = next(
            (node[key] for key in ("input", "arguments", "parameters", "args") if key in node),
            {},
        )
        actions.append(f"{name}({_render_value(arguments)})")
    if actions:
        return "\n".join(actions)

    kind = str(event.get("type", "")).lower()
    payload = event.get("payload")
    if kind == "tool" and isinstance(payload, dict):
        name = payload.get("name") or payload.get("tool_name")
        if isinstance(name, str):
            arguments = next(
                (payload[key] for key in ("input", "arguments", "parameters", "args") if key in payload),
                {},
            )
            return f"{name}({_render_value(arguments)})"
    return None


def _event_environment(event: dict[str, Any]) -> str | None:
    observations: list[str] = []
    output_types = {
        "tool_result", "tool_output", "custom_tool_call_output", "function_call_output",
        "commandexecution", "filechange", "observation",
    }
    for node in _walk_objects(event):
        if str(node.get("type", "")).lower() not in output_types:
            continue
        values: list[str] = []
        for key in ("output", "result", "observation", "content", "stdout", "stderr", "changes"):
            if key not in node or node[key] in (None, "", [], {}):
                continue
            text = _content_text(node[key])
            values.append(text if text else _render_value(node[key]))
        if values:
            observations.append("\n".join(values))
    if observations:
        return "\n".join(observations)

    payload = event.get("payload")
    if str(event.get("type", "")).lower() == "tool" and isinstance(payload, dict):
        for key in ("result", "output", "observation"):
            if key in payload:
                text = _content_text(payload[key])
                return text if text else _render_value(payload[key])
    return None


def _event_agent_name(
    event: dict[str, Any], source_event: dict[str, Any] | None = None,
) -> str:
    nodes = [event]
    for key in ("payload", "item", "message", "usage"):
        value = event.get(key)
        if isinstance(value, dict):
            nodes.append(value)
    payload = event.get("payload")
    if isinstance(payload, dict):
        for key in ("item", "message", "usage"):
            value = payload.get(key)
            if isinstance(value, dict):
                nodes.append(value)
        state = payload.get("state")
        if isinstance(state, dict):
            collaboration = state.get("collaboration_mode")
            if isinstance(collaboration, dict):
                nodes.append(collaboration)
    for key in ("agent_name", "model_name", "model"):
        for node in nodes:
            value = node.get(key)
            if isinstance(value, str) and value.strip():
                return value
    for node in (event, source_event):
        if isinstance(node, dict):
            harness = node.get("harness")
            if isinstance(harness, str) and harness.strip():
                return harness
    return DEFAULT_SOURCE_AGENT


def convert_raw_trace(raw_trace: Path) -> list[dict[str, Any]]:
    """Map each allowed source event one-to-one into the released trajectory schema."""
    try:
        lines = raw_trace.read_text(encoding="utf-8").splitlines()
    except OSError as error:
        raise ContractError(f"raw_trace.jsonl is unreadable: {error}") from error
    if not lines:
        raise ContractError("raw_trace.jsonl must contain at least one event")
    trajectory: list[dict[str, Any]] = []
    accumulated_cost = 0.0
    accumulated_time = 0.0
    for index, line in enumerate(lines):
        try:
            event = json.loads(line)
        except json.JSONDecodeError as error:
            raise ContractError(f"raw_trace.jsonl line {index + 1} is invalid JSON") from error
        if not isinstance(event, dict):
            raise ContractError(f"raw_trace.jsonl line {index + 1} must be an object")
        raw_payload = event.get("payload")
        payload: dict[str, Any] = raw_payload if isinstance(raw_payload, dict) else {}
        raw_usage = payload.get("usage")
        usage: dict[str, Any] = raw_usage if isinstance(raw_usage, dict) else {}
        input_tokens = usage.get("input_tokens", 0)
        output_tokens = usage.get("output_tokens", 0)
        cost = usage.get("cost", 0.0)
        elapsed = usage.get("llm_inference_time", 0.0)
        input_tokens = input_tokens if isinstance(input_tokens, int) and not isinstance(input_tokens, bool) else 0
        output_tokens = output_tokens if isinstance(output_tokens, int) and not isinstance(output_tokens, bool) else 0
        cost = float(cost) if isinstance(cost, (int, float)) and not isinstance(cost, bool) else 0.0
        elapsed = float(elapsed) if isinstance(elapsed, (int, float)) and not isinstance(elapsed, bool) else 0.0
        accumulated_cost += cost
        accumulated_time += elapsed
        canonical = json.dumps(event, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        semantic_event = _semantic_event(event)
        trajectory.append({
            "step": index,
            "user_message": _event_user_message(semantic_event),
            "agent": {
                "thought": _event_thought(semantic_event),
                "action": _event_action(semantic_event),
                "agent_name": _event_agent_name(semantic_event, event),
            },
            "environment": _event_environment(semantic_event),
            "step_usage": {
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "model": str(usage.get("model", "unknown")),
                "cost": cost,
                "llm_inference_time": elapsed,
                "step_execution_time": elapsed,
            },
            "accumulated_usage": {
                "accumulated_cost": accumulated_cost,
                "accumulated_time": accumulated_time,
            },
            # Audit-only extension: pinned Agent-as-a-Judge ignores this field.
            "source_event_json": canonical,
        })
    return trajectory


def stage_judge_input(judge_input: str | Path, destination: str | Path) -> StagedExecution:
    """Create one isolated released DevAI tree from one allowlisted judge input."""
    source = Path(judge_input).resolve()
    requirements = _validate_judge_input(source)
    root = Path(destination).resolve()
    if root.exists() or root.is_symlink():
        raise ContractError(f"staging destination already exists: {root}")
    benchmark_dir = root / "benchmark"
    instance_file = benchmark_dir / "devai/instances" / f"{INSTANCE_NAME}.json"
    workspace = benchmark_dir / "workspaces" / DEVELOPER_AGENT / INSTANCE_NAME
    trajectory_file = benchmark_dir / "trajectories" / DEVELOPER_AGENT / f"{INSTANCE_NAME}.json"
    judgment_file = (
        benchmark_dir / "judgment" / DEVELOPER_AGENT / "agent_as_a_judge" / SETTING
        / f"{INSTANCE_NAME}.json"
    )
    instance_file.parent.mkdir(parents=True)
    trajectory_file.parent.mkdir(parents=True)
    judgment_file.parent.mkdir(parents=True)
    shutil.copytree(source / "artifacts", workspace)
    native_requirements = [
        {
            "requirement_id": item["id"],
            "prerequisites": item["prerequisites"],
            "criteria": item["description"],
            "category": "",
            "satisfied": None,
        }
        for item in requirements
    ]
    instance = {
        "name": INSTANCE_NAME,
        "query": (source / "task.txt").read_text(encoding="utf-8"),
        "requirements": native_requirements,
        "preferences": [],
    }
    instance_file.write_text(json.dumps(instance, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    trajectory_file.write_text(
        json.dumps(convert_raw_trace(source / "raw_trace.jsonl"), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return StagedExecution(
        root=root,
        benchmark_dir=benchmark_dir,
        instance_file=instance_file,
        workspace=workspace,
        trajectory_file=trajectory_file,
        judgment_file=judgment_file,
    )


def build_native_command(upstream_root: str | Path) -> list[str]:
    """Build the frozen direct invocation of the unchanged author entrypoint."""
    return [
        sys.executable,
        str(Path(upstream_root).resolve() / "scripts/run_aaaj.py"),
        "--developer_agent", DEVELOPER_AGENT,
        "--setting", SETTING,
        "--planning", PLANNING,
        "--benchmark_dir", "benchmark",
        "--majority_vote", str(MAJORITY_VOTE),
        "--critical_threshold", str(CRITICAL_THRESHOLD),
    ]


def run_native_workflow(
    staged: StagedExecution,
    *,
    upstream_root: str | Path,
    environment: dict[str, str],
    timeout: float,
) -> dict[str, Any]:
    """Execute unchanged run_aaaj.py from a stable relative-path staging root."""
    env = native_environment(environment)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    prior_pythonpath = env.get("PYTHONPATH")
    env["PYTHONPATH"] = os.pathsep.join(
        value for value in (str(Path(upstream_root).resolve()), prior_pythonpath) if value
    )
    try:
        subprocess.run(
            build_native_command(upstream_root),
            cwd=staged.root,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=True,
        )
    except subprocess.CalledProcessError as error:
        detail = (error.stderr or error.stdout or str(error)).strip()
        raise ContractError(f"released run_aaaj.py failed: {detail}") from error
    except (OSError, subprocess.SubprocessError) as error:
        raise ContractError(f"released run_aaaj.py failed: {error}") from error
    return _read_json(staged.judgment_file, "native Agent-as-a-Judge judgment")


def judge_run(
    run_dir: str | Path,
    *,
    upstream_root: str | Path,
    environment: dict[str, str],
    timeout: float = 600,
    staging_parent: str | Path | None = None,
) -> dict[str, Any]:
    """Validate and judge exactly one common run through the released method."""
    # Bracket execution so generated files or other source-tree mutations fail closed.
    verify_upstream_source(upstream_root)
    configured_environment = native_environment(environment)
    with tempfile.TemporaryDirectory(prefix="aaaj-native-", dir=staging_parent) as temporary:
        root = Path(temporary)
        try:
            judge_input = build_requirement_input(run_dir, root / "judge_input")
        except JudgeInputError as error:
            raise ContractError(str(error)) from error
        staged = stage_judge_input(judge_input, root / "execution")
        result = run_native_workflow(
            staged,
            upstream_root=upstream_root,
            environment=configured_environment,
            timeout=timeout,
        )
    verify_upstream_source(upstream_root)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--upstream-root", type=Path, default=Path(os.getenv("AAAJ_UPSTREAM_ROOT", "/tmp/aaaj-src")))
    parser.add_argument("--timeout", type=float, default=float(os.getenv("AAAJ_TIMEOUT", "600")))
    args = parser.parse_args()
    result = judge_run(
        args.run,
        upstream_root=args.upstream_root,
        environment=dict(os.environ),
        timeout=args.timeout,
    )
    rendered = json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    args.out.write_text(rendered, encoding="utf-8")
    print(rendered, end="")


if __name__ == "__main__":
    main()
