"""Run subprocesses with timeout cleanup for the entire process group."""

from __future__ import annotations

import os
import signal
import subprocess
from collections.abc import Sequence
from typing import Any


def run_process(
    command: Sequence[str | os.PathLike[str]],
    *,
    timeout: float | None = None,
    termination_grace: float = 1.0,
    check: bool = False,
    capture_output: bool = False,
    **popen_options: Any,
) -> subprocess.CompletedProcess:
    """Run a command and terminate all descendants if its timeout expires."""
    if capture_output:
        if "stdout" in popen_options or "stderr" in popen_options:
            raise ValueError("capture_output cannot be combined with stdout or stderr")
        popen_options["stdout"] = subprocess.PIPE
        popen_options["stderr"] = subprocess.PIPE

    process = subprocess.Popen(command, start_new_session=True, **popen_options)
    try:
        stdout, stderr = process.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            stdout, stderr = process.communicate(timeout=termination_grace)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            stdout, stderr = process.communicate()
        if timeout is None:
            raise ValueError("timeout expired but no timeout was configured")
        raise subprocess.TimeoutExpired(command, timeout, output=stdout, stderr=stderr)

    completed = subprocess.CompletedProcess(command, process.returncode, stdout, stderr)
    if check and completed.returncode:
        raise subprocess.CalledProcessError(
            completed.returncode,
            command,
            output=stdout,
            stderr=stderr,
        )
    return completed
