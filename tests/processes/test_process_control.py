from __future__ import annotations

import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

from experiments.process_control import run_process


class ProcessControlTests(unittest.TestCase):
    def test_timeout_terminates_the_process_group_promptly(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            child_pid = Path(temporary) / "child.pid"
            script = (
                "import subprocess,sys,time; "
                "p=subprocess.Popen([sys.executable,'-c','import time; time.sleep(30)']); "
                f"open({str(child_pid)!r},'w').write(str(p.pid)); "
                "time.sleep(30)"
            )
            started = time.monotonic()
            with self.assertRaises(subprocess.TimeoutExpired):
                run_process([sys.executable, "-c", script], timeout=0.2)
            self.assertLess(time.monotonic() - started, 5)
            pid = int(child_pid.read_text())
            deadline = time.monotonic() + 2
            while time.monotonic() < deadline:
                status = subprocess.run(
                    ["ps", "-o", "stat=", "-p", str(pid)],
                    capture_output=True,
                    text=True,
                ).stdout.strip()
                if not status or status.startswith("Z"):
                    break
                time.sleep(0.05)
            else:
                self.fail("descendant process survived timeout cleanup")


if __name__ == "__main__":
    unittest.main()
