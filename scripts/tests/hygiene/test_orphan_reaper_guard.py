"""Regression tests for token-based orphan reaping across `setsid` / `TreeLauncherSubreaper` and parent `SIGKILL`."""
from __future__ import annotations

import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

SKILL_DIR = Path(__file__).resolve().parents[3]
SCRIPTS_DIR = SKILL_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from gpu_diag_lib.common import _is_orphan_guard_target, run_cmd  # noqa: E402


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _wait_dead(pid: int, timeout: float = 3.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if not _pid_alive(pid):
            return True
        time.sleep(0.05)
    return not _pid_alive(pid)


class OrphanReaperGuardTests(unittest.TestCase):
    """Verify detached subreaper/setsid grandchildren NEVER survive timeout or abrupt parent SIGKILL."""

    def test_01_auto_detects_profiler_and_sanitizer_targets(self) -> None:
        self.assertTrue(_is_orphan_guard_target(["/opt/cuda/bin/compute-sanitizer", "--tool", "racecheck"]))
        self.assertTrue(_is_orphan_guard_target(["sudo", "-n", "/usr/bin/ncu", "--set", "full"]))
        self.assertTrue(_is_orphan_guard_target(["nsys", "profile", "./a.out"]))
        self.assertFalse(_is_orphan_guard_target(["nvdisasm", "-sass", "a.cubin"]))

    def test_02_timeout_kills_detached_setsid_grandchild(self) -> None:
        """Even when a child spawns a detached `start_new_session=True` grandchild and exits, timeout reaps it via token."""
        if not sys.platform.startswith("linux"):
            self.skipTest("Linux /proc environ token reaping test")
        with tempfile.TemporaryDirectory(prefix="gd_orphan_to_") as td:
            pid_file = Path(td) / "grandchild.pid"
            sim_code = (
                "import pathlib, subprocess, sys, time\n"
                "gc = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'], start_new_session=True)\n"
                f"pathlib.Path({str(pid_file)!r}).write_text(str(gc.pid))\n"
                "time.sleep(60)\n"
            )
            with self.assertRaises(subprocess.TimeoutExpired):
                run_cmd([sys.executable, "-c", sim_code], timeout=1, orphan_guard=True)
            self.assertTrue(pid_file.is_file(), "Grandchild failed to start before timeout")
            gc_pid = int(pid_file.read_text(encoding="utf-8").strip())
            try:
                self.assertTrue(_wait_dead(gc_pid, timeout=2.5), f"Detached grandchild pid={gc_pid} survived timeout!")
            finally:
                if _pid_alive(gc_pid):
                    os.kill(gc_pid, signal.SIGKILL)

    def test_03_parent_sigkill_reaps_detached_setsid_grandchild(self) -> None:
        """Simulates external `SIGKILL` on `gpu_diag.py sanitize`: pipe-EOF reaper MUST kill detached grandchild."""
        if not sys.platform.startswith("linux"):
            self.skipTest("Linux /proc environ token reaping test")
        with tempfile.TemporaryDirectory(prefix="gd_orphan_kill9_") as td:
            pid_file = Path(td) / "grandchild.pid"
            sim_script = Path(td) / "sim.py"
            sim_script.write_text(
                "import pathlib, subprocess, sys, time\n"
                "gc = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'], start_new_session=True)\n"
                f"pathlib.Path({str(pid_file)!r}).write_text(str(gc.pid), encoding='utf-8')\n"
                "time.sleep(60)\n",
                encoding="utf-8",
            )
            parent_script = Path(td) / "parent.py"
            parent_script.write_text(
                f"import sys; sys.path.insert(0, {str(SCRIPTS_DIR)!r})\n"
                "from gpu_diag_lib.common import run_cmd\n"
                f"run_cmd([sys.executable, {str(sim_script)!r}], timeout=60, orphan_guard=True)\n",
                encoding="utf-8",
            )
            parent = subprocess.Popen(
                [sys.executable, str(parent_script)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
            gc_pid = -1
            try:
                deadline = time.monotonic() + 5.0
                while time.monotonic() < deadline and not pid_file.is_file():
                    time.sleep(0.05)
                self.assertTrue(pid_file.is_file(), "Grandchild PID file was not written")
                gc_pid = int(pid_file.read_text(encoding="utf-8").strip())
                self.assertTrue(_pid_alive(gc_pid), "Grandchild should be alive before SIGKILL")

                # Abruptly SIGKILL the entire parent session (no Python finally / atexit can run!)
                os.killpg(parent.pid, signal.SIGKILL)
                parent.wait(timeout=3.0)

                self.assertTrue(
                    _wait_dead(gc_pid, timeout=3.0),
                    f"Detached grandchild pid={gc_pid} survived parent SIGKILL!",
                )
            finally:
                if parent.poll() is None:
                    os.kill(parent.pid, signal.SIGKILL)
                    parent.wait(timeout=2.0)
                if gc_pid > 1 and _pid_alive(gc_pid):
                    os.kill(gc_pid, signal.SIGKILL)


if __name__ == "__main__":
    unittest.main()
