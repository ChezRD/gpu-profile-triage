"""Subprocess timeout, SIGTERM/SIGKILL cleanup, and Docker pool tests."""
from __future__ import annotations

import atexit
import os
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

from ..fixtures import load_fixture
from ..helpers import DIAG


class TimeoutsAndDockerMixin:
    def _wait_pid_dead(self, pid: int, max_secs: float = 3.0) -> bool:
        import signal
        import time

        deadline = time.monotonic() + max_secs
        while time.monotonic() < deadline:
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                return True
            except PermissionError:
                return False
            time.sleep(0.05)
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass
        return False

    def _write_atomic_detached_spawner(self) -> Path:
        """Helper script that spawns a `setsid()` grandchild and atomically writes `<child_pid> <grandchild_pid>`."""
        spawner = self.td / "spawn_detached_atomic.py"
        spawner.write_text(
            load_fixture("triage/timeouts_and_docker/write_atomic_detached_spawner.txt"),
            encoding="utf-8",
        )
        return spawner

    def test_98a_run_cmd_timeout_kills_setsid_grandchild_and_supports_input_text(self) -> None:
        # Contract: `common.py:run_cmd` supports `input_text` (including empty & unicode) and on TimeoutExpired
        # kills BOTH the direct child AND detached grandchildren that called `setsid()` (new PGID/session).
        from gpu_diag_lib.common import run_cmd

        # 1) `input_text` happy path, unicode, and empty string boundaries
        r_uni = run_cmd(
            [sys.executable, "-c", "import sys; data = sys.stdin.read(); sys.stdout.write(data.upper())"],
            input_text="alpha\nβeta\n",
            timeout=10,
        )
        self.assertEqual(r_uni.returncode, 0)
        self.assertEqual(r_uni.stdout, "ALPHA\nΒETA\n")

        r_empty = run_cmd(
            [sys.executable, "-c", "import sys; sys.stdout.write(str(len(sys.stdin.read())))"],
            input_text="",
            timeout=10,
        )
        self.assertEqual(r_empty.returncode, 0)
        self.assertEqual(r_empty.stdout, "0")

        # 2) Detached `setsid()` grandchild killed on timeout + partial stdout preserved
        spawner = self._write_atomic_detached_spawner()
        pf = self.td / "pids_timeout.txt"
        with self.assertRaises(subprocess.TimeoutExpired) as ctx:
            run_cmd([sys.executable, str(spawner), str(pf)], timeout=1)
        self.assertIn("DETACHED_READY", str(ctx.exception.output or ""))
        self.assertTrue(pf.is_file(), "Spawner did not atomically publish PID file before timeout")
        c_pid, g_pid = (int(x) for x in pf.read_text(encoding="utf-8").split())
        self.assertTrue(self._wait_pid_dead(c_pid), f"Direct child {c_pid} survived run_cmd timeout")
        self.assertTrue(self._wait_pid_dead(g_pid), f"Detached setsid() grandchild {g_pid} survived run_cmd timeout")

    def test_98b_cli_sigterm_kills_detached_tree_and_exits_143(self) -> None:
        # Contract: `gpu_diag.py` CLI on external `SIGTERM` (e.g. task cancellation) MUST kill its child
        # AND any `setsid()` grandchild (like `compute-sanitizer` -> `TreeLauncherSubreaper`), emit a clean
        # interruption notice (no raw Python Traceback), and exit with `128 + SIGTERM == 143`.
        import signal
        import time

        spawner = self._write_atomic_detached_spawner()
        pf = self.td / "pids_cli_sigterm.txt"
        fake_cuda = self.td / "fake_cuda_home"
        bin_dir = fake_cuda / "bin"
        bin_dir.mkdir(parents=True, exist_ok=True)
        fake_san = bin_dir / "compute-sanitizer"
        fake_san.write_text(
            f"#!/bin/sh\nexec {sys.executable} {spawner} {pf}\n",
            encoding="utf-8",
        )
        fake_san.chmod(0o755)

        diag_script = DIAG
        env = dict(os.environ)
        env["CUDA_HOME"] = str(fake_cuda)
        proc = subprocess.Popen(
            [sys.executable, str(diag_script), "sanitize", "--tools", "memcheck", "--no-gpu-lock", "--", "./dummy"],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )
        try:
            deadline = time.monotonic() + 5.0
            while not pf.is_file() and time.monotonic() < deadline:
                time.sleep(0.05)
            self.assertTrue(pf.is_file(), "gpu_diag.py sanitize failed to launch fake compute-sanitizer")
            c_pid, g_pid = (int(x) for x in pf.read_text(encoding="utf-8").split())
            proc.send_signal(signal.SIGTERM)
            _out, err = proc.communicate(timeout=5)
            self.assertEqual(proc.returncode, 128 + int(signal.SIGTERM), f"Expected 143 on SIGTERM, got {proc.returncode}; stderr={err}")
            self.assertIn("Interrupted by signal 15", err)
            self.assertNotIn("Traceback", err)
            self.assertTrue(self._wait_pid_dead(c_pid), f"Direct child {c_pid} survived gpu_diag.py SIGTERM")
            self.assertTrue(self._wait_pid_dead(g_pid), f"Detached setsid() grandchild {g_pid} survived gpu_diag.py SIGTERM")
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=2)

    @unittest.skipUnless(sys.platform.startswith("linux"), "PR_SET_PDEATHSIG is Linux-only")
    def test_98c_parent_sigkill_triggers_pdeathsig_on_linux(self) -> None:
        # Contract: `common.py:run_cmd` installs Linux `PR_SET_PDEATHSIG(SIGTERM)` so even hard `SIGKILL`
        # of the parent (`gpu_diag.py`) terminates the direct child without leaving an orphan.
        import time

        pf = self.td / "pid_sigkill.txt"
        direct_sleeper = self.td / "direct_sleeper.py"
        direct_sleeper.write_text(
            "import os, pathlib, sys, time\n"
            "pf = pathlib.Path(sys.argv[1])\n"
            "tmp = pf.with_suffix('.tmp')\n"
            "tmp.write_text(f'{os.getpid()}\\n', encoding='utf-8')\n"
            "os.replace(tmp, pf)\n"
            "time.sleep(60)\n",
            encoding="utf-8",
        )
        scripts_dir = DIAG.parent
        parent_runner = self.td / "parent_sigkill_runner.py"
        parent_runner.write_text(
            f"import sys; sys.path.insert(0, {str(scripts_dir)!r})\n"
            "from gpu_diag_lib.common import run_cmd\n"
            "run_cmd([sys.executable, sys.argv[1], sys.argv[2]], timeout=60)\n",
            encoding="utf-8",
        )
        with subprocess.Popen(
            [sys.executable, str(parent_runner), str(direct_sleeper), str(pf)],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        ) as p:
            try:
                deadline = time.monotonic() + 5.0
                while not pf.is_file() and time.monotonic() < deadline:
                    time.sleep(0.05)
                self.assertTrue(pf.is_file(), "Parent runner failed to spawn direct child")
                c_pid = int(pf.read_text(encoding="utf-8").strip())
                p.kill()  # Hard SIGKILL: parent cannot execute any Python handler
                p.wait(timeout=5)
                self.assertTrue(self._wait_pid_dead(c_pid), f"Direct child {c_pid} survived parent SIGKILL (PR_SET_PDEATHSIG failed)")
            finally:
                if p.poll() is None:
                    p.kill()
                    p.wait(timeout=2)

    def test_98d_run_cmd_eperm_and_locked_clocks_sigterm_unlock(self) -> None:
        # Contract (public API):
        # 1) When `run_cmd` hits `PermissionError` (`EPERM`, e.g. root-owned `sudo -n ncu`), it MUST NOT
        #    swallow it silently: `TimeoutExpired.stderr` MUST carry `[gpu_diag] WARN: EPERM`.
        # 2) When `SIGTERM` arrives inside `locked_gpu_clocks` while a `run_cmd` child is running, BOTH the
        #    active child tree MUST be terminated AND `nvidia-smi -rgc` (clock unlock) MUST be executed.
        import signal
        import time
        from unittest import mock

        from gpu_diag_lib import common as common_mod
        from gpu_diag_lib.common import SignalInterrupted, locked_gpu_clocks, run_cmd

        # (1) Public `run_cmd` timeout with simulated EPERM on signaling a short-lived child
        with (
            mock.patch("gpu_diag_lib.common.os.killpg", side_effect=PermissionError("EPERM")),
            mock.patch("subprocess.Popen.terminate", side_effect=PermissionError("EPERM")),
            mock.patch("subprocess.Popen.kill", side_effect=PermissionError("EPERM")),
            self.assertRaises(subprocess.TimeoutExpired) as ctx,
        ):
            run_cmd([sys.executable, "-c", "import time; time.sleep(0.6)"], timeout=0.1)  # type: ignore[arg-type]
        err_str = str(ctx.exception.stderr or "")
        self.assertIn("[gpu_diag] WARN: EPERM", err_str)

        # (2) `locked_gpu_clocks` + `SIGTERM` kills active `run_cmd` child AND calls `nvidia-smi -rgc`
        spawner = self._write_atomic_detached_spawner()
        pf = self.td / "pids_clocks_sigterm.txt"
        smi_calls: list[list[str]] = []
        real_run_cmd = common_mod.run_cmd

        def _intercept_run_cmd(argv: list[str], **kw: object) -> subprocess.CompletedProcess[str]:
            if argv[:2] == ["sudo", "-n"] and any("nvidia-smi" in str(a) for a in argv):
                smi_calls.append(list(argv))
                return subprocess.CompletedProcess(argv, 0, "", "")
            return real_run_cmd(argv, **kw)  # type: ignore[arg-type]

        # Schedule SIGTERM to self once the child has spawned and written its PID file
        import threading

        def _send_sigterm_when_ready() -> None:
            deadline = time.monotonic() + 5.0
            while not pf.is_file() and time.monotonic() < deadline:
                time.sleep(0.05)
            os.kill(os.getpid(), signal.SIGTERM)

        killer = threading.Thread(target=_send_sigterm_when_ready, daemon=True)
        with mock.patch.object(common_mod, "detect_no_new_privs", return_value=False), \
             mock.patch.object(common_mod.shutil, "which", return_value="/usr/bin/nvidia-smi"), \
             mock.patch.object(common_mod, "run_cmd", side_effect=_intercept_run_cmd):
            killer.start()
            with self.assertRaises(SignalInterrupted) as sctx, locked_gpu_clocks(2100):
                real_run_cmd([sys.executable, str(spawner), str(pf)], timeout=60)
            killer.join(timeout=3)

        self.assertEqual(sctx.exception.signum, int(signal.SIGTERM))
        self.assertTrue(pf.is_file(), "Child did not publish PID file before SIGTERM")
        c_pid, g_pid = (int(x) for x in pf.read_text(encoding="utf-8").split())
        self.assertTrue(self._wait_pid_dead(c_pid), f"Child {c_pid} survived SIGTERM inside locked_gpu_clocks")
        self.assertTrue(self._wait_pid_dead(g_pid), f"Detached grandchild {g_pid} survived SIGTERM inside locked_gpu_clocks")
        self.assertTrue(any("-lgc" in c for c in smi_calls), f"Missing -lgc call: {smi_calls}")
        self.assertTrue(any("-rgc" in c for c in smi_calls), f"GPU clocks NOT unlocked (-rgc) on SIGTERM: {smi_calls}")

    def test_98e_sanitize_timeout_structured_multi_tool_and_ncu_kill_flag(self) -> None:
        # Contract:
        # 1) `sanitize_tool.run_sanitize` catches `TimeoutExpired` per tool, terminates detached descendants,
        #    records structured `timed_out=True, exit_code=124, passed=False`, and continues remaining tools.
        # 2) `ncu_analyzer.capture_ncu` passes `--kill yes` by default and omits `--kill` when `kill_target=False`.
        from unittest import mock

        from gpu_diag_lib import ncu_analyzer
        from gpu_diag_lib.sanitize_tool import run_sanitize

        spawner = self._write_atomic_detached_spawner()
        pf = self.td / "pids_san_multi.txt"
        fake_san = self.td / "fake_san_multi.sh"
        # Hang on memcheck (spawning a detached setsid() grandchild), succeed cleanly on initcheck.
        fake_san.write_text(
            "#!/bin/sh\n"
            "for arg in \"$@\"; do\n"
            "  if [ \"$arg\" = \"initcheck\" ]; then\n"
            "    echo '========= ERROR SUMMARY: 0 errors'\n"
            "    exit 0\n"
            "  fi\n"
            "done\n"
            f"exec {sys.executable} {spawner} {pf}\n",
            encoding="utf-8",
        )
        fake_san.chmod(0o755)
        with mock.patch("gpu_diag_lib.sanitize_tool.find_nvidia_bin", return_value=str(fake_san)):
            srep = run_sanitize(["./dummy_app"], tools=["memcheck", "initcheck"], timeout_secs=1, use_gpu_lock=False)
        self.assertFalse(srep["passed"])
        self.assertEqual(srep["total_errors"], 1)
        m_res = srep["tools"]["memcheck"]
        i_res = srep["tools"]["initcheck"]
        self.assertFalse(m_res["passed"])
        self.assertTrue(m_res.get("timed_out"))
        self.assertEqual(m_res["exit_code"], 124)
        self.assertTrue(any("TIMEOUT after 1s" in s for s in m_res["sample_errors"]), m_res)
        self.assertTrue(i_res["passed"], f"Second tool initcheck should still run and pass: {i_res}")
        self.assertEqual(i_res["errors"], 0)
        self.assertTrue(pf.is_file())
        c_pid, g_pid = (int(x) for x in pf.read_text(encoding="utf-8").split())
        self.assertTrue(self._wait_pid_dead(c_pid), f"Sanitizer child {c_pid} survived timeout")
        self.assertTrue(self._wait_pid_dead(g_pid), f"Sanitizer detached grandchild {g_pid} survived timeout")

        # capture_ncu: `--kill yes` default vs `kill_target=False` opt-out
        seen_argvs: list[list[str]] = []
        fake_out = self.td / "ncu_k.ncu-repz"

        def _fake_ncu_run(argv: list[str], **_kw: object) -> subprocess.CompletedProcess[str]:
            seen_argvs.append(list(argv))
            fake_out.write_bytes(b"rep")
            return subprocess.CompletedProcess(argv, 0, f"==PROF== Report: {fake_out}\n", "")

        with mock.patch.object(ncu_analyzer, "find_nvidia_bin", return_value="/usr/bin/ncu"), \
             mock.patch.object(ncu_analyzer, "run_cmd", side_effect=_fake_ncu_run):
            ncu_analyzer.capture_ncu(fake_out, "k_demo", ["./app"], no_sudo=True)
            ncu_analyzer.capture_ncu(fake_out, "k_demo", ["./app"], no_sudo=True, kill_target=False)
        self.assertEqual(len(seen_argvs), 2)
        self.assertIn("--kill", seen_argvs[0])
        self.assertEqual(seen_argvs[0][seen_argvs[0].index("--kill") + 1], "yes")
        self.assertNotIn("--kill", seen_argvs[1])

    def test_98f_docker_exec_timeout_kills_in_container_and_oneshot_cleanup(self) -> None:
        # Contract:
        # 1) `DockerExecSession.run` in `none` (oneshot) mode tags `--name gpu-triage-oneshot-...` and
        #    passes an `on_terminate` callback that runs `docker rm -f <name>` on cancellation/timeout.
        # 2) In `pool` (warm) mode, a timed-out `sess.run` leaves 0 processes with that `GPU_TRIAGE_EXEC_ID`
        #    inside the container while keeping the warm container healthy.
        from unittest import mock

        from gpu_diag_lib import docker_tool
        from gpu_diag_lib.common import FAIAL_DOCKER_IMAGE_DEFAULT
        from gpu_diag_lib.docker_tool import (
            DockerExecSession,
            acquire_docker_session,
            docker_daemon_ready,
            inspect_docker_image,
        )

        # (1) Oneshot mode (`container_id=None`) wires `--name` + `docker rm -f` cleanup
        oneshot = DockerExecSession(
            target="faial",
            image="fake:img",
            reuse_mode="none",
            container_id=None,
            container_reused=False,
            role="oneshot",
            mounted_roots=[self.td],
            rw_roots=[self.td],
            ro_roots=[],
        )
        rm_cmds: list[list[str]] = []

        def _fake_oneshot_run_cmd(argv: list[str], **kw: object) -> subprocess.CompletedProcess[str]:
            cb = kw.get("on_terminate")
            self.assertTrue(callable(cb), "Oneshot DockerExecSession.run must pass on_terminate callback")
            self.assertIn("--name", argv)
            cname = argv[argv.index("--name") + 1]
            self.assertTrue(cname.startswith("gpu-triage-oneshot-"), cname)
            with mock.patch("gpu_diag_lib.docker_tool.subprocess.run", side_effect=lambda c, **_k: rm_cmds.append(list(c))):
                cb()  # type: ignore[misc]
            self.assertEqual(rm_cmds, [["docker", "rm", "-f", cname]])
            return subprocess.CompletedProcess(argv, 0, "ok", "")

        with mock.patch.object(docker_tool, "run_cmd", side_effect=_fake_oneshot_run_cmd):
            r1 = oneshot.run("/bin/echo", ["hi"], timeout=10)
        self.assertEqual(r1.returncode, 0)

        # (2) Live warm-container cleanup test (skipped only when Docker/image absent)
        ok, _ = docker_daemon_ready()
        if not ok or not inspect_docker_image(FAIAL_DOCKER_IMAGE_DEFAULT).get("present"):
            self.skipTest("Requires Docker daemon and gpu-triage-faial image for live warm-container assertion")

        id_file = self.td / "docker_exec_id.txt"
        with acquire_docker_session(
            "faial",
            required_paths=[self.td],
            rw_paths=[self.td],
            reuse_mode="pool",
            auto_build=False,
        ) as sess:
            self.assertIsNotNone(sess.container_id)
            with self.assertRaises(subprocess.TimeoutExpired):
                sess.run(
                    "sh",
                    [
                        "-c",
                        f'printf "%s" "$GPU_TRIAGE_EXEC_ID" > "{id_file}.tmp" && mv "{id_file}.tmp" "{id_file}"; exec sleep 60',
                    ],
                    timeout=1,
                )
            self.assertTrue(id_file.is_file(), "In-container command did not atomically write GPU_TRIAGE_EXEC_ID")
            exec_id = id_file.read_text(encoding="utf-8").strip()
            self.assertTrue(exec_id.startswith("gt_"), exec_id)

            chk = sess.run(
                "sh",
                [
                    "-c",
                    ('id="GPU_TRIAGE_EXEC_ID=$1"; cnt=0; '
                    'for f in /proc/[0-9]*/environ; do '
                    'p=${f#/proc/}; p=${p%/environ}; [ "$p" = "$$" ] && continue; '
                    'if tr "\\0" "\\n" < "$f" 2>/dev/null | grep -Fxq "$id"; then cnt=$((cnt+1)); fi; '
                    'done; echo "ALIVE=$cnt"'),
                    "chk",
                    exec_id,
                ],
                timeout=10,
            )
            self.assertEqual(chk.returncode, 0, chk.stderr)
            self.assertEqual(chk.stdout.strip(), "ALIVE=0", f"Orphaned process survived inside warm container: {chk.stdout}")

    def test_docker_reap_stale_containers_reaps_stale_sha_pool_container(self) -> None:
        sys.path.insert(0, str(DIAG.parent))
        from gpu_diag_lib import docker_tool

        fake_container = {
            "id": "abc123456789",
            "full_id": "abc123456789full",
            "name": "gpu-triage-warm-faial-1000",
            "running": True,
            "status": "running",
            "image": docker_tool.MANAGED_IMAGES["faial"].default_tag,
            "target": "faial",
            "role": "pool",
            "namespace": "",
            "context_sha256": "old_stale_sha000",
            "uid_gid": "1000:1000",
            "mounts": [],
        }
        removed_ids: list[str] = []

        with (
            mock.patch.object(docker_tool, "list_managed_containers", return_value=[fake_container]),
            mock.patch.object(
                docker_tool,
                "inspect_docker_image",
                side_effect=lambda tag: {"present": True, "image": tag, "context_sha256": "new_fresh_sha999", "size_bytes": 100},
            ),
            mock.patch.object(
                docker_tool,
                "remove_container_force",
                side_effect=lambda cid: (removed_ids.append(cid) or True),
            ),
        ):
            res = docker_tool.reap_stale_containers(include_running=False, target="faial")

        self.assertEqual(removed_ids, ["abc123456789full"], msg=f"Stale-SHA pool container was not reaped: {res}")
        self.assertEqual(res["removed"], ["gpu-triage-warm-faial-1000"])
        self.assertEqual(res["remaining"], [])

    def test_docker_exec_session_close_unregisters_atexit_callback(self) -> None:
        sys.path.insert(0, str(DIAG.parent))
        from gpu_diag_lib.docker_tool import DockerExecSession

        unreg_calls: list[object] = []
        orig_unreg = atexit.unregister
        with (
            mock.patch.object(atexit, "unregister", side_effect=lambda fn: (unreg_calls.append(fn), orig_unreg(fn))),
            mock.patch("gpu_diag_lib.docker_tool.remove_container_force", return_value=True),
        ):
            sess = DockerExecSession(
                target="faial", image="img", reuse_mode="session", container_id="cid123",
                container_reused=False, role="session", mounted_roots=[], rw_roots=[], ro_roots=[], owns_container=True,
            )
            sess.close()
        self.assertTrue(unreg_calls, "DockerExecSession.close() did not unregister its atexit handler")
