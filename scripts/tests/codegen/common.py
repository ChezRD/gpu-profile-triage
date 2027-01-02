"""Contract tests for `gpu_diag.py codegen` (Policy synthesis, standalone/include rendering, live verification, SASS & GPU parity)."""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

_TESTS_DIR = Path(__file__).resolve().parent.parent
_SCRIPTS_DIR = _TESTS_DIR.parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from gpu_diag_lib import docker_tool  # noqa: E402
from gpu_diag_lib.common import find_nvidia_bin_optional  # noqa: E402

DIAG = _SCRIPTS_DIR / "gpu_diag.py"


def _run_diag(*args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    cmd = [sys.executable, str(DIAG), *args]
    res = subprocess.run(cmd, text=True, capture_output=True, check=False)
    if check and res.returncode != 0:
        raise AssertionError(f"Command failed (rc={res.returncode}): {cmd}\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")
    return res


def _detect_live_gpu_arch() -> str | None:
    if not find_nvidia_bin_optional("nvcc"):
        return None
    smi = shutil.which("nvidia-smi")
    if not smi:
        return None
    r = subprocess.run([smi, "--query-gpu=compute_cap", "--format=csv,noheader"], text=True, capture_output=True, check=False)
    if r.returncode != 0 or not r.stdout.strip():
        return None
    cap = r.stdout.strip().splitlines()[0].strip()
    if "." not in cap:
        return None
    maj, mn = cap.split(".", 1)
    return f"sm_{int(maj)}{int(mn)}"


_LIVE_SM = _detect_live_gpu_arch()
_FAIAL_DOCKER_READY = bool(docker_tool.docker_daemon_ready()[0]) and bool(
    docker_tool.inspect_docker_image(docker_tool.FAIAL_DOCKER_IMAGE_DEFAULT).get("present")
)


