"""Shared test fixtures, GPU/Docker capability probes, and CLI runner for gpu_diag tests."""
from __future__ import annotations

import functools
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent.parent
SKILL_DIR = SCRIPTS_DIR.parent
DIAG = SCRIPTS_DIR / "gpu_diag.py"
RECIPES_DIR = SKILL_DIR / "references" / "recipes"
RECIPES_INDEX = SKILL_DIR / "references" / "recipes-index.md"

if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

@functools.lru_cache(maxsize=1)
def _detect_local_gpu_arch() -> str | None:
    """Return local NVIDIA GPU arch tag (e.g. 'sm_89') or None if no live GPU is attached."""
    smi = shutil.which("nvidia-smi")
    if not smi:
        return None
    try:
        res = subprocess.run(
            [smi, "--query-gpu=compute_cap", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=5,
            check=False,
        )
        if res.returncode != 0:
            return None
        for ln in res.stdout.splitlines():
            m = re.match(r"\s*(\d+)\.(\d+)\s*$", ln)
            if m:
                return f"sm_{m.group(1)}{m.group(2)}"
    except Exception:
        return None
    return None


@functools.lru_cache(maxsize=1)
def _docker_daemon_ok() -> bool:
    if not shutil.which("docker"):
        return False
    try:
        res = subprocess.run(["docker", "info"], capture_output=True, text=True, timeout=5, check=False)
        return res.returncode == 0
    except Exception:
        return False


@functools.lru_cache(maxsize=16)
def _nvcc_supports_arch(arch: str) -> bool:
    nvcc = shutil.which("nvcc")
    if not nvcc:
        return False
    base = arch[:-1] if (len(arch) > 4 and arch[-1] in ("a", "f")) else arch
    for flag, prefix in (("--list-gpu-code", "sm_"), ("--list-gpu-arch", "compute_")):
        try:
            res = subprocess.run([nvcc, flag], capture_output=True, text=True, timeout=5, check=False)
            if res.returncode == 0 and res.stdout.strip():
                supported = {
                    "sm_" + ln.strip()[len(prefix):]
                    for ln in res.stdout.splitlines()
                    if ln.strip().startswith(prefix)
                }
                if supported:
                    return (arch in supported) or (base in supported)
        except Exception:
            continue
    return arch in ("sm_80", "sm_86", "sm_89", "sm_90a")


@functools.lru_cache(maxsize=8)
def _docker_image_present(tag: str) -> bool:
    """Return True iff `tag` is already present locally in Docker (never triggers auto-build)."""
    if not _docker_daemon_ok():
        return False
    try:
        res = subprocess.run(["docker", "image", "inspect", tag], capture_output=True, text=True, timeout=5, check=False)
        return res.returncode == 0
    except Exception:
        return False


@functools.lru_cache(maxsize=16)
def _has_ptxas_backend(arch: str = "sm_89") -> bool:
    """Return True if `ptxas-matrix` can compile `arch` via host `nvcc`+`cuobjdump` OR pre-built Docker image."""
    if shutil.which("nvcc") and shutil.which("cuobjdump") and _nvcc_supports_arch(arch):
        return True
    from gpu_diag_lib.common import CUDA_LEGACY_IMAGE_DEFAULT, CUDA_MODERN_IMAGE_DEFAULT
    if arch in ("sm_61", "sm_70"):
        return _docker_image_present(CUDA_LEGACY_IMAGE_DEFAULT)
    return _docker_image_present(CUDA_MODERN_IMAGE_DEFAULT)


@functools.lru_cache(maxsize=1)
def _has_cuobjdump_backend() -> bool:
    """Return True if `cuobjdump` is available on host OR via a pre-built Docker CUDA image."""
    if shutil.which("cuobjdump"):
        return True
    from gpu_diag_lib.common import CUDA_LEGACY_IMAGE_DEFAULT, CUDA_MODERN_IMAGE_DEFAULT
    return _docker_image_present(CUDA_MODERN_IMAGE_DEFAULT) or _docker_image_present(CUDA_LEGACY_IMAGE_DEFAULT)


@functools.lru_cache(maxsize=1)
def _has_faial_backend() -> bool:
    """Return True if native `faial-drf` OR pre-built `gpu-triage-faial` Docker image is available."""
    if shutil.which("faial-drf"):
        return True
    from gpu_diag_lib.common import FAIAL_DOCKER_IMAGE_DEFAULT
    return _docker_image_present(FAIAL_DOCKER_IMAGE_DEFAULT)


@functools.lru_cache(maxsize=1)
def _jscpd_available() -> bool:
    sys.path.insert(0, str(DIAG.parent))
    from gpu_diag_lib.hygiene_tool import _find_jscpd_bin
    return _find_jscpd_bin() is not None


def run_diag(*args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    cmd = [sys.executable, str(DIAG), *args]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if check and res.returncode != 0:
        raise AssertionError(
            f"Command failed (rc={res.returncode}): {' '.join(cmd)}\n"
            f"--- STDOUT ---\n{res.stdout}\n--- STDERR ---\n{res.stderr}"
        )
    return res


class GpuDiagTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        # Isolate test Docker pool containers from any live concurrent agent sessions on the same host.
        cls._prev_docker_ns = os.environ.get("GPU_TRIAGE_DOCKER_NAMESPACE")
        os.environ["GPU_TRIAGE_DOCKER_NAMESPACE"] = f"ut{os.getpid()}"

    @classmethod
    def tearDownClass(cls) -> None:
        try:
            if shutil.which("docker"):
                run_diag("docker", "down", check=False)
        finally:
            if cls._prev_docker_ns is None:
                os.environ.pop("GPU_TRIAGE_DOCKER_NAMESPACE", None)
            else:
                os.environ["GPU_TRIAGE_DOCKER_NAMESPACE"] = cls._prev_docker_ns

    def setUp(self) -> None:
        self._td = tempfile.TemporaryDirectory()
        self.td = Path(self._td.name)
        os.chmod(self.td, 0o777)

    def tearDown(self) -> None:
        self._td.cleanup()

