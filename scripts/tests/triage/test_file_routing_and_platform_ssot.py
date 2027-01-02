"""Contract tests for declarative file-extension/platform routing (`config/file_routing.toml`) and `intel_cpu` platform.

Contract:
- Plan Task 1 (`xe_opencl_parity_plan.md`):
  - `config/file_routing.toml` is the sole SSoT mapping source/binary extensions (`.cu`, `.cuh`, `.cl`, `.clh`,
    `.spv`, `.sycl`, `.asm`, `.s`) to `(language, default_platform, supported_platforms, default_verifiers)` and
    mapping external tool IDs (`ocloc`, `iga64`, `spirv_val`, `clang_opencl`, `opencl_aot`, `llvm_mca`, `oclgrind`,
    `cliloader`, `gtpin`) to `(host_bins, extra_search_dirs, docker_target)`.
  - `file_routing.classify_source(path, platform_hint=None)` returns deterministic `SourceRoute` and fails closed
    with `UnsupportedFileExtensionError` on unknown extensions and `UnsupportedPlatformError` on mismatched platform.
  - `file_routing.resolve_tool_backend(tool_id, prefer_docker=False)` enforces strict `host -> docker` resolution
    and raises `UnknownToolError` on unknown tool IDs.
  - `config_loader.validate_skill_configs(skill_dir)` fails closed on schema drift, unknown platform references,
    unknown docker targets, or empty `host_bins`/`default_verifiers` in `config/file_routing.toml`.
  - `test_platform.py` supports `intel_cpu` platform and probes the new OpenCL/Xe/CPU tool capabilities cleanly.
"""
from __future__ import annotations

import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

_SCRIPTS_DIR = str(Path(__file__).resolve().parents[2])
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from gpu_diag_lib import config_loader, test_platform  # noqa: E402

SKILL_ROOT = config_loader.SKILL_ROOT


def _copy_skill_configs(dst: Path) -> Path:
    shutil.copytree(SKILL_ROOT / "config", dst / "config")
    shutil.copytree(SKILL_ROOT / "docker", dst / "docker")
    return dst


class FileRoutingSsotTests(unittest.TestCase):
    EXEC_TIER = "unit"
    PLATFORM = "common"

    def test_01_classify_cuda_opencl_spirv_sycl_isa_and_platform_overrides(self) -> None:
        from gpu_diag_lib import file_routing

        r_cu = file_routing.classify_source(Path("kernels/gemm.cu"))
        self.assertEqual(r_cu.ext, ".cu")
        self.assertEqual(r_cu.language, "cuda")
        self.assertEqual(r_cu.platform, "cuda")
        self.assertIn("faial", r_cu.default_verifiers)

        r_cl_default = file_routing.classify_source(Path("zero/kernels/moe_one.cl"))
        self.assertEqual(r_cl_default.language, "opencl")
        self.assertEqual(r_cl_default.platform, "xe")
        self.assertIn("intel_cpu", r_cl_default.supported_platforms)
        self.assertIn("xe-faial", r_cl_default.default_verifiers)

        r_cl_cpu = file_routing.classify_source(Path("zero/kernels/moe_one.cl"), platform_hint="intel_cpu")
        self.assertEqual(r_cl_cpu.language, "opencl")
        self.assertEqual(r_cl_cpu.platform, "intel_cpu")

        r_spv = file_routing.classify_source(Path("build/k.spv"))
        self.assertEqual(r_spv.language, "spirv")
        self.assertEqual(r_spv.platform, "xe")

        r_s = file_routing.classify_source(Path("build/k.s"))
        self.assertEqual(r_s.language, "intel_cpu_isa")
        self.assertEqual(r_s.platform, "intel_cpu")

        with self.assertRaises(file_routing.UnsupportedPlatformError):
            file_routing.classify_source(Path("zero/kernels/moe_one.cl"), platform_hint="cuda")

        with self.assertRaises(file_routing.UnsupportedFileExtensionError):
            file_routing.classify_source(Path("README.txt"))

    def test_02_resolve_tool_backend_host_first_then_docker_fallback(self) -> None:
        from gpu_diag_lib import file_routing

        with mock.patch("shutil.which", side_effect=lambda b: "/usr/bin/oclgrind" if b == "oclgrind" else None):
            res_host = file_routing.resolve_tool_backend("oclgrind")
            self.assertEqual(res_host.mode, "host")
            self.assertEqual(res_host.host_bin, Path("/usr/bin/oclgrind"))
            self.assertEqual(res_host.docker_target, "oclgrind")

            res_forced = file_routing.resolve_tool_backend("oclgrind", prefer_docker=True)
            self.assertEqual(res_forced.mode, "docker")
            self.assertIsNone(res_forced.host_bin)
            self.assertEqual(res_forced.docker_target, "oclgrind")

        with (
            mock.patch("shutil.which", return_value=None),
            mock.patch.object(Path, "is_file", return_value=False),
        ):
            res_docker = file_routing.resolve_tool_backend("oclgrind")
            self.assertEqual(res_docker.mode, "docker")
            self.assertIsNone(res_docker.host_bin)
            self.assertEqual(res_docker.docker_target, "oclgrind")

        with self.assertRaises(file_routing.UnknownToolError):
            file_routing.resolve_tool_backend("nonexistent_tool_xyz")

    def test_03_invalid_file_routing_toml_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = _copy_skill_configs(Path(td))
            bad_cfg = root / "config" / "file_routing.toml"
            bad_cfg.write_text(
                'schema_version = 1\n'
                '[platforms]\nvalid = ["cuda", "xe", "intel_cpu", "common"]\n'
                '[extensions.".cl"]\n'
                'language = "opencl"\n'
                'default_platform = "tpu"\n'
                'supported_platforms = ["tpu"]\n'
                'default_verifiers = []\n'
                '[tools.bad_tool]\n'
                'host_bins = []\n'
                'extra_search_dirs = []\n'
                'docker_target = "missing_img"\n',
                encoding="utf-8",
            )
            errs = config_loader.validate_skill_configs(root)
            joined = "\n".join(errs)
            self.assertIn("file_routing.toml", joined)
            self.assertIn("tpu", joined)
            self.assertIn("bad_tool", joined)

    def test_04_backends_and_test_platform_include_intel_cpu_and_new_caps(self) -> None:
        backends = config_loader.load_backends_cfg()
        self.assertIn("intel_cpu", backends.get("backend_order") or [])
        self.assertIn("intel_cpu", backends.get("backends") or {})
        self.assertIn("intel_cpu", test_platform.PLATFORMS)
        for cap in ("opencl_aot", "llvm_mca", "spirv_val", "oclgrind", "cliloader", "icpx_device_san", "gtpin"):
            self.assertIn(cap, test_platform.ALL_CAPABILITIES)
        caps = test_platform.probe_host_capabilities()
        for cap in ("opencl_aot", "llvm_mca", "spirv_val", "oclgrind", "cliloader", "icpx_device_san", "gtpin"):
            self.assertIn(cap, caps)
            self.assertIsInstance(caps[cap], bool)


if __name__ == "__main__":
    unittest.main()
