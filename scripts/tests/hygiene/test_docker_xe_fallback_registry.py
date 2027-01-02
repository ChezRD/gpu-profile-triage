"""Contract tests for TOML-driven Docker fallback registry (`config/docker_images.toml`) and Xe/CPU Dockerfiles.

Contract:
- Plan Task 2 (`xe_opencl_parity_plan.md`):
  - `config/docker_images.toml` defines `default_tag`, `dockerfile`, `extra_hash_paths`, and `tools_provided` for all
    8 skill-managed targets: `faial`, `cuda-legacy`, `cuda-modern`, `xe-opencl`, `xe-cpu-aot`, `oclgrind`,
    `opencl-intercept`, `xe-gtpin`.
  - `docker_tool_parts/specs_and_mounts.py` reads `default_tag` strictly from `config/docker_images.toml` (zero
    hardcoded `_DEFAULT_TAG_BY_TARGET` mapping in Python).
  - Every `docker/Dockerfile.<target>` exists and carries required managed labels (`gpu_triage.managed="1"`,
    `gpu_triage.target="<target>"`, `gpu_triage.context_sha256="${GPU_TRIAGE_CONTEXT_SHA}"`).
  - `config_loader.validate_skill_configs(skill_dir)` cross-checks every `file_routing.toml` `tools.*.docker_target`
    against `docker_images.toml` `[images.*]` and fails closed on missing targets or missing `default_tag`.
"""
from __future__ import annotations

import shutil
import sys
import tempfile
import unittest
from pathlib import Path

_SCRIPTS_DIR = str(Path(__file__).resolve().parents[2])
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from gpu_diag_lib import config_loader, docker_tool  # noqa: E402

SKILL_ROOT = config_loader.SKILL_ROOT
EXPECTED_TARGETS = (
    "faial",
    "cuda-legacy",
    "cuda-modern",
    "xe-opencl",
    "xe-cpu-aot",
    "oclgrind",
    "opencl-intercept",
    "xe-gtpin",
)


class DockerXeFallbackRegistryTests(unittest.TestCase):
    EXEC_TIER = "unit"
    PLATFORM = "common"

    def test_01_all_8_managed_targets_loaded_from_toml_with_valid_dockerfiles(self) -> None:
        for tgt in EXPECTED_TARGETS:
            self.assertIn(tgt, docker_tool.MANAGED_IMAGES, f"Missing target `{tgt}` in MANAGED_IMAGES")
            spec = docker_tool.MANAGED_IMAGES[tgt]
            self.assertEqual(spec.target, tgt)
            self.assertTrue(spec.default_tag.startswith("gpu-triage-"), f"Bad default_tag for `{tgt}`: {spec.default_tag!r}")
            df_path = SKILL_ROOT / "docker" / spec.dockerfile
            self.assertTrue(df_path.is_file(), f"Missing Dockerfile: {df_path}")
            txt = df_path.read_text(encoding="utf-8")
            self.assertIn('gpu_triage.managed="1"', txt, f"{df_path.name} missing managed label")
            self.assertIn(f'gpu_triage.target="{tgt}"', txt, f"{df_path.name} missing target label")
            self.assertIn('gpu_triage.context_sha256="${GPU_TRIAGE_CONTEXT_SHA}"', txt, f"{df_path.name} missing context sha label")

    def test_02_specs_and_mounts_has_no_hardcoded_default_tag_map(self) -> None:
        src = (SKILL_ROOT / "scripts" / "gpu_diag_lib" / "docker_tool_parts" / "specs_and_mounts.py").read_text(encoding="utf-8")
        self.assertNotIn("_DEFAULT_TAG_BY_TARGET", src)

    def test_03_file_routing_unknown_docker_target_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            shutil.copytree(SKILL_ROOT / "config", root / "config")
            shutil.copytree(SKILL_ROOT / "docker", root / "docker")
            fr_p = root / "config" / "file_routing.toml"
            fr_txt = fr_p.read_text(encoding="utf-8") + (
                '\n[tools.phantom_tool]\n'
                'host_bins = ["phantom"]\n'
                'extra_search_dirs = []\n'
                'docker_target = "does-not-exist-img"\n'
            )
            fr_p.write_text(fr_txt, encoding="utf-8")
            errs = config_loader.validate_skill_configs(root)
            joined = "\n".join(errs)
            self.assertIn("does-not-exist-img", joined)
            self.assertIn("phantom_tool", joined)


if __name__ == "__main__":
    unittest.main()
