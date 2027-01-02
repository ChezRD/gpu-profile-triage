"""Unit tests for W1.1 `config/backends.toml` and `codegen_core` backend protocol/registry."""
from __future__ import annotations

import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

SKILL_DIR = Path(__file__).resolve().parents[3]
SCRIPTS_DIR = SKILL_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from gpu_diag_lib.codegen_core import (  # noqa: E402
    BackendRegistry,
    BackendSpec,
    CodegenBackend,
    get_backend_spec,
    list_configured_backends,
    load_backend_config,
    resolve_backend_config_path,
    resolve_template_dir,
    validate_backends_config,
)


class _DummyCudaBackend:
    def __init__(self, spec: BackendSpec) -> None:
        self._spec = spec

    @property
    def name(self) -> str:
        return self._spec.name

    @property
    def spec(self) -> BackendSpec:
        return self._spec

    def list_rungs(self) -> list[str]:
        return ["r2b_ada"]

    def synthesize_policy(self, **kwargs: Any) -> dict[str, Any]:
        return {"ok": True, **kwargs}

    def emit_kernel(self, **kwargs: Any) -> dict[str, Any]:
        return {"ok": True, **kwargs}

    def verify_kernel(self, **kwargs: Any) -> dict[str, Any]:
        return {"ok": True, **kwargs}

    def emit_runtime(self, **kwargs: Any) -> dict[str, Any]:
        return {"ok": True, **kwargs}

    def build_bundle(self, **kwargs: Any) -> dict[str, Any]:
        return {"ok": True, **kwargs}

    def verify_bundle(self, **kwargs: Any) -> dict[str, Any]:
        return {"ok": True, **kwargs}


class CodegenCoreBackendsTests(unittest.TestCase):
    def test_live_backends_toml_and_resolution(self) -> None:
        self.assertEqual(validate_backends_config(SKILL_DIR), [])
        self.assertEqual(list_configured_backends(), ["cuda", "xe"])
        self.assertEqual(list_configured_backends(enabled_only=True), ["cuda"])

        cuda_spec = get_backend_spec("cuda")
        self.assertTrue(cuda_spec.enabled)
        self.assertEqual(cuda_spec.target_prefix, "sm_")
        self.assertEqual(cuda_spec.compiler, "nvcc")
        self.assertEqual(get_backend_spec("auto").name, "cuda")
        self.assertEqual(get_backend_spec(None).name, "cuda")

        xe_spec = get_backend_spec("xe")
        self.assertFalse(xe_spec.enabled)
        self.assertEqual(xe_spec.target_prefix, "xe_")
        self.assertEqual(xe_spec.compiler, "ocloc")

        rungs_path = resolve_backend_config_path("cuda", "rungs")
        self.assertTrue(rungs_path.is_file(), rungs_path)
        rungs_cfg = load_backend_config("cuda", "rungs")
        self.assertIn("rung_order", rungs_cfg)

        for kind in ("kernels", "runtime", "bench", "bindings", "common_runtime", "common_bindings"):
            d = resolve_template_dir(kind, "cuda")
            self.assertTrue(d.is_dir(), f"{kind} -> {d}")

    def test_protocol_and_registry_fail_closed(self) -> None:
        reg = BackendRegistry()
        cuda_spec = reg.get_spec("cuda", require_enabled=True)
        dummy = _DummyCudaBackend(cuda_spec)
        self.assertIsInstance(dummy, CodegenBackend)

        with self.assertRaises(KeyError):
            reg.get("cuda")

        reg.register(dummy)
        self.assertIs(reg.get("cuda"), dummy)
        self.assertIs(reg.get("auto"), dummy)
        self.assertEqual(reg.registered_names(), ["cuda"])

        with self.assertRaises(ValueError):
            reg.resolve_name("nonexistent_backend")

        with self.assertRaises(ValueError):
            reg.resolve_name("xe", require_enabled=True)

        self.assertEqual(reg.resolve_name("xe", require_enabled=False), "xe")

        with self.assertRaises(TypeError):
            reg.register(object())  # type: ignore[arg-type]

        with self.assertRaises(KeyError):
            resolve_backend_config_path("cuda", "nonexistent_cfg_key")

        with self.assertRaises(KeyError):
            resolve_template_dir("nonexistent_tpl_kind", "cuda")

    def test_broken_backends_toml_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory(prefix="cg_backends_neg_") as td:
            fake = Path(td) / "skill"
            shutil.copytree(SKILL_DIR / "config", fake / "config")
            shutil.copytree(SKILL_DIR / "templates", fake / "templates")
            self.assertEqual(validate_backends_config(fake), [])

            bp = fake / "config" / "backends.toml"
            orig = bp.read_text(encoding="utf-8")

            # Disabled default backend -> fail closed.
            bp.write_text(orig.replace("enabled = true", "enabled = false", 1), encoding="utf-8")
            errs_dis = validate_backends_config(fake)
            self.assertTrue(any("default_backend" in e and "enabled = true" in e for e in errs_dis), errs_dis)

            # Duplicate target prefix -> fail closed.
            bp.write_text(orig.replace('target_prefix = "xe_"', 'target_prefix = "sm_"', 1), encoding="utf-8")
            errs_dup = validate_backends_config(fake)
            self.assertTrue(any("duplicate `target_prefix`" in e for e in errs_dup), errs_dup)

            # Missing template dir on enabled backend -> fail closed.
            bp.write_text(orig.replace('kernels = "templates/backends/cuda"', 'kernels = "templates/missing_dir"', 1), encoding="utf-8")
            errs_tpl = validate_backends_config(fake)
            self.assertTrue(any("missing template dir" in e for e in errs_tpl), errs_tpl)

            # Missing config file on enabled backend -> fail closed.
            bp.write_text(orig.replace('rungs = "rungs.toml"', 'rungs = "missing_rungs.toml"', 1), encoding="utf-8")
            errs_cf = validate_backends_config(fake)
            self.assertTrue(any("missing config" in e for e in errs_cf), errs_cf)

    def test_no_hardcoded_wiring_sets_gate_fails_closed(self) -> None:
        from gpu_diag_lib.codegen_self_gates import _scan_codegen_contract_gates

        with tempfile.TemporaryDirectory(prefix="cg_hardcode_neg_") as td:
            fake = Path(td) / "skill"
            lib = fake / "scripts" / "gpu_diag_lib"
            lib.mkdir(parents=True)
            shutil.copytree(SKILL_DIR / "config", fake / "config")
            (lib / "codegen_bundle.py").write_text(
                '_LEAK = {"bmf_nanoquant_0p5b", "k5v5_paged_verify"}\n',
                encoding="utf-8",
            )
            errs = _scan_codegen_contract_gates(fake)
            self.assertTrue(any("NO_HARDCODED_WIRING_SETS" in e and "codegen_bundle.py" in e for e in errs), errs)

    def test_cuda_backend_dynamic_load_and_protocol(self) -> None:
        from gpu_diag_lib.backends.cuda import CudaCodegenBackend
        from gpu_diag_lib.codegen_core import load_backend

        be = load_backend("cuda")
        self.assertIsInstance(be, CodegenBackend)
        self.assertIsInstance(be, CudaCodegenBackend)
        self.assertIs(load_backend("auto"), be)
        self.assertEqual(len(be.list_rungs()), 9)
        plan = be.synthesize_policy(op="imma", quant="int8", sm="sm_89")
        self.assertTrue(plan.get("candidates"))
        with self.assertRaises(ValueError):
            load_backend("xe")

    def test_cli_backend_flag_routes_cuda_and_blocks_disabled_xe(self) -> None:
        import subprocess

        diag = str(SCRIPTS_DIR / "gpu_diag.py")
        ok = subprocess.run(
            [sys.executable, diag, "codegen", "--backend", "cuda", "--catalog", "--json"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(ok.returncode, 0, ok.stderr)
        self.assertIn('"rungs"', ok.stdout)
        self.assertIn('"r2b_ada"', ok.stdout)

        for subcmd in (
            ["codegen", "--backend", "xe", "--catalog"],
            ["codegen-perf-gate", "--backend", "xe", "--mode", "offline"],
            ["bundle-verify", "--backend", "xe", str(SKILL_DIR)],
            ["bundle-build", "--backend", "xe", str(SKILL_DIR)],
        ):
            res = subprocess.run(
                [sys.executable, diag, *subcmd],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(res.returncode, 0, f"Expected fail-closed for {subcmd}")
            self.assertIn("disabled in `config/backends.toml`", res.stderr)


if __name__ == "__main__":
    unittest.main()
