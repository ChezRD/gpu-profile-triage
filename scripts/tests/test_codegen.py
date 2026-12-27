"""Contract tests for `gpu_diag.py codegen` (Policy synthesis, standalone/include rendering, live verification, SASS & GPU parity)."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

_TESTS_DIR = Path(__file__).resolve().parent
_SCRIPTS_DIR = _TESTS_DIR.parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from gpu_diag_lib.codegen_policy import (  # noqa: E402
    ATTN_QUANTS,
    GEMV_QUANTS,
    IMMA_QUANTS,
    LM_HEAD_QUANTS,
    MOE_EPILOGUES,
    NORM_EPILOGUES,
    closed_form_swizzle,
    synthesize_policies,
)
from gpu_diag_lib.codegen_tool import TEMPLATES_DIR, render_kernel_source, run_codegen  # noqa: E402
from gpu_diag_lib.common import find_nvidia_bin_optional  # noqa: E402
from gpu_diag_lib import docker_tool  # noqa: E402
from gpu_diag_lib.hygiene_tool import run_hygiene  # noqa: E402
from gpu_diag_lib.audit_tool import audit_binary_and_sources  # noqa: E402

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


class CodegenPolicyContractTests(unittest.TestCase):
    """Offline hardware-math, boundary, and fail-closed policy synthesis tests."""

    def test_01_reserved_smem_boundary_on_sm89(self) -> None:
        # On sm_89, reserved SMEM = 1024 B.
        # s3 64x64x64 tile uses 24576 B -> 24576 + 1024 = 25600 B (25.0 KiB).
        # Setting --max-smem-kb 24.5 MUST reject s3 and select s2 (16384 + 1024 = 17408 B).
        plan_24_5 = synthesize_policies(op="imma", sm="sm_89", quant="int8", max_smem_kb=24.5)
        self.assertTrue(plan_24_5["candidates"])
        for c in plan_24_5["candidates"]:
            self.assertEqual(c["stages"], 2, f"Expected s3 rejected at 24.5 KiB (24576+1024>25088): {c}")
            self.assertLessEqual(c["effective_smem_bytes"], int(24.5 * 1024))
            self.assertEqual(c["reserved_smem_bytes"], 1024)

        # At 16.5 KiB (16896 B), even s2 (16384 + 1024 = 17408 B) exceeds budget -> MUST fail closed.
        with self.assertRaises(ValueError) as ctx:
            synthesize_policies(op="imma", sm="sm_89", quant="int8", max_smem_kb=16.5)
        self.assertIn("reserved", str(ctx.exception))

    def test_02_sm86_sm89_dead_zone_avoidance_at_256t(self) -> None:
        # 88..120 regs @ 256t on sm_86/sm_89 drops 3->2 CTA/SM without using 128-reg budget.
        for sm in ("sm_86", "sm_89"):
            plan = synthesize_policies(op="imma", sm=sm, quant="int8", threads=256, max_regs=104)
            self.assertTrue(any("dead-zone" in w for w in plan["warnings"]), plan["warnings"])
            for c in plan["candidates"]:
                self.assertFalse(88 <= c["max_regs"] <= 120, f"Dead-zone reg cap leaked on {sm}: {c}")
                self.assertLessEqual(c["max_regs"], 80)

    def test_03_fail_closed_unsupported_arch_and_constraints(self) -> None:
        # imma on sm_61/sm_70 MUST fail closed and suggest --op gemv
        for sm in ("sm_61", "sm_70"):
            with self.assertRaises(ValueError) as ctx:
                synthesize_policies(op="imma", sm=sm, quant="int8")
            self.assertIn("gemv", str(ctx.exception))

        # Invalid quant / epilogue / unaligned K
        with self.assertRaises(ValueError):
            synthesize_policies(op="gemv", sm="sm_89", quant="int8")
        with self.assertRaises(ValueError):
            synthesize_policies(op="imma", sm="sm_89", quant="q8_0")
        with self.assertRaises(ValueError):
            synthesize_policies(op="norm_quant", sm="sm_89", epilogue="rmsnorm_fwht_quant", k_dim=100)
        with self.assertRaises(ValueError):
            synthesize_policies(op="gemv", sm="sm_89", quant="q8_0p", k_dim=48)
        with self.assertRaises(ValueError):
            synthesize_policies(op="imma", sm="sm_89", quant="int8", k_dim=32)
        with self.assertRaises(ValueError):
            synthesize_policies(op="attn_decode", sm="sm_89", quant="q8_kv", head_dim=96)
        with self.assertRaises(ValueError):
            synthesize_policies(op="moe_route", sm="sm_89", epilogue="topk_softmax", top_k=16)
        with self.assertRaises(ValueError):
            synthesize_policies(op="lm_head_screen", sm="sm_89", quant="q8_cert", k_dim=48)

    def test_04_closed_form_swizzle_and_bk_invariants(self) -> None:
        self.assertEqual(closed_form_swizzle(32), (2, 1))
        self.assertEqual(closed_form_swizzle(64), (1, 3))
        self.assertEqual(closed_form_swizzle(128), (0, 7))
        with self.assertRaises(ValueError):
            closed_form_swizzle(48)

        # sm_80+ enforces BK >= 64; sm_75 uses BK = 32
        plan_89 = synthesize_policies(op="imma", sm="sm_89", quant="mxfp4")
        for c in plan_89["candidates"]:
            self.assertGreaterEqual(c["bk"], 64)
            self.assertTrue(c["forbid_evict_first"])
            self.assertFalse(c["require_evict_first"])

        plan_75 = synthesize_policies(op="imma", sm="sm_75", quant="int8")
        for c in plan_75["candidates"]:
            self.assertEqual(c["bk"], 32)
            self.assertEqual((c["swizzle_shift"], c["swizzle_mask"]), (2, 1))

        # sm_120a gemv emits dp4a 0.5x throttle advisory
        plan_120 = synthesize_policies(op="gemv", sm="sm_120a", quant="q8_0p")
        self.assertTrue(any("0.5x" in w for w in plan_120["warnings"]), plan_120["warnings"])

    def test_05_all_19_standalone_render_hygiene_clean(self) -> None:
        """All 19 (op, mode) standalone emissions across all 6 families pass hygiene --strict (0 __CUDA_ARCH__, 0 dead helpers, 0 clones, 0 naming recs)."""
        cases = (
            [("gemv", q, None) for q in GEMV_QUANTS]
            + [("norm_quant", None, e) for e in NORM_EPILOGUES]
            + [("imma", q, None) for q in IMMA_QUANTS]
            + [("attn_decode", q, None) for q in ATTN_QUANTS]
            + [("moe_route", None, e) for e in MOE_EPILOGUES]
            + [("lm_head_screen", q, None) for q in LM_HEAD_QUANTS]
        )
        with tempfile.TemporaryDirectory(prefix="gd_cg_hyg_") as td:
            for op, q, e in cases:
                plan = synthesize_policies(op=op, sm="sm_89", quant=q, epilogue=e)
                cand = plan["candidates"][0]
                src = render_kernel_source(plan=plan, cand=cand, kernel_name=plan["kernel_name"], standalone=True)
                self.assertNotIn("__CUDA_ARCH__", src, f"Standalone {op}/{q or e} leaked __CUDA_ARCH__")
                self.assertTrue(src.isascii(), f"Standalone {op}/{q or e} contains non-ASCII")
                self.assertIn('extern "C" __global__', src)
                out_f = Path(td) / f"{plan['kernel_name']}.cu"
                out_f.write_text(src, encoding="utf-8")
                hyg = run_hygiene(
                    [out_f],
                    audit_fn=audit_binary_and_sources,
                    check_duplicates=True,
                    check_dead_helpers=True,
                    check_naming=True,
                )
                self.assertTrue(hyg["passed"], f"Hygiene failed on {op}/{q or e}: {hyg['violations']}")
                self.assertEqual(hyg["dead_helpers_report"]["dead_count"], 0, f"Dead helpers in {op}/{q or e}: {hyg['dead_helpers']}")
                self.assertEqual(hyg["duplicates"]["clones"], 0, f"Clones in {op}/{q or e}: {hyg['duplicates']}")
                self.assertEqual(hyg["naming_recommendations"]["count"], 0, f"Naming rec in {op}/{q or e}")

    def test_06_include_mode_and_cli_show_report(self) -> None:
        with tempfile.TemporaryDirectory(prefix="gd_cg_inc_") as td:
            out_cu = Path(td) / "inc_gemv.cu"
            out_json = Path(td) / "codegen.json"
            _run_diag(
                "codegen", "--op", "gemv", "--sm", "sm_89", "--quant", "q4_0",
                "--include-mode", "--no-verify", "-o", str(out_cu), "--json-out", str(out_json),
            )
            txt = out_cu.read_text(encoding="utf-8")
            self.assertIn('#include "skel_gemv_quant.cuh"', txt)
            self.assertNotIn("__CUDA_ARCH__", txt)
            rep = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(rep["kind"], "codegen")
            self.assertTrue(rep["passed"])
            self.assertFalse(rep["standalone"])
            sh = _run_diag("show", str(out_json))
            self.assertIn("CUDA Codegen (gemv/q4_0 @ sm_89", sh.stdout)

    def test_07_run_cuobjdump_legacy_deprecated_fallback(self) -> None:
        """Host cuobjdump failing with deprecated legacy SM61 must transparently route to `cuda-legacy` Docker."""
        fake_host_fail = subprocess.CompletedProcess(
            args=["cuobjdump"],
            returncode=1,
            stdout="",
            stderr='nvdisasm fatal   : CUDA architecture "SM61" is deprecated. Please use CUDA toolkit 13.0 or earlier',
        )
        fake_docker_ok = subprocess.CompletedProcess(args=["cuobjdump"], returncode=0, stdout="code for sm_61\n", stderr="")
        captured_targets: list[str] = []

        class _FakeSess:
            def __enter__(self) -> "_FakeSess":
                return self

            def __exit__(self, *_a: object) -> bool:
                return False

        def _fake_acquire(target: str, **_kw: object) -> _FakeSess:
            captured_targets.append(target)
            return _FakeSess()

        with tempfile.TemporaryDirectory(prefix="gd_cuobj_test_") as td:
            dummy_cubin = Path(td) / "a.cubin"
            dummy_cubin.write_bytes(b"\x7fELF")
            with (
                mock.patch.object(docker_tool, "find_nvidia_bin_optional", return_value="/usr/bin/cuobjdump"),
                mock.patch.object(docker_tool, "run_cmd", return_value=fake_host_fail),
                mock.patch.object(docker_tool, "docker_daemon_ready", return_value=(True, "")),
                mock.patch.object(docker_tool, "inspect_docker_image", return_value={"present": True}),
                mock.patch.object(docker_tool, "acquire_docker_session", side_effect=_fake_acquire),
                mock.patch.object(docker_tool, "run_in_docker_session", return_value=fake_docker_ok),
            ):
                res = docker_tool.run_cuobjdump(dummy_cubin, ["-sass"])
            self.assertEqual(res.returncode, 0)
            self.assertEqual(captured_targets, ["cuda-legacy"])

            # Non-deprecated host failure must NOT spuriously invoke Docker
            captured_targets.clear()
            fake_other_fail = subprocess.CompletedProcess(args=["cuobjdump"], returncode=1, stdout="", stderr="File is not an ELF")
            with (
                mock.patch.object(docker_tool, "find_nvidia_bin_optional", return_value="/usr/bin/cuobjdump"),
                mock.patch.object(docker_tool, "run_cmd", return_value=fake_other_fail),
                mock.patch.object(docker_tool, "acquire_docker_session", side_effect=_fake_acquire),
            ):
                res2 = docker_tool.run_cuobjdump(dummy_cubin, ["-sass"])
            self.assertEqual(res2.returncode, 1)
            self.assertEqual(captured_targets, [])


@unittest.skipUnless(_LIVE_SM is not None and _FAIAL_DOCKER_READY, "Requires live NVIDIA GPU + nvcc + Faial Docker image")
class CodegenLiveSiliconTests(unittest.TestCase):
    """Live closed-loop verification (hygiene + ptxas + audit + faial + SASS signatures + GPU parity + sanitize)."""

    def test_08_live_verify_all_three_families_and_sass_signatures(self) -> None:
        assert _LIVE_SM is not None
        nvcc = find_nvidia_bin_optional("nvcc")
        cuobjdump = find_nvidia_bin_optional("cuobjdump")
        assert nvcc and cuobjdump

        specs = [
            ("gemv", "q8_0", None, ["LDG.E.EF", "IDP.4A", "SHF"], ["LDG.E.U8"]),
            ("gemv", "mxfp4", None, ["LDG.E.EF", "IDP.4A", "PRMT", "LOP3"], []),
            ("norm_quant", None, "rmsnorm_fwht_quant", ["REDUX.MAX", "SHFL"], ["F2I"]),
            ("imma", "q4_0", None, ["IMMA.16832.S8", "LDSM"], ["LDG.E.EF"]),
            ("attn_decode", "k4v4_kv", None, ["LDG.E.EF", "IDP.4A", "LOP3"], []),
            ("moe_route", None, "topk_sigmoid", ["MUFU.TANH", "SHFL"], []),
            ("lm_head_screen", "bitplane_screen", None, ["LDG.E.EF", "IDP.4A", "VOTE"], []),
        ]
        with tempfile.TemporaryDirectory(prefix="gd_cg_live_") as td:
            for op, q, e, must_have, must_forbid in specs:
                out_cu = Path(td) / f"{op}.cu"
                rep = run_codegen(
                    op=op, sm=_LIVE_SM, quant=q, epilogue=e, out_path=out_cu, standalone=True, verify=True
                )
                self.assertTrue(rep["passed"], f"Live verify failed for {op}/{q or e}: {rep['attempts']}")
                self.assertTrue(out_cu.is_file())
                att = rep["attempts"][-1]
                self.assertEqual(att["ptxas"]["stack_bytes"], 0)
                self.assertEqual(att["ptxas"]["spill_stores"], 0)
                self.assertEqual(att["ptxas"]["spill_loads"], 0)
                self.assertEqual(att["faial"]["drf"], "PASS")
                self.assertEqual(att["faial"]["bc_max"], 0)
                self.assertEqual(att["faial"]["ua_verdict"], "PASS")
                self.assertTrue(att["audit"]["pure_int_gate_passed"])
                self.assertEqual(att["hygiene"]["dead_helpers"], 0)
                self.assertEqual(att["hygiene"]["clones"], 0)

                # Verify real SASS signature polarity on target SM (>= sm_80)
                if int(_LIVE_SM.replace("sm_", "").rstrip("af")) >= 80:
                    cubin = Path(td) / f"{op}.cubin"
                    cr = subprocess.run(
                        [nvcc, "-cubin", "-O3", "-std=c++20", "--use_fast_math", f"-arch={_LIVE_SM}", str(out_cu), "-o", str(cubin)],
                        text=True, capture_output=True, check=False,
                    )
                    self.assertEqual(cr.returncode, 0, cr.stderr)
                    sr = subprocess.run([cuobjdump, "-sass", str(cubin)], text=True, capture_output=True, check=False)
                    self.assertEqual(sr.returncode, 0, sr.stderr)
                    sass = sr.stdout
                    for tok in must_have:
                        self.assertRegex(sass, re.escape(tok), f"{op} SASS missing required `{tok}`")
                    for tok in must_forbid:
                        self.assertNotIn(tok, sass, f"{op} SASS contained forbidden `{tok}`")

    def test_09_live_fail_closed_impossible_reg_cap_writes_no_file(self) -> None:
        """An impossible `--max-regs 24` on `imma/q4_0` MUST fail closed (exit 1) and NOT emit broken `.cu`."""
        assert _LIVE_SM is not None
        with tempfile.TemporaryDirectory(prefix="gd_cg_fail_") as td:
            out_cu = Path(td) / "should_not_exist.cu"
            res = _run_diag(
                "codegen", "--op", "imma", "--sm", _LIVE_SM, "--quant", "q4_0",
                "--max-regs", "24", "-o", str(out_cu), check=False,
            )
            self.assertEqual(res.returncode, 1, f"Expected fail-closed exit 1, got {res.returncode}\n{res.stdout}")
            self.assertFalse(out_cu.exists(), "Failed codegen MUST NOT write broken kernel file to --out")

    def test_10_live_include_mode_compiles_with_templates_dir(self) -> None:
        assert _LIVE_SM is not None
        with tempfile.TemporaryDirectory(prefix="gd_cg_inc_live_") as td:
            out_cu = Path(td) / "inc_imma.cu"
            _run_diag(
                "codegen", "--op", "imma", "--sm", _LIVE_SM, "--quant", "int8",
                "--include-mode", "--no-verify", "-o", str(out_cu),
            )
            pm = _run_diag(
                "ptxas-matrix", str(out_cu), "--archs", _LIVE_SM,
                "-I", str(TEMPLATES_DIR), "--max-regs", "128",
            )
            self.assertIn("PASS", pm.stdout)


if __name__ == "__main__":
    unittest.main()
