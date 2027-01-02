"""Core policy synthesis, rendering, and shared-header tests."""
from __future__ import annotations

import concurrent.futures
import json
import subprocess
import tempfile
from pathlib import Path
from typing import Self
from unittest import mock

from gpu_diag_lib import docker_tool
from gpu_diag_lib.audit_tool import audit_binary_and_sources
from gpu_diag_lib.codegen_bench import render_bench_harness
from gpu_diag_lib.codegen_policy import (
    ATTN_QUANTS,
    GEMV_QUANTS,
    IMMA_QUANTS,
    IMMA_SWAPAB_ONLY_QUANTS,
    LM_HEAD_QUANTS,
    MOE_EPILOGUES,
    NORM_EPILOGUES,
    TRELLIS_DP_EPILOGUES,
    build_codegen_catalog,
    closed_form_swizzle,
    compute_paged_4k_geometry,
    synthesize_policies,
)
from gpu_diag_lib.codegen_tool import render_kernel_source
from gpu_diag_lib.cuda_ast import prefetch_cuda_asts
from gpu_diag_lib.cuda_caps import (
    find_cuda_include_dir,
    get_sm_feature_flags,
    get_sm_hw_caps_from_headers,
    probe_live_cuda_device,
)
from gpu_diag_lib.hygiene_tool import run_hygiene

from .common import _LIVE_SM, _run_diag


class CodegenPolicyCoreMixin:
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

    def test_05_all_standalone_render_hygiene_clean(self) -> None:
        """All (op, mode) standalone emissions across all 7 families (incl. SwapAB fwht128_out & trellis_dp) pass hygiene --strict."""
        cases: list[tuple[str, str | None, str | None, str | None]] = (
            [("gemv", q, None, None) for q in GEMV_QUANTS]
            + [("norm_quant", None, e, None) for e in NORM_EPILOGUES]
            + [("imma", q, None, None) for q in IMMA_QUANTS]
            + [("imma", q, None, "fwht128_out") for q in ("int8", "lut16", "trellis_8b_pair")]
            + [("attn_decode", q, None, None) for q in ATTN_QUANTS]
            + [("moe_route", None, e, None) for e in MOE_EPILOGUES]
            + [("lm_head_screen", q, None, None) for q in LM_HEAD_QUANTS]
            + [("trellis_dp", None, e, None) for e in TRELLIS_DP_EPILOGUES]
            + [("embed", "embed_quant_lookup", None, None), ("sample", "sample_topkp_minp", None, None), ("spec_ctrl", "spec_accept_reject", None, None), ("attn_prefill", "dp4a_flash_prefill", None, None)]
        )
        with tempfile.TemporaryDirectory(prefix="gd_cg_hyg_") as td:
            rendered: list[tuple[str, str | None, str | None, str | None, Path, str]] = []
            for op, q, e, oe in cases:
                plan = synthesize_policies(op=op, sm="sm_89", quant=q, epilogue=e, out_epilogue=oe)
                cand = plan["candidates"][0]
                src = render_kernel_source(plan=plan, cand=cand, kernel_name=plan["kernel_name"], standalone=True)
                self.assertNotIn("__CUDA_ARCH__", src, f"Standalone {op}/{q or e} leaked __CUDA_ARCH__")
                self.assertTrue(src.isascii(), f"Standalone {op}/{q or e} contains non-ASCII")
                self.assertIn('extern "C" __global__', src)
                out_f = Path(td) / f"{plan['kernel_name']}.cu"
                out_f.write_text(src, encoding="utf-8")
                rendered.append((op, q, e, oe, out_f, src))
            prefetch_cuda_asts([src for *_m, src in rendered])
            def _check_one(item: tuple[str, str | None, str | None, str | None, Path, str]) -> tuple[str, str | None, str | None, str | None, dict[str, object]]:
                op, q, e, oe, out_f, _src = item
                return (
                    op, q, e, oe,
                    run_hygiene(
                        [out_f],
                        audit_fn=audit_binary_and_sources,
                        check_duplicates=True,
                        check_dead_helpers=True,
                        check_naming=True,
                    ),
                )
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, max(1, len(rendered)))) as pool:
                for op, q, e, oe, hyg in pool.map(_check_one, rendered):
                    self.assertTrue(hyg["passed"], f"Hygiene failed on {op}/{q or e}/{oe}: {hyg['violations']}")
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
            def __enter__(self) -> Self:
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

    def test_11_swapab_policy_and_trellis_dp_fail_closed_contracts(self) -> None:
        """SwapAB quant/epilogue guards, 48 KiB static SMEM ceiling, and trellis_dp parameter validation."""
        # SwapAB-only quants MUST fail closed on sm_75 (no cp.async / m16n8k32)
        for q in IMMA_SWAPAB_ONLY_QUANTS:
            with self.assertRaises(ValueError):
                synthesize_policies(op="imma", sm="sm_75", quant=q)

        # fwht128_out on classic-only quant or sm_75 MUST fail closed
        with self.assertRaises(ValueError):
            synthesize_policies(op="imma", sm="sm_89", quant="q4_0", out_epilogue="fwht128_out")
        with self.assertRaises(ValueError):
            synthesize_policies(op="imma", sm="sm_75", quant="int8", out_epilogue="fwht128_out")

        # imma/int8 selects swapab on large GEMM (M>=512, N>=512) and classic when dims omitted
        p_large = synthesize_policies(op="imma", sm="sm_89", quant="int8", m_dim=2048, n_dim=4096, k_dim=4096)
        self.assertEqual(p_large["candidates"][0]["engine"], "swapab")
        p_default = synthesize_policies(op="imma", sm="sm_89", quant="int8")
        self.assertEqual(p_default["candidates"][0]["engine"], "classic")

        # Every SwapAB candidate MUST fit default 48 KiB static SMEM ceiling
        for q in ("int8", *IMMA_SWAPAB_ONLY_QUANTS):
            for oe in ("plain", "fwht128_out"):
                plan = synthesize_policies(op="imma", sm="sm_89", quant=q, out_epilogue=oe, m_dim=2048, n_dim=4096, k_dim=4096)
                self.assertTrue(plan["candidates"], f"No candidates for {q}/{oe}")
                for c in plan["candidates"]:
                    self.assertLessEqual(c["static_smem_bytes"], 49152, f"Static SMEM > 48 KiB on {q}/{oe}: {c}")
                    self.assertEqual(c["engine"], "swapab")

        # trellis_dp fail-closed validation
        with self.assertRaises(ValueError):
            synthesize_policies(op="trellis_dp", sm="sm_89", epilogue="vabsdiff4_int", states=128)
        with self.assertRaises(ValueError):
            synthesize_policies(op="trellis_dp", sm="sm_89", epilogue="vabsdiff4_int", steps=2)
        with self.assertRaises(ValueError):
            synthesize_policies(op="trellis_dp", sm="sm_89", epilogue="bad_mode")

    def test_12_shared_header_multi_kernel_zero_clones_and_idempotent(self) -> None:
        """Multi-kernel `--shared-header` merges ONLY used helpers, is byte-idempotent, and passes `hygiene --strict` with 0 clones & 0 dead helpers."""
        with tempfile.TemporaryDirectory(prefix="gd_cg_sh_") as td:
            td_p = Path(td)
            hdr = td_p / "cg_common.cuh"
            specs = [
                ("imma", "int8_g64", None, "plain"),
                ("imma", "lut16", None, "fwht128_out"),
                ("imma", "sym64_16b", None, "plain"),
                ("imma", "trellis_4b", None, "plain"),
                ("gemv", "vq2d_dup4", None, None),
                ("gemv", "mxfp4_s3", None, None),
            ]
            for op, q, _e, oe in specs:
                cmd = ["codegen", "--op", op, "--sm", "sm_89", "--quant", q, "--shared-header", str(hdr), "--no-verify", "-o", str(td_p / f"k_{op}_{q}.cu")]
                if oe and oe != "plain":
                    cmd.extend(["--out-epilogue", oe])
                _run_diag(*cmd)

            hdr_once = hdr.read_text(encoding="utf-8")
            # Re-emitting an existing kernel MUST be byte-identical (idempotent merge)
            _run_diag("codegen", "--op", "imma", "--sm", "sm_89", "--quant", "lut16", "--out-epilogue", "fwht128_out", "--shared-header", str(hdr), "--no-verify", "-o", str(td_p / "k_imma_lut16.cu"))
            self.assertEqual(hdr.read_text(encoding="utf-8"), hdr_once)

            # Unused families MUST NOT be pulled into the shared header
            self.assertNotIn("attn_decode_impl", hdr_once)
            self.assertNotIn("moe_route_topk", hdr_once)
            self.assertNotIn("trellis_dp_", hdr_once)
            # Thin wrapper uses 1-line Policy alias & includes shared header
            k_txt = (td_p / "k_imma_lut16.cu").read_text(encoding="utf-8")
            self.assertIn('#include "cg_common.cuh"', k_txt)
            self.assertIn("using Policy_", k_txt)
            self.assertNotIn("__CUDA_ARCH__", k_txt)

            # Full project directory hygiene MUST pass with 0 clones and 0 dead helpers
            hyg = run_hygiene(
                [td_p],
                audit_fn=audit_binary_and_sources,
                check_duplicates=True,
                check_dead_helpers=True,
                check_naming=True,
            )
            self.assertTrue(hyg["passed"], f"Multi-kernel shared-header hygiene failed: {hyg['violations']}")
            self.assertEqual(hyg["duplicates"]["clones"], 0, hyg["duplicates"])
            self.assertEqual(hyg["dead_helpers_report"]["dead_count"], 0, hyg["dead_helpers"])
            self.assertEqual(hyg["naming_recommendations"]["count"], 0)

    def test_13_emit_bench_clean_strings_and_hygiene_cuda_inline_clone_hint(self) -> None:
        """`--emit-bench` emits valid single-line C++ string literals with `--plant-fault`, and `hygiene` warns against out-of-line `.cu` helper extraction."""
        for op, q, e, oe in (
            ("imma", "lut16", None, "fwht128_out"),
            ("gemv", "vq2d_dup4", None, None),
            ("trellis_dp", None, "vabsdiff4_int", None),
        ):
            plan = synthesize_policies(op=op, sm="sm_89", quant=q, epilogue=e, out_epilogue=oe, m_dim=256, n_dim=256, k_dim=256)
            cand = plan["candidates"][0]
            bsrc = render_bench_harness(
                plan=plan, cand=cand, kernel_name=plan["kernel_name"],
                kernel_include_name="k.cu", bench_filename="bench.cu",
            )
            self.assertTrue(bsrc.isascii())
            self.assertIn("--plant-fault", bsrc)
            self.assertIn("\\n\"", bsrc, f"Bench for {op}/{q or e} missing escaped newline in printf")
            # Catch unescaped literal newlines inside printf string literals
            self.assertNotRegex(bsrc, r'printf\([^;]*\n[^"]*"')

        # Verify hygiene clone fix hint on CUDA files warns about CALL.REL.NOINC and points to header-only __forceinline__ + --shared-header
        dup_block = "\n".join(
            f"    acc += (in[idx + {i}] ^ 0x5Au) * {i + 3} + (in[idx + {i + 1}] & 0xFFu);"
            for i in range(10)
        )
        cu_dup = (
            "#include <cstdint>\n"
            f"__global__ void k_a(const int* __restrict__ in, int* __restrict__ out, int n) {{\n    int idx = blockIdx.x * blockDim.x + threadIdx.x; int acc = 0;\n    if (idx + 12 < n) {{\n{dup_block}\n        out[idx] = acc;\n    }}\n}}\n"
            f"__global__ void k_b(const int* __restrict__ in, int* __restrict__ out, int n) {{\n    int idx = blockIdx.x * blockDim.x + threadIdx.x; int acc = 0;\n    if (idx + 12 < n) {{\n{dup_block}\n        out[idx] = acc;\n    }}\n}}\n"
        )
        with tempfile.TemporaryDirectory(prefix="gd_hyg_hint_") as td:
            p = Path(td) / "dup_test.cu"
            p.write_text(cu_dup, encoding="utf-8")
            hyg = run_hygiene([p], audit_fn=audit_binary_and_sources, check_duplicates=True, check_dead_helpers=False)
            clone_viols = [v for v in hyg["violations"] if v["rule"] == "CODE_DUPLICATION"]
            self.assertTrue(clone_viols, hyg["violations"])
            snip = clone_viols[0]["snippet"]
            self.assertIn("__forceinline__", snip)
            self.assertIn("CALL.REL.NOINC", snip)
            self.assertIn("--shared-header", snip)

    def test_15_catalog_kv_ladder_and_fail_closed_guards(self) -> None:
        """v4 `--catalog`, full KV bit-width/paged_4k/BMMA warnings, and fail-closed validation contracts."""
        cat = build_codegen_catalog()
        self.assertEqual(cat["kind"], "codegen_catalog")
        self.assertIn("attn_decode", cat["ops"])
        from gpu_diag_lib.codegen_policy import ATTN_KV_SPECS, ATTN_MLA_SWA_MODES

        self.assertEqual(len(cat["ops"]["attn_decode"]["kv_codecs"]), len(ATTN_KV_SPECS))
        for m in ATTN_MLA_SWA_MODES:
            self.assertIn(m, cat["ops"]["attn_decode"]["modes"])
        cli_cat = _run_diag("codegen", "--catalog", "--op", "attn_decode", "--json")
        parsed = json.loads(cli_cat.stdout)
        self.assertEqual(list(parsed["ops"].keys()), ["attn_decode"])

        # Missing --op/--sm without --catalog MUST fail closed
        miss = _run_diag("codegen", check=False)
        self.assertNotEqual(miss.returncode, 0)

        # paged_4k geometry is always exact multiple of 4096 B
        g_k5v4 = compute_paged_4k_geometry("k5v4_kv", 256, "ue8m7", 32)
        self.assertEqual(g_k5v4["page_bytes"] % 4096, 0)
        self.assertGreater(g_k5v4["page_bytes"], 0)

        # <4-bit V codecs MUST emit KB accuracy warning
        for q in ("k4v3_kv", "k4v2_kv", "k3v3_kv"):
            pl = synthesize_policies(op="attn_decode", sm="sm_89", quant=q)
            self.assertTrue(any("KB ACCURACY WARN" in w for w in pl["warnings"]), f"Missing warning on {q}: {pl['warnings']}")

        # bmma_1b_screen on sm_90a/sm_120a MUST fall back to SWAR __popc and warn (BAN-08)
        for sm in ("sm_90a", "sm_120a"):
            pl = synthesize_policies(op="attn_decode", sm=sm, quant="bmma_1b_screen", head_dim=256)
            self.assertFalse(pl["candidates"][0]["bmma_hw"])
            self.assertTrue(any("BAN-08" in w for w in pl["warnings"]), pl["warnings"])

        # bmma_1b_screen on sm_89 @ D=256 selects hardware BMMA.168256.XOR.POPC
        pl89 = synthesize_policies(op="attn_decode", sm="sm_89", quant="bmma_1b_screen", head_dim=256)
        self.assertTrue(pl89["candidates"][0]["bmma_hw"])

        # Fail-closed guards on invalid v4 options
        with self.assertRaises(ValueError):
            synthesize_policies(op="attn_decode", sm="sm_89", quant="k5v4_kv", io_dtype="i16_ue8m7")
        with self.assertRaises(ValueError):
            synthesize_policies(op="attn_decode", sm="sm_89", quant="k5v4_kv", kv_pack="paged_4k", page_tokens=24)
        with self.assertRaises(ValueError):
            synthesize_policies(op="norm_quant", sm="sm_89", epilogue="silu_quant", io_dtype="i16_ue8m7")
        with self.assertRaises(ValueError):
            synthesize_policies(op="imma", sm="sm_75", quant="int8", io_dtype="i16_ue8m7")

    def test_16_pure_int_io_and_kv_standalone_hygiene_clean(self) -> None:
        """All v4 KV codecs, Pure-INT i16/i8_ue8m7 residuals, plain+i16, and --anti-licm pass hygiene with 0 dead helpers & 0 clones."""
        cases = [
            {"op": "attn_decode", "sm": "sm_89", "quant": "k5v5_kv", "scale_fmt": "ue8m7"},
            {"op": "attn_decode", "sm": "sm_89", "quant": "k5v4_kv", "kv_pack": "paged_4k", "page_tokens": 32, "scale_fmt": "ue8m7", "fast_exp": "cody_waite", "io_dtype": "i8_ue8m7", "head_dim": 256},
            {"op": "attn_decode", "sm": "sm_89", "quant": "k5v5_peel_hi4", "scale_fmt": "ue8m7", "fast_exp": "cody_waite"},
            {"op": "attn_decode", "sm": "sm_89", "quant": "k4v3_kv", "scale_fmt": "ue8m7"},
            {"op": "attn_decode", "sm": "sm_89", "quant": "k4v2_kv", "scale_fmt": "e8m0"},
            {"op": "attn_decode", "sm": "sm_89", "quant": "k3v3_kv", "scale_fmt": "ue8m7"},
            {"op": "attn_decode", "sm": "sm_89", "quant": "bmma_1b_screen", "head_dim": 256},
            {"op": "attn_decode", "sm": "sm_89", "quant": "bmma_1b_screen", "head_dim": 128},
            {"op": "imma", "sm": "sm_89", "quant": "int8", "out_epilogue": "plain", "io_dtype": "i16_ue8m7"},
            {"op": "imma", "sm": "sm_89", "quant": "lut16", "out_epilogue": "fwht128_out", "io_dtype": "i16_ue8m7", "anti_licm": True},
            {"op": "imma", "sm": "sm_89", "quant": "int8_g64", "out_epilogue": "fwht128_out", "io_dtype": "i8_ue8m7"},
            {"op": "norm_quant", "sm": "sm_89", "epilogue": "fwht128_quant", "io_dtype": "i16_ue8m7"},
            {"op": "norm_quant", "sm": "sm_89", "epilogue": "fwht128_quant", "io_dtype": "i8_ue8m7"},
        ]
        with tempfile.TemporaryDirectory(prefix="gd_cg_v4_hyg_") as td:
            rendered: list[tuple[dict[str, object], Path, str]] = []
            for idx, kw in enumerate(cases):
                plan = synthesize_policies(**kw)
                cand = plan["candidates"][0]
                src = render_kernel_source(plan=plan, cand=cand, kernel_name=plan["kernel_name"], standalone=True)
                self.assertTrue(src.isascii())
                self.assertNotIn("__CUDA_ARCH__", src)
                # Pure-INT i8_ue8m7 attn_decode & i16/i8_ue8m7 imma MUST NOT emit mutable float* output buffers
                if kw.get("io_dtype") in ("i16_ue8m7", "i8_ue8m7") and kw["op"] in ("attn_decode", "imma"):
                    self.assertNotIn("float* __restrict__ d_out", src)
                    self.assertNotIn("float* __restrict__ d_c", src)
                out_f = Path(td) / f"k_{idx}_{plan['kernel_name']}.cu"
                out_f.write_text(src, encoding="utf-8")
                rendered.append((kw, out_f, src))
            prefetch_cuda_asts([src for _kw, _f, src in rendered])
            for kw, out_f, _src in rendered:
                hyg = run_hygiene(
                    [out_f],
                    audit_fn=audit_binary_and_sources,
                    check_duplicates=True,
                    check_dead_helpers=True,
                    check_naming=True,
                )
                self.assertTrue(hyg["passed"], f"Hygiene failed on {kw}: {hyg['violations']}")
                self.assertEqual(hyg["dead_helpers_report"]["dead_count"], 0, f"Dead helpers in {kw}: {hyg['dead_helpers']}")
                self.assertEqual(hyg["duplicates"]["clones"], 0, f"Clones in {kw}: {hyg['duplicates']}")

    def test_18_imma_s4_fail_closed_ban08_and_standalone_hygiene(self) -> None:
        """`imma_s4` MUST fail closed on sm_90a+/sm_75 (BAN-08), invalid K/epilogue, and emit 0-clone 0-dead standalone `.cu`."""
        # Catalog exposes imma_s4 with all 5 codecs
        cat = build_codegen_catalog("imma_s4")
        self.assertIn("imma_s4", cat["ops"])
        self.assertEqual(
            [c["quant"] for c in cat["ops"]["imma_s4"]["s4_codecs"]],
            ["w4a4", "w2a4", "w158a4", "w158a8_dual", "w4a4_keeper"],
        )

        # Fail-closed BAN-08 arch guards: removed on sm_90a / sm_100a / sm_120a; unsupported on sm_61
        for bad_sm in ("sm_61", "sm_90a", "sm_100a", "sm_120a"):
            with self.assertRaises(ValueError, msg=f"imma_s4 should fail closed on {bad_sm}"):
                synthesize_policies(op="imma_s4", sm=bad_sm, quant="w4a4")
        # Turing sm_75 allows ONLY w4a4 plain fp32 (IMMA.8832.S4); reject other modes
        for bad_kw in (
            {"quant": "w2a4"},
            {"quant": "w158a4"},
            {"quant": "w4a4", "out_epilogue": "silu_i8out"},
            {"quant": "w4a4", "io_dtype": "i8_ue8m7"},
            {"quant": "w4a4", "split_k": "auto", "m_dim": 16, "n_dim": 64, "k_dim": 64},
        ):
            with self.assertRaises(ValueError, msg=f"imma_s4 sm_75 should fail closed on {bad_kw}"):
                synthesize_policies(op="imma_s4", sm="sm_75", **bad_kw)
        # Fail-closed keeper K < 256 & silu_i8out with non-fp32 io_dtype
        with self.assertRaises(ValueError):
            synthesize_policies(op="imma_s4", sm="sm_89", quant="w4a4_keeper", k_dim=128)
        with self.assertRaises(ValueError):
            synthesize_policies(op="imma_s4", sm="sm_89", quant="w158a4", out_epilogue="silu_i8out", io_dtype="i16_ue8m7")

        # All 5 imma_s4 modes + silu_i8out + i16/i8_ue8m7 + fwht128_quant_s4 render hygiene-clean (0 dead, 0 clones)
        cases: list[dict[str, object]] = [
            {"op": "imma_s4", "sm": "sm_89", "quant": "w4a4"},
            {"op": "imma_s4", "sm": "sm_89", "quant": "w4a4", "out_epilogue": "fwht128_out", "io_dtype": "i16_ue8m7", "anti_licm": True},
            {"op": "imma_s4", "sm": "sm_89", "quant": "w4a4", "out_epilogue": "fwht128_out", "io_dtype": "i8_ue8m7"},
            {"op": "imma_s4", "sm": "sm_89", "quant": "w2a4"},
            {"op": "imma_s4", "sm": "sm_89", "quant": "w158a4"},
            {"op": "imma_s4", "sm": "sm_89", "quant": "w158a4", "out_epilogue": "silu_i8out"},
            {"op": "imma_s4", "sm": "sm_89", "quant": "w158a8_dual"},
            {"op": "imma_s4", "sm": "sm_89", "quant": "w4a4_keeper"},
            {"op": "imma_s4", "sm": "sm_89", "quant": "w4a4_keeper", "out_epilogue": "fwht128_out", "io_dtype": "i16_ue8m7"},
            {"op": "norm_quant", "sm": "sm_89", "epilogue": "fwht128_quant_s4", "io_dtype": "i16_ue8m7"},
            {"op": "norm_quant", "sm": "sm_89", "epilogue": "fwht128_quant_s4", "io_dtype": "i8_ue8m7"},
        ]
        with tempfile.TemporaryDirectory(prefix="gd_cg_s4_hyg_") as td:
            rendered: list[tuple[dict[str, object], Path, str]] = []
            for idx, kw in enumerate(cases):
                plan = synthesize_policies(**kw)
                cand = plan["candidates"][0]
                src = render_kernel_source(plan=plan, cand=cand, kernel_name=plan["kernel_name"], standalone=True)
                self.assertTrue(src.isascii())
                self.assertNotIn("__CUDA_ARCH__", src)
                if (
                    kw["op"] == "imma_s4"
                    and (kw.get("out_epilogue") == "silu_i8out" or kw.get("io_dtype") in ("i16_ue8m7", "i8_ue8m7"))
                ):
                    self.assertNotIn("float* __restrict__ d_c", src)
                out_f = Path(td) / f"s4_{idx}_{plan['kernel_name']}.cu"
                out_f.write_text(src, encoding="utf-8")
                rendered.append((kw, out_f, src))
            prefetch_cuda_asts([src for _kw, _f, src in rendered])
            for kw, out_f, _src in rendered:
                hyg = run_hygiene(
                    [out_f],
                    audit_fn=audit_binary_and_sources,
                    check_duplicates=True,
                    check_dead_helpers=True,
                    check_naming=True,
                )
                self.assertTrue(hyg["passed"], f"Hygiene failed on {kw}: {hyg['violations']}")
                self.assertEqual(hyg["dead_helpers_report"]["dead_count"], 0, f"Dead helpers in {kw}: {hyg['dead_helpers']}")
                self.assertEqual(hyg["duplicates"]["clones"], 0, f"Clones in {kw}: {hyg['duplicates']}")

    def test_20_cuda_caps_headers_and_live_probe(self) -> None:
        """`cuda_caps` parses NVIDIA `.h` headers (no stale SMEM/barrier tables) and probes live `libcuda.so.1`."""
        if find_cuda_include_dir() is None:
            self.skipTest("CUDA toolkit headers not installed")
        caps_120 = get_sm_hw_caps_from_headers("sm_120a")
        assert caps_120 is not None
        self.assertEqual(caps_120[3], 102400)
        self.assertEqual(caps_120[1], 48)
        caps_103 = get_sm_hw_caps_from_headers("sm_103a")
        assert caps_103 is not None
        self.assertEqual(caps_103[6], 32)
        caps_89 = get_sm_hw_caps_from_headers("sm_89")
        assert caps_89 is not None
        self.assertEqual(caps_89[3], 102400)
        self.assertEqual(caps_89[4], 1024)

        feats_61 = get_sm_feature_flags("sm_61")
        feats_89 = get_sm_feature_flags("sm_89")
        self.assertTrue(feats_61["has_dp4a"])
        self.assertFalse(feats_61["has_cp_async"])
        self.assertTrue(feats_89["has_cp_async"])
        self.assertTrue(feats_89["has_fp8_header"])

        live = probe_live_cuda_device(0)
        if _LIVE_SM is not None and live is not None:
            self.assertGreater(int(live["sm_count"]), 0)
            self.assertGreater(float(live["l2_mb"]), 0.0)
            self.assertEqual(f"sm_{live['sm_num']}", _LIVE_SM.rstrip("af"))
