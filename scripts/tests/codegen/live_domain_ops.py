"""Live silicon verification tests (Phase 2 modern/GGUF and Phase 3 EXL3/FITQ2)."""
from __future__ import annotations

import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from gpu_diag_lib.codegen_policy import (
    GGUF_QUANTS,
    MODERN_GEMV_QUANTS,
    MODERN_IMMA_QUANTS,
    REPACK_MODES,
)
from gpu_diag_lib.codegen_tool import TEMPLATES_DIR, run_codegen
from gpu_diag_lib.common import find_nvidia_bin_optional
from gpu_diag_lib.ptxas_tool import nvcc_arch_flags

from ..fixtures import load_fixture
from .common import _LIVE_SM, _run_diag


class CodegenLiveDomainOpsMixin:
    def test_26_live_repack_nvfp4_gguf_and_primitives(self) -> None:
        """Live sm_89 verification: 5 repack, 9 modern NVFP4/MXFP8/FP8, 19 GGUF gemv+imma, and exhaustive primitive checks."""
        assert _LIVE_SM is not None
        sm_num = int(_LIVE_SM.replace("sm_", "").rstrip("af"))
        if sm_num < 89:
            self.skipTest("Phase 2 live QMMA FP8/NVFP4 suite requires sm_89+")
        nvcc = find_nvidia_bin_optional("nvcc")
        cuobjdump = find_nvidia_bin_optional("cuobjdump")
        assert nvcc and cuobjdump

        with tempfile.TemporaryDirectory(prefix="gd_cg_p2_live_") as td:
            td_p = Path(td)
            # 1) Exhaustive primitive silicon verification (all byte/code/nibble/trit domains)
            prim_cu = td_p / "prim_check.cu"
            prim_exe = td_p / "prim_check"
            from gpu_diag_lib.codegen_tool import _PRIM_BLOCK_RE, _load_tagged_blocks
            p_blocks = _load_tagged_blocks(TEMPLATES_DIR / "arch_primitives.cuh", _PRIM_BLOCK_RE)
            p_tags = ("e4m3fn_decode", "e5m2_decode", "e2m1_ue4m3_imad_sm89", "trit5_base3_step", "spread1_pm1", "iq4_nl_lut16")
            prim_src = "namespace gpu_triage_cg {\n" + "\n\n".join(p_blocks[t] for t in p_tags) + "\n}\n"
            prim_cu.write_text(
                "#include <cuda_runtime.h>\n#include <cmath>\n#include <cstdint>\n#include <cstdio>\n"
                + prim_src
                + load_fixture("codegen/live_domain_ops/test_26_live_repack_nvfp4_gguf.cu"),
                encoding="utf-8",
            )
            cr = subprocess.run([nvcc, "-O3", "-std=c++20", *nvcc_arch_flags(_LIVE_SM), "-I", str(TEMPLATES_DIR), str(prim_cu), "-o", str(prim_exe)], text=True, capture_output=True, check=False)
            self.assertEqual(cr.returncode, 0, cr.stderr)
            pr = subprocess.run([str(prim_exe)], text=True, capture_output=True, check=False)
            self.assertEqual(pr.returncode, 0, pr.stdout + pr.stderr)
            self.assertIn("PRIM_ERRS=0", pr.stdout)

            # 2 + 3) Build & verify ALL Phase 2 specs (full_san + remaining GGUF) in parallel on CPU, then run GPU0 serially.
            full_san_specs = [
                *[("repack", m) for m in REPACK_MODES],
                *[("gemv", q) for q in MODERN_GEMV_QUANTS],
                *[("imma", q) for q in MODERN_IMMA_QUANTS],
                ("gemv", "q4_k"), ("gemv", "q6_k"), ("gemv", "iq4_nl"), ("gemv", "iq3_s"), ("gemv", "trit5"), ("gemv", "q1_0_g128"),
                ("imma", "q4_k"), ("imma", "iq4_nl"), ("imma", "trit5"), ("imma", "q1_0_g128"),
            ]
            full_san_set = set(full_san_specs)
            rem_specs = [(op, q) for op in ("gemv", "imma") for q in GGUF_QUANTS if (op, q) not in full_san_set]
            all_p2_jobs = [(op, q, True, f"{op}_{q}") for op, q in full_san_specs] + [
                (op, q, False, f"rem_{op}_{q}") for op, q in rem_specs
            ]

            def _prep_p2(job: tuple[str, str, bool, str]):
                op, q, do_san, stem = job
                kcu = td_p / f"{stem}.cu"
                bcu = td_p / f"bench_{stem}.cu"
                exe = td_p / f"bench_{stem}"
                rep = run_codegen(op=op, sm=_LIVE_SM, quant=q, out_path=kcu, emit_bench_path=bcu, standalone=True, verify=True)
                cr = sr = None
                if rep["passed"]:
                    cr = subprocess.run([nvcc, "-O3", "-std=c++20", *nvcc_arch_flags(_LIVE_SM), "-I", str(td_p), str(bcu), "-o", str(exe)], text=True, capture_output=True, check=False)
                    if cr.returncode == 0 and do_san and op == "imma" and q in ("nvfp4_qmma", "mxfp8", "fp8_e4m3_b128", "fp8_e5m2_b128", "nvfp4_k16"):
                        sr = subprocess.run([cuobjdump, "-sass", str(exe)], text=True, capture_output=True, check=False)
                return op, q, do_san, exe, rep, cr, sr

            with ThreadPoolExecutor(max_workers=6) as pool:
                built_p2 = list(pool.map(_prep_p2, all_p2_jobs))

            for op, q, do_san, exe, rep, cr, sr in built_p2:
                self.assertTrue(rep["passed"], f"Phase 2 verify failed on {op}/{q}: {rep['attempts']}")
                assert cr is not None
                self.assertEqual(cr.returncode, 0, f"nvcc failed on {op}/{q}:\n{cr.stderr}")
                if do_san and op == "imma" and q in ("nvfp4_qmma", "mxfp8", "fp8_e4m3_b128", "fp8_e5m2_b128"):
                    assert sr is not None
                    self.assertIn("QMMA.16832", sr.stdout, f"QMMA.16832 missing in {op}/{q}")
                elif do_san and op == "imma" and q == "nvfp4_k16":
                    assert sr is not None
                    self.assertIn("IMMA.16816", sr.stdout, f"IMMA.16816 missing in {op}/{q}")
                rr = subprocess.run([str(exe)], text=True, capture_output=True, check=False)
                self.assertEqual(rr.returncode, 0, f"bench failed on {op}/{q}:\n{rr.stdout}\n{rr.stderr}")
                self.assertIn("PARITY: PASS", rr.stdout)
                pf = subprocess.run([str(exe), "--plant-fault"], text=True, capture_output=True, check=False)
                self.assertEqual(pf.returncode, 2, f"--plant-fault rc={pf.returncode} on {op}/{q}")
                if do_san:
                    san = _run_diag("sanitize", "--", str(exe))
                    self.assertIn("Compute-Sanitizer (4-tool): PASS", san.stdout, f"sanitize failed on {op}/{q}")

    def test_28_live_exl3_fitq2_vdict_and_tile_page4k(self) -> None:
        """Live silicon verify, FP64 parity, --plant-fault, and 4x sanitize on Phase 3 EXL3/FITQ2/vdict/tile_page4k."""
        assert _LIVE_SM is not None
        nvcc = find_nvidia_bin_optional("nvcc")
        self.assertIsNotNone(nvcc)
        assert nvcc is not None
        with tempfile.TemporaryDirectory(prefix="gd_cg_p3_") as td:
            td_p = Path(td)
            # Exhaustive 65,536-state EXL3 byte-sum primitive check
            prim_cu = td_p / "exl3_prim_check.cu"
            prim_exe = td_p / "exl3_prim_check"
            prim_src = (
                '#include <cstdint>\n#include <cstdio>\n#include <cuda_runtime.h>\n#include <cuda_fp16.h>\n'
                'namespace gpu_triage_cg {\n'
            )
            from gpu_diag_lib.codegen_tool import _PRIM_BLOCK_RE, _load_tagged_blocks

            prims = _load_tagged_blocks(TEMPLATES_DIR / "arch_primitives.cuh", _PRIM_BLOCK_RE)
            for tag in ("exl3_hash", "exl3_bytesum_sum"):
                prim_src += prims[tag] + "\n"
            prim_src += (
                load_fixture("codegen/live_domain_ops/test_28_live_exl3_fitq2_vdict.cu")
            )
            prim_cu.write_text(prim_src, encoding="utf-8")
            cr = subprocess.run([nvcc, "-O2", "-std=c++17", *nvcc_arch_flags(_LIVE_SM), str(prim_cu), "-o", str(prim_exe)], text=True, capture_output=True, check=False)
            self.assertEqual(cr.returncode, 0, cr.stderr)
            pr = subprocess.run([str(prim_exe)], text=True, capture_output=True, check=False)
            self.assertEqual(pr.returncode, 0, pr.stdout + pr.stderr)
            self.assertIn("EXL3_PRIM_ERRS=0", pr.stdout)

            # Representative full verify + parity + plant-fault + 4x sanitize across all Phase 3 families
            reps = [
                ("repack", "tile_page4k"),
                ("gemv", "exl3_bytesum_4b"),
                ("imma", "exl3_bytesum_4b"),
                ("gemv", "fq0p5"),
                ("imma", "fq3p5"),
                ("imma", "fq5"),
                ("imma", "fq6"),
                ("gemv", "fitq_t2"),
                ("imma", "dict4d_sym64_16b"),
                ("gemv", "rdict4d"),
                ("imma", "mxfp4_prmt"),
                ("imma", "plain8_g512"),
            ]
            def _prep_p3(item: tuple[str, str]):
                op, q = item
                kcu = td_p / f"p3_{op}_{q}.cu"
                bcu = td_p / f"bench_p3_{op}_{q}.cu"
                exe = td_p / f"bench_p3_{op}_{q}"
                rep = run_codegen(op=op, sm=_LIVE_SM, quant=q, out_path=kcu, emit_bench_path=bcu, standalone=True, verify=True)
                cr = None
                if rep["passed"]:
                    cr = subprocess.run([nvcc, "-O2", "-std=c++17", *nvcc_arch_flags(_LIVE_SM), str(bcu), "-o", str(exe)], text=True, capture_output=True, check=False)
                return op, q, exe, rep, cr

            with ThreadPoolExecutor(max_workers=6) as pool:
                built_p3 = list(pool.map(_prep_p3, reps))

            for op, q, exe, rep, cr in built_p3:
                self.assertTrue(rep["passed"], f"Phase 3 verify failed on {op}/{q}: {rep['attempts']}")
                assert cr is not None
                self.assertEqual(cr.returncode, 0, f"nvcc failed on {op}/{q}:\n{cr.stderr}")
                rr = subprocess.run([str(exe)], text=True, capture_output=True, check=False)
                self.assertEqual(rr.returncode, 0, f"bench failed on {op}/{q}:\n{rr.stdout}\n{rr.stderr}")
                self.assertIn("PARITY: PASS", rr.stdout)
                pf = subprocess.run([str(exe), "--plant-fault"], text=True, capture_output=True, check=False)
                self.assertEqual(pf.returncode, 2, f"--plant-fault rc={pf.returncode} on {op}/{q}")
                san = _run_diag("sanitize", "--", str(exe))
                self.assertIn("Compute-Sanitizer (4-tool): PASS", san.stdout, f"sanitize failed on {op}/{q}")

    def test_nan_scale_propagation_live(self) -> None:
        """Live sm_89 check: +NaN and -NaN inputs propagate into float quantization scale instead of being swallowed."""
        assert _LIVE_SM is not None
        nvcc = find_nvidia_bin_optional("nvcc")
        assert nvcc is not None
        with tempfile.TemporaryDirectory(prefix="gd_cg_nan_") as td:
            td_p = Path(td)
            oz_cu = td_p / "ozaki2_soa.cu"
            drv_cu = td_p / "nan_drv.cu"
            exe = td_p / "nan_drv"
            rep = run_codegen(op="repack", sm=_LIVE_SM, quant="ozaki2_soa", out_path=oz_cu, standalone=True, verify=True)
            self.assertTrue(rep["passed"], f"repack/ozaki2_soa verify failed: {rep['attempts']}")
            kname = str(rep["kernel_name"])
            drv_src = load_fixture("codegen/live_domain_ops/nan_scale_propagation_driver.cu")
            drv_src = drv_src.replace("k_r2b_repack_ozaki2_soa", kname)
            drv_cu.write_text(drv_src, encoding="utf-8")
            cr = subprocess.run(
                [nvcc, "-O3", "-std=c++20", *nvcc_arch_flags(_LIVE_SM), "-I", str(td_p), str(drv_cu), "-o", str(exe)],
                text=True, capture_output=True, check=False,
            )
            self.assertEqual(cr.returncode, 0, cr.stderr)
            rr = subprocess.run([str(exe)], text=True, capture_output=True, check=False)
            self.assertEqual(rr.returncode, 0, rr.stdout + rr.stderr)
            self.assertIn("NAN_PROPAGATION: PASS", rr.stdout)
            san = _run_diag("sanitize", "--", str(exe))
            self.assertIn("Compute-Sanitizer (4-tool): PASS", san.stdout)

