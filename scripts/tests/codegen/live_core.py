"""Live silicon verification tests (core, v3/v4, imma_s4, Phase 1)."""
from __future__ import annotations

import re
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from gpu_diag_lib.codegen_tool import TEMPLATES_DIR, run_codegen
from gpu_diag_lib.common import find_nvidia_bin_optional
from gpu_diag_lib.ptxas_tool import nvcc_arch_flags

from ..fixtures import load_fixture
from .common import _LIVE_SM, _run_diag


class CodegenLiveCoreMixin:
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
        sm_num = int(_LIVE_SM.replace("sm_", "").rstrip("af"))
        with tempfile.TemporaryDirectory(prefix="gd_cg_live_") as td:
            td_p = Path(td)

            def _prep_08(item: tuple[int, tuple[str, str | None, str | None, list[str], list[str]]]):
                idx, (op, q, e, must_have, must_forbid) = item
                out_cu = td_p / f"{idx}_{op}.cu"
                rep = run_codegen(
                    op=op, sm=_LIVE_SM, quant=q, epilogue=e, out_path=out_cu, standalone=True, verify=True
                )
                sass: str | None = None
                cr = sr = None
                if rep["passed"] and sm_num >= 80:
                    cubin = td_p / f"{idx}_{op}.cubin"
                    cr = subprocess.run(
                        [nvcc, "-cubin", "-O3", "-std=c++20", *nvcc_arch_flags(_LIVE_SM), str(out_cu), "-o", str(cubin)],
                        text=True, capture_output=True, check=False,
                    )
                    if cr.returncode == 0:
                        sr = subprocess.run([cuobjdump, "-sass", str(cubin)], text=True, capture_output=True, check=False)
                        if sr.returncode == 0:
                            sass = sr.stdout
                return op, q, e, must_have, must_forbid, out_cu, rep, cr, sr, sass

            with ThreadPoolExecutor(max_workers=min(len(specs), 6)) as pool:
                prepped = list(pool.map(_prep_08, enumerate(specs)))

            for op, q, e, must_have, must_forbid, out_cu, rep, cr, sr, sass in prepped:
                self.assertTrue(rep["passed"], f"Live verify failed for {op}/{q or e}: {rep['attempts']}")
                self.assertTrue(out_cu.is_file())
                sel_name = (rep.get("selected_policy") or {}).get("name")
                att = next(
                    (a for a in rep["attempts"] if a.get("passed") and a.get("candidate") == sel_name),
                    next((a for a in rep["attempts"] if a.get("passed")), rep["attempts"][-1]),
                )
                self.assertEqual(att["ptxas"]["stack_bytes"], 0)
                self.assertEqual(att["ptxas"]["spill_stores"], 0)
                self.assertEqual(att["ptxas"]["spill_loads"], 0)
                self.assertEqual(att["faial"]["drf"], "PASS")
                self.assertEqual(att["faial"]["bc_verdict"], "PASS")
                self.assertEqual(att["faial"]["bc_exact_nonzero"], 0)
                if q != "q4_0":
                    # q4_0 hits approx_only=1 on unmodeled loop var `ks` (bc_exact_nonzero=0, live ncu_q4_0 proved 0 LDS/LDSM BC).
                    self.assertEqual(att["faial"]["bc_max"], 0)
                self.assertEqual(att["faial"]["ua_verdict"], "PASS")
                self.assertTrue(att["audit"]["pure_int_gate_passed"])
                self.assertEqual(att["hygiene"]["dead_helpers"], 0)
                self.assertEqual(att["hygiene"]["clones"], 0)

                if sm_num >= 80:
                    assert cr is not None and sr is not None and sass is not None
                    self.assertEqual(cr.returncode, 0, cr.stderr)
                    self.assertEqual(sr.returncode, 0, sr.stderr)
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

    def test_14_live_codegen_verify_bench_parity_plant_fault_and_sanitize(self) -> None:
        """Live closed-loop verify + compiled `--emit-bench` CPU FP64 parity + `--plant-fault` exit 2 + 4/4 compute-sanitizer."""
        assert _LIVE_SM is not None
        if int(_LIVE_SM.replace("sm_", "").rstrip("af")) < 80:
            self.skipTest("SwapAB codegen requires sm_80+")
        nvcc = find_nvidia_bin_optional("nvcc")
        assert nvcc

        verify_specs = [
            ("imma", "lut16", None, "fwht128_out"),
            ("imma", "int8_g64", None, "plain"),
            ("imma", "trellis_4b", None, "plain"),
            ("gemv", "vq2d_dup4", None, None),
            ("norm_quant", None, "fwht128_quant", None),
            ("trellis_dp", None, "vabsdiff4_int", None),
        ]
        with tempfile.TemporaryDirectory(prefix="gd_cg_v3_live_") as td:
            td_p = Path(td)

            def _prep_14(spec: tuple[str, str | None, str | None, str | None]):
                op, q, e, oe = spec
                tag = f"{op}_{q or e}_{oe or 'std'}"
                out_cu = td_p / f"{tag}.cu"
                bench_cu = td_p / f"bench_{tag}.cu" if op in ("imma", "gemv", "trellis_dp") else None
                rep = run_codegen(
                    op=op, sm=_LIVE_SM, quant=q, epilogue=e, out_epilogue=oe,
                    out_path=out_cu, emit_bench_path=bench_cu, standalone=True, verify=True,
                )
                return op, q, e, oe, tag, rep

            with ThreadPoolExecutor(max_workers=min(len(verify_specs), 6)) as pool:
                v_results = list(pool.map(_prep_14, verify_specs))

            for _op, q, _e, oe, tag, rep in v_results:
                self.assertTrue(rep["passed"], f"Live verify failed on {tag}: {rep['attempts']}")
                sel_name = (rep.get("selected_policy") or {}).get("name")
                att = next(
                    (a for a in rep["attempts"] if a.get("passed") and a.get("candidate") == sel_name),
                    next((a for a in rep["attempts"] if a.get("passed")), rep["attempts"][-1]),
                )
                self.assertEqual(att["ptxas"]["stack_bytes"], 0, tag)
                self.assertEqual(att["ptxas"]["spill_stores"], 0, tag)
                self.assertEqual(att["faial"]["drf"], "PASS", tag)
                self.assertEqual(att["faial"]["bc_verdict"], "PASS", tag)
                self.assertEqual(att["faial"]["bc_exact_nonzero"], 0, tag)
                if q != "vq2d_dup4" and not (q == "lut16" and oe == "fwht128_out"):
                    # lut16+fwht128_out hits approx_only=1 on 2-iter loop var `ri` (bc_exact_nonzero=0, live ncu_lut16 TC=68.6%).
                    self.assertEqual(att["faial"]["bc_max"], 0, tag)
                self.assertEqual(att["hygiene"]["clones"], 0, tag)
                self.assertEqual(att["hygiene"]["dead_helpers"], 0, tag)

            # Compile benches in parallel, then run GPU parity + plant-fault + 4x sanitize serially on GPU0.
            bench_runs = [
                ("bench_imma_lut16_fwht128_out.cu", ["--M", "128", "--N", "256", "--K", "256", "--layers", "1", "--warmup", "0", "--iters", "1"]),
                ("bench_gemv_vq2d_dup4_std.cu", ["--N", "256", "--K", "256", "--layers", "1", "--iters", "1", "--no-graph"]),
                ("bench_trellis_dp_vabsdiff4_int_std.cu", ["--tiles", "16", "--iters", "1"]),
            ]

            def _compile_14(item: tuple[str, list[str]]):
                bname, bargs = item
                b_src = td_p / bname
                b_exe = td_p / bname.replace(".cu", "")
                cr = subprocess.run(
                    [nvcc, "-O3", "-std=c++20", *nvcc_arch_flags(_LIVE_SM), "-I", str(td_p), str(b_src), "-o", str(b_exe)],
                    text=True, capture_output=True, check=False,
                )
                return bname, bargs, b_exe, cr

            with ThreadPoolExecutor(max_workers=len(bench_runs)) as pool:
                compiled_14 = list(pool.map(_compile_14, bench_runs))

            for bname, bargs, b_exe, cr in compiled_14:
                self.assertEqual(cr.returncode, 0, f"nvcc failed on {bname}:\n{cr.stderr}")
                rr = subprocess.run([str(b_exe), *bargs], text=True, capture_output=True, check=False)
                self.assertEqual(rr.returncode, 0, f"Bench failed on {bname}:\n{rr.stdout}\n{rr.stderr}")
                self.assertIn("PARITY: PASS", rr.stdout)
                pf = subprocess.run([str(b_exe), *bargs, "--plant-fault"], text=True, capture_output=True, check=False)
                self.assertEqual(pf.returncode, 2, f"--plant-fault did not exit 2 on {bname}: rc={pf.returncode}")
                sr = _run_diag("sanitize", "--", str(b_exe), *bargs)
                self.assertIn("Compute-Sanitizer (4-tool): PASS", sr.stdout)

    def test_17_live_kv_bmma_cody_waite_and_pure_int_residual_parity(self) -> None:
        """Live silicon closed-loop verify + bench parity + plant-fault + SASS proofs + 4x sanitize on v4 KV/BMMA/i16_ue8m7."""
        assert _LIVE_SM is not None
        if int(_LIVE_SM.replace("sm_", "").rstrip("af")) < 80:
            self.skipTest("v4 SwapAB / BMMA tests require sm_80+")
        nvcc = find_nvidia_bin_optional("nvcc")
        cuobjdump = find_nvidia_bin_optional("cuobjdump")
        assert nvcc and cuobjdump

        specs = [
            ("k5v4_p4k_cw_i8", {"op": "attn_decode", "quant": "k5v4_kv", "kv_pack": "paged_4k", "page_tokens": 32, "scale_fmt": "ue8m7", "fast_exp": "cody_waite", "io_dtype": "i8_ue8m7", "head_dim": 256}, ["--seq", "256", "--iters", "1"]),
            ("bmma_1b", {"op": "attn_decode", "quant": "bmma_1b_screen", "head_dim": 256}, ["--seq", "256", "--iters", "1"]),
            ("imma_i16", {"op": "imma", "quant": "lut16", "out_epilogue": "fwht128_out", "io_dtype": "i16_ue8m7", "anti_licm": True, "m_dim": 128, "n_dim": 256, "k_dim": 256}, ["--M", "128", "--N", "256", "--K", "256", "--layers", "1", "--warmup", "0", "--iters", "1"]),
            ("nq_i16", {"op": "norm_quant", "epilogue": "fwht128_quant", "io_dtype": "i16_ue8m7", "m_dim": 64, "k_dim": 512}, ["--M", "64", "--K", "512", "--iters", "1"]),
        ]
        with tempfile.TemporaryDirectory(prefix="gd_cg_v4_live_") as td:
            td_p = Path(td)
            sm_num_v4 = int(_LIVE_SM.replace("sm_", "").rstrip("af"))

            def _prep_17(spec):
                tag, kw, bargs = spec
                kcu = td_p / f"{tag}.cu"
                bcu = td_p / f"bench_{tag}.cu"
                rep = run_codegen(sm=_LIVE_SM, **kw, out_path=kcu, emit_bench_path=bcu, standalone=True, verify=True)
                exe = td_p / f"bench_{tag}"
                cr = sr = None
                if rep["passed"]:
                    cr = subprocess.run(
                        [nvcc, "-O3", "-std=c++20", *nvcc_arch_flags(_LIVE_SM), "-I", str(td_p), str(bcu), "-o", str(exe)],
                        text=True, capture_output=True, check=False,
                    )
                    if cr.returncode == 0 and (tag == "k5v4_p4k_cw_i8" or (tag == "bmma_1b" and sm_num_v4 <= 89)):
                        sr = subprocess.run([cuobjdump, "-sass", str(exe)], text=True, capture_output=True, check=False)
                return tag, bargs, exe, rep, cr, sr

            with ThreadPoolExecutor(max_workers=min(len(specs), 6)) as pool:
                built_17 = list(pool.map(_prep_17, specs))

            for tag, bargs, exe, rep, cr, sr in built_17:
                self.assertTrue(rep["passed"], f"v4 verify failed on {tag}: {rep['attempts']}")
                assert cr is not None
                self.assertEqual(cr.returncode, 0, f"nvcc failed on {tag}:\n{cr.stderr}")
                if tag == "k5v4_p4k_cw_i8":
                    assert sr is not None
                    self.assertEqual(sr.stdout.count("MUFU.EX2"), 0, "Cody-Waite leaked MUFU.EX2 into SASS")
                if tag == "bmma_1b" and sm_num_v4 <= 89:
                    assert sr is not None
                    self.assertIn("BMMA.168256", sr.stdout, "Hardware BMMA.168256 missing from SASS")
                rr = subprocess.run([str(exe), *bargs], text=True, capture_output=True, check=False)
                self.assertEqual(rr.returncode, 0, f"bench failed on {tag}:\n{rr.stdout}\n{rr.stderr}")
                self.assertIn("PARITY: PASS", rr.stdout)
                pf = subprocess.run([str(exe), *bargs, "--plant-fault"], text=True, capture_output=True, check=False)
                self.assertEqual(pf.returncode, 2, f"--plant-fault did not exit 2 on {tag}: rc={pf.returncode}")
                san = _run_diag("sanitize", "--", str(exe), *bargs)
                self.assertIn("Compute-Sanitizer (4-tool): PASS", san.stdout)

    def test_19_live_imma_s4_full_matrix_sass_parity_and_sanitize(self) -> None:
        """Live sm_80..sm_89 verification of imma_s4 (w2a4, w158a4+silu_i8out, w158a8_dual, w4a4_keeper+i16, fwht128_quant_s4)."""
        assert _LIVE_SM is not None
        sm_num = int(_LIVE_SM.replace("sm_", "").rstrip("af"))
        if sm_num < 80 or sm_num >= 90:
            self.skipTest("Native IMMA.16864.S4.S4 requires sm_80..sm_89")
        nvcc = find_nvidia_bin_optional("nvcc")
        assert nvcc

        specs = [
            ("w2a4", {"op": "imma_s4", "quant": "w2a4", "m_dim": 128, "n_dim": 256, "k_dim": 256}, ["--M", "128", "--N", "256", "--K", "256", "--layers", "1", "--warmup", "0", "--iters", "1"]),
            ("w158a4_silu", {"op": "imma_s4", "quant": "w158a4", "out_epilogue": "silu_i8out", "m_dim": 128, "n_dim": 256, "k_dim": 256}, ["--M", "128", "--N", "256", "--K", "256", "--layers", "1", "--warmup", "0", "--iters", "1"]),
            ("w158a8_dual", {"op": "imma_s4", "quant": "w158a8_dual", "m_dim": 128, "n_dim": 256, "k_dim": 256}, ["--M", "128", "--N", "256", "--K", "256", "--layers", "1", "--warmup", "0", "--iters", "1"]),
            ("w4a4_keeper_i16", {"op": "imma_s4", "quant": "w4a4_keeper", "out_epilogue": "fwht128_out", "io_dtype": "i16_ue8m7", "m_dim": 128, "n_dim": 256, "k_dim": 512}, ["--M", "128", "--N", "256", "--K", "512", "--layers", "1", "--warmup", "0", "--iters", "1"]),
            ("fwht_s4_i16", {"op": "norm_quant", "epilogue": "fwht128_quant_s4", "io_dtype": "i16_ue8m7", "m_dim": 64, "k_dim": 512}, ["--M", "64", "--K", "512", "--iters", "1"]),
        ]
        with tempfile.TemporaryDirectory(prefix="gd_cg_s4_live_") as td:
            td_p = Path(td)

            def _prep_19(spec):
                tag, kw, bargs = spec
                kcu = td_p / f"{tag}.cu"
                bcu = td_p / f"bench_{tag}.cu"
                rep = run_codegen(sm=_LIVE_SM, **kw, out_path=kcu, emit_bench_path=bcu, standalone=True, verify=True)
                exe = td_p / f"bench_{tag}"
                cr = sv = None
                if rep["passed"]:
                    cr = subprocess.run(
                        [nvcc, "-O3", "-std=c++20", *nvcc_arch_flags(_LIVE_SM), "-I", str(td_p), str(bcu), "-o", str(exe)],
                        text=True, capture_output=True, check=False,
                    )
                    if cr.returncode == 0 and kw["op"] == "imma_s4":
                        sv = _run_diag("sass-verify", str(exe), "--expect", "imma_s4")
                return tag, kw, bargs, exe, rep, cr, sv

            with ThreadPoolExecutor(max_workers=min(len(specs), 6)) as pool:
                built_19 = list(pool.map(_prep_19, specs))

            for tag, kw, bargs, exe, rep, cr, sv in built_19:
                self.assertTrue(rep["passed"], f"imma_s4 verify failed on {tag}: {rep['attempts']}")
                assert cr is not None
                self.assertEqual(cr.returncode, 0, f"nvcc failed on {tag}:\n{cr.stderr}")
                if kw["op"] == "imma_s4":
                    assert sv is not None
                    self.assertIn("PASS", sv.stdout, f"sass-verify imma_s4 failed on {tag}:\n{sv.stdout}")
                rr = subprocess.run([str(exe), *bargs], text=True, capture_output=True, check=False)
                self.assertEqual(rr.returncode, 0, f"bench failed on {tag}:\n{rr.stdout}\n{rr.stderr}")
                self.assertIn("PARITY: PASS", rr.stdout)
                pf = subprocess.run([str(exe), *bargs, "--plant-fault"], text=True, capture_output=True, check=False)
                self.assertEqual(pf.returncode, 2, f"--plant-fault did not exit 2 on {tag}: rc={pf.returncode}")
                san = _run_diag("sanitize", "--", str(exe), *bargs)
                self.assertIn("Compute-Sanitizer (4-tool): PASS", san.stdout)

    def test_24_live_splitkv_splitk_d512_and_cvta_faial_regressions(self) -> None:
        """Live faial `smem_u32_addr` regression + RTX 4060 Ti Split-KV / Split-K / D=512 / `d_m_ptr` / batch-invariance proofs."""
        assert _LIVE_SM is not None
        sm_num = int(_LIVE_SM.replace("sm_", "").rstrip("af"))
        if sm_num < 80 or sm_num >= 90:
            self.skipTest("Phase 1 Split-K + IMMA.S4 live matrix targets sm_80..sm_89")
        nvcc = find_nvidia_bin_optional("nvcc")
        cuobjdump = find_nvidia_bin_optional("cuobjdump")
        assert nvcc and cuobjdump

        with tempfile.TemporaryDirectory(prefix="gd_cg_p1_live_") as td:
            td_p = Path(td)
            # 1) faial-drf & faial-bc MUST catch real defects hidden behind `smem_u32_addr` helper wrappers
            race_cu = td_p / "helper_race.cu"
            race_cu.write_text(
                load_fixture("codegen/live_core/test_24_live_splitkv_splitk_d512_and_cvta.cu"),
                encoding="utf-8",
            )
            r_drf = _run_diag("faial", str(race_cu), "--mode", "drf", "-b", "64", check=False)
            self.assertNotEqual(r_drf.returncode, 0, "faial-drf missed WAR race hidden behind smem_u32_addr")

            bc_cu = td_p / "helper_bc.cu"
            bc_cu.write_text(
                load_fixture("codegen/live_core/test_24_live_splitkv_splitk_d512_and_cvta_02.cu"),
                encoding="utf-8",
            )
            r_bc = _run_diag("faial", str(bc_cu), "--mode", "bc", "-b", "64", "--strict-cost", check=False)
            self.assertNotEqual(r_bc.returncode, 0, "faial-bc missed 28-way bank conflict hidden behind smem_u32_addr")

            # 2) Live silicon checks across Split-KV (D=512, batch-invariant, BMMA D=512) & Split-K (imma, imma_s4, S4KeeperOn)
            specs = [
                ("k5v4_d512", {"op": "attn_decode", "quant": "k5v4_kv", "kv_pack": "paged_4k", "page_tokens": 16, "fast_exp": "cody_waite", "io_dtype": "i8_ue8m7", "head_dim": 512, "split_kv": "4"}, ["--seq", "256", "--splits", "4", "--iters", "1"], None),
                ("k5v5_bi", {"op": "attn_decode", "quant": "k5v5_kv", "head_dim": 128, "split_kv": "auto", "batch_invariant": True, "split_size": 512}, ["--seq", "2048", "--check-batch-invariant", "--iters", "1"], "BATCH_INVARIANT: PASS"),
                ("bmma_d512", {"op": "attn_decode", "quant": "bmma_1b_screen", "head_dim": 512, "split_kv": "4"}, ["--seq", "256", "--splits", "4", "--iters", "1"], None),
                ("imma_i4_sk", {"op": "imma", "quant": "int4_g128", "m_dim": 32, "n_dim": 512, "k_dim": 512, "split_k": "2", "d_m_ptr": True}, ["--M", "32", "--N", "512", "--K", "512", "--splits", "2", "--active-m", "17", "--layers", "1", "--warmup", "0", "--iters", "1"], "DETERMINISM: PASS 10/10"),
                ("s4_w158_sk", {"op": "imma_s4", "quant": "w158a4", "out_epilogue": "silu_i8out", "m_dim": 32, "n_dim": 512, "k_dim": 512, "split_k": "2", "d_m_ptr": True}, ["--M", "32", "--N", "512", "--K", "512", "--splits", "2", "--active-m", "17", "--layers", "1", "--warmup", "0", "--iters", "1"], "DETERMINISM: PASS 10/10"),
                ("s4_keep_sk", {"op": "imma_s4", "quant": "w4a4_keeper", "io_dtype": "i16_ue8m7", "m_dim": 32, "n_dim": 512, "k_dim": 512, "split_k": "2"}, ["--M", "32", "--N", "512", "--K", "512", "--splits", "2", "--layers", "1", "--warmup", "0", "--iters", "1"], "DETERMINISM: PASS 10/10"),
            ]
            def _prep_24(spec):
                tag, kw, bargs, extra_tok = spec
                kcu = td_p / f"{tag}.cu"
                bcu = td_p / f"bench_{tag}.cu"
                rep = run_codegen(sm=_LIVE_SM, **kw, out_path=kcu, emit_bench_path=bcu, standalone=True, verify=True)
                exe = td_p / f"bench_{tag}"
                cr = sr = None
                if rep["passed"]:
                    cr = subprocess.run(
                        [nvcc, "-O3", "-std=c++20", *nvcc_arch_flags(_LIVE_SM), "-I", str(td_p), str(bcu), "-o", str(exe)],
                        text=True, capture_output=True, check=False,
                    )
                    if cr.returncode == 0:
                        sr = subprocess.run([cuobjdump, "-sass", str(exe)], text=True, capture_output=True, check=False)
                return tag, bargs, extra_tok, exe, rep, cr, sr

            with ThreadPoolExecutor(max_workers=min(len(specs), 6)) as pool:
                built_24 = list(pool.map(_prep_24, specs))

            for tag, bargs, extra_tok, exe, rep, cr, sr in built_24:
                self.assertTrue(rep["passed"], f"Phase 1 verify failed on {tag}: {rep['attempts']}")
                assert cr is not None and sr is not None
                self.assertEqual(cr.returncode, 0, f"nvcc failed on {tag}:\n{cr.stderr}")
                self.assertEqual(sr.returncode, 0, sr.stderr)
                self.assertNotRegex(sr.stdout, r"\b(?:ATOM|RED)(?:\.[A-Z0-9]+)+\b", f"Split kernel {tag} emitted ATOM/RED")
                if tag == "k5v4_d512":
                    self.assertEqual(sr.stdout.count("MUFU.EX2"), 0)
                if tag == "bmma_d512":
                    self.assertIn("BMMA.168256", sr.stdout)
                rr = subprocess.run([str(exe), *bargs], text=True, capture_output=True, check=False)
                self.assertEqual(rr.returncode, 0, f"bench failed on {tag}:\n{rr.stdout}\n{rr.stderr}")
                self.assertIn("PARITY: PASS", rr.stdout)
                if extra_tok:
                    self.assertIn(extra_tok, rr.stdout)
                pf = subprocess.run([str(exe), *bargs, "--plant-fault"], text=True, capture_output=True, check=False)
                self.assertEqual(pf.returncode, 2, f"--plant-fault did not exit 2 on {tag}: rc={pf.returncode}")
                san = _run_diag("sanitize", "--", str(exe), *bargs)
                self.assertIn("Compute-Sanitizer (4-tool): PASS", san.stdout)
