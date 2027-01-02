"""AST FP scope isolation, pruning, wave1/2, cycle2, and double boundary tests."""
from __future__ import annotations

import json
import shutil
import subprocess
import unittest

from gpu_diag_lib.ptxas_tool import nvcc_arch_flags

from ..fixtures import load_fixture
from ..helpers import run_diag


class AuditAstContractsMixin:
    @unittest.skipUnless(shutil.which("nvcc") and shutil.which("cuobjdump"), "Requires nvcc + cuobjdump")
    def test_97_audit_tanh_only_and_smem_byte_wide_ok_annotation(self) -> None:
        """1) Pure `MUFU.TANH`-only (0 EX2/RCP/RSQ/LG2/TRIG, 0 scalar F2I/I2F) must NOT trigger
              false `mufu_offload_warnings`, while `MUFU.TANH + scalar F2I` (`VQ_MUFU` clash) MUST still warn.
           2) Valid `// SMEM_BYTE_WIDE_OK(reason=..., proof=<numeric >=20 chars>)` moves verified kernels
              out of `smem_byte_wide_warnings` into `verified_smem_byte_wide` (exit 0), while bare/invalid
              or non-numeric annotations MUST fail closed (exit 2 with `annotation_error`)."""
        # 1) Pure TANH-only + validly annotated STS.8 kernel -> clean exit 0!
        src_ok = self.td / "src_97_ok"
        src_ok.mkdir()
        cu_ok = src_ok / "k_clean_97.cu"
        cu_ok.write_text(
            load_fixture("audit/ast_and_contracts/test_97_audit_tanh_only_and_smem_byte_wide_ok_an.cu"),
            encoding="utf-8",
        )
        exe_ok = self.td / "exe_97_ok"
        subprocess.run(["nvcc", "-O3", *nvcc_arch_flags("sm_89"), str(cu_ok), "-o", str(exe_ok)], capture_output=True, text=True, check=True)
        aud_ok = self.td / "aud_97_ok.json"
        r_ok = run_diag("audit", "--binary", str(exe_ok), "--src-dir", str(src_ok), "--strict-int", "--out", str(aud_ok), check=False)
        self.assertEqual(r_ok.returncode, 0, f"Pure TANH-only + verified SMEM_BYTE_WIDE_OK should exit 0:\n{r_ok.stdout}\n{r_ok.stderr}")
        d_ok = json.loads(aud_ok.read_text(encoding="utf-8"))
        self.assertEqual(d_ok["summary"]["mufu_offload_warning_count"], 0, d_ok["mufu_offload_warnings"])
        self.assertEqual(d_ok["summary"]["smem_byte_wide_warning_count"], 0, d_ok["smem_byte_wide_warnings"])
        self.assertEqual(d_ok["summary"]["verified_smem_byte_wide_count"], 1, d_ok["verified_smem_byte_wide"])
        self.assertEqual(d_ok["verified_smem_byte_wide"][0]["reason"], "ablation_regression")
        self.assertIn("Verified SMEM_BYTE_WIDE_OK kernels: 1", r_ok.stdout)

        # 2) Anti-gaming & soundness: TANH + scalar F2I MUST warn, AND bad/non-numeric SMEM_BYTE_WIDE_OK MUST fail closed!
        src_bad = self.td / "src_97_bad"
        src_bad.mkdir()
        cu_bad = src_bad / "k_bad_97.cu"
        cu_bad.write_text(
            load_fixture("audit/ast_and_contracts/test_97_audit_tanh_only_and_smem_byte_wide_ok_an_02.cu"),
            encoding="utf-8",
        )
        exe_bad = self.td / "exe_97_bad"
        subprocess.run(["nvcc", "-O3", *nvcc_arch_flags("sm_89"), str(cu_bad), "-o", str(exe_bad)], capture_output=True, text=True, check=True)
        aud_bad = self.td / "aud_97_bad.json"
        r_bad = run_diag("audit", "--binary", str(exe_bad), "--src-dir", str(src_bad), "--strict-int", "--out", str(aud_bad), check=False)
        self.assertEqual(r_bad.returncode, 2, f"Expected exit 2 for VQ_MUFU clash + rejected SMEM_BYTE_WIDE_OK:\n{r_bad.stdout}")
        d_bad = json.loads(aud_bad.read_text(encoding="utf-8"))
        self.assertGreaterEqual(d_bad["summary"]["mufu_offload_warning_count"], 1, d_bad["mufu_offload_warnings"])
        self.assertEqual(d_bad["summary"]["smem_byte_wide_warning_count"], 1, d_bad["smem_byte_wide_warnings"])
        self.assertEqual(d_bad["summary"]["verified_smem_byte_wide_count"], 0)
        self.assertIn("annotation_error", d_bad["smem_byte_wide_warnings"][0])
        self.assertIn("ANNOTATION REJECTED", r_bad.stdout)

    def test_smem_float_constexpr_bounds_and_scope_isolation(self) -> None:
        # Contract (audit_fp.py SMEM FP thresholds): 1D __shared__ float < 256 elems and 2D <= 64 elems
        # are scratch, including when bounds are bounded constexpr/#define/enum expressions (e.g. nested
        # ternary D_SL * 4 <= 12). Real >=256 (1D) / >64 (2D), unresolved symbols, and template params
        # shadowing an earlier small constexpr MUST still fail closed as FP_MAT_SMEM_FLOAT_TILE.
        ok_dir = self.td / "smem_constexpr_ok"
        ok_dir.mkdir()
        (ok_dir / "bounded_small.cu").write_text(
            load_fixture("audit/ast_and_contracts/test_smem_float_constexpr_bounds_and_scope_isola.cu"),
            encoding="utf-8",
        )
        ok_j = self.td / "au_constexpr_ok.json"
        r_ok = run_diag("audit", "--src-dir", str(ok_dir), "--strict-int", "--out", str(ok_j), check=False)
        self.assertEqual(r_ok.returncode, 0, msg=r_ok.stdout + r_ok.stderr)
        d_ok = json.loads(ok_j.read_text(encoding="utf-8"))
        self.assertTrue(d_ok["pure_int_gate_passed"])
        self.assertEqual(d_ok["summary"]["smem_fp_tile_error_count"], 0, d_ok["fp_materialization_errors"])
        self.assertEqual(d_ok["summary"]["smem_fp_scratch_count"], 5)

        bad_dir = self.td / "smem_constexpr_bad"
        bad_dir.mkdir()
        (bad_dir / "bounded_large_and_scope.cu").write_text(
            load_fixture("audit/ast_and_contracts/test_smem_float_constexpr_bounds_and_scope_isola_02.cu"),
            encoding="utf-8",
        )
        bad_j = self.td / "au_constexpr_bad.json"
        r_bad = run_diag("audit", "--src-dir", str(bad_dir), "--strict-int", "--out", str(bad_j), check=False)
        self.assertEqual(r_bad.returncode, 1, msg=r_bad.stdout + r_bad.stderr)
        d_bad = json.loads(bad_j.read_text(encoding="utf-8"))
        err_bufs = {e["buffer"] for e in d_bad["fp_materialization_errors"]}
        self.assertEqual(
            err_bufs,
            {"sLeak[D_SL * 4]", "sScopeLeak[LOCAL_K * 4]", "sTile1d[K_BIG * 4]", "sTile2d[R][C]", "sUnk[UNKNOWN_N * 4]"},
            msg=f"Unexpected FP SMEM tile error set: {d_bad['fp_materialization_errors']}",
        )
        self.assertEqual(d_bad["summary"]["smem_fp_scratch_count"], 1)

    def test_audit_fp_ast_multiline_aliases_struct_consts_and_east_const(self) -> None:
        # Contract: Pure-INT FP source auditor must parse real C++/CUDA AST (not single-line regex):
        # 1) Catch multiline float*/half*, cudaMalloc, __shared__, reinterpret_cast, and bitcast smuggling.
        # 2) Resolve `using`/`typedef` FP aliases transitively (zero alias-bypass).
        # 3) Resolve struct-scoped `Cfg::D_SL` constants cleanly (small -> scratch, large -> tile error).
        # 4) Distinguish east-const `float const*` (read-only OK) from `float* const` (mutable -> error)
        #    and ignore FP syntax inside string literals.
        clean_dir = self.td / "ast_clean"
        clean_dir.mkdir()
        (clean_dir / "ast_clean.cu").write_text(
            load_fixture("audit/ast_and_contracts/test_audit_fp_ast_multiline_aliases_struct_const.cu"),
            encoding="utf-8",
        )
        ok_j = self.td / "au_ast_clean.json"
        r_ok = run_diag("audit", "--src-dir", str(clean_dir), "--strict-int", "--out", str(ok_j), check=False)
        self.assertEqual(r_ok.returncode, 0, msg=r_ok.stdout + r_ok.stderr)
        d_ok = json.loads(ok_j.read_text(encoding="utf-8"))
        self.assertEqual(d_ok["fp_materialization_errors"], [])
        self.assertEqual(d_ok["summary"]["smem_fp_scratch_count"], 1)

        bad_dir = self.td / "ast_bad"
        bad_dir.mkdir()
        (bad_dir / "ast_bad.cu").write_text(
            load_fixture("audit/ast_and_contracts/test_audit_fp_ast_multiline_aliases_struct_const_02.cu"),
            encoding="utf-8",
        )
        bad_j = self.td / "au_ast_bad.json"
        r_bad = run_diag("audit", "--src-dir", str(bad_dir), "--strict-int", "--out", str(bad_j), check=False)
        self.assertEqual(r_bad.returncode, 1, msg=r_bad.stdout + r_bad.stderr)
        d_bad = json.loads(bad_j.read_text(encoding="utf-8"))
        err_pairs = {(e["error_code"], e["buffer"]) for e in d_bad["fp_materialization_errors"]}
        for expected in (
            ("FP_MAT_NORM_ACTIVATION", "d_ml_act"),
            ("FP_MAT_INTERMEDIATE_GENERIC", "d_mut_constptr"),
            ("FP_MAT_GEMM_EPILOGUE", "d_alias_ffn"),
            ("FP_MAT_SMEM_FLOAT_TILE", "sMlTile[32][32]"),
            ("FP_MAT_SMEM_HALF_OR_FP64", "sm_alias_h[16]"),
            ("FP_MAT_SMEM_FLOAT_TILE", "sAliasTile[16][32]"),
            ("FP_MAT_SMEM_FLOAT_TILE", "sBigCfg[BigCfg::N * 16]"),
            ("FP_MAT_SMEM_HALF_OR_FP64", "cast(sm_raw)"),
            ("FP_BITCAST_STORAGE_SMUGGLING", "d_smuggle[threadIdx.x]"),
            ("FP_MAT_INTERMEDIATE_GENERIC", "buf_ml"),
        ):
            self.assertIn(expected, err_pairs, msg=f"Missing {expected} in {sorted(err_pairs)}")

    def test_audit_fp_ast_prunes_if0_dead_blocks_and_keeps_else_branch(self) -> None:
        cu_if0 = self.td / "if0_prune.cu"
        cu_if0.write_text(
            load_fixture("audit/ast_and_contracts/test_audit_fp_ast_prunes_if0_dead_blocks_and_kee.cu"),
            encoding="utf-8",
        )
        r_ok = run_diag("audit", "--src", str(cu_if0), "--strict-int", check=False)
        self.assertEqual(r_ok.returncode, 0, msg=r_ok.stdout + r_ok.stderr)

        cu_else_bad = self.td / "if0_else_bad.cu"
        cu_else_bad.write_text(
            "#if 0\n"
            "__global__ void k_disabled() {}\n"
            "#else\n"
            "__global__ void k_live_bad() { __shared__ half sm_active[64]; (void)sm_active; }\n"
            "#endif\n",
            encoding="utf-8",
        )
        r_bad = run_diag("audit", "--src", str(cu_else_bad), "--strict-int", check=False)
        self.assertEqual(r_bad.returncode, 1, msg=r_bad.stdout + r_bad.stderr)

    def test_ast_fp_and_sass_contracts(self) -> None:
        from gpu_diag_lib import audit_sass, cuda_ast, ptxas_tool

        # 1) cuda_ast: braced launch & incomplete .cuh never crash with ET.ParseError; UTF-8 masks preserve len
        braced_src = (
            "// Кириллица комментарий для проверки длины маски\n"
            'extern "C" __global__ void k_braced_entry(int* out) { out[threadIdx.x] = 1; }\n'
            "typedef int MyIntA, MyIntB;\n"
            "void launch_it(int* o) { k_braced_entry<<<{768 / 96, 1, 1}, 128>>>(o); }\n"
        )
        tu = cuda_ast.parse_cpp_tu(braced_src)
        fn_names = [d.name for d in tu.items if isinstance(d, cuda_ast.ScopeBlock) and d.kind == "function"]
        td_names = [d.name for d in tu.items if isinstance(d, cuda_ast.TypeAliasDecl)]
        self.assertIn("k_braced_entry", fn_names)
        self.assertEqual(len(cuda_ast.mask_cpp(braced_src, mask_strings=True)), len(braced_src))
        self.assertEqual(len(cuda_ast.mask_cpp(braced_src, mask_strings=False)), len(braced_src))
        self.assertIn("MyIntA", td_names)
        self.assertIn("MyIntB", td_names)

        broken_cuh = "__global__ void k_incomplete(int* a { a[0] = ;\n"
        cuda_ast.parse_cpp_tu(broken_cuh)
        self.assertEqual(len(cuda_ast.mask_cpp(broken_cuh, mask_strings=True)), len(broken_cuh))

        # 2) audit_fp: const bitcast smuggling, C-cast, unresolved 1D smem[N], per-function waiver isolation, cudaMallocAsync
        cu_smug = self.td / "wave1_smug.cu"
        cu_smug.write_text(
            load_fixture("audit/ast_and_contracts/test_ast_fp_and_sass_contracts.cu"),
            encoding="utf-8",
        )
        out_s = self.td / "wave1_smug.json"
        r_s = run_diag("audit", "--src", str(cu_smug), "--strict-int", "--out", str(out_s), check=False)
        self.assertEqual(r_s.returncode, 1, r_s.stdout + r_s.stderr)
        ds = json.loads(out_s.read_text(encoding="utf-8"))
        codes = {(e["error_code"], e["buffer"]) for e in ds["fp_materialization_errors"]}
        self.assertIn(("FP_BITCAST_STORAGE_SMUGGLING", "out[threadIdx.x]"), codes)
        self.assertIn(("FP_MAT_SMEM_FLOAT_TILE", "sm[N]"), codes)
        # Waiver on d_buf in fn_ok must NOT leak into fn_leak
        self.assertTrue(any(e["buffer"] == "d_buf" for e in ds["fp_materialization_errors"]), codes)

        # 3) ptxas_tool & audit_sass: CUDA 13.5 caps + sm_61 dual-issue bundles + [UR4.64+R6]
        self.assertEqual(ptxas_tool._SM_HW_CAPS["sm_89"][6], 24)
        self.assertEqual(ptxas_tool._SM_HW_CAPS["sm_89"][7], 101376)
        self.assertIn("sm_110a", ptxas_tool._SM_HW_CAPS)
        with self.assertRaises(ValueError):
            ptxas_tool._resolve_sm_hw_caps("sm_999")
        m_stl = ptxas_tool._SASS_LINE_RE.search("        /*0008*/   {         STL [R1+0x8], R4 ;        /* 0x00000000 */")
        self.assertIsNotNone(m_stl)
        self.assertEqual(m_stl.group(2), "STL")
        m_as1 = audit_sass._SASS_INST_RE.search("        /*0008*/   {         STL [R1+0x8], R4 ;        /* 0x00000000 */")
        m_as2 = audit_sass._SASS_INST_RE.search("        /*0010*/             IMAD.WIDE R4, R2, R3, R4 ; } /* 0x00000000 */")
        self.assertIsNotNone(m_as1)
        self.assertIsNotNone(m_as2)
        self.assertEqual(m_as1.group(3), "STL")
        self.assertEqual(m_as2.group(3), "IMAD.WIDE")
        _, addr_regs, _ = audit_sass._sass_parse_def_uses("LDG.E", "LDG", "R8, [UR4.64+R6]")
        self.assertIn("R6", addr_regs)

    def test_audit_fp_ast_waiver_scope_bitcast_and_multi_sm_contracts(self) -> None:
        from gpu_diag_lib import cuda_ast, sass_verify

        # 1) C2-R1-01 + C2-R1-04 + C2-R1-05 + C2-R1-18 + C2-R1-22:
        #    - per-function/dtype seen_fp isolation (waived float* / __shared__ float in k_ok MUST NOT suppress illegal half* / __shared__ half in k_illegal)
        #    - #define with trailing // comment + line continuation + C-style cast `(int)16` -> small scratch (0 FP)
        #    - 4 bitcast smuggling bypasses (`*(out+i)`, `((int32_t*)out)[i]`, `^(0)`, `tmp ^ 0`) MUST ALL fail closed
        #    - C++14 digit separator `1'000` before `__maxnreg__(64)` & lone surrogate in `_pos_tables` never crash
        cu = self.td / "c2_fp_contracts.cu"
        cu.write_text(
            load_fixture("audit/ast_and_contracts/test_audit_fp_ast_waiver_scope_bitcast_an.cu"),
            encoding="utf-8",
        )
        out_j = self.td / "c2_fp_contracts.json"
        r = run_diag("audit", "--src", str(cu), "--strict-int", "--out", str(out_j), check=False)
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        d = json.loads(out_j.read_text(encoding="utf-8"))
        errs = d["fp_materialization_errors"]
        err_bufs = {e["buffer"] for e in errs}
        # Small #define/continuation/C-cast buffers MUST NOT false-positive
        for ok_b in ("s_small1[N_SMALL]", "s_small2[N_CONT]", "s_small3[N_CCAST]"):
            self.assertNotIn(ok_b, err_bufs, errs)
        # Illegal half* d_out and __shared__ half sm[512] in k_illegal MUST be caught despite k_ok waivers
        self.assertTrue(any(e["buffer"] == "d_out" and e["dtype"] == "half" for e in errs), errs)
        self.assertTrue(any(e["buffer"] == "sm[512]" and e["dtype"] == "half" for e in errs), errs)
        # All 4 bitcast smuggling forms MUST be caught
        smug_cnt = sum(1 for e in errs if e["error_code"] == "FP_BITCAST_STORAGE_SMUGGLING")
        self.assertGreaterEqual(smug_cnt, 4, errs)
        # Lone surrogate in _pos_tables never crashes
        raw_b, _, _ = cuda_ast._pos_tables("int x = 1; // \ud800\n")
        self.assertTrue(len(raw_b) > 0)

        # 2) C2-R1-15: namespace-scoped SMEM_BYTE_WIDE_OK waiver must NOT leak ns_a::k_work -> ns_b::k_work
        ns_src = (
            load_fixture("audit/ast_and_contracts/test_audit_fp_ast_waiver_scope_bitcast_an_02.cu")
        )
        p_ns = cuda_ast.parse_cuda_source(ns_src)
        qnames = {g.get("qual_name") for g in p_ns.globals}
        self.assertEqual(qnames, {"ns_a::k_work", "ns_b::k_work"})

        # 3) C2-R1-16: multi-SM fatbin _parse_resource_usage & inspect_sass_binary preserve per-arch STACK/REG
        res_txt = (
            load_fixture("audit/ast_and_contracts/test_audit_fp_ast_waiver_scope_bitcast_an_03.txt")
        )
        sass_txt = (
            "code for sm_80\n\tFunction : _Z6k_testPi\n\t/*0000*/ NOP ;\n"
            "code for sm_89\n\tFunction : _Z6k_testPi\n\t/*0000*/ NOP ;\n"
        )
        insp = sass_verify.inspect_sass_binary(
            self.td / "fake.cubin", sass_text_override=sass_txt, resource_text_override=res_txt,
        )
        by_arch = {f["arch"]: f["stack_bytes"] for f in insp["functions"]}
        self.assertEqual(by_arch, {"sm_80": 128, "sm_89": 0}, insp["functions"])

    def test_fp32_boundary_allows_double_atomic_accum_and_host_boundary_only(self) -> None:
        ok_cu = self.td / "fp64_boundary_ok.cu"
        ok_cu.write_text(
            load_fixture("audit/ast_and_contracts/test_fp32_boundary_allows_double_atomic_accum_an.cu"),
            encoding="utf-8",
        )
        ok_j = self.td / "fp64_ok.json"
        r_ok = run_diag("audit", "--src", str(ok_cu), "--strict-int", "--out", str(ok_j), check=False)
        self.assertEqual(r_ok.returncode, 0, r_ok.stdout + r_ok.stderr)
        res_ok = json.loads(ok_j.read_text(encoding="utf-8"))
        self.assertEqual(res_ok["fp_materialization_errors"], [], res_ok["fp_materialization_errors"])
        self.assertEqual(len(res_ok["verified_fp32_boundaries"]), 3, res_ok["verified_fp32_boundaries"])

        bad_cu = self.td / "fp64_boundary_bad.cu"
        bad_cu.write_text(
            load_fixture("audit/ast_and_contracts/test_fp32_boundary_allows_double_atomic_accum_an_02.cu"),
            encoding="utf-8",
        )
        bad_j = self.td / "fp64_bad.json"
        r_bad = run_diag("audit", "--src", str(bad_cu), "--strict-int", "--out", str(bad_j), check=False)
        self.assertEqual(r_bad.returncode, 1, r_bad.stdout + r_bad.stderr)
        res_bad = json.loads(bad_j.read_text(encoding="utf-8"))
        errs = res_bad["fp_materialization_errors"]
        self.assertEqual(len(errs), 3, errs)
        self.assertTrue(any(e["buffer"] == "d_resid" and "atomic_accum|host_boundary" in e["description"] for e in errs), errs)
        self.assertTrue(any(e["buffer"] == "d_acc" and e["dtype"] == "half" for e in errs), errs)
        self.assertTrue(any(e["error_code"] == "FP_MAT_SMEM_HALF_OR_FP64" for e in errs), errs)

    def test_cuda_ast_trims_trailing_stats_after_error_root_tag(self) -> None:
        from gpu_diag_lib import cuda_ast

        xml_err_root = (
            '<?xml version="1.0"?>\n'
            '<ERROR srow="0" scol="0" erow="1" ecol="0">\n'
            '  <comment srow="0" scol="0" erow="0" ecol="5">// ok</comment>\n'
            '</ERROR>\n'
            '/tmp/f0.cu\tParse:   23.23 ms\t  5842 bytes/ms\t(ERROR [0, 0] - [1, 0])\n'
        )
        trimmed = cuda_ast._trim_ts_xml_doc(xml_err_root)
        self.assertTrue(trimmed.endswith("</ERROR>"), trimmed)
        tu = cuda_ast._xml_to_parsed_tu("// ok\n", xml_err_root)
        self.assertEqual(tu.masked_comments_only.strip(), "")
