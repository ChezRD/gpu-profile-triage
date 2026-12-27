"""Domain test module: FaialSyncTests."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

from tests.helpers import (
    DIAG,
    GpuDiagTestCase,
    _docker_daemon_ok,
    run_diag,
)


class FaialSyncTests(GpuDiagTestCase):
    def test_37_faial_prunes_dependent_template_patterns_and_captures_ocaml_exception(self) -> None:
        # Contract: uninstantiated FunctionDecl patterns inside FunctionTemplateDecl that contain
        # DependentSizedArrayType crash faial-drf 2024.08 (rc=125) even when unused; fold_cu_to_json_ast
        # MUST prune those uninstantiated patterns while preserving concrete instantiations.
        # Also _FAIAL_FATAL_RE MUST preserve the OCaml Failure(...) line after `internal error, uncaught exception:`.
        sys.path.insert(0, str(DIAG.parent))
        from gpu_diag_lib import faial_tool

        ast = {
            "kind": "TranslationUnitDecl",
            "inner": [
                {
                    "kind": "FunctionTemplateDecl",
                    "name": "k_gemv",
                    "inner": [
                        {"kind": "TemplateTypeParmDecl", "name": "Policy"},
                        {
                            "kind": "FunctionDecl",
                            "name": "k_gemv",
                            "inner": [
                                {"kind": "CUDAGlobalAttr"},
                                {
                                    "kind": "VarDecl",
                                    "name": "sm_w",
                                    "type": {
                                        "kind": "DependentSizedArrayType",
                                        "qualType": "uint4[kWColsU4]",
                                        "isDependent": True,
                                    },
                                },
                            ],
                        },
                        {
                            "kind": "FunctionDecl",
                            "name": "k_gemv",
                            "inner": [
                                {"kind": "CUDAGlobalAttr"},
                                {
                                    "kind": "VarDecl",
                                    "name": "sm_w",
                                    "type": {
                                        "kind": "ConstantArrayType",
                                        "qualType": "uint4[8]",
                                        "size": 8,
                                    },
                                },
                            ],
                        },
                    ],
                },
                {
                    "kind": "FunctionTemplateDecl",
                    "name": "k_unused_timma",
                    "inner": [
                        {"kind": "TemplateTypeParmDecl", "name": "Policy"},
                        {
                            "kind": "FunctionDecl",
                            "name": "k_unused_timma",
                            "inner": [
                                {"kind": "CUDAGlobalAttr"},
                                {
                                    "kind": "VarDecl",
                                    "name": "sm_w",
                                    "type": {"kind": "DependentSizedArrayType", "qualType": "uint4[kWColsU4]", "isDependent": True},
                                },
                            ],
                        },
                    ],
                },
            ],
        }
        folded, meta = faial_tool.fold_cu_to_json_ast(ast, fold_constexpr=True)
        self.assertEqual(len(folded["inner"]), 1, "Uninstantiated FunctionTemplateDecl with 0 remaining FunctionDecl must be removed completely")
        ftd_kids = folded["inner"][0]["inner"]
        fn_kids = [c for c in ftd_kids if isinstance(c, dict) and c.get("kind") == "FunctionDecl"]
        self.assertEqual(len(fn_kids), 1, f"Expected only concrete instantiation kept, got {len(fn_kids)}")
        self.assertEqual(fn_kids[0]["inner"][1]["type"]["kind"], "ConstantArrayType")
        self.assertGreaterEqual(meta.get("pruned_dependent_templates", 0), 1)

        ocaml_err = (
            "faial-drf: internal error, uncaught exception:\n"
            '           Failure("Internal error: the dimensions of an incomplete type uint4[kWColsU4]")\n'
        )
        m = faial_tool._FAIAL_FATAL_RE.search(ocaml_err)
        self.assertIsNotNone(m)
        self.assertIn("incomplete type uint4[kWColsU4]", m.group(0))

        # _FAIAL_WARN_RE must NOT swallow trailing JSON fields when faial-cost --json embeds an error string
        json_warn = '{"error":"Unsupported loop range: Range has thread-locals: {n_k}"},{"total_cost":"0"}'
        wm = faial_tool._FAIAL_WARN_RE.search(json_warn)
        self.assertIsNotNone(wm)
        self.assertNotIn("total_cost", wm.group(0))

    def test_41_faial_and_ptxas_reuse_warm_container_and_intrinsics(self) -> None:
        # Contract:
        # 1. `faial --mode all` parses modern CUDA 12.x/13.x intrinsics baked into gpu-triage-faial
        #    (dp4a, ldcs, stcs, funnelshift, brev, reduce_max_sync, match_any_sync, pipeline_memcpy_async,
        #    cuda_fp8.h) AND handles variable XOR-swizzle (benign QF_BV fallback in notes, passed=True)
        #    with zero external bitwise rules file.
        # 2. Two consecutive invocations reuse the SAME warm container (`container_reused=True` on run 2)
        #    and keep <=1 managed container per target.
        # 3. `docker down` leaves 0 managed containers; `session` mode leaves 0 containers immediately on exit.
        if not shutil.which("docker"):
            self.skipTest("docker not available")
        st_chk = run_diag("docker", "status", "--json", check=False)
        if st_chk.returncode != 0:
            self.skipTest("docker daemon unavailable")

        # Start from clean slate
        run_diag("docker", "down")
        cu = self.td / "k_intrinsics_xor.cu"
        cu.write_text(
            """\
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_pipeline.h>
#include <stdint.h>

__global__ void k_intrinsics_xor(const uint4* g_in, int32_t* g_out, __nv_fp8_e4m3* g_fp8) {
    __shared__ uint4 sm[128];
    int tid = threadIdx.x;
    int row = tid >> 3;
    int col = (tid & 7) ^ (row & 7);
    int swz = (row << 3) + col;
    __pipeline_memcpy_async(&sm[swz], &g_in[tid], 16u);
    __pipeline_commit();
    __pipeline_wait_prior(0);
    __syncthreads();
    uint4 v = __ldcs(&sm[swz]);
    int acc = __dp4a((int)v.x, (int)v.y, 0);
    unsigned int sh = __funnelshift_r(v.z, v.w, 4u);
    int mx = __reduce_max_sync(0xFFFFFFFFu, acc + (int)__brev(sh));
    unsigned int m = __match_any_sync(0xFFFFFFFFu, mx);
    float f = __exp2f(__log2f((float)(mx + (int)m + 1)));
    g_fp8[tid].__x = __nv_cvt_float_to_fp8(f, __NV_SATFINITE, __NV_E4M3);
    __stcs(&g_out[tid], mx);
}
""",
            encoding="utf-8",
        )
        out1 = self.td / "fa1.json"
        out2 = self.td / "fa2.json"
        r1 = run_diag("faial", str(cu), "--mode", "all", "-b", "128", "--docker-reuse", "pool", "--out", str(out1))
        self.assertEqual(r1.returncode, 0, r1.stdout + r1.stderr)
        d1 = json.loads(out1.read_text(encoding="utf-8"))
        self.assertTrue(d1["passed"], f"faial run 1 failed: {d1['failures']}")
        self.assertEqual(d1["docker"]["reuse_mode"], "pool")
        self.assertFalse(d1["docker"]["container_reused"])
        cid1 = d1["docker"]["container_id"]
        self.assertTrue(cid1)

        # Second invocation MUST reuse exact same container_id!
        r2 = run_diag("faial", str(cu), "--mode", "all", "-b", "128", "--docker-reuse", "pool", "--out", str(out2))
        self.assertEqual(r2.returncode, 0, r2.stdout + r2.stderr)
        d2 = json.loads(out2.read_text(encoding="utf-8"))
        self.assertTrue(d2["passed"], f"faial run 2 failed: {d2['failures']}")
        self.assertTrue(d2["docker"]["container_reused"], f"Expected pool reuse on 2nd call: {d2['docker']}")
        self.assertEqual(d2["docker"]["container_id"], cid1)

        # ptxas-matrix across legacy sm_61 (Docker 12.4) + host sm_89
        ptx_cu = self.td / "k_ptx_reuse.cu"
        ptx_cu.write_text("__global__ void k_ptx_reuse(const int* a, int* b){ int i = threadIdx.x; b[i] = a[i] + 1; }\n", encoding="utf-8")
        p_out1 = self.td / "pm1.json"
        p_out2 = self.td / "pm2.json"
        rp1 = run_diag("ptxas-matrix", str(ptx_cu), "--archs", "sm_61,sm_89", "--docker-reuse", "pool", "--out", str(p_out1))
        self.assertEqual(rp1.returncode, 0, rp1.stdout + rp1.stderr)
        pm1 = json.loads(p_out1.read_text(encoding="utf-8"))
        self.assertTrue(pm1["passed"])
        leg_cid1 = pm1["docker_sessions"]["cuda-legacy"]["container_id"]
        self.assertTrue(leg_cid1)

        rp2 = run_diag("ptxas-matrix", str(ptx_cu), "--archs", "sm_61,sm_89", "--docker-reuse", "pool", "--out", str(p_out2))
        self.assertEqual(rp2.returncode, 0, rp2.stdout + rp2.stderr)
        pm2 = json.loads(p_out2.read_text(encoding="utf-8"))
        self.assertTrue(pm2["docker_sessions"]["cuda-legacy"]["container_reused"])
        self.assertEqual(pm2["docker_sessions"]["cuda-legacy"]["container_id"], leg_cid1)

        # Verify at most 1 managed container per target
        st_mid = json.loads(run_diag("docker", "status", "--json").stdout)
        by_tgt = {}
        for c in st_mid["warm_containers"]:
            by_tgt.setdefault(c["target"], []).append(c["id"])
        for tgt, cids in by_tgt.items():
            self.assertLessEqual(len(cids), 1, f"Multiple warm containers leaked for {tgt}: {cids}")

        # `docker down` must leave 0 managed containers
        dn = json.loads(run_diag("docker", "down").stdout)
        self.assertEqual(dn["remaining_count"], 0)

        # `session` mode creates 1 ephemeral container and removes it immediately on exit (0 remaining)
        out_sess = self.td / "fa_sess.json"
        rs = run_diag("faial", str(cu), "--mode", "drf", "-b", "128", "--docker-reuse", "session", "--out", str(out_sess))
        self.assertEqual(rs.returncode, 0, rs.stdout + rs.stderr)
        ds = json.loads(out_sess.read_text(encoding="utf-8"))
        self.assertEqual(ds["docker"]["reuse_mode"], "session")
        st_after = json.loads(run_diag("docker", "status", "--json").stdout)
        self.assertEqual(len(st_after["warm_containers"]), 0, f"Session mode leaked container: {st_after['warm_containers']}")

    # 45. Faial uninstantiated FunctionTemplateDecl pruning + symbolic BC strict gate + ptxas WARPSYNC thunk filter
    def test_45_faial_template_prune_symbolic_bc_and_ptxas_warpsync_thunks(self) -> None:
        import sys as _sys
        _sys.path.insert(0, str(DIAG.parent))
        from gpu_diag_lib.ptxas_tool import inspect_cubin_sass_metrics

        # (A) ptxas_tool: filter 7-inst WARPSYNC+VOTE+LOP3 (__ballot_sync) and 3-inst WARPSYNC (__syncwarp),
        #     while strictly flagging IEEE __frcp_rn slowpath, CALL.ABS, and non-thunk math containing WARPSYNC.
        fake_sass = """\
Function : _Z18k_ballot_and_syncv
    /*0010*/                   CALL.REL.NOINC 0x0040 ;
    /*0020*/                   CALL.REL.NOINC 0x00c0 ;
    /*0030*/                   EXIT ;
    /*0040*/                   ISETP.NE.U32.AND P1, PT, R8, 0x1, PT ;
    /*0050*/                   WARPSYNC R9 ;
    /*0060*/                   VOTE.ANY R8, PT, !P1 ;
    /*0070*/                   LOP3.LUT R10, R8, R9, RZ, 0xc0, !PT ;
    /*0080*/                   IMAD.MOV.U32 R8, RZ, RZ, R11 ;
    /*0090*/                   IMAD.MOV.U32 R9, RZ, RZ, 0x0 ;
    /*00a0*/                   RET.REL.NODEC R8 0x0 ;
    /*00b0*/                   NOP ;
    /*00c0*/                   IMAD.MOV.U32 R15, RZ, RZ, 0x0 ;
    /*00d0*/                   WARPSYNC R21 ;
    /*00e0*/                   RET.REL.NODEC R14 0x0 ;
Function : _Z15k_real_frcp_rnv
    /*0010*/                   CALL.REL.NOINC 0x0040 ;
    /*0020*/                   CALL.ABS.NOINC R2 ;
    /*0030*/                   EXIT ;
    /*0040*/                   IADD3 R11, R12, 0x1800000, RZ ;
    /*0050*/                   BSSY B3, 0x00c0 ;
    /*0060*/                   LOP3.LUT R15, R11, 0x7f800000, RZ, 0xc0, !PT ;
    /*0070*/                   ISETP.NE.U32.AND P2, PT, R15, 0x1800000, PT ;
    /*0080*/              @!P2 MUFU.RCP R11, R12 ;
    /*0090*/              @!P2 BRA 0x00b0 ;
    /*00a0*/                   FFMA R11, R12, R11, R11 ;
    /*00b0*/                   RET.REL.NODEC R14 0x0 ;
Function : _Z17k_fake_ws_mathfnv
    /*0010*/                   CALL.REL.NOINC 0x0030 ;
    /*0020*/                   EXIT ;
    /*0030*/                   WARPSYNC R9 ;
    /*0040*/                   FFMA R10, R11, R12, R13 ;
    /*0050*/                   RET.REL.NODEC R8 0x0 ;
"""
        m = inspect_cubin_sass_metrics(fake_sass)
        self.assertEqual(m["_Z18k_ballot_and_syncv"]["calls"], 0, m["_Z18k_ballot_and_syncv"])
        self.assertEqual(m["_Z18k_ballot_and_syncv"]["exit_trampolines"], 2, m["_Z18k_ballot_and_syncv"])
        self.assertEqual(m["_Z15k_real_frcp_rnv"]["calls"], 2, m["_Z15k_real_frcp_rnv"])
        self.assertEqual(m["_Z17k_fake_ws_mathfnv"]["calls"], 1, m["_Z17k_fake_ws_mathfnv"])

        if not shutil.which("docker"):
            self.skipTest("Docker unavailable — live Faial template-prune half not executed")

        # (B) Faial: uninstantiated template with NonTypeTemplateParmDecl (like common_defs.cuh:417 kGuInterleaved)
        #     must NOT crash faial-cost, while instantiated template + device template helper remain analyzed.
        tmpl_cu = self.td / "uninst_tmpl.cu"
        tmpl_cu.write_text(
            """\
template <bool kGuInterleaved>
__global__ void k_uninst_header_helper(int* out, int n) {
    int i = threadIdx.x;
    if (i < n) {
        int idx = kGuInterleaved ? (i * 2) : i;
        out[idx] = i;
    }
}
template <int N>
__device__ __forceinline__ int d_add_n(int x) { return x + N; }

template <int N>
__global__ void k_inst_kernel(int* out) {
    __shared__ int sm[N];
    int t = threadIdx.x;
    sm[t] = d_add_n<N>(t);
    __syncthreads();
    out[t] = sm[t];
}
template __global__ void k_inst_kernel<32>(int*);

__global__ void k_plain_zero_bc(int* out) {
    __shared__ int sm[32];
    int t = threadIdx.x;
    sm[t] = t;
    __syncthreads();
    out[t] = sm[t];
}
""",
            encoding="utf-8",
        )
        out_tmpl = self.td / "faial_tmpl.json"
        r_tmpl = run_diag(
            "faial", str(tmpl_cu), "--mode", "all", "-b", "32", "--strict-cost",
            "--out", str(out_tmpl), check=False,
        )
        self.assertEqual(r_tmpl.returncode, 0, f"faial failed on uninstantiated template:\n{r_tmpl.stdout}\n{r_tmpl.stderr}")
        d_tmpl = json.loads(out_tmpl.read_text(encoding="utf-8"))
        self.assertTrue(d_tmpl["passed"], d_tmpl)
        self.assertEqual(d_tmpl["drf"]["verdict"], "PASS")
        self.assertEqual(d_tmpl["cost"]["bc"]["verdict"], "PASS")
        self.assertIn("k_inst_kernel<32>", d_tmpl["kernels_analyzed"])
        self.assertIn("k_plain_zero_bc", d_tmpl["kernels_analyzed"])
        self.assertFalse(any("k_uninst_header_helper" in k for k in d_tmpl["kernels_analyzed"]))

        # (C) Faial symbolic non-zero BC: default mode MUST exit 2 (`EXIT 2 [FAIAL_COST_WARNINGS]`),
        #     `--allow-cost-warnings` exits 0, and `--strict-cost` fails closed (exit 1, NONZERO_COST).
        sym_bc_cu = self.td / "sym_bc.cu"
        sym_bc_cu.write_text(
            """\
__global__ void k_zero_bc(int* out) {
    __shared__ int sm[32];
    int t = threadIdx.x;
    sm[t] = t;
    __syncthreads();
    out[t] = sm[t];
}
__global__ void k_sym_bc(int* out, int n) {
    __shared__ int sm[128];
    int t = threadIdx.x;
    int acc = 0;
    for (int i = 0; i < n; ++i) {
        acc += sm[t * 2];
    }
    out[t] = acc;
}
""",
            encoding="utf-8",
        )
        out_sym_soft = self.td / "faial_sym_soft.json"
        r_soft = run_diag("faial", str(sym_bc_cu), "--mode", "bc", "-b", "32", "--out", str(out_sym_soft), check=False)
        self.assertEqual(r_soft.returncode, 2, r_soft.stdout + "\n" + r_soft.stderr)
        self.assertIn("EXIT 2 [FAIAL_COST_WARNINGS]", r_soft.stdout)
        d_soft = json.loads(out_sym_soft.read_text(encoding="utf-8"))
        self.assertGreaterEqual(d_soft["cost"]["bc"].get("symbolic_nonzero_count", 0), 1, d_soft["cost"]["bc"])
        self.assertGreaterEqual(d_soft.get("cost_warning_count", 0), 1, d_soft)
        self.assertIn("symbolic(", r_soft.stdout)

        r_allow = run_diag("faial", str(sym_bc_cu), "--mode", "bc", "-b", "32", "--allow-cost-warnings", check=False)
        self.assertEqual(r_allow.returncode, 0, r_allow.stdout + "\n" + r_allow.stderr)

        out_sym_strict = self.td / "faial_sym_strict.json"
        r_strict = run_diag(
            "faial", str(sym_bc_cu), "--mode", "bc", "-b", "32", "--strict-cost",
            "--out", str(out_sym_strict), check=False,
        )
        self.assertEqual(r_strict.returncode, 1, f"--strict-cost must exit 1 on symbolic BC!\n{r_strict.stdout}")
        d_strict = json.loads(out_sym_strict.read_text(encoding="utf-8"))
        self.assertFalse(d_strict["passed"])
        self.assertEqual(d_strict["cost"]["bc"]["verdict"], "NONZERO_COST")

    # 46. Faial DRF race witness formatting (file:line, t1 vs t2, [CIDD] hint) & no spurious QF_BV warning on decided race
    def test_46_faial_drf_race_witness_formatting_and_qfbv_note_on_decided_race(self) -> None:
        if not shutil.which("docker"):
            self.skipTest("docker not available")

        # (A) Real SMEM race: stdout must show filename:line and t1 vs t2 (not opaque `k: racy`)
        racy_cu = self.td / "real_smem_race.cu"
        racy_cu.write_text(
            """\
__global__ void k_real_race(int* out) {
    __shared__ int sm[32];
    int t = threadIdx.x;
    sm[t] = t;
    out[t] = sm[(t + 1) & 31];
}
""",
            encoding="utf-8",
        )
        out_real = self.td / "faial_real_race.json"
        r_real = run_diag("faial", str(racy_cu), "--mode", "drf", "-b", "32", "--out", str(out_real), check=False)
        self.assertNotEqual(r_real.returncode, 0)
        self.assertIn("real_smem_race.cu:", r_real.stdout)
        self.assertIn("t1=", r_real.stdout)
        self.assertIn("t2=", r_real.stdout)
        self.assertNotIn("FAIAL_DRF_WARNING: WARNING: arithmetic solver", r_real.stdout)

        # (B) CIDD data-dependent scatter with `<<` + `__ballot_sync`/`__popc`:
        #     must fail closed as RACE, surface [CIDD] + file:line + --array/sanitize hint,
        #     and downgrade decided Z3 QF_BV fallback warning into notes (not a 2nd [FAIL]!).
        cidd_cu = self.td / "cidd_scatter.cu"
        cidd_cu.write_text(
            """\
__global__ void k_cidd_scatter(const int* flags, int* dst) {
    int lane = threadIdx.x & 31;
    unsigned mask = (1u << lane) - 1u;
    int keep = flags[threadIdx.x] > 0;
    unsigned km = __ballot_sync(0xFFFFFFFFu, keep);
    int off = __popc(km & mask);
    if (keep) dst[off] = threadIdx.x;
}
""",
            encoding="utf-8",
        )
        out_cidd = self.td / "faial_cidd.json"
        r_cidd = run_diag("faial", str(cidd_cu), "--mode", "drf", "-b", "32", "--out", str(out_cidd), check=False)
        self.assertNotEqual(r_cidd.returncode, 0)
        d_cidd = json.loads(out_cidd.read_text(encoding="utf-8"))
        self.assertEqual(d_cidd["drf"]["verdict"], "RACE")
        self.assertIn("[CIDD]", r_cidd.stdout)
        self.assertIn("cidd_scatter.cu:7", r_cidd.stdout)
        self.assertIn("--array", r_cidd.stdout)
        self.assertEqual(d_cidd["drf"]["warnings"], [], f"Spurious QF_BV warning on decided race: {d_cidd['drf']['warnings']}")
        self.assertNotIn("FAIAL_DRF_WARNING", r_cidd.stdout)
        self.assertGreaterEqual(len(d_cidd["drf"].get("race_witnesses") or []), 1)

    # 47. Faial constexpr folder must NEVER fold LambdaExpr capture inits or shadow local/param vars with global constexpr
    def test_47_faial_fold_preserves_lambda_captures_and_local_params(self) -> None:
        import sys as _sys
        _sys.path.insert(0, str(DIAG.parent))
        from gpu_diag_lib import faial_tool

        # (A) Unit AST test: global constexpr `b = 16` must NOT shadow local ParmVarDecl `b` (different id)
        ast = {
            "kind": "TranslationUnitDecl",
            "inner": [
                {
                    "id": "0x100",
                    "kind": "VarDecl",
                    "name": "b",
                    "constexpr": True,
                    "type": {"qualType": "const int"},
                    "inner": [{"kind": "IntegerLiteral", "type": {"qualType": "int"}, "value": "16"}],
                },
                {
                    "id": "0x200",
                    "kind": "FunctionDecl",
                    "name": "k_shadow",
                    "inner": [
                        {"kind": "CUDAGlobalAttr"},
                        {"id": "0x201", "kind": "ParmVarDecl", "name": "b", "type": {"qualType": "int"}},
                        {
                            "kind": "CompoundStmt",
                            "inner": [
                                {
                                    "kind": "LambdaExpr",
                                    "inner": [
                                        {"kind": "CXXRecordDecl", "name": ""},
                                        # Capture init of global constexpr `b` AND local param `b`: neither may be folded!
                                        {"kind": "DeclRefExpr", "type": {"qualType": "const int"}, "referencedDecl": {"id": "0x100", "kind": "VarDecl", "name": "b"}},
                                        {"kind": "DeclRefExpr", "type": {"qualType": "int"}, "referencedDecl": {"id": "0x201", "kind": "ParmVarDecl", "name": "b"}},
                                        {
                                            "kind": "CompoundStmt",
                                            "inner": [
                                                # Inside lambda body: real constexpr 0x100 SHOULD fold, local param 0x201 MUST NOT fold!
                                                {"kind": "DeclRefExpr", "type": {"qualType": "const int"}, "referencedDecl": {"id": "0x100", "kind": "VarDecl", "name": "b"}},
                                                {"kind": "DeclRefExpr", "type": {"qualType": "int"}, "referencedDecl": {"id": "0x201", "kind": "ParmVarDecl", "name": "b"}},
                                            ],
                                        },
                                    ],
                                }
                            ],
                        },
                    ],
                },
            ],
        }
        folded, _ = faial_tool.fold_cu_to_json_ast(ast, fold_constexpr=True)
        lam = folded["inner"][1]["inner"][2]["inner"][0]
        self.assertEqual(lam["inner"][1]["kind"], "DeclRefExpr", "LambdaExpr capture init of constexpr must stay DeclRefExpr")
        self.assertEqual(lam["inner"][2]["kind"], "DeclRefExpr", "LambdaExpr capture init of ParmVarDecl must stay DeclRefExpr")
        body = lam["inner"][3]["inner"]
        self.assertEqual(body[0]["kind"], "IntegerLiteral", "Real constexpr inside lambda body should fold")
        self.assertEqual(body[0]["value"], "16")
        self.assertEqual(body[1]["kind"], "DeclRefExpr", "Local ParmVarDecl shadowed by global constexpr name MUST NOT fold!")

        if not shutil.which("docker"):
            self.skipTest("Docker unavailable — live Faial template-prune half not executed")

        # (B) Live faial-drf on CUDA kernel with global constexpr `b = 16` + lambda capturing local `b` & constexpr `kPad`
        lam_cu = self.td / "lambda_capture.cu"
        lam_cu.write_text(
            """\
static constexpr int b = 16;
__global__ void k_lambda_clean(int* out, int n) {
    const int kPad = 4;
    const int tile = blockIdx.x;
    auto calc = [&](int idx) -> int {
        return tile * 32 + idx + kPad + b;
    };
    int t = threadIdx.x;
    if (t < n) out[tile * 32 + t] = calc(t);
}
""",
            encoding="utf-8",
        )
        out_lam = self.td / "faial_lam.json"
        r_lam = run_diag("faial", str(lam_cu), "--mode", "drf", "-b", "32", "--out", str(out_lam), check=False)
        self.assertEqual(r_lam.returncode, 0, f"faial crashed on LambdaExpr capture init:\n{r_lam.stdout}\n{r_lam.stderr}")
        d_lam = json.loads(out_lam.read_text(encoding="utf-8"))
        self.assertTrue(d_lam["passed"], d_lam)
        self.assertEqual(d_lam["drf"]["verdict"], "PASS")

        # (C) --kernel filtering on instantiated template must work with BOTH base name (`k_tlam`) and `k_tlam<32>`
        tlam_cu = self.td / "tmpl_lambda_filter.cu"
        tlam_cu.write_text(
            """\
__global__ void k_other_noise(int* a) { a[threadIdx.x] = 1; }
template <int N>
__global__ void k_tlam(int* out) {
    __shared__ int sm[N];
    auto val = [&](int i) -> int { return i + 1; };
    sm[threadIdx.x] = val(threadIdx.x);
    __syncthreads();
    out[threadIdx.x] = sm[threadIdx.x];
}
template __global__ void k_tlam<32>(int*);
""",
            encoding="utf-8",
        )
        for kspec in ("k_tlam", "k_tlam<32>"):
            out_tk = self.td / f"faial_tk_{kspec.replace('<','_').replace('>','')}.json"
            r_tk = run_diag("faial", str(tlam_cu), "--mode", "drf", "-b", "32", "--kernel", kspec, "--out", str(out_tk), check=False)
            self.assertEqual(r_tk.returncode, 0, f"--kernel {kspec} failed:\n{r_tk.stdout}\n{r_tk.stderr}")
            d_tk = json.loads(out_tk.read_text(encoding="utf-8"))
            self.assertEqual(d_tk["drf"]["verdict"], "PASS")
            self.assertEqual(d_tk["kernels_analyzed"], ["k_tlam<32>"])

    def test_54_faial_profiler_and_nvtx_shims_live(self) -> None:
        # Regression (session 1418706c step 1546):
        # CUDA files including <cuda_profiler_api.h>, <nvToolsExt.h>, <nvtx3/nvToolsExt.h>
        # must parse cleanly through cu-to-json and pass faial --mode drf (0 parse errors).
        from gpu_diag_lib.docker_tool import docker_daemon_ready
        if not docker_daemon_ready()[0]:
            self.skipTest("Docker daemon unavailable")
        cu = self.td / "k_profiler_nvtx_shim.cu"
        cu.write_text(
            """
#include <cuda_runtime.h>
#include <cuda_profiler_api.h>
#include <nvToolsExt.h>
#include <nvtx3/nvToolsExt.h>
#include <stdint.h>

__global__ void k_prof_shim_ok(const int32_t* a, int32_t* b, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) b[i] = a[i] + 1;
}

static inline void host_prof_wrap() {
    cudaProfilerStart();
    nvtxRangePushA("step");
    nvtxRangePop();
    cudaProfilerStop();
}
""",
            encoding="utf-8",
        )
        out_j = self.td / "fa_prof_54.json"
        r = run_diag("faial", str(cu), "--mode", "drf", "-b", "128", "--json-out", str(out_j))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        d = json.loads(out_j.read_text(encoding="utf-8"))
        self.assertTrue(d["passed"], f"faial failed with profiler/nvtx headers: {d['failures']}")
        self.assertIn("k_prof_shim_ok", d["kernels_analyzed"])

    def test_58_faial_cost_undefined_var_fails_cleanly_with_p_hint(self) -> None:
        # Contract (SKILL.md Step 3.3 + faial-cost runtime param regression):
        # `faial --mode ua` on a kernel indexing global memory by a runtime parameter `M_stride` MUST fail
        # closed (rc=1, NO NameError/Traceback), emit `FAIAL_COST_UA_WARNING`, attach an actionable
        # `-p M_stride=<val>` hint in `notes` AND print `[NOTE]` in default CLI output; re-running with
        # `-p M_stride=16` MUST pass!
        from gpu_diag_lib.docker_tool import docker_daemon_ready
        if not docker_daemon_ready()[0]:
            self.skipTest("Docker daemon unavailable")

        cu = self.td / "k_runtime_stride.cu"
        cu.write_text(
            "#include <cuda_runtime.h>\n"
            "__global__ void k_strided_store(int* out, int M_stride) {\n"
            "    int tid = threadIdx.x;\n"
            "    int idx = (16 * (tid >> 7) + 4 * ((tid & 127) >> 5)) * M_stride + (tid & 31);\n"
            "    out[idx] = tid;\n"
            "}\n",
            encoding="utf-8",
        )
        out_fail = self.td / "fa_ua_undef.json"
        r_fail = run_diag("faial", str(cu), "--mode", "ua", "-b", "256", "--out", str(out_fail), check=False)
        self.assertEqual(r_fail.returncode, 1, f"Expected rc=1 on undefined M_stride, got {r_fail.returncode}\n{r_fail.stdout}\n{r_fail.stderr}")
        self.assertNotIn("Traceback", r_fail.stderr)
        self.assertNotIn("NameError", r_fail.stderr)
        self.assertIn("[NOTE]", r_fail.stdout)
        self.assertIn("-p M_stride=128", r_fail.stdout)
        d_fail = json.loads(out_fail.read_text(encoding="utf-8"))
        self.assertFalse(d_fail["passed"])
        self.assertTrue(any("FAIAL_COST_UA_WARNING" in f for f in d_fail["failures"]), d_fail["failures"])
        self.assertTrue(any("-p M_stride=128" in n for n in d_fail["notes"]), f"Missing -p hint in notes: {d_fail['notes']}")

        out_ok = self.td / "fa_ua_ok.json"
        r_ok = run_diag("faial", str(cu), "--mode", "ua", "-b", "256", "-p", "M_stride=16", "--out", str(out_ok))
        self.assertEqual(r_ok.returncode, 0, r_ok.stdout + r_ok.stderr)
        d_ok = json.loads(out_ok.read_text(encoding="utf-8"))
        self.assertTrue(d_ok["passed"], f"Expected PASS with -p M_stride=16: {d_ok['failures']}")

    def test_59_faial_abs_source_nonparam_cost_notes_and_error_summary(self) -> None:
        # Contract (session f59458b7 regression fixes):
        # 1) `_summarize_faial_error` must never emit a truncated `: 41` tail when stderr has a real error message.
        # 2) Passing a relative `.cu` path to `gpu_diag.py faial` must record the canonical absolute `source` path
        #    (prevents phantom cwd-prefixed keys in guard ledgers).
        # 3) On a kernel with `DRF: PASS` and `COST[bc]: PASS` whose only `could not simulate cost` warnings are
        #    on non-parameter variables (data-dependent DRAM load `@AccessState*` or bit-shift loop var `s`),
        #    `faial --mode all` must downgrade those to `[NOTE]` (NOT emit bogus `-p s=<val>` or hard FAIL).
        sys.path.insert(0, str(DIAG.parent))
        from gpu_diag_lib.faial_tool import _summarize_faial_error

        noisy_rc122 = (
            "Fatal error: exception Failure(\"Unsupported inline assembly in PTX block\")\n"
            "Raised at Stdlib.failwith in file \"stdlib.ml\", line 29, characters 17-33\n"
            ": 41\n"
        )
        msg = _summarize_faial_error(noisy_rc122, [], [])
        self.assertIn("Unsupported inline assembly", msg)
        self.assertNotEqual(msg.strip(), ": 41")

        from gpu_diag_lib.docker_tool import docker_daemon_ready
        if not docker_daemon_ready()[0]:
            self.skipTest("Docker daemon unavailable")

        sub = self.td / "src" / "sub"
        sub.mkdir(parents=True)
        cu = sub / "k_bitshift_lut.cu"
        cu.write_text(
            "#include <cuda_runtime.h>\n"
            "__global__ void k_bitshift_lut(const unsigned int* __restrict__ codes, int* __restrict__ out) {\n"
            "    __shared__ int sm[256];\n"
            "    int tid = threadIdx.x;\n"
            "    sm[tid] = tid;\n"
            "    __syncthreads();\n"
            "    int acc = 0;\n"
            "    for (int s = 1; s < 32; s <<= 1) {\n"
            "        acc += sm[(tid & ~(s - 1)) * 2 + (tid & (s - 1))];\n"
            "    }\n"
            "    unsigned int c = codes[tid] & 255u;\n"
            "    out[tid] = acc + sm[c];\n"
            "}\n",
            encoding="utf-8",
        )
        out_j = self.td / "fa_rel.json"
        r = subprocess.run(
            [sys.executable, str(DIAG), "faial", "src/sub/k_bitshift_lut.cu", "--mode", "all", "-b", "128", "--out", str(out_j)],
            cwd=str(self.td),
            capture_output=True,
            text=True,
        )
        self.assertEqual(r.returncode, 0, f"Expected PASS on non-param bitshift/LUT cost warnings:\n{r.stdout}\n{r.stderr}")
        d = json.loads(out_j.read_text(encoding="utf-8"))
        self.assertEqual(d["source"], str(cu.resolve()), "faial must emit canonical absolute source path")
        self.assertIn(str(cu.resolve()), r.stdout)
        self.assertTrue(d["passed"], d["failures"])
        # Must NOT emit bogus `-p s=<val>` for a local loop variable
        self.assertFalse(any("-p s" in n for n in d["notes"]), f"Bogus -p hint for local var: {d['notes']}")
        self.assertTrue(any("ncu" in n.lower() or "non-param" in n.lower() or "data-dependent" in n.lower() for n in d["notes"]), d["notes"])

    def test_61_faial_rejected_kernel_reported_and_distinct_from_missing_instantiate(self) -> None:
        # Contract (session 3d312ce2 regression on k_flash_attn_imma_l2i8_t):
        # 1) When `faial-drf --json` puts a kernel into `rejected` (e.g. `undefined-kernel` via an undefined callee),
        #    `gpu_diag.py faial` MUST fail-closed with `verdict == "REJECTED"`, emit `FAIAL_DRF_REJECTED` naming the
        #    kernel + callee path + sanitize hint, and MUST NOT emit the misleading `pass --instantiate` message.
        # 2) Partial rejection (1 clean kernel + 1 rejected kernel in the same file) MUST ALSO fail-closed (never silently PASS).
        # 3) A truly uninstantiated template `.cuh` (0 concrete `__global__` kernels in AST) MUST STILL report `EMPTY_KERNELS`
        #    with the `--instantiate` hint.
        from gpu_diag_lib.docker_tool import docker_daemon_ready
        if not docker_daemon_ready()[0]:
            self.skipTest("Docker daemon unavailable")

        # Case 1: Only rejected kernel (`kernels: []`, `rejected: [...]`)
        cu_rej = self.td / "k_rejected_only.cu"
        cu_rej.write_text(
            "#include <cuda_runtime.h>\n"
            "__device__ void ext_touch(float* s, int i);\n"
            "__global__ void k_ext(const float* in, float* out) {\n"
            "    __shared__ float sm[32];\n"
            "    int i = threadIdx.x;\n"
            "    sm[i] = in[i];\n"
            "    __syncthreads();\n"
            "    ext_touch(sm, i);\n"
            "    out[i] = sm[i];\n"
            "}\n",
            encoding="utf-8",
        )
        out_rej = self.td / "fa_rej.json"
        r1 = run_diag("faial", str(cu_rej), "--mode", "drf", "-b", "32", "--out", str(out_rej), check=False)
        d1 = json.loads(out_rej.read_text(encoding="utf-8"))
        self.assertEqual(r1.returncode, 1, f"Expected exit 1 on rejected kernel:\n{r1.stdout}\n{r1.stderr}")
        self.assertFalse(d1["passed"])
        self.assertEqual(d1["drf"]["verdict"], "REJECTED", d1["drf"])
        self.assertTrue(d1["drf"].get("rejected"), f"Expected structured rejected list: {d1['drf']}")
        self.assertTrue(any("FAIAL_DRF_REJECTED" in f and "k_ext" in f and "ext_touch" in f for f in d1["failures"]), d1["failures"])
        self.assertFalse(any("--instantiate" in f for f in d1["failures"]), d1["failures"])
        self.assertTrue(any("sanitize" in f for f in d1["failures"]), d1["failures"])

        # Case 2: Partial rejection (1 clean kernel + 1 rejected kernel) MUST fail-closed (never silent PASS!)
        cu_mix = self.td / "k_mixed_rejected.cu"
        cu_mix.write_text(
            "#include <cuda_runtime.h>\n"
            "__device__ void ext_touch(float* s, int i);\n"
            "__global__ void k_clean(const float* in, float* out) {\n"
            "    int i = threadIdx.x;\n"
            "    out[i] = in[i];\n"
            "}\n"
            "__global__ void k_ext2(const float* in, float* out) {\n"
            "    __shared__ float sm[32];\n"
            "    int i = threadIdx.x;\n"
            "    sm[i] = in[i];\n"
            "    __syncthreads();\n"
            "    ext_touch(sm, i);\n"
            "    out[i] = sm[i];\n"
            "}\n",
            encoding="utf-8",
        )
        out_mix = self.td / "fa_mix.json"
        r2 = run_diag("faial", str(cu_mix), "--mode", "drf", "-b", "32", "--out", str(out_mix), check=False)
        d2 = json.loads(out_mix.read_text(encoding="utf-8"))
        self.assertEqual(r2.returncode, 1, f"Partial rejected kernel MUST fail-closed:\n{r2.stdout}")
        self.assertFalse(d2["passed"])
        self.assertEqual(d2["drf"]["verdict"], "REJECTED", d2["drf"])
        self.assertIn("k_clean", d2["drf"]["kernels"])
        self.assertTrue(any("FAIAL_DRF_REJECTED" in f and "k_ext2" in f for f in d2["failures"]), d2["failures"])

        # Case 3: Truly uninstantiated `.cuh` template STILL emits EMPTY_KERNELS + `--instantiate` hint
        cuh_tpl = self.td / "k_uninst_tpl.cuh"
        cuh_tpl.write_text(
            "#include <cuda_runtime.h>\n"
            "template <int N>\n"
            "__global__ void k_tpl_only(const int* in, int* out) {\n"
            "    __shared__ int sm[N];\n"
            "    int i = threadIdx.x;\n"
            "    if (i < N) { sm[i] = in[i]; __syncthreads(); out[i] = sm[i]; }\n"
            "}\n",
            encoding="utf-8",
        )
        out_tpl = self.td / "fa_tpl.json"
        r3 = run_diag("faial", str(cuh_tpl), "--mode", "drf", "-b", "32", "--out", str(out_tpl), check=False)
        d3 = json.loads(out_tpl.read_text(encoding="utf-8"))
        self.assertEqual(r3.returncode, 1)
        self.assertEqual(d3["drf"]["verdict"], "EMPTY_KERNELS", d3["drf"])
        self.assertTrue(any("--instantiate" in f for f in d3["failures"]), d3["failures"])

    def test_82_tier1_sync_hygiene_and_guard_rules(self) -> None:
        """Tier 1 SYNC-01..07 guards in hygiene_tool.py and expanded async/grid sync trigger in agy_triage_guard.py."""
        from gpu_diag_lib import hygiene_tool  # noqa: PLC0415

        bad_cu = self.td / "sync_bad.cu"
        bad_cu.write_text(
            "__global__ void k_bad(volatile int* __restrict__ flag, uint64_t* mbar, int* out) {\n"
            "    int v = __shfl_xor(threadIdx.x, 1);\n"
            "    int w = __shfl_xor_sync(__activemask(), v, 2);\n"
            "    asm(\"bar.sync 0;\");\n"
            "    asm volatile(\"bar.sync 1, 2048;\" ::: \"memory\");\n"
            "    // wait for barrier completion (comment 'for' must NOT silence SYNC-05!)\n"
            "    int p = 0;\n"
            "    asm volatile(\"mbarrier.try_wait.parity.shared::cta.b64 %0, [%1], 0;\" : \"=r\"(p) : \"r\"(0) : \"memory\");\n"
            "    while (*flag == 0) {}\n"
            "    this_grid().sync();\n"
            "    out[threadIdx.x] = w + p;\n"
            "}\n",
            encoding="utf-8",
        )
        rep_bad = hygiene_tool.run_hygiene([bad_cu], check_duplicates=False, check_dead_helpers=False)
        self.assertFalse(rep_bad["passed"])
        rules = {v["rule"] for v in rep_bad["violations"]}
        for expected_rule in (
            "SYNC-01_INLINE_PTX_NO_VOLATILE_OR_MEM_CLOBBER",
            "SYNC-02_LEGACY_UNSYNCED_WARP_OP",
            "SYNC-03_ACTIVEMASK_IN_COLLECTIVE",
            "SYNC-04_NAMED_BAR_COUNT_EXCEEDS_CTA",
            "SYNC-05_MBARRIER_TRY_WAIT_NO_LOOP",
            "SYNC-06_VOLATILE_FLAG_SPIN",
            "SYNC-07_GRID_SYNC_WITHOUT_COOP_CHECK",
        ):
            self.assertIn(expected_rule, rules, f"Missing expected sync rule {expected_rule}; got {sorted(rules)}")

        # Also verify sync_tool IR warp-uniformity soundness fixes (lshr \b%, ule 32 vs 31, warp+lane taint)
        from gpu_diag_lib import sync_tool  # noqa: PLC0415
        defs = {
            "%tid": "call i32 @llvm.nvvm.read.ptx.sreg.tid.x()",
            "%lane": "and i32 %tid, 31",
            "%w": "lshr i32 %tid, 5",
            "%w_bad": "add i32 %w, %lane",
            "%c_bad32": "icmp ule i32 %tid, 32",
            "%c_ok31": "icmp ule i32 %tid, 31",
        }
        div_vals = {"%tid", "%lane", "%w", "%w_bad", "%c_bad32", "%c_ok31"}
        t_regs, w_regs = sync_tool._build_warp_uniform_sets(defs, div_vals)
        self.assertIn("%w", w_regs, "lshr i32 %tid, 5 must be recognized as warp-uniform")
        self.assertNotIn("%w_bad", w_regs, "warp + lane must NOT be classified warp-uniform")
        self.assertFalse(sync_tool._is_branch_warp_uniform("br i1 %c_bad32, label %t, label %f", defs, div_vals, t_regs, w_regs))
        self.assertTrue(sync_tool._is_branch_warp_uniform("br i1 %c_ok31, label %t, label %f", defs, div_vals, t_regs, w_regs))

        good_cu = self.td / "sync_good.cu"
        good_cu.write_text(
            "__global__ void k_good(int* flag, int* out) {\n"
            "    int v = __shfl_xor_sync(0xFFFFFFFFu, threadIdx.x, 1);\n"
            "    asm volatile(\"barrier.sync 1, 64;\" ::: \"memory\");\n"
            "    asm volatile(\"bar.arrive 2, 64;\" ::: \"memory\");\n"
            "    asm volatile(\n"
            "        \"{\\n\"\n"
            "        \"  .reg .pred p;\\n\"\n"
            "        \"wait_loop:\\n\"\n"
            "        \"  mbarrier.try_wait.parity.shared::cta.b64 p, [%0], 0;\\n\"\n"
            "        \"  @!p bra wait_loop;\\n\"\n"
            "        \"}\\n\" :: \"r\"(0) : \"memory\");\n"
            "    cuda::atomic_ref<int, cuda::thread_scope_device> af(*flag);\n"
            "    while (af.load(cuda::memory_order_relaxed) == 0) {}\n"
            "    this_grid().sync();\n"
            "    out[threadIdx.x] = v;\n"
            "}\n"
            "void launch() { cudaLaunchCooperativeKernel((void*)k_good, 1, 64, nullptr, 0, 0); }\n",
            encoding="utf-8",
        )
        rep_good = hygiene_tool.run_hygiene([good_cu], check_duplicates=False, check_dead_helpers=False)
        self.assertTrue(rep_good["passed"], f"Clean sync file failed hygiene: {rep_good['violations']}")
        self.assertEqual(rep_good["summary"]["sync_hazards"], 0, rep_good["violations"])

        # Expanded agy_triage_guard.py trigger: async/fence file WITHOUT __shared__ still triggers sync guard
        import agy_triage_guard  # noqa: PLC0415

        async_only = self.td / "fence_only.cu"
        async_only.write_text("__global__ void k(int* a) { a[0] = 1; __threadfence(); }\n", encoding="utf-8")
        self.assertTrue(agy_triage_guard._file_has_shared_and_sync(str(async_only)))
        plain_only = self.td / "plain_only.cu"
        plain_only.write_text("__global__ void k(int* a) { a[threadIdx.x] = 1; }\n", encoding="utf-8")
        self.assertFalse(agy_triage_guard._file_has_shared_and_sync(str(plain_only)))

    def test_83_tier2_llvm_uniformity_sync_check(self) -> None:
        """Tier 2 `gpu_diag.py sync-check` (Clang LLVM SSA CFG) catches CTA divergence & early return with 0 FP on warp-uniform shfl and switch-unreachable loops."""
        if not shutil.which("clang"):
            self.skipTest("clang unavailable for LLVM SSA sync-check test")
        cu = self.td / "sync_unif_cases.cu"
        cu.write_text(
            "__global__ void k_ok(int* out, int n) {\n"
            "    __shared__ int sm[32];\n"
            "    int tid = threadIdx.x;\n"
            "    if (n > 0) {\n"
            "        sm[tid] = tid;\n"
            "        __syncthreads();\n"
            "        out[tid] = sm[tid ^ 1];\n"
            "    }\n"
            "}\n"
            "__global__ void k_div_branch(int* out, int n) {\n"
            "    __shared__ int sm[32];\n"
            "    int tid = threadIdx.x;\n"
            "    if (tid < n) {\n"
            "        sm[tid] = tid;\n"
            "        __syncthreads();\n"
            "        out[tid] = sm[tid ^ 1];\n"
            "    }\n"
            "}\n"
            "__global__ void k_early_ret(int* out, int n) {\n"
            "    __shared__ int sm[32];\n"
            "    int tid = threadIdx.x;\n"
            "    if (tid >= n) return;\n"
            "    sm[tid] = tid;\n"
            "    __syncthreads();\n"
            "    out[tid] = sm[tid ^ 1];\n"
            "}\n"
            "__global__ void k_warp_uniform_shfl_ok(int* out) {\n"
            "    int tid = threadIdx.x;\n"
            "    int v = tid;\n"
            "    if ((tid >> 5) == 0) {\n"
            "        v = __shfl_xor_sync(0xFFFFFFFFu, v, 1);\n"
            "    }\n"
            "    out[tid] = v;\n"
            "}\n"
            "__global__ void k_shfl_nonuniform_warn(int* out, int n) {\n"
            "    int tid = threadIdx.x;\n"
            "    int v = tid;\n"
            "    if (tid < n) {\n"
            "        v = __shfl_xor_sync(0xFFFFFFFFu, v, 1);\n"
            "    }\n"
            "    out[tid] = v;\n"
            "}\n"
            "__global__ void k_uniform_loop_with_div_if_ok(int* out, int n, int m) {\n"
            "    __shared__ int sm[32];\n"
            "    int tid = threadIdx.x;\n"
            "    for (int i = 0; i < n; ++i) {\n"
            "        if (tid < m) sm[tid] = i;\n"
            "        __syncthreads();\n"
            "        switch (tid & 1) {\n"
            "            case 0: sm[tid] += 1; break;\n"
            "            case 1: sm[tid] += 2; break;\n"
            "            default: __builtin_unreachable();\n"
            "        }\n"
            "        __syncthreads();\n"
            "        if (tid < m) out[tid] += sm[tid ^ 1];\n"
            "    }\n"
            "}\n",
            encoding="utf-8",
        )
        out_j = self.td / "diag_sync.json"
        r = run_diag("sync-check", str(cu), "--out", str(out_j), check=False)
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        d = json.loads(out_j.read_text(encoding="utf-8"))
        self.assertFalse(d["passed"])
        self.assertEqual(d["cta_barrier_divergence_count"], 2, d["findings"])
        by_fn = {f["function"].split("(")[0]: f for f in d["functions"]}
        self.assertEqual(by_fn["k_ok"]["cta_barrier_divergences"], 0)
        self.assertEqual(by_fn["k_uniform_loop_with_div_if_ok"]["cta_barrier_divergences"], 0)
        self.assertEqual(by_fn["k_div_branch"]["cta_barrier_divergences"], 1)
        self.assertEqual(by_fn["k_early_ret"]["cta_barrier_divergences"], 1)
        self.assertEqual(by_fn["k_warp_uniform_shfl_ok"]["cta_barrier_divergences"], 0)
        self.assertEqual(by_fn["k_warp_uniform_shfl_ok"]["warp_collective_warnings"], 0)
        self.assertEqual(by_fn["k_shfl_nonuniform_warn"]["warp_collective_warnings"], 1)

        # Clean kernels pass with exit 0; `--strict-warp` fails on k_shfl_nonuniform_warn
        r_ok = run_diag("sync-check", str(cu), "--kernel", "k_ok|k_warp_uniform_shfl_ok|k_uniform_loop_with_div_if_ok")
        self.assertEqual(r_ok.returncode, 0, r_ok.stdout + r_ok.stderr)
        r_sw = run_diag("sync-check", str(cu), "--kernel", "k_shfl_nonuniform_warn", "--strict-warp", check=False)
        self.assertEqual(r_sw.returncode, 1, r_sw.stdout + r_sw.stderr)
        r_show = run_diag("show", str(out_j), "--full")
        self.assertEqual(r_show.returncode, 0, r_show.stdout + r_show.stderr)
        self.assertIn("BARRIER_DIVERGENCE_CTA", r_show.stdout)

    def test_85_faial_exact_bc_ua_vector_smem_cidd_and_exit2(self) -> None:
        """Faial catches exact BC>0 and UA>=2x over-fetch via EXIT 2 (and exit 1 under --strict-cost),
        models pure 16B/8B uint4/uint2 SMEM at hardware quarter/half-warp width (0 false BC), avoids P13
        data-dependent LUT/--popc double-fail, and emits loop-carried mutable-state CIDD hint."""
        from gpu_diag_lib.docker_tool import docker_daemon_ready  # noqa: PLC0415
        if not docker_daemon_ready()[0]:
            self.skipTest("Docker daemon unavailable")

        # 1. Pure uint4 (16B) linear SMEM -> hardware quarter-warp (--warp-size 8) => BC=0, exit 0 even with --strict-cost!
        #    Real uint4 column conflict -> STILL caught at quarter-warp width (cost=14, exit 2 / --strict-cost exit 1)!
        cu_u4 = self.td / "k_u4_smem.cu"
        cu_u4.write_text(
            "#include <cuda_runtime.h>\n"
            "__global__ void k_u4_clean(const uint4* in, uint4* out) {\n"
            "    __shared__ uint4 sm[128];\n"
            "    int tid = threadIdx.x;\n"
            "    sm[tid] = in[tid];\n"
            "    __syncthreads();\n"
            "    out[tid] = sm[tid];\n"
            "}\n"
            "__global__ void k_u4_conflict(const uint4* in, uint4* out) {\n"
            "    __shared__ uint4 sm[32][8];\n"
            "    int tid = threadIdx.x;\n"
            "    sm[tid & 31][0] = in[tid];\n"
            "    __syncthreads();\n"
            "    out[tid] = sm[tid & 31][0];\n"
            "}\n",
            encoding="utf-8",
        )
        out_u4_ok = self.td / "u4_ok.json"
        r_u4_ok = run_diag(
            "faial", str(cu_u4), "--mode", "all", "-b", "128", "--kernel", "k_u4_clean", "--strict-cost",
            "--out", str(out_u4_ok), check=False,
        )
        self.assertEqual(r_u4_ok.returncode, 0, r_u4_ok.stdout + r_u4_ok.stderr)
        d_u4_ok = json.loads(out_u4_ok.read_text(encoding="utf-8"))
        self.assertEqual(d_u4_ok["cost"]["bc"]["max_numeric_cost"], 0, d_u4_ok["cost"]["bc"])
        self.assertEqual(d_u4_ok["cost"]["bc"]["kernels"][0].get("hardware_warp_size"), 8)

        r_u4_bad = run_diag(
            "faial", str(cu_u4), "--mode", "bc", "-b", "128", "--kernel", "k_u4_conflict", check=False,
        )
        self.assertEqual(r_u4_bad.returncode, 2, r_u4_bad.stdout + r_u4_bad.stderr)
        self.assertIn("FAIAL_COST_BC_NONZERO", r_u4_bad.stdout)

        # 2. 32x uncoalesced global access -> EXIT 2 [FAIAL_COST_WARNINGS] by default, EXIT 1 with --strict-cost,
        #    while coalesced uint4/int/uint16 stay EXIT 0.
        cu_ua = self.td / "k_ua_gate.cu"
        cu_ua.write_text(
            "#include <cuda_runtime.h>\n"
            "__global__ void k_coal(const int* in, int* out) { int t = threadIdx.x; out[t] = in[t]; }\n"
            "__global__ void k_strided32(const int* in, int* out) { int t = threadIdx.x; out[t * 32] = in[t * 32]; }\n",
            encoding="utf-8",
        )
        r_coal = run_diag("faial", str(cu_ua), "--mode", "ua", "-b", "32", "--kernel", "k_coal", "--strict-cost", check=False)
        self.assertEqual(r_coal.returncode, 0, r_coal.stdout + r_coal.stderr)

        out_ua = self.td / "ua_bad.json"
        r_ua2 = run_diag("faial", str(cu_ua), "--mode", "ua", "-b", "32", "--kernel", "k_strided32", "--out", str(out_ua), check=False)
        self.assertEqual(r_ua2.returncode, 2, r_ua2.stdout + r_ua2.stderr)
        self.assertIn("FAIAL_COST_UA_UNCOALESCED", r_ua2.stdout)
        self.assertIn("EXIT 2 [FAIAL_COST_WARNINGS]", r_ua2.stdout)
        d_ua = json.loads(out_ua.read_text(encoding="utf-8"))
        self.assertEqual(d_ua["cost"]["ua"]["verdict"], "WARN_UNCOALESCED")
        self.assertGreaterEqual(d_ua["cost"]["ua"]["uncoalesced_kernels"][0]["overfetch_ratio"], 7.5)

        r_ua_strict = run_diag("faial", str(cu_ua), "--mode", "ua", "-b", "32", "--kernel", "k_strided32", "--strict-cost", check=False)
        self.assertEqual(r_ua_strict.returncode, 1, r_ua_strict.stdout + r_ua_strict.stderr)

        # 3. Data-dependent LUT read (`unknown read: in`, approximate_index=1, placeholder 31) MUST NOT false-fail
        #    even under --strict-cost (downgraded to [NOTE] -> verify via ncu sass-conflicts).
        cu_lut = self.td / "k_lut_approx.cu"
        cu_lut.write_text(
            "#include <cuda_runtime.h>\n"
            "__global__ void k_lut(const int* in, int* out) {\n"
            "    __shared__ int lut[256];\n"
            "    int tid = threadIdx.x;\n"
            "    lut[tid] = in[tid];\n"
            "    lut[tid + 128] = in[tid + 128];\n"
            "    __syncthreads();\n"
            "    int w = in[tid] & 255;\n"
            "    out[tid] = lut[w ^ (tid & 15)];\n"
            "}\n",
            encoding="utf-8",
        )
        r_lut = run_diag("faial", str(cu_lut), "--mode", "all", "-b", "128", "--strict-cost", check=False)
        self.assertEqual(r_lut.returncode, 0, r_lut.stdout + r_lut.stderr)

        # 4. Loop-carried mutable ping-pong `cur = nxt` triggers loop-carried CIDD hint (not __ballot_sync hint).
        cu_mut = self.td / "k_mut_cur.cu"
        cu_mut.write_text(
            "#include <cuda_runtime.h>\n"
            "__global__ void k_mut(const int* in, int* out, int K) {\n"
            "    __shared__ int sm[2][128];\n"
            "    int tid = threadIdx.x;\n"
            "    int cur = 0;\n"
            "    sm[0][tid] = in[tid];\n"
            "    __syncthreads();\n"
            "    int acc = 0;\n"
            "    for (int kt = 0; kt < K; ++kt) {\n"
            "        int nxt = cur ^ 1;\n"
            "        if (kt + 1 < K) sm[nxt][tid] = in[(kt + 1) * 128 + tid];\n"
            "        acc += sm[cur][(tid + 1) & 127];\n"
            "        __syncthreads();\n"
            "        cur = nxt;\n"
            "    }\n"
            "    out[tid] = acc;\n"
            "}\n",
            encoding="utf-8",
        )
        r_mut = run_diag("faial", str(cu_mut), "--mode", "drf", "-b", "128", check=False)
        self.assertEqual(r_mut.returncode, 1, r_mut.stdout + r_mut.stderr)
        self.assertIn("loop-carried mutable state", r_mut.stdout)
        self.assertIn("step & 1", r_mut.stdout)

    def test_86_faial_launch_bounds_auto_clamp_and_mixed_reverify(self) -> None:
        """Faial reads __launch_bounds__(N) from source to avoid impossible tid>=N ghost races while still catching real races at -b N."""
        from gpu_diag_lib.docker_tool import docker_daemon_ready  # noqa: PLC0415
        if not docker_daemon_ready()[0]:
            self.skipTest("Docker daemon unavailable")

        # Mixed-launch-bounds file: k_warp32 has __launch_bounds__(32) and indexes by `tid & 31`
        # (ghost race t1=32 vs t2=0 if run at -b 128, but 100% DRF at -b 32); k_cta128 runs at 128.
        cu_mix = self.td / "k_mixed_lb.cu"
        cu_mix.write_text(
            "#include <cuda_runtime.h>\n"
            "namespace ns_lb {\n"
            "__global__ __launch_bounds__(32) void k_warp32_ok(const int* in, int* out) {\n"
            "    int lane = threadIdx.x & 31;\n"
            "    out[lane] = in[lane];\n"
            "}\n"
            "}\n"
            "__global__ __launch_bounds__(128) void k_cta128_ok(const int* in, int* out) {\n"
            "    __shared__ int sm[128];\n"
            "    int tid = threadIdx.x;\n"
            "    sm[tid] = in[tid];\n"
            "    __syncthreads();\n"
            "    out[tid] = sm[tid];\n"
            "}\n",
            encoding="utf-8",
        )
        # 1) Single-kernel isolation with -b 128 auto-clamps to -b 32
        out_single = self.td / "lb_single.json"
        r_single = run_diag(
            "faial", str(cu_mix), "--mode", "all", "-b", "128", "--kernel", "k_warp32_ok", "--out", str(out_single), check=False,
        )
        self.assertEqual(r_single.returncode, 0, r_single.stdout + r_single.stderr)
        d_single = json.loads(out_single.read_text(encoding="utf-8"))
        self.assertTrue(any("Launch-bounds clamp" in n and "32" in n for n in d_single["notes"]), d_single["notes"])

        # 2) Full mixed-launch-bounds file with -b 128 re-verifies k_warp32_ok at -b 32 and PASSES
        out_mix = self.td / "lb_mix.json"
        r_mix = run_diag("faial", str(cu_mix), "--mode", "drf", "-b", "128", "--out", str(out_mix), check=False)
        self.assertEqual(r_mix.returncode, 0, r_mix.stdout + r_mix.stderr)
        d_mix = json.loads(out_mix.read_text(encoding="utf-8"))
        self.assertTrue(any("Launch-bounds re-verify" in n and "k_warp32_ok" in n for n in d_mix["notes"]), d_mix["notes"])

        # 3) A REAL race inside a __launch_bounds__(32) kernel MUST STILL FAIL CLOSED at -b 128!
        cu_real = self.td / "k_lb32_real_race.cu"
        cu_real.write_text(
            "#include <cuda_runtime.h>\n"
            "__global__ __launch_bounds__(32) void k_warp32_racy(const int* in, int* out) {\n"
            "    int lane = threadIdx.x & 15;\n"
            "    out[lane] = in[threadIdx.x];\n"
            "}\n",
            encoding="utf-8",
        )
        r_real = run_diag("faial", str(cu_real), "--mode", "drf", "-b", "128", check=False)
        self.assertEqual(r_real.returncode, 1, f"Real race inside __launch_bounds__(32) MUST fail closed!\n{r_real.stdout}")
        self.assertIn("FAIAL_DRF_RACE", r_real.stdout)

    def test_94_faial_scalar_math_builtin_memcpy_and_qualified_kernel_filter(self) -> None:
        """Faial AST lowering must handle scalar fmaxf(sm[w]) & local-register __builtin_memcpy without
        undefined-kernel rejections, match namespace-qualified `--kernel ns::sub::k_name`, and STILL
        catch real data races inside `fmaxf` arguments (soundness check)."""
        from gpu_diag_lib.docker_tool import docker_daemon_ready  # noqa: PLC0415
        if not docker_daemon_ready()[0]:
            self.skipTest("Docker daemon unavailable")

        cu = self.td / "k_math_memcpy_ns.cu"
        cu.write_text(
            "#include <cuda_runtime.h>\n"
            "#include <stdint.h>\n"
            "namespace outer { namespace inner {\n"
            "__device__ __forceinline__ uint32_t bitcast_f2u(float x) {\n"
            "    uint32_t bits = 0u;\n"
            "    __builtin_memcpy(&bits, &x, sizeof(bits));\n"
            "    return bits;\n"
            "}\n"
            "__global__ void k_clean_math(const float* in, uint32_t* out) {\n"
            "    __shared__ float sm[128];\n"
            "    int tid = threadIdx.x;\n"
            "    sm[tid] = in[tid];\n"
            "    __syncthreads();\n"
            "    float m = fmaxf(sm[tid], sm[tid ^ 1]);\n"
            "    out[tid] = bitcast_f2u(m);\n"
            "}\n"
            "__global__ void k_racy_fmaxf(const float* in, float* out) {\n"
            "    __shared__ float sm[128];\n"
            "    int tid = threadIdx.x;\n"
            "    sm[tid] = in[tid];\n"
            "    out[tid] = fmaxf(sm[tid], sm[tid ^ 1]);\n"
            "}\n"
            "} }\n",
            encoding="utf-8",
        )
        # 1) Namespace-qualified `--kernel outer::inner::k_clean_math` passes DRF + BC + UA (`kernels=1`)
        out_ok = self.td / "faial_94_ok.json"
        r_ok = run_diag(
            "faial", str(cu), "--mode", "all", "-b", "128",
            "--kernel", "outer::inner::k_clean_math", "--out", str(out_ok), check=False,
        )
        self.assertEqual(r_ok.returncode, 0, r_ok.stdout + r_ok.stderr)
        d_ok = json.loads(out_ok.read_text(encoding="utf-8"))
        self.assertEqual(len(d_ok["kernels_analyzed"]), 1, d_ok["kernels_analyzed"])

        # 2) Soundness: real race inside `fmaxf(sm[tid], sm[tid ^ 1])` MUST still fail with FAIAL_DRF_RACE
        r_race = run_diag(
            "faial", str(cu), "--mode", "drf", "-b", "128",
            "--kernel", "outer::inner::k_racy_fmaxf", check=False,
        )
        self.assertEqual(r_race.returncode, 1, f"Real race inside fmaxf MUST fail closed!\n{r_race.stdout}")
        self.assertIn("FAIAL_DRF_RACE", r_race.stdout)

    def test_96_faial_reinterpreted_uint4_cast_smem_exact_zero_and_real_conflict(self) -> None:
        """A kernel declaring `__shared__ uint32_t` and writing via `reinterpret_cast<uint4*>`
        at stride-12 uint4 (48 words) executes conflict-free in 8-lane quarter-warps (`cost == 0`
        natively via `Access.extent_bytes`), while a true `float4` +8-float padding trap reports
        exact `cost == 8` and an `extern __shared__ uint8_t` stride-8 `uint4*` reports exact `56`."""
        from gpu_diag_lib.docker_tool import docker_daemon_ready  # noqa: PLC0415
        if not docker_daemon_ready()[0]:
            self.skipTest("Docker daemon unavailable")

        cu = self.td / "k_u4_cast_smem.cu"
        cu.write_text(
            "#include <cuda_runtime.h>\n"
            "#include <stdint.h>\n"
            "__global__ void k_u4_cast_stride12(const uint4* __restrict__ in, uint32_t* __restrict__ out) {\n"
            "    __shared__ __align__(16) uint32_t sm[4 * 48];\n"
            "    int lane = threadIdx.x & 31;\n"
            "    uint4* s4 = reinterpret_cast<uint4*>(sm);\n"
            "    int t_i = lane >> 3;\n"
            "    int in_t = lane & 7;\n"
            "    s4[t_i * 12 + in_t] = in[lane];\n"
            "    __syncwarp();\n"
            "    out[lane] = sm[lane];\n"
            "}\n",
            encoding="utf-8",
        )
        out_j = self.td / "faial_96.json"
        r = run_diag(
            "faial", str(cu), "--mode", "bc", "-b", "32", "--kernel", "k_u4_cast_stride12",
            "--out", str(out_j), check=False,
        )
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        d = json.loads(out_j.read_text(encoding="utf-8"))
        self.assertEqual(d["cost"]["bc"]["max_numeric_cost"], 0, d["cost"]["bc"])
        accs = d["cost"]["bc"]["kernels"][0].get("accesses") or []
        self.assertTrue(any(a.get("access_bytes") == 16 and a.get("cost") == 0 for a in accs), accs)

        cu_trap = self.td / "k_f4_pad8_trap.cu"
        cu_trap.write_text(
            "#include <cuda_runtime.h>\n"
            "__global__ void k_f4_pad8(const float4* in, float4* out) {\n"
            "    __shared__ __align__(16) float sm[16][128 + 8];\n"
            "    int tid = threadIdx.x;\n"
            "    int r = tid & 7, c = tid >> 3;\n"
            "    reinterpret_cast<float4*>(&sm[r][c * 4])[0] = in[tid];\n"
            "    __syncthreads();\n"
            "    out[tid] = reinterpret_cast<float4*>(&sm[r][c * 4])[0];\n"
            "}\n",
            encoding="utf-8",
        )
        out_trap = self.td / "faial_96_trap.json"
        r_trap = run_diag("faial", str(cu_trap), "--mode", "bc", "-b", "32", "--out", str(out_trap), check=False)
        self.assertEqual(r_trap.returncode, 2, r_trap.stdout + r_trap.stderr)
        d_trap = json.loads(out_trap.read_text(encoding="utf-8"))
        self.assertEqual(d_trap["cost"]["bc"]["max_numeric_cost"], 8, d_trap["cost"]["bc"])
        self.assertIn("sm@", r_trap.stdout)
        self.assertIn("16B)=4", r_trap.stdout)

    @unittest.skipUnless(_docker_daemon_ok(), "Docker daemon required for live Faial E2E")
    def test_97_faial_builtin_memcpy_shared_race_rejected_while_local_scalar_bitcast_passes(self) -> None:
        cu_race = self.td / "memcpy_shared_race.cu"
        cu_race.write_text(
            "#include <cuda_runtime.h>\n"
            "__global__ void k_smem_memcpy_race(const int* in, int* out) {\n"
            "  __shared__ int sm[128];\n"
            "  int tid = threadIdx.x;\n"
            "  __builtin_memcpy(&sm[tid], &in[tid], sizeof(int));\n"
            "  out[tid] = sm[(tid + 1) & 127];\n"
            "}\n",
            encoding="utf-8",
        )
        r_race = run_diag("faial", str(cu_race), "--mode", "drf", "-b", "128", check=False)
        self.assertNotEqual(
            r_race.returncode,
            0,
            msg=f"Racy __shared__ __builtin_memcpy falsely passed DRF!\n{r_race.stdout}\n{r_race.stderr}",
        )
        self.assertIn("__builtin_memcpy", r_race.stdout, msg=r_race.stdout + r_race.stderr)

        cu_ok = self.td / "memcpy_local_bitcast.cu"
        cu_ok.write_text(
            "#include <cuda_runtime.h>\n"
            "__global__ void k_local_bitcast(const float* in, unsigned int* out) {\n"
            "  int tid = threadIdx.x;\n"
            "  float f = in[tid];\n"
            "  unsigned int u = 0;\n"
            "  __builtin_memcpy(&u, &f, sizeof(unsigned int));\n"
            "  out[tid] = u;\n"
            "}\n",
            encoding="utf-8",
        )
        r_ok = run_diag("faial", str(cu_ok), "--mode", "drf", "-b", "128", check=False)
        self.assertEqual(r_ok.returncode, 0, msg=r_ok.stdout + r_ok.stderr)
        self.assertIn("DRF: PASS", r_ok.stdout)

    @unittest.skipUnless(_docker_daemon_ok(), "Docker daemon required for live Faial E2E")
    def test_98_faial_multi_kernel_nonparam_warning_does_not_mask_sibling_exact_bc(self) -> None:
        cu = self.td / "multi_k_sibling_bc.cu"
        cu.write_text(
            "#include <cuda_runtime.h>\n"
            "__global__ void k_lut_unmodeled(const int* lut, int* out) {\n"
            "  __shared__ int s[128];\n"
            "  int tid = threadIdx.x;\n"
            "  int idx = lut[tid] & 127;\n"
            "  s[tid] = tid;\n"
            "  __syncthreads();\n"
            "  out[tid] = s[idx];\n"
            "}\n"
            "__global__ void k_exact_bc16(int* out) {\n"
            "  __shared__ int s[1024];\n"
            "  int tid = threadIdx.x;\n"
            "  s[tid * 16] = tid;\n"
            "  __syncthreads();\n"
            "  out[tid] = s[tid * 16];\n"
            "}\n",
            encoding="utf-8",
        )
        out_json = self.td / "multi_k_bc.json"
        res = run_diag("faial", str(cu), "--mode", "bc", "-b", "32", "--out", str(out_json), check=False)
        self.assertEqual(res.returncode, 2, msg=f"Expected EXIT 2 [FAIAL_COST_WARNINGS] on k_exact_bc16:\n{res.stdout}\n{res.stderr}")
        doc = json.loads(out_json.read_text(encoding="utf-8"))
        self.assertTrue(
            any("k_exact_bc16" in w and "FAIAL_COST_BC_NONZERO" in w for w in (doc.get("cost_warnings") or [])),
            msg=f"Sibling unmodeled warning masked k_exact_bc16 exact BC! doc={json.dumps(doc.get('cost', {}).get('bc', {}), indent=2)}",
        )

    def test_99_faial_custom_unpatched_image_omits_patched_only_cli_flags(self) -> None:
        sys.path.insert(0, str(DIAG.parent))
        from gpu_diag_lib import faial_tool

        cu = self.td / "custom_img.cu"
        cu.write_text("__global__ void k(int* a) { a[threadIdx.x] = 1; }\n", encoding="utf-8")
        seen_cmds: list[tuple[str, list[str]]] = []

        class _FakeSession:
            image = "registry.gitlab.com/umb-svl/faial/faial-tools:latest"
            is_managed_image = False

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return None

            def meta(self):
                return {"target": "faial", "image": self.image, "reuse_mode": "none", "container_id": None, "container_reused": False, "is_managed_image": False}

        def _fake_run(sess, prog, args, *, timeout=45, env=None):
            bname = Path(prog).name
            seen_cmds.append((bname, list(args)))
            if bname == "cu-to-json":
                return subprocess.CompletedProcess([prog, *args], 0, json.dumps({"kind": "TranslationUnitDecl", "inner": []}), "")
            return subprocess.CompletedProcess([prog, *args], 0, json.dumps({"kernels": [{"kernel_name": "k", "status": "drf", "total_cost": "0"}]}), "")

        with (
            mock.patch.object(faial_tool, "acquire_docker_session", return_value=_FakeSession()),
            mock.patch.object(faial_tool, "run_in_docker_session", side_effect=_fake_run),
        ):
            faial_tool.run_faial(cu, mode="all", image="registry.gitlab.com/umb-svl/faial/faial-tools:latest")

        drf_args = next(a for b, a in seen_cmds if b == "faial-drf")
        cost_args = next(a for b, a in seen_cmds if b == "faial-cost")
        self.assertNotIn("--allow-ro-indirect-ptrs", drf_args)
        self.assertNotIn("--allow-ro-indirect-ptrs", cost_args)
        self.assertNotIn("--ignore-warp-ops", cost_args)

    @unittest.skipUnless(_docker_daemon_ok(), "Docker daemon required for live Faial E2E")
    def test_100_faial_patched_cost_uses_native_ignore_warp_ops_without_warp_shim_header(self) -> None:
        sys.path.insert(0, str(DIAG.parent))
        from gpu_diag_lib import faial_tool

        cu = self.td / "shfl_native_cost.cu"
        cu.write_text(
            "#include <cuda_runtime.h>\n"
            "__global__ void k_shfl_bc(int* out) {\n"
            "  __shared__ int sm[32];\n"
            "  int tid = threadIdx.x;\n"
            "  int peer = __shfl_xor_sync(0xFFFFFFFFu, tid, 1);\n"
            "  sm[tid] = peer;\n"
            "  __syncthreads();\n"
            "  out[tid] = sm[peer];\n"
            "}\n",
            encoding="utf-8",
        )
        seen_c2j_args: list[list[str]] = []
        orig_run = faial_tool.run_in_docker_session

        def _spy_run(sess, prog, args, **kw):
            if Path(prog).name == "cu-to-json":
                seen_c2j_args.append(list(args))
            return orig_run(sess, prog, args, **kw)

        with mock.patch.object(faial_tool, "run_in_docker_session", side_effect=_spy_run):
            rep = faial_tool.run_faial(cu, mode="bc", block_dim="32")

        self.assertTrue(rep["passed"], msg=str(rep))
        self.assertTrue(seen_c2j_args)
        self.assertFalse(
            any("faial_warp_shims.h" in a for a in seen_c2j_args[0]),
            msg=f"Patched faial-cost injected warp-shim header: {seen_c2j_args[0]}",
        )

    def test_101_faial_cost_helper_uses_clamped_launch_bounds_block_dim(self) -> None:
        sys.path.insert(0, str(DIAG.parent))
        from gpu_diag_lib import faial_tool

        cu = self.td / "lb32_ua.cu"
        cu.write_text(
            "__global__ void __launch_bounds__(32) k_lb32(const int* a, int* b) {\n"
            "  for (int i = 0; i < 4; i++) b[i * 32 + threadIdx.x] = a[i * 32 + threadIdx.x];\n"
            "}\n",
            encoding="utf-8",
        )
        cost_b_flags: list[tuple[str, str]] = []

        class _FakeSession:
            image = faial_tool.FAIAL_DOCKER_IMAGE_DEFAULT
            is_managed_image = True

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return None

            def meta(self):
                return {"target": "faial", "image": self.image, "reuse_mode": "none", "container_id": None, "container_reused": False, "is_managed_image": True}

        fake_ast = {
            "kind": "TranslationUnitDecl",
            "inner": [
                {
                    "kind": "FunctionDecl",
                    "name": "k_lb32",
                    "loc": {"file": str(cu), "line": 1},
                    "inner": [
                        {"kind": "CUDAGlobalAttr"},
                        {"kind": "CUDALaunchBoundsAttr", "inner": [{"kind": "IntegerLiteral", "value": "32"}]},
                        {"kind": "ParmVarDecl", "name": "a", "type": {"qualType": "const int *"}},
                        {"kind": "ParmVarDecl", "name": "b", "type": {"qualType": "int *"}},
                    ],
                }
            ],
        }

        def _fake_run(sess, prog, args, *, timeout=45, env=None):
            bname = Path(prog).name
            if bname == "cu-to-json":
                return subprocess.CompletedProcess([prog, *args], 0, json.dumps(fake_ast), "")
            metric = args[args.index("--metric") + 1] if "--metric" in args else ""
            bval = args[args.index("-b") + 1] if "-b" in args else ""
            cost_b_flags.append((metric, bval))
            if metric == "ua":
                return subprocess.CompletedProcess([prog, *args], 0, json.dumps({"kernels": [{"kernel_name": "k_lb32", "total_cost": "32", "total_loop": 1, "total_index": 2, "approximate_index": 0}]}), "")
            return subprocess.CompletedProcess([prog, *args], 0, json.dumps({"kernels": [{"kernel_name": "k_lb32", "total_cost": "8"}]}), "")

        with (
            mock.patch.object(faial_tool, "acquire_docker_session", return_value=_FakeSession()),
            mock.patch.object(faial_tool, "run_in_docker_session", side_effect=_fake_run),
        ):
            faial_tool.run_faial(cu, mode="ua", block_dim="128")

        self.assertIn(("ua", "32"), cost_b_flags)
        self.assertIn(("count", "32"), cost_b_flags, msg=f"_run_cost_helper used unclamped block_dim: {cost_b_flags}")

    @unittest.skipUnless(_docker_daemon_ok(), "Docker daemon required for live Faial E2E")
    def test_102_faial_inline_ptx_ldmatrix_cpasync_bc_drf_and_per_access_lut_isolation(self) -> None:
        # 1) Inline PTX ldmatrix.x4 conflict (28) + data-dependent SMEM LUT gather in the SAME kernel:
        #    per-access attribution MUST still flag exact sm_bad@...:15(ro,16B)=28 (EXIT 2) AND emit
        #    the data-dependent SMEM gather note for lut!
        cu = self.td / "ptx_mixed_lut_and_ldsm.cu"
        cu.write_text(
            "#include <cuda_runtime.h>\n"
            "#include <stdint.h>\n"
            "__device__ __forceinline__ void ldsm_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {\n"
            "  asm volatile(\"ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\"\n"
            "               : \"=r\"(r0), \"=r\"(r1), \"=r\"(r2), \"=r\"(r3) : \"r\"(addr));\n"
            "}\n"
            "__global__ void k_ptx_mixed(const uint4* in, const int* idx_in, uint32_t* out) {\n"
            "  __shared__ __align__(128) uint8_t sm_good[64 * 128];\n"
            "  __shared__ __align__(128) uint8_t sm_bad[64 * 128];\n"
            "  __shared__ int lut[256];\n"
            "  int tid = threadIdx.x;\n"
            "  uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(&sm_good[tid * 16]));\n"
            "  asm volatile(\"cp.async.cg.shared.global [%0], [%1], 16;\" :: \"r\"(dst), \"l\"(&in[tid]) : \"memory\");\n"
            "  asm volatile(\"cp.async.commit_group;\" ::: \"memory\");\n"
            "  asm volatile(\"cp.async.wait_group 0;\" ::: \"memory\");\n"
            "  lut[tid] = tid;\n"
            "  __syncthreads();\n"
            "  uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sm_bad[(tid & 7) * 128]));\n"
            "  uint32_t r0, r1, r2, r3;\n"
            "  ldsm_x4(r0, r1, r2, r3, addr);\n"
            "  int v = lut[idx_in[tid] & 255];\n"
            "  out[tid] = r0 + v;\n"
            "}\n",
            encoding="utf-8",
        )
        out_j = self.td / "ptx_mixed.json"
        r_bc = run_diag("faial", str(cu), "--mode", "bc", "-b", "32", "--out", str(out_j), check=False)
        self.assertEqual(r_bc.returncode, 2, r_bc.stdout + r_bc.stderr)
        doc = json.loads(out_j.read_text(encoding="utf-8"))
        self.assertTrue(
            any("sm_bad@" in w and "(ro,16B)=28" in w for w in (doc.get("cost_warnings") or [])),
            msg=f"Missing per-access attribution for sm_bad ldmatrix.x4 conflict: {doc.get('cost_warnings')}",
        )
        self.assertTrue(
            any("data-dependent SMEM gather" in n and "lut@" in n for n in (doc.get("notes") or [])),
            msg=f"Missing data-dependent SMEM gather note for lut: {doc.get('notes')}",
        )
        # Patch 0009 MR !19 polish: per-access JSON carries explicit `space` ("shared" / "global")
        bc_accs = doc["cost"]["bc"]["kernels"][0].get("accesses") or []
        sm_bad_accs = [a for a in bc_accs if a.get("array") == "sm_bad"]
        self.assertTrue(sm_bad_accs, f"Missing sm_bad in accesses: {bc_accs}")
        self.assertEqual(sm_bad_accs[0].get("space"), "shared", sm_bad_accs[0])
        self.assertEqual(sm_bad_accs[0].get("cost"), 28, sm_bad_accs[0])

        # 2) Patch 0008 MR !18 polish: in-place `addr ^= ...` XOR swizzle (clean BC=0) + compound `dst += ...`
        #    conflict (BC=28) + `ua` per-access `"space": "global"` attribution.
        cu_swiz = self.td / "ptx_cvta_compound.cu"
        cu_swiz.write_text(
            "#include <cuda_runtime.h>\n"
            "#include <stdint.h>\n"
            "__global__ void k_xor_clean(const uint4* in, uint32_t* out) {\n"
            "  __shared__ __align__(128) uint8_t sm[32 * 128];\n"
            "  int tid = threadIdx.x;\n"
            "  uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sm[tid * 128]));\n"
            "  addr ^= static_cast<uint32_t>((tid & 7) << 4);\n"
            "  uint32_t r0, r1, r2, r3;\n"
            "  asm volatile(\"ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\"\n"
            "               : \"=r\"(r0), \"=r\"(r1), \"=r\"(r2), \"=r\"(r3) : \"r\"(addr));\n"
            "  out[tid] = r0 + static_cast<uint32_t>(in[tid].x);\n"
            "}\n"
            "__global__ void k_compound_add_conflict(const uint4* in, uint32_t* out) {\n"
            "  __shared__ __align__(128) uint8_t sm[32 * 128];\n"
            "  int tid = threadIdx.x;\n"
            "  uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(sm));\n"
            "  dst += static_cast<uint32_t>((tid & 7) << 7);\n"
            "  asm volatile(\"cp.async.cg.shared.global [%0], [%1], 16;\" :: \"r\"(dst), \"l\"(&in[tid]) : \"memory\");\n"
            "  asm volatile(\"cp.async.commit_group;\" ::: \"memory\");\n"
            "  asm volatile(\"cp.async.wait_group 0;\" ::: \"memory\");\n"
            "  __syncthreads();\n"
            "  out[tid] = sm[tid];\n"
            "}\n",
            encoding="utf-8",
        )
        out_swiz_ok = self.td / "ptx_xor_ok.json"
        r_swiz_ok = run_diag(
            "faial", str(cu_swiz), "--mode", "all", "-b", "32", "--kernel", "k_xor_clean",
            "--strict-cost", "--out", str(out_swiz_ok), check=False,
        )
        self.assertEqual(r_swiz_ok.returncode, 0, r_swiz_ok.stdout + r_swiz_ok.stderr)
        d_swiz_ok = json.loads(out_swiz_ok.read_text(encoding="utf-8"))
        self.assertEqual(d_swiz_ok["cost"]["bc"]["max_numeric_cost"], 0, d_swiz_ok["cost"]["bc"])
        ua_accs = d_swiz_ok["cost"]["ua"]["kernels"][0].get("accesses") or []
        self.assertTrue(
            any(a.get("space") == "global" and a.get("array") in ("in", "out") for a in ua_accs),
            msg=f"Missing space=='global' in UA accesses: {ua_accs}",
        )

        out_add_bad = self.td / "ptx_add_bad.json"
        r_add_bad = run_diag(
            "faial", str(cu_swiz), "--mode", "bc", "-b", "32", "--kernel", "k_compound_add_conflict",
            "--out", str(out_add_bad), check=False,
        )
        self.assertEqual(r_add_bad.returncode, 2, r_add_bad.stdout + r_add_bad.stderr)
        d_add_bad = json.loads(out_add_bad.read_text(encoding="utf-8"))
        self.assertEqual(d_add_bad["cost"]["bc"]["max_numeric_cost"], 28, d_add_bad["cost"]["bc"])

        # 3) DRF soundness: missing __syncthreads() after cp.async.cg MUST report FAIAL_DRF_RACE!
        cu_race = self.td / "ptx_cpasync_race.cu"
        cu_race.write_text(
            "#include <cuda_runtime.h>\n"
            "#include <stdint.h>\n"
            "__global__ void k_cpasync_race(const uint4* in, uint4* out) {\n"
            "  __shared__ __align__(128) uint8_t sm[64 * 128];\n"
            "  int tid = threadIdx.x;\n"
            "  uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(&sm[tid * 16]));\n"
            "  asm volatile(\"cp.async.cg.shared.global [%0], [%1], 16;\" :: \"r\"(dst), \"l\"(&in[tid]) : \"memory\");\n"
            "  asm volatile(\"cp.async.commit_group;\" ::: \"memory\");\n"
            "  asm volatile(\"cp.async.wait_group 0;\" ::: \"memory\");\n"
            "  out[tid] = reinterpret_cast<uint4*>(sm)[(tid + 1) & 31];\n"
            "}\n",
            encoding="utf-8",
        )
        r_race = run_diag("faial", str(cu_race), "--mode", "drf", "-b", "32", check=False)
        self.assertEqual(r_race.returncode, 1, r_race.stdout + r_race.stderr)
        self.assertIn("FAIAL_DRF_RACE", r_race.stdout)

    def test_99_faial_ast_edge_cases_and_mixed_launch_bounds_reverify_rc(self) -> None:
        """Contract: faial_ast preserves &kVal, rejects non-int types/ref memcpy/ambiguous FQNs, reads CUDALaunchBoundsAttr,
        avoids fatal-regex filename FPs, and mixed-LB re-verify resets rc=0 on clean re-verify."""
        from gpu_diag_lib.faial_ast import (  # noqa: PLC0415
            _FAIAL_FATAL_RE,
            _is_int_or_bool_type,
            fold_cu_to_json_ast,
        )

        # 1) Type matcher must use word boundaries ("Point" contains "int", "Chart" contains "char")
        self.assertFalse(_is_int_or_bool_type({"qualType": "Point"}))
        self.assertFalse(_is_int_or_bool_type({"qualType": "Chart"}))
        self.assertFalse(_is_int_or_bool_type({"qualType": "int &"}))
        self.assertTrue(_is_int_or_bool_type({"qualType": "const uint32_t"}))

        # 2) Fatal regex must NOT false-trigger on benign filenames/kernel names in stderr notes
        self.assertIsNone(_FAIAL_FATAL_RE.search("note: compiling /tmp/test_data-race_clean.cu for k_timeout_guard"))
        self.assertIsNotNone(_FAIAL_FATAL_RE.search("Kernel 'k_bad' has data-race"))
        self.assertIsNotNone(_FAIAL_FATAL_RE.search("Z3 timed out"))

        # 3) AST fold: preserve &kVal, refuse ambiguous template FQN, refuse ref __builtin_memcpy, read CUDALaunchBoundsAttr
        fake_ast = {
            "kind": "TranslationUnitDecl",
            "inner": [
                {
                    "kind": "ClassTemplateSpecializationDecl",
                    "name": "Policy",
                    "inner": [{"kind": "VarDecl", "id": "0x1", "name": "kVal", "constexpr": True,
                               "type": {"qualType": "const int"}, "inner": [{"kind": "IntegerLiteral", "value": "16"}]}],
                },
                {
                    "kind": "ClassTemplateSpecializationDecl",
                    "name": "Policy",
                    "inner": [{"kind": "VarDecl", "id": "0x2", "name": "kVal", "constexpr": True,
                               "type": {"qualType": "const int"}, "inner": [{"kind": "IntegerLiteral", "value": "32"}]}],
                },
                {
                    "kind": "VarDecl", "id": "0x3", "name": "kSingle", "constexpr": True,
                    "type": {"qualType": "const int"}, "inner": [{"kind": "IntegerLiteral", "value": "7"}],
                },
                {
                    "kind": "FunctionDecl",
                    "name": "k_ast_edge",
                    "inner": [
                        {"kind": "CUDAGlobalAttr"},
                        {"kind": "CUDALaunchBoundsAttr", "inner": [{"kind": "IntegerLiteral", "value": "64"}]},
                        {
                            "kind": "CompoundStmt",
                            "inner": [
                                # &kSingle MUST NOT be folded to &7
                                {"kind": "UnaryOperator", "opcode": "&", "inner": [
                                    {"kind": "DeclRefExpr", "type": {"qualType": "const int"},
                                     "referencedDecl": {"id": "0x3", "name": "kSingle"}}
                                ]},
                                # Ambiguous Policy::kVal without Clang id MUST NOT be folded
                                {"kind": "DeclRefExpr", "type": {"qualType": "const int"},
                                 "qualifier": [{"name": "Policy"}],
                                 "referencedDecl": {"name": "kVal"}},
                                # __builtin_memcpy(&ref_arg, &local_v, 4) where ref_arg is `int &` MUST NOT be lowered
                                {"kind": "CallExpr", "type": {"qualType": "void *"}, "inner": [
                                    {"kind": "DeclRefExpr", "referencedDecl": {"name": "__builtin_memcpy"}},
                                    {"kind": "UnaryOperator", "opcode": "&", "inner": [
                                        {"kind": "DeclRefExpr", "type": {"qualType": "int &"},
                                         "referencedDecl": {"kind": "ParmVarDecl", "id": "0x9", "name": "ref_arg"}}
                                    ]},
                                    {"kind": "UnaryOperator", "opcode": "&", "inner": [
                                        {"kind": "DeclRefExpr", "type": {"qualType": "int"},
                                         "referencedDecl": {"kind": "VarDecl", "id": "0xa", "name": "local_v"}}
                                    ]},
                                    {"kind": "IntegerLiteral", "value": "4"},
                                ]},
                            ],
                        },
                    ],
                },
            ],
        }
        folded, meta = fold_cu_to_json_ast(fake_ast)
        self.assertEqual(meta["kernel_launch_bounds"].get("k_ast_edge"), 64)
        body_stmts = folded["inner"][3]["inner"][2]["inner"]
        # &kSingle stayed DeclRefExpr
        self.assertEqual(body_stmts[0]["inner"][0]["kind"], "DeclRefExpr")
        # Ambiguous Policy::kVal stayed DeclRefExpr
        self.assertEqual(body_stmts[1]["kind"], "DeclRefExpr")
        # __builtin_memcpy on int& ref stayed CallExpr (not lowered to IntegerLiteral 0)
        self.assertEqual(body_stmts[2]["kind"], "CallExpr")

        # 4) Live mixed-LB re-verify: k_w32(__launch_bounds__(32)) + k_w128 run at -b 128 MUST exit 0 (rc reset!)
        from gpu_diag_lib.docker_tool import docker_daemon_ready  # noqa: PLC0415
        if docker_daemon_ready()[0]:
            cu_mix = self.td / "mixed_lb_reverify.cu"
            cu_mix.write_text(
                "#include <cuda_runtime.h>\n"
                "__global__ __launch_bounds__(32) void k_w32(int* out) {\n"
                "  __shared__ int sm[32];\n"
                "  int t = threadIdx.x;\n"
                "  sm[t & 31] = t;\n"
                "  __syncthreads();\n"
                "  out[t] = sm[t & 31];\n"
                "}\n"
                "__global__ void k_w128(int* out) {\n"
                "  __shared__ int sm[128];\n"
                "  int t = threadIdx.x;\n"
                "  sm[t] = t;\n"
                "  __syncthreads();\n"
                "  out[t] = sm[t];\n"
                "}\n",
                encoding="utf-8",
            )
            r_mix = run_diag("faial", str(cu_mix), "--mode", "drf", "-b", "128", check=False)
            self.assertEqual(r_mix.returncode, 0, msg=r_mix.stdout + r_mix.stderr)
            self.assertIn("DRF: PASS", r_mix.stdout)

    def test_wave2_faial_ptx_shared_cta_ref_memcpy_and_sync_contracts(self) -> None:
        from gpu_diag_lib import faial_ast, sync_tool  # noqa: PLC0415
        from gpu_diag_lib.docker_tool import docker_daemon_ready  # noqa: PLC0415

        # 1) faial_ast: asm: dropping caught; function-local const must NOT fold kernel param;
        #    __builtin_memcpy on `int&` (where DeclRefExpr lacks `&`) must NOT lower to 0
        self.assertIsNotNone(faial_ast._FAIAL_WARN_RE.search("WARNING: asm: dropping (unrecognized PTX template)"))
        ast_iso = {
            "kind": "TranslationUnitDecl",
            "inner": [
                {
                    "kind": "FunctionDecl", "name": "helper_local",
                    "inner": [{
                        "kind": "CompoundStmt",
                        "inner": [{"kind": "DeclStmt", "inner": [{
                            "kind": "VarDecl", "id": "0xL1", "name": "N", "constexpr": True,
                            "type": {"qualType": "const int"}, "inner": [{"kind": "IntegerLiteral", "value": "8"}],
                        }]}],
                    }],
                },
                {
                    "kind": "FunctionDecl", "name": "k_target",
                    "inner": [
                        {"kind": "CUDAGlobalAttr"},
                        {"kind": "ParmVarDecl", "id": "0xP1", "name": "N", "type": {"qualType": "int"}},
                        {"kind": "ParmVarDecl", "id": "0xP2", "name": "out_ref", "type": {"qualType": "int &"}},
                        {
                            "kind": "CompoundStmt",
                            "inner": [
                                {"kind": "DeclRefExpr", "type": {"qualType": "int"}, "referencedDecl": {"id": "0xP1", "name": "N"}},
                                {
                                    "kind": "CallExpr", "type": {"qualType": "void *"},
                                    "inner": [
                                        {"kind": "ImplicitCastExpr", "inner": [{"kind": "DeclRefExpr", "referencedDecl": {"name": "__builtin_memcpy"}}]},
                                        {"kind": "UnaryOperator", "opcode": "&", "inner": [
                                            {"kind": "DeclRefExpr", "type": {"qualType": "int"}, "referencedDecl": {"id": "0xP2", "name": "out_ref"}}
                                        ]},
                                        {"kind": "UnaryOperator", "opcode": "&", "inner": [
                                            {"kind": "DeclRefExpr", "type": {"qualType": "int"}, "referencedDecl": {"id": "0xP1", "name": "N"}}
                                        ]},
                                        {"kind": "IntegerLiteral", "value": "4"},
                                    ],
                                },
                            ],
                        },
                    ],
                },
            ],
        }
        folded_iso, _ = faial_ast.fold_cu_to_json_ast(ast_iso)
        k_stmts = folded_iso["inner"][1]["inner"][3]["inner"]
        self.assertEqual(k_stmts[0]["kind"], "DeclRefExpr", "Function-local const N leaked into kernel param N!")
        self.assertEqual(k_stmts[1]["kind"], "CallExpr", "__builtin_memcpy through int& was wrongly erased to 0!")

        # 2) sync_tool: empty functions fails closed; divergent phi rejects warp-uniformity; barrier.cta.red matched
        self.assertIsNotNone(sync_tool._CTA_BARRIER_IR_RE.search("call i32 @llvm.nvvm.barrier.cta.red.and.aligned.all(i32 0, i32 %p)"))
        self.assertFalse(
            sync_tool._is_branch_warp_uniform(
                "br i1 %c, label %bb1, label %bb2",
                {"%c": "phi i1 [ %d, %bb0 ], [ true, %bb3 ]"},
                {"%c", "%d"},
                set(),
                set(),
            ),
            "Divergent phi must not be classified as warp-uniform",
        )
        ir_empty = self.td / "empty_only.cu"
        ir_empty.write_text("// no kernels\nint host_only(int x) { return x + 1; }\n", encoding="utf-8")
        res_sync = sync_tool.run_sync_check(ir_empty)
        self.assertFalse(res_sync["passed"], res_sync)

        # 3) Live Docker faial: cp.async.cg.shared::cta.global missing __syncthreads() MUST catch FAIAL_DRF_RACE
        if docker_daemon_ready()[0]:
            cu_cta = self.td / "ptx_shared_cta_race.cu"
            cu_cta.write_text(
                "#include <cuda_runtime.h>\n"
                "#include <stdint.h>\n"
                "__global__ void k_cta_race(const uint4* in, uint4* out, int src_sz) {\n"
                "  __shared__ __align__(128) uint8_t sm[64 * 128];\n"
                "  int tid = threadIdx.x;\n"
                "  uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(&sm[tid * 16]));\n"
                '  asm volatile("cp.async.cg.shared::cta.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(&in[tid]), "r"(src_sz) : "memory");\n'
                '  asm volatile("cp.async.commit_group;" ::: "memory");\n'
                '  asm volatile("cp.async.wait_group 0;" ::: "memory");\n'
                "  out[tid] = reinterpret_cast<uint4*>(sm)[(tid + 1) & 31];\n"
                "}\n",
                encoding="utf-8",
            )
            r_cta = run_diag("faial", str(cu_cta), "--mode", "drf", "-b", "32", "-p", "src_sz=0", check=False)
            self.assertEqual(r_cta.returncode, 1, r_cta.stdout + r_cta.stderr)
            self.assertIn("FAIAL_DRF_RACE", r_cta.stdout)

    def test_cycle2_faial_ast_ptx8_atomic_and_sync_interproc_contracts(self) -> None:
        from gpu_diag_lib import faial_ast, sync_tool  # noqa: PLC0415
        from gpu_diag_lib.docker_tool import docker_daemon_ready  # noqa: PLC0415

        # 1) C2-R1-07: function-local struct Local::K must NOT leak into global fqn_vals across functions
        ast_local_struct = {
            "kind": "TranslationUnitDecl",
            "inner": [
                {
                    "kind": "FunctionDecl", "name": "f1",
                    "inner": [{
                        "kind": "CXXRecordDecl", "name": "Local",
                        "inner": [{
                            "kind": "VarDecl", "id": "v_loc", "name": "K", "constexpr": True,
                            "type": {"qualType": "const int"},
                            "inner": [{"kind": "IntegerLiteral", "value": "16"}],
                        }],
                    }],
                },
                {
                    "kind": "FunctionDecl", "name": "f2",
                    "inner": [{
                        "kind": "DeclRefExpr",
                        "qualifier": [{"name": "Local"}],
                        "type": {"qualType": "int"},
                        "referencedDecl": {"kind": "VarDecl", "id": "v_other", "name": "K"},
                    }],
                },
            ],
        }
        out_ls, meta_ls = faial_ast.fold_cu_to_json_ast(ast_local_struct)
        self.assertEqual(meta_ls["folded_constants"], 0, f"Function-local Local::K leaked into f2: {out_ls}")

        # 2) C2-R1-06: __builtin_memcpy on typedef ref (desugaredQualType), __managed__, & file-scope global MUST NOT erase
        for case_name, var_decl in (
            ("typedef_ref", {"kind": "VarDecl", "id": "v1", "name": "r", "type": {"qualType": "FloatRef", "desugaredQualType": "float &"}}),
            ("managed_var", {"kind": "VarDecl", "id": "v1", "name": "m", "type": {"qualType": "float"}, "inner": [{"kind": "CUDAManagedAttr"}]}),
            ("file_global", {"kind": "VarDecl", "id": "v1", "name": "g", "type": {"qualType": "float"}}),
        ):
            ast_mc = {
                "kind": "TranslationUnitDecl",
                "inner": [
                    var_decl,
                    {
                        "kind": "FunctionDecl", "name": "k",
                        "inner": [{
                            "kind": "CallExpr", "type": {"qualType": "void *"},
                            "inner": [
                                {"kind": "DeclRefExpr", "referencedDecl": {"name": "__builtin_memcpy"}},
                                {"kind": "UnaryOperator", "opcode": "&", "inner": [
                                    {"kind": "DeclRefExpr", "type": var_decl["type"], "referencedDecl": {"kind": "VarDecl", "id": "v1", "name": var_decl["name"], "type": var_decl["type"]}},
                                ]},
                                {"kind": "UnaryOperator", "opcode": "&", "inner": [
                                    {"kind": "DeclRefExpr", "type": {"qualType": "int"}, "referencedDecl": {"kind": "VarDecl", "id": "v_loc_i", "name": "li", "type": {"qualType": "int"}}},
                                ]},
                                {"kind": "IntegerLiteral", "value": "4"},
                            ],
                        }],
                    },
                ],
            }
            out_mc, _ = faial_ast.fold_cu_to_json_ast(ast_mc, fold_constexpr=False)
            fn_nd = out_mc["inner"][1]
            self.assertEqual(fn_nd["inner"][0]["kind"], "CallExpr", f"{case_name} __builtin_memcpy was wrongly erased!")

        # 3) C2-R1-19: sync_tool interprocedural __noinline__ helper barrier + 2 no-!dbg barriers counter parity
        ll_inter = (
            "define internal void @helper_bar(i32 %flag) {\n"
            "entry:\n"
            "  %cmp = icmp eq i32 %flag, 0\n"
            "  br i1 %cmp, label %then, label %done\n"
            "then:\n"
            "  call void @llvm.nvvm.barrier0()\n"
            "  call void @llvm.nvvm.barrier0()\n"
            "  br label %done\n"
            "done:\n"
            "  ret void\n"
            "}\n"
            "define ptx_kernel void @k_caller() {\n"
            "entry:\n"
            "  %tid = call i32 @llvm.nvvm.read.ptx.sreg.tid.x()\n"
            "  call void @helper_bar(i32 %tid)\n"
            "  ret void\n"
            "}\n"
        )
        res_ip = sync_tool.analyze_llvm_ir_sync(ll_inter)
        self.assertFalse(res_ip["passed"], res_ip)
        self.assertEqual(res_ip["cta_barrier_divergence_count"], 2, res_ip)
        h_rec = next(f for f in res_ip["functions"] if f["function_mangled"] == "helper_bar")
        self.assertEqual(h_rec["cta_barrier_divergences"], 2, h_rec)

        # 4) Live Docker Faial: C2-R1-02 (stmatrix no ';'), C2-R1-03 (ldmatrix.m16n16 lane 8), C2-R1-11 (uint64_t atomic_ref),
        #    C2-R1-12 (cp.async literal 0 DRF), C2-R1-13 (bar.cta.sync DRF)
        if docker_daemon_ready()[0]:
            cu_st = self.td / "c2_stmatrix_no_semi.cu"
            cu_st.write_text(
                "#include <cuda_runtime.h>\n#include <stdint.h>\n"
                "__global__ void k_st(uint32_t* out) {\n"
                "  __shared__ __align__(128) uint8_t sm[64 * 128];\n"
                "  int tid = threadIdx.x;\n"
                "  uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sm[tid * 16]));\n"
                "  uint32_t r0 = tid, r1 = tid, r2 = tid, r3 = tid;\n"
                '  asm volatile("stmatrix.sync.aligned.m8n8.x4.shared::cta.b16 [%0], {%1, %2, %3, %4}" :: "r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");\n'
                "  out[tid] = reinterpret_cast<uint32_t*>(sm)[((tid + 1) & 31) * 4];\n"
                "}\n",
                encoding="utf-8",
            )
            r_st = run_diag("faial", str(cu_st), "--mode", "drf", "-b", "32", check=False)
            self.assertEqual(r_st.returncode, 1, r_st.stdout + r_st.stderr)
            self.assertIn("FAIAL_DRF_RACE", r_st.stdout)

            cu_m16 = self.td / "c2_ldm_m16n16.cu"
            cu_m16.write_text(
                "#include <cuda_runtime.h>\n#include <stdint.h>\n"
                "__global__ void k_m16(uint32_t* out) {\n"
                "  __shared__ __align__(128) uint8_t sm[32 * 16];\n"
                "  int tid = threadIdx.x;\n"
                "  if (tid == 16) reinterpret_cast<uint32_t*>(sm)[8 * 4] = 42u;\n"
                "  uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(&sm[(tid & 15) * 16]));\n"
                "  uint32_t r0, r1, r2, r3;\n"
                '  asm volatile("ldmatrix.sync.aligned.m16n16.x1.trans.shared::cta.b8 {%0,%1,%2,%3}, [%4];" : "=r"(r0),"=r"(r1),"=r"(r2),"=r"(r3) : "r"(addr));\n'
                "  out[tid] = r0 ^ r1 ^ r2 ^ r3;\n"
                "}\n",
                encoding="utf-8",
            )
            r_m16 = run_diag("faial", str(cu_m16), "--mode", "drf", "-b", "32", check=False)
            self.assertEqual(r_m16.returncode, 1, r_m16.stdout + r_m16.stderr)

            cu_bar = self.td / "c2_bar_cta_and_atomic64.cu"
            cu_bar.write_text(
                "#include <cuda_runtime.h>\n#include <cuda/atomic>\n#include <stdint.h>\n"
                "__global__ void k_bar_u64(uint64_t* ctr, int* out) {\n"
                "  __shared__ int sm[32];\n"
                "  int tid = threadIdx.x;\n"
                "  sm[tid] = tid;\n"
                '  asm volatile("bar.cta.sync 0;" ::: "memory");\n'
                "  cuda::atomic_ref<uint64_t, cuda::thread_scope_device> ref(ctr[0]);\n"
                "  ref.fetch_sub(1ull, cuda::memory_order_relaxed);\n"
                "  out[tid] = sm[(tid + 1) & 31];\n"
                "}\n",
                encoding="utf-8",
            )
            r_bar = run_diag("faial", str(cu_bar), "--mode", "drf", "-b", "32", check=False)
            self.assertEqual(r_bar.returncode, 0, r_bar.stdout + r_bar.stderr)

    def test_unnamed_parm_var_decl_naming_and_drf_qfbv_timeout_retry(self) -> None:
        """Dogfooded Faial fixes: (1) synthesize names for unnamed C++ ParmVarDecl, (2) auto-retry DRF timeout with --logic=QF_BV, (3) map unresolved timeout to TIMEOUT != RACE."""
        if str(DIAG.parent) not in sys.path:
            sys.path.insert(0, str(DIAG.parent))
        from gpu_diag_lib import faial_ast, faial_tool

        # 1) AST pass synthesizes deterministic names for unnamed ParmVarDecl (e.g. `const uint32_t* /*unused*/`)
        ast_unnamed = {
            "kind": "TranslationUnitDecl",
            "inner": [
                {
                    "kind": "CXXMethodDecl",
                    "name": "helper",
                    "inner": [
                        {"kind": "ParmVarDecl", "id": "p0", "name": "x", "type": {"qualType": "int"}},
                        {"kind": "ParmVarDecl", "id": "p1", "type": {"qualType": "const uint32_t *"}},
                        {"kind": "ParmVarDecl", "id": "p2", "name": "", "type": {"qualType": "int"}},
                        {"kind": "CompoundStmt", "inner": []},
                    ],
                },
            ],
        }
        folded, meta = faial_ast.fold_cu_to_json_ast(ast_unnamed, fold_constexpr=False)
        parms = [n for n in folded["inner"][0]["inner"] if n.get("kind") == "ParmVarDecl"]
        self.assertEqual([p.get("name") for p in parms], ["x", "__gd_unnamed_p1", "__gd_unnamed_p2"])
        self.assertEqual(meta.get("named_unnamed_params"), 2)

        # 2) DRF Z3 timeout -> automatic single retry with --logic=QF_BV -> PASS when retry succeeds
        cu_dummy = self.td / "qfbv_retry_dummy.cu"
        cu_dummy.write_text("__global__ void k_t(int* a) { a[threadIdx.x] = threadIdx.x; }\n", encoding="utf-8")
        json_timeout = json.dumps({"kernels": [{"kernel_name": "k_t", "status": "timeout", "errors": []}]})
        json_drf = json.dumps({"kernels": [{"kernel_name": "k_t", "status": "drf", "errors": []}]})
        fake_bins = {"cu-to-json": "cu-to-json", "faial-drf": "faial-drf", "faial-cost": "faial-cost"}
        seen_cmds: list[list[str]] = []

        def _fake_run_cmd(cmd: list[str], **_kw: object) -> subprocess.CompletedProcess[str]:
            seen_cmds.append(list(cmd))
            if cmd[0] == "cu-to-json":
                return subprocess.CompletedProcess(args=cmd, returncode=0, stdout=json.dumps({"kind": "TranslationUnitDecl", "inner": []}), stderr="")
            if "--logic=QF_BV" in cmd:
                return subprocess.CompletedProcess(args=cmd, returncode=0, stdout=json_drf, stderr="")
            return subprocess.CompletedProcess(args=cmd, returncode=1, stdout=json_timeout, stderr="")

        with (
            mock.patch.object(faial_tool, "resolve_faial_backend", return_value=("host", fake_bins)),
            mock.patch.object(faial_tool, "run_cmd", side_effect=_fake_run_cmd),
        ):
            rep_ok = faial_tool.run_faial(cu_dummy, mode="drf", block_dim="128", fold_constexpr=False)
        self.assertTrue(rep_ok["passed"], rep_ok)
        self.assertEqual(rep_ok["drf"]["verdict"], "PASS", rep_ok["drf"])
        self.assertTrue(any("--logic=QF_BV" in c for c in seen_cmds), seen_cmds)

        # 3) If QF_BV retry STILL times out, verdict MUST be TIMEOUT (`FAIAL_DRF_TIMEOUT`), NEVER mislabeled RACE
        def _fake_run_cmd_timeout(cmd: list[str], **_kw: object) -> subprocess.CompletedProcess[str]:
            if cmd[0] == "cu-to-json":
                return subprocess.CompletedProcess(args=cmd, returncode=0, stdout=json.dumps({"kind": "TranslationUnitDecl", "inner": []}), stderr="")
            return subprocess.CompletedProcess(args=cmd, returncode=1, stdout=json_timeout, stderr="")

        with (
            mock.patch.object(faial_tool, "resolve_faial_backend", return_value=("host", fake_bins)),
            mock.patch.object(faial_tool, "run_cmd", side_effect=_fake_run_cmd_timeout),
        ):
            rep_to = faial_tool.run_faial(cu_dummy, mode="drf", block_dim="128", fold_constexpr=False)
        self.assertFalse(rep_to["passed"])
        self.assertEqual(rep_to["drf"]["verdict"], "TIMEOUT", rep_to["drf"])
        self.assertTrue(any("FAIAL_DRF_TIMEOUT" in f for f in rep_to["failures"]), rep_to["failures"])
        self.assertFalse(any("FAIAL_DRF_RACE" in f for f in rep_to["failures"]), rep_to["failures"])





