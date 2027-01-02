"""Faial AST pruning, folding, container reuse, and shim tests."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys

from ..fixtures import load_fixture
from ..helpers import DIAG, run_diag


class FaialAstAndShimsMixin:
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
            load_fixture("faial/ast_and_shims/test_41_faial_and_ptxas_reuse_warm_container_and.cu"),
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
        fake_sass = load_fixture("faial/ast_and_shims/test_45_faial_template_prune_symbolic_bc_and_ptx.sass")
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
            load_fixture("faial/ast_and_shims/test_45_faial_template_prune_symbolic_bc_and_ptx_02.cu"),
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
            load_fixture("faial/ast_and_shims/test_45_faial_template_prune_symbolic_bc_and_ptx_03.cu"),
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
            load_fixture("faial/ast_and_shims/test_46_faial_drf_race_witness_formatting_and_qf.cu"),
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
            load_fixture("faial/ast_and_shims/test_47_faial_fold_preserves_lambda_captures_and.cu"),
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
            load_fixture("faial/ast_and_shims/test_47_faial_fold_preserves_lambda_captures_and_02.cu"),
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
            load_fixture("faial/ast_and_shims/test_54_faial_profiler_and_nvtx_shims_live.cu"),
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
            "    int idx = ((tid % M_stride) ^ (tid / M_stride)) + (tid & 31);\n"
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
            load_fixture("faial/ast_and_shims/test_59_faial_abs_source_nonparam_cost_notes_and.cu"),
            encoding="utf-8",
        )
        out_j = self.td / "fa_rel.json"
        r = subprocess.run(
            [sys.executable, str(DIAG), "faial", "src/sub/k_bitshift_lut.cu", "--mode", "all", "-b", "128", "--out", str(out_j)],
            cwd=str(self.td),
            capture_output=True,
            text=True,
            check=False,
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
            load_fixture("faial/ast_and_shims/test_61_faial_rejected_kernel_reported_and_disti.cu"),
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
            load_fixture("faial/ast_and_shims/test_61_faial_rejected_kernel_reported_and_disti_02.cu"),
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
            load_fixture("faial/ast_and_shims/test_61_faial_rejected_kernel_reported_and_disti_03.cu"),
            encoding="utf-8",
        )
        out_tpl = self.td / "fa_tpl.json"
        r3 = run_diag("faial", str(cuh_tpl), "--mode", "drf", "-b", "32", "--out", str(out_tpl), check=False)
        d3 = json.loads(out_tpl.read_text(encoding="utf-8"))
        self.assertEqual(r3.returncode, 1)
        self.assertEqual(d3["drf"]["verdict"], "EMPTY_KERNELS", d3["drf"])
        self.assertTrue(any("--instantiate" in f for f in d3["failures"]), d3["failures"])

    def test_62_faial_cost_struct_field_undef_var_downgraded_to_note_no_bogus_p_cfg(self) -> None:
        # Contract: `undefined variable: cfg.V` from a by-value POD struct parameter MUST capture
        # `cfg.V` (not truncate at `.` to `cfg`!) and downgrade to `[NOTE]` on a clean run instead
        # of failing with `FAIAL_COST_BC_WARNING` / bogus `-p cfg=128`.
        from gpu_diag_lib.docker_tool import docker_daemon_ready
        if not docker_daemon_ready()[0]:
            self.skipTest("Docker daemon unavailable")

        cu = self.td / "k_struct_cfg.cu"
        cu.write_text(
            "#include <cuda_runtime.h>\n"
            "struct TileCfg { int V; int stride; };\n"
            "__global__ void k_struct_smem(const int* __restrict__ in, int* __restrict__ out, TileCfg cfg) {\n"
            "    __shared__ int sm[128];\n"
            "    int tid = threadIdx.x;\n"
            "    sm[tid] = in[tid];\n"
            "    __syncthreads();\n"
            "    int idx = (tid / cfg.V) * cfg.stride;\n"
            "    out[tid] = sm[idx & 127];\n"
            "}\n",
            encoding="utf-8",
        )
        out_j = self.td / "fa_struct.json"
        r = run_diag("faial", str(cu), "--mode", "all", "-b", "128", "--out", str(out_j), check=False)
        self.assertEqual(r.returncode, 0, f"Struct-field cfg.V should downgrade to NOTE, not FAIL:\n{r.stdout}\n{r.stderr}")
        d = json.loads(out_j.read_text(encoding="utf-8"))
        self.assertTrue(d["passed"], d["failures"])
        self.assertFalse(any("-p cfg=" in n for n in d["notes"]), f"Bogus -p cfg= hint emitted: {d['notes']}")
        self.assertTrue(any("cfg.V" in n for n in d["notes"]), f"Expected cfg.V non-param note: {d['notes']}")

    def test_63_faial_isolates_target_file_from_transitive_header_kernels_and_keeps_wrappers(self) -> None:
        # Contract:
        # 1) When a target file defines >=1 __global__ kernel AND #includes a header defining another
        #    __global__ kernel, `gpu_diag.py faial` isolates the target file's own kernel(s) by default
        #    and emits an isolation `[NOTE]`; `--include-header-kernels` restores analyzing both.
        # 2) When a thin wrapper `.cu` defines 0 __global__ kernels of its own and only #includes a `.cuh`,
        #    all kernels from the included `.cuh` MUST still be analyzed (no empty-kernels regression).
        from gpu_diag_lib.docker_tool import docker_daemon_ready
        if not docker_daemon_ready()[0]:
            self.skipTest("Docker daemon unavailable")

        hdr = self.td / "helper_hdr.cuh"
        hdr.write_text(
            "#include <cuda_runtime.h>\n"
            "__global__ void k_from_hdr(int* p) { int tid = threadIdx.x; p[tid] = tid; }\n",
            encoding="utf-8",
        )
        src = self.td / "target_own.cu"
        src.write_text(
            '#include "helper_hdr.cuh"\n'
            "__global__ void k_target_own(int* q) { int tid = threadIdx.x; q[tid] = tid + 1; }\n",
            encoding="utf-8",
        )
        wrap = self.td / "thin_wrapper.cu"
        wrap.write_text('#include "helper_hdr.cuh"\n', encoding="utf-8")

        out_iso = self.td / "fa_iso.json"
        r_iso = run_diag("faial", str(src), "--mode", "drf", "-b", "32", "-I", str(self.td), "--out", str(out_iso))
        self.assertEqual(r_iso.returncode, 0, r_iso.stdout + r_iso.stderr)
        d_iso = json.loads(out_iso.read_text(encoding="utf-8"))
        self.assertEqual(d_iso["kernels_analyzed"], ["k_target_own"])
        self.assertTrue(any("helper_hdr.cuh" in n and "--include-header-kernels" in n for n in d_iso["notes"]), d_iso["notes"])

        out_all = self.td / "fa_inc_hdr.json"
        r_all = run_diag(
            "faial", str(src), "--mode", "drf", "-b", "32", "-I", str(self.td),
            "--include-header-kernels", "--out", str(out_all),
        )
        self.assertEqual(r_all.returncode, 0, r_all.stdout + r_all.stderr)
        d_all = json.loads(out_all.read_text(encoding="utf-8"))
        self.assertEqual(sorted(d_all["kernels_analyzed"]), ["k_from_hdr", "k_target_own"])

        out_wrap = self.td / "fa_wrap.json"
        r_wrap = run_diag("faial", str(wrap), "--mode", "drf", "-b", "32", "-I", str(self.td), "--out", str(out_wrap))
        self.assertEqual(r_wrap.returncode, 0, r_wrap.stdout + r_wrap.stderr)
        d_wrap = json.loads(out_wrap.read_text(encoding="utf-8"))
        self.assertEqual(d_wrap["kernels_analyzed"], ["k_from_hdr"])
