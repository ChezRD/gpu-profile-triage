"""Patched cost flags, inline PTX, edge cases, and wave2/cycle2 contracts."""
from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

from ..fixtures import load_fixture
from ..helpers import DIAG, _docker_daemon_ok, run_diag


class FaialPtxAndContractsMixin:
    @unittest.skipUnless(_docker_daemon_ok(), "Docker daemon required for live Faial E2E")
    def test_100_faial_patched_cost_uses_native_ignore_warp_ops_without_warp_shim_header(self) -> None:
        sys.path.insert(0, str(DIAG.parent))
        from gpu_diag_lib import faial_tool

        cu = self.td / "shfl_native_cost.cu"
        cu.write_text(
            load_fixture("faial/ptx_and_contracts/test_100_faial_patched_cost_uses_native_ignore_w.cu"),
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
            load_fixture("faial/ptx_and_contracts/test_102_faial_inline_ptx_ldmatrix_cpasync_bc_dr.cu"),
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
            load_fixture("faial/ptx_and_contracts/test_102_faial_inline_ptx_ldmatrix_cpasync_bc_dr_02.cu"),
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
            load_fixture("faial/ptx_and_contracts/test_102_faial_inline_ptx_ldmatrix_cpasync_bc_dr_03.cu"),
            encoding="utf-8",
        )
        r_race = run_diag("faial", str(cu_race), "--mode", "drf", "-b", "32", check=False)
        self.assertEqual(r_race.returncode, 1, r_race.stdout + r_race.stderr)
        self.assertIn("FAIAL_DRF_RACE", r_race.stdout)

    def test_99_faial_ast_edge_cases_and_mixed_launch_bounds_reverify_rc(self) -> None:
        """Contract: faial_ast preserves &kVal, rejects non-int types/ref memcpy/ambiguous FQNs, reads CUDALaunchBoundsAttr,
        avoids fatal-regex filename FPs, and mixed-LB re-verify resets rc=0 on clean re-verify."""
        from gpu_diag_lib.faial_ast import (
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
        from gpu_diag_lib.docker_tool import docker_daemon_ready
        if docker_daemon_ready()[0]:
            cu_mix = self.td / "mixed_lb_reverify.cu"
            cu_mix.write_text(
                load_fixture("faial/ptx_and_contracts/test_99_faial_ast_edge_cases_and_mixed_launch_bo.cu"),
                encoding="utf-8",
            )
            r_mix = run_diag("faial", str(cu_mix), "--mode", "drf", "-b", "128", check=False)
            self.assertEqual(r_mix.returncode, 0, msg=r_mix.stdout + r_mix.stderr)
            self.assertIn("DRF: PASS", r_mix.stdout)

    def test_faial_ptx_shared_cta_ref_memcpy_and_sync_contracts(self) -> None:
        from gpu_diag_lib import faial_ast, sync_tool
        from gpu_diag_lib.docker_tool import docker_daemon_ready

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
                load_fixture("faial/ptx_and_contracts/test_faial_ptx_shared_cta_ref_memcpy_and_s.cu"),
                encoding="utf-8",
            )
            r_cta = run_diag("faial", str(cu_cta), "--mode", "drf", "-b", "32", "-p", "src_sz=0", check=False)
            self.assertEqual(r_cta.returncode, 1, r_cta.stdout + r_cta.stderr)
            self.assertIn("FAIAL_DRF_RACE", r_cta.stdout)

    def test_faial_ast_ptx8_atomic_and_sync_interproc_contracts(self) -> None:
        from gpu_diag_lib import faial_ast, sync_tool
        from gpu_diag_lib.docker_tool import docker_daemon_ready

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
            load_fixture("faial/ptx_and_contracts/test_faial_ast_ptx8_atomic_and_sync_inter.cu")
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
                load_fixture("faial/ptx_and_contracts/test_faial_ast_ptx8_atomic_and_sync_inter_02.cu"),
                encoding="utf-8",
            )
            r_st = run_diag("faial", str(cu_st), "--mode", "drf", "-b", "32", check=False)
            self.assertEqual(r_st.returncode, 1, r_st.stdout + r_st.stderr)
            self.assertIn("FAIAL_DRF_RACE", r_st.stdout)

            cu_m16 = self.td / "c2_ldm_m16n16.cu"
            cu_m16.write_text(
                load_fixture("faial/ptx_and_contracts/test_faial_ast_ptx8_atomic_and_sync_inter_03.cu"),
                encoding="utf-8",
            )
            r_m16 = run_diag("faial", str(cu_m16), "--mode", "drf", "-b", "32", check=False)
            self.assertEqual(r_m16.returncode, 1, r_m16.stdout + r_m16.stderr)

            cu_bar = self.td / "c2_bar_cta_and_atomic64.cu"
            cu_bar.write_text(
                load_fixture("faial/ptx_and_contracts/test_faial_ast_ptx8_atomic_and_sync_inter_04.cu"),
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
