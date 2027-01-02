"""Contract and live cross-rung tests for `gpu_diag.py codegen --rungs` portable bundles."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from ..fixtures import load_fixture

SKILL_DIR = Path(__file__).resolve().parents[3]
SCRIPTS_DIR = SKILL_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from gpu_diag_lib.codegen_multirung import emit_multirung_bundle, parse_rungs_spec  # noqa: E402
from gpu_diag_lib.codegen_wave import SUPPORTED_RUNGS  # noqa: E402
from gpu_diag_lib.ptxas_tool import nvcc_arch_flags  # noqa: E402

GPU_DIAG = SCRIPTS_DIR / "gpu_diag.py"
CUDA_ARCH_GUARD_RE = re.compile(r"^\s*#\s*(?:if|ifdef|ifndef|elif)\b.*__CUDA_ARCH__", re.MULTILINE)


class CodegenMultiRungTests(unittest.TestCase):
    def test_01_parse_rungs_and_cli_fail_closed(self) -> None:
        self.assertEqual(parse_rungs_spec("all"), list(SUPPORTED_RUNGS))
        self.assertEqual(parse_rungs_spec("r2b_ada,r0_dp4a,r2b_ada"), ["r2b_ada", "r0_dp4a"])
        with self.assertRaises(ValueError):
            parse_rungs_spec("sm_99_bogus")
        with self.assertRaises(ValueError):
            parse_rungs_spec("")

        with tempfile.TemporaryDirectory(prefix="cg_mr_cli_") as td:
            out = Path(td) / "bundle"
            # --rungs without --emit-bundle
            r1 = subprocess.run(
                [sys.executable, str(GPU_DIAG), "codegen", "--rungs", "all"],
                capture_output=True, text=True,
                check=False,
            )
            self.assertNotEqual(r1.returncode, 0)
            # --rungs combined with --sm
            r2 = subprocess.run(
                [sys.executable, str(GPU_DIAG), "codegen", "--rungs", "all", "--sm", "sm_89", "--emit-bundle", str(out)],
                capture_output=True, text=True,
                check=False,
            )
            self.assertNotEqual(r2.returncode, 0)
            # invalid rung name
            r3 = subprocess.run(
                [sys.executable, str(GPU_DIAG), "codegen", "--rungs", "bad_rung", "--emit-bundle", str(out)],
                capture_output=True, text=True,
                check=False,
            )
            self.assertNotEqual(r3.returncode, 0)
            # attn=mla on single incompatible rung fails closed
            with self.assertRaises(ValueError):
                emit_multirung_bundle(
                    out_dir=out / "mla_fail",
                    rungs="r0_dp4a",
                    fusion_level="L1",
                    model_traits="attn=mla",
                    verify=False,
                )
            # attn=mla across multi-rung records skip honestly and emits compatible rung
            mla_man = emit_multirung_bundle(
                out_dir=out / "mla_ok",
                rungs="r0_dp4a,r2b_ada",
                fusion_level="L1",
                model_traits="attn=mla",
                verify=False,
            )
            self.assertTrue(mla_man["passed"])
            self.assertEqual(mla_man["emitted_rungs"], ["r2b_ada"])
            self.assertEqual([s["rung"] for s in mla_man["skipped_rungs"]], ["r0_dp4a"])

    def test_02_all_rungs_bundle_ptxas_cmake_and_dispatch(self) -> None:
        with tempfile.TemporaryDirectory(prefix="cg_mr_all_") as td:
            out = Path(td) / "bundle"
            manifest = emit_multirung_bundle(
                out_dir=out,
                rungs="all",
                fusion_level="L1",
                model_traits="act=swiglu,norm=qk_norm,moe=dense_topk,recur=gdn",
                verify=True,
            )
            self.assertEqual(manifest["emitted_rungs"], list(SUPPORTED_RUNGS))
            self.assertEqual(manifest["skipped_rungs"], [])
            self.assertTrue(
                manifest["passed"],
                msg=json.dumps({
                    "deep_verify": manifest.get("deep_verify"),
                    "failed_kernels": [
                        (r, k["role"], k["ptxas"].get("failures"))
                        for r, rm in manifest["rungs"].items()
                        for k in rm["kernels"]
                        if not k["passed"]
                    ],
                }, indent=2),
            )
            self.assertIsNotNone(manifest["deep_verify"])
            self.assertTrue(manifest["deep_verify"]["passed"], manifest["deep_verify"])
            self.assertGreater(manifest["deep_verify"]["audit_checked"], 0)
            self.assertGreater(manifest["deep_verify"]["sass_checked"], 0)
            self.assertEqual(manifest["deep_verify"]["sass_failures"], [])
            self.assertGreater(manifest["deep_verify"]["faial_checked"], 0)
            self.assertEqual(manifest["deep_verify"]["faial_failures"], [])
            self.assertTrue((out / "CMakeLists.txt").is_file())
            self.assertTrue((out / "bundle_manifest.json").is_file())
            self.assertTrue((out / "common" / "primitives.cuh").is_file())
            self.assertTrue((out / "common" / "dispatch.hpp").is_file())
            self.assertGreater(manifest["common"]["primitive_count"], 0)
            self.assertGreater(manifest["common"]["shared_section_count"], 0)
            disp_txt = (out / "common" / "dispatch.hpp").read_text(encoding="utf-8")

            all_knames: set[str] = set()
            skill_str = str(SKILL_DIR)
            for p in out.rglob("*"):
                if not p.is_file() or (p.suffix not in (".cuh", ".cu", ".hpp", ".cmake") and p.name != "CMakeLists.txt"):
                    continue
                txt = p.read_text(encoding="utf-8")
                self.assertIsNone(CUDA_ARCH_GUARD_RE.search(txt), f"Forbidden __CUDA_ARCH__ in {p}")
                self.assertNotIn(skill_str, txt, f"Leaked skill path in {p}")

            for r in SUPPORTED_RUNGS:
                rdir = out / "rungs" / r
                self.assertTrue((rdir / "primitives.cuh").is_file())
                self.assertTrue((rdir / "overrides.cuh").is_file())
                self.assertTrue((rdir / "rung.cmake").is_file())
                rm = manifest["rungs"][r]
                self.assertTrue(rm["passed"], f"Rung {r} failed")
                for k in rm["kernels"]:
                    self.assertNotIn(k["kernel_name"], all_knames)
                    all_knames.add(k["kernel_name"])
                    self.assertIn(f"void {k['kernel_name']}(", disp_txt, f"Missing CUDA decl for {k['kernel_name']} in dispatch.hpp")
                    self.assertEqual(k["ptxas"]["stack_bytes"], 0, f"{r}/{k['role']} stack != 0")
                    self.assertEqual(k["ptxas"]["spill_stores"], 0, f"{r}/{k['role']} spill_stores != 0")
                    self.assertEqual(k["ptxas"]["spill_loads"], 0, f"{r}/{k['role']} spill_loads != 0")

            # Verify pure host C++20 compilation of ONE unchanged consumer across ALL emitted rungs (zero #if CG_HAS_ROLE_PROJ_*)
            cxx = shutil.which("g++") or shutil.which("c++")
            if cxx:
                host_cpp = Path(td) / "host_check.cpp"
                host_exe = Path(td) / "host_check"
                host_cpp.write_text(
                    '#include <cstring>\n'
                    '#include "dispatch.hpp"\n'
                    'int main() {\n'
                    '    constexpr CgRungInfo info = cg_active_rung();\n'
                    '    return (info.rung != nullptr && info.sm_num >= 61 && CG_HAS_ROLE_PROJ_DECODE == 1 && CG_HAS_ROLE_ATTN_DECODE == 1) ? 0 : 1;\n'
                    '}\n',
                    encoding="utf-8",
                )
                for r in SUPPORTED_RUNGS:
                    rdef = f"CG_TARGET_RUNG_{r.upper()}"
                    rc = subprocess.run(
                        [cxx, "-std=c++20", "-Wall", "-Wextra", "-Werror", f"-D{rdef}=1",
                         "-I", str(out / "common"), str(host_cpp), "-o", str(host_exe)],
                        capture_output=True, text=True,
                        check=False,
                    )
                    self.assertEqual(rc.returncode, 0, f"host dispatch compile failed on {r}: {rc.stderr}")
                    run_h = subprocess.run([str(host_exe)], capture_output=True, text=True, check=False)
                    self.assertEqual(run_h.returncode, 0, f"host dispatch run failed on {r}")

                # Single unmodified consumer for unified `proj` across all sm_80+ rungs (zero role-rename branches)
                proj_cpp = Path(td) / "proj_check.cpp"
                proj_exe = Path(td) / "proj_check"
                proj_cpp.write_text(
                    '#include "dispatch.hpp"\n'
                    'int main() {\n'
                    '    constexpr CgKernelLaunchSpec sp = cg_role_spec_proj();\n'
                    '    return (CG_HAS_ROLE_PROJ == 1 && sp.threads >= 32) ? 0 : 1;\n'
                    '}\n',
                    encoding="utf-8",
                )
                for r in ("r2_ampere", "r2b_ada", "r3_hopper", "r4_bw_dc", "r5_bw_rtx"):
                    rdef = f"CG_TARGET_RUNG_{r.upper()}"
                    rc = subprocess.run(
                        [cxx, "-std=c++20", "-Wall", "-Wextra", "-Werror", f"-D{rdef}=1",
                         "-I", str(out / "common"), str(proj_cpp), "-o", str(proj_exe)],
                        capture_output=True, text=True,
                        check=False,
                    )
                    self.assertEqual(rc.returncode, 0, f"proj host compile failed on {r}: {rc.stderr}")
                    self.assertEqual(subprocess.run([str(proj_exe)], capture_output=True, text=True, check=False).returncode, 0)

            # Verify real CMake configure + static lib build + fail-closed invalid/legacy guards
            cmake = shutil.which("cmake")
            if cmake and shutil.which("nvcc"):
                gen = ["-G", "Ninja"] if shutil.which("ninja") else []
                bld_ok = Path(td) / "bld_r2b"
                c_ok = subprocess.run(
                    [cmake, "-S", str(out), "-B", str(bld_ok), *gen, "-DCG_TARGET_RUNG=r2b_ada"],
                    capture_output=True, text=True,
                    check=False,
                )
                self.assertEqual(c_ok.returncode, 0, f"cmake configure r2b_ada failed: {c_ok.stdout}\n{c_ok.stderr}")
                b_ok = subprocess.run([cmake, "--build", str(bld_ok)], capture_output=True, text=True, check=False)
                self.assertEqual(b_ok.returncode, 0, f"cmake build r2b_ada failed: {b_ok.stdout}\n{b_ok.stderr}")

                # Link CUDA consumer against libcg_kernels.a using dispatch.hpp
                nvcc_bin = shutil.which("nvcc")
                dev_cu = Path(td) / "dev_link.cu"
                dev_exe = Path(td) / "dev_link"
                dev_cu.write_text(
                    load_fixture("codegen/test_codegen_multirung/test_02_all_rungs_bundle_ptxas_cmake_and_dispatc.cu"),
                    encoding="utf-8",
                )
                lnk = subprocess.run(
                    [nvcc_bin, "-O3", "-std=c++20", *nvcc_arch_flags("sm_89"), "-DCG_TARGET_RUNG_R2B_ADA=1",
                     "-I", str(out / "common"), str(dev_cu), str(bld_ok / "libcg_kernels.a"), "-o", str(dev_exe)],
                    capture_output=True, text=True,
                    check=False,
                )
                self.assertEqual(lnk.returncode, 0, f"nvcc link failed: {lnk.stdout}\n{lnk.stderr}")
                run_d = subprocess.run([str(dev_exe)], capture_output=True, text=True, check=False)
                self.assertEqual(run_d.returncode, 0, f"dev_link failed: {run_d.stdout}\n{run_d.stderr}")

                # Invalid rung fails closed
                c_bad = subprocess.run(
                    [cmake, "-S", str(out), "-B", str(Path(td) / "bld_bad"), *gen, "-DCG_TARGET_RUNG=invalid_rung"],
                    capture_output=True, text=True,
                    check=False,
                )
                self.assertNotEqual(c_bad.returncode, 0)

                # Legacy r0_dp4a fails closed when host CUDA >= 13.0
                ver = subprocess.run([nvcc_bin, "--version"], capture_output=True, text=True, check=False)
                if "release 13." in ver.stdout:
                    c_leg = subprocess.run(
                        [cmake, "-S", str(out), "-B", str(Path(td) / "bld_leg"), *gen, "-DCG_TARGET_RUNG=r0_dp4a"],
                        capture_output=True, text=True,
                        check=False,
                    )
                    self.assertNotEqual(c_leg.returncode, 0)

    def test_03_l2_training_deep_verify_and_live_gpu_launch(self) -> None:
        with tempfile.TemporaryDirectory(prefix="cg_mr_l2_") as td:
            out = Path(td) / "bundle_l2"
            manifest = emit_multirung_bundle(
                out_dir=out,
                rungs="r2b_ada",
                fusion_level="L2",
                model_traits="act=swiglu,norm=qk_norm,recur=gdn",
                include_training=True,
                verify=True,
                deep_verify=True,
            )
            self.assertTrue(
                manifest["passed"],
                msg=json.dumps({
                    "deep_verify": manifest.get("deep_verify"),
                    "failed_kernels": [
                        (k["role"], k["ptxas"].get("failures"))
                        for k in manifest["rungs"]["r2b_ada"]["kernels"]
                        if not k["passed"]
                    ],
                }, indent=2),
            )
            self.assertIsNotNone(manifest["deep_verify"])
            self.assertTrue(manifest["deep_verify"]["passed"], manifest["deep_verify"])
            self.assertGreater(manifest["deep_verify"]["audit_checked"], 0)
            self.assertGreater(manifest["deep_verify"]["sass_checked"], 0)
            self.assertEqual(manifest["deep_verify"]["sass_failures"], [])
            self.assertGreater(manifest["deep_verify"]["faial_checked"], 0)
            self.assertEqual(manifest["deep_verify"]["faial_failures"], [])
            roles = set(manifest["roles"])
            self.assertTrue({"l2_graph_while", "l2_gate_up_act", "l2_down_resadd_norm"}.issubset(roles), roles)
            self.assertTrue(any(r.startswith("train_") for r in roles), roles)

            cmake = shutil.which("cmake")
            nvcc_bin = shutil.which("nvcc")
            if cmake and nvcc_bin:
                gen = ["-G", "Ninja"] if shutil.which("ninja") else []
                bld = Path(td) / "bld_l2"
                c_ok = subprocess.run(
                    [cmake, "-S", str(out), "-B", str(bld), *gen, "-DCG_TARGET_RUNG=r2b_ada"],
                    capture_output=True, text=True,
                    check=False,
                )
                self.assertEqual(c_ok.returncode, 0, f"cmake configure L2 failed: {c_ok.stderr}")
                b_ok = subprocess.run([cmake, "--build", str(bld)], capture_output=True, text=True, check=False)
                self.assertEqual(b_ok.returncode, 0, f"cmake build L2 failed: {b_ok.stdout}\n{b_ok.stderr}")

                # Live GPU launch of CG_KERNEL_L2_GRAPH_WHILE linked from libcg_kernels.a.
                run_cu = Path(td) / "live_launch.cu"
                run_exe = Path(td) / "live_launch"
                run_cu.write_text(
                    load_fixture("codegen/test_codegen_multirung/test_03_l2_training_deep_verify_and_live_gpu_lau.cu"),
                    encoding="utf-8",
                )
                lnk = subprocess.run(
                    [nvcc_bin, "-O3", "-std=c++20", *nvcc_arch_flags("sm_89"), "-DCG_TARGET_RUNG_R2B_ADA=1",
                     "-I", str(out / "common"), str(run_cu), str(bld / "libcg_kernels.a"), "-o", str(run_exe)],
                    capture_output=True, text=True,
                    check=False,
                )
                self.assertEqual(lnk.returncode, 0, f"nvcc link L2 failed: {lnk.stdout}\n{lnk.stderr}")
                exec_r = subprocess.run([str(run_exe)], capture_output=True, text=True, check=False)
                self.assertEqual(exec_r.returncode, 0, f"live GPU launch failed: {exec_r.stdout}\n{exec_r.stderr}")

    def test_04_per_kernel_multirung_bundle(self) -> None:
        from gpu_diag_lib.codegen_bundle_gate import verify_bundle

        cases = [
            {"name": "nvfp4_k16", "op": "imma", "quant": "nvfp4_k16", "min_rungs": 5},
            {"name": "int4_g128", "op": "imma", "quant": "int4_g128", "min_rungs": 5},
            {"name": "q4_k", "op": "gemv", "quant": "q4_k", "min_rungs": 7},
            {
                "name": "k5v4_d512",
                "op": "attn_decode",
                "quant": "k5v4_kv",
                "head_dim": 512,
                "split_kv": "auto",
                "min_rungs": 7,
            },
        ]
        cmake = shutil.which("cmake")
        nvcc_bin = shutil.which("nvcc")
        skill_str = str(SKILL_DIR)
        with tempfile.TemporaryDirectory(prefix="cg_mr_pk_") as td:
            for sp in cases:
                nm = str(sp["name"])
                out = Path(td) / nm
                kw = {k: v for k, v in sp.items() if k not in ("name", "min_rungs")}
                man = emit_multirung_bundle(
                    out_dir=out,
                    rungs="all",
                    verify=True,
                    deep_verify=True,
                    **kw,
                )
                self.assertTrue(man["passed"], f"{nm} failed: {man.get('deep_verify')}")
                self.assertGreaterEqual(len(man["emitted_rungs"]), int(sp["min_rungs"]), nm)
                for p in out.rglob("*"):
                    if not p.is_file() or (p.suffix not in (".cuh", ".cu", ".hpp", ".cmake") and p.name != "CMakeLists.txt"):
                        continue
                    txt = p.read_text(encoding="utf-8")
                    self.assertIsNone(CUDA_ARCH_GUARD_RE.search(txt), f"Forbidden __CUDA_ARCH__ in {p}")
                    self.assertNotIn(skill_str, txt, f"Leaked skill path in {p}")
                bv = verify_bundle(out, strict=True, check_fatbins=False)
                self.assertTrue(bv["passed"], f"bundle-verify failed on {nm}: {bv['failures']}")
                if cmake and nvcc_bin:
                    gen = ["-G", "Ninja"] if shutil.which("ninja") else []
                    bld = Path(td) / f"{nm}_bld"
                    c_ok = subprocess.run(
                        [cmake, "-S", str(out), "-B", str(bld), *gen, "-DCG_TARGET_RUNG=r2b_ada"],
                        capture_output=True, text=True, check=False,
                    )
                    self.assertEqual(c_ok.returncode, 0, f"cmake configure {nm} failed: {c_ok.stderr}")
                    b_ok = subprocess.run(
                        [cmake, "--build", str(bld), "--target", "cg_kernels", "cg_fatbins"],
                        capture_output=True, text=True, check=False,
                    )
                    self.assertEqual(b_ok.returncode, 0, f"cmake build {nm} failed: {b_ok.stdout}\n{b_ok.stderr}")

    def test_05_unified_role_abi_and_fail_closed_mismatch(self) -> None:
        from unittest.mock import patch

        from gpu_diag_lib import codegen_multirung as cmr
        from gpu_diag_lib.codegen_bundle_gate import verify_bundle
        from gpu_diag_lib.codegen_regime_basis import BUNDLE_SCHEMA_VERSION, can_rung_inherit_variant

        with tempfile.TemporaryDirectory(prefix="cg_mr_abi_") as td:
            out = Path(td) / "all_ext_l1"
            man = emit_multirung_bundle(
                out_dir=out,
                rungs="all_ext",
                fusion_level="L1",
                model_traits="act=swiglu,norm=qk_norm,moe=dense_topk,recur=gdn",
                include_training=True,
                verify=False,
            )
            self.assertTrue(man["passed"])
            self.assertEqual(man["schema_version"], BUNDLE_SCHEMA_VERSION)
            roles_spec = man["roles_spec"]
            self.assertIn("proj", roles_spec)
            self.assertIn("proj_decode", roles_spec)
            self.assertIn("proj_s4", roles_spec)
            self.assertNotIn("proj_ffn_s4", roles_spec)
            self.assertNotIn("proj_imma", roles_spec)
            self.assertNotIn("proj_gemv", roles_spec)
            self.assertNotIn("rung_isa_anchor", roles_spec)
            self.assertNotIn("train_opt", roles_spec)
            self.assertEqual(roles_spec["proj"]["weight_layout"], "int4_g128_nibble_f16")
            self.assertEqual(roles_spec["proj_decode"]["weight_layout"], "int4_g128_nibble_f16")
            self.assertEqual(roles_spec["attn_decode"]["kv_layout"], "k5v5_kv:paged_4k")
            for role, rs in roles_spec.items():
                self.assertIsInstance(rs.get("c_abi_params"), list, role)
                self.assertGreater(len(rs["c_abi_params"]), 0, role)
                shas = {
                    rm["role_tables"][role]["variants"][0]["abi_sha256"]
                    for rm in man["rungs"].values()
                    if role in rm["role_tables"]
                }
                self.assertEqual(len(shas), 1, f"Role `{role}` drifted ABI across rungs: {shas}")
                self.assertEqual(next(iter(shas)), rs["abi_sha256"], role)
            for no_s4 in ("r0_dp4a", "r0b_volta", "r1_turing", "r3_hopper", "r4_bw_dc", "r5_bw_rtx"):
                self.assertNotIn("proj_s4", man["rungs"][no_s4]["role_tables"])
            for illegal_s4 in ("r3_hopper", "r4_bw_dc", "r5_bw_rtx"):
                ok_s4, rsn_s4 = can_rung_inherit_variant(
                    illegal_s4, man["rungs"]["r2b_ada"]["role_tables"]["proj_s4"]["variants"][0]
                )
                self.assertFalse(ok_s4, illegal_s4)
                self.assertIn("imma_s4", rsn_s4)
            bv = verify_bundle(out, strict=False, check_fatbins=False)
            self.assertTrue(bv["passed"], f"all_ext bundle-verify failed: {bv['failures']}")

            # Tampered roles_spec c_abi_params vs abi_sha256 must fail closed in bundle-verify
            tampered_man = json.loads((out / "bundle_manifest.json").read_text(encoding="utf-8"))
            tampered_man["roles_spec"]["proj_decode"]["c_abi_params"][0]["c_type"] = "double*"
            (out / "bundle_manifest.json").write_text(json.dumps(tampered_man, indent=2), encoding="utf-8")
            bv_bad = verify_bundle(out, strict=False, check_fatbins=False)
            self.assertFalse(bv_bad["passed"])
            self.assertTrue(any("BUNDLE_ROLE_ABI_HASH_MISMATCH" in f for f in bv_bad["failures"]), bv_bad["failures"])

            # Cross-rung ABI drift must fail closed inside emit_multirung_bundle itself
            real_extract = cmr.extract_global_c_abi
            call_cnt = {"n": 0}

            def _drifting_extract(src: str, sym: str):
                params = real_extract(src, sym)
                call_cnt["n"] += 1
                if call_cnt["n"] == 2 and params:
                    mut = [dict(p) for p in params]
                    mut[-1] = {**mut[-1], "c_type": "float", "kind": "f32"}
                    return mut
                return params

            with (
                patch.object(cmr, "extract_global_c_abi", side_effect=_drifting_extract),
                self.assertRaisesRegex(RuntimeError, "ABI mismatch"),
            ):
                emit_multirung_bundle(
                    out_dir=Path(td) / "drift_fail",
                    rungs="r2_ampere,r2b_ada",
                    op="gemv",
                    quant="q4_0",
                    verify=False,
                )

            # Non-POD struct parameter by value must fail closed at emit time
            def _struct_extract(_src: str, _sym: str):
                return [{"name": "cfg", "c_type": "BadCfg", "kind": "struct:BadCfg", "ptr_depth": 0, "is_const": False, "align": 4}]

            with (
                patch.object(cmr, "extract_global_c_abi", side_effect=_struct_extract),
                self.assertRaisesRegex(RuntimeError, "Non-flat C ABI"),
            ):
                emit_multirung_bundle(
                    out_dir=Path(td) / "struct_fail",
                    rungs="r2b_ada",
                    op="gemv",
                    quant="q4_0",
                    verify=False,
                )

    def test_06_regime_variants_nvfp4_and_int4_g128_matrix(self) -> None:
        from gpu_diag_lib.codegen_bundle_gate import verify_bundle
        from gpu_diag_lib.codegen_policy import synthesize_policies
        from gpu_diag_lib.codegen_regime_basis import REGIME_M_BOUNDS

        for q in ("nvfp4_k16", "nvfp4_qmma", "int4_g128"):
            pl = synthesize_policies(
                op="imma", sm="sm_89", quant=q, include_regime_basis=True, max_candidates=12
            )
            self.assertGreaterEqual(len(pl["candidates"]), 2, q)
            for c in pl["candidates"]:
                self.assertIn(c.get("regime"), REGIME_M_BOUNDS, (q, c.get("name")))
        pl_i4 = synthesize_policies(
            op="imma", sm="sm_89", quant="int4_g128", include_regime_basis=True, max_candidates=12
        )
        i4_regimes = {c["regime"] for c in pl_i4["candidates"]}
        self.assertTrue({"small_m", "mid_m"}.issubset(i4_regimes), i4_regimes)

        with tempfile.TemporaryDirectory(prefix="cg_mr_var_") as td:
            for nm, quant in (("nvfp4_k16", "nvfp4_k16"), ("int4_g128", "int4_g128")):
                out1 = Path(td) / f"{nm}_v1"
                m1 = emit_multirung_bundle(
                    out_dir=out1, rungs="r2b_ada", op="imma", quant=quant, variants="1", verify=True, deep_verify=True
                )
                self.assertTrue(m1["passed"], m1.get("deep_verify"))
                v1 = m1["rungs"]["r2b_ada"]["role_tables"]["imma"]["variants"]
                self.assertEqual(len(v1), 1, nm)
                self.assertTrue(verify_bundle(out1, strict=True)["passed"])

                out_a = Path(td) / f"{nm}_va"
                out_b = Path(td) / f"{nm}_vb"
                ma = emit_multirung_bundle(
                    out_dir=out_a, rungs="r2b_ada", op="imma", quant=quant, variants="regime", verify=True, deep_verify=True
                )
                mb = emit_multirung_bundle(
                    out_dir=out_b, rungs="r2b_ada", op="imma", quant=quant, variants="regime", verify=False, deep_verify=False
                )
                self.assertTrue(ma["passed"], f"{nm} regime failed: {ma.get('deep_verify')}")
                ta = ma["rungs"]["r2b_ada"]["role_tables"]["imma"]
                tb = mb["rungs"]["r2b_ada"]["role_tables"]["imma"]
                va = ta["variants"]
                self.assertGreaterEqual(len(va), 2, nm)
                self.assertLessEqual(len(va), 6, nm)
                cfg_shas = [v["config_sha256"] for v in va]
                self.assertEqual(len(cfg_shas), len(set(cfg_shas)), f"{nm} duplicate config_sha256")
                abi_shas = {v["abi_sha256"] for v in va}
                self.assertEqual(len(abi_shas), 1, f"{nm} ABI drift across variants")
                self.assertEqual(ta["table_sha256"], tb["table_sha256"], f"{nm} non-deterministic table_sha256")
                for v in va:
                    self.assertTrue(v["verification"]["ptxas_ok"], (nm, v["symbol"]))
                    self.assertEqual(v["verification"]["stack_bytes"], 0, (nm, v["symbol"]))
                    self.assertEqual(v["verification"]["spills"], 0, (nm, v["symbol"]))
                if nm == "int4_g128":
                    self.assertTrue({"small_m", "mid_m"}.issubset({v["regime"] for v in va}), [v["regime"] for v in va])
                bv_a = verify_bundle(out_a, strict=True)
                self.assertTrue(bv_a["passed"], f"{nm} bundle-verify failed: {bv_a['failures']}")

    def test_07_all_10_sm_subrung_routing_and_ptxas_occ(self) -> None:
        from gpu_diag_lib.codegen_policy import synthesize_policies
        from gpu_diag_lib.codegen_policy_parts.reg_budget import estimate_occupancy_breakdown
        from gpu_diag_lib.codegen_tool import render_kernel_source
        from gpu_diag_lib.ptxas_tool import run_ptxas_matrix

        all10 = ["sm_61", "sm_70", "sm_75", "sm_80", "sm_86", "sm_89", "sm_90a", "sm_100a", "sm_120a", "sm_121a"]
        expected_caps = {
            "sm_61": (98304, 64),
            "sm_70": (98304, 64),
            "sm_75": (65536, 32),
            "sm_80": (167936, 64),
            "sm_86": (102400, 48),
            "sm_89": (102400, 48),
            "sm_90a": (233472, 64),
            "sm_100a": (233472, 64),
            "sm_120a": (102400, 48),
            "sm_121a": (102400, 48),
        }
        for sm, (exp_smem, exp_w) in expected_caps.items():
            pl = synthesize_policies(op="gemv", sm=sm, quant="int4_g128")
            self.assertEqual(pl["hw_caps"]["max_smem_per_sm"], exp_smem, sm)
            self.assertEqual(pl["hw_caps"]["max_warps_per_sm"], exp_w, sm)
            occ = estimate_occupancy_breakdown(sm, 64, 0, 128)
            self.assertNotEqual(occ["limiting_factor"], "invalid", sm)
            self.assertGreater(occ["ctas"], 0, sm)
            self.assertLessEqual(occ["warps"], exp_w, sm)
        self.assertEqual(estimate_occupancy_breakdown("sm_86", 64, 131072, 256)["ctas"], 0)
        self.assertGreaterEqual(estimate_occupancy_breakdown("sm_80", 64, 131072, 256)["ctas"], 1)

        # Verify all_ext C++20 `cg_rung_for_sm` and CMakeLists `auto` dispatch map all 10 SMs accurately
        with tempfile.TemporaryDirectory(prefix="cg_mr_10sm_") as td:
            out = Path(td) / "b_ext"
            emit_multirung_bundle(out_dir=out, rungs="all_ext", op="gemv", quant="int4_g128", verify=False)
            cm = (out / "CMakeLists.txt").read_text(encoding="utf-8")
            self.assertIn('(_cg_sm_int GREATER_EQUAL 86)\n                set(CG_TARGET_RUNG "r2_ampere")', cm)
            self.assertIn('(_cg_sm_int GREATER_EQUAL 80)\n                set(CG_TARGET_RUNG "r2_ampere_dc")', cm)
            self.assertIn('(_cg_sm_int GREATER_EQUAL 70)\n                set(CG_TARGET_RUNG "r0b_volta")', cm)
            auto_blk = cm[cm.index('STREQUAL "auto"'):]
            self.assertLess(auto_blk.index('"r2_ampere"'), auto_blk.index('"r2_ampere_dc"'))
            cxx = shutil.which("g++") or shutil.which("c++")
            if cxx:
                drv = Path(td) / "rung_map.cpp"
                exe = Path(td) / "rung_map"
                drv.write_text(
                    load_fixture("codegen/multirung/rung_sm_map_driver.cpp"),
                    encoding="utf-8",
                )
                subprocess.run(
                    [cxx, "-std=c++20", "-Wall", "-Wextra", "-Werror", "-DCG_TARGET_RUNG_R2B_ADA=1",
                     "-I", str(out / "common"), str(drv), "-o", str(exe)],
                    capture_output=True, text=True, check=True,
                )
                res_m = subprocess.run([str(exe)], capture_output=True, text=True, check=False)
                self.assertEqual(res_m.returncode, 0, f"cg_rung_for_sm mismatch at sm_{res_m.returncode}")

            # Live ptxas-matrix across all 10 SMs (gemv) and all 7 sm_80+ SMs (imma)
            pl_g = synthesize_policies(op="gemv", sm="sm_61", quant="int4_g128")
            cg = pl_g["candidates"][0]
            cu_g = Path(td) / "g_all10.cu"
            cu_g.write_text(render_kernel_source(plan=pl_g, cand=cg, kernel_name="k_g_all10", standalone=True), encoding="utf-8")
            pm_g = run_ptxas_matrix(cu_g, archs=all10, max_regs=int(cg["max_regs"]), block_threads=int(cg["threads"]), use_fast_math=False)
            self.assertTrue(pm_g["passed"], pm_g["failures"])
            self.assertEqual(len(pm_g["rows"]), 10)
            for row in pm_g["rows"]:
                self.assertEqual(row["stack_bytes"], 0, row)
                self.assertEqual(row["spill_stores"], 0, row)
                self.assertEqual(row["spill_loads"], 0, row)

            pl_i = synthesize_policies(op="imma", sm="sm_86", quant="int4_g128")
            ci = pl_i["candidates"][0]
            cu_i = Path(td) / "i_sm80p.cu"
            cu_i.write_text(render_kernel_source(plan=pl_i, cand=ci, kernel_name="k_i_sm80p", standalone=True), encoding="utf-8")
            pm_i = run_ptxas_matrix(
                cu_i,
                archs=["sm_80", "sm_86", "sm_89", "sm_90a", "sm_100a", "sm_120a", "sm_121a"],
                max_regs=int(ci["max_regs"]),
                block_threads=int(ci["threads"]),
                use_fast_math=False,
            )
            self.assertTrue(pm_i["passed"], pm_i["failures"])
            for row in pm_i["rows"]:
                self.assertEqual(row["stack_bytes"], 0, row)
                self.assertEqual(row["spill_stores"], 0, row)
                self.assertEqual(row["spill_loads"], 0, row)

    def test_08_proj_s8_cross_rung_native_isa_sass_and_parity(self) -> None:
        from gpu_diag_lib.codegen_bench import render_bench_harness
        from gpu_diag_lib.codegen_bundle_gate import verify_bundle
        from gpu_diag_lib.codegen_policy import synthesize_policies
        from gpu_diag_lib.codegen_tool import render_kernel_source
        from gpu_diag_lib.codegen_tool_parts.verify import _compile_cubin_for_audit
        from gpu_diag_lib.faial_tool import run_faial
        from gpu_diag_lib.ptxas_tool import run_ptxas_matrix
        from gpu_diag_lib.sanitize_tool import run_sanitize
        from gpu_diag_lib.sass_verify import verify_sass_binary

        expected_sass = {
            "r0_dp4a": ("sm_61", ["dp4a_s8", "zero_spills"]),
            "r0b_volta": ("sm_70", ["hmma_884", "zero_spills"]),
            "r1_turing": ("sm_75", ["imma_8816_s8", "zero_spills"]),
            "r2_ampere_dc": ("sm_80", ["imma_s8_sm80", "zero_spills"]),
            "r2_ampere": ("sm_86", ["imma_s8", "zero_spills"]),
            "r2b_ada": ("sm_89", ["imma_s8", "zero_spills"]),
            "r3_hopper": ("sm_90a", ["wgmma_mma", "pdl_gdc", "pdl_wait", "zero_spills"]),
            "r4_bw_dc": ("sm_100a", ["tcgen05_utcmma", "pdl_gdc", "pdl_wait", "zero_spills"]),
            "r5_bw_rtx": ("sm_120a", ["imma_s8", "zero_spills"]),
        }
        with tempfile.TemporaryDirectory(prefix="cg_mr_s8_") as td:
            out = Path(td) / "all_ext_s8"
            man = emit_multirung_bundle(
                out_dir=out,
                rungs="all_ext",
                fusion_level="L1",
                verify=False,
            )
            self.assertTrue(man["passed"])
            roles_spec = man["roles_spec"]
            self.assertIn("proj_s8", roles_spec)
            self.assertEqual(roles_spec["proj_s8"]["weight_layout"], "int8_rowmajor_f32")
            exp_abi = roles_spec["proj_s8"]["abi_sha256"]
            bv = verify_bundle(out, strict=False, check_fatbins=False)
            self.assertTrue(bv["passed"], bv["failures"])

            # Verify every single rung's proj_s8 shares 1 flat C ABI, 0 B stack/spills, and exact native SASS opcode.
            common_dir = out / "common"
            for r_id, (anchor_sm, methods) in expected_sass.items():
                rm = man["rungs"][r_id]
                self.assertIn("proj_s8", rm["role_tables"], r_id)
                vr = rm["role_tables"]["proj_s8"]["variants"][0]
                self.assertEqual(vr["abi_sha256"], exp_abi, r_id)
                cu_p = out / vr["path"]
                rdir = out / "rungs" / r_id
                pm = run_ptxas_matrix(
                    cu_p,
                    archs=[anchor_sm],
                    include_dirs=[common_dir, rdir],
                    max_regs=int(vr["launch"]["max_regs"]),
                    block_threads=int(vr["launch"]["threads_per_cta"]),
                    use_fast_math=False,
                )
                self.assertTrue(pm["passed"], f"{r_id}/proj_s8 ptxas failed: {pm['failures']}")
                row = pm["rows"][0]
                self.assertEqual(row["stack_bytes"], 0, (r_id, row))
                self.assertEqual(row["spill_stores"], 0, (r_id, row))
                self.assertEqual(row["spill_loads"], 0, (r_id, row))
                cubin_path, comp_err = _compile_cubin_for_audit(
                    cu_p,
                    arch=anchor_sm,
                    max_regs=int(vr["launch"]["max_regs"]),
                    include_dirs=[common_dir, rdir],
                    work_dir=Path(td),
                )
                self.assertIsNotNone(cubin_path, f"{r_id} cubin compile failed: {comp_err}")
                sv = verify_sass_binary(cubin_path, methods)
                self.assertTrue(sv["passed"], f"{r_id}/proj_s8 sass-verify {methods} failed: {sv['failures']}")

            # Verify companion roles carrying credux_f32 (r4_bw_dc) and OMMA.SF+LDSM.MT1616 (r5_bw_rtx).
            for r_id, role, anchor_sm, methods in (
                ("r4_bw_dc", "rung_isa_tcgen05_utcimma", "sm_100a", ["tcgen05_utcmma", "credux_f32", "pdl_gdc", "zero_spills"]),
                ("r5_bw_rtx", "rung_isa_omma_sf_nvfp4", "sm_120a", ["omma_sf", "ldsm_mt1616", "zero_spills"]),
            ):
                vr = man["rungs"][r_id]["role_tables"][role]["variants"][0]
                cubin_path, comp_err = _compile_cubin_for_audit(
                    out / vr["path"],
                    arch=anchor_sm,
                    max_regs=int(vr["launch"]["max_regs"]),
                    include_dirs=[common_dir, out / "rungs" / r_id],
                    work_dir=Path(td),
                )
                self.assertIsNotNone(cubin_path, f"{r_id}/{role} cubin failed: {comp_err}")
                sv = verify_sass_binary(cubin_path, methods)
                self.assertTrue(sv["passed"], f"{r_id}/{role} sass-verify failed: {sv['failures']}")

            # Verify Faial strict-cost on portable proj_s8 rungs (r0_dp4a and r2b_ada)
            for r_id, anchor_sm in (("r0_dp4a", "sm_61"), ("r2b_ada", "sm_89")):
                vr = man["rungs"][r_id]["role_tables"]["proj_s8"]["variants"][0]
                fai = run_faial(
                    out / vr["path"],
                    mode="all",
                    block_dim=int(vr["launch"]["threads_per_cta"]),
                    arch=anchor_sm,
                    include_dirs=[common_dir, out / "rungs" / r_id],
                    strict_cost=True,
                )
                self.assertTrue(fai["passed"] and int(fai.get("cost_warning_count") or 0) == 0, f"{r_id}/proj_s8 faial: {fai}")

            # Live sm_89 CPU FP64 parity + --plant-fault + 4/4 compute-sanitizer on transposed_imma_s8 (r2b_ada proj_s8)
            pl = synthesize_policies(op="rung_isa", sm="sm_89", quant="transposed_imma_s8", m_dim=65, n_dim=67, k_dim=128)
            cd = pl["candidates"][0]
            k_src = render_kernel_source(plan=pl, cand=cd, kernel_name="k_proj_s8_parity", standalone=True)
            b_cu = Path(td) / "bench_s8.cu"
            b_exe = Path(td) / "bench_s8"
            b_cu.write_text(
                render_bench_harness(
                    plan=pl,
                    cand=cd,
                    kernel_name="k_proj_s8_parity",
                    kernel_include_name=None,
                    bench_filename="bench_s8.cu",
                    inline_kernel_src=k_src,
                ),
                encoding="utf-8",
            )
            subprocess.run(
                [shutil.which("nvcc") or "nvcc", "-O3", "-std=c++20", *nvcc_arch_flags("sm_89"), str(b_cu), "-o", str(b_exe)],
                capture_output=True, text=True, check=True,
            )
            ok_r = subprocess.run([str(b_exe)], capture_output=True, text=True, check=False)
            self.assertEqual(ok_r.returncode, 0, ok_r.stdout + ok_r.stderr)
            pf_r = subprocess.run([str(b_exe), "--plant-fault"], capture_output=True, text=True, check=False)
            self.assertEqual(pf_r.returncode, 2, pf_r.stdout + pf_r.stderr)
            san = run_sanitize([str(b_exe)])
            self.assertTrue(san["passed"], san)

    def test_09_fatbins_cumodule_and_wave_selector(self) -> None:
        from gpu_diag_lib.codegen_bundle_gate import verify_bundle

        cmake = shutil.which("cmake")
        nvcc_bin = shutil.which("nvcc")
        cxx = shutil.which("g++") or shutil.which("c++")
        if not (cmake and nvcc_bin and cxx):
            self.skipTest("cmake/nvcc/g++ required for dual-target fatbin & Driver API verification")

        with tempfile.TemporaryDirectory(prefix="cg_mr_fb_") as td:
            out = Path(td) / "b_fb"
            man = emit_multirung_bundle(
                out_dir=out,
                rungs="r2_ampere,r2b_ada",
                op="imma",
                quant="int4_g128",
                variants="regime",
                verify=True,
                deep_verify=True,
            )
            self.assertTrue(man["passed"], man.get("deep_verify"))
            gen = ["-G", "Ninja"] if shutil.which("ninja") else []
            bld = Path(td) / "bld_r2b"
            c_ok = subprocess.run(
                [cmake, "-S", str(out), "-B", str(bld), *gen, "-DCG_TARGET_RUNG=r2b_ada"],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(c_ok.returncode, 0, c_ok.stdout + c_ok.stderr)
            b_ok = subprocess.run(
                [cmake, "--build", str(bld), "--target", "cg_kernels", "cg_fatbins"],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(b_ok.returncode, 0, b_ok.stdout + b_ok.stderr)
            fatbin_p = out / "rungs" / "r2b_ada" / "imma.fatbin"
            self.assertTrue(fatbin_p.is_file(), f"Missing {fatbin_p}")

            # Single built target rung passes `--check-fatbins --rung r2b_ada`; unfiltered & bogus rung fail closed.
            bv_ok = verify_bundle(out, strict=True, check_fatbins=True, target_rung="r2b_ada")
            self.assertTrue(bv_ok["passed"], bv_ok["failures"])
            self.assertEqual(bv_ok["checked_fatbins"], 1)
            bv_all = verify_bundle(out, strict=True, check_fatbins=True)
            self.assertFalse(bv_all["passed"])
            self.assertTrue(any("BUNDLE_MISSING_FATBIN" in f and "r2_ampere" in f for f in bv_all["failures"]), bv_all["failures"])
            bv_bad = verify_bundle(out, strict=False, check_fatbins=True, target_rung="r9_bogus")
            self.assertFalse(bv_bad["passed"])
            self.assertTrue(any("BUNDLE_UNKNOWN_TARGET_RUNG" in f for f in bv_bad["failures"]), bv_bad["failures"])

            # CLI smoke check for `bundle-verify --check-fatbins --rung r2b_ada`
            cli_r = subprocess.run(
                [sys.executable, str(GPU_DIAG), "bundle-verify", str(out), "--check-fatbins", "--rung", "r2b_ada"],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(cli_r.returncode, 0, cli_r.stdout + cli_r.stderr)

            # Pure host C++20 verification of cg_select_variant + wave plans for (34 SM, 32 MiB) vs (128 SM, 72 MiB).
            host_cpp = Path(td) / "wave_sel.cpp"
            host_exe = Path(td) / "wave_sel"
            isa_mask = int(man["rungs"]["r2b_ada"]["role_tables"]["imma"]["variants"][0]["required_isa_mask"])
            host_cpp.write_text(
                load_fixture("codegen/multirung/wave_selector_driver_tmpl.cpp").replace(
                    "@@ISA_MASK@@",
                    str(isa_mask),
                ),
                encoding="utf-8",
            )
            subprocess.run(
                [cxx, "-std=c++20", "-Wall", "-Wextra", "-Werror", "-DCG_TARGET_RUNG_R2B_ADA=1",
                 "-I", str(out / "common"), str(host_cpp), "-o", str(host_exe)],
                capture_output=True, text=True, check=True,
            )
            hr = subprocess.run([str(host_exe)], capture_output=True, text=True, check=False)
            self.assertEqual(hr.returncode, 0, hr.stdout + hr.stderr)

            # Real Driver API cuModuleLoadData + 100% cuModuleGetFunction + live cuLaunchKernel + cg_query_device_geom(0).
            syms = [
                str(v["symbol"])
                for v in man["rungs"]["r2b_ada"]["role_tables"]["imma"]["variants"]
            ]
            for v in man["rungs"]["r2b_ada"]["role_tables"]["imma"]["variants"]:
                if v.get("two_stage_reduce_symbol"):
                    syms.append(str(v["two_stage_reduce_symbol"]))
            sym_init = ", ".join(f'"{s}"' for s in syms)
            drv_cu = Path(td) / "drv_load.cu"
            drv_exe = Path(td) / "drv_load"
            drv_cu.write_text(
                load_fixture("codegen/multirung/driver_api_launch_tmpl.cu")
                .replace("@@SYM_INIT@@", sym_init)
                .replace("@@N_SYMS@@", str(len(syms))),
                encoding="utf-8",
            )
            subprocess.run(
                [nvcc_bin, "-O3", "-std=c++20", *nvcc_arch_flags("sm_89"), "-DCG_TARGET_RUNG_R2B_ADA=1",
                 "-I", str(out / "common"), str(drv_cu), "-lcuda", "-o", str(drv_exe)],
                capture_output=True, text=True, check=True,
            )
            dr = subprocess.run([str(drv_exe), str(fatbin_p)], capture_output=True, text=True, check=False)
            self.assertEqual(dr.returncode, 0, dr.stdout + dr.stderr)

    def test_10_offline_scorer_kv_wiring_and_q_dtype(self) -> None:
        """Offline scorer >4000i/sass_cost ordering, KV producer/consumer alignment, q_dtype, and ISA feature tags."""
        from gpu_diag_lib.codegen_bundle import plan_fusion_bundle
        from gpu_diag_lib.codegen_codec_registry import build_role_codec_contracts
        from gpu_diag_lib.codegen_policy import synthesize_policies
        from gpu_diag_lib.codegen_regime_basis import infer_required_isa_features, score_offline_candidate

        base_cand = {"bm": 128, "bn": 64, "bk": 64, "est_occupancy_pct": 50.0, "max_regs": 80}
        clean_row = {"regs": 78, "stack_bytes": 0, "spill_stores": 0, "spill_loads": 0, "occupancy_pct": 50.0, "occ_cliff": None}
        s_clean = score_offline_candidate(
            cand=base_cand,
            ptx_row=clean_row,
            sass_metrics={"total_insts": 1200, "imad_wide_hi_ops": 0, "mufu_ops": 0, "scalar_f2i_i2f_ops": 0, "smem_byte_wide_ops": 0},
            faial_ok=True,
            tile_priority=0,
        )
        s_bloat = score_offline_candidate(
            cand=base_cand,
            ptx_row=clean_row,
            sass_metrics={"total_insts": 4050, "imad_wide_hi_ops": 0, "mufu_ops": 0, "scalar_f2i_i2f_ops": 0, "smem_byte_wide_ops": 0},
            faial_ok=True,
            tile_priority=0,
        )
        s_heavy = score_offline_candidate(
            cand=base_cand,
            ptx_row=clean_row,
            sass_metrics={"total_insts": 1200, "imad_wide_hi_ops": 12, "mufu_ops": 8, "scalar_f2i_i2f_ops": 4, "smem_byte_wide_ops": 2},
            faial_ok=True,
            tile_priority=0,
        )
        self.assertGreater(s_clean, s_heavy)
        self.assertGreater(s_heavy, s_bloat)

        bp_dense = plan_fusion_bundle(sm="sm_89", fusion_level="L1", profile="llm_dense")
        self.assertIn("kv_layer_policy", bp_dense)
        self.assertEqual(bp_dense["kv_layer_policy"]["layer_class"], "GLOBAL_INDEXED")
        by_role = {k["role"]: k for k in bp_dense["kernels"]}
        self.assertEqual(by_role["norm_qk_rope_kv"]["quant"], "k5v5_kv")
        self.assertEqual(by_role["norm_qk_rope_kv"]["kv_pack"], "paged_4k")
        self.assertNotIn("kv_repack_k5v5", by_role)
        self.assertNotIn("kv_repack_page4k", by_role)
        self.assertEqual(by_role["attn_verify"]["quant"], "k5v5_paged_verify")
        self.assertEqual(by_role["attn_verify"]["kv_pack"], "paged_4k")

        bp_mla = plan_fusion_bundle(sm="sm_89", fusion_level="L1", profile="llm_mla")
        mla_roles = {k["role"]: k for k in bp_mla["kernels"]}
        self.assertEqual(mla_roles["attn_verify"]["quant"], "mla_decode")
        self.assertEqual(mla_roles["attn_verify"]["kv_pack"], "planar")
        self.assertEqual(mla_roles["attn_verify"]["head_dim"], 512)

        for vm in ("q8_paged_verify", "k5v5_paged_verify", "k5v5_peel_hi4_verify", "k5v4_paged_verify", "k4v4_paged_verify", "k4v3_verify", "k4v2_verify", "k3v3_verify", "k5v5_imma_verify"):
            pl_v = synthesize_policies(op="attn_verify", sm="sm_89", quant=vm, head_dim=128)
            cc = build_role_codec_contracts(pl_v)
            self.assertEqual(cc["kv_contract"]["q_dtype"], "int8_packed", vm)
            self.assertNotEqual(cc["kv_contract"]["codec_id"], "q8" if not vm.startswith("q8") else "")

        self.assertIn("qmma_fp8", infer_required_isa_features(op="imma", quant="fp8_e4m3_b128", sm_num=89))
        self.assertIn("qmma_fp8", infer_required_isa_features(op="imma", quant="fp8_e5m2_b128", sm_num=89))
        self.assertNotIn("imma_s8", infer_required_isa_features(op="imma", quant="fp8_e4m3_b128", sm_num=89))
        self.assertIn("imma_s8", infer_required_isa_features(op="attn_verify", quant="k5v5_imma_verify", sm_num=89))
        self.assertIn("imma_s8", infer_required_isa_features(op="moe_gemm", quant="resident_grouped", sm_num=89))
        self.assertIn("imma_s8", infer_required_isa_features(op="train_bwd", quant="flash_attn_bwd", sm_num=89))
        self.assertIn("imma_s8", infer_required_isa_features(op="train_bwd", quant="gdn_bwd", sm_num=89))
        self.assertIn("qmma_fp8", infer_required_isa_features(op="train_bwd", quant="fp8_bwd_2lvl", sm_num=89))
        self.assertIn("bmma_xor", infer_required_isa_features(op="attn_verify", quant="bmma_prefilter", sm_num=89))
        self.assertIn("bmma_and", infer_required_isa_features(op="attn_verify", quant="bmma_prefilter", sm_num=90))

    def test_11_traits_regime_diversity_cli_flags_and_router_faial(self) -> None:
        """Trait routing, unlinked roles, 9-format regime diversity, multi-rung CLI flag forwarding, and no SKIP_ATOM_FENCE."""
        from gpu_diag_lib.codegen_bundle import plan_fusion_bundle
        from gpu_diag_lib.codegen_policy import synthesize_policies
        from gpu_diag_lib.codegen_regime_basis import select_regime_candidates

        p_ssm = {k["role"]: k.get("quant") for k in plan_fusion_bundle(sm="sm_89", model_traits="recur=ssm2")["kernels"]}
        self.assertEqual(p_ssm.get("recur_mamba2_ssd"), "mamba2_ssd_chunk_scan")
        self.assertNotIn("recur_decode", p_ssm)
        p_swa = {k["role"]: (k.get("quant"), k.get("kv_pack")) for k in plan_fusion_bundle(sm="sm_89", model_traits="attn=swa")["kernels"]}
        self.assertEqual(p_swa.get("attn_decode"), ("swa_decode", "planar"))
        self.assertEqual(p_swa.get("attn_verify"), ("swa_decode", "planar"))
        p_ln = {k["role"]: k.get("epilogue") for k in plan_fusion_bundle(sm="sm_89", model_traits="norm=layernorm")["kernels"]}
        self.assertEqual(p_ln.get("norm_quant"), "layernorm_quant")
        self.assertIn("residual_bias_cast", {k["role"] for k in plan_fusion_bundle(sm="sm_89", profile="llm_dense")["kernels"]})
        self.assertIn("proj_s8_tiled", {k["role"] for k in plan_fusion_bundle(sm="sm_89")["kernels"]})
        self.assertNotIn("proj_s8_tiled", {k["role"] for k in plan_fusion_bundle(sm="sm_90a")["kernels"]})
        self.assertTrue({"retrieve_2stage", "attn_verify_imma"}.issubset({k["role"] for k in plan_fusion_bundle(sm="sm_89", profile="llm_speculative")["kernels"]}))
        self.assertTrue({"train_grad_norm_clip", "train_ozaki3_gemm"}.issubset({k["role"] for k in plan_fusion_bundle(sm="sm_89", profile="train_full")["kernels"]}))
        self.assertTrue({"coll_allreduce", "coll_moe_alltoall"}.issubset({k["role"] for k in plan_fusion_bundle(sm="sm_89", include_collective=True)["kernels"]}))

        for q in ("int8", "int4_g128", "nvfp4_k16", "nvfp4_qmma", "mxfp4", "mxfp8", "fp8_e4m3_b128", "q4_k", "fq5"):
            pl = synthesize_policies(op="imma", sm="sm_89", quant=q, include_regime_basis=True, max_candidates=12)
            picked = select_regime_candidates(pl["candidates"], variants_mode="regime", max_variants=6)
            regs = sorted({r for r, _ in picked})
            self.assertGreaterEqual(len(regs), 2, f"{q} lacks orthogonal regimes: {regs}")

        with tempfile.TemporaryDirectory(prefix="cg_mr_flags_") as td:
            p_bad = subprocess.run(
                [sys.executable, str(Path(__file__).resolve().parents[2] / "gpu_diag.py"), "codegen", "--emit-bundle", str(Path(td) / "b_bad"), "--rungs", "r2b_ada", "--group-m", "4", "--no-verify", "--json"],
                capture_output=True, text=True, check=False, timeout=60,
            )
            self.assertNotEqual(p_bad.returncode, 0)
            self.assertIn("require `--op`", p_bad.stderr)
            p_ok = subprocess.run(
                [sys.executable, str(Path(__file__).resolve().parents[2] / "gpu_diag.py"), "codegen", "--emit-bundle", str(Path(td) / "b_ok"), "--rungs", "r2b_ada", "--op", "imma", "--quant", "int8", "--group-m", "4", "--max-regs", "128", "--threads", "256", "--anti-licm", "--mma-throughput", "off", "--no-verify", "--json"],
                capture_output=True, text=True, check=False, timeout=60,
            )
            self.assertEqual(p_ok.returncode, 0, p_ok.stderr + p_ok.stdout)

        verify_py = Path(__file__).resolve().parents[2] / "gpu_diag_lib" / "codegen_tool_parts" / "verify.py"
        self.assertNotIn("SKIP_ATOM_FENCE", verify_py.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
