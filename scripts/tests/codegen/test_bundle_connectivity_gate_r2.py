"""Fail-closed bundle connectivity gates and rung_isa const-correctness tests (C2.2)."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SKILL_DIR = Path(__file__).resolve().parents[3]
SCRIPTS_DIR = SKILL_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from gpu_diag_lib.codegen_bundle_gate import verify_bundle  # noqa: E402
from gpu_diag_lib.codegen_multirung import emit_multirung_bundle  # noqa: E402

_READONLY_PARAMS = ("x_i8", "w_i8", "x_in", "w_in", "scale_a", "row_scales")
_ALL_11_PROFILES = (
    "llm_dense",
    "llm_speculative",
    "llm_mla",
    "llm_hybrid_gdn",
    "llm_moe",
    "llm_frontier",
    "llm_diffusion",
    "train_full",
    "vlm",
    "autonomous_ring",
    "repack",
)
_SIX_RUNGS = "r0_dp4a,r0b_volta,r1_turing,r2b_ada,r3_hopper,r4_bw_dc"


def _has_code(result: dict, code: str) -> bool:
    return any(str(f).startswith(f"{code}:") for f in (result.get("failures") or []))


class BundleConnectivityGateR2Tests(unittest.TestCase):
    """Contract tests for Task C2.2: const-correct rung_isa + 4 fail-closed bundle gates."""

    def test_01_rung_isa_input_ptrs_are_const_and_pass_ptxas_faial(self) -> None:
        with tempfile.TemporaryDirectory(prefix="gd_c22_const_") as td:
            bdir = Path(td) / "bundle"
            man = emit_multirung_bundle(
                out_dir=bdir,
                rungs=_SIX_RUNGS,
                fusion_level="L1",
                profile="llm_dense",
                variants="1",
                verify=False,
            )
            self.assertTrue(man["passed"])
            roles_spec = man["roles_spec"]
            self.assertIn("proj_s8", roles_spec)
            for rname, rs in sorted(roles_spec.items()):
                if not (rname == "proj_s8" or rname.startswith("rung_isa_")):
                    continue
                for p in rs.get("c_abi_params") or []:
                    pname = str(p.get("name") or "")
                    if pname in _READONLY_PARAMS and int(p.get("ptr_depth") or 0) > 0:
                        self.assertTrue(
                            str(p.get("c_type") or "").startswith("const "),
                            f"{rname}.{pname} c_type={p.get('c_type')!r} must start with 'const '",
                        )
                        self.assertTrue(
                            bool(p.get("is_const")),
                            f"{rname}.{pname} is_const must be True",
                        )

            # Verify live ptxas-matrix (0 B STACK, 0 spills) and faial --mode all on sm_89 and sm_61
            targets = [
                ("r2b_ada", "proj_s8_tiled", "sm_89"),
                ("r0_dp4a", "proj_s8", "sm_61"),
            ]
            for rung, role, arch in targets:
                v0 = man["rungs"][rung]["role_tables"][role]["variants"][0]
                cu_path = bdir / v0["path"]
                sym = str(v0["symbol"])
                threads = int((v0.get("launch") or {}).get("threads_per_cta") or 128)
                inc_common = str(bdir / "common")
                inc_rung = str(bdir / "rungs" / rung)

                ptx_r = subprocess.run(
                    [
                        sys.executable,
                        str(SCRIPTS_DIR / "gpu_diag.py"),
                        "ptxas-matrix",
                        str(cu_path),
                        "--archs",
                        arch,
                        "-I",
                        inc_common,
                        "-I",
                        inc_rung,
                    ],
                    text=True,
                    capture_output=True,
                    check=False,
                )
                self.assertEqual(
                    ptx_r.returncode, 0, f"ptxas-matrix failed for {arch}/{role}:\n{ptx_r.stdout}\n{ptx_r.stderr}"
                )

                fai_r = subprocess.run(
                    [
                        sys.executable,
                        str(SCRIPTS_DIR / "gpu_diag.py"),
                        "faial",
                        str(cu_path),
                        "--mode",
                        "all",
                        "--arch",
                        arch,
                        "--kernel",
                        sym,
                        "-b",
                        str(threads),
                        "-I",
                        inc_common,
                        "-I",
                        inc_rung,
                        "--allow-cost-warnings",
                    ],
                    text=True,
                    capture_output=True,
                    check=False,
                )
                self.assertEqual(
                    fai_r.returncode, 0, f"faial failed for {arch}/{role}/{sym}:\n{fai_r.stdout}\n{fai_r.stderr}"
                )

    def test_02_gate_rejects_invalid_step_orphan_role_template_leak_and_nonconst_input(self) -> None:
        with tempfile.TemporaryDirectory(prefix="gd_c22_tamper_") as td:
            td_p = Path(td)
            base_dir = td_p / "base"
            emit_multirung_bundle(
                out_dir=base_dir,
                rungs="r2b_ada",
                fusion_level="L1",
                profile="llm_dense",
                variants="1",
                verify=False,
            )
            base_ok = verify_bundle(base_dir, strict=False, profile="llm_dense")
            self.assertTrue(base_ok["passed"], base_ok["failures"])

            import shutil

            # Case 1: Invalid step input param -> BUNDLE_PIPELINE_STEP_INVALID
            c1 = td_p / "case_bad_step"
            shutil.copytree(base_dir, c1)
            m1 = json.loads((c1 / "bundle_manifest.json").read_text(encoding="utf-8"))
            m1["pipeline_graph"]["steps"]["prefill"][0]["inputs"]["bogus_nonexistent_param"] = "hidden_res"
            (c1 / "bundle_manifest.json").write_text(json.dumps(m1), encoding="utf-8")
            r1 = verify_bundle(c1, strict=False, profile="llm_dense")
            self.assertFalse(r1["passed"])
            self.assertTrue(_has_code(r1, "BUNDLE_PIPELINE_STEP_INVALID"), r1["failures"])

            # Case 2: Delete `proj` from all pipeline_graph.steps -> BUNDLE_PIPELINE_ORPHAN_ROLE
            c2 = td_p / "case_orphan"
            shutil.copytree(base_dir, c2)
            m2 = json.loads((c2 / "bundle_manifest.json").read_text(encoding="utf-8"))
            for phase in list(m2["pipeline_graph"]["steps"]):
                m2["pipeline_graph"]["steps"][phase] = [
                    s for s in m2["pipeline_graph"]["steps"][phase] if s.get("role") != "proj"
                ]
            (c2 / "bundle_manifest.json").write_text(json.dumps(m2), encoding="utf-8")
            r2 = verify_bundle(c2, strict=False, profile="llm_dense")
            self.assertFalse(r2["passed"])
            self.assertTrue(_has_code(r2, "BUNDLE_PIPELINE_ORPHAN_ROLE"), r2["failures"])

            # Case 3: Inject @@UNBOUND@@ template leak in cg_pipeline_exec.c -> BUNDLE_PIPELINE_EXEC_TEMPLATE_LEAK
            c3 = td_p / "case_leak"
            shutil.copytree(base_dir, c3)
            exec_p = c3 / "common" / "cg_pipeline_exec.c"
            exec_p.write_text(exec_p.read_text(encoding="utf-8") + "\n/* @@UNBOUND@@ */\n", encoding="utf-8")
            r3 = verify_bundle(c3, strict=False, profile="llm_dense")
            self.assertFalse(r3["passed"])
            self.assertTrue(_has_code(r3, "BUNDLE_PIPELINE_EXEC_TEMPLATE_LEAK"), r3["failures"])

            # Case 4: Strip `const ` from proj_s8.scale_a -> BUNDLE_INPUT_PTR_NONCONST
            c4 = td_p / "case_nonconst"
            shutil.copytree(base_dir, c4)
            m4 = json.loads((c4 / "bundle_manifest.json").read_text(encoding="utf-8"))
            for p in m4["roles_spec"]["proj_s8"]["c_abi_params"]:
                if p.get("name") == "scale_a":
                    p["c_type"] = str(p["c_type"]).removeprefix("const ")
                    p["is_const"] = False
            (c4 / "bundle_manifest.json").write_text(json.dumps(m4), encoding="utf-8")
            r4 = verify_bundle(c4, strict=False, profile="llm_dense")
            self.assertFalse(r4["passed"])
            self.assertTrue(_has_code(r4, "BUNDLE_INPUT_PTR_NONCONST"), r4["failures"])

    def test_03_all_11_profiles_pass_new_connectivity_gate(self) -> None:
        with tempfile.TemporaryDirectory(prefix="gd_c22_all11_") as td:
            td_p = Path(td)
            for prof in _ALL_11_PROFILES:
                bdir = td_p / prof
                man = emit_multirung_bundle(
                    out_dir=bdir,
                    rungs="r2b_ada",
                    fusion_level="L1",
                    profile=prof,
                    variants="1",
                    verify=False,
                )
                self.assertTrue(man["passed"], f"emit failed for profile={prof}")
                vr = verify_bundle(bdir, strict=False, profile=prof)
                self.assertTrue(vr["passed"], f"verify_bundle failed for profile={prof}: {vr['failures']}")
                self.assertEqual(vr["failure_count"], 0, f"unexpected failures for {prof}: {vr['failures']}")


if __name__ == "__main__":
    unittest.main()
