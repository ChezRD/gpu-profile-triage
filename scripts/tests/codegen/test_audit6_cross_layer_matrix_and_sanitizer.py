"""End-to-end cross-layer matrix, ABI/SSoT parity, and compute-sanitizer memcheck gates for Audit #6."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SKILL_DIR = Path(__file__).resolve().parents[3]
SCRIPTS_DIR = SKILL_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from gpu_diag_lib.codegen_abi_gen import (  # noqa: E402
    render_cg_codec_abi_h,
    render_cg_codec_table_c,
    render_cg_requant_abi_h,
    render_cg_requant_exec_c,
    render_cg_requant_plan_c,
    render_cg_requant_table_c,
)
from gpu_diag_lib.codegen_bundle import parse_weight_quants  # noqa: E402
from gpu_diag_lib.codegen_bundle_build import build_bundle  # noqa: E402
from gpu_diag_lib.codegen_bundle_gate import verify_bundle  # noqa: E402
from gpu_diag_lib.codegen_multirung import emit_multirung_bundle  # noqa: E402
from gpu_diag_lib.config_loader import load_codecs_cfg  # noqa: E402

_OFFLINE_PROBE_C = (Path(__file__).resolve().parent / "fixtures" / "audit6_offline_probe.c").read_text(encoding="utf-8")

_LIVE_REQUANT_PROBE_C = (Path(__file__).resolve().parent / "fixtures" / "audit6_live_requant_probe.c").read_text(encoding="utf-8")

_LIVE_INF_PROBE_C = (Path(__file__).resolve().parent / "fixtures" / "audit6_live_inf_probe.c").read_text(encoding="utf-8")


class Audit6OfflineFailClosedTests(unittest.TestCase):
    EXEC_TIER = "unit"

    def test_01_weight_quants_alias_normalization_and_requant_ssot(self) -> None:
        parsed = parse_weight_quants(["mxfp4_s3", "exl3_half_mcg", "exl3_half_mul1", "q4_1_planar", "q2_0_planar"])
        self.assertEqual(
            parsed,
            ["mxfp4", "exl3_half_mcg_1p5b", "exl3_half_mul1_2p5b", "q4_1", "q2_0"],
        )
        cfg = load_codecs_cfg()
        dst_names = cfg["requant_rules"]["supported_dst_codecs"]
        self.assertEqual(len(dst_names), 23)
        exec_c = render_cg_requant_exec_c()
        self.assertNotIn("@@", exec_c)
        for name in dst_names:
            cid = int(cfg["weight_codecs"][name]["codec_id"])
            self.assertIn(f"case {cid}u:", exec_c, f"missing supported dst codec `{name}` ({cid})")

    def test_02_offline_abi_nan_slab_bounds_and_missing_role_fail_closed(self) -> None:
        cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
        if not cc:
            self.skipTest("No host C11 compiler found")
        with tempfile.TemporaryDirectory(prefix="cg_a6_off_") as td:
            p = Path(td)
            (p / "cg_codec_abi.h").write_text(render_cg_codec_abi_h(), encoding="utf-8")
            (p / "cg_requant_abi.h").write_text(render_cg_requant_abi_h(), encoding="utf-8")
            rt_hdr = (SKILL_DIR / "templates" / "common" / "runtime" / "cg_runtime_loader.h").read_text(encoding="utf-8")
            rt_hdr = rt_hdr.replace('#include "cg_bundle_api.h"', "typedef struct CgLiveGpuProfile CgLiveGpuProfile;")
            (p / "cg_runtime_loader.h").write_text(rt_hdr, encoding="utf-8")
            (p / "cg_codec_table.c").write_text(render_cg_codec_table_c(), encoding="utf-8")
            (p / "cg_requant_table.c").write_text(render_cg_requant_table_c(), encoding="utf-8")
            (p / "cg_requant_plan.c").write_text(render_cg_requant_plan_c(), encoding="utf-8")
            (p / "cg_requant_exec.c").write_text(render_cg_requant_exec_c(), encoding="utf-8")
            (p / "probe.c").write_text(_OFFLINE_PROBE_C, encoding="utf-8")
            exe = p / "probe"
            subprocess.run(
                [
                    cc, "-std=c11", "-Wall", "-Wextra", "-Werror", "-O2",
                    str(p / "cg_codec_table.c"),
                    str(p / "cg_requant_table.c"),
                    str(p / "cg_requant_plan.c"),
                    str(p / "cg_requant_exec.c"),
                    str(p / "probe.c"),
                    "-I", str(p), "-lm", "-o", str(exe),
                ],
                check=True,
            )
            res = subprocess.run([str(exe)], check=False, capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, f"probe failed rc={res.returncode}: {res.stderr}")
            self.assertIn("OFFLINE_AUDIT6_OK", res.stdout)


class Audit6LiveCrossLayerSanitizerTests(unittest.TestCase):
    EXEC_TIER = "e2e"

    def test_01_live_23_codec_requant_svd_and_inference_memcheck(self) -> None:
        cc = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")
        san = shutil.which("compute-sanitizer")
        if not cc or not san:
            self.skipTest("host cc or compute-sanitizer not installed")
        with tempfile.TemporaryDirectory(prefix="cg_a6_live_") as td:
            root = Path(td)
            b_req = root / "b_req"
            b_inf = root / "b_inf"
            dump = root / "dump"
            dump.mkdir()

            emit_multirung_bundle(out_dir=b_req, rungs="r2b_ada", profile="requant", variants="1", verify=False)
            br_req = build_bundle(b_req, rungs="r2b_ada")
            self.assertTrue(br_req["passed"], f"requant bundle build failed: {br_req.get('failures')}")
            req_lib_dir = Path(br_req["runtime_so"]).parent

            emit_multirung_bundle(
                out_dir=b_inf,
                rungs="r2b_ada",
                profile="llm_dense",
                weight_quants=["int4_g128", "q4_1", "q2_0", "q8_0", "mxfp4_s3"],
                variants="1",
                verify=False,
            )
            br_inf = build_bundle(b_inf, rungs="r2b_ada")
            self.assertTrue(br_inf["passed"], f"llm_dense bundle build failed: {br_inf.get('failures')}")
            inf_lib_dir = Path(br_inf["runtime_so"]).parent

            p_req_c = root / "probe_req.c"
            p_req_bin = root / "probe_req"
            p_req_c.write_text(_LIVE_REQUANT_PROBE_C, encoding="utf-8")
            subprocess.run(
                [
                    cc, "-std=c11", "-Wall", "-Wextra", "-Werror", "-O2",
                    str(p_req_c),
                    "-I", str(b_req / "common"),
                    "-L", str(req_lib_dir),
                    f"-Wl,-rpath,{req_lib_dir}",
                    "-lcg_runtime", "-lm", "-o", str(p_req_bin),
                ],
                check=True,
            )
            r1 = subprocess.run(
                [san, "--tool", "memcheck", "--error-exitcode=1", str(p_req_bin), str(b_req), str(dump)],
                check=False,
                capture_output=True,
                text=True,
                env={**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID"},
            )
            self.assertEqual(r1.returncode, 0, f"probe_req failed rc={r1.returncode}\nSTDOUT:\n{r1.stdout}\nSTDERR:\n{r1.stderr}")
            self.assertIn("LIVE_REQUANT_23CODEC_SVD_OK", r1.stdout)
            self.assertIn("ERROR SUMMARY: 0 errors", r1.stdout)

            p_inf_c = root / "probe_inf.c"
            p_inf_bin = root / "probe_inf"
            p_inf_c.write_text(_LIVE_INF_PROBE_C, encoding="utf-8")
            subprocess.run(
                [
                    cc, "-std=c11", "-Wall", "-Wextra", "-Werror", "-O2",
                    str(p_inf_c),
                    "-I", str(b_inf / "common"),
                    "-L", str(inf_lib_dir),
                    f"-Wl,-rpath,{inf_lib_dir}",
                    "-lcg_runtime", "-lm", "-o", str(p_inf_bin),
                ],
                check=True,
            )
            r2 = subprocess.run(
                [san, "--tool", "memcheck", "--error-exitcode=1", str(p_inf_bin), str(b_inf), str(dump)],
                check=False,
                capture_output=True,
                text=True,
                env={**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID"},
            )
            self.assertEqual(r2.returncode, 0, f"probe_inf failed rc={r2.returncode}\nSTDOUT:\n{r2.stdout}\nSTDERR:\n{r2.stderr}")
            self.assertIn("LIVE_INF_Q41_Q20_Q80_SVD_OK", r2.stdout)
            self.assertIn("ERROR SUMMARY: 0 errors", r2.stdout)

    def test_02_live_vdict_dict4d_dict8d_faial_strict_cost(self) -> None:
        with tempfile.TemporaryDirectory(prefix="cg_a6_vdict_") as td:
            b_vd = Path(td) / "b_vd"
            emit_multirung_bundle(
                out_dir=b_vd,
                rungs="r2b_ada",
                profile="llm_dense",
                weight_quants=["dict4d_sym64_12b", "dict8d_1p5b"],
                variants="regime",
                verify=True,
            )
            rep = verify_bundle(b_vd, strict=True, check_fatbins=False)
            self.assertTrue(rep["passed"], f"vdict strict bundle verify failed: {rep.get('failures')}")


if __name__ == "__main__":
    unittest.main()
