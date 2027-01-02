"""Tests for heterogeneous mixed-bpw bundles, norm co-emission, per-rung filtering, ABI seals, and CMake runtime build."""
from __future__ import annotations

import ctypes
import hashlib
import json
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

from gpu_diag_lib.cli_parser import build_arg_parser  # noqa: E402
from gpu_diag_lib.codegen_bundle import parse_weight_quants  # noqa: E402
from gpu_diag_lib.codegen_bundle_gate import verify_bundle  # noqa: E402
from gpu_diag_lib.codegen_multirung import emit_multirung_bundle  # noqa: E402
from gpu_diag_lib.config_loader import load_codecs_cfg  # noqa: E402


class MixedBpwBundleAndNormCoemissionTests(unittest.TestCase):
    _td: tempfile.TemporaryDirectory[str]
    _bundle_dir: Path
    _manifest: dict

    @classmethod
    def setUpClass(cls) -> None:
        cls._td = tempfile.TemporaryDirectory(prefix="w22_mixed_bpw_")
        cls._bundle_dir = Path(cls._td.name) / "mixed_moe"
        cls._manifest = emit_multirung_bundle(
            out_dir=cls._bundle_dir,
            rungs="r2_ampere,r2b_ada",
            profile="llm_moe",
            weight_quants=["fq2", "int4_g128", "fp8_e4m3_b128"],
            variants="regime",
            verify=True,
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls._td.cleanup()

    def test_01_norm_coemission_and_no_mutual_exclusion(self) -> None:
        rs = self._manifest["roles_spec"]
        for req_norm in ("norm_quant", "norm_rot_quant", "norm_quant_fp8"):
            self.assertIn(req_norm, rs, f"Missing co-emitted norm role `{req_norm}`: {sorted(rs)}")
        self.assertEqual(rs["norm_quant"]["mode"], "rmsnorm_quant")
        self.assertEqual(rs["norm_rot_quant"]["mode"], "fwht128_quant")
        self.assertEqual(rs["norm_quant_fp8"]["mode"], "rmsnorm_quant_fp8")
        # Distinct norm roles prevent cross-rung ABI collision and separate FP8 vs INT8 outputs.
        nq_names = [p["name"] for p in rs["norm_quant"]["c_abi_params"]]
        fp8_names = [p["name"] for p in rs["norm_quant_fp8"]["c_abi_params"]]
        self.assertIn("y_q_u32", nq_names)
        self.assertIn("y_e4m3_u32", fp8_names)
        self.assertNotIn("y_e4m3_u32", nq_names)
        self.assertNotIn("y_q_u32", fp8_names)

    def test_02_per_rung_filtering_keeps_r2_ampere(self) -> None:
        m = self._manifest
        self.assertEqual(m["emitted_rungs"], ["r2_ampere", "r2b_ada"])
        cdt = m["codec_dispatch_table"]
        self.assertFalse(cdt["fp8_e4m3_b128"]["rungs"]["r2_ampere"]["available"])
        self.assertTrue(bool(cdt["fp8_e4m3_b128"]["rungs"]["r2_ampere"]["reason"]))
        self.assertTrue(cdt["fp8_e4m3_b128"]["rungs"]["r2b_ada"]["available"])
        self.assertTrue(cdt["fq2"]["rungs"]["r2_ampere"]["available"])
        self.assertTrue(cdt["int4_g128"]["rungs"]["r2_ampere"]["available"])

        r86_roles = set(m["rungs"]["r2_ampere"]["role_tables"].keys())
        r89_roles = set(m["rungs"]["r2b_ada"]["role_tables"].keys())
        self.assertIn("proj", r86_roles)
        self.assertIn("proj_decode", r86_roles)
        self.assertIn("proj_int4_g128", r86_roles)
        self.assertIn("proj_decode_int4_g128", r86_roles)
        self.assertNotIn("proj_fp8_e4m3_b128", r86_roles)
        self.assertNotIn("proj_decode_fp8_e4m3_b128", r86_roles)
        self.assertIn("proj_fp8_e4m3_b128", r89_roles)
        self.assertIn("proj_decode_fp8_e4m3_b128", r89_roles)

        # Single-quant bundles stay backwards compatible.
        with tempfile.TemporaryDirectory(prefix="w22_sgl_") as td:
            ms = emit_multirung_bundle(
                out_dir=Path(td) / "sgl", rungs="r2b_ada", profile="llm_moe", verify=False,
            )
            self.assertIn("proj", ms["roles_spec"])
            self.assertIn("proj_decode", ms["roles_spec"])
            self.assertNotIn("proj_int4_g128", ms["roles_spec"])

    def test_03_pipeline_graph_edges_and_strict_verify(self) -> None:
        self.assertTrue(self._manifest["passed"], json.dumps(self._manifest, indent=2)[:2000])
        rep = verify_bundle(self._bundle_dir, strict=True, profile="llm_moe")
        self.assertTrue(rep["passed"], f"verify_bundle(strict=True) failed:\n{rep['failures']}")
        edges = self._manifest["pipeline_graph"]["edges"]
        pairs = {(e["from_role"], e["to_role"]) for e in edges}
        self.assertIn(("norm_rot_quant", "proj"), pairs)
        self.assertIn(("norm_rot_quant", "proj_decode"), pairs)
        self.assertIn(("norm_quant", "proj_int4_g128"), pairs)
        self.assertIn(("norm_quant", "proj_decode_int4_g128"), pairs)
        self.assertIn(("norm_quant_fp8", "proj_fp8_e4m3_b128"), pairs)
        # Ensure zero cross-format FP8 <-> INT8 contamination.
        self.assertNotIn(("norm_quant", "proj_fp8_e4m3_b128"), pairs)
        self.assertNotIn(("norm_rot_quant", "proj_fp8_e4m3_b128"), pairs)
        self.assertNotIn(("norm_quant_fp8", "proj_int4_g128"), pairs)
        self.assertNotIn(("norm_quant_fp8", "proj_s4"), pairs)
        self.assertNotIn(("norm_quant_fp8", "proj_s8"), pairs)

    def test_04_abi_headers_and_sha256_seals(self) -> None:
        common = self._manifest["common"]
        for fname, sha_key in (
            ("common/cg_codec_abi.h", "codec_abi_sha256"),
            ("common/cg_requant_abi.h", "requant_abi_sha256"),
        ):
            p = self._bundle_dir / fname
            self.assertTrue(p.is_file(), f"Missing {fname}")
            actual_sha = hashlib.sha256(p.read_bytes()).hexdigest()
            self.assertEqual(actual_sha, common[sha_key], f"SHA mismatch for {fname}")
        self.assertTrue((self._bundle_dir / "common/cg_codec_table.c").is_file())
        self.assertTrue((self._bundle_dir / "common/cg_requant_table.c").is_file())

    def test_05_cmake_builds_libcg_runtime_with_codec_symbols(self) -> None:
        cmake_bin = shutil.which("cmake")
        if not cmake_bin:
            self.skipTest("cmake not available")
        with tempfile.TemporaryDirectory(prefix="w22_cmake_") as td:
            bdir = Path(td) / "rt_build"
            c1 = subprocess.run(
                [cmake_bin, "-S", str(self._bundle_dir), "-B", str(bdir), "-DCG_BUILD_CUDA_TARGETS=OFF", "-Wno-author"],
                capture_output=True, text=True, check=False, timeout=60,
            )
            self.assertEqual(c1.returncode, 0, f"cmake configure failed:\n{c1.stdout}\n{c1.stderr}")
            c2 = subprocess.run(
                [cmake_bin, "--build", str(bdir), "--target", "cg_runtime", "cg_runtime_static"],
                capture_output=True, text=True, check=False, timeout=60,
            )
            self.assertEqual(c2.returncode, 0, f"cmake build failed:\n{c2.stdout}\n{c2.stderr}")
            so_p = bdir / "libcg_runtime.so"
            self.assertTrue(so_p.is_file())
            self.assertTrue((bdir / "libcg_runtime.a").is_file())

            lib = ctypes.CDLL(str(so_p))
            lib.cg_codec_from_name.argtypes = [ctypes.c_char_p]
            lib.cg_codec_from_name.restype = ctypes.c_uint32
            self.assertTrue(hasattr(lib, "cg_requant_classify"))
            wc = load_codecs_cfg()["weight_codecs"]
            self.assertEqual(lib.cg_codec_from_name(b"fq2"), int(wc["fq2"]["codec_id"]))
            self.assertEqual(lib.cg_codec_from_name(b"int4_g128"), int(wc["int4_g128"]["codec_id"]))
            self.assertEqual(lib.cg_codec_from_name(b"nonexistent_codec"), 0)

    def test_06_roles_spec_codec_id_and_dispatch_table_and_cli(self) -> None:
        wc = load_codecs_cfg()["weight_codecs"]
        rs = self._manifest["roles_spec"]
        expected = {
            "proj": "fq2",
            "proj_decode": "fq2",
            "proj_int4_g128": "int4_g128",
            "proj_decode_int4_g128": "int4_g128",
            "proj_fp8_e4m3_b128": "fp8_e4m3_b128",
            "proj_decode_fp8_e4m3_b128": "fp8_e4m3_b128",
        }
        for role, cname in expected.items():
            self.assertEqual(rs[role]["weight_codec"], cname)
            self.assertEqual(rs[role]["codec_id"], int(wc[cname]["codec_id"]))

        cdt = self._manifest["codec_dispatch_table"]
        for cname in ("fq2", "int4_g128", "fp8_e4m3_b128"):
            entry = cdt[cname]
            self.assertEqual(entry["codec_id"], int(wc[cname]["codec_id"]))
            self.assertEqual(entry["required_basis"], str(wc[cname]["required_basis"]))
            self.assertIn("prefill_role", entry)
            self.assertIn("decode_role", entry)
            self.assertIn("norm_role", entry)
            self.assertIn("rungs", entry)

        self.assertEqual(parse_weight_quants("fq2, int4_g128, fq2"), ["fq2", "int4_g128"])
        with self.assertRaises(ValueError):
            parse_weight_quants("fq2,totally_fake_codec")

        ap = build_arg_parser()
        args = ap.parse_args(["codegen", "--rungs", "r2_ampere,r2b_ada", "--profile", "llm_moe", "--weight-quants", "fq2,int4_g128"])
        self.assertEqual(args.weight_quants, "fq2,int4_g128")
        rp_args = ap.parse_args(["requant-plan", "--target-bytes", "12500000000", "--enforce-tops-floor"])
        self.assertEqual(rp_args.cmd, "requant-plan")
        self.assertTrue(rp_args.enforce_tops_floor)

    def test_07_zero_supported_codecs_fails_closed(self) -> None:
        from gpu_diag_lib.codegen_bundle import plan_fusion_bundle

        with self.assertRaises(ValueError):
            plan_fusion_bundle(rung="r2_ampere", profile="llm_moe", weight_quants=["fp8_e4m3_b128"])

    def test_08_profiles_ladder_manifest_weight_quants_and_nvfp4_norm(self) -> None:
        from gpu_diag_lib.codegen_bundle import plan_fusion_bundle
        from gpu_diag_lib.config_loader import load_profiles_and_perf_cfg

        # Manifest records requested weight_quants.
        self.assertEqual(self._manifest.get("weight_quants"), ["fq2", "int4_g128", "fp8_e4m3_b128"])

        # Non-primary nvfp4 in weight_quants co-emits norm_quant_fp4.
        bp_fp4 = plan_fusion_bundle(rung="r2b_ada", profile="llm_moe", weight_quants=["fq2", "nvfp4"])
        self.assertIn("norm_quant_fp4", {k["role"] for k in bp_fp4["kernels"]})

        # Full FITQ 2.0 / EXL3 / VQ / plain8 ladder present in profiles_and_perf.toml.
        wq_schema = set(load_profiles_and_perf_cfg()["model_traits"]["schema"]["weight_quant"])
        expected_ladder = {
            "fq0p5", "fq0p75", "fq1", "fq1p25", "fq1p5", "fq1p75", "fq2", "fq2p5",
            "fq3", "fq3p5", "fq4", "fq4p5", "fq5", "fq5p5", "fq6",
            "fitq_t2", "fitq_t2p5", "fitq_t3",
            "exl3_bytesum_2b", "exl3_bytesum_3b", "exl3_bytesum_4b", "exl3_bytesum_5b", "exl3_bytesum_6b",
            "dict4d_sym64_12b", "dict4d_sym64_16b", "plain8_g32", "plain8_g512",
        }
        self.assertTrue(expected_ladder.issubset(wq_schema), f"Missing: {sorted(expected_ladder - wq_schema)}")

    def test_09_requant_plan_cli_matches_w21_abi_signature(self) -> None:
        import unittest.mock as mock

        import gpu_diag
        from gpu_diag_lib import codegen_requant_plan

        wc = load_codecs_cfg()["weight_codecs"]
        captured: dict[str, object] = {}
        real_plan = codegen_requant_plan.plan_mixed_bpw

        def _spy_plan(tensors, costs, budget, allowed_codecs):
            captured["args"] = (tensors, costs, budget, allowed_codecs)
            return real_plan(tensors, costs, budget, allowed_codecs)

        with tempfile.TemporaryDirectory(prefix="w22_rp_") as td:
            in_p = Path(td) / "in.json"
            out_p = Path(td) / "out.json"
            in_p.write_text(
                json.dumps({
                    "tensors": [{"tensor_id": 1, "n_rows": 64, "k_cols": 64, "min_codec_id": "fq2", "max_codec_id": "int4_g128", "cost_offset": 0, "cost_count": 1}],
                    "costs": [{"tensor_id": 1, "codec_id": "fq2", "delta_ear": 0.01, "delta_kl": 0.02, "delta_cvar10_tv": 0.01}],
                    "allowed_codecs": ["fq2", "int4_g128"],
                    "target_bytes": 12500000000,
                    "optimize_ear": True,
                }),
                encoding="utf-8",
            )
            ap = build_arg_parser()
            rp_a = ap.parse_args(["requant-plan", "--input", str(in_p), "--enforce-tops-floor", "--out", str(out_p)])
            with mock.patch.object(codegen_requant_plan, "plan_mixed_bpw", side_effect=_spy_plan):
                rc = gpu_diag._cmd_requant_plan(rp_a, ap)
            self.assertEqual(rc, 0)
            ts, cs, bg, ac = captured["args"]
            self.assertEqual((ts[0].struct_size, cs[0].struct_size, bg.struct_size), (48, 40, 32))
            self.assertEqual(ts[0].min_codec_id, int(wc["fq2"]["codec_id"]))
            self.assertEqual(ac, [int(wc["fq2"]["codec_id"]), int(wc["int4_g128"]["codec_id"])])
            self.assertEqual(bg.flags, 1 | 8)
            out_d = json.loads(out_p.read_text(encoding="utf-8"))
            self.assertTrue(out_d["ok"])
            self.assertEqual(len(out_d["choices"]), 1)
            self.assertEqual(out_d["choices"][0]["chosen_codec_id"], int(wc["fq2"]["codec_id"]))

    def test_10_legacy_rungs_all_dispatch_table_and_verify(self) -> None:
        from gpu_diag_lib.codegen_bundle_gate import verify_bundle
        from gpu_diag_lib.codegen_multirung import emit_multirung_bundle

        with tempfile.TemporaryDirectory(prefix="cg_all9_disp_") as td:
            bdir = Path(td) / "b_all9"
            res = emit_multirung_bundle(
                out_dir=bdir,
                rungs="all",
                profile="llm_moe",
                weight_quants="int4_g128,fq2,int8_row",
                fusion_level="L1",
                verify=False,
            )
            self.assertTrue(res["passed"])
            vr = verify_bundle(bdir, strict=False, profile="llm_moe")
            self.assertTrue(vr["passed"], f"9-rung bundle-verify failed: {vr['failures']}")

            man = json.loads((bdir / "bundle_manifest.json").read_text(encoding="utf-8"))
            i8_rungs = man["codec_dispatch_table"]["int8_row"]["rungs"]
            for lr in ("r0_dp4a", "r0b_volta", "r1_turing"):
                self.assertTrue(i8_rungs[lr]["available"])
                self.assertIsNone(i8_rungs[lr]["prefill_role"])
                self.assertEqual(i8_rungs[lr]["decode_role"], "proj_decode")
            self.assertEqual(i8_rungs["r2b_ada"]["prefill_role"], "proj")
            self.assertEqual(i8_rungs["r2b_ada"]["decode_role"], "proj_decode")

            # Negative: dropping prefill_role on sm_80+ rung must fail closed.
            m_bad = json.loads((bdir / "bundle_manifest.json").read_text(encoding="utf-8"))
            m_bad["codec_dispatch_table"]["int8_row"]["rungs"]["r2b_ada"]["prefill_role"] = None
            (bdir / "bundle_manifest.json").write_text(json.dumps(m_bad, indent=2), encoding="utf-8")
            vr_bad = verify_bundle(bdir, strict=False, profile="llm_moe")
            self.assertFalse(vr_bad["passed"])
            self.assertTrue(
                any("BUNDLE_MIXED_BPW_DISPATCH_BROKEN" in f and "r2b_ada" in f for f in vr_bad["failures"]),
                vr_bad["failures"],
            )

            # Partial-coverage ordering: int4_g128 first, int8 second across r0_dp4a,r1_turing,r2b_ada.
            bdir2 = Path(td) / "b_partial"
            res2 = emit_multirung_bundle(
                out_dir=bdir2,
                rungs="r0_dp4a,r1_turing,r2b_ada",
                profile="llm_moe",
                weight_quants="int4_g128,int8",
                fusion_level="L1",
                verify=False,
            )
            self.assertTrue(res2["passed"])
            self.assertEqual([s["rung"] for s in res2["skipped_rungs"]], ["r0_dp4a"])
            vr2 = verify_bundle(bdir2, strict=False, profile="llm_moe")
            self.assertTrue(vr2["passed"], f"Partial-coverage bundle-verify failed: {vr2['failures']}")


if __name__ == "__main__":
    unittest.main()
