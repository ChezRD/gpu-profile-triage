"""Round-6 F3.3 tests: BUNDLE_EDGE_CONST_PRODUCER, BUNDLE_EDGE_SEMANTIC_MISMATCH, BUNDLE_PIPELINE_DISCONNECTED_ROLE, and live turnkey E2E."""
from __future__ import annotations

import copy
import ctypes
import importlib
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

SKILL_DIR = Path(__file__).resolve().parents[3]
SCRIPTS_DIR = SKILL_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from gpu_diag_lib.codegen_autotune import autotune_bundle, bucket_shape_key  # noqa: E402
from gpu_diag_lib.codegen_bundle_build import build_bundle  # noqa: E402
from gpu_diag_lib.codegen_bundle_gate import verify_bundle  # noqa: E402
from gpu_diag_lib.codegen_multirung import emit_multirung_bundle  # noqa: E402
from gpu_diag_lib.cuda_caps import probe_live_cuda_device  # noqa: E402

ALL_11_PROFILES = (
    "autonomous_ring",
    "llm_dense",
    "llm_diffusion",
    "llm_frontier",
    "llm_hybrid_gdn",
    "llm_mla",
    "llm_moe",
    "llm_speculative",
    "repack",
    "train_full",
    "vlm",
)


def _load_cg_ffi(bundle_dir: Path):
    py_dir = str(bundle_dir / "bindings" / "python")
    sys.path.insert(0, py_dir)
    try:
        if "cg_ffi" in sys.modules:
            del sys.modules["cg_ffi"]
        return importlib.import_module("cg_ffi")
    finally:
        sys.path.pop(0)


def _clone_with_manifest(src_dir: Path, dst_dir: Path, manifest: dict) -> Path:
    dst_dir.mkdir(parents=True, exist_ok=True)
    for child in src_dir.iterdir():
        target = dst_dir / child.name
        if child.name == "bundle_manifest.json":
            target.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        else:
            target.symlink_to(child)
    return dst_dir


class TurnkeyE2EF3Tests(unittest.TestCase):
    @staticmethod
    def _require_live_sm89() -> int:
        if not shutil.which("nvcc"):
            raise unittest.SkipTest("nvcc required for live GPU E2E test")
        dev = probe_live_cuda_device()
        if dev is None or int(dev.get("sm_num") or 0) < 89:
            raise unittest.SkipTest("live sm_89+ GPU required")
        return int(dev["sm_count"])

    def test_01_all_11_profiles_l1_l2_and_traits_pass_strict_gates(self) -> None:
        """All 11 profiles (L1 & L2) + 7 model trait combos pass verify_bundle with zero graph/bind/regime errors."""
        configs: list[tuple[str, str, str | None, str]] = []
        for prof in ALL_11_PROFILES:
            configs.append((prof, "r2b_ada", None, "L1"))
            configs.append((prof, "r2b_ada", None, "L2"))
        for traits, rung in (
            ("attn=swa", "r2b_ada"),
            ("rot=fwht128", "r2b_ada"),
            ("rot=kronecker_fwht", "r2b_ada"),
            ("weight_quant=ptq1_0", "r2b_ada"),
            ("weight_quant=mxfp4", "r5_bw_rtx"),
            ("weight_quant=fp8_e4m3_b128", "r2b_ada"),
            ("resid=fp32", "r2b_ada"),
        ):
            configs.append(("llm_dense", rung, traits, "L1"))
            configs.append(("llm_dense", rung, traits, "L2"))

        forbidden_codes = (
            "BUNDLE_EDGE_CONST_PRODUCER",
            "BUNDLE_EDGE_SEMANTIC_MISMATCH",
            "BUNDLE_PIPELINE_DISCONNECTED_ROLE",
            "BUNDLE_C11_UNBOUND_PARAM",
            "BUNDLE_REGIME_SINGLETON",
        )
        with tempfile.TemporaryDirectory(prefix="cg_r6_f33_all_") as td:
            root = Path(td)
            for idx, (prof, rung, traits, fl) in enumerate(configs):
                with self.subTest(profile=prof, rung=rung, traits=traits, fusion=fl):
                    bdir = root / f"c{idx}"
                    emit_multirung_bundle(
                        out_dir=bdir,
                        rungs=rung,
                        profile=prof,
                        model_traits=traits,
                        fusion_level=fl,
                        variants="regime",
                        verify=False,
                    )
                    res = verify_bundle(bdir, strict=False, profile=prof)
                    self.assertTrue(
                        res["passed"],
                        f"{prof} ({rung}, {traits}, {fl}) failed: {res['failures']}",
                    )
                    for code in forbidden_codes:
                        self.assertFalse(
                            any(code in f for f in res["failures"]),
                            f"Unexpected {code} in {prof}: {res['failures']}",
                        )

    def test_02_const_producer_edge_tamper_fails_closed(self) -> None:
        """Injecting const norm_qk_rope_kv.block_tables -> attn_decode.block_tables triggers BUNDLE_EDGE_CONST_PRODUCER."""
        with tempfile.TemporaryDirectory(prefix="cg_r6_f33_const_") as td:
            root = Path(td)
            bdir = root / "dense"
            emit_multirung_bundle(
                out_dir=bdir,
                rungs="r2b_ada",
                profile="llm_dense",
                variants="regime",
                verify=False,
            )
            man = json.loads((bdir / "bundle_manifest.json").read_text(encoding="utf-8"))
            clean_const = [
                e for e in man["pipeline_graph"]["edges"]
                if e.get("from_role") == "norm_qk_rope_kv" and e.get("from_param") == "block_tables"
            ]
            self.assertEqual(clean_const, [], f"Clean bundle must contain zero const block_tables edges: {clean_const}")

            mut_man = copy.deepcopy(man)
            mut_man["pipeline_graph"]["edges"].append({
                "mode": "decode",
                "from_role": "norm_qk_rope_kv",
                "from_param": "block_tables",
                "to_role": "attn_decode",
                "to_param": "block_tables",
                "tensor": "block_tables",
            })
            mut_dir = _clone_with_manifest(bdir, root / "mut_const", mut_man)
            res = verify_bundle(mut_dir, strict=False, profile="llm_dense")
            self.assertFalse(res["passed"])
            self.assertTrue(
                any("BUNDLE_EDGE_CONST_PRODUCER" in f and "block_tables" in f for f in res["failures"]),
                f"Expected BUNDLE_EDGE_CONST_PRODUCER, got: {res['failures']}",
            )

    def test_03_semantic_mismatch_tamper_fails_closed(self) -> None:
        """attn->logits and INT8->FP8 edges trigger BUNDLE_EDGE_SEMANTIC_MISMATCH."""
        with tempfile.TemporaryDirectory(prefix="cg_r6_f33_sem_") as td:
            root = Path(td)
            b_diff = root / "diff"
            emit_multirung_bundle(
                out_dir=b_diff,
                rungs="r2b_ada",
                profile="llm_diffusion",
                variants="regime",
                verify=False,
            )
            man_d = json.loads((b_diff / "bundle_manifest.json").read_text(encoding="utf-8"))
            mut_d = copy.deepcopy(man_d)
            mut_d["pipeline_graph"]["edges"].append({
                "mode": "diffusion",
                "from_role": "attn_prefill_bidir",
                "from_param": "out_f32",
                "to_role": "diffusion_unmask_step",
                "to_param": "logits",
                "tensor": "logits",
            })
            res_d = verify_bundle(_clone_with_manifest(b_diff, root / "mut_diff", mut_d), strict=False, profile="llm_diffusion")
            self.assertFalse(res_d["passed"])
            self.assertTrue(
                any("BUNDLE_EDGE_SEMANTIC_MISMATCH" in f and "logits" in f for f in res_d["failures"]),
                f"Expected BUNDLE_EDGE_SEMANTIC_MISMATCH for attn->logits, got: {res_d['failures']}",
            )

            b_fp8 = root / "fp8"
            emit_multirung_bundle(
                out_dir=b_fp8,
                rungs="r2b_ada",
                profile="llm_dense",
                model_traits="weight_quant=fp8_e4m3_b128",
                variants="regime",
                verify=False,
            )
            man_f = json.loads((b_fp8 / "bundle_manifest.json").read_text(encoding="utf-8"))
            mut_f = copy.deepcopy(man_f)
            mut_f["pipeline_graph"]["edges"].append({
                "mode": "prefill",
                "from_role": "ue8m7_to_row",
                "from_param": "y_q_u32",
                "to_role": "proj",
                "to_param": "x_e4m3_u32",
                "tensor": "norm_act",
            })
            res_f = verify_bundle(_clone_with_manifest(b_fp8, root / "mut_fp8", mut_f), strict=False, profile="llm_dense")
            self.assertFalse(res_f["passed"])
            self.assertTrue(
                any("BUNDLE_EDGE_SEMANTIC_MISMATCH" in f and "x_e4m3_u32" in f for f in res_f["failures"]),
                f"Expected BUNDLE_EDGE_SEMANTIC_MISMATCH for INT8->FP8, got: {res_f['failures']}",
            )

    def test_04_disconnected_role_tamper_fails_closed(self) -> None:
        """Edge-isolated core role (and l2_graph_while when a producer exists) triggers BUNDLE_PIPELINE_DISCONNECTED_ROLE."""
        with tempfile.TemporaryDirectory(prefix="cg_r6_f33_disc_") as td:
            root = Path(td)
            bdir = root / "dense_l2"
            emit_multirung_bundle(
                out_dir=bdir,
                rungs="r2b_ada",
                profile="llm_dense",
                fusion_level="L2",
                variants="regime",
                verify=False,
            )
            man = json.loads((bdir / "bundle_manifest.json").read_text(encoding="utf-8"))
            mut_gs = copy.deepcopy(man)
            mut_gs["pipeline_graph"]["edges"] = [
                e for e in mut_gs["pipeline_graph"]["edges"]
                if e.get("from_role") != "gpu_sample" and e.get("to_role") != "gpu_sample"
            ]
            res_gs = verify_bundle(_clone_with_manifest(bdir, root / "mut_gs", mut_gs), strict=False, profile="llm_dense")
            self.assertFalse(res_gs["passed"])
            self.assertTrue(
                any("BUNDLE_PIPELINE_DISCONNECTED_ROLE" in f and "gpu_sample" in f for f in res_gs["failures"]),
                f"Expected BUNDLE_PIPELINE_DISCONNECTED_ROLE for gpu_sample, got: {res_gs['failures']}",
            )

            mut_l2 = copy.deepcopy(man)
            mut_l2["pipeline_graph"]["edges"] = [
                e for e in mut_l2["pipeline_graph"]["edges"]
                if e.get("from_role") != "l2_graph_while" and e.get("to_role") != "l2_graph_while"
            ]
            res_l2 = verify_bundle(_clone_with_manifest(bdir, root / "mut_l2", mut_l2), strict=False, profile="llm_dense")
            self.assertFalse(res_l2["passed"])
            self.assertTrue(
                any("BUNDLE_PIPELINE_DISCONNECTED_ROLE" in f and "l2_graph_while" in f for f in res_l2["failures"]),
                f"Expected BUNDLE_PIPELINE_DISCONNECTED_ROLE for l2_graph_while, got: {res_l2['failures']}",
            )

    def test_05_live_rtx4060ti_turnkey_e2e_build_verify_autotune_c11(self) -> None:
        """Full live RTX 4060 Ti pipeline: emit -> build -> verify(--check-fatbins) -> autotune(--regime-sweep) -> C11 select."""
        sm_count = self._require_live_sm89()
        with tempfile.TemporaryDirectory(prefix="cg_r6_f33_e2e_") as td:
            bdir = Path(td) / "llm_dense_turnkey"
            emit_multirung_bundle(
                out_dir=bdir,
                rungs="r2b_ada",
                profile="llm_dense",
                variants="regime",
                verify=False,
                emit_py_demo=True,
            )
            br = build_bundle(bdir, rungs="r2b_ada")
            self.assertTrue(br["passed"], f"build_bundle failed: {br.get('failures')}")

            vr = verify_bundle(bdir, strict=False, check_fatbins=True, target_rung="r2b_ada", profile="llm_dense")
            self.assertTrue(vr["passed"], f"verify_bundle(--check-fatbins) failed: {vr['failures']}")

            cache_p = bdir / "autotune_cache.json"
            ar = autotune_bundle(
                bdir,
                rung="r2b_ada",
                rounds=2,
                n_dim=1024,
                k_dim=1024,
                sm_count=sm_count,
                cache_path=cache_p,
                regime_sweep=True,
            )
            self.assertTrue(ar["passed"])
            entries = json.loads(cache_p.read_text(encoding="utf-8"))["entries"]
            proj_tsha = ar["roles"]["proj"]["table_sha256"]
            self.assertNotIn(f"r2b_ada::proj::{proj_tsha}::*", entries)
            for m_val in (1, 16, 64, 128, 512):
                bk = bucket_shape_key(m_val, sm_count)
                b_key = f"r2b_ada::proj::{proj_tsha}::{bk}"
                self.assertIn(b_key, entries, f"Missing swept bucket {b_key}")
                self.assertIs(entries[b_key]["sanity_checked"], True)
            for role in ("proj", "norm_qk_rope_kv", "gpu_sample", "attn_decode", "proj_decode"):
                self.assertIs(ar["roles"][role]["sanity_checked"], True, f"{role} sanity_checked != True")

            exp_m1 = entries[f"r2b_ada::proj::{proj_tsha}::{bucket_shape_key(1, sm_count)}"]["winner_symbol"]
            exp_m128 = entries[f"r2b_ada::proj::{proj_tsha}::{bucket_shape_key(128, sm_count)}"]["winner_symbol"]

            cg_ffi = _load_cg_ffi(bdir)
            rt_so = Path(br["runtime_so"])

            def _sel(rt_obj, role: str, m: int, n: int, k: int) -> str:
                out_sym = ctypes.c_char_p()
                rc = rt_obj._lib.cg_runtime_select_variant(
                    rt_obj._ctx, role.encode("utf-8"), m, n, k, ctypes.byref(out_sym)
                )
                self.assertGreaterEqual(rc, 0, f"cg_runtime_select_variant failed for {role} M={m}")
                return out_sym.value.decode("utf-8")

            with cg_ffi.CgRuntime(rt_so, bdir, device_id=0, cache_path=str(cache_p)) as rt:
                self.assertEqual(_sel(rt, "proj", 1, 1024, 1024), exp_m1)
                self.assertEqual(_sel(rt, "proj", 128, 1024, 1024), exp_m128)
                # Uncalibrated (N=2048, K=2048) must still hit swept B_M1_SM* / B_M65_256_SM* buckets.
                self.assertEqual(_sel(rt, "proj", 1, 2048, 2048), exp_m1)
                self.assertEqual(_sel(rt, "proj", 128, 2048, 2048), exp_m128)

            # Anti-coincidence check (M5): overriding B_M1_SM* to a distinct valid variant != cold winner must win.
            with cg_ffi.CgRuntime(rt_so, bdir, device_id=0, cache_path=None) as rt_cold:
                cold_m1 = _sel(rt_cold, "proj", 1, 2048, 2048)
            man = json.loads((bdir / "bundle_manifest.json").read_text(encoding="utf-8"))
            proj_syms = [str(v["symbol"]) for v in man["rungs"]["r2b_ada"]["role_tables"]["proj"]["variants"]]
            override_sym = next(s for s in proj_syms if s != cold_m1)
            ovr_cache = json.loads(cache_p.read_text(encoding="utf-8"))
            bk_m1_key = f"r2b_ada::proj::{proj_tsha}::{bucket_shape_key(1, sm_count)}"
            ovr_cache["entries"][bk_m1_key]["winner_symbol"] = override_sym
            ovr_cache_p = bdir / "autotune_override.json"
            ovr_cache_p.write_text(json.dumps(ovr_cache, indent=2), encoding="utf-8")
            with cg_ffi.CgRuntime(rt_so, bdir, device_id=0, cache_path=str(ovr_cache_p)) as rt_ovr:
                self.assertEqual(_sel(rt_ovr, "proj", 1, 2048, 2048), override_sym)


if __name__ == "__main__":
    unittest.main()
