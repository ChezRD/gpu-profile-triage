"""Round-5 E2.3 tests: strict edge dtype/alignment checks, r3_hopper singletons, and attn_verify i8_ue8m7 demo support."""
from __future__ import annotations

import copy
import importlib.util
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

from gpu_diag_lib.codegen_bundle_build import build_bundle  # noqa: E402
from gpu_diag_lib.codegen_bundle_gate import verify_bundle  # noqa: E402
from gpu_diag_lib.codegen_multirung import emit_multirung_bundle  # noqa: E402
from gpu_diag_lib.codegen_regime_basis import compute_table_sha256  # noqa: E402
from gpu_diag_lib.cuda_caps import probe_live_cuda_device  # noqa: E402

DEMO_PY_TMPL = SKILL_DIR / "templates" / "common" / "bindings" / "python" / "demo_layer_cycle.py"
BINDINGS_DIR = SKILL_DIR / "templates" / "common" / "bindings" / "python"


def _write_mutated_and_verify(
    base_dir: Path, tmp_root: Path, name: str, manifest: dict, *, profile: str | None = "llm_dense"
) -> dict:
    mdir = tmp_root / name
    mdir.mkdir(parents=True, exist_ok=True)
    for child in base_dir.iterdir():
        if child.name == "bundle_manifest.json":
            continue
        dst = mdir / child.name
        if not dst.exists():
            dst.symlink_to(child)
    (mdir / "bundle_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return verify_bundle(mdir, strict=False, profile=profile)


def _load_demo_module():
    orig_path = list(sys.path)
    if str(BINDINGS_DIR) not in sys.path:
        sys.path.insert(0, str(BINDINGS_DIR))
    try:
        spec = importlib.util.spec_from_file_location("demo_layer_cycle_e23", DEMO_PY_TMPL)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        sys.path[:] = orig_path


class StrictEdgeGateE2Tests(unittest.TestCase):
    _tmp: tempfile.TemporaryDirectory[str] | None = None
    _root: Path | None = None
    _bundles: dict[str, tuple[Path, dict]] | None = None

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory(prefix="cg_r5_e23_")
        cls._root = Path(cls._tmp.name)
        cls._bundles = {}

    @classmethod
    def tearDownClass(cls) -> None:
        if cls._tmp is not None:
            cls._tmp.cleanup()
            cls._tmp = None
        cls._bundles = None

    @classmethod
    def _get_bundle(
        cls,
        key: str,
        *,
        rungs: str,
        profile: str = "llm_dense",
        model_traits: str | None = None,
        emit_py_demo: bool = False,
    ) -> tuple[Path, dict]:
        assert cls._bundles is not None and cls._root is not None
        if key not in cls._bundles:
            bdir = cls._root / key
            emit_multirung_bundle(
                out_dir=bdir,
                rungs=rungs,
                profile=profile,
                model_traits=model_traits,
                variants="regime",
                verify=False,
                emit_py_demo=emit_py_demo,
            )
            man = json.loads((bdir / "bundle_manifest.json").read_text(encoding="utf-8"))
            cls._bundles[key] = (bdir, man)
        return cls._bundles[key]

    def test_01_positive_configs_pass_hardened_gate(self) -> None:
        """Baseline llm_dense, fp8_e4m3_b128, nvfp4, and attn=mla pass hardened verify_bundle."""
        configs = (
            ("pos_dense", "r2b_ada", None),
            ("pos_fp8", "r2b_ada", "weight_quant=fp8_e4m3_b128"),
            ("pos_nvfp4", "r2b_ada", "weight_quant=nvfp4"),
            ("pos_mla", "all", "attn=mla"),
        )
        for key, rungs, traits in configs:
            with self.subTest(config=key):
                bdir, _ = self._get_bundle(key, rungs=rungs, model_traits=traits)
                res = verify_bundle(bdir, strict=False, profile="llm_dense")
                self.assertTrue(res["passed"], f"{key} failed verify_bundle: {res['failures']}")

    def test_02_edge_dtype_compat_rejects_fp8_fp4_and_scale_mismatches(self) -> None:
        """BUNDLE_EDGE_DTYPE_COMPAT rejects FP8->INT8, FP4->INT8, and scale->data edges."""
        assert self._root is not None
        bdir, base_man = self._get_bundle("pos_dense", rungs="r2b_ada")

        # 1. FP8 (y_e4m3_u32) -> INT4/INT8 (proj.x_u4)
        m_fp8 = copy.deepcopy(base_man)
        m_fp8["roles_spec"]["norm_quant"]["c_abi_params"].append({
            "name": "y_e4m3_u32", "c_type": "uint32_t*", "kind": "dev_ptr", "ptr_depth": 1, "is_const": False, "align": 4,
        })
        m_fp8["pipeline_graph"]["edges"].append({
            "mode": "decode", "from_role": "norm_quant", "from_param": "y_e4m3_u32",
            "to_role": "proj", "to_param": "x_u4", "tensor": "norm_act",
        })
        res_fp8 = _write_mutated_and_verify(bdir, self._root, "mut_fp8_to_int8", m_fp8)
        self.assertFalse(res_fp8["passed"])
        self.assertTrue(
            any("BUNDLE_EDGE_DTYPE_COMPAT" in f and "y_e4m3_u32" in f for f in res_fp8["failures"]),
            f"Expected BUNDLE_EDGE_DTYPE_COMPAT for FP8->INT8, got: {res_fp8['failures']}",
        )

        # 2. FP4 (y_fp4_u32) -> non-FP4 (proj.x_u4)
        m_fp4 = copy.deepcopy(base_man)
        m_fp4["roles_spec"]["norm_quant"]["c_abi_params"].append({
            "name": "y_fp4_u32", "c_type": "uint32_t*", "kind": "dev_ptr", "ptr_depth": 1, "is_const": False, "align": 4,
        })
        m_fp4["pipeline_graph"]["edges"].append({
            "mode": "decode", "from_role": "norm_quant", "from_param": "y_fp4_u32",
            "to_role": "proj", "to_param": "x_u4", "tensor": "norm_act",
        })
        res_fp4 = _write_mutated_and_verify(bdir, self._root, "mut_fp4_to_int8", m_fp4)
        self.assertFalse(res_fp4["passed"])
        self.assertTrue(
            any("BUNDLE_EDGE_DTYPE_COMPAT" in f and "y_fp4_u32" in f for f in res_fp4["failures"]),
            f"Expected BUNDLE_EDGE_DTYPE_COMPAT for FP4->non-FP4, got: {res_fp4['failures']}",
        )

        # 3. Scale pointer (y_scales_u32) -> non-scale data pointer (proj.x_u4)
        m_sc = copy.deepcopy(base_man)
        m_sc["roles_spec"]["norm_quant"]["c_abi_params"].append({
            "name": "y_scales_u32", "c_type": "uint32_t*", "kind": "dev_ptr", "ptr_depth": 1, "is_const": False, "align": 4,
        })
        m_sc["pipeline_graph"]["edges"].append({
            "mode": "decode", "from_role": "norm_quant", "from_param": "y_scales_u32",
            "to_role": "proj", "to_param": "x_u4", "tensor": "norm_act",
        })
        res_sc = _write_mutated_and_verify(bdir, self._root, "mut_scale_to_data", m_sc)
        self.assertFalse(res_sc["passed"])
        self.assertTrue(
            any("BUNDLE_EDGE_DTYPE_COMPAT" in f and "y_scales_u32" in f for f in res_sc["failures"]),
            f"Expected BUNDLE_EDGE_DTYPE_COMPAT for scale->data, got: {res_sc['failures']}",
        )

    def test_03_edge_align_check_rejects_u16_to_vec16_and_unknown_tensor(self) -> None:
        """BUNDLE_EDGE_ALIGN_CHECK rejects uint16_t*->uint4* and unapproved align=4->align=16 tensors."""
        assert self._root is not None
        bdir, base_man = self._get_bundle("pos_dense", rungs="r2b_ada")

        # 1. uint16_t* (align=2) -> uint4* (align=16)
        m_u16 = copy.deepcopy(base_man)
        m_u16["roles_spec"]["norm_quant"]["c_abi_params"].append({
            "name": "y_u16_bad", "c_type": "uint16_t*", "kind": "dev_ptr", "ptr_depth": 1, "is_const": False, "align": 2,
        })
        m_u16["roles_spec"]["proj"]["c_abi_params"].append({
            "name": "x_u4_bad", "c_type": "const uint4*", "kind": "dev_ptr", "ptr_depth": 1, "is_const": True, "align": 16,
        })
        m_u16["pipeline_graph"]["edges"].append({
            "mode": "decode", "from_role": "norm_quant", "from_param": "y_u16_bad",
            "to_role": "proj", "to_param": "x_u4_bad", "tensor": "norm_act",
        })
        res_u16 = _write_mutated_and_verify(bdir, self._root, "mut_align_u16", m_u16)
        self.assertFalse(res_u16["passed"])
        self.assertTrue(
            any("BUNDLE_EDGE_ALIGN_CHECK" in f and "y_u16_bad" in f for f in res_u16["failures"]),
            f"Expected BUNDLE_EDGE_ALIGN_CHECK for uint16_t*->uint4*, got: {res_u16['failures']}",
        )

        # 2. align=4 -> align=16 on unknown tensor (not in 256B-base-aligned allowlist)
        m_unk = copy.deepcopy(base_man)
        m_unk["pipeline_graph"]["tensors"]["unaligned_misc"] = {"dtype": "u32"}
        for e in m_unk["pipeline_graph"]["edges"]:
            if e.get("from_role") == "norm_quant" and e.get("to_role") == "proj" and e.get("to_param") == "x_u4":
                e["tensor"] = "unaligned_misc"
                break
        res_unk = _write_mutated_and_verify(bdir, self._root, "mut_align_unknown_tensor", m_unk)
        self.assertFalse(res_unk["passed"])
        self.assertTrue(
            any("BUNDLE_EDGE_ALIGN_CHECK" in f and "unaligned_misc" in f for f in res_unk["failures"]),
            f"Expected BUNDLE_EDGE_ALIGN_CHECK for unknown tensor, got: {res_unk['failures']}",
        )

    def test_04_r3_hopper_proj_s8_and_wgmma_fp8_ws_singleton_rejected(self) -> None:
        """BUNDLE_REGIME_SINGLETON rejects collapsing r3_hopper/proj_s8 or r3_hopper/rung_isa_wgmma_fp8_ws."""
        assert self._root is not None
        bdir, base_man = self._get_bundle("pos_r3_hopper", rungs="r3_hopper")
        ok = verify_bundle(bdir, strict=False, profile="llm_dense")
        self.assertTrue(ok["passed"], f"r3_hopper baseline failed: {ok['failures']}")

        for role in ("proj_s8", "rung_isa_wgmma_fp8_ws"):
            with self.subTest(role=role):
                rtab = base_man["rungs"]["r3_hopper"]["role_tables"][role]
                self.assertGreaterEqual(len(rtab["variants"]), 2, f"{role} baseline must have >=2 variants")
                mut = copy.deepcopy(base_man)
                m_rtab = mut["rungs"]["r3_hopper"]["role_tables"][role]
                m_rtab["variants"] = m_rtab["variants"][:1]
                m_rtab["table_sha256"] = compute_table_sha256(m_rtab["variants"])
                res = _write_mutated_and_verify(bdir, self._root, f"mut_r3_single_{role}", mut)
                self.assertFalse(res["passed"])
                self.assertTrue(
                    any("BUNDLE_REGIME_SINGLETON" in f and role in f for f in res["failures"]),
                    f"Expected BUNDLE_REGIME_SINGLETON for r3_hopper/{role}, got: {res['failures']}",
                )

    def test_05_demo_layer_cycle_attn_verify_i8_detection_and_live_run(self) -> None:
        """demo_layer_cycle.py detects fp32 vs i8_ue8m7 attn_verify and passes live RTX 4060 Ti subprocess run."""
        assert self._root is not None
        demo_mod = _load_demo_module()
        self.assertTrue(hasattr(demo_mod, "_detect_attn_i8_modes"), "Missing _detect_attn_i8_modes helper")

        b_fp32 = self._root / "demo_man_fp32"
        b_fp32.mkdir(parents=True, exist_ok=True)
        (b_fp32 / "bundle_manifest.json").write_text(
            json.dumps({
                "roles_spec": {
                    "attn_prefill": {"c_abi_params": [{"name": "d_out_q", "c_type": "uint32_t*"}]},
                    "attn_verify": {"c_abi_params": [{"name": "out_f32", "c_type": "float*"}]},
                }
            }),
            encoding="utf-8",
        )
        self.assertEqual(demo_mod._detect_attn_i8_modes(b_fp32), (True, False))

        b_i8 = self._root / "demo_man_i8"
        b_i8.mkdir(parents=True, exist_ok=True)
        (b_i8 / "bundle_manifest.json").write_text(
            json.dumps({
                "roles_spec": {
                    "attn_prefill": {"c_abi_params": [{"name": "d_out_q", "c_type": "uint32_t*"}]},
                    "attn_verify": {"c_abi_params": [{"name": "d_out_q", "c_type": "uint32_t*"}, {"name": "d_out_scales", "c_type": "uint16_t*"}]},
                }
            }),
            encoding="utf-8",
        )
        self.assertEqual(demo_mod._detect_attn_i8_modes(b_i8), (True, True))

        if not shutil.which("nvcc"):
            raise unittest.SkipTest("nvcc required for live demo_layer_cycle.py subprocess proof")
        dev = probe_live_cuda_device()
        if dev is None or int(dev.get("sm_num") or 0) < 89:
            raise unittest.SkipTest("live sm_89+ GPU required")

        bdir, _ = self._get_bundle("live_demo_r2b", rungs="r2b_ada", emit_py_demo=True)
        build_res = build_bundle(bdir, rungs="r2b_ada")
        self.assertTrue(build_res["passed"], f"build_bundle failed: {build_res}")
        demo_script = bdir / "bindings" / "python" / "demo_layer_cycle.py"
        if not demo_script.is_file():
            demo_script = DEMO_PY_TMPL
        ok_run = subprocess.run(
            [sys.executable, str(demo_script), "--bundle-dir", str(bdir), "--verify-fp64"],
            capture_output=True, text=True, check=False, timeout=120,
        )
        self.assertEqual(ok_run.returncode, 0, f"demo failed: {ok_run.stdout}\n{ok_run.stderr}")
        self.assertIn("DEMO_LAYER_CYCLE: PASS", ok_run.stdout)

        bad_run = subprocess.run(
            [sys.executable, str(demo_script), "--bundle-dir", str(bdir), "--verify-fp64", "--plant-fault"],
            capture_output=True, text=True, check=False, timeout=120,
        )
        self.assertEqual(bad_run.returncode, 2, f"planted fault expected rc=2: {bad_run.stdout}\n{bad_run.stderr}")
        self.assertIn("DEMO_LAYER_CYCLE: FAIL", bad_run.stderr)


if __name__ == "__main__":
    unittest.main()
