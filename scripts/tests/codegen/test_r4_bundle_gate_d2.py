"""Round-4 D2.3 tests: shrunk orphan exemptions, duplicate/missing-producer edges, and tcgen05 singleton gate."""
from __future__ import annotations

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

SKILL_DIR = Path(__file__).resolve().parents[3]
SCRIPTS_DIR = SKILL_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from gpu_diag_lib import codegen_bundle_gate  # noqa: E402
from gpu_diag_lib.codegen_bundle_gate import verify_bundle  # noqa: E402
from gpu_diag_lib.codegen_codec_registry import BUNDLE_PROFILE_REQUIREMENTS  # noqa: E402
from gpu_diag_lib.codegen_multirung import emit_multirung_bundle  # noqa: E402
from gpu_diag_lib.codegen_regime_basis import compute_table_sha256  # noqa: E402


def _write_mutated_and_verify(base_dir: Path, tmp_root: Path, name: str, manifest: dict, *, profile: str | None = None) -> dict:
    """Write a mutated bundle_manifest.json alongside symlinks to base_dir assets and run verify_bundle(strict=False)."""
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


def _strip_role_from_steps(man: dict, role: str) -> None:
    steps = man["pipeline_graph"]["steps"]
    for phase, plist in list(steps.items()):
        steps[phase] = [st for st in plist if str(st.get("role") or "") != role]


class BundleGateHardeningD2Tests(unittest.TestCase):
    _tmp: tempfile.TemporaryDirectory[str] | None = None
    _root: Path | None = None
    _bundles: dict[str, tuple[Path, dict]] | None = None

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory(prefix="cg_r4_gate_d2_")
        cls._root = Path(cls._tmp.name)
        cls._bundles = {}

    @classmethod
    def tearDownClass(cls) -> None:
        if cls._tmp is not None:
            cls._tmp.cleanup()
            cls._tmp = None
        cls._bundles = None

    @classmethod
    def _get_bundle(cls, key: str, *, rungs: str, profile: str, fusion_level: str = "L1") -> tuple[Path, dict]:
        assert cls._bundles is not None
        if key not in cls._bundles:
            assert cls._root is not None
            bdir = cls._root / key
            emit_multirung_bundle(
                out_dir=bdir,
                rungs=rungs,
                profile=profile,
                fusion_level=fusion_level,
                variants="regime",
                verify=False,
            )
            man = json.loads((bdir / "bundle_manifest.json").read_text(encoding="utf-8"))
            cls._bundles[key] = (bdir, man)
        return cls._bundles[key]

    def test_01_aux_orphan_exempt_shrunk_and_detects_removed_roles(self) -> None:
        self.assertEqual(
            codegen_bundle_gate._AUX_ORPHAN_ROLES_EXEMPT,
            frozenset({"proj_s8_tiled", "proj_nvfp4_qmma"}),
        )
        assert self._root is not None
        for bkey, prof, role in (
            ("dense_r2b", "llm_dense", "proj_s8"),
            ("spec_r2b", "llm_speculative", "spec_accept_reject"),
            ("moe_r2b", "llm_moe", "moe_router_last_cta"),
        ):
            bdir, base_man = self._get_bundle(bkey, rungs="r2b_ada", profile=prof)
            ok_res = verify_bundle(bdir, strict=False, profile=prof)
            self.assertTrue(ok_res["passed"], f"{prof} baseline failed: {ok_res['failures']}")

            mut_man = copy.deepcopy(base_man)
            self.assertIn(role, mut_man["roles_spec"])
            _strip_role_from_steps(mut_man, role)
            bad_res = _write_mutated_and_verify(bdir, self._root, f"mut_orphan_{role}", mut_man, profile=prof)
            self.assertFalse(bad_res["passed"], f"Expected orphan failure for {role}")
            self.assertTrue(
                any("BUNDLE_PIPELINE_ORPHAN_ROLE" in f and role in f for f in bad_res["failures"]),
                f"Expected BUNDLE_PIPELINE_ORPHAN_ROLE for `{role}`, got: {bad_res['failures']}",
            )

    def test_02_duplicate_edge_rejected_and_distinct_mode_allowed(self) -> None:
        assert self._root is not None
        bdir, base_man = self._get_bundle("dense_r2b", rungs="r2b_ada", profile="llm_dense")
        edges = base_man["pipeline_graph"]["edges"]
        self.assertTrue(len(edges) >= 1)

        dup_man = copy.deepcopy(base_man)
        dup_man["pipeline_graph"]["edges"].append(copy.deepcopy(edges[0]))
        dup_res = _write_mutated_and_verify(bdir, self._root, "mut_dup_edge", dup_man, profile="llm_dense")
        self.assertFalse(dup_res["passed"])
        self.assertTrue(
            any("BUNDLE_DUPLICATE_EDGE" in f for f in dup_res["failures"]),
            f"Expected BUNDLE_DUPLICATE_EDGE, got: {dup_res['failures']}",
        )

        # Changing `mode` makes the edge key distinct (no false positive duplicate).
        diff_mode_man = copy.deepcopy(base_man)
        cloned = copy.deepcopy(edges[0])
        cloned["mode"] = f"{cloned.get('mode') or 'default'}_alt_mode"
        diff_mode_man["pipeline_graph"]["edges"].append(cloned)
        dm_res = _write_mutated_and_verify(bdir, self._root, "mut_diff_mode_edge", diff_mode_man, profile="llm_dense")
        self.assertFalse(
            any("BUNDLE_DUPLICATE_EDGE" in f for f in dm_res["failures"]),
            f"Unexpected BUNDLE_DUPLICATE_EDGE for distinct mode: {dm_res['failures']}",
        )

    def test_03_missing_producer_edge_rejected_for_qk_kv_and_l2(self) -> None:
        assert self._root is not None
        bdir_l1, man_l1 = self._get_bundle("dense_r2b", rungs="r2b_ada", profile="llm_dense")
        self.assertIn("norm_qk_rope_q", man_l1["roles_spec"])
        self.assertIn("norm_qk_rope_kv", man_l1["roles_spec"])
        self.assertIn("attn_decode", man_l1["roles_spec"])

        for to_param in ("q_q", "q_scales_ue8m7", "kv_pages"):
            mut = copy.deepcopy(man_l1)
            before = len(mut["pipeline_graph"]["edges"])
            mut["pipeline_graph"]["edges"] = [
                e for e in mut["pipeline_graph"]["edges"]
                if not (e.get("to_role") == "attn_decode" and e.get("to_param") == to_param)
            ]
            self.assertLess(len(mut["pipeline_graph"]["edges"]), before, f"no baseline edge for attn_decode.{to_param}")
            res = _write_mutated_and_verify(bdir_l1, self._root, f"mut_miss_ad_{to_param}", mut, profile="llm_dense")
            self.assertFalse(res["passed"])
            self.assertTrue(
                any("BUNDLE_EDGE_MISSING_PRODUCER" in f and f"attn_decode.{to_param}" in f for f in res["failures"]),
                f"Expected BUNDLE_EDGE_MISSING_PRODUCER for attn_decode.{to_param}, got: {res['failures']}",
            )

        # Broken edge (invalid from_param) must NOT satisfy producer requirement.
        mut_bad_edge = copy.deepcopy(man_l1)
        for e in mut_bad_edge["pipeline_graph"]["edges"]:
            if e.get("to_role") == "attn_decode" and e.get("to_param") == "q_q":
                e["from_param"] = "nonexistent_param"
        res_bad = _write_mutated_and_verify(bdir_l1, self._root, "mut_bad_prod_edge", mut_bad_edge, profile="llm_dense")
        self.assertTrue(
            any("BUNDLE_EDGE_MISSING_PRODUCER" in f and "attn_decode.q_q" in f for f in res_bad["failures"]),
            f"Broken edge must not satisfy producer requirement: {res_bad['failures']}",
        )

        # L2 x_q and conditional x_scales checks.
        bdir_l2, man_l2 = self._get_bundle("dense_l2_r2b", rungs="r2b_ada", profile="llm_dense", fusion_level="L2")
        self.assertIn("l2_gate_up_act", man_l2["roles_spec"])
        self.assertIn("l2_down_resadd_norm", man_l2["roles_spec"])
        ok_l2 = verify_bundle(bdir_l2, strict=False, profile="llm_dense")
        self.assertTrue(ok_l2["passed"], f"L2 baseline failed: {ok_l2['failures']}")

        mut_l2_xq = copy.deepcopy(man_l2)
        mut_l2_xq["pipeline_graph"]["edges"] = [
            e for e in mut_l2_xq["pipeline_graph"]["edges"]
            if not (e.get("to_role") == "l2_down_resadd_norm" and e.get("to_param") == "x_q")
        ]
        res_l2_xq = _write_mutated_and_verify(bdir_l2, self._root, "mut_miss_l2_xq", mut_l2_xq, profile="llm_dense")
        self.assertTrue(
            any("BUNDLE_EDGE_MISSING_PRODUCER" in f and "l2_down_resadd_norm.x_q" in f for f in res_l2_xq["failures"]),
            f"Expected BUNDLE_EDGE_MISSING_PRODUCER for l2_down_resadd_norm.x_q, got: {res_l2_xq['failures']}",
        )

        mut_l2_xs = copy.deepcopy(man_l2)
        l2_params = mut_l2_xs["roles_spec"]["l2_down_resadd_norm"]["c_abi_params"]
        if not any(p.get("name") == "x_scales" for p in l2_params):
            l2_params.append({
                "name": "x_scales",
                "c_type": "const uint16_t*",
                "kind": "dev_ptr",
                "ptr_depth": 1,
                "is_const": True,
                "align": 2,
            })
        mut_l2_xs["pipeline_graph"]["edges"] = [
            e for e in mut_l2_xs["pipeline_graph"]["edges"]
            if not (e.get("to_role") == "l2_down_resadd_norm" and e.get("to_param") == "x_scales")
        ]
        res_l2_xs = _write_mutated_and_verify(bdir_l2, self._root, "mut_miss_l2_xs", mut_l2_xs, profile="llm_dense")
        self.assertTrue(
            any("BUNDLE_EDGE_MISSING_PRODUCER" in f and "l2_down_resadd_norm.x_scales" in f for f in res_l2_xs["failures"]),
            f"Expected BUNDLE_EDGE_MISSING_PRODUCER for l2_down_resadd_norm.x_scales, got: {res_l2_xs['failures']}",
        )

    def test_04_proj_fp4_tcgen05_regime_singleton_rejected(self) -> None:
        assert self._root is not None
        bdir_bw, man_bw = self._get_bundle("dense_r4", rungs="r4_bw_dc", profile="llm_dense")
        ok_bw = verify_bundle(bdir_bw, strict=False, profile="llm_dense")
        self.assertTrue(ok_bw["passed"], f"r4_bw_dc baseline failed: {ok_bw['failures']}")

        rtab = man_bw["rungs"]["r4_bw_dc"]["role_tables"]["proj_fp4_tcgen05"]
        self.assertGreaterEqual(len(rtab["variants"]), 2)

        mut = copy.deepcopy(man_bw)
        m_rtab = mut["rungs"]["r4_bw_dc"]["role_tables"]["proj_fp4_tcgen05"]
        m_rtab["variants"] = m_rtab["variants"][:1]
        m_rtab["table_sha256"] = compute_table_sha256(m_rtab["variants"])
        res = _write_mutated_and_verify(bdir_bw, self._root, "mut_tcgen05_singleton", mut, profile="llm_dense")
        self.assertFalse(res["passed"])
        self.assertTrue(
            any("BUNDLE_REGIME_SINGLETON" in f and "proj_fp4_tcgen05" in f for f in res["failures"]),
            f"Expected BUNDLE_REGIME_SINGLETON for proj_fp4_tcgen05, got: {res['failures']}",
        )

    def test_05_all_eleven_profiles_pass_hardened_gate(self) -> None:
        profiles = sorted(BUNDLE_PROFILE_REQUIREMENTS)
        self.assertEqual(len(profiles), 12)
        for prof in profiles:
            bdir, _man = self._get_bundle(f"allprof_{prof}", rungs="all", profile=prof)
            res = verify_bundle(bdir, strict=False, profile=prof)
            self.assertTrue(res["passed"], f"Profile `{prof}` failed hardened gate: {res['failures']}")


if __name__ == "__main__":
    unittest.main()
