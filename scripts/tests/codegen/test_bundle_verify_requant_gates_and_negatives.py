"""Tests for fail-closed `bundle-verify` requantization profile gates and adversarial negatives."""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.gpu_diag_lib.codegen_bundle_gate import (  # noqa: E402
    validate_requant_edge_spec,
    verify_bundle,
)
from scripts.gpu_diag_lib.codegen_multirung import emit_multirung_bundle  # noqa: E402
from scripts.gpu_diag_lib.codegen_requant_cli import (  # noqa: E402
    classify_requant_edge,
    evaluate_bundle_requant,
)
from scripts.gpu_diag_lib.config_loader import load_abi_schema_cfg, load_codecs_cfg  # noqa: E402


def _has_code(result: dict[str, Any], code: str) -> bool:
    return any(str(f).startswith(f"{code}:") for f in result.get("failures") or ())


class TestBundleVerifyRequantGatesAndNegatives(unittest.TestCase):
    _tmpdir: tempfile.TemporaryDirectory[str] | None = None
    _base_bundle: Path | None = None
    _base_manifest: dict[str, Any] | None = None
    _rf: dict[str, int] | None = None

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmpdir = tempfile.TemporaryDirectory()
        cls._base_bundle = Path(cls._tmpdir.name) / "base_bundle"
        cls._base_manifest = emit_multirung_bundle(
            out_dir=cls._base_bundle,
            rungs="r2b_ada",
            profile="repack",
            variants="1",
            verify=True,
        )
        schema = load_abi_schema_cfg()
        cls._rf = {str(k): int(v) for k, v in schema["constants"]["requant_flag"].items()}

    @classmethod
    def tearDownClass(cls) -> None:
        if cls._tmpdir is not None:
            cls._tmpdir.cleanup()

    def _copy_and_tamper(
        self,
        td: str,
        *,
        manifest_patch: dict[str, Any] | None = None,
        extra_files: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        assert self._base_bundle is not None and self._base_manifest is not None
        dst = Path(td) / "b"
        shutil.copytree(self._base_bundle, dst)
        man = json.loads(json.dumps(self._base_manifest))
        if manifest_patch:
            man.update(manifest_patch)
        (dst / "bundle_manifest.json").write_text(json.dumps(man, indent=2), encoding="utf-8")
        if extra_files:
            for rel, content in extra_files.items():
                fp = dst / rel
                fp.parent.mkdir(parents=True, exist_ok=True)
                fp.write_text(content, encoding="utf-8")
        return verify_bundle(dst, strict=True)

    def test_backwards_compat_and_clean_requant_profile_pass(self) -> None:
        assert self._base_bundle is not None
        base_res = verify_bundle(self._base_bundle, strict=True)
        self.assertTrue(base_res["passed"], base_res["failures"])

        clean_edges: list[dict[str, Any]] = [
            {
                "src_codec": "fp8_e4m3_b128",
                "dst_codec": "int4_g128",
                "has_hessian": True,
                "auto_escalate": True,
                "escalate_codec": "int8",
            },
            {
                "src_codec": "bf16",
                "dst_codec": "fq2",
                "has_hessian": True,
                "auto_escalate": True,
                "escalate_codec": "int4_g128",
                "bcjr_iters": 2,
                "trellis_l": 12,
            },
            {
                "src_codec": "bf16_tca_tbe",
                "dst_codec": "bf16",
            },
            {
                "src_codec": "fp8_e4m3_tca_tbe",
                "dst_codec": "fp8_e4m3_b128",
            },
            {
                "src_codec": "bf16",
                "dst_codec": "fq2",
                "data_free": True,
            },
            {
                "src_codec": "q4_0",
                "dst_codec": "int4_g128",
                "allow_lossy": True,
            },
            {
                "src_codec": "int4_g128",
                "dst_codec": "int8",
                "allow_upquant": True,
            },
            {
                "src_codec": "int4_g128",
                "dst_codec": "int4_g128",
                "preserve_scale_zp": True,
            },
            {
                "src_codec": "fp8_e4m3_b128",
                "dst_codec": "int4_g128",
                "has_hessian": True,
                "routed_expert": True,
                "dxxt_ptr": 0,
                "gptaq_alpha": 0.0,
            },
            {
                "src_codec": "fp8_e4m3_b128",
                "dst_codec": "fq2",
                "has_hessian": True,
            },
            {
                "src_codec": "q8_0",
                "dst_codec": "int4_g128",
                "has_hessian": True,
            },
            {
                "src_codec": "bf16",
                "dst_codec": "int4_g128",
                "use_gsq": True,
                "cal_tokens": 512,
                "k_cols": 256,
            },
        ]
        with tempfile.TemporaryDirectory() as td:
            res = self._copy_and_tamper(td, manifest_patch={"requant_edges": clean_edges})
            self.assertTrue(res["passed"], res["failures"])

        # Direct parity check against classify_requant_edge / evaluate_bundle_requant.
        ent = classify_requant_edge("bf16_tca_tbe", "bf16")
        self.assertEqual(ent["edge_class"], "ENTROPY_LOSSLESS")
        ev_ent = evaluate_bundle_requant("bf16_tca_tbe", "bf16")
        self.assertTrue(ev_ent["ok"])
        self.assertEqual(validate_requant_edge_spec({"src_codec": "bf16_tca_tbe", "dst_codec": "bf16"}), [])

    def test_hessian_required_on_fp8_to_int4_and_sub3bpw(self) -> None:
        cases = [
            {"src_codec": "fp8_e4m3_b128", "dst_codec": "int4_g128"},
            {"src_codec": "bf16", "dst_codec": "fq2"},
            {"src_codec": "int4_g128", "dst_codec": "fq2", "allow_lossy": True},
        ]
        for spec in cases:
            ev = evaluate_bundle_requant(
                spec["src_codec"],
                spec["dst_codec"],
                allow_lossy=bool(spec.get("allow_lossy", False)),
            )
            self.assertFalse(ev["ok"], f"evaluate_bundle_requant must reject {spec}")
            with tempfile.TemporaryDirectory() as td:
                res = self._copy_and_tamper(td, manifest_patch={"requant_edges": [spec]})
                self.assertFalse(res["passed"])
                self.assertTrue(_has_code(res, "BUNDLE_REQUANT_HESSIAN_REQUIRED"), res["failures"])

    def test_lossy_coarsen_and_upquant_forbidden_without_overrides(self) -> None:
        lossy_cases = [
            {"src_codec": "q4_0", "dst_codec": "int4_g128"},
            {"src_codec": "plain8_g32", "dst_codec": "plain8_g512"},
        ]
        for spec in lossy_cases:
            cl = classify_requant_edge(spec["src_codec"], spec["dst_codec"])
            self.assertIn("GROUP_COARSEN_LOSSY", cl["edge_flag_names"])
            with tempfile.TemporaryDirectory() as td:
                res = self._copy_and_tamper(td, manifest_patch={"requant_edges": [spec]})
                self.assertFalse(res["passed"])
                self.assertTrue(_has_code(res, "BUNDLE_REQUANT_LOSSY_FORBIDDEN"), res["failures"])

        upquant_cases = [
            {"src_codec": "int4_g128", "dst_codec": "int8"},
            {"src_codec": "fq2", "dst_codec": "int4_g128"},
        ]
        for spec in upquant_cases:
            cl = classify_requant_edge(spec["src_codec"], spec["dst_codec"])
            self.assertEqual(cl["edge_class"], "REDUNDANT_UPQUANT")
            with tempfile.TemporaryDirectory() as td:
                res = self._copy_and_tamper(td, manifest_patch={"requant_edges": [spec]})
                self.assertFalse(res["passed"])
                self.assertTrue(_has_code(res, "BUNDLE_REQUANT_UPQUANT_FORBIDDEN"), res["failures"])

        # Entropy-lossless decompression must stay allowed even though dst.bpw > src.bpw.
        with tempfile.TemporaryDirectory() as td:
            res = self._copy_and_tamper(
                td,
                manifest_patch={
                    "requant_edges": [
                        {"src_codec": "bf16_tca_tbe", "dst_codec": "bf16"},
                        {"src_codec": "fp8_e4m3_tca_tbe", "dst_codec": "fp8_e4m3_b128"},
                    ],
                },
            )
            self.assertTrue(res["passed"], res["failures"])

    def test_auto_escalation_self_loop_nonincreasing_and_multihop_cycles(self) -> None:
        bad_single = [
            {"src_codec": "bf16", "dst_codec": "fq2", "has_hessian": True, "auto_escalate": True},
            {"src_codec": "bf16", "dst_codec": "fq2", "has_hessian": True, "auto_escalate": True, "escalate_codec": "bogus_codec"},
            {"src_codec": "bf16", "dst_codec": "fq2", "has_hessian": True, "auto_escalate": True, "escalate_codec": "fq2"},
            {"src_codec": "bf16", "dst_codec": "int4_g128", "has_hessian": True, "auto_escalate": True, "escalate_codec": "fq2"},
        ]
        for spec in bad_single:
            with tempfile.TemporaryDirectory() as td:
                res = self._copy_and_tamper(td, manifest_patch={"requant_edges": [spec]})
                self.assertFalse(res["passed"])
                self.assertTrue(_has_code(res, "BUNDLE_REQUANT_ESCALATION_CYCLE"), res["failures"])

        # 2-hop cycle A -> B -> A and 3-hop cycle A -> B -> C -> A.
        two_hop = [
            {"src_codec": "bf16", "dst_codec": "fq2", "has_hessian": True, "auto_escalate": True, "escalate_codec": "int4_g128"},
            {"src_codec": "bf16", "dst_codec": "int4_g128", "has_hessian": True, "auto_escalate": True, "escalate_codec": "fq2"},
        ]
        three_hop = [
            {"src_codec": "bf16", "dst_codec": "fq2", "has_hessian": True, "auto_escalate": True, "escalate_codec": "fq3"},
            {"src_codec": "bf16", "dst_codec": "fq3", "has_hessian": True, "auto_escalate": True, "escalate_codec": "int4_g128"},
            {"src_codec": "bf16", "dst_codec": "int4_g128", "has_hessian": True, "auto_escalate": True, "escalate_codec": "fq2"},
        ]
        for cyc in (two_hop, three_hop):
            with tempfile.TemporaryDirectory() as td:
                res = self._copy_and_tamper(td, manifest_patch={"requant_edges": cyc})
                self.assertFalse(res["passed"])
                self.assertTrue(_has_code(res, "BUNDLE_REQUANT_ESCALATION_CYCLE"), res["failures"])

    def test_asym_idempotency_routed_expert_gsq_bcjr_and_template_leaks(self) -> None:
        # Asymmetric self-requant tampering.
        asym_bad = [
            {"src_codec": "int4_g128", "dst_codec": "int4_g128", "preserve_scale_zp": False},
            {"src_codec": "int4_g128", "dst_codec": "int4_g128", "idempotent_copy_bypassed": True},
            {"src_codec": "int4_g128", "dst_codec": "int4_g128", "requant_flags": 0},
        ]
        for spec in asym_bad:
            with tempfile.TemporaryDirectory() as td:
                res = self._copy_and_tamper(td, manifest_patch={"requant_edges": [spec]})
                self.assertFalse(res["passed"])
                self.assertTrue(_has_code(res, "BUNDLE_REQUANT_ASYM_IDEMPOTENCY_TAMPER"), res["failures"])

        # ROUTED_EXPERT with dxxt_ptr != 0, has_dxxt=True, gptaq_alpha > 0, or via flag bit.
        routed_bad = [
            {"src_codec": "fp8_e4m3_b128", "dst_codec": "int4_g128", "has_hessian": True, "routed_expert": True, "dxxt_ptr": 1234},
            {"src_codec": "fp8_e4m3_b128", "dst_codec": "int4_g128", "has_hessian": True, "routed_expert": True, "has_dxxt": True},
            {"src_codec": "fp8_e4m3_b128", "dst_codec": "int4_g128", "has_hessian": True, "routed_expert": True, "gptaq_alpha": 0.25},
            {
                "src_codec": "fp8_e4m3_b128",
                "dst_codec": "int4_g128",
                "has_hessian": True,
                "requant_flags": self._rf["ROUTED_EXPERT"],
                "dxxt_ptr": 4096,
            },
        ]
        for spec in routed_bad:
            with tempfile.TemporaryDirectory() as td:
                res = self._copy_and_tamper(td, manifest_patch={"requant_edges": [spec]})
                self.assertFalse(res["passed"])
                self.assertTrue(_has_code(res, "BUNDLE_REQUANT_ROUTED_EXPERT_DXXT"), res["failures"])

        # GSQ rank deficiency (cal_tokens <= k_cols) and BCJR L > 12.
        gsq_bad = [
            {"src_codec": "bf16", "dst_codec": "int4_g128", "use_gsq": True, "cal_tokens": 128, "k_cols": 128},
            {
                "src_codec": "bf16",
                "dst_codec": "int4_g128",
                "requant_flags": self._rf["USE_GSQ"],
                "cal_tokens": 64,
                "k_cols": 256,
            },
        ]
        for spec in gsq_bad:
            with tempfile.TemporaryDirectory() as td:
                res = self._copy_and_tamper(td, manifest_patch={"requant_edges": [spec]})
                self.assertFalse(res["passed"])
                self.assertTrue(_has_code(res, "BUNDLE_REQUANT_GSQ_RANK_DEFICIENT"), res["failures"])

        with tempfile.TemporaryDirectory() as td:
            res = self._copy_and_tamper(
                td,
                manifest_patch={
                    "requant_edges": [
                        {"src_codec": "bf16", "dst_codec": "fq2", "has_hessian": True, "bcjr_iters": 1, "trellis_l": 13},
                    ],
                },
            )
            self.assertFalse(res["passed"])
            self.assertTrue(_has_code(res, "BUNDLE_REQUANT_BCJR_L_EXCEEDED"), res["failures"])

        # Unexpanded template token leak across all 4 common/cg_requant_*.{h,c} files.
        for rel in (
            "common/cg_requant_abi.h",
            "common/cg_requant_table.c",
            "common/cg_requant_plan.c",
            "common/cg_requant_exec.c",
        ):
            with tempfile.TemporaryDirectory() as td:
                res = self._copy_and_tamper(td, extra_files={rel: "/* @@UNEXPANDED_TOKEN@@ */\n"})
                self.assertFalse(res["passed"])
                self.assertTrue(_has_code(res, "BUNDLE_UNEXPANDED_TEMPLATE"), res["failures"])

        # ABI *_codec_id parity: valid SAFE_DOWNQUANT + escalation and 2-hop cycle via numeric codec_id.
        wc = load_codecs_cfg()["weight_codecs"]
        with tempfile.TemporaryDirectory() as td:
            res_ok = self._copy_and_tamper(
                td,
                manifest_patch={
                    "requant_edges": [
                        {
                            "src_codec_id": int(wc["bf16"]["codec_id"]),
                            "dst_codec_id": int(wc["fq2"]["codec_id"]),
                            "has_hessian": True,
                            "auto_escalate": True,
                            "escalate_codec_id": int(wc["int4_g128"]["codec_id"]),
                        },
                    ],
                },
            )
            self.assertTrue(res_ok["passed"], res_ok["failures"])
        with tempfile.TemporaryDirectory() as td:
            res_cyc = self._copy_and_tamper(
                td,
                manifest_patch={
                    "requant_edges": [
                        {
                            "src_codec_id": int(wc["bf16"]["codec_id"]),
                            "dst_codec_id": int(wc["fq2"]["codec_id"]),
                            "has_hessian": True,
                            "auto_escalate": True,
                            "escalate_codec_id": int(wc["int4_g128"]["codec_id"]),
                        },
                        {
                            "src_codec_id": int(wc["bf16"]["codec_id"]),
                            "dst_codec_id": int(wc["int4_g128"]["codec_id"]),
                            "has_hessian": True,
                            "auto_escalate": True,
                            "escalate_codec_id": int(wc["fq2"]["codec_id"]),
                        },
                    ],
                },
            )
            self.assertFalse(res_cyc["passed"])
            self.assertTrue(_has_code(res_cyc, "BUNDLE_REQUANT_ESCALATION_CYCLE"), res_cyc["failures"])

        # Malformed requant container types must fail closed with BUNDLE_REQUANT_INVALID_SPEC.
        bad_manifests = [
            {"requant_edges": "not_a_list"},
            {"requant_profile": 123},
            {"requant_specs": "oops"},
            {"requant_profile": {"edges": "bad"}},
            {"requant_specs": {"edge0": "bad"}},
        ]
        for patch in bad_manifests:
            with tempfile.TemporaryDirectory() as td:
                res_bad = self._copy_and_tamper(td, manifest_patch=patch)
                self.assertFalse(res_bad["passed"])
                self.assertTrue(_has_code(res_bad, "BUNDLE_REQUANT_INVALID_SPEC"), res_bad["failures"])


if __name__ == "__main__":
    unittest.main()
