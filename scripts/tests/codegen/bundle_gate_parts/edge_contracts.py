"""Edge-contract and pipeline-graph verification tests for `cg_bundle_v2`."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

from .common import (
    compute_abi_sha256,
    emit_multirung_bundle,
    verify_bundle,
)


class EdgeContractsMixin:
    """Verify aligned KV/IO edges, `pipeline_graph`, and fail-closed `BUNDLE_EDGE_CONTRACT_MISMATCH`."""

    def test_23_pipeline_graph_and_edge_contract_gate(self) -> None:
        with tempfile.TemporaryDirectory(prefix="gd_edge_ok_") as td:
            out = Path(td) / "llm_dense"
            man = emit_multirung_bundle(
                out_dir=out,
                rungs="r2b_ada",
                fusion_level="L1",
                profile="llm_dense",
                verify=False,
            )
            self.assertTrue(man["passed"])
            pgraph = man.get("pipeline_graph")
            self.assertIsInstance(pgraph, dict)
            self.assertIn("kv_pages", pgraph["tensors"])
            self.assertIn("block_tables", pgraph["tensors"])
            self.assertGreater(len(pgraph["edges"]), 0)

            rs = man["roles_spec"]
            for kv_role in ("norm_qk_rope_kv", "attn_decode", "attn_verify"):
                kvc = rs[kv_role]["kv_contract"]
                self.assertEqual(kvc["kv_pack"], "paged_4k", kv_role)
                self.assertEqual(kvc["page_tokens"], 32, kv_role)
                pnames = {p["name"] for p in rs[kv_role]["c_abi_params"]}
                self.assertIn("block_tables", pnames, kv_role)
                self.assertIn("max_pages", pnames, kv_role)

            ad_params = {p["name"]: p for p in rs["attn_decode"]["c_abi_params"]}
            nq_params = {p["name"]: p for p in rs["norm_quant"]["c_abi_params"]}
            qk_params = {p["name"]: p for p in rs["norm_qk_rope_kv"]["c_abi_params"]}
            self.assertIn("q_scales_ue8m7", ad_params)
            self.assertEqual(ad_params["q_scales_ue8m7"]["c_type"], "const uint16_t*")
            self.assertEqual(nq_params["x_q_in"]["c_type"], "const uint32_t*")
            self.assertEqual(nq_params["x_scales_in"]["c_type"], "const uint16_t*")
            self.assertEqual(qk_params["k_q_in"]["c_type"], "const uint32_t*")
            self.assertEqual(qk_params["k_scales_in"]["c_type"], "const uint16_t*")

            bv = verify_bundle(out, strict=False, check_fatbins=False)
            self.assertTrue(bv["passed"], bv["failures"])

            base_man = json.loads((out / "bundle_manifest.json").read_text(encoding="utf-8"))

            # 1. Negative tamper: page_tokens 32 vs 64
            m_ptok = json.loads(json.dumps(base_man))
            m_ptok["roles_spec"]["attn_decode"]["kv_contract"]["page_tokens"] = 64
            (out / "bundle_manifest.json").write_text(json.dumps(m_ptok, indent=2), encoding="utf-8")
            bv_ptok = verify_bundle(out, strict=False, check_fatbins=False)
            self.assertFalse(bv_ptok["passed"])
            self.assertTrue(any("BUNDLE_EDGE_CONTRACT_MISMATCH" in f and "page_tokens" in f for f in bv_ptok["failures"]), bv_ptok["failures"])

            # 2. Negative tamper: float* vs uint16_t* scale mismatch
            m_sc = json.loads(json.dumps(base_man))
            for p in m_sc["roles_spec"]["norm_quant"]["c_abi_params"]:
                if p["name"] == "x_scales_in":
                    p["c_type"] = "const float*"
            m_sc["roles_spec"]["norm_quant"]["abi_sha256"] = compute_abi_sha256(m_sc["roles_spec"]["norm_quant"]["c_abi_params"])
            (out / "bundle_manifest.json").write_text(json.dumps(m_sc, indent=2), encoding="utf-8")
            bv_sc = verify_bundle(out, strict=False, check_fatbins=False)
            self.assertFalse(bv_sc["passed"])
            self.assertTrue(any("BUNDLE_EDGE_CONTRACT_MISMATCH" in f and "dtype mismatch" in f for f in bv_sc["failures"]), bv_sc["failures"])

            # 3. Negative tamper: missing block_tables on paged_4k consumer
            m_bt = json.loads(json.dumps(base_man))
            m_bt["roles_spec"]["attn_decode"]["c_abi_params"] = [
                p for p in m_bt["roles_spec"]["attn_decode"]["c_abi_params"] if p["name"] != "block_tables"
            ]
            m_bt["roles_spec"]["attn_decode"]["abi_sha256"] = compute_abi_sha256(m_bt["roles_spec"]["attn_decode"]["c_abi_params"])
            (out / "bundle_manifest.json").write_text(json.dumps(m_bt, indent=2), encoding="utf-8")
            bv_bt = verify_bundle(out, strict=False, check_fatbins=False)
            self.assertFalse(bv_bt["passed"])
            self.assertTrue(any("BUNDLE_EDGE_CONTRACT_MISMATCH" in f and "block_tables" in f for f in bv_bt["failures"]), bv_bt["failures"])

            # 4. Negative tamper: uint32_t* -> float4* dtype mismatch
            m_dt = json.loads(json.dumps(base_man))
            for p in m_dt["roles_spec"]["norm_qk_rope_kv"]["c_abi_params"]:
                if p["name"] == "k_q_in":
                    p["c_type"] = "const float4*"
            m_dt["roles_spec"]["norm_qk_rope_kv"]["abi_sha256"] = compute_abi_sha256(m_dt["roles_spec"]["norm_qk_rope_kv"]["c_abi_params"])
            (out / "bundle_manifest.json").write_text(json.dumps(m_dt, indent=2), encoding="utf-8")
            bv_dt = verify_bundle(out, strict=False, check_fatbins=False)
            self.assertFalse(bv_dt["passed"])
            self.assertTrue(any("BUNDLE_EDGE_CONTRACT_MISMATCH" in f and "dtype mismatch" in f for f in bv_dt["failures"]), bv_dt["failures"])

            # 5. Negative tamper: missing pipeline_graph under strict=True
            m_no_pg = json.loads(json.dumps(base_man))
            m_no_pg.pop("pipeline_graph", None)
            (out / "bundle_manifest.json").write_text(json.dumps(m_no_pg, indent=2), encoding="utf-8")
            bv_pg = verify_bundle(out, strict=True, check_fatbins=False)
            self.assertFalse(bv_pg["passed"])
            self.assertTrue(any("BUNDLE_EDGE_CONTRACT_MISMATCH" in f and "pipeline_graph" in f for f in bv_pg["failures"]), bv_pg["failures"])

            # 6. Restore and check resid=fp32 & resid=i16_ue8m7 emit clean aligned edge graphs
            for resid in ("fp32", "i16_ue8m7"):
                out_r = Path(td) / f"llm_dense_{resid}"
                man_r = emit_multirung_bundle(
                    out_dir=out_r,
                    rungs="r2b_ada",
                    fusion_level="L1",
                    profile="llm_dense",
                    model_traits=f"resid={resid}",
                    verify=False,
                )
                self.assertTrue(man_r["passed"], resid)
                bv_r = verify_bundle(out_r, strict=False, check_fatbins=False)
                self.assertTrue(bv_r["passed"], f"{resid}: {bv_r['failures']}")
