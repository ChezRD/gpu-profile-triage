"""Contract tests for Task 10: unified `triage`, `proof-packet`, and KB signal pairs for Intel Xe GPU & Intel CPU OpenCL.

Contract:
- Plan Task 10 (`xe_opencl_parity_plan.md`):
  - `proof_packet.build_proof_packet()` accepts native Intel Xe & Intel OpenCL CPU reports (`xe_trace`,
    `xe_hotspots`/`xe_gtpin`, `xe_audit`/`intel_cpu_audit`, `xe_faial`, `xe_sanitize`, `xe_ocloc_matrix`/
    `intel_cpu_matrix`, `xe_isa_verify`/`intel_cpu_isa_verify`, `xe_sync_check`) with identical fail-closed
    `not_proven` discipline to CUDA.
  - `triage_manifest_parts/audit_findings.py` surfaces `intel_cpu_audit` findings (`AUDIT_INTEL_CPU_STACK_SPILL`,
    `AUDIT_INTEL_CPU_SCALAR_FALLBACK`, `AUDIT_INTEL_CPU_VPGATHER`).
  - `config/kb_signal_pairs.toml` maps all new Xe/CPU signals to real existing KB cards (`kb-lint` passes).
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

_SCRIPTS_DIR = str(Path(__file__).resolve().parents[2])
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from gpu_diag_lib import config_loader, proof_packet  # noqa: E402
from gpu_diag_lib.triage_manifest_parts.audit_findings import _collect_audit_findings  # noqa: E402


def _write_json(p: Path, obj: dict) -> Path:
    p.write_text(json.dumps(obj), encoding="utf-8")
    return p


class XeFullParityClosureTests(unittest.TestCase):
    EXEC_TIER = "unit"
    PLATFORM = "common"

    def test_01_proof_packet_accepts_clean_xe_and_intel_cpu_reports(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            tr = _write_json(d / "tr.json", {"kind": "xe_trace", "returncode": 0, "summary": {"window_wall_ms": 10.0, "gpu_busy_ms": 9.8, "gpu_idle_pct": 2.0}, "kernels": []})
            au = _write_json(d / "au.json", {"kind": "intel_cpu_audit", "passed": True, "has_warnings": False, "spills": [], "scalar_fallback_warnings": [], "gather_warnings": [], "div_storm_warnings": [], "summary": {"kernel_count": 1, "spill_kernels": 0}})
            fa = _write_json(d / "fa.json", {"kind": "xe_faial", "passed": True, "cost_warning_count": 0, "kernels_analyzed": ["k_ok"], "failures": []})
            sa = _write_json(d / "sa.json", {"kind": "xe_sanitize", "passed": True, "error_count": 0, "errors": [], "enabled_layers": ["OCLGRIND_MEMCHECK"]})
            pm = _write_json(d / "pm.json", {"kind": "intel_cpu_matrix", "passed": True, "rungs": [{"arch": "avx2", "passed": True}]})
            sv = _write_json(d / "sv.json", {"kind": "intel_cpu_isa_verify", "passed": True, "kernels_checked": 1, "failures": []})
            sy = _write_json(d / "sy.json", {"kind": "xe_sync_check", "passed": True, "kernels_analyzed": ["k_ok"], "cta_barrier_divergence": [], "split_barrier_mismatches": []})

            pkt = proof_packet.build_proof_packet(
                workload="xe_ocl_test",
                claim="clean parity",
                nsys_path=tr,
                audit_path=au,
                faial_path=fa,
                sanitize_path=sa,
                ptxas_path=pm,
                sass_verify_path=sv,
                xe_sync_path=sy,
                parity_passed=True,
                git_override={"dirty": False, "commit": "abc123", "branch": "main"},
            )
            gate_by_name = {g["name"]: g for g in pkt["gates"]}
            self.assertTrue(gate_by_name["pure_int_zero_spill_audit"]["passed"], gate_by_name["pure_int_zero_spill_audit"])
            self.assertTrue(gate_by_name["faial_formal_drf"]["passed"], gate_by_name["faial_formal_drf"])
            self.assertTrue(gate_by_name["compute_sanitizer_4tool"]["passed"], gate_by_name["compute_sanitizer_4tool"])
            self.assertTrue(gate_by_name["xe_sync_check"]["passed"], gate_by_name["xe_sync_check"])

    def test_02_proof_packet_fails_closed_on_xe_faial_bc_or_cpu_spill_or_sync_div(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            au_bad = _write_json(d / "au_bad.json", {"kind": "intel_cpu_audit", "passed": False, "spills": [{"kernel": "k_bad", "stack_spill_ops": 2, "stack_frame_bytes": 512}], "summary": {"kernel_count": 1, "spill_kernels": 1}})
            fa_bad = _write_json(d / "fa_bad.json", {"kind": "xe_faial", "passed": True, "cost_warning_count": 2, "kernels_analyzed": ["k_bad"], "failures": []})
            sa_bad = _write_json(d / "sa_bad.json", {"kind": "xe_sanitize", "passed": False, "error_count": 1, "errors": ["data race"]})
            sy_bad = _write_json(d / "sy_bad.json", {"kind": "xe_sync_check", "passed": False, "kernels_analyzed": ["k_bad"], "cta_barrier_divergence": [{"code": "XE_WG_BARRIER_DIVERGENCE"}], "split_barrier_mismatches": []})

            pkt = proof_packet.build_proof_packet(
                workload="xe_ocl_bad",
                claim="must fail",
                audit_path=au_bad,
                faial_path=fa_bad,
                sanitize_path=sa_bad,
                xe_sync_path=sy_bad,
                parity_passed=True,
                git_override={"dirty": False, "commit": "abc123", "branch": "main"},
            )
            gate_by_name = {g["name"]: g for g in pkt["gates"]}
            self.assertFalse(gate_by_name["pure_int_zero_spill_audit"]["passed"])
            self.assertFalse(gate_by_name["faial_formal_drf"]["passed"])
            self.assertFalse(gate_by_name["compute_sanitizer_4tool"]["passed"])
            self.assertFalse(gate_by_name["xe_sync_check"]["passed"])
            self.assertGreaterEqual(len(pkt["not_proven"]), 4)

    def test_03_triage_audit_findings_surfaces_intel_cpu_audit(self) -> None:
        audit_data = {
            "kind": "intel_cpu_audit",
            "spills": [{"kernel": "k_sp", "stack_spill_ops": 3, "stack_frame_bytes": 1024}],
            "scalar_fallback_warnings": [{"kernel": "k_sc", "scalar_fp_ratio_pct": 80.0, "max_vec_bits": 128}],
            "gather_warnings": [{"kernel": "k_ga", "gather_scatter_ops": 4}],
        }
        collected: list[tuple[str, str, str]] = []

        def _add(cat: str, sev: str, _loss: float, title: str, _ev: dict) -> None:
            collected.append((cat, sev, title))

        _collect_audit_findings(audit_data, lambda s: (s, 0.0, 0.0), _add, group_similar=False)
        cats = {c[0] for c in collected}
        self.assertIn("AUDIT_INTEL_CPU_STACK_SPILL", cats)
        self.assertIn("AUDIT_INTEL_CPU_SCALAR_FALLBACK", cats)
        self.assertIn("AUDIT_INTEL_CPU_VPGATHER", cats)

    def test_04_kb_signal_pairs_contain_new_xe_and_intel_cpu_signals(self) -> None:
        sigs = (config_loader.load_kb_signal_pairs_cfg().get("signals") or {})
        for key in (
            "XE_FAIAL_BC_NONZERO",
            "XE_FAIAL_UA_UNCOALESCED",
            "XE_GTPIN_LOW_SIMD_EFFICIENCY",
            "AUDIT_INTEL_CPU_STACK_SPILL",
            "AUDIT_INTEL_CPU_SCALAR_FALLBACK",
            "AUDIT_INTEL_CPU_VPGATHER",
        ):
            self.assertIn(key, sigs, f"Missing KB signal pair for {key}")


if __name__ == "__main__":
    unittest.main()
