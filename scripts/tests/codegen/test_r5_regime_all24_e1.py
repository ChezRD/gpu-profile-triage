"""Round 5 E1.1 tests: all-24 weight_quant regime diversity, live sm_89 new tiles, and r3_hopper wgmma variants."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SKILL_DIR = Path(__file__).resolve().parents[3]
SCRIPTS_DIR = SKILL_DIR / "scripts"
GPU_DIAG = SCRIPTS_DIR / "gpu_diag.py"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from gpu_diag_lib.codegen_bundle import MODEL_TRAIT_SCHEMA  # noqa: E402
from gpu_diag_lib.codegen_bundle_gate import verify_bundle  # noqa: E402
from gpu_diag_lib.codegen_multirung import emit_multirung_bundle  # noqa: E402
from gpu_diag_lib.codegen_policy import synthesize_policies  # noqa: E402
from gpu_diag_lib.codegen_policy_parts.constants import _MAX_STATIC_SMEM_BYTES  # noqa: E402
from gpu_diag_lib.codegen_regime_basis import classify_candidate_regime, select_regime_candidates  # noqa: E402
from gpu_diag_lib.ptxas_tool import run_ptxas_matrix  # noqa: E402

MODERN_RUNGS = ("r2_ampere_dc", "r2_ampere", "r2b_ada", "r3_hopper", "r4_bw_dc", "r5_bw_rtx")
GGUF_STAGED_QUANTS = (
    "q2_k",
    "q3_k",
    "q4_k",
    "q5_k",
    "q6_k",
    "iq4_nl",
    "iq4_xs",
    "ptq1_0",
    "q1_0_g128",
    "tq1_0",
    "tq2_0",
)
SWAPAB_NEW_QUANTS = ("dict2d", "exl3_bytesum_4b", "fq4")


class R5RegimeAll24E1Tests(unittest.TestCase):
    def test_01_all_24_weight_quant_traits_pass_multirung_regime_verify(self) -> None:
        # M1 & M2: every weight_quant in MODEL_TRAIT_SCHEMA must pass verify_bundle under rungs='all', variants='regime'.
        all_quants = sorted(MODEL_TRAIT_SCHEMA["weight_quant"])
        self.assertGreaterEqual(len(all_quants), 49, f"Expected >= 49 weight_quant traits, got {len(all_quants)}: {all_quants}")

        failures: dict[str, list[str]] = {}
        with tempfile.TemporaryDirectory(prefix="cg_r5_e1_all24_") as td:
            root = Path(td)
            for q in all_quants:
                od = root / q
                m = emit_multirung_bundle(
                    out_dir=od,
                    rungs="all",
                    profile="llm_dense",
                    fusion_level="L1",
                    model_traits=f"weight_quant={q}",
                    variants="regime",
                    verify=False,
                    deep_verify=False,
                )
                vr = verify_bundle(od, strict=False, profile="llm_dense")
                if not vr["passed"]:
                    failures[q] = [str(x) for x in vr["failures"]]
                    continue

                if q in GGUF_STAGED_QUANTS or q in SWAPAB_NEW_QUANTS:
                    for rung in MODERN_RUNGS:
                        rt = m["rungs"][rung]["role_tables"]
                        roles = ("proj", "proj_splitk") if q in SWAPAB_NEW_QUANTS else ("proj",)
                        for role in roles:
                            if role not in rt:
                                continue
                            vars_list = rt[role]["variants"]
                            self.assertGreaterEqual(
                                len(vars_list),
                                2,
                                f"{q} {rung}/{role} collapsed to {len(vars_list)} variant(s): {vars_list}",
                            )
                            tiles = {
                                (int(v["tile"]["bm"]), int(v["tile"]["bn"]), int(v["tile"].get("split_k") or 1))
                                for v in vars_list
                            }
                            regimes = {str(v.get("regime") or "") for v in vars_list}
                            self.assertGreaterEqual(
                                len(tiles),
                                2,
                                f"{q} {rung}/{role} lacks distinct (bm, bn, split_k): {tiles}",
                            )
                            if role == "proj":
                                self.assertGreaterEqual(
                                    len(regimes),
                                    2,
                                    f"{q} {rung}/{role} lacks distinct regimes: {regimes}",
                                )

        self.assertEqual(
            failures,
            {},
            "Failed weight_quant traits:\n"
            + "\n".join(f"  {q} ({len(fs)}): {fs[0]}" for q, fs in sorted(failures.items())),
        )

    def test_02_gguf_and_swapab_regime_basis_respects_smem_cap_and_verifies_live_sm89(self) -> None:
        # M1, M2, M4: verify SMEM cap on all 11 GGUF + 3 SwapAB quants, and live sm_89 ptxas/faial/hygiene
        # on EVERY regime-selected variant (including the newly added 2nd tiles) for q4_k, q3_k, dict2d, exl3_bytesum_4b, fq4.
        for q in (*GGUF_STAGED_QUANTS, *SWAPAB_NEW_QUANTS):
            pl = synthesize_policies(
                op="imma",
                quant=q,
                io_dtype="i8_ue8m7",
                sm="sm_89",
                include_regime_basis=True,
            )
            rv = select_regime_candidates(pl["candidates"], variants_mode="regime", max_variants=6)
            self.assertGreaterEqual(len(rv), 2, f"{q} i8_ue8m7 sm_89 regime collapsed: {rv}")
            tiles = {(int(c["bm"]), int(c["bn"])) for _l, c in rv}
            regimes = {classify_candidate_regime(c) for _l, c in rv}
            self.assertGreaterEqual(len(tiles), 2, f"{q} lacks distinct (bm, bn): {tiles}")
            self.assertGreaterEqual(len(regimes), 2, f"{q} lacks distinct regimes: {regimes}")
            for _lbl, c in rv:
                self.assertLessEqual(
                    int(c["static_smem_bytes"]),
                    _MAX_STATIC_SMEM_BYTES,
                    f"{q} candidate {c['name']} exceeds _MAX_STATIC_SMEM_BYTES: {c['static_smem_bytes']}",
                )

        live_quants = ("q4_k", "q3_k", "dict2d", "exl3_bytesum_4b", "fq4")
        with tempfile.TemporaryDirectory(prefix="cg_r5_e1_sm89_") as td:
            root = Path(td)
            for q in live_quants:
                od = root / q
                m = emit_multirung_bundle(
                    out_dir=od,
                    rungs="r2b_ada",
                    profile="llm_dense",
                    fusion_level="L1",
                    model_traits=f"weight_quant={q}",
                    variants="regime",
                    verify=True,
                    deep_verify=False,
                )
                proj_rt = m["rungs"]["r2b_ada"]["role_tables"]["proj"]
                vars_list = proj_rt["variants"]
                self.assertGreaterEqual(len(vars_list), 2, f"{q} r2b_ada/proj collapsed after live verify: {vars_list}")
                tiles = {(int(v["tile"]["bm"]), int(v["tile"]["bn"])) for v in vars_list}
                self.assertGreaterEqual(len(tiles), 2, f"{q} r2b_ada/proj lost tile diversity after live verify: {tiles}")

                # Run ptxas once per emitted proj.cu and check every variant row (0 B stack, 0 spills, regs <= cap).
                proj_cu = od / vars_list[0]["path"]
                self.assertTrue(proj_cu.is_file(), f"Missing .cu source for {q}: {proj_cu}")
                ptx = run_ptxas_matrix(
                    proj_cu,
                    archs=["sm_89"],
                    block_threads=int(vars_list[0]["launch"]["threads_per_cta"]),
                )
                self.assertTrue(ptx["passed"], f"ptxas sm_89 failed for {q}: {ptx}")
                rows_by_sym = {str(r.get("kernel") or ""): r for r in ptx["rows"]}

                hyg_p = root / f"hyg_{q}.json"
                hyg = subprocess.run(
                    [sys.executable, str(GPU_DIAG), "hygiene", str(proj_cu), "--out", str(hyg_p)],
                    capture_output=True, text=True, check=False, timeout=60,
                )
                self.assertIn(hyg.returncode, (0, 1), f"hygiene crashed for {q}:\n{hyg.stdout}\n{hyg.stderr}")
                hyg_sum = json.loads(hyg_p.read_text(encoding="utf-8"))["summary"]
                for key in (
                    "dead_helper_count",
                    "arch_ifdef_hits",
                    "static_bans",
                    "sync_hazards",
                    "smem_bank_conflict_risks",
                    "non_ascii",
                ):
                    self.assertEqual(hyg_sum[key], 0, f"{q} hygiene {key}={hyg_sum[key]}: {hyg_sum}")

                for v in vars_list:
                    sym = str(v["symbol"])
                    self.assertIn(sym, rows_by_sym, f"Missing ptxas row for {q}/{sym}: {sorted(rows_by_sym)}")
                    row = rows_by_sym[sym]
                    self.assertEqual(int(row.get("stack_bytes") or 0), 0, f"{q}/{sym} stack_bytes={row}")
                    self.assertEqual(int(row.get("spill_stores") or 0), 0, f"{q}/{sym} spill_stores={row}")
                    self.assertEqual(int(row.get("spill_loads") or 0), 0, f"{q}/{sym} spill_loads={row}")
                    cap_regs = int(v["launch"].get("max_regs") or 0)
                    if cap_regs > 0:
                        self.assertLessEqual(int(row.get("regs") or 0), cap_regs, f"{q}/{sym} regs={row}")

                    fai_cmd = [sys.executable, str(GPU_DIAG), "faial", str(proj_cu), "--mode", "all", "--kernel", sym]
                    if q in ("q4_k", "q3_k"):
                        fai_cmd.extend(["-p", "k_dim=128"])
                    fai = subprocess.run(fai_cmd, capture_output=True, text=True, check=False, timeout=90)
                    self.assertEqual(fai.returncode, 0, f"faial failed for {q}/{sym}:\n{fai.stdout}\n{fai.stderr}")

    def test_03_r3_hopper_wgmma_multi_variant_and_sm90a_ptxas(self) -> None:
        # M3 & M4: both r3_hopper/proj_s8 (wgmma_s8_tma) and r3_hopper/rung_isa_wgmma_fp8_ws (wgmma_fp8_ws)
        # must survive select_regime_candidates with >= 2 distinct (threads, max_regs, min_ctas) configs
        # and compile cleanly on sm_90a with 0 B stack and 0 spills.
        for q in ("wgmma_s8_tma", "wgmma_fp8_ws"):
            pl = synthesize_policies(op="rung_isa", quant=q, rung="r3_hopper", include_regime_basis=True)
            rv = select_regime_candidates(pl["candidates"], variants_mode="regime", max_variants=6)
            self.assertGreaterEqual(len(rv), 2, f"r3_hopper/{q} collapsed: {rv}")
            sigs = {(int(c["threads"]), int(c["max_regs"]), int(c["min_ctas"])) for _l, c in rv}
            self.assertGreaterEqual(len(sigs), 2, f"r3_hopper/{q} duplicate launch sigs: {sigs}")

        with tempfile.TemporaryDirectory(prefix="cg_r5_e1_sm90_") as td:
            od = Path(td) / "r3"
            m = emit_multirung_bundle(
                out_dir=od,
                rungs="r3_hopper",
                profile="llm_dense",
                fusion_level="L1",
                variants="regime",
                verify=False,
                deep_verify=False,
            )
            rt = m["rungs"]["r3_hopper"]["role_tables"]
            for role in ("proj_s8", "rung_isa_wgmma_fp8_ws"):
                self.assertIn(role, rt, f"Missing {role} in r3_hopper role_tables: {sorted(rt)}")
                vars_list = rt[role]["variants"]
                self.assertGreaterEqual(len(vars_list), 2, f"r3_hopper/{role} collapsed: {vars_list}")
                sigs = {
                    (
                        int(v["launch"]["threads_per_cta"]),
                        int(v["launch"].get("max_regs") or 0),
                        int(v["launch"]["min_blocks_per_sm"]),
                    )
                    for v in vars_list
                }
                self.assertGreaterEqual(len(sigs), 2, f"r3_hopper/{role} duplicate launch sigs: {sigs}")

                cu_path = od / vars_list[0]["path"]
                self.assertTrue(cu_path.is_file(), f"Missing .cu source for r3_hopper/{role}: {cu_path}")
                ptx = run_ptxas_matrix(
                    cu_path,
                    archs=["sm_90a"],
                    block_threads=int(vars_list[0]["launch"]["threads_per_cta"]),
                )
                self.assertTrue(ptx["passed"], f"ptxas sm_90a failed for r3_hopper/{role}: {ptx}")
                rows_by_sym = {str(r.get("kernel") or ""): r for r in ptx["rows"]}
                for v in vars_list:
                    sym = str(v["symbol"])
                    self.assertIn(sym, rows_by_sym, f"Missing ptxas row for r3_hopper/{role}/{sym}: {sorted(rows_by_sym)}")
                    row = rows_by_sym[sym]
                    self.assertEqual(int(row.get("stack_bytes") or 0), 0, f"{role}/{sym} stack_bytes={row}")
                    self.assertEqual(int(row.get("spill_stores") or 0), 0, f"{role}/{sym} spill_stores={row}")
                    self.assertEqual(int(row.get("spill_loads") or 0), 0, f"{role}/{sym} spill_loads={row}")
                    cap_regs = int(v["launch"].get("max_regs") or 0)
                    if cap_regs > 0:
                        self.assertLessEqual(int(row.get("regs") or 0), cap_regs, f"{role}/{sym} regs={row}")

            vr = verify_bundle(od, strict=False, profile="llm_dense")
            self.assertTrue(vr["passed"], vr["failures"])


if __name__ == "__main__":
    unittest.main()
