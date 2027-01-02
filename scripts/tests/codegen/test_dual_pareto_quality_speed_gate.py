"""Unit tests for the 13-point Dual Quality x Speed Pareto contract (`R9_4b`)."""
from __future__ import annotations

import copy
import math
import pathlib
import sys
import tomllib
import unittest
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from gpu_diag_lib.codegen_perf_gate import (  # noqa: E402
    evaluate_dual_pareto_gate,
    load_dual_pareto_contract,
)

PROFILES_TOML = REPO_ROOT / "config" / "profiles_and_perf.toml"
CODECS_TOML = REPO_ROOT / "config" / "codecs.toml"
PERF_GATE_PY = SCRIPTS_DIR / "gpu_diag_lib" / "codegen_perf_gate.py"

EXPECTED_RATE_POINTS = [
    "0.5", "1.0", "1.5", "2.0", "2.5", "3.0",
    "4.0", "4.25", "4.5", "6.125", "7.125", "8.125", "10.6",
]


def _make_passing_measurements(contract: dict[str, Any]) -> dict[str, Any]:
    """Build a realistic PASS packet using real R9.2b int6/7_peel & calibrated sm_89 numbers."""
    points: dict[str, dict[str, Any]] = {}
    for bpw in contract["rate_points_order"]:
        p = contract["points"][bpw]
        sp = p["speed"]
        mx = p["matrix"]
        lg = p["logit"]
        speed: dict[str, float] = {
            "prefill_tops": float(sp["prefill_tops_min"]) + 8.0,
            "decode_us": max(1.0, float(sp["decode_us_max"]) - 4.0),
            "decode_gbs": float(sp["decode_gbs_min"]) + 12.0,
        }
        if "prefill_per_row_tops_min" in sp:
            speed["prefill_per_row_tops"] = float(sp["prefill_per_row_tops_min"]) + 4.0
        if "prefill_g128_tops_min" in sp:
            speed["prefill_g128_tops"] = float(sp["prefill_g128_tops_min"]) + 4.0
        if "prefill_w4a4_tops_min" in sp:
            speed["prefill_w4a4_tops"] = float(sp["prefill_w4a4_tops_min"]) + 18.0

        points[bpw] = {
            "speed": speed,
            "matrix": {
                "tail_p999_ratio": round(float(mx["tail_p999_ratio_max"]) * 0.92, 5),
                "frac_broken_gt1": round(float(mx["frac_broken_gt1_max"]) * 0.5, 5),
                "cos_sim": 0.9985,
                "cos_noise_floor": 0.9920,
                "val_e2e_n_lt_k": 0.042,
                "rtn_val_e2e_n_lt_k": 0.055,
                "val_e2e_n_ge_k": 0.031,
                "rtn_val_e2e_n_ge_k": 0.044,
            },
            "logit": {
                "ear": min(0.9999, float(lg["ear_min"]) + 0.004),
                "cvar10_tv": round(float(lg["cvar10_tv_max"]) * 0.75, 5),
                "answer_nats": round(float(lg["answer_nats_max"]) * 0.70, 5),
                "margin_ge1_flips": max(0, int(lg["margin_ge1_flips_max"])),
                "ldd_bf16_lm_head": round(float(lg["ldd_bf16_lm_head_max"]) * 0.75, 5),
                "divergence_300_at_32": round(float(lg["divergence_300_at_32_max"]) * 0.5, 5),
                "thinking_token_inflation_pct": 8.5,
            },
        }

    # Plug in verified live RTX 4060 Ti R9.2b int6/int7 peel measurements.
    points["6.125"]["speed"].update({
        "prefill_tops": 94.43,
        "prefill_per_row_tops": 119.77,
        "prefill_g128_tops": 94.43,
        "decode_us": 48.86,
        "decode_gbs": 263.06,
    })
    points["7.125"]["speed"].update({
        "prefill_tops": 82.83,
        "prefill_per_row_tops": 102.93,
        "prefill_g128_tops": 82.83,
        "decode_us": 56.67,
        "decode_gbs": 263.81,
    })
    return {"points": points}


class TestDualParetoQualitySpeedGate(unittest.TestCase):
    def setUp(self) -> None:
        self.contract = load_dual_pareto_contract()

    def test_contract_schema_13_points_and_no_hardcoded_python_thresholds(self) -> None:
        self.assertEqual(self.contract["rate_points_order"], EXPECTED_RATE_POINTS)
        self.assertEqual(len(self.contract["points"]), 13)
        self.assertEqual(self.contract["reference_arch"], "sm_89")
        self.assertEqual(int(self.contract["reference_clock_mhz"]), 2535)
        self.assertEqual(float(self.contract["global_floors"]["thinking_token_inflation_pct_max"]), 15.0)
        self.assertTrue(self.contract["global_floors"]["cos_must_exceed_noise_floor"])
        self.assertTrue(self.contract["global_floors"]["val_e2e_holdout_must_not_regress_rtn"])

        # All referenced codec names must exist in config/codecs.toml.
        wc = tomllib.loads(CODECS_TOML.read_text(encoding="utf-8"))["weight_codecs"]
        for bpw, pt in self.contract["points"].items():
            for cname in pt["codecs"]:
                self.assertIn(cname, wc, f"{bpw} bpw references unknown codec `{cname}`")

        # Verify exact calibrated sm_89 floors in profiles_and_perf.toml.
        pts = self.contract["points"]
        for low_bpw in ("0.5", "1.0", "1.5", "2.0", "2.5", "3.0"):
            self.assertEqual(float(pts[low_bpw]["speed"]["prefill_tops_min"]), 90.0)
            self.assertEqual(float(pts[low_bpw]["logit"]["ear_min"]), 0.95)
        for hi_bpw in ("4.0", "4.25", "4.5", "6.125", "7.125", "8.125", "10.6"):
            self.assertEqual(float(pts[hi_bpw]["logit"]["ear_min"]), 0.99)
        self.assertEqual(float(pts["2.0"]["speed"]["decode_us_max"]), 25.0)
        self.assertEqual(float(pts["4.0"]["speed"]["prefill_tops_min"]), 90.0)
        self.assertEqual(float(pts["4.0"]["speed"]["prefill_w4a4_tops_min"]), 190.0)
        self.assertEqual(float(pts["4.0"]["speed"]["decode_us_max"]), 35.0)
        self.assertEqual(float(pts["6.125"]["speed"]["prefill_per_row_tops_min"]), 115.0)
        self.assertEqual(float(pts["6.125"]["speed"]["prefill_g128_tops_min"]), 85.0)
        self.assertEqual(float(pts["6.125"]["speed"]["decode_us_max"]), 58.0)
        self.assertEqual(float(pts["6.125"]["speed"]["decode_gbs_min"]), 240.0)
        self.assertEqual(float(pts["7.125"]["speed"]["prefill_per_row_tops_min"]), 100.0)
        self.assertEqual(float(pts["7.125"]["speed"]["prefill_g128_tops_min"]), 75.0)
        self.assertEqual(float(pts["7.125"]["speed"]["decode_us_max"]), 58.0)
        self.assertEqual(float(pts["7.125"]["speed"]["decode_gbs_min"]), 240.0)
        self.assertEqual(float(pts["8.125"]["speed"]["prefill_tops_min"]), 135.0)

        # Ensure codegen_perf_gate.py stays <= 1500 LOC and holds no hardcoded dual-pareto numbers.
        py_src = PERF_GATE_PY.read_text(encoding="utf-8")
        self.assertLessEqual(len(py_src.splitlines()), 1500)
        fn_src = py_src.split("def load_dual_pareto_contract", 1)[1]
        for forbidden_lit in ("115.0", "135.0", "190.0", "240.0", "0.99", "0.95", "15.0", "6.125", "7.125", "10.6"):
            self.assertNotIn(forbidden_lit, fn_src, f"Hardcoded threshold `{forbidden_lit}` found in Python")

        # Verify raw TOML matches loaded contract.
        raw_cfg = tomllib.loads(PROFILES_TOML.read_text(encoding="utf-8"))
        self.assertEqual(raw_cfg["dual_pareto_contract"]["rate_points_order"], EXPECTED_RATE_POINTS)

    def test_full_13_point_pass_packet(self) -> None:
        meas = _make_passing_measurements(self.contract)
        res = evaluate_dual_pareto_gate(meas)
        self.assertTrue(res["passed"], f"Expected PASS, got: {res['errors']}")
        self.assertEqual(res["points_checked"], 13)
        self.assertEqual(res["points_expected"], 13)
        self.assertEqual(res["error_count"], 0)
        self.assertEqual(res["error_codes"], [])

    def test_speed_floor_mutants_fail_closed(self) -> None:
        pts = self.contract["points"]
        cases = [
            ("2.0", "prefill_tops", float(pts["2.0"]["speed"]["prefill_tops_min"]) - 0.1, "DUAL_PARETO_SPEED_PREFILL_TOPS"),
            ("2.0", "decode_us", float(pts["2.0"]["speed"]["decode_us_max"]) + 0.1, "DUAL_PARETO_SPEED_DECODE_US"),
            ("4.0", "prefill_w4a4_tops", float(pts["4.0"]["speed"]["prefill_w4a4_tops_min"]) - 0.1, "DUAL_PARETO_SPEED_W4A4_TOPS"),
            ("4.0", "decode_us", float(pts["4.0"]["speed"]["decode_us_max"]) + 0.1, "DUAL_PARETO_SPEED_DECODE_US"),
            ("6.125", "prefill_per_row_tops", float(pts["6.125"]["speed"]["prefill_per_row_tops_min"]) - 0.1, "DUAL_PARETO_SPEED_PER_ROW_TOPS"),
            ("6.125", "prefill_g128_tops", float(pts["6.125"]["speed"]["prefill_g128_tops_min"]) - 0.1, "DUAL_PARETO_SPEED_G128_TOPS"),
            ("6.125", "decode_us", float(pts["6.125"]["speed"]["decode_us_max"]) + 0.1, "DUAL_PARETO_SPEED_DECODE_US"),
            ("6.125", "decode_gbs", float(pts["6.125"]["speed"]["decode_gbs_min"]) - 0.1, "DUAL_PARETO_SPEED_DECODE_GBS"),
            ("7.125", "prefill_per_row_tops", float(pts["7.125"]["speed"]["prefill_per_row_tops_min"]) - 0.1, "DUAL_PARETO_SPEED_PER_ROW_TOPS"),
            ("7.125", "prefill_g128_tops", float(pts["7.125"]["speed"]["prefill_g128_tops_min"]) - 0.1, "DUAL_PARETO_SPEED_G128_TOPS"),
            ("8.125", "prefill_tops", float(pts["8.125"]["speed"]["prefill_tops_min"]) - 0.1, "DUAL_PARETO_SPEED_PREFILL_TOPS"),
        ]
        base = _make_passing_measurements(self.contract)
        for bpw, key, bad_val, expected_code in cases:
            meas = copy.deepcopy(base)
            meas["points"][bpw]["speed"][key] = bad_val
            res = evaluate_dual_pareto_gate(meas, contract=self.contract)
            self.assertFalse(res["passed"], f"Expected fail for {bpw}.{key}={bad_val}")
            self.assertIn(expected_code, res["error_codes"], f"{bpw}.{key}: {res['errors']}")

    def test_matrix_quality_floor_mutants_fail_closed(self) -> None:
        base = _make_passing_measurements(self.contract)
        cases = [
            ("3.0", {"tail_p999_ratio": 1.16}, "DUAL_PARETO_MATRIX_TAIL_P999"),
            ("4.0", {"frac_broken_gt1": 0.011}, "DUAL_PARETO_MATRIX_FRAC_BROKEN"),
            ("2.5", {"cos_sim": 0.9920, "cos_noise_floor": 0.9920}, "DUAL_PARETO_MATRIX_COS_NOISE_FLOOR"),
            ("2.0", {"val_e2e_n_lt_k": 0.056, "rtn_val_e2e_n_lt_k": 0.055}, "DUAL_PARETO_MATRIX_VAL_E2E_N_LT_K"),
            ("6.125", {"val_e2e_n_ge_k": 0.045, "rtn_val_e2e_n_ge_k": 0.044}, "DUAL_PARETO_MATRIX_VAL_E2E_N_GE_K"),
        ]
        for bpw, patch, expected_code in cases:
            meas = copy.deepcopy(base)
            meas["points"][bpw]["matrix"].update(patch)
            res = evaluate_dual_pareto_gate(meas, contract=self.contract)
            self.assertFalse(res["passed"], f"Expected fail for {bpw} {patch}")
            self.assertIn(expected_code, res["error_codes"], f"{bpw}: {res['errors']}")

    def test_logit_quality_floor_mutants_fail_closed(self) -> None:
        base = _make_passing_measurements(self.contract)
        cases = [
            ("4.0", {"ear": 0.989}, "DUAL_PARETO_LOGIT_EAR"),
            ("2.0", {"ear": 0.949}, "DUAL_PARETO_LOGIT_EAR"),
            ("3.0", {"cvar10_tv": 0.061}, "DUAL_PARETO_LOGIT_CVAR10_TV"),
            ("4.5", {"answer_nats": 0.036}, "DUAL_PARETO_LOGIT_ANSWER_NATS"),
            ("6.125", {"margin_ge1_flips": 1}, "DUAL_PARETO_LOGIT_MARGIN_FLIPS"),
            ("8.125", {"ldd_bf16_lm_head": 0.011}, "DUAL_PARETO_LOGIT_LDD"),
            ("10.6", {"divergence_300_at_32": 0.001}, "DUAL_PARETO_LOGIT_DIVERGENCE_300"),
            ("4.25", {"thinking_token_inflation_pct": 15.1}, "DUAL_PARETO_LOGIT_THINKING_INFLATION"),
        ]
        for bpw, patch, expected_code in cases:
            meas = copy.deepcopy(base)
            meas["points"][bpw]["logit"].update(patch)
            res = evaluate_dual_pareto_gate(meas, contract=self.contract)
            self.assertFalse(res["passed"], f"Expected fail for {bpw} {patch}")
            self.assertIn(expected_code, res["error_codes"], f"{bpw}: {res['errors']}")

    def test_missing_point_unknown_point_missing_metric_and_nonfinite_fail_closed(self) -> None:
        base = _make_passing_measurements(self.contract)

        m_miss_pt = copy.deepcopy(base)
        del m_miss_pt["points"]["10.6"]
        r1 = evaluate_dual_pareto_gate(m_miss_pt, contract=self.contract)
        self.assertFalse(r1["passed"])
        self.assertIn("DUAL_PARETO_POINT_MISSING", r1["error_codes"])

        m_extra = copy.deepcopy(base)
        m_extra["points"]["99.0"] = copy.deepcopy(base["points"]["10.6"])
        r2 = evaluate_dual_pareto_gate(m_extra, contract=self.contract)
        self.assertFalse(r2["passed"])
        self.assertIn("DUAL_PARETO_POINT_UNKNOWN", r2["error_codes"])

        m_miss_key = copy.deepcopy(base)
        del m_miss_key["points"]["6.125"]["speed"]["prefill_per_row_tops"]
        r3 = evaluate_dual_pareto_gate(m_miss_key, contract=self.contract)
        self.assertFalse(r3["passed"])
        self.assertIn("DUAL_PARETO_METRIC_MISSING", r3["error_codes"])

        for bad in (math.nan, math.inf, -math.inf, True, "bad"):
            m_bad = copy.deepcopy(base)
            m_bad["points"]["1.5"]["matrix"]["cos_sim"] = bad
            rb = evaluate_dual_pareto_gate(m_bad, contract=self.contract)
            self.assertFalse(rb["passed"], f"Expected non-finite fail for {bad!r}")
            self.assertIn("DUAL_PARETO_METRIC_NONFINITE", rb["error_codes"])

        m_bad_root = {"not_points": {}}
        r4 = evaluate_dual_pareto_gate(m_bad_root, contract=self.contract)
        self.assertFalse(r4["passed"])
        self.assertIn("DUAL_PARETO_SCHEMA_INVALID", r4["error_codes"])

        # Contract tampering (dropping a point from rate_points_order) fails closed.
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            tdp = pathlib.Path(td)
            src = PROFILES_TOML.read_text(encoding="utf-8").replace('"10.6",\n', "", 1)
            (tdp / "profiles_and_perf.toml").write_text(src, encoding="utf-8")
            with self.assertRaises(ValueError):
                load_dual_pareto_contract(tdp)

    def test_mem_clock_downclock_scaling_bounded_and_fail_closed(self) -> None:
        base = _make_passing_measurements(self.contract)
        base["points"]["8.125"]["speed"]["decode_us"] = 63.8
        base["points"]["10.6"]["speed"]["decode_us"] = 84.5

        # Without P2 meta (or at P0 9001/9001), strict 62.0 / 82.0 ceilings fail closed.
        r_strict = evaluate_dual_pareto_gate(base, contract=self.contract)
        self.assertFalse(r_strict["passed"])
        self.assertEqual(r_strict["decode_us_scale"], 1.0)
        self.assertIn("DUAL_PARETO_SPEED_DECODE_US", r_strict["error_codes"])

        m_p0 = {**copy.deepcopy(base), "meta": {"mem_clock_mhz": 9001.0, "mem_clock_p0_mhz": 9001.0}}
        r_p0 = evaluate_dual_pareto_gate(m_p0, contract=self.contract)
        self.assertFalse(r_p0["passed"])
        self.assertEqual(r_p0["decode_us_scale"], 1.0)

        # Under measured GeForce Force-P2 (8751 vs 9001 MHz -> ~1.049x), 63.8 / 84.5 pass, while 67.0 still fails.
        m_p2 = {**copy.deepcopy(base), "meta": {"mem_clock_mhz": 8751.0, "mem_clock_p0_mhz": 9001.0}}
        r_p2 = evaluate_dual_pareto_gate(m_p2, contract=self.contract)
        self.assertTrue(r_p2["passed"], f"Expected P2 PASS, got: {r_p2['errors']}")
        self.assertGreater(r_p2["decode_us_scale"], 1.04)
        self.assertLessEqual(r_p2["decode_us_scale"], 1.06)

        m_p2_bad = copy.deepcopy(m_p2)
        m_p2_bad["points"]["8.125"]["speed"]["decode_us"] = 67.0
        self.assertFalse(evaluate_dual_pareto_gate(m_p2_bad, contract=self.contract)["passed"])

        # Spoofed low mem_clock_mhz is fail-closed clamped to <= 1.06x.
        m_spoof = {**copy.deepcopy(base), "meta": {"mem_clock_mhz": 100.0, "mem_clock_p0_mhz": 9001.0}}
        m_spoof["points"]["8.125"]["speed"]["decode_us"] = 70.0
        r_spoof = evaluate_dual_pareto_gate(m_spoof, contract=self.contract)
        self.assertFalse(r_spoof["passed"])
        self.assertEqual(r_spoof["decode_us_scale"], 1.06)


if __name__ == "__main__":
    unittest.main()
