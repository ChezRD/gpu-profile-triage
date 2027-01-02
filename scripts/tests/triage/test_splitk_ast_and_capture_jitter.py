"""Unit tests for scrub-aware `nsys-capture` CV isolation and AST-backed `splitk_ast` defect detection."""
from __future__ import annotations

import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from gpu_diag_lib import capture as cap_mod
from gpu_diag_lib.hygiene_tool import run_hygiene

from ..fixtures import load_fixture


def _fake_nsys_run(argv, timeout=300):
    out_idx = argv.index("-o") + 1
    Path(f"{argv[out_idx]}.nsys-rep").write_bytes(b"fake")
    return subprocess.CompletedProcess(argv, 0, "", "")


class CaptureScrubJitterTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.td = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_01_scrub_jitter_isolated_when_target_compute_is_rock_solid(self) -> None:
        # Exact fq5 scenario: target kernel is 0.9172 / 0.9175 / 0.9173 ms (0.03% CV),
        # while k_cb_l2_scrub jitters 0.70 -> 0.52 -> 0.52 ms, making raw window jump 1.64 -> 1.45 -> 1.45 ms.
        runs_data = iter([
            (1.640, 0.9172, 0.700),
            (1.450, 0.9175, 0.520),
            (1.452, 0.9173, 0.522),
        ])

        def _fake_analyze(_p, **_kw):
            w, comp, scrub = next(runs_data)
            return {
                "kind": "nsys",
                "summary": {"window_ms": w, "gpu_busy_ms": comp + scrub, "gpu_idle_ms": 0.0, "gpu_idle_pct": 0.0},
                "kernels": [
                    {"short_name": "k_r2b_imma_fq5", "total_ms": comp, "pct_kernel_time": 63.0},
                    {"short_name": "k_cb_l2_scrub", "total_ms": scrub, "pct_kernel_time": 37.0},
                ],
                "warnings": [],
            }

        with mock.patch.object(cap_mod, "find_nvidia_bin", return_value="nsys"), \
             mock.patch.object(cap_mod, "run_cmd", side_effect=_fake_nsys_run):
            res = cap_mod.capture_nsys(
                self.td / "fq5_scrub",
                ["echo", "fq5"],
                analyze_nsys_fn=_fake_analyze,
                best_of=3,
                max_cv_pct=3.0,
                use_gpu_lock=False,
            )
        cap = res["capture"]
        self.assertTrue(cap["cv_gate_passed"], f"Expected scrub jitter isolated, got: {cap}")
        self.assertEqual(cap["cv_score_basis"], "compute_excl_scrub")
        self.assertTrue(cap["scrub_jitter_isolated"])
        self.assertEqual(cap["scrub_kernels"], ["k_cb_l2_scrub"])
        self.assertLess(cap["robust_cv_pct"], 0.1)
        self.assertTrue(any("SCRUB_JITTER_ISOLATED" in w for w in res["warnings"]))
        self.assertFalse(any("CV_GATE_FAILED" in w for w in res["warnings"]))

    def test_02_real_compute_jitter_still_fails_closed_even_with_scrub_present(self) -> None:
        runs_data = iter([
            (1.52, 1.00, 0.52),
            (1.53, 1.01, 0.52),
            (1.88, 1.36, 0.52),
            (1.89, 1.37, 0.52),
        ])

        def _fake_analyze(_p, **_kw):
            w, comp, scrub = next(runs_data)
            return {
                "kind": "nsys",
                "summary": {"window_ms": w, "gpu_busy_ms": comp + scrub, "gpu_idle_ms": 0.0, "gpu_idle_pct": 0.0},
                "kernels": [
                    {"short_name": "k_r2b_imma_q3_k", "total_ms": comp, "pct_kernel_time": 66.0},
                    {"short_name": "k_cb_l2_scrub", "total_ms": scrub, "pct_kernel_time": 34.0},
                ],
                "warnings": [],
            }

        with mock.patch.object(cap_mod, "find_nvidia_bin", return_value="nsys"), \
             mock.patch.object(cap_mod, "run_cmd", side_effect=_fake_nsys_run):
            res = cap_mod.capture_nsys(
                self.td / "q3k_bimodal",
                ["echo", "q3k"],
                analyze_nsys_fn=_fake_analyze,
                best_of=4,
                max_cv_pct=3.0,
                use_gpu_lock=False,
            )
        self.assertFalse(res["capture"]["cv_gate_passed"])
        self.assertFalse(res["capture"]["scrub_jitter_isolated"])
        self.assertTrue(any("CV_GATE_FAILED" in w for w in res["warnings"]))

    def test_03_explicit_score_kernel_and_from_nsys_skips_scrub(self) -> None:
        runs_data = iter([
            (2.10, 0.917, 1.18),
            (1.45, 0.918, 0.52),
            (1.60, 0.917, 0.68),
        ])

        def _fake_analyze(_p, **_kw):
            w, comp, scrub = next(runs_data)
            return {
                "kind": "nsys",
                "summary": {"window_ms": w, "gpu_busy_ms": comp + scrub, "gpu_idle_ms": 0.0, "gpu_idle_pct": 0.0},
                "kernels": [
                    {"short_name": "k_r2b_imma_fq5", "total_ms": comp, "pct_kernel_time": 44.0},
                    {"short_name": "k_l2_scrub", "total_ms": scrub, "pct_kernel_time": 56.0},
                ],
                "warnings": [],
            }

        with mock.patch.object(cap_mod, "find_nvidia_bin", return_value="nsys"), \
             mock.patch.object(cap_mod, "run_cmd", side_effect=_fake_nsys_run):
            res = cap_mod.capture_nsys(
                self.td / "explicit_score",
                ["echo", "fq5"],
                analyze_nsys_fn=_fake_analyze,
                best_of=3,
                max_cv_pct=3.0,
                score_kernel="k_r2b_imma_fq5",
                use_gpu_lock=False,
            )
        self.assertTrue(res["capture"]["cv_gate_passed"])
        self.assertEqual(res["capture"]["cv_score_basis"], "score_kernel")
        # _select_kernels_from_nsys must skip k_l2_scrub when selecting NCU targets
        picked = cap_mod._select_kernels_from_nsys(res, top_n=4, min_cov_pct=75.0)
        self.assertEqual(picked, ["k_r2b_imma_fq5"])


class SplitKAstScannerTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.td = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _run_hyg(self, name: str, code: str) -> dict:
        p = self.td / name
        p.write_text(code, encoding="utf-8")
        return run_hygiene([p], check_duplicates=False, check_dead_helpers=False, check_naming=False)

    def test_04_detects_empty_split_uninit_return_and_accepts_balanced_split(self) -> None:
        bad = load_fixture("triage/test_splitk_ast_and_capture_jitter/test_04_detects_empty_split_uninit_return_and_ac.cu")
        res_bad = self._run_hyg("bad_empty.cu", bad)
        rules_bad = {v["rule"] for v in res_bad["violations"]}
        self.assertIn("SPLITK_EMPTY_SPLIT_UNINIT_RETURN", rules_bad)
        self.assertFalse(res_bad["passed"])

        good = load_fixture("triage/test_splitk_ast_and_capture_jitter/test_04_detects_empty_split_uninit_return_and_ac_02.cu")
        res_good = self._run_hyg("good_balanced.cu", good)
        rules_good = {v["rule"] for v in res_good["violations"]}
        self.assertNotIn("SPLITK_EMPTY_SPLIT_UNINIT_RETURN", rules_good)

    def test_05_detects_atomic_unaligned_and_unguarded_bias_in_splitk(self) -> None:
        bad = load_fixture("triage/test_splitk_ast_and_capture_jitter/test_05_detects_atomic_unaligned_and_unguarded_b.cu")
        res = self._run_hyg("bad_all.cu", bad)
        rules = {v["rule"] for v in res["violations"]}
        self.assertIn("SPLITK_ATOMIC_REDUCTION", rules)
        self.assertIn("SPLITK_UNBOUNDED_SLICES_NO_SCALE_ALIGN", rules)
        self.assertIn("SPLITK_UNCONDITIONAL_BIAS_OR_RESIDUAL", rules)
        self.assertFalse(res["passed"])

    def test_06_splitkv_metadata_guard_not_false_positived(self) -> None:
        splitkv = load_fixture("triage/test_splitk_ast_and_capture_jitter/test_06_splitkv_metadata_guard_not_false_positiv.cu")
        res = self._run_hyg("good_splitkv.cu", splitkv)
        rules = {v["rule"] for v in res["violations"]}
        self.assertNotIn("SPLITK_EMPTY_SPLIT_UNINIT_RETURN", rules)

    def test_07_detects_empty_split_via_intra_tu_ceil_helper_and_respects_apply_x_sum(self) -> None:
        code = load_fixture("triage/test_splitk_ast_and_capture_jitter/test_07_detects_empty_split_via_intra_tu_ceil_he.cu")
        res = self._run_hyg("helper_splitk.cu", code)
        rules = {v["rule"] for v in res["violations"]}
        self.assertIn("SPLITK_EMPTY_SPLIT_UNINIT_RETURN", rules)
        self.assertNotIn("SPLITK_UNCONDITIONAL_BIAS_OR_RESIDUAL", rules)
        self.assertFalse(res["passed"])


if __name__ == "__main__":
    unittest.main()
