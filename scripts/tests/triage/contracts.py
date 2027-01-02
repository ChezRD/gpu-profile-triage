"""Native tool, metric, parsing, diff, and LDGSTS contract tests."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from unittest import mock

from ..helpers import DIAG


class NsysNcuContractsMixin:
    def test_97_native_tool_and_metric_contracts(self) -> None:
        """Verify silicon-proven Shard 3 & Shard 4 fixes across parsing, SASS verify, sanitize, capture, NCU, NSYS, diff, cost_model."""
        sys.path.insert(0, str(DIAG.parent))
        from gpu_diag_lib import capture as cap_mod
        from gpu_diag_lib import common as common_mod
        from gpu_diag_lib import cost_model as cm_mod
        from gpu_diag_lib import diff_tool as diff_mod
        from gpu_diag_lib import ncu_analyzer as ncu_mod
        from gpu_diag_lib import parsing as parse_mod
        from gpu_diag_lib import ptxas_tool as ptx_mod
        from gpu_diag_lib import sanitize_tool as san_mod
        from gpu_diag_lib import sass_verify as sv_mod

        # 1) parsing.py: "1,000" is 1000.0 (en_US thousands), "0,125" is 0.125 (ru_RU decimal), inf/nan rejected, "(1 024, 1, 1)" parsed
        self.assertEqual(parse_mod.parse_locale_float("1,000"), 1000.0)
        self.assertEqual(parse_mod.parse_locale_float("12,345"), 12345.0)
        self.assertAlmostEqual(parse_mod.parse_locale_float("0,125"), 0.125, places=6)
        self.assertEqual(parse_mod.parse_locale_float("0,000"), 0.0)
        self.assertIsNone(parse_mod.parse_locale_float("inf"))
        self.assertIsNone(parse_mod.parse_locale_float(float("nan")))
        self.assertEqual(parse_mod.parse_dim_tuple("(1 024, 2, 1)"), 2048)
        self.assertEqual(parse_mod._parse_dim_xyz("(1\u202f024, 4, 2)"), (1024, 4, 2))
        self.assertEqual(
            parse_mod.short_kernel_name("void (anonymous namespace)::k_demo<16>(int const*)"),
            "(anonymous namespace)::k_demo<16>",
        )

        # 2) sass_verify.py: BAR.RED.POPC must NOT fail atom_red_zero; LDSM.MT88, CREDUX, ATOMS, F2F, no_int_div removed
        self.assertNotIn("no_int_div", sv_mod.SASS_METHOD_SIGNATURES)
        fake_sass = (
            "\tcode for sm_100a\n"
            "\tFunction : k_bar_red_and_credux\n"
            "\t/*0000*/ BAR.RED.POPC.DEFER_BLOCKING RZ, 0x0, PT ;\n"
            "\t/*0010*/ LDSM.16.MT88.4 R4, [R0] ;\n"
            "\t/*0020*/ CREDUX.MAX.F32 UR6, R2 ;\n"
            "\t/*0030*/ EXIT ;\n"
        )
        sv_res = sv_mod.verify_sass_binary(
            self.td / "dummy.cubin",
            ["atom_red_zero", "ldmatrix_stmatrix", "redux_warp_max", "no_scalar_f2i_i2f"],
            sass_text_override=fake_sass,
        )
        self.assertTrue(sv_res["passed"], sv_res["failures"])
        insp = sv_mod.inspect_sass_binary(self.td / "dummy.cubin", sass_text_override=fake_sass, resource_text_override="")
        self.assertEqual(insp["functions"][0]["opcodes"]["ATOM_RED"], 0)
        self.assertEqual(insp["functions"][0]["opcodes"]["WARP_COLL"], 1)

        # 3) ptxas_tool.py: @UP0 uniform predicates parsed & Function properties for callee doesn't overwrite entry
        ptx_stderr = (
            "ptxas info    : Compiling entry function '_Z6k_mainPi' for 'sm_89'\n"
            "ptxas info    : Function properties for _Z6k_mainPi\n"
            "    32 bytes stack frame, 16 bytes spill stores, 16 bytes spill loads\n"
            "ptxas info    : Function properties for _Z8k_calleePi\n"
            "    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\n"
            "ptxas info    : Used 48 registers, 1024 bytes smem\n"
        )
        ents, _ = ptx_mod.parse_ptxas_stderr(ptx_stderr)
        self.assertEqual(ents[0]["stack_bytes"], 32)
        self.assertEqual(ents[0]["spill_stores"], 16)
        up_sass = "\tFunction : k_up\n\t/*0000*/ @UP0 STL [R1], R2 ;\n\t/*0010*/ EXIT ;\n"
        self.assertEqual(ptx_mod.inspect_cubin_sass_metrics(up_sass)["k_up"]["stl"], 1)

        # 4) sanitize_tool.py: racecheck passes `--racecheck-report all` and missing ERROR SUMMARY fails closed
        seen_cmds: list[list[str]] = []

        def _fake_san_empty(argv: list[str], timeout: int = 180, orphan_guard: bool = False) -> subprocess.CompletedProcess[str]:
            self.assertTrue(orphan_guard)
            seen_cmds.append(list(argv))
            return subprocess.CompletedProcess(argv, 0, stdout="========= COMPUTE-SANITIZER\n", stderr="")

        with mock.patch.object(san_mod, "find_nvidia_bin", return_value="/usr/bin/compute-sanitizer"), \
             mock.patch.object(san_mod, "run_cmd", side_effect=_fake_san_empty):
            srep = san_mod.run_sanitize(["/bin/true"], tools=["racecheck"], use_gpu_lock=False)
        self.assertIn("all", seen_cmds[0])
        self.assertFalse(srep["passed"], "Missing ERROR SUMMARY must fail closed even on rc=0")

        # 5) capture.py: dotted stem `run.v2` resolves `run.v2.nsys-rep` (NOT `run.nsys-rep`)
        with mock.patch.object(cap_mod, "find_nvidia_bin", return_value="nsys"), \
             mock.patch.object(cap_mod, "run_cmd", side_effect=lambda argv, timeout=300: (
                 Path(f"{argv[argv.index('-o') + 1]}.nsys-rep").write_bytes(b"ok"),
                 subprocess.CompletedProcess(argv, 0, "", ""),
             )[1]):
            cap_res = cap_mod.capture_nsys(
                self.td / "run.v2",
                ["echo", "ok"],
                analyze_nsys_fn=lambda p, **kw: {
                    "kind": "nsys",
                    "summary": {"window_ms": 1.0, "gpu_busy_ms": 1.0, "gpu_idle_ms": 0.0, "gpu_idle_pct": 0.0},
                    "kernels": [],
                    "warnings": [],
                },
                use_gpu_lock=False,
            )
        self.assertTrue(cap_res["capture"]["selected_report"].endswith("run.v2.nsys-rep"))

        # 6) common.py: single outlier in 5 samples is NOT bimodal; lo == 0 doesn't explode spread_pct
        self.assertFalse(common_mod.robust_cv_and_bimodality([10.0, 10.1, 10.2, 10.1, 15.0])["bimodal"])
        self.assertLess(common_mod.robust_cv_and_bimodality([0.0, 10.0, 10.0])["spread_pct"], 1000.0)

        # 7) ncu_analyzer.py: PARTIAL_SECTOR_GLOBAL_LD does NOT FP when excessive_global_sectors_pct == 0.0%
        k_clean = {
            "short_name": "k_clean",
            "demangled_name": "k_clean()",
            "grid_blocks": 68,
            "grid_xyz": (68, 1, 1),
            "duration_us": 100.0,
            "metrics": {
                "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed": 86.3,
                "sm__inst_executed_pipe_xu.avg.pct_of_peak_sustained_active": 17.64,
                "smsp__sass_average_data_bytes_per_sector_mem_global_op_ld.ratio": 16.0,
                "memory_l2_theoretical_sectors_global": 10000.0,
                "memory_l2_theoretical_sectors_global_ideal": 10000.0,
            },
        }
        diags_clean = ncu_mod._classify_ncu_kernel(k_clean)
        pats_clean = {d["pattern"] for d in diags_clean}
        self.assertNotIn("PARTIAL_SECTOR_GLOBAL_LD", pats_clean)
        self.assertAlmostEqual(k_clean["headline"]["xu_pipe_pct"], 17.64, places=2)

        # 8) diff_tool.py: diff_matrix emits `"kind": "diff_matrix"` and catches gpu_idle_pct regression
        b_ns = self.td / "b_ns.json"
        a_ns = self.td / "a_ns.json"
        b_ns.write_text(json.dumps({
            "kind": "nsys",
            "summary": {"window_ms": 10.0, "gpu_busy_ms": 9.9, "gpu_idle_ms": 0.1, "gpu_idle_pct": 1.0,
                        "total_kernel_launches": 10, "h2d_calls": 0, "d2h_calls": 0},
            "kernels": [],
        }), encoding="utf-8")
        a_ns.write_text(json.dumps({
            "kind": "nsys",
            "summary": {"window_ms": 10.0, "gpu_busy_ms": 9.2, "gpu_idle_ms": 0.8, "gpu_idle_pct": 8.0,
                        "total_kernel_launches": 10, "h2d_calls": 0, "d2h_calls": 0},
            "kernels": [],
        }), encoding="utf-8")
        ok_m, m_rep = diff_mod.diff_matrix([f"ctx={b_ns}:{a_ns}"])
        self.assertEqual(m_rep["kind"], "diff_matrix")
        self.assertFalse(ok_m, "gpu_idle_pct regression +7pp must fail diff gate")

        # 9) cost_model.py: k-suffix scales by 1000x and flat y returns r2=None (valid JSON, no NaN)
        for ctx, ms in [(4, 14.0), (16, 26.0), (64, 74.0)]:
            (self.td / f"k{ctx}.json").write_text(json.dumps({
                "kind": "nsys",
                "summary": {"window_ms": ms, "total_kernel_launches": ctx},
            }), encoding="utf-8")
        cm_rep = cm_mod.fit_cost_model_from_nsys([
            f"4k={self.td/'k4.json'}", f"16k={self.td/'k16.json'}", f"64k={self.td/'k64.json'}",
        ], x_name="tokens")
        self.assertAlmostEqual(cm_rep["constant_ms"], 10.0, places=3)
        self.assertAlmostEqual(cm_rep["terms"]["tokens"], 0.001, places=6)
        flat_rep = cm_mod._fit_cost_rows("flat", [5.0, 5.0, 5.0], ["x"], [[1.0], [2.0], [3.0]])
        self.assertIsNone(flat_rep["r2"])
        json.dumps(flat_rep, allow_nan=False)

        # 10) parsing.py: space-delimited dim tuples (`128 1 1`) must NOT merge, while 3-digit thousands groups DO
        self.assertEqual(parse_mod.parse_dim_tuple("128 1 1"), 128)
        self.assertEqual(parse_mod.parse_dim_tuple("(1 024, 1, 1)"), 1024)
        self.assertEqual(parse_mod.parse_dim_tuple("(1 048 576, 1, 1)"), 1048576)

    def test_parsing_ncu_diff_ablate_cost_contracts(self) -> None:
        from gpu_diag_lib import ablate, cost_model, diff_tool, ncu_analyzer, parsing

        # 1) parsing.py locale floats & comma-grouped dim tuples
        self.assertAlmostEqual(parsing.parse_locale_float("1 234,567"), 1234.567, places=6)
        self.assertAlmostEqual(parsing.parse_locale_float("1.234.567"), 1234567.0, places=3)
        self.assertIsNone(parsing.parse_locale_float("1,234,56"))
        self.assertEqual(parsing.parse_dim_tuple("(1,024, 1, 1)"), 1024)

        # 2) ncu_analyzer: missing dram_pct must NOT false-trigger MEMORY_BW_BOUND; shared_bc_total sums all 4
        k_cls = {
            "duration_us": 100.0,
            "metrics": {
                "gpu__time_duration.sum": 100.0,
                "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum": 10.0,
                "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum": 20.0,
                "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_atom.sum": 5000.0,
                "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ldgsts.sum": 6000.0,
            },
            "ncu_rules": [],
        }
        diags = ncu_analyzer._classify_ncu_kernel(k_cls)
        hl = k_cls["headline"]
        self.assertEqual(hl["shared_bc_total"], 11030)
        self.assertFalse(any(d["pattern"] == "MEMORY_BW_BOUND" for d in diags), diags)

        # 3) diff_tool: full=True disables [:20] truncation & multi-launch NCU keeps #0/#1 distinct
        b_ns = self.td / "w3_b.json"
        a_ns = self.td / "w3_a.json"
        ks_b = [{"short_name": f"k_{i}", "total_ms": 1.0, "avg_us": 10.0, "calls": 100} for i in range(25)]
        ks_a = [{"short_name": f"k_{i}", "total_ms": 0.9, "avg_us": 9.0, "calls": 100} for i in range(25)]
        b_ns.write_text(json.dumps({
            "kind": "nsys",
            "summary": {"window_ms": 25.0, "gpu_busy_ms": 25.0, "gpu_idle_ms": 0.0, "gpu_idle_pct": 0.0,
                        "total_kernel_launches": 2500, "h2d_calls": 0, "d2h_calls": 0},
            "kernels": ks_b,
        }), encoding="utf-8")
        a_ns.write_text(json.dumps({
            "kind": "nsys",
            "summary": {"window_ms": 22.5, "gpu_busy_ms": 22.5, "gpu_idle_ms": 0.0, "gpu_idle_pct": 0.0,
                        "total_kernel_launches": 2500, "h2d_calls": 0, "d2h_calls": 0},
            "kernels": ks_a,
        }), encoding="utf-8")
        ok_c, rep_c = diff_tool.diff_reports(b_ns, a_ns, full=False)
        ok_f, rep_f = diff_tool.diff_reports(b_ns, a_ns, full=True)
        self.assertTrue(ok_c and ok_f)
        self.assertEqual(len(rep_c["top_kernel_deltas"]), 20)
        self.assertEqual(len(rep_f["top_kernel_deltas"]), 25)

        b_nc = self.td / "w3_b_ncu.json"
        a_nc = self.td / "w3_a_ncu.json"
        b_nc.write_text(json.dumps({"kind": "ncu", "kernels": [
            {"short_name": "k_dup", "demangled_name": "k_dup", "headline": {"duration_us": 100.0}, "diagnoses": []},
            {"short_name": "k_dup", "demangled_name": "k_dup", "headline": {"duration_us": 200.0}, "diagnoses": []},
        ]}), encoding="utf-8")
        a_nc.write_text(json.dumps({"kind": "ncu", "kernels": [
            {"short_name": "k_dup", "demangled_name": "k_dup", "headline": {"duration_us": 100.0}, "diagnoses": []},
            {"short_name": "k_dup", "demangled_name": "k_dup", "headline": {"duration_us": 300.0}, "diagnoses": []},
        ]}), encoding="utf-8")
        ok_nc, rep_nc = diff_tool.diff_reports(b_nc, a_nc)
        self.assertFalse(ok_nc, "Second launch regression (200 -> 300 us) must not be overwritten!")
        self.assertEqual(len(rep_nc["kernels"]), 2)

        # 4) ablate: non-finite NaN metric match fails cleanly
        with self.assertRaises(RuntimeError):
            ablate.run_ablation(
                f'{sys.executable} -c "print(\'MS=nan\')"',
                [("v1", f'{sys.executable} -c "print(\'MS=10.0\')"')],
                warmup=0, iters=1, metric_regex=r"MS=([A-Za-z0-9.,+-]+)", use_gpu_lock=False,
            )

        # 5) cost_model: short_prompt_long_decode unit mismatch fails closed (ms_per_round vs window_ms)
        for ctx, ms in [(4, 5.0), (16, 10.0), (64, 30.0)]:
            (self.td / f"cm_{ctx}.json").write_text(json.dumps({
                "kind": "nsys",
                "summary": {"window_ms": ms * 10, "ms_per_round": ms, "rounds": 10, "total_kernel_launches": ctx * 10},
            }), encoding="utf-8")
        sp_j = self.td / "cm_short_no_rounds.json"
        sp_j.write_text(json.dumps({
            "kind": "nsys",
            "summary": {"window_ms": 100.0, "total_kernel_launches": 160},
        }), encoding="utf-8")
        with self.assertRaises(RuntimeError):
            cost_model.fit_cost_model_from_nsys(
                [f"4={self.td/'cm_4.json'}", f"16={self.td/'cm_16.json'}", f"64={self.td/'cm_64.json'}"],
                short_prompt_long_decode=sp_j,
                decode_pos=16.0,
            )

    def test_parsing_json_diff_cost_model_and_cli_format_contracts(self) -> None:
        from gpu_diag_lib import cli_format, common, cost_model, diff_tool, parsing

        # 1) C2-R2-05: parse_locale_float strict decimal/thousands & malformed rejections
        self.assertAlmostEqual(parsing.parse_locale_float("1234,567"), 1234.567)
        self.assertAlmostEqual(parsing.parse_locale_float("1,2e5"), 120000.0)
        for bad_num in ("1 2", "1,2,3.45", "1.23,45", ",500", ".234.567", "1_234"):
            self.assertIsNone(parsing.parse_locale_float(bad_num), f"Accepted malformed float: {bad_num!r}")

        # 2) C2-R2-06: parse_dim_tuple preserves 3D tuples without merging digits
        self.assertEqual(parsing.parse_dim_tuple("1 128 1"), 128)
        self.assertEqual(parsing.parse_dim_tuple("1 256 128"), 32768)
        self.assertEqual(parsing.parse_dim_tuple("(1,128,1)"), 128)
        self.assertEqual(parsing.parse_dim_tuple("4,256,1"), 1024)
        self.assertEqual(parsing.parse_dim_tuple("(1.024, 1, 1)"), 1024)

        # 3) C2-R2-07: atomic_write_json & sha256_canonical reject NaN/Inf fail-closed
        with self.assertRaises(ValueError):
            common.atomic_write_json(self.td / "bad_nan.json", {"x": float("nan")})
        with self.assertRaises(ValueError):
            parsing.sha256_canonical({"x": float("inf")})

        # 4) C2-R2-19: diff_reports joint sn_cnt (no false PURE-INT regression) + (anonymous namespace)
        b_nc = self.td / "c2_diff_b.json"
        a_nc = self.td / "c2_diff_a.json"
        b_nc.write_text(json.dumps({"kind": "ncu", "kernels": [
            {"short_name": "(anonymous namespace)::k_fp<64>", "demangled_name": "(anonymous namespace)::k_fp<64>", "headline": {"duration_us": 100.0}, "diagnoses": [{"pattern": "FP_PIPELINE_VIOLATION"}]},
            {"short_name": "(anonymous namespace)::k_fp<64>", "demangled_name": "(anonymous namespace)::k_fp<64>", "headline": {"duration_us": 100.0}, "diagnoses": [{"pattern": "FP_PIPELINE_VIOLATION"}]},
        ]}), encoding="utf-8")
        a_nc.write_text(json.dumps({"kind": "ncu", "kernels": [
            {"short_name": "(anonymous namespace)::k_fp<64>", "demangled_name": "(anonymous namespace)::k_fp<64>", "headline": {"duration_us": 95.0}, "diagnoses": [{"pattern": "FP_PIPELINE_VIOLATION"}]},
        ]}), encoding="utf-8")
        ok_d, rep_d = diff_tool.diff_reports(b_nc, a_nc)
        self.assertTrue(ok_d, rep_d)

        # 5) C2-R2-21: cost_model rejects bool metric, nan decode_pos, and null metric_key unit mismatch
        for ctx, ms in [(4, 5.0), (16, 10.0), (64, 30.0)]:
            (self.td / f"c2_cm_{ctx}.json").write_text(json.dumps({
                "kind": "nsys", "summary": {"window_ms": ms * 10, "ms_per_round": ms, "rounds": 10, "total_kernel_launches": ctx * 10},
            }), encoding="utf-8")
        sp_null = self.td / "c2_cm_null.json"
        sp_null.write_text(json.dumps({"kind": "nsys", "summary": {"window_ms": 100.0, "ms_per_round": None}}), encoding="utf-8")
        with self.assertRaises(RuntimeError):
            cost_model.fit_cost_model_from_nsys(
                [f"4={self.td/'c2_cm_4.json'}", f"16={self.td/'c2_cm_16.json'}", f"64={self.td/'c2_cm_64.json'}"],
                short_prompt_long_decode=sp_null, decode_pos=16.0,
            )
        with self.assertRaises(RuntimeError):
            cost_model.fit_cost_model_from_nsys(
                [f"4={self.td/'c2_cm_4.json'}", f"16={self.td/'c2_cm_16.json'}", f"64={self.td/'c2_cm_64.json'}"],
                short_prompt_long_decode=self.td / "c2_cm_16.json", decode_pos=float("nan"),
            )

        # 6) C2-R2-25: _print_ncu_summary renders shared_bc_atom/shared_bc_ldgsts when non-zero
        import contextlib as _cl
        import io as _io
        buf = _io.StringIO()
        with _cl.redirect_stdout(buf):
            cli_format._print_ncu_summary({
                "source": "test.ncu-rep",
                "kernel_count": 1,
                "kernels": [{
                    "launch_id": 0, "short_name": "k_bc_atom",
                    "headline": {"duration_us": 50.0, "shared_bc_ld": 0, "shared_bc_st": 0, "shared_bc_atom": 4096, "shared_bc_ldgsts": 1024},
                    "diagnoses": [], "ncu_rules": [],
                }],
            })
        self.assertIn("atom=4096", buf.getvalue())
        self.assertIn("ldgsts=1024", buf.getvalue())

    def test_ldgsts_hidden_and_bc_rate_balanced_classification(self) -> None:
        from gpu_diag_lib import ncu_analyzer, triage_manifest

        def _mk_ent(
            *,
            bc_ld: float = 16863.0,
            bc_st: float = 28456.0,
            wf_ld: float | None = 10_765_325.0,
            wf_st: float | None = 290_600.0,
            mio_pct: float = 2.7,
            sass_split: dict | None = None,
        ) -> dict:
            m: dict[str, float] = {
                "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum": bc_ld,
                "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum": bc_st,
                "smsp__warp_issue_stalled_mio_throttle_per_warp_active.pct": mio_pct,
                "sm__pipe_tensor_cycles_active_v2.avg.pct_of_peak_sustained_active": 68.6,
            }
            if wf_ld is not None:
                m["l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum"] = wf_ld
            if wf_st is not None:
                m["l1tex__data_pipe_lsu_wavefronts_mem_shared_op_st.sum"] = wf_st
            ent: dict = {
                "short_name": "k_lut16",
                "demangled_name": "k_lut16",
                "duration_us": 603.9,
                "grid_blocks": 512,
                "grid_xyz": (512, 1, 1),
                "block_threads": 256,
                "metrics": m,
                "ncu_rules": [
                    {"rule": "UncoalescedSharedAccess", "type": "OPT", "est_speedup_pct": 25.5, "description": "5242880 excessive wf"},
                ],
            }
            if sass_split is not None:
                ent["sass_sh_exc_split"] = sass_split
            return ent

        # 1) Sub-2% BC + MIO < 5% + 100% LDGSTS / 0 non-LDGSTS -> INFO LOW_IMPACT + ldgsts_hidden=True
        e1 = _mk_ent(sass_split={"ldgsts": 5_242_880, "non_ldgsts": 0, "non_ldgsts_conflict_lines": 0, "ldgsts_pct": 100.0, "ldgsts_stall_pct": 0.8})
        d1 = ncu_analyzer._classify_ncu_kernel(e1)
        self.assertEqual([(d["pattern"], d["severity"]) for d in d1], [("SMEM_BANK_CONFLICTS_LOW_IMPACT", "INFO")])
        self.assertTrue(e1["ncu_rules"][0].get("ldgsts_hidden"))
        # Must NOT emit a HIGH finding in triage_manifest when only INFO + ldgsts_hidden rule remain
        man = triage_manifest.build_manifest(
            nsys_data=None,
            ncu_data={"kernels": [{**e1, "diagnoses": d1}]},
            audit_data=None,
        )
        self.assertEqual(man["findings"], [], man["findings"])

        # 2) Same low BC% + MIO < 5%, but non-LDGSTS LDS/LDSM/STS conflict > 0 -> fail-closed HIGH!
        e2 = _mk_ent(sass_split={"ldgsts": 5_000_000, "non_ldgsts": 1024, "non_ldgsts_conflict_lines": 1, "ldgsts_pct": 99.9, "ldgsts_stall_pct": 0.8})
        d2 = ncu_analyzer._classify_ncu_kernel(e2)
        self.assertEqual([(d["pattern"], d["severity"]) for d in d2], [("SMEM_BANK_CONFLICTS", "HIGH")])
        self.assertFalse(e2["ncu_rules"][0].get("ldgsts_hidden", False))

        # 3) High MIO (>= 5%) with 100% LDGSTS -> stays HIGH and does NOT hide UncoalescedSharedAccess
        e3 = _mk_ent(mio_pct=9.5, sass_split={"ldgsts": 5_242_880, "non_ldgsts": 0, "non_ldgsts_conflict_lines": 0, "ldgsts_pct": 100.0, "ldgsts_stall_pct": 6.0})
        d3 = ncu_analyzer._classify_ncu_kernel(e3)
        by_p3 = {d["pattern"]: d["severity"] for d in d3}
        self.assertEqual(by_p3.get("SMEM_BANK_CONFLICTS"), "HIGH")
        self.assertFalse(e3["ncu_rules"][0].get("ldgsts_hidden", False))
        self.assertIn("ldgsts-128b-excessive-wavefronts-and-row-width-split", e3["ncu_rules"][0].get("note", ""))

        # 4) Moderate 2-5% BC with low MIO and 0 non-LDGSTS -> MEDIUM
        e4 = _mk_ent(bc_ld=20_000.0, bc_st=10_000.0, wf_ld=800_000.0, wf_st=200_000.0, mio_pct=2.0)
        d4 = ncu_analyzer._classify_ncu_kernel(e4)
        self.assertEqual([(d["pattern"], d["severity"]) for d in d4], [("SMEM_BANK_CONFLICTS", "MEDIUM")])

        # 5) Missing wavefront denominator -> fail-closed HIGH
        e5 = _mk_ent(wf_ld=None, wf_st=None, mio_pct=1.0)
        d5 = ncu_analyzer._classify_ncu_kernel(e5)
        self.assertEqual([(d["pattern"], d["severity"]) for d in d5], [("SMEM_BANK_CONFLICTS", "HIGH")])

        # 6) _parse_sass_sh_exc_split_csv separates LDGSTS from LDS.128 conflicts
        sass_csv = (
            '"Kernel Name","k_mix"\n'
            '"Address","Source","Access Size","Warp Stall Sampling (All Samples)","L1 Wavefronts Shared Excessive","L1 Conflicts Shared N-Way"\n'
            '"0x10","LDGSTS.E.BYPASS.128 [R2][R4.64]","128","10","4096","8.0"\n'
            '"0x20","LDS.128 R8, [R6]","128","5","0","8.0"\n'
            '"0x30","LDSM.16.M88.4 R12, [R6]","128","5","0","4.0"\n'
        )
        sp = ncu_analyzer._parse_sass_sh_exc_split_csv(sass_csv)
        self.assertIn("k_mix", sp)
        self.assertEqual(sp["k_mix"]["ldgsts"], 4096)
        self.assertEqual(sp["k_mix"]["non_ldgsts_conflict_lines"], 1)  # LDS.128 8.0/4=2.0 > 1.05; LDSM 4.0/4=1.0 clean
