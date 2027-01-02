"""Patched Faial engine contract tests."""
from __future__ import annotations

import json
import subprocess
import unittest

from ..fixtures import load_fixture
from ..helpers import (
    _docker_daemon_ok,
    run_diag,
)


class TestPatchedFaialEngineContractMixin:
    """Contract: SKILL.md §3.3 & docker/Dockerfile.faial — patched Faial OCaml engine models 8B/16B subwarp BC,
    bitwise/read-bounded loop ranges, native faial-cost --ignore-warp-ops, and --allow-ro-indirect-ptrs
    while remaining strictly fail-closed on true bank conflicts, SMEM races, and writable/atomic indirect pointers."""

    @unittest.skipUnless(_docker_daemon_ok(), "Docker daemon required for live patched Faial verification")
    def test_uint4_and_uint2_subwarp_bc_exact_zero_broadcast_mixed_and_real_conflicts(self) -> None:
        # 1. Clean uint4 (16B) stride-12 + broadcast + mixed uint4/int in same kernel -> exact 0 BC
        ok_cu = self.td / "subwarp_bc_ok.cu"
        ok_cu.write_text(
            load_fixture("hygiene/faial_engine/test_uint4_and_uint2_subwarp_bc_exact_zero_broad.cu"),
            encoding="utf-8",
        )
        out_ok = self.td / "subwarp_ok.json"
        res_ok = run_diag("faial", str(ok_cu), "--mode", "all", "-b", "128", "--out", str(out_ok), check=False)
        self.assertEqual(res_ok.returncode, 0, msg=res_ok.stdout + res_ok.stderr)
        doc_ok = json.loads(out_ok.read_text(encoding="utf-8"))
        self.assertEqual(doc_ok["drf"]["verdict"], "PASS")
        self.assertEqual(doc_ok["cost"]["bc"]["verdict"], "PASS")
        self.assertEqual(doc_ok["cost"]["bc"]["max_numeric_cost"], 0)
        by_name = {k["kernel"]: k for k in doc_ok["cost"]["bc"]["kernels"]}
        self.assertEqual(by_name["k_u4_stride12_and_bcast"].get("hardware_warp_size"), 8)
        self.assertEqual(by_name["k_u2_linear"].get("hardware_warp_size"), 16)

        # 2. Negative / fail-closed: true 8-way 16B conflict (stride 8 uint4 = 32 words)
        #    4 quarter-warps x 7 conflicts = 28 per access -> 2 accesses (store + load) = exact 56!
        bad_u4 = self.td / "uint4_conflict8.cu"
        bad_u4.write_text(
            load_fixture("hygiene/faial_engine/test_uint4_and_uint2_subwarp_bc_exact_zero_broad_02.cu"),
            encoding="utf-8",
        )
        out_bad4 = self.td / "u4_bad.json"
        res_bad4 = run_diag("faial", str(bad_u4), "--mode", "bc", "-b", "128", "--out", str(out_bad4), check=False)
        self.assertEqual(res_bad4.returncode, 2, msg=res_bad4.stdout + res_bad4.stderr)
        doc_bad4 = json.loads(out_bad4.read_text(encoding="utf-8"))
        self.assertEqual(doc_bad4["cost"]["bc"]["max_numeric_cost"], 56)

        # 3. Negative / fail-closed: true 16-way 8B conflict (stride 16 uint2 = 32 words)
        #    2 half-warps x 15 conflicts = 30 per access -> 2 accesses (store + load) = exact 60!
        bad_u2 = self.td / "uint2_conflict16.cu"
        bad_u2.write_text(
            load_fixture("hygiene/faial_engine/test_uint4_and_uint2_subwarp_bc_exact_zero_broad_03.cu"),
            encoding="utf-8",
        )
        out_bad2 = self.td / "u2_bad.json"
        res_bad2 = run_diag("faial", str(bad_u2), "--mode", "bc", "-b", "128", "--out", str(out_bad2), check=False)
        self.assertEqual(res_bad2.returncode, 2, msg=res_bad2.stdout + res_bad2.stderr)
        doc_bad2 = json.loads(out_bad2.read_text(encoding="utf-8"))
        self.assertEqual(doc_bad2["cost"]["bc"]["max_numeric_cost"], 60)

    @unittest.skipUnless(_docker_daemon_ok(), "Docker daemon required for live patched Faial verification")
    def test_bitwise_loop_range_lower_upper_and_uniform_read_bound_passes_all_modes(self) -> None:
        cu = self.td / "bitwise_range_ok.cu"
        cu.write_text(
            load_fixture("hygiene/faial_engine/test_bitwise_loop_range_lower_upper_and_uniform_.cu"),
            encoding="utf-8",
        )
        res = run_diag("faial", str(cu), "--mode", "all", "-b", "128", "-p", "max_seq=128", check=False)
        self.assertEqual(res.returncode, 0, msg=res.stdout + res.stderr)
        self.assertIn("DRF: PASS", res.stdout)
        self.assertIn("COST[bc]: PASS", res.stdout)
        self.assertIn("COST[ua]: PASS", res.stdout)
        self.assertNotIn("Unsupported loop range", res.stdout)
        self.assertNotIn("Not_implemented", res.stdout)

    @unittest.skipUnless(_docker_daemon_ok(), "Docker daemon required for live patched Faial verification")
    def test_ro_indirect_ptr_byval_args_passes_drf_catches_smem_race_and_rejects_writes_and_atomics(self) -> None:
        # 1. Clean read-only by-value descriptor struct (exact MoE pattern rejected without --allow-ro-indirect-ptrs)
        ro_ok = self.td / "moe_byval_ro_ok.cu"
        ro_ok.write_text(
            load_fixture("hygiene/faial_engine/test_ro_indirect_ptr_byval_args_passes_drf_catch.cu"),
            encoding="utf-8",
        )
        res_ok = run_diag("faial", str(ro_ok), "--mode", "all", "-b", "128", check=False)
        self.assertEqual(res_ok.returncode, 0, msg=res_ok.stdout + res_ok.stderr)
        self.assertIn("DRF: PASS", res_ok.stdout)
        self.assertIn("COST[bc]: PASS", res_ok.stdout)

        # 2. Same by-value read-only descriptor WITH real SMEM race -> MUST still report FAIAL_DRF_RACE
        ro_race = self.td / "moe_byval_ro_race.cu"
        ro_race.write_text(
            load_fixture("hygiene/faial_engine/test_ro_indirect_ptr_byval_args_passes_drf_catch_02.cu"),
            encoding="utf-8",
        )
        res_race = run_diag("faial", str(ro_race), "--mode", "drf", "-b", "128", check=False)
        self.assertEqual(res_race.returncode, 1, msg=res_race.stdout + res_race.stderr)
        self.assertIn("FAIAL_DRF_RACE", res_race.stdout)

        # 3. WRITABLE by-value indirect pointer -> MUST still be rejected fail-closed (`pointer-from-memory`)
        rw_bad = self.td / "moe_byval_rw_reject.cu"
        rw_bad.write_text(
            load_fixture("hygiene/faial_engine/test_ro_indirect_ptr_byval_args_passes_drf_catch_03.cu"),
            encoding="utf-8",
        )
        res_rw = run_diag("faial", str(rw_bad), "--mode", "drf", "-b", "128", check=False)
        self.assertEqual(res_rw.returncode, 1, msg=res_rw.stdout + res_rw.stderr)
        self.assertIn("FAIAL_DRF_REJECTED", res_rw.stdout)
        self.assertIn("pointer-from-memory", res_rw.stdout)

        # 4. ATOMIC through by-value indirect pointer -> MUST also be rejected fail-closed (`pointer-from-memory`)
        atom_bad = self.td / "moe_byval_atomic_reject.cu"
        atom_bad.write_text(
            load_fixture("hygiene/faial_engine/test_ro_indirect_ptr_byval_args_passes_drf_catch_04.cu"),
            encoding="utf-8",
        )
        res_atom = run_diag("faial", str(atom_bad), "--mode", "drf", "-b", "128", check=False)
        self.assertEqual(res_atom.returncode, 1, msg=res_atom.stdout + res_atom.stderr)
        self.assertIn("FAIAL_DRF_REJECTED", res_atom.stdout)
        self.assertIn("pointer-from-memory", res_atom.stdout)

    @unittest.skipUnless(_docker_daemon_ok(), "Docker daemon required for live patched Faial verification")
    def test_faial_cost_native_ignore_warp_ops_without_macro_shims(self) -> None:
        cu = self.td / "native_warp_cost.cu"
        cu.write_text(
            load_fixture("hygiene/faial_engine/test_faial_cost_native_ignore_warp_ops_without_m.cu"),
            encoding="utf-8",
        )
        proc = subprocess.run(
            [
                "docker", "run", "--rm", "-v", f"{self.td}:/w:ro",
                "--entrypoint", "/usr/local/bin/faial-cost",
                "gpu-triage-faial:2024.08",
                "--metric", "bc", "--bc-delin", "-b", "128",
                "--ignore-warp-ops", "--opaque-calls=skip-without-arrays",
                "--json", "/w/native_warp_cost.cu",
            ],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stdout + proc.stderr)
        doc = json.loads(proc.stdout)
        self.assertEqual(len(doc["kernels"]), 1)
        self.assertEqual(doc["kernels"][0]["kernel_name"], "k_warp_native")
        self.assertEqual(doc["kernels"][0]["total_cost"], "0")

    @unittest.skipUnless(_docker_daemon_ok(), "Docker daemon required for live patched Faial verification")
    def test_switch_fallthrough_return_templated_math_and_uniform_loop_bounds(self) -> None:
        # Covers:
        # 1) switch statements with return-terminated cases and sequential fall-through
        # 2) fmaxf / fmaf inside templated __device__ helpers
        # 3) tid / tid>>5 lower bounds with uniform ternary/product upper bounds and reversed subtraction guards
        ok_cu = self.td / "switch_math_loop_ok.cu"
        ok_cu.write_text(
            load_fixture("hygiene/faial_engine/test_switch_fallthrough_return_templated_math_an.cu"),
            encoding="utf-8",
        )
        res_ok = run_diag(
            "faial", str(ok_cu), "--mode", "all", "-b", "128",
            "-p", "m_tokens=4", "-p", "hidden_dim=256", "-p", "fwht_block=64",
            check=False,
        )
        self.assertEqual(res_ok.returncode, 0, msg=res_ok.stdout + res_ok.stderr)
        self.assertIn("DRF: PASS", res_ok.stdout)
        self.assertIn("COST[bc]: PASS", res_ok.stdout)
        self.assertIn("COST[ua]: PASS", res_ok.stdout)
        self.assertNotIn("D_lang.lower_switch", res_ok.stdout + res_ok.stderr)
        self.assertNotIn("Unsupported loop range", res_ok.stdout + res_ok.stderr)

        # Negative / fail-closed: a data race inside a fall-through case body MUST still be caught!
        race_sw = self.td / "hist_switch_ft_race.cu"
        race_sw.write_text(
            load_fixture("hygiene/faial_engine/test_switch_fallthrough_return_templated_math_an_02.cu"),
            encoding="utf-8",
        )
        res_sw_race = run_diag("faial", str(race_sw), "--mode", "drf", "-b", "128", check=False)
        self.assertEqual(res_sw_race.returncode, 1, msg=res_sw_race.stdout + res_sw_race.stderr)
        self.assertIn("FAIAL_DRF_RACE", res_sw_race.stdout)

        # Issue #64: reversed subtraction loop guard `for (m = 0; p_Np - m; m += 2)` (DRF + racy soundness)
        sub_ok = self.td / "for_sub_cond_drf.cu"
        sub_ok.write_text(
            "#include <cuda_runtime.h>\n"
            "__global__ void k_sub_ok(float* a, int p_Np) {\n"
            "  for (int m = 0; p_Np - m; m += 2) {\n"
            "    if (threadIdx.x < 2) a[m + threadIdx.x] = 1.0f;\n"
            "  }\n"
            "}\n",
            encoding="utf-8",
        )
        res_sub_ok = run_diag("faial", str(sub_ok), "--mode", "drf", "-b", "32", check=False)
        self.assertEqual(res_sub_ok.returncode, 0, msg=res_sub_ok.stdout + res_sub_ok.stderr)
        self.assertIn("DRF: PASS", res_sub_ok.stdout)

        sub_race = self.td / "for_sub_cond_racy.cu"
        sub_race.write_text(
            "#include <cuda_runtime.h>\n"
            "__global__ void k_sub_race(float* a, int p_Np) {\n"
            "  for (int m = 0; p_Np - m; m += 2) {\n"
            "    if (threadIdx.x < 4) a[m + threadIdx.x] = 1.0f;\n"
            "  }\n"
            "}\n",
            encoding="utf-8",
        )
        res_sub_race = run_diag("faial", str(sub_race), "--mode", "drf", "-b", "32", check=False)
        self.assertEqual(res_sub_race.returncode, 1, msg=res_sub_race.stdout + res_sub_race.stderr)
        self.assertIn("FAIAL_DRF_RACE", res_sub_race.stdout)
