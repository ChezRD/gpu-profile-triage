"""Permanent 9-kernel warp/barrier/sync torture suite + bbcfg + sanitize edge-geometry matrix tests."""
from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from ..fixtures import load_fixture

_TESTS_DIR = Path(__file__).resolve().parent.parent
_SCRIPTS_DIR = _TESTS_DIR.parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from gpu_diag_lib.audit_tool import audit_binary_and_sources  # noqa: E402
from gpu_diag_lib.common import find_nvidia_bin_optional  # noqa: E402
from gpu_diag_lib.faial_tool import run_faial  # noqa: E402
from gpu_diag_lib.ptxas_tool import (  # noqa: E402
    _parse_cubin_thread_attrs,
    inspect_bbcfg_sync_hazards,
    inspect_cubin_sass_metrics,
    nvcc_arch_flags,
)
from gpu_diag_lib.sanitize_tool import (  # noqa: E402
    DEFAULT_EDGE_BLOCK_DIMS,
    DEFAULT_EDGE_SIZES,
    run_sanitize,
    run_sanitize_matrix,
)
from gpu_diag_lib.sync_tool import (  # noqa: E402
    _build_warp_uniform_sets,
    _extract_lane_guard_mask,
    analyze_llvm_ir_sync,
    run_sync_check,
)

TORTURE_CUDA_SRC = load_fixture("faial/test_sync_torture/module.cu")

_RACE_HARNESS_SRC = load_fixture("faial/test_sync_torture/module_02.cu")


def _has_clang() -> bool:
    return shutil.which("clang") is not None


def _has_live_gpu() -> bool:
    return (
        find_nvidia_bin_optional("nvcc") is not None
        and find_nvidia_bin_optional("nvidia-smi") is not None
        and find_nvidia_bin_optional("nvdisasm") is not None
    )


class SyncTortureUnitTests(unittest.TestCase):
    """Pure-Python unit tests covering warp-uniform IR, bbcfg DOT, ELF attrs, slowpaths, and sanitize matrix."""

    def test_01_unfolded_and_sdiv_and_warp_uniform_collectives(self) -> None:
        defs = {
            "%tid": "call i32 @llvm.nvvm.read.ptx.sreg.tid.x()",
            "%w_and": "and i32 %tid, -32",
            "%w_sdiv": "sdiv i32 %tid, 32",
            "%w_udiv": "udiv i32 %tid, 64",
            "%lane_bad": "and i32 %tid, 16",
            "%mx": "call i32 @llvm.nvvm.redux.sync.max(i32 %tid, i32 -1)",
            "%blt": "call i32 @llvm.nvvm.vote.ballot.sync(i32 -1, i1 %p)",
            "%bcast": "call i32 @llvm.nvvm.shfl.sync.idx.i32(i32 -1, i32 %tid, i32 0, i32 31)",
            "%dyn_shfl": "call i32 @llvm.nvvm.shfl.sync.idx.i32(i32 %blt, i32 %tid, i32 0, i32 31)",
            "%non_bcast": "call i32 @llvm.nvvm.shfl.sync.idx.i32(i32 -1, i32 %tid, i32 %tid, i32 31)",
        }
        div_vals = set(defs.keys())
        _tid_r, w_r = _build_warp_uniform_sets(defs, div_vals)
        for ok_r in ("%w_and", "%w_sdiv", "%w_udiv", "%mx", "%blt", "%bcast"):
            self.assertIn(ok_r, w_r, ok_r)
        for bad_r in ("%lane_bad", "%dyn_shfl", "%non_bcast"):
            self.assertNotIn(bad_r, w_r, bad_r)

    def test_01b_folded_shifts_zext_out_of_order_and_lane_guard_soundness(self) -> None:
        # Deliberately place `and` BEFORE `lshr`/`shl` to exercise fixed-point `changed=True` propagation.
        defs = {
            "%w_mul4": "and i32 %shr3, 124",
            "%w_mul64": "and i32 %shl1, -64",
            "%w_mul64_u": "and i32 %shl1, 448",
            "%w_mul64_64": "and i64 %shl1_64, -64",
            "%bad_shr3_mask": "and i32 %shr3, 126",
            "%bad_shl1_mask": "and i32 %shl1, 62",
            "%bad_sext_lane": "ashr i32 %shl27, 27",
            "%tid": "call i32 @llvm.nvvm.read.ptx.sreg.tid.x()",
            "%tid64": "zext nneg i32 %tid to i64",
            "%shr3": "lshr i32 %tid, 3",
            "%shl1": "shl nuw nsw i32 %tid, 1",
            "%shl1_64": "shl nuw nsw i64 %tid64, 1",
            "%shl27": "shl i32 %tid, 27",
            "%wid": "lshr i32 %tid, 5",
            "%wg": "lshr i32 %wid, 1",
            "%w_div": "udiv i32 %wid, 2",
            "%w_cmp": "icmp eq i32 %wg, 0",
            "%w_sel": "select i1 %w_cmp, i32 %wid, i32 0",
            "%bad_mix": "add i32 %wid, %tid",
        }
        div_vals = set(defs.keys())
        tid_r, w_r = _build_warp_uniform_sets(defs, div_vals)
        self.assertIn("%tid64", tid_r)
        for ok_r in ("%w_mul4", "%w_mul64", "%w_mul64_u", "%w_mul64_64", "%wg", "%w_div", "%w_cmp", "%w_sel"):
            self.assertIn(ok_r, w_r, ok_r)
        for bad_r in ("%bad_shr3_mask", "%bad_shl1_mask", "%bad_sext_lane", "%bad_mix"):
            self.assertNotIn(bad_r, w_r, bad_r)

        # `_extract_lane_guard_mask` MUST fail closed when mask touches warp bits (`& 63`),
        # while staying exact on pure lane masks (`& 31`).
        guard_defs = {
            "%tid": "call i32 @llvm.nvvm.read.ptx.sreg.tid.x()",
            "%m63": "and i32 %tid, 63",
            "%c63": "icmp uge i32 %m63, 16",
            "%m31": "and i32 %tid, 31",
            "%c31": "icmp ult i32 %m31, 16",
        }
        self.assertIsNone(_extract_lane_guard_mask("br i1 %c63, label %t, label %f", True, guard_defs, {"%tid"}))
        self.assertEqual(
            _extract_lane_guard_mask("br i1 %c31, label %t, label %f", True, guard_defs, {"%tid"}),
            0x0000FFFF,
        )

    def test_01c_full_warp_butterfly_reduction_and_uniform_load(self) -> None:
        defs = {
            "%tid": "call i32 @llvm.nvvm.read.ptx.sreg.tid.x()",
            "%wid": "lshr i32 %tid, 5",
            "%gep": "getelementptr inbounds float, ptr %base, i32 %wid",
            "%ub": "load float, ptr %gep, align 4",
            "%vload": "load volatile float, ptr %gep, align 4",
            "%acc": "sitofp i32 %tid to float",
            "%s16": "tail call contract noundef float @llvm.nvvm.shfl.sync.bfly.f32(i32 -1, float %acc, i32 16, i32 31)",
            "%a16": "fadd contract float %acc, %s16",
            "%s8": "tail call contract noundef float @llvm.nvvm.shfl.sync.bfly.f32(i32 -1, float %a16, i32 8, i32 31)",
            "%a8": "fadd contract float %a16, %s8",
            "%s4": "tail call contract noundef float @llvm.nvvm.shfl.sync.bfly.f32(i32 -1, float %a8, i32 4, i32 31)",
            "%a4": "fadd contract float %a8, %s4",
            "%s2": "tail call contract noundef float @llvm.nvvm.shfl.sync.bfly.f32(i32 -1, float %a4, i32 2, i32 31)",
            "%a2": "fadd contract float %a4, %s2",
            "%s1": "tail call contract noundef float @llvm.nvvm.shfl.sync.bfly.f32(i32 -1, float %a2, i32 1, i32 31)",
            "%sum_full": "fadd contract float %a2, %s1",
        }
        div_vals = set(defs.keys())
        _tid_r, w_r = _build_warp_uniform_sets(defs, div_vals)
        self.assertIn("%ub", w_r)
        self.assertIn("%sum_full", w_r)
        # Partial butterfly steps and volatile loads MUST NOT be marked warp-uniform
        self.assertNotIn("%a16", w_r)
        self.assertNotIn("%a2", w_r)
        self.assertNotIn("%vload", w_r)

    def test_02_bbcfg_predicated_warp_bssy_bar_and_sts_lds(self) -> None:
        dot = (
            load_fixture("faial/test_sync_torture/test_02_bbcfg_predicated_warp_bssy_bar_and_sts_l.txt")
        )
        res = inspect_bbcfg_sync_hazards(dot)
        self.assertEqual(len(res["k_haz"]["pred_warp_ops"]), 1)
        self.assertEqual(len(res["k_haz"]["bssy_bar_crossings"]), 1)
        # Path BB0 -> BB2 bypasses BB1's BAR.SYNC, so bbcfg MUST report BB2's LDS as un-synced!
        self.assertEqual(len(res["k_haz"]["sts_lds_no_bar"]), 1)
        self.assertEqual(res["k_synced"]["sts_lds_no_bar"], [])
        self.assertEqual(len(res["k_no_sync"]["sts_lds_no_bar"]), 1)

    def test_03_elf_reqntid_and_long_spilling_shfl_trampoline(self) -> None:
        elf = (
            load_fixture("faial/test_sync_torture/test_03_elf_reqntid_and_long_spilling_shfl_tramp.txt")
        )
        max_t, req_t = _parse_cubin_thread_attrs(elf)
        self.assertEqual(req_t["k_req"], 128)
        self.assertEqual(max_t["k_req"], 256)

        # >12-inst spilling warp-collective slowpath MUST be flagged SHFL_TRAMPOLINE_SPILL (not silently missed).
        body = "".join(f"\t/*{0x110 + i * 0x10:04x}*/ IMAD.MOV.U32 R4, RZ, RZ, R4 ;\n" for i in range(13))
        sass = (
            "\tFunction : k_long_spill\n"
            "\t/*0010*/ CALL.REL.NOINC 0x100 ;\n"
            "\t/*0020*/ EXIT ;\n"
            "\t/*0100*/ STL [R1+0x0], R4 ;\n"
            f"{body}"
            "\t/*01e0*/ WARPSYNC 0xffffffff ;\n"
            "\t/*01f0*/ SHFL.IDX PT, R4, R4, RZ, 0x1f ;\n"
            "\t/*0200*/ LDL R4, [R1+0x0] ;\n"
            "\t/*0210*/ RET.REL.NODEC R2 0x0 ;\n"
        )
        lf = {"k_long_spill": [(0x100, 0x220, "$__internal_0_$__cuda_sm70_shflsync_idx_p")]}
        sm = inspect_cubin_sass_metrics(sass, local_funcs_by_entry=lf)["k_long_spill"]
        self.assertEqual(sm["shfl_trampoline_spills"], 1, sm)
        self.assertTrue(any("SHFL_TRAMPOLINE_SPILL" in d for d in sm["call_details"]), sm)

    def test_04_sanitize_matrix_edge_geometries_and_flags(self) -> None:
        seen_cmds: list[list[str]] = []

        def _fake_run(argv: list[str], **_kw: object) -> subprocess.CompletedProcess[str]:
            seen_cmds.append(list(argv))
            out = (
                "========= RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)\n"
                if "racecheck" in argv
                else "========= ERROR SUMMARY: 0 errors\n"
            )
            return subprocess.CompletedProcess(argv, 0, out, "")

        with mock.patch("gpu_diag_lib.sanitize_tool.find_nvidia_bin", return_value="/usr/bin/compute-sanitizer"), \
             mock.patch("gpu_diag_lib.sanitize_tool.run_cmd", side_effect=_fake_run):
            rep = run_sanitize_matrix(
                lambda b, n: ["./bin", f"--b={b}", f"--n={n}"],
                tools=["initcheck", "racecheck"],
                use_gpu_lock=False,
            )
        self.assertTrue(rep["passed"], rep)
        self.assertEqual(rep["case_count"], len(DEFAULT_EDGE_BLOCK_DIMS) * len(DEFAULT_EDGE_SIZES))
        self.assertEqual(rep["case_count"], 24)
        for cmd in seen_cmds:
            if "initcheck" in cmd:
                self.assertIn("--initcheck-address-space", cmd)
                self.assertIn("all", cmd)
            if "racecheck" in cmd:
                self.assertIn("--racecheck-report", cmd)
                self.assertIn("all", cmd)

    def test_05_named_bar_synthetic_count_mismatch(self) -> None:
        ll = (
            load_fixture("faial/test_sync_torture/test_05_named_bar_synthetic_count_mismatch.cu")
        )
        res = analyze_llvm_ir_sync(ll, strict_warp=True, block_threads=128)
        self.assertFalse(res["passed"])
        self.assertTrue(any(f["rule"] == "NAMED_BARRIER_DIVERGENCE" for f in res["findings"]), res["findings"])


@unittest.skipUnless(_has_clang(), "Requires host clang with CUDA support")
class SyncTortureLiveTests(unittest.TestCase):
    """Live 9-kernel (+3 controls) torture suite across sync-check, faial-sync, nvdisasm -bbcfg, audit, and racecheck."""

    def test_01_sync_check_all_torture_kernels(self) -> None:
        with tempfile.TemporaryDirectory(prefix="gd_torture_") as td:
            src = Path(td) / "torture9.cu"
            src.write_text(TORTURE_CUDA_SRC, encoding="utf-8")
            rep = run_sync_check(src, arch="sm_89", strict_warp=True, block_threads=128)
            self.assertFalse(rep["passed"], rep)
            by_fn: dict[str, set[str]] = {}
            for f in rep["findings"]:
                by_fn.setdefault(f["function"], set()).add(f["rule"])
            for ok_k in (
                "ok_bid_bar",
                "ok_wid_shfl",
                "ok_redux_shfl",
                "ok_wid_and_mask_shfl",
                "ok_wid_sdiv_shfl",
                "ok_wid_mul4_shfl",
                "ok_wid_mul64_shfl",
                "ok_wid_shr1_shfl",
            ):
                self.assertEqual(by_fn.get(ok_k, set()), set(), f"Unexpected finding on {ok_k}: {by_fn.get(ok_k)}")
            self.assertIn("BARRIER_DIVERGENCE_CTA", by_fn.get("bad_redux_cta_bar", set()))
            self.assertIn("BARRIER_DIVERGENCE_CTA", by_fn.get("bad_early_ret_bar", set()))
            self.assertIn("NAMED_BARRIER_DIVERGENCE", by_fn.get("bad_named_bar_cnt", set()))
            self.assertIn("WARP_COLLECTIVE_DIVERGENT_CFG", by_fn.get("bad_lane_fullmask_shfl", set()))
            self.assertIn("WARP_SHFL_SRC_OUT_OF_MASK", by_fn.get("bad_partial_mask_src", set()))
            self.assertIn("WARP_DYNAMIC_MASK_HAZARD", by_fn.get("bad_dyn_mask_shfl", set()))
            self.assertIn("WARP_PARTIAL_MASK_DIVERGENT", by_fn.get("bad_tid_and63_partial_mask", set()))

            rep_un = run_sync_check(src, arch="sm_89", strict_warp=True, block_threads=100, kernel_regex="^ok_wid_shfl$")
            self.assertFalse(rep_un["passed"], rep_un)
            self.assertTrue(any(f["rule"] == "WARP_UNALIGNED_BLOCKDIM" for f in rep_un["findings"]), rep_un)

    @unittest.skipUnless(_has_live_gpu(), "Requires live NVIDIA GPU + nvcc + nvdisasm")
    def test_02_audit_bbcfg_faial_sync_and_racecheck_live(self) -> None:
        with tempfile.TemporaryDirectory(prefix="gd_torture_gpu_") as td:
            tdp = Path(td)
            src = tdp / "torture9.cu"
            src.write_text(TORTURE_CUDA_SRC, encoding="utf-8")
            cubin = tdp / "torture9.cubin"
            nvcc = find_nvidia_bin_optional("nvcc")
            nvdisasm = find_nvidia_bin_optional("nvdisasm")
            assert nvcc and nvdisasm
            cr = subprocess.run([nvcc, "-cubin", "-O3", "-std=c++20", *nvcc_arch_flags("sm_89"), str(src), "-o", str(cubin)], text=True, capture_output=True, check=False)
            self.assertEqual(cr.returncode, 0, cr.stderr)

            # nvdisasm -bbcfg catches bad_no_syncwarp STS->LDS without BAR/WARPSYNC
            dr = subprocess.run([nvdisasm, "-bbcfg", str(cubin)], text=True, capture_output=True, check=False)
            self.assertEqual(dr.returncode, 0, dr.stderr)
            bb = inspect_bbcfg_sync_hazards(dr.stdout)
            self.assertTrue(bb["bad_no_syncwarp"]["sts_lds_no_bar"], bb.get("bad_no_syncwarp"))

            # audit --sync-check catches bad_named_bar_cnt via both sync-check and faial --mode sync
            nb_src = tdp / "nb_only.cu"
            nb_src.write_text(
                'extern "C" __global__ void bad_named_bar_cnt(int* o) {\n'
                '    if (threadIdx.x < 63) { asm volatile("bar.sync 1, 64;"); }\n'
                '    o[threadIdx.x] = threadIdx.x;\n'
                '}\n',
                encoding="utf-8",
            )
            aud = audit_binary_and_sources(None, [nb_src], run_sync=True, strict_warp=True, block_threads=128)
            self.assertFalse(aud["pure_int_gate_passed"], aud)
            self.assertGreaterEqual(aud["summary"]["sync_high_error_count"], 1, aud["sync_findings"])
            self.assertTrue(aud["faial_sync_results"], aud)
            self.assertFalse(aud["faial_sync_results"][0]["passed"], aud["faial_sync_results"])

            # Direct faial --mode sync catches divergent named barrier with Z3 counterexample
            fs = run_faial(nb_src, mode="sync", block_dim=128)
            self.assertFalse(fs["passed"], fs)
            self.assertEqual((fs.get("sync") or {}).get("verdict"), "DIVERGENT")

            # audit --binary <cubin> --src <cu> --sync-check auto-reads EIATTR_MAX_THREADS=100 from ELF
            u100_src = tdp / "u100.cu"
            u100_cubin = tdp / "u100.cubin"
            u100_src.write_text(
                'extern "C" __global__ void __launch_bounds__(100) k_u100(int* o) {\n'
                '    int w = threadIdx.x >> 5;\n'
                '    int v = threadIdx.x;\n'
                '    if (w == 0) v = __shfl_sync(0xFFFFFFFFu, v, 0);\n'
                '    o[threadIdx.x] = v;\n'
                '}\n',
                encoding="utf-8",
            )
            cr_u = subprocess.run([nvcc, "-cubin", "-O2", *nvcc_arch_flags("sm_89"), str(u100_src), "-o", str(u100_cubin)], text=True, capture_output=True, check=False)
            self.assertEqual(cr_u.returncode, 0, cr_u.stderr)
            aud_u = audit_binary_and_sources(u100_cubin, [u100_src], run_sync=True, strict_warp=True)
            self.assertFalse(aud_u["pure_int_gate_passed"], aud_u)
            self.assertTrue(any(f["rule"] == "WARP_UNALIGNED_BLOCKDIM" for f in aud_u["sync_findings"]), aud_u["sync_findings"])

            # Live compute-sanitizer racecheck --racecheck-report all catches bad_no_syncwarp
            rh_src = tdp / "race_no_syncwarp.cu"
            rh_bin = tdp / "race_no_syncwarp"
            rh_src.write_text(_RACE_HARNESS_SRC, encoding="utf-8")
            rc_c = subprocess.run([nvcc, "-O2", *nvcc_arch_flags("sm_89"), str(rh_src), "-o", str(rh_bin)], text=True, capture_output=True, check=False)
            self.assertEqual(rc_c.returncode, 0, rc_c.stderr)
            srep = run_sanitize([str(rh_bin)], tools=["racecheck"], timeout_secs=60)
            self.assertFalse(srep["passed"], srep)
            self.assertGreater(srep["tools"]["racecheck"]["warnings"] + srep["tools"]["racecheck"]["errors"], 0, srep)


if __name__ == "__main__":
    unittest.main()
