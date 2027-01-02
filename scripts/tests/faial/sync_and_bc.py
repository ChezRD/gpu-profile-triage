"""Tier1/Tier2 sync-check, exact BC/UA, launch_bounds, and memcpy tests."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

from ..fixtures import load_fixture
from ..helpers import DIAG, _docker_daemon_ok, run_diag


class FaialSyncAndBcMixin:
    def test_82_tier1_sync_hygiene_and_guard_rules(self) -> None:
        """Tier 1 SYNC-01..07 guards in hygiene_tool.py and expanded async/grid sync trigger in agy_triage_guard.py."""
        from gpu_diag_lib import hygiene_tool

        bad_cu = self.td / "sync_bad.cu"
        bad_cu.write_text(
            load_fixture("faial/sync_and_bc/test_82_tier1_sync_hygiene_and_guard_rules.cu"),
            encoding="utf-8",
        )
        rep_bad = hygiene_tool.run_hygiene([bad_cu], check_duplicates=False, check_dead_helpers=False)
        self.assertFalse(rep_bad["passed"])
        rules = {v["rule"] for v in rep_bad["violations"]}
        for expected_rule in (
            "SYNC-01_INLINE_PTX_NO_VOLATILE_OR_MEM_CLOBBER",
            "SYNC-02_LEGACY_UNSYNCED_WARP_OP",
            "SYNC-03_ACTIVEMASK_IN_COLLECTIVE",
            "SYNC-04_NAMED_BAR_COUNT_EXCEEDS_CTA",
            "SYNC-05_MBARRIER_TRY_WAIT_NO_LOOP",
            "SYNC-06_VOLATILE_FLAG_SPIN",
            "SYNC-07_GRID_SYNC_WITHOUT_COOP_CHECK",
        ):
            self.assertIn(expected_rule, rules, f"Missing expected sync rule {expected_rule}; got {sorted(rules)}")

        # Also verify sync_tool IR warp-uniformity soundness fixes (lshr \b%, ule 32 vs 31, warp+lane taint)
        from gpu_diag_lib import sync_tool
        defs = {
            "%tid": "call i32 @llvm.nvvm.read.ptx.sreg.tid.x()",
            "%lane": "and i32 %tid, 31",
            "%w": "lshr i32 %tid, 5",
            "%w_bad": "add i32 %w, %lane",
            "%c_bad32": "icmp ule i32 %tid, 32",
            "%c_ok31": "icmp ule i32 %tid, 31",
        }
        div_vals = {"%tid", "%lane", "%w", "%w_bad", "%c_bad32", "%c_ok31"}
        t_regs, w_regs = sync_tool._build_warp_uniform_sets(defs, div_vals)
        self.assertIn("%w", w_regs, "lshr i32 %tid, 5 must be recognized as warp-uniform")
        self.assertNotIn("%w_bad", w_regs, "warp + lane must NOT be classified warp-uniform")
        self.assertFalse(sync_tool._is_branch_warp_uniform("br i1 %c_bad32, label %t, label %f", defs, div_vals, t_regs, w_regs))
        self.assertTrue(sync_tool._is_branch_warp_uniform("br i1 %c_ok31, label %t, label %f", defs, div_vals, t_regs, w_regs))

        good_cu = self.td / "sync_good.cu"
        good_cu.write_text(
            load_fixture("faial/sync_and_bc/test_82_tier1_sync_hygiene_and_guard_rules_02.cu"),
            encoding="utf-8",
        )
        rep_good = hygiene_tool.run_hygiene([good_cu], check_duplicates=False, check_dead_helpers=False)
        self.assertTrue(rep_good["passed"], f"Clean sync file failed hygiene: {rep_good['violations']}")
        self.assertEqual(rep_good["summary"]["sync_hazards"], 0, rep_good["violations"])

        # Expanded agy_triage_guard.py trigger: async/fence file WITHOUT __shared__ still triggers sync guard
        import agy_triage_guard

        async_only = self.td / "fence_only.cu"
        async_only.write_text("__global__ void k(int* a) { a[0] = 1; __threadfence(); }\n", encoding="utf-8")
        self.assertTrue(agy_triage_guard._file_has_shared_and_sync(str(async_only)))
        plain_only = self.td / "plain_only.cu"
        plain_only.write_text("__global__ void k(int* a) { a[threadIdx.x] = 1; }\n", encoding="utf-8")
        self.assertFalse(agy_triage_guard._file_has_shared_and_sync(str(plain_only)))

    def test_83_tier2_llvm_uniformity_sync_check(self) -> None:
        """Tier 2 `gpu_diag.py sync-check` (Clang LLVM SSA CFG) catches CTA divergence & early return with 0 FP on warp-uniform shfl and switch-unreachable loops."""
        if not shutil.which("clang"):
            self.skipTest("clang unavailable for LLVM SSA sync-check test")
        cu = self.td / "sync_unif_cases.cu"
        cu.write_text(
            load_fixture("faial/sync_and_bc/test_83_tier2_llvm_uniformity_sync_check.cu"),
            encoding="utf-8",
        )
        out_j = self.td / "diag_sync.json"
        r = run_diag("sync-check", str(cu), "--out", str(out_j), check=False)
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        d = json.loads(out_j.read_text(encoding="utf-8"))
        self.assertFalse(d["passed"])
        self.assertEqual(d["cta_barrier_divergence_count"], 2, d["findings"])
        by_fn = {f["function"].split("(")[0]: f for f in d["functions"]}
        self.assertEqual(by_fn["k_ok"]["cta_barrier_divergences"], 0)
        self.assertEqual(by_fn["k_uniform_loop_with_div_if_ok"]["cta_barrier_divergences"], 0)
        self.assertEqual(by_fn["k_div_branch"]["cta_barrier_divergences"], 1)
        self.assertEqual(by_fn["k_early_ret"]["cta_barrier_divergences"], 1)
        self.assertEqual(by_fn["k_warp_uniform_shfl_ok"]["cta_barrier_divergences"], 0)
        self.assertEqual(by_fn["k_warp_uniform_shfl_ok"]["warp_collective_warnings"], 0)
        self.assertEqual(by_fn["k_shfl_nonuniform_warn"]["warp_collective_warnings"], 1)

        # Clean kernels pass with exit 0; `--strict-warp` fails on k_shfl_nonuniform_warn
        r_ok = run_diag("sync-check", str(cu), "--kernel", "k_ok|k_warp_uniform_shfl_ok|k_uniform_loop_with_div_if_ok")
        self.assertEqual(r_ok.returncode, 0, r_ok.stdout + r_ok.stderr)
        r_sw = run_diag("sync-check", str(cu), "--kernel", "k_shfl_nonuniform_warn", "--strict-warp", check=False)
        self.assertEqual(r_sw.returncode, 1, r_sw.stdout + r_sw.stderr)
        r_show = run_diag("show", str(out_j), "--full")
        self.assertEqual(r_show.returncode, 0, r_show.stdout + r_show.stderr)
        self.assertIn("BARRIER_DIVERGENCE_CTA", r_show.stdout)

    def test_85_faial_exact_bc_ua_vector_smem_cidd_and_exit2(self) -> None:
        """Faial catches exact BC>0 and UA>=2x over-fetch via EXIT 2 (and exit 1 under --strict-cost),
        models pure 16B/8B uint4/uint2 SMEM at hardware quarter/half-warp width (0 false BC), avoids P13
        data-dependent LUT/--popc double-fail, and emits loop-carried mutable-state CIDD hint."""
        from gpu_diag_lib.docker_tool import docker_daemon_ready
        if not docker_daemon_ready()[0]:
            self.skipTest("Docker daemon unavailable")

        # 1. Pure uint4 (16B) linear SMEM -> hardware quarter-warp (--warp-size 8) => BC=0, exit 0 even with --strict-cost!
        #    Real uint4 column conflict -> STILL caught at quarter-warp width (cost=14, exit 2 / --strict-cost exit 1)!
        cu_u4 = self.td / "k_u4_smem.cu"
        cu_u4.write_text(
            load_fixture("faial/sync_and_bc/test_85_faial_exact_bc_ua_vector_smem_cidd_and_e.cu"),
            encoding="utf-8",
        )
        out_u4_ok = self.td / "u4_ok.json"
        r_u4_ok = run_diag(
            "faial", str(cu_u4), "--mode", "all", "-b", "128", "--kernel", "k_u4_clean", "--strict-cost",
            "--out", str(out_u4_ok), check=False,
        )
        self.assertEqual(r_u4_ok.returncode, 0, r_u4_ok.stdout + r_u4_ok.stderr)
        d_u4_ok = json.loads(out_u4_ok.read_text(encoding="utf-8"))
        self.assertEqual(d_u4_ok["cost"]["bc"]["max_numeric_cost"], 0, d_u4_ok["cost"]["bc"])
        self.assertEqual(d_u4_ok["cost"]["bc"]["kernels"][0].get("hardware_warp_size"), 8)

        r_u4_bad = run_diag(
            "faial", str(cu_u4), "--mode", "bc", "-b", "128", "--kernel", "k_u4_conflict", check=False,
        )
        self.assertEqual(r_u4_bad.returncode, 2, r_u4_bad.stdout + r_u4_bad.stderr)
        self.assertIn("FAIAL_COST_BC_NONZERO", r_u4_bad.stdout)

        # 2. 32x uncoalesced global access -> EXIT 2 [FAIAL_COST_WARNINGS] by default, EXIT 1 with --strict-cost,
        #    while coalesced uint4/int/uint16 stay EXIT 0.
        cu_ua = self.td / "k_ua_gate.cu"
        cu_ua.write_text(
            "#include <cuda_runtime.h>\n"
            "__global__ void k_coal(const int* in, int* out) { int t = threadIdx.x; out[t] = in[t]; }\n"
            "__global__ void k_strided32(const int* in, int* out) { int t = threadIdx.x; out[t * 32] = in[t * 32]; }\n",
            encoding="utf-8",
        )
        r_coal = run_diag("faial", str(cu_ua), "--mode", "ua", "-b", "32", "--kernel", "k_coal", "--strict-cost", check=False)
        self.assertEqual(r_coal.returncode, 0, r_coal.stdout + r_coal.stderr)

        out_ua = self.td / "ua_bad.json"
        r_ua2 = run_diag("faial", str(cu_ua), "--mode", "ua", "-b", "32", "--kernel", "k_strided32", "--out", str(out_ua), check=False)
        self.assertEqual(r_ua2.returncode, 2, r_ua2.stdout + r_ua2.stderr)
        self.assertIn("FAIAL_COST_UA_UNCOALESCED", r_ua2.stdout)
        self.assertIn("EXIT 2 [FAIAL_COST_WARNINGS]", r_ua2.stdout)
        d_ua = json.loads(out_ua.read_text(encoding="utf-8"))
        self.assertEqual(d_ua["cost"]["ua"]["verdict"], "WARN_UNCOALESCED")
        self.assertGreaterEqual(d_ua["cost"]["ua"]["uncoalesced_kernels"][0]["overfetch_ratio"], 7.5)

        r_ua_strict = run_diag("faial", str(cu_ua), "--mode", "ua", "-b", "32", "--kernel", "k_strided32", "--strict-cost", check=False)
        self.assertEqual(r_ua_strict.returncode, 1, r_ua_strict.stdout + r_ua_strict.stderr)

        # 3. Data-dependent LUT read (`unknown read: in`, approximate_index=1, placeholder 31) MUST NOT false-fail
        #    even under --strict-cost (downgraded to [NOTE] -> verify via ncu sass-conflicts).
        cu_lut = self.td / "k_lut_approx.cu"
        cu_lut.write_text(
            load_fixture("faial/sync_and_bc/test_85_faial_exact_bc_ua_vector_smem_cidd_and_e_02.cu"),
            encoding="utf-8",
        )
        r_lut = run_diag("faial", str(cu_lut), "--mode", "all", "-b", "128", "--strict-cost", check=False)
        self.assertEqual(r_lut.returncode, 0, r_lut.stdout + r_lut.stderr)

        # 4. Loop-carried mutable ping-pong `cur = nxt` triggers loop-carried CIDD hint (not __ballot_sync hint).
        cu_mut = self.td / "k_mut_cur.cu"
        cu_mut.write_text(
            load_fixture("faial/sync_and_bc/test_85_faial_exact_bc_ua_vector_smem_cidd_and_e_03.cu"),
            encoding="utf-8",
        )
        r_mut = run_diag("faial", str(cu_mut), "--mode", "drf", "-b", "128", check=False)
        self.assertEqual(r_mut.returncode, 1, r_mut.stdout + r_mut.stderr)
        self.assertIn("loop-carried mutable state", r_mut.stdout)
        self.assertIn("step & 1", r_mut.stdout)

    def test_86_faial_launch_bounds_auto_clamp_and_mixed_reverify(self) -> None:
        """Faial reads __launch_bounds__(N) from source to avoid impossible tid>=N ghost races while still catching real races at -b N."""
        from gpu_diag_lib.docker_tool import docker_daemon_ready
        if not docker_daemon_ready()[0]:
            self.skipTest("Docker daemon unavailable")

        # Mixed-launch-bounds file: k_warp32 has __launch_bounds__(32) and indexes by `tid & 31`
        # (ghost race t1=32 vs t2=0 if run at -b 128, but 100% DRF at -b 32); k_cta128 runs at 128.
        cu_mix = self.td / "k_mixed_lb.cu"
        cu_mix.write_text(
            load_fixture("faial/sync_and_bc/test_86_faial_launch_bounds_auto_clamp_and_mixed.cu"),
            encoding="utf-8",
        )
        # 1) Single-kernel isolation with -b 128 auto-clamps to -b 32
        out_single = self.td / "lb_single.json"
        r_single = run_diag(
            "faial", str(cu_mix), "--mode", "all", "-b", "128", "--kernel", "k_warp32_ok", "--out", str(out_single), check=False,
        )
        self.assertEqual(r_single.returncode, 0, r_single.stdout + r_single.stderr)
        d_single = json.loads(out_single.read_text(encoding="utf-8"))
        self.assertTrue(any("Launch-bounds clamp" in n and "32" in n for n in d_single["notes"]), d_single["notes"])

        # 2) Full mixed-launch-bounds file with -b 128 re-verifies k_warp32_ok at -b 32 and PASSES
        out_mix = self.td / "lb_mix.json"
        r_mix = run_diag("faial", str(cu_mix), "--mode", "drf", "-b", "128", "--out", str(out_mix), check=False)
        self.assertEqual(r_mix.returncode, 0, r_mix.stdout + r_mix.stderr)
        d_mix = json.loads(out_mix.read_text(encoding="utf-8"))
        self.assertTrue(any("Launch-bounds re-verify" in n and "k_warp32_ok" in n for n in d_mix["notes"]), d_mix["notes"])

        # 3) A REAL race inside a __launch_bounds__(32) kernel MUST STILL FAIL CLOSED at -b 128!
        cu_real = self.td / "k_lb32_real_race.cu"
        cu_real.write_text(
            "#include <cuda_runtime.h>\n"
            "__global__ __launch_bounds__(32) void k_warp32_racy(const int* in, int* out) {\n"
            "    int lane = threadIdx.x & 15;\n"
            "    out[lane] = in[threadIdx.x];\n"
            "}\n",
            encoding="utf-8",
        )
        r_real = run_diag("faial", str(cu_real), "--mode", "drf", "-b", "128", check=False)
        self.assertEqual(r_real.returncode, 1, f"Real race inside __launch_bounds__(32) MUST fail closed!\n{r_real.stdout}")
        self.assertIn("FAIAL_DRF_RACE", r_real.stdout)

    def test_94_faial_scalar_math_builtin_memcpy_and_qualified_kernel_filter(self) -> None:
        """Faial AST lowering must handle scalar fmaxf(sm[w]) & local-register __builtin_memcpy without
        undefined-kernel rejections, match namespace-qualified `--kernel ns::sub::k_name`, and STILL
        catch real data races inside `fmaxf` arguments (soundness check)."""
        from gpu_diag_lib.docker_tool import docker_daemon_ready
        if not docker_daemon_ready()[0]:
            self.skipTest("Docker daemon unavailable")

        cu = self.td / "k_math_memcpy_ns.cu"
        cu.write_text(
            load_fixture("faial/sync_and_bc/test_94_faial_scalar_math_builtin_memcpy_and_qua.cu"),
            encoding="utf-8",
        )
        # 1) Namespace-qualified `--kernel outer::inner::k_clean_math` passes DRF + BC + UA (`kernels=1`)
        out_ok = self.td / "faial_94_ok.json"
        r_ok = run_diag(
            "faial", str(cu), "--mode", "all", "-b", "128",
            "--kernel", "outer::inner::k_clean_math", "--out", str(out_ok), check=False,
        )
        self.assertEqual(r_ok.returncode, 0, r_ok.stdout + r_ok.stderr)
        d_ok = json.loads(out_ok.read_text(encoding="utf-8"))
        self.assertEqual(len(d_ok["kernels_analyzed"]), 1, d_ok["kernels_analyzed"])

        # 2) Soundness: real race inside `fmaxf(sm[tid], sm[tid ^ 1])` MUST still fail with FAIAL_DRF_RACE
        r_race = run_diag(
            "faial", str(cu), "--mode", "drf", "-b", "128",
            "--kernel", "outer::inner::k_racy_fmaxf", check=False,
        )
        self.assertEqual(r_race.returncode, 1, f"Real race inside fmaxf MUST fail closed!\n{r_race.stdout}")
        self.assertIn("FAIAL_DRF_RACE", r_race.stdout)

    def test_96_faial_reinterpreted_uint4_cast_smem_exact_zero_and_real_conflict(self) -> None:
        """A kernel declaring `__shared__ uint32_t` and writing via `reinterpret_cast<uint4*>`
        at stride-12 uint4 (48 words) executes conflict-free in 8-lane quarter-warps (`cost == 0`
        natively via `Access.extent_bytes`), while a true `float4` +8-float padding trap reports
        exact `cost == 8` and an `extern __shared__ uint8_t` stride-8 `uint4*` reports exact `56`."""
        from gpu_diag_lib.docker_tool import docker_daemon_ready
        if not docker_daemon_ready()[0]:
            self.skipTest("Docker daemon unavailable")

        cu = self.td / "k_u4_cast_smem.cu"
        cu.write_text(
            load_fixture("faial/sync_and_bc/test_96_faial_reinterpreted_uint4_cast_smem_exac.cu"),
            encoding="utf-8",
        )
        out_j = self.td / "faial_96.json"
        r = run_diag(
            "faial", str(cu), "--mode", "bc", "-b", "32", "--kernel", "k_u4_cast_stride12",
            "--out", str(out_j), check=False,
        )
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        d = json.loads(out_j.read_text(encoding="utf-8"))
        self.assertEqual(d["cost"]["bc"]["max_numeric_cost"], 0, d["cost"]["bc"])
        accs = d["cost"]["bc"]["kernels"][0].get("accesses") or []
        self.assertTrue(any(a.get("access_bytes") == 16 and a.get("cost") == 0 for a in accs), accs)

        cu_trap = self.td / "k_f4_pad8_trap.cu"
        cu_trap.write_text(
            load_fixture("faial/sync_and_bc/test_96_faial_reinterpreted_uint4_cast_smem_exac_02.cu"),
            encoding="utf-8",
        )
        out_trap = self.td / "faial_96_trap.json"
        r_trap = run_diag("faial", str(cu_trap), "--mode", "bc", "-b", "32", "--out", str(out_trap), check=False)
        self.assertEqual(r_trap.returncode, 2, r_trap.stdout + r_trap.stderr)
        d_trap = json.loads(out_trap.read_text(encoding="utf-8"))
        self.assertEqual(d_trap["cost"]["bc"]["max_numeric_cost"], 8, d_trap["cost"]["bc"])
        self.assertIn("sm@", r_trap.stdout)
        self.assertIn("16B)=4", r_trap.stdout)

    @unittest.skipUnless(_docker_daemon_ok(), "Docker daemon required for live Faial E2E")
    def test_97_faial_builtin_memcpy_shared_race_rejected_while_local_scalar_bitcast_passes(self) -> None:
        cu_race = self.td / "memcpy_shared_race.cu"
        cu_race.write_text(
            load_fixture("faial/sync_and_bc/test_97_faial_builtin_memcpy_shared_race_rejecte.cu"),
            encoding="utf-8",
        )
        r_race = run_diag("faial", str(cu_race), "--mode", "drf", "-b", "128", check=False)
        self.assertNotEqual(
            r_race.returncode,
            0,
            msg=f"Racy __shared__ __builtin_memcpy falsely passed DRF!\n{r_race.stdout}\n{r_race.stderr}",
        )
        self.assertIn("__builtin_memcpy", r_race.stdout, msg=r_race.stdout + r_race.stderr)

        cu_ok = self.td / "memcpy_local_bitcast.cu"
        cu_ok.write_text(
            load_fixture("faial/sync_and_bc/test_97_faial_builtin_memcpy_shared_race_rejecte_02.cu"),
            encoding="utf-8",
        )
        r_ok = run_diag("faial", str(cu_ok), "--mode", "drf", "-b", "128", check=False)
        self.assertEqual(r_ok.returncode, 0, msg=r_ok.stdout + r_ok.stderr)
        self.assertIn("DRF: PASS", r_ok.stdout)

    @unittest.skipUnless(_docker_daemon_ok(), "Docker daemon required for live Faial E2E")
    def test_98_faial_multi_kernel_nonparam_warning_does_not_mask_sibling_exact_bc(self) -> None:
        cu = self.td / "multi_k_sibling_bc.cu"
        cu.write_text(
            load_fixture("faial/sync_and_bc/test_98_faial_multi_kernel_nonparam_warning_does.cu"),
            encoding="utf-8",
        )
        out_json = self.td / "multi_k_bc.json"
        res = run_diag("faial", str(cu), "--mode", "bc", "-b", "32", "--out", str(out_json), check=False)
        self.assertEqual(res.returncode, 2, msg=f"Expected EXIT 2 [FAIAL_COST_WARNINGS] on k_exact_bc16:\n{res.stdout}\n{res.stderr}")
        doc = json.loads(out_json.read_text(encoding="utf-8"))
        self.assertTrue(
            any("k_exact_bc16" in w and "FAIAL_COST_BC_NONZERO" in w for w in (doc.get("cost_warnings") or [])),
            msg=f"Sibling unmodeled warning masked k_exact_bc16 exact BC! doc={json.dumps(doc.get('cost', {}).get('bc', {}), indent=2)}",
        )

    def test_99_faial_custom_unpatched_image_omits_patched_only_cli_flags(self) -> None:
        sys.path.insert(0, str(DIAG.parent))
        from gpu_diag_lib import faial_tool

        cu = self.td / "custom_img.cu"
        cu.write_text("__global__ void k(int* a) { a[threadIdx.x] = 1; }\n", encoding="utf-8")
        seen_cmds: list[tuple[str, list[str]]] = []

        class _FakeSession:
            image = "registry.gitlab.com/umb-svl/faial/faial-tools:latest"
            is_managed_image = False

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return None

            def meta(self):
                return {"target": "faial", "image": self.image, "reuse_mode": "none", "container_id": None, "container_reused": False, "is_managed_image": False}

        def _fake_run(sess, prog, args, *, timeout=45, env=None):
            bname = Path(prog).name
            seen_cmds.append((bname, list(args)))
            if bname == "cu-to-json":
                return subprocess.CompletedProcess([prog, *args], 0, json.dumps({"kind": "TranslationUnitDecl", "inner": []}), "")
            return subprocess.CompletedProcess([prog, *args], 0, json.dumps({"kernels": [{"kernel_name": "k", "status": "drf", "total_cost": "0"}]}), "")

        with (
            mock.patch.object(faial_tool, "acquire_docker_session", return_value=_FakeSession()),
            mock.patch.object(faial_tool, "run_in_docker_session", side_effect=_fake_run),
        ):
            faial_tool.run_faial(cu, mode="all", image="registry.gitlab.com/umb-svl/faial/faial-tools:latest")

        drf_args = next(a for b, a in seen_cmds if b == "faial-drf")
        cost_args = next(a for b, a in seen_cmds if b == "faial-cost")
        self.assertNotIn("--allow-ro-indirect-ptrs", drf_args)
        self.assertNotIn("--allow-ro-indirect-ptrs", cost_args)
        self.assertNotIn("--ignore-warp-ops", cost_args)
