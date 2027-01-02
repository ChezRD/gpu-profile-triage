"""Unit & live-compiler tests for universal 4-SMSP reg_budget, 2-arg launch_bounds, 3 ptxas gates, and multi-rung auto-dispatch."""
from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from ..fixtures import load_fixture

SKILL_DIR = Path(__file__).resolve().parents[3]
SCRIPTS_DIR = SKILL_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from gpu_diag_lib.codegen_multirung import emit_multirung_bundle  # noqa: E402
from gpu_diag_lib.codegen_policy import (  # noqa: E402
    estimate_occupancy_breakdown,
    estimate_tile_min_regs,
    exact_max_regs_for_launch_bounds,
    min_ctas_for_reg_cap,
    rung_legal_max_ctas,
    snap_reg_cap_universal,
    synthesize_policies,
)
from gpu_diag_lib.codegen_tool import run_codegen  # noqa: E402
from gpu_diag_lib.ptxas_tool import (  # noqa: E402
    _SM_HW_CAPS,
    launch_bounds_implied_max_regs,
    nvcc_arch_flags,
    run_ptxas_matrix,
)

HAS_NVCC = bool(shutil.which("nvcc") and shutil.which("cuobjdump"))


class RegBudgetAndLaunchBoundsTests(unittest.TestCase):
    def test_01_exact_4smsp_launch_bounds_all_archs_and_blocks(self) -> None:
        """Exact 4-SMSP inverse formula matches hardware across sm_61..sm_121a and all block sizes (incl. 192t, 256t)."""
        expected = [
            ("sm_61", 256, 3, 80),
            ("sm_75", 256, 3, 80),
            ("sm_80", 256, 3, 80),
            ("sm_86", 256, 3, 80),
            ("sm_89", 256, 3, 80),
            ("sm_89", 256, 2, 128),
            ("sm_89", 256, 4, 64),
            ("sm_89", 256, 1, 255),
            ("sm_89", 128, 8, 64),
            ("sm_89", 128, 6, 80),
            ("sm_89", 128, 5, 96),
            ("sm_89", 128, 4, 128),
            # Non-power-of-2 block size: 192t x 3 = 18w -> ceil(18/4)=5w/SMSP -> 96r (naive 65536//576=112 is WRONG!)
            ("sm_89", 192, 3, 96),
            ("sm_90a", 256, 3, 80),
            ("sm_100a", 256, 3, 80),
            ("sm_120a", 256, 3, 80),
            ("sm_121a", 64, 12, 80),
            ("sm_75", 64, 16, 64),
        ]
        for arch, thr, ctas, exp_r in expected:
            got = exact_max_regs_for_launch_bounds(arch, thr, ctas, fallback_table=_SM_HW_CAPS)
            self.assertEqual(got, exp_r, f"Failed for ({arch}, {thr}, {ctas}): got {got} != {exp_r}")
            if exp_r <= 128:
                c_back = min_ctas_for_reg_cap(arch, thr, exp_r, fallback_table=_SM_HW_CAPS)
                self.assertEqual(
                    exact_max_regs_for_launch_bounds(arch, thr, c_back, fallback_table=_SM_HW_CAPS),
                    exp_r,
                    f"Round-trip mismatch for ({arch}, {thr}, {exp_r}) -> c={c_back}",
                )

        # Rung-wide legal CTA ceilings respect the strictest SM in each rung
        self.assertEqual(rung_legal_max_ctas(["sm_80", "sm_86", "sm_87", "sm_88"], 256, fallback_table=_SM_HW_CAPS), 6)
        self.assertEqual(rung_legal_max_ctas(["sm_80", "sm_86"], 64, fallback_table=_SM_HW_CAPS), 16)
        self.assertEqual(rung_legal_max_ctas(["sm_100a", "sm_103a", "sm_107a"], 64, fallback_table=_SM_HW_CAPS), 16)
        self.assertEqual(rung_legal_max_ctas(["sm_75"], 256, fallback_table=_SM_HW_CAPS), 4)

    def test_02_universal_dead_zone_and_smem_parity_across_archs(self) -> None:
        """Dead-zone elimination and SMEM<->Reg parity work universally on sm_75..sm_120a."""
        for arch in ("sm_75", "sm_80", "sm_86", "sm_89", "sm_90a", "sm_100a", "sm_120a"):
            # Explicit user_max_regs=104 @ 256t clamps down to 80r (3 CTA/SM) and eliminates 88..120 dead-zone
            r_clamped, lb_c, w1 = snap_reg_cap_universal(
                arch, 256, 104, smem_bytes=16384, user_max_regs=104, fallback_table=_SM_HW_CAPS
            )
            self.assertEqual(r_clamped, 80, f"{arch}: expected 80, got {r_clamped}")
            self.assertEqual(lb_c, 3, f"{arch}: expected min_ctas=3, got {lb_c}")
            self.assertTrue(any("dead-zone" in w for w in w1), w1)

            # Default (user_max_regs=None) at 96r @ 256t relaxes to 128r at identical 2 CTA/SM
            r_up, lb_up, w2 = snap_reg_cap_universal(
                arch, 256, 96, smem_bytes=16384, user_max_regs=None, fallback_table=_SM_HW_CAPS
            )
            self.assertEqual(r_up, 128, f"{arch}: expected 128, got {r_up}")
            self.assertEqual(lb_up, 2, f"{arch}: expected min_ctas=2, got {lb_up}")
            self.assertTrue(any("dead-zone" in w for w in w2), w2)

        # SMEM-parity: 37,120B on 100 KiB sm_89 caps at 2 CTA/SM -> default 80r relaxes to 128r;
        # on 164 KiB sm_80, 37,120B fits 4 CTA/SM -> 80r stays 80r (lb_ctas=3)!
        r_89, lb_89, w_89 = snap_reg_cap_universal("sm_89", 256, 80, smem_bytes=37120, user_max_regs=None, fallback_table=_SM_HW_CAPS)
        self.assertEqual((r_89, lb_89), (128, 2), w_89)
        self.assertTrue(any("SMEM-parity" in w for w in w_89), w_89)

        r_80, lb_80, _w_80 = snap_reg_cap_universal("sm_80", 256, 80, smem_bytes=37120, user_max_regs=None, fallback_table=_SM_HW_CAPS)
        self.assertEqual((r_80, lb_80), (80, 3))

        # Explicit --max-regs 80 with 37,120B on sm_89 respects 80r + lb_ctas=3 AND warns REG_SMEM_PARITY
        r_89_u, lb_89_u, w_89_u = snap_reg_cap_universal("sm_89", 256, 80, smem_bytes=37120, user_max_regs=80, fallback_table=_SM_HW_CAPS)
        self.assertEqual((r_89_u, lb_89_u), (80, 3))
        self.assertTrue(any("REG_SMEM_PARITY" in w for w in w_89_u), w_89_u)

    def test_03_tile_min_regs_floor_and_policy_tightening(self) -> None:
        """Closed-form Humming tile reg floor gates doomed 64x128 @ 80r dual-acc tiles and picks 64x64 @ 80r."""
        # Dual-acc 64x128 exceeds 80r; compact 64x64 fits <= 80r
        f_q3_wide = estimate_tile_min_regs({"bm": 64, "bn": 128, "threads": 256, "engine": "gguf_imma"}, quant="q3_k")
        f_q3_cmp = estimate_tile_min_regs({"bm": 64, "bn": 64, "threads": 256, "engine": "gguf_imma"}, quant="q3_k")
        self.assertGreater(f_q3_wide["r_floor"], 80)
        self.assertLessEqual(f_q3_cmp["r_floor"], 80)

        f_i4_wide = estimate_tile_min_regs({"bm": 64, "bn": 128, "threads": 256, "engine": "swapab", "group_m": 8}, quant="int4_g128")
        f_i4_cmp = estimate_tile_min_regs({"bm": 64, "bn": 64, "threads": 256, "engine": "swapab", "group_m": 1}, quant="int4_g128")
        self.assertGreater(f_i4_wide["r_floor"], 80)
        self.assertLessEqual(f_i4_cmp["r_floor"], 64)

        # Requesting --max-regs 80 on int4_g128 / q3_k / mxfp4 / nvfp4_qmma MUST emit 2-arg lb=(256,3), never 1-arg!
        for q, exp_bn in (("int4_g128", 64), ("q3_k", 64), ("mxfp4", 64), ("nvfp4_qmma", 64)):
            pl = synthesize_policies(op="imma", sm="sm_89", quant=q, max_regs=80)
            c0 = pl["candidates"][0]
            self.assertEqual(c0["bn"], exp_bn, f"{q}: expected bn={exp_bn}, got {c0}")
            self.assertEqual(c0["max_regs"], 80, f"{q}: {c0}")
            self.assertEqual(c0["min_ctas"], 3, f"{q}: {c0}")
            self.assertEqual(c0["launch_bounds_implied_regs"], 80, f"{q}: {c0}")
            self.assertFalse(c0["use_1arg_launch_bounds"], f"{q}: 1-arg launch_bounds bug returned!")

        # Split-K on int4_g128 automatically prioritizes compact BN=64
        pl_sk = synthesize_policies(op="imma", sm="sm_89", quant="int4_g128", split_k="auto", m_dim=32, n_dim=4096, k_dim=4096)
        self.assertEqual(pl_sk["candidates"][0]["bn"], 64)
        self.assertEqual(pl_sk["candidates"][0]["min_ctas"], 3)

        # launch_bounds_implied_max_regs uses exact 4-SMSP (192, 3 -> 96, NOT 112!)
        src_192 = '__global__ __launch_bounds__(192, 3) void k(int* x) { x[threadIdx.x] = 0; }\n'
        self.assertEqual(launch_bounds_implied_max_regs(src_192, "sm_89"), 96)

    def test_04_occupancy_breakdown_reg_smem_imbalance(self) -> None:
        """estimate_occupancy_breakdown accurately flags REG_SMEM_IMBALANCE."""
        bd = estimate_occupancy_breakdown("sm_89", regs=128, smem_bytes=16384, block_threads=256, fallback_table=_SM_HW_CAPS)
        self.assertEqual(bd["ctas_by_regs"], 2)
        self.assertEqual(bd["ctas_by_smem"], 5)
        self.assertTrue(bd["reg_smem_imbalanced"])
        self.assertEqual(bd["limiting_factor"], "regs")
        self.assertEqual(bd["next_tier_regs"], 80)

        # Balanced: 38 KiB SMEM caps at 2 CTA/SM, 128 regs = 2 CTA/SM -> NOT imbalanced!
        bd_bal = estimate_occupancy_breakdown("sm_89", regs=128, smem_bytes=38912, block_threads=256, fallback_table=_SM_HW_CAPS)
        self.assertEqual(bd_bal["ctas_by_regs"], 2)
        self.assertEqual(bd_bal["ctas_by_smem"], 2)
        self.assertFalse(bd_bal["reg_smem_imbalanced"])

    @unittest.skipUnless(HAS_NVCC, "Requires nvcc + cuobjdump")
    def test_05_live_ptxas_three_new_gates(self) -> None:
        """Live ptxas-matrix catches LAUNCH_BOUNDS_CAP_IGNORED, REG_SMEM_IMBALANCE, and ICACHE_UNROLL_BLOAT."""
        with tempfile.TemporaryDirectory(prefix="gd_ptx_3gates_") as td:
            td_p = Path(td)
            # 1. 1-arg __launch_bounds__(256) with heavy live state -> ptxas ignores -maxrregcount=64 -> LAUNCH_BOUNDS_CAP_IGNORED!
            heavy_1arg = td_p / "lb_ignored.cu"
            acc_decl = ", ".join(f"v{i} = in[tid + {i}]" for i in range(84))
            acc_ops = "\n".join(f"    v{i} = fmaf(v{i}, 1.0001f, v{(i + 1) % 84});" for i in range(84))
            acc_sum = " + ".join(f"v{i}" for i in range(84))
            heavy_1arg.write_text(
                'extern "C" __global__ __launch_bounds__(256) void k_lb_ign(const float* __restrict__ in, float* __restrict__ out, int n) {\n'
                "    int tid = blockIdx.x * 256 + threadIdx.x;\n"
                f"    float {acc_decl};\n"
                "    #pragma unroll 1\n"
                "    for (int it = 0; it < n; ++it) {\n"
                f"{acc_ops}\n"
                "    }\n"
                f"    out[tid] = {acc_sum};\n"
                "}\n",
                encoding="utf-8",
            )
            rep_ign = run_ptxas_matrix(heavy_1arg, archs=["sm_89"], max_regs=64, block_threads=256)
            self.assertFalse(rep_ign["passed"])
            r0 = rep_ign["rows"][0]
            self.assertTrue(
                any("LAUNCH_BOUNDS_CAP_IGNORED" in v and "__launch_bounds__(256, 4)" in v for v in r0["violations"]),
                r0["violations"],
            )

            # 2. REG_SMEM_IMBALANCE: same kernel compiled without max_regs -> regs > 64 while smem=0 -> ctas_reg < ctas_smem
            rep_imb = run_ptxas_matrix(heavy_1arg, archs=["sm_89"], block_threads=256)
            self.assertTrue(rep_imb["passed"])
            r1 = rep_imb["rows"][0]
            self.assertTrue(r1["reg_smem_imbalanced"], r1)
            self.assertTrue(any("REG_SMEM_IMBALANCE" in w for w in r1["occ_warnings"]), r1["occ_warnings"])

            # 3. ICACHE_UNROLL_BLOAT: kernel with > 3000 SASS insts (0 spills, <= 64 KB) triggers ICACHE_UNROLL_BLOAT
            bloat_cu = td_p / "icache_unroll.cu"
            body = "\n".join(f"    acc = fmaf(acc, s, {((i % 17) + 1) * 0.001:.4f}f);" for i in range(3200))
            bloat_cu.write_text(
                'extern "C" __global__ __launch_bounds__(128, 4) void k_unroll_bloat(const float* __restrict__ in, float* __restrict__ out, float s) {\n'
                "    int tid = blockIdx.x * 128 + threadIdx.x;\n"
                "    float acc = in[tid];\n"
                f"{body}\n"
                "    out[tid] = acc;\n"
                "}\n",
                encoding="utf-8",
            )
            rep_bloat = run_ptxas_matrix(bloat_cu, archs=["sm_89"], block_threads=128)
            self.assertTrue(rep_bloat["passed"], rep_bloat["failures"])
            rb = rep_bloat["rows"][0]
            self.assertGreater(rb["sass_inst_count"], 3000)
            self.assertLessEqual(rb["text_kb"], 64.0)
            self.assertTrue(
                any("ICACHE_UNROLL_BLOAT" in w for w in rb["icache_warnings"]),
                rb["icache_warnings"],
            )

    @unittest.skipUnless(HAS_NVCC, "Requires nvcc + cuobjdump")
    def test_06_live_codegen_tight_80r_kernels_and_multirung_auto_dispatch(self) -> None:
        """Live codegen hits <=80r / 0B spill / 3 CTA/SM (50% occ) on nvfp4_qmma, q3_k, mxfp4, int4_g128, and multirung emits launch specs + auto CMake."""
        with tempfile.TemporaryDirectory(prefix="gd_cg_tight_") as td:
            td_p = Path(td)
            for q, extra in (
                ("nvfp4_qmma", {}),
                ("q3_k", {"max_regs": 80}),
                ("mxfp4", {"max_regs": 80}),
                ("int4_g128", {"max_regs": 80}),
            ):
                cu = td_p / f"k_{q}.cu"
                rep = run_codegen(op="imma", sm="sm_89", quant=q, out_path=cu, verify=True, **extra)
                self.assertTrue(rep["passed"], f"{q} failed: {rep.get('attempts')}")
                sel = rep["selected_policy"]
                self.assertFalse(sel["use_1arg_launch_bounds"])
                self.assertEqual((sel["threads"], sel["min_ctas"]), (256, 3))
                self.assertIn("__launch_bounds__(gpu_triage_cg::", cu.read_text(encoding="utf-8"))
                self.assertIn("kMinCtas)", cu.read_text(encoding="utf-8"))
                match = [a for a in rep["attempts"] if a["candidate"] == sel["name"] and a["passed"]]
                ptx = match[-1]["ptxas"]
                self.assertLessEqual(ptx["regs"], 80, f"{q} regs={ptx['regs']}")
                self.assertEqual(ptx["stack_bytes"], 0)
                self.assertEqual(ptx["ctas_per_sm"], 3)
                self.assertEqual(ptx["occupancy_pct"], 50.0)

            # Multi-rung bundle emits cg_rung_for_sm + CgKernelLaunchSpec + CG_TARGET_RUNG=auto & compiles cleanly with g++ -Werror
            bdir = td_p / "bundle_all"
            man = emit_multirung_bundle(
                out_dir=bdir,
                rungs="all",
                fusion_level="L1",
                model_traits="act=swiglu,norm=rmsnorm",
                verify=False,
            )
            self.assertTrue(man["passed"])
            cmake_txt = (bdir / "CMakeLists.txt").read_text(encoding="utf-8")
            self.assertIn('if(CG_TARGET_RUNG STREQUAL "auto")', cmake_txt)
            disp_txt = (bdir / "common" / "dispatch.hpp").read_text(encoding="utf-8")
            self.assertIn("cg_rung_for_sm", disp_txt)
            self.assertIn("struct CgKernelLaunchSpec", disp_txt)
            for r, rm in man["rungs"].items():
                for ke in rm["kernels"]:
                    self.assertGreaterEqual(ke["min_ctas"], 1)
                    self.assertGreater(ke["launch_bounds_implied_regs"], 0)
                    cu_txt = (bdir / ke["path"]).read_text(encoding="utf-8")
                    self.assertIn("kMinCtas)", cu_txt, f"Missing 2-arg launch_bounds in {r}/{ke['role']}")

            cxx = shutil.which("g++") or shutil.which("c++")
            if cxx:
                hc = td_p / "chk_disp.cpp"
                he = td_p / "chk_disp"
                hc.write_text(
                    load_fixture("codegen/test_reg_budget_and_launch_bounds/test_06_live_codegen_tight_80r_kernels_and_multi.cu"),
                    encoding="utf-8",
                )
                rc = subprocess.run(
                    [cxx, "-std=c++20", "-Wall", "-Wextra", "-Werror", "-DCG_TARGET_RUNG_R2B_ADA=1",
                     "-I", str(bdir / "common"), str(hc), "-o", str(he)],
                    capture_output=True, text=True,
                    check=False,
                )
                self.assertEqual(rc.returncode, 0, f"dispatch.hpp host compile failed: {rc.stderr}")
                self.assertEqual(subprocess.run([str(he)], check=False).returncode, 0)

    @unittest.skipUnless(HAS_NVCC, "Requires nvcc + cuobjdump")
    def test_07_audit_binary_occupancy_and_kb_card_surfacing(self) -> None:
        """audit --binary checks 4-SMSP occupancy (OCCUPANCY_CLIFF_DROP / REG_SMEM_IMBALANCE) and surfaces the new KB card."""
        from gpu_diag_lib.audit_tool import audit_binary_and_sources

        with tempfile.TemporaryDirectory(prefix="gd_aud_occ_") as td:
            td_p = Path(td)
            cu_p = td_p / "k_occ_audit.cu"
            cubin_p = td_p / "k_occ_audit.cubin"
            acc_decl = ", ".join(f"v{i} = in[tid + {i}]" for i in range(84))
            acc_ops = "\n".join(f"    v{i} = fmaf(v{i}, 1.0001f, v{(i + 1) % 84});" for i in range(84))
            acc_sum = " + ".join(f"v{i}" for i in range(84))
            cu_p.write_text(
                'extern "C" __global__ __launch_bounds__(256, 2) void k_aud_occ_imbal(const float* __restrict__ in, float* __restrict__ out, int n) {\n'
                "    int tid = blockIdx.x * 256 + threadIdx.x;\n"
                f"    float {acc_decl};\n"
                "    #pragma unroll 1\n"
                "    for (int it = 0; it < n; ++it) {\n"
                f"{acc_ops}\n"
                "    }\n"
                f"    out[tid] = {acc_sum};\n"
                "}\n",
                encoding="utf-8",
            )
            nvcc = shutil.which("nvcc")
            assert nvcc is not None
            cr = subprocess.run(
                [nvcc, "-cubin", "-O3", "-std=c++20", *nvcc_arch_flags("sm_89"), str(cu_p), "-o", str(cubin_p)],
                capture_output=True, text=True,
                check=False,
            )
            self.assertEqual(cr.returncode, 0, cr.stderr)

            aud = audit_binary_and_sources(cubin_p, None)
            self.assertEqual(len(aud["binary_kernels"]), 1)
            bk = aud["binary_kernels"][0]
            self.assertEqual(bk["arch"], "sm_89")
            self.assertEqual(bk["block_threads"], 256)
            self.assertEqual(bk["threads_source"], "launch_bounds")
            self.assertGreater(bk["ctas_per_sm"], 0)
            self.assertGreater(bk["occupancy_pct"], 0.0)
            self.assertTrue(aud["occupancy_warnings"], f"Expected occupancy warning on {bk}")
            self.assertEqual(aud["summary"]["occupancy_warning_count"], len(aud["occupancy_warnings"]))
            win_ids = [
                (g.get("win") or {}).get("id")
                for g in (aud.get("kb_guidance") or [])
            ]
            self.assertIn(
                "occupancy-targets-by-kernel-class-same-tile-reg-cap-vs-tile-shrink",
                win_ids,
                aud.get("kb_guidance"),
            )


if __name__ == "__main__":
    unittest.main()
