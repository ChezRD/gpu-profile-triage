"""Round 6 F2.1 tests: pure-INT ue8m7_to_row_i8 bridge kernel & pipeline_graph edge closure."""
from __future__ import annotations

import json
import re
import shutil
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

from gpu_diag_lib.codegen_bundle_gate import extract_global_c_abi, verify_bundle  # noqa: E402
from gpu_diag_lib.codegen_multirung import emit_multirung_bundle  # noqa: E402
from gpu_diag_lib.codegen_policy import synthesize_policies  # noqa: E402
from gpu_diag_lib.codegen_tool import run_codegen  # noqa: E402
from gpu_diag_lib.cuda_caps import probe_live_cuda_device  # noqa: E402
from gpu_diag_lib.ptxas_tool import nvcc_arch_flags  # noqa: E402

ALL_9_ARCHS = "sm_61,sm_70,sm_75,sm_80,sm_86,sm_89,sm_90a,sm_100a,sm_120a"
ALL_11_PROFILES = (
    "llm_dense",
    "llm_speculative",
    "llm_mla",
    "llm_hybrid_gdn",
    "llm_moe",
    "train_full",
    "vlm",
    "autonomous_ring",
    "repack",
    "llm_frontier",
    "llm_diffusion",
)


def _edge_roles(pg: dict) -> set[str]:
    out: set[str] = set()
    for e in pg.get("edges") or []:
        out.add(str(e["from_role"]))
        out.add(str(e["to_role"]))
    return out


class R6Ue8m7BridgeAndGraphF2Tests(unittest.TestCase):
    def test_01_ue8m7_to_row_i8_static_gates_all_9_rungs_and_regime(self) -> None:
        plan = synthesize_policies(
            op="norm_quant",
            epilogue="ue8m7_to_row_i8",
            io_dtype="i8_ue8m7",
            sm="sm_89",
            k_dim=256,
            m_dim=16,
            max_candidates=4,
        )
        cands = plan.get("candidates") or []
        self.assertGreaterEqual(len(cands), 2, f"Expected >=2 regime variants, got {cands}")
        cfgs = {(c["threads"], c["max_regs"], c["min_ctas"]) for c in cands}
        self.assertGreaterEqual(len(cfgs), 2, f"Expected >=2 orthogonal configs, got {cands}")

        with tempfile.TemporaryDirectory(prefix="f21_bridge_s_") as td:
            root = Path(td)
            cu_p = root / "ue8m7_to_row_i8.cu"
            man = run_codegen(
                op="norm_quant",
                epilogue="ue8m7_to_row_i8",
                io_dtype="i8_ue8m7",
                sm="sm_89",
                k_dim=256,
                m_dim=16,
                out_path=cu_p,
                verify=True,
            )
            self.assertTrue(man.get("passed"), f"codegen verify failed:\n{json.dumps(man, indent=2)}")
            cu_txt = cu_p.read_text(encoding="utf-8")
            kname = str(man["kernel_name"])
            abi = extract_global_c_abi(cu_txt, kname)
            self.assertIsNotNone(abi, f"Missing ABI for {kname}")
            pnames = [p["name"] for p in (abi or [])]
            self.assertEqual(
                pnames,
                ["x_q_in", "x_scales_in", "y_q_u32", "y_scale", "y_sum", "n_rows", "d_dim"],
            )
            self.assertNotIn("#if __CUDA_ARCH__", cu_txt)

            hyg_out = root / "hyg.json"
            hyg = subprocess.run(
                [sys.executable, str(GPU_DIAG), "hygiene", str(cu_p), "--strict", "--out", str(hyg_out)],
                capture_output=True, text=True, check=False, timeout=60,
            )
            self.assertEqual(hyg.returncode, 0, f"hygiene failed:\n{hyg.stdout}\n{hyg.stderr}")
            hdata = json.loads(hyg_out.read_text(encoding="utf-8"))
            self.assertEqual(hdata["summary"]["dead_helper_count"], 0, hdata["dead_helpers"])
            self.assertEqual(hdata["summary"]["duplicate_clones"], 0, hdata["duplicates"])
            self.assertEqual(hdata["summary"]["fp_mat_errors"], 0, hdata["violations"])

            aud = subprocess.run(
                [sys.executable, str(GPU_DIAG), "audit", "--src", str(cu_p), "--strict-int"],
                capture_output=True, text=True, check=False, timeout=60,
            )
            self.assertEqual(aud.returncode, 0, f"audit --strict-int failed:\n{aud.stdout}\n{aud.stderr}")

            fai = subprocess.run(
                [
                    sys.executable, str(GPU_DIAG), "faial", str(cu_p),
                    "--mode", "all", "--strict-cost", "-b", str(int(man["selected_policy"]["threads"])),
                    "-p", "n_rows=16", "-p", "d_dim=256",
                ],
                capture_output=True, text=True, check=False, timeout=180,
            )
            self.assertEqual(fai.returncode, 0, f"faial failed:\n{fai.stdout}\n{fai.stderr}")

            # Verify per-rung target emission (no #if __CUDA_ARCH__) across ALL 9 rungs (0B stack, 0 spills).
            for arch in ALL_9_ARCHS.split(","):
                arch_cu = root / f"ue8m7_to_row_i8_{arch}.cu"
                arch_man = run_codegen(
                    op="norm_quant",
                    epilogue="ue8m7_to_row_i8",
                    io_dtype="i8_ue8m7",
                    sm=arch,
                    k_dim=256,
                    m_dim=16,
                    out_path=arch_cu,
                    verify=False,
                )
                self.assertTrue(arch_man.get("passed"), f"codegen failed for {arch}")
                self.assertNotIn("#if __CUDA_ARCH__", arch_cu.read_text(encoding="utf-8"))
                ptx = subprocess.run(
                    [sys.executable, str(GPU_DIAG), "ptxas-matrix", str(arch_cu), "--archs", arch, "--max-regs", "64"],
                    capture_output=True, text=True, check=False, timeout=180,
                )
                self.assertEqual(ptx.returncode, 0, f"ptxas-matrix failed ({arch}):\n{ptx.stdout}\n{ptx.stderr}")
                self.assertIn(arch, ptx.stdout, f"Missing arch {arch} in ptxas-matrix output:\n{ptx.stdout}")
                norm_out = ptx.stdout.replace(" ", "").lower()
                self.assertNotIn("stk=", norm_out.replace("stk=0b", ""), f"Non-zero stack ({arch}):\n{ptx.stdout}")

    def test_02_ue8m7_to_row_i8_live_rtx4060ti_fp64_parity_ysum_and_nullptr(self) -> None:
        # M1: exact FP64 parity (cos >= 0.9999), exact int32 y_sum equality, y_sum == nullptr safety, 4x sanitize.
        dev = probe_live_cuda_device()
        nvcc = shutil.which("nvcc")
        if dev is None or int(dev.get("sm_num") or 0) < 89 or not nvcc:
            self.skipTest("Requires live sm_89+ GPU and nvcc")

        with tempfile.TemporaryDirectory(prefix="f21_bridge_gpu_") as td:
            root = Path(td)
            cu_p = root / "bridge.cu"
            bench_p = root / "bridge_bench.cu"
            exe_p = root / "bridge_bench"
            man = run_codegen(
                op="norm_quant",
                epilogue="ue8m7_to_row_i8",
                io_dtype="i8_ue8m7",
                sm="sm_89",
                k_dim=512,
                m_dim=16,
                out_path=cu_p,
                emit_bench_path=bench_p,
                verify=False,
            )
            self.assertTrue(man.get("passed"))
            cc = subprocess.run(
                [nvcc, "-O3", "-std=c++20", *nvcc_arch_flags("sm_89"), "-I", str(root), str(bench_p), "-o", str(exe_p)],
                capture_output=True, text=True, check=False, timeout=120,
            )
            self.assertEqual(cc.returncode, 0, f"nvcc bench failed:\n{cc.stderr}")
            run_ok = subprocess.run([str(exe_p)], capture_output=True, text=True, check=False, timeout=60)
            self.assertEqual(run_ok.returncode, 0, f"parity failed:\n{run_ok.stdout}\n{run_ok.stderr}")
            self.assertIn("PARITY: PASS", run_ok.stdout)
            m_cos = re.search(r"cos=([0-9.]+)", run_ok.stdout)
            self.assertIsNotNone(m_cos, run_ok.stdout)
            self.assertGreaterEqual(float(m_cos.group(1)), 0.9999, run_ok.stdout)
            self.assertIn("sum_diff=0", run_ok.stdout)

            run_pf = subprocess.run([str(exe_p), "--plant-fault"], capture_output=True, text=True, check=False, timeout=60)
            self.assertEqual(run_pf.returncode, 2, f"--plant-fault rc={run_pf.returncode}\n{run_pf.stdout}")

            san = subprocess.run(
                [sys.executable, str(GPU_DIAG), "sanitize", "--", str(exe_p)],
                capture_output=True, text=True, check=False, timeout=180,
            )
            self.assertEqual(san.returncode, 0, f"4x sanitize failed:\n{san.stdout}\n{san.stderr}")

            # Extra behavioral probe: y_sum == nullptr safety, zero row, -128 elements, d_dim=64 & d_dim=256.
            kname = str(man["kernel_name"])
            th = int(man["selected_policy"]["threads"])
            probe_cu = root / "probe_null.cu"
            probe_exe = root / "probe_null"
            probe_cu.write_text(
                f'#include "{cu_p.name}"\n'
                "#include <cuda_runtime.h>\n"
                "#include <cstdint>\n#include <cstdio>\n#include <cstdlib>\n#include <cmath>\n#include <vector>\n"
                "static void ck(cudaError_t e, const char* m) { if (e != cudaSuccess) { std::fprintf(stderr, \"%s: %s\\n\", m, cudaGetErrorString(e)); std::exit(1); } }\n"
                "int main() {\n"
                "    for (int D : {64, 128, 256, 384}) {\n"
                "        const int M = 4, nw = D / 4, ng = (nw + 31) / 32;\n"
                "        std::vector<int8_t> hq(M * D, 0);\n"
                "        std::vector<uint16_t> hsc(M * ng, 0x3F80u);\n"
                "        // row 0: zero row; row 1: -128 boundary; row 2/3: mixed scales\n"
                "        for (int c = 0; c < D; ++c) hq[1 * D + c] = -128;\n"
                "        for (int c = 0; c < D; ++c) hq[2 * D + c] = static_cast<int8_t>(((c * 13) % 251) - 125);\n"
                "        for (int g = 0; g < ng; ++g) hsc[2 * ng + g] = static_cast<uint16_t>(0x3E80u + g * 0x0080u);\n"
                "        for (int c = 0; c < D; ++c) hq[3 * D + c] = static_cast<int8_t>(((c * 7) % 199) - 99);\n"
                "        uint32_t *dXq, *dYq1, *dYq2; uint16_t *dXs; float *dYs1, *dYs2; int32_t *dSum;\n"
                "        ck(cudaMalloc(&dXq, M * nw * 4), \"m1\"); ck(cudaMalloc(&dXs, M * ng * 2), \"m2\");\n"
                "        ck(cudaMalloc(&dYq1, M * nw * 4), \"m3\"); ck(cudaMalloc(&dYq2, M * nw * 4), \"m4\");\n"
                "        ck(cudaMalloc(&dYs1, M * 4), \"m5\"); ck(cudaMalloc(&dYs2, M * 4), \"m6\");\n"
                "        ck(cudaMalloc(&dSum, M * 4), \"m7\");\n"
                "        ck(cudaMemcpy(dXq, hq.data(), M * D, cudaMemcpyHostToDevice), \"c1\");\n"
                "        ck(cudaMemcpy(dXs, hsc.data(), M * ng * 2, cudaMemcpyHostToDevice), \"c2\");\n"
                f"        {kname}<<<M, {th}>>>(dXq, dXs, dYq1, dYs1, dSum, M, D);\n"
                "        ck(cudaGetLastError(), \"k1\"); ck(cudaDeviceSynchronize(), \"s1\");\n"
                f"        {kname}<<<M, {th}>>>(dXq, dXs, dYq2, dYs2, nullptr, M, D);\n"
                "        ck(cudaGetLastError(), \"k2\"); ck(cudaDeviceSynchronize(), \"s2\");\n"
                "        std::vector<uint32_t> y1(M * nw), y2(M * nw);\n"
                "        std::vector<float> s1(M), s2(M); std::vector<int32_t> sm(M);\n"
                "        ck(cudaMemcpy(y1.data(), dYq1, M * nw * 4, cudaMemcpyDeviceToHost), \"d1\");\n"
                "        ck(cudaMemcpy(y2.data(), dYq2, M * nw * 4, cudaMemcpyDeviceToHost), \"d2\");\n"
                "        ck(cudaMemcpy(s1.data(), dYs1, M * 4, cudaMemcpyDeviceToHost), \"d3\");\n"
                "        ck(cudaMemcpy(s2.data(), dYs2, M * 4, cudaMemcpyDeviceToHost), \"d4\");\n"
                "        ck(cudaMemcpy(sm.data(), dSum, M * 4, cudaMemcpyDeviceToHost), \"d5\");\n"
                "        if (s1[0] != 0.0f || sm[0] != 0) { std::fprintf(stderr, \"zero row fail D=%d\\n\", D); return 3; }\n"
                "        if (y1 != y2 || s1 != s2) { std::fprintf(stderr, \"nullptr mismatch D=%d\\n\", D); return 4; }\n"
                "        for (int r = 0; r < M; ++r) {\n"
                "            int32_t ref_sum = 0;\n"
                "            for (int w = 0; w < nw; ++w) {\n"
                "                uint32_t pk = y1[r * nw + w];\n"
                "                for (int b = 0; b < 4; ++b) ref_sum += static_cast<int8_t>((pk >> (b * 8)) & 0xFFu);\n"
                "            }\n"
                "            if (sm[r] != ref_sum) { std::fprintf(stderr, \"sum mismatch D=%d r=%d got=%d ref=%d\\n\", D, r, sm[r], ref_sum); return 5; }\n"
                "        }\n"
                "        cudaFree(dXq); cudaFree(dXs); cudaFree(dYq1); cudaFree(dYq2); cudaFree(dYs1); cudaFree(dYs2); cudaFree(dSum);\n"
                "    }\n"
                "    std::printf(\"PROBE_OK\\n\"); return 0;\n"
                "}\n",
                encoding="utf-8",
            )
            cc2 = subprocess.run(
                [nvcc, "-O3", "-std=c++20", *nvcc_arch_flags("sm_89"), "-I", str(root), str(probe_cu), "-o", str(probe_exe)],
                capture_output=True, text=True, check=False, timeout=120,
            )
            self.assertEqual(cc2.returncode, 0, f"nvcc probe failed:\n{cc2.stderr}")
            pr = subprocess.run([str(probe_exe)], capture_output=True, text=True, check=False, timeout=60)
            self.assertEqual(pr.returncode, 0, f"probe failed:\n{pr.stdout}\n{pr.stderr}")
            self.assertIn("PROBE_OK", pr.stdout)

    def test_03_diffusion_no_bogus_attn_to_logits_edge(self) -> None:
        # M2: zero bogus attn_prefill_bidir.out_f32 -> diffusion_unmask_step.logits edge.
        with tempfile.TemporaryDirectory(prefix="f21_diff_") as td:
            bdir = Path(td) / "llm_diffusion"
            man = emit_multirung_bundle(
                out_dir=bdir, rungs="r2b_ada", profile="llm_diffusion",
                fusion_level="L2", verify=False, deep_verify=False, variants="1",
            )
            vr = verify_bundle(bdir, strict=False, profile="llm_diffusion")
            self.assertTrue(vr["passed"], f"verify_bundle failed (llm_diffusion):\n{json.dumps(vr, indent=2)}")
            edges = (man.get("pipeline_graph") or {}).get("edges") or []
            bogus = [
                e for e in edges
                if e.get("from_role") == "attn_prefill_bidir"
                and e.get("to_role") == "diffusion_unmask_step"
            ]
            self.assertEqual(bogus, [], f"Bogus diffusion edge: {bogus}")

    def test_04_ue8m7_to_row_bundle_emission_and_edges(self) -> None:
        # M3: codegen_bundle.py <= 1500 LOC, ue8m7_to_row emitted/wired on i8_ue8m7 and omitted on resid=fp32.
        bundle_loc = len((SKILL_DIR / "scripts/gpu_diag_lib/codegen_bundle.py").read_text(encoding="utf-8").splitlines())
        self.assertLessEqual(bundle_loc, 1500, f"codegen_bundle.py LOC={bundle_loc} > 1500")
        with tempfile.TemporaryDirectory(prefix="f21_u8_") as td:
            root = Path(td)
            b_d = root / "llm_dense"
            man_d = emit_multirung_bundle(
                out_dir=b_d, rungs="r2b_ada", profile="llm_dense",
                fusion_level="L2", verify=False, deep_verify=False, variants="1",
            )
            vr_d = verify_bundle(b_d, strict=False, profile="llm_dense")
            self.assertTrue(vr_d["passed"], f"verify_bundle failed (llm_dense):\n{json.dumps(vr_d, indent=2)}")
            rs = man_d.get("roles_spec") or {}
            pg_d = man_d.get("pipeline_graph") or {}
            edges = pg_d.get("edges") or []
            steps_d = pg_d.get("steps") or {}
            self.assertIn("ue8m7_to_row", rs)
            for phase in ("prefill", "decode", "verify"):
                self.assertEqual(
                    [s["role"] for s in (steps_d.get(phase) or [])].count("ue8m7_to_row"),
                    1,
                    f"Expected exactly 1 ue8m7_to_row step in {phase}: {steps_d.get(phase)}",
                )
            self.assertTrue([e for e in edges if e.get("to_role") == "ue8m7_to_row"], edges)
            self.assertTrue([e for e in edges if e.get("from_role") == "ue8m7_to_row"], edges)

            # Verify zero INT8 ue8m7_to_row -> FP8 x_e4m3_u32 edge under weight_quant=fp8_e4m3_b128.
            b_fp8 = root / "llm_dense_fp8"
            man_fp8 = emit_multirung_bundle(
                out_dir=b_fp8, rungs="r2b_ada", profile="llm_dense",
                fusion_level="L2", model_traits="weight_quant=fp8_e4m3_b128",
                verify=False, deep_verify=False, variants="1",
            )
            bad_fp8 = [
                e for e in ((man_fp8.get("pipeline_graph") or {}).get("edges") or [])
                if e.get("from_role") == "ue8m7_to_row"
                and e.get("to_role") == "proj"
                and e.get("to_param") == "x_e4m3_u32"
            ]
            self.assertEqual(bad_fp8, [], f"Bogus INT8->FP8 edge found: {bad_fp8}")
            bt_edges = [
                e for e in edges
                if e.get("from_role") == "norm_qk_rope_kv"
                and e.get("from_param") == "block_tables"
                and e.get("to_role") == "attn_decode"
                and e.get("to_param") == "block_tables"
            ]
            self.assertEqual(bt_edges, [], f"Const norm_qk_rope_kv.block_tables edge must be removed in F3.3: {bt_edges}")

            b_l0 = root / "llm_dense_l0_fp32"
            man_l0 = emit_multirung_bundle(
                out_dir=b_l0, rungs="r2b_ada", profile="llm_dense",
                fusion_level="L0", model_traits="resid=fp32,act=swiglu",
                verify=False, deep_verify=False, variants="1",
            )
            vr_l0 = verify_bundle(b_l0, strict=False, profile="llm_dense")
            self.assertTrue(vr_l0["passed"], f"verify_bundle failed (L0 fp32):\n{json.dumps(vr_l0, indent=2)}")
            self.assertNotIn("ue8m7_to_row", man_l0["roles_spec"])
            self.assertIn("act_swiglu", _edge_roles(man_l0["pipeline_graph"]))

    def test_05_all_11_profiles_previously_disconnected_roles_wired(self) -> None:
        # M4: all 11 profiles pass verify_bundle and previously disconnected roles have pipeline_graph edges.
        with tempfile.TemporaryDirectory(prefix="f21_graphs_") as td:
            root = Path(td)
            for prof in ALL_11_PROFILES:
                bdir = root / prof
                man = emit_multirung_bundle(
                    out_dir=bdir, rungs="r2b_ada", profile=prof,
                    fusion_level="L2", verify=False, deep_verify=False, variants="1",
                )
                vr = verify_bundle(bdir, strict=False, profile=prof)
                self.assertTrue(vr["passed"], f"verify_bundle failed ({prof}):\n{json.dumps(vr, indent=2)}")
                rs = man.get("roles_spec") or {}
                pg = man.get("pipeline_graph") or {}
                edges = pg.get("edges") or []
                eroles = _edge_roles(pg)
                must_connect = ["proj_s8", "residual_bias_cast", "train_crt_gemm"]
                if prof == "llm_mla":
                    must_connect.extend(["attn_decode", "attn_verify"])
                if prof in ("llm_dense", "llm_frontier", "llm_speculative", "llm_diffusion"):
                    must_connect.append("l2_graph_while")
                for role in must_connect:
                    if role in rs:
                        self.assertIn(role, eroles, f"Disconnected role `{role}` in {prof}: edges={edges}")


if __name__ == "__main__":
    unittest.main()
