"""Round 5 E2.1 tests: zero-FP32 i8_ue8m7 on attn_verify & gemv/nvfp4, plus complete pipeline_graph edges."""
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

from gpu_diag_lib.codegen_bundle_gate import extract_global_c_abi  # noqa: E402
from gpu_diag_lib.codegen_multirung import emit_multirung_bundle  # noqa: E402
from gpu_diag_lib.codegen_tool import run_codegen  # noqa: E402
from gpu_diag_lib.cuda_caps import probe_live_cuda_device  # noqa: E402
from gpu_diag_lib.ptxas_tool import nvcc_arch_flags  # noqa: E402


def _check_hygiene(cu_p: Path, out_p: Path, tc: unittest.TestCase, label: str) -> None:
    hyg = subprocess.run(
        [sys.executable, str(GPU_DIAG), "hygiene", str(cu_p), "--strict", "--out", str(out_p)],
        capture_output=True, text=True, check=False, timeout=60,
    )
    tc.assertEqual(hyg.returncode, 0, f"hygiene failed for {label}:\n{hyg.stdout}\n{hyg.stderr}")
    data = json.loads(out_p.read_text(encoding="utf-8"))
    tc.assertEqual(data["summary"]["dead_helper_count"], 0, f"dead helpers ({label}): {data['dead_helpers']}")
    tc.assertEqual(data["summary"]["duplicate_clones"], 0, f"dup clones ({label}): {data['duplicates']}")
    tc.assertEqual(data["summary"]["fp_mat_errors"], 0, f"fp_mat_errors ({label}): {data['violations']}")


def _check_faial_all(
    cu_p: Path, tc: unittest.TestCase, label: str, *, kernel: str | None = None, params: list[str] | None = None,
) -> None:
    cmd = [sys.executable, str(GPU_DIAG), "faial", str(cu_p), "--mode", "all"]
    if kernel:
        cmd.extend(["--kernel", kernel])
    if params:
        cmd.extend(params)
    fai = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=120)
    tc.assertEqual(fai.returncode, 0, f"faial failed for {label}:\n{fai.stdout}\n{fai.stderr}")


def _compile_and_parity(
    nvcc: str, root: Path, bench_p: Path, exe_p: Path, tc: unittest.TestCase, label: str, *, check_cos: bool, sanitize: bool,
) -> None:
    cc = subprocess.run(
        [nvcc, "-O3", "-std=c++20", *nvcc_arch_flags("sm_89"), "-I", str(root), str(bench_p), "-o", str(exe_p)],
        capture_output=True, text=True, check=False, timeout=120,
    )
    tc.assertEqual(cc.returncode, 0, f"nvcc failed ({label}):\n{cc.stderr}")
    run_ok = subprocess.run([str(exe_p)], capture_output=True, text=True, check=False, timeout=60)
    tc.assertEqual(run_ok.returncode, 0, f"parity failed ({label}):\n{run_ok.stdout}\n{run_ok.stderr}")
    tc.assertIn("PARITY: PASS", run_ok.stdout, run_ok.stdout)
    if check_cos:
        m_cos = re.search(r"cos=([0-9.]+)", run_ok.stdout)
        tc.assertIsNotNone(m_cos, run_ok.stdout)
        tc.assertGreaterEqual(float(m_cos.group(1)), 0.999, run_ok.stdout)
    run_pf = subprocess.run([str(exe_p), "--plant-fault"], capture_output=True, text=True, check=False, timeout=60)
    tc.assertEqual(run_pf.returncode, 2, f"--plant-fault ({label}): rc={run_pf.returncode}\n{run_pf.stdout}")
    if sanitize:
        san = subprocess.run(
            [sys.executable, str(GPU_DIAG), "sanitize", "--", str(exe_p)],
            capture_output=True, text=True, check=False, timeout=180,
        )
        tc.assertEqual(san.returncode, 0, f"4x sanitize failed ({label}):\n{san.stdout}\n{san.stderr}")


class R5ZeroFp32VerifyAndEdgesE2Tests(unittest.TestCase):
    def test_01_attn_verify_k5v5_paged_i8_ue8m7_single_and_splitkv_live_sm89(self) -> None:
        # M1 & M4: both n_splits==1 direct store and Split-KV stage-2 reduce must pass verify,
        # hygiene (dead=0, clones=0), faial --mode all, 4x sanitize, FP64 cos>=0.999, and --plant-fault rc=2.
        dev = probe_live_cuda_device()
        nvcc = shutil.which("nvcc")
        if dev is None or int(dev.get("sm_num") or 0) < 89 or not nvcc:
            self.skipTest("Requires live sm_89+ GPU and nvcc")

        with tempfile.TemporaryDirectory(prefix="e21_av_") as td:
            root = Path(td)
            for io_d, sp_kv in (("fp32", "off"), ("i8_ue8m7", "off"), ("i8_ue8m7", "auto")):
                tag = f"{io_d}_{sp_kv}"
                cu_p = root / f"av_{tag}.cu"
                bench_p = root / f"av_{tag}_bench.cu"
                exe_p = root / f"av_{tag}_bench"
                man = run_codegen(
                    op="attn_verify",
                    quant="k5v5_paged_verify",
                    sm="sm_89",
                    head_dim=128,
                    kv_pack="paged_4k",
                    page_tokens=32,
                    scale_fmt="ue8m7",
                    io_dtype=io_d,
                    split_kv=sp_kv,
                    out_path=cu_p,
                    emit_bench_path=bench_p,
                    verify=True,
                )
                self.assertTrue(man.get("passed"), f"verify failed for {tag}:\n{json.dumps(man, indent=2)}")
                cu_txt = cu_p.read_text(encoding="utf-8")
                kname = str(man["kernel_name"])
                abi_sym = f"{kname}_reduce" if sp_kv != "off" else kname
                abi = extract_global_c_abi(cu_txt, abi_sym)
                self.assertIsNotNone(abi, f"Missing ABI for {abi_sym}")
                pnames = [p["name"] for p in (abi or [])]
                if io_d == "i8_ue8m7":
                    self.assertIn("d_out_q", pnames, f"{tag}: {pnames}")
                    self.assertIn("d_out_scales", pnames, f"{tag}: {pnames}")
                    self.assertNotIn("out_f32", pnames, f"{tag}: {pnames}")
                    for ln in cu_txt.splitlines():
                        if "FP32_BOUNDARY" in ln:
                            self.assertNotIn("d_out_q", ln)
                            self.assertNotIn("d_out_scales", ln)
                    wrapper_txt = cu_txt[cu_txt.index(f"void {kname}("):]
                    self.assertNotIn("VerifyOutFp32", cu_txt)
                    self.assertIn("VerifyOutI8", cu_txt)
                    if sp_kv == "off":
                        self.assertNotIn("FP32_BOUNDARY", wrapper_txt)
                    self.assertIn("_i8_ue8m7", str(kname), kname)
                else:
                    self.assertIn("out_f32", pnames)
                    self.assertNotIn("d_out_q", pnames)
                    self.assertNotIn("VerifyOutI8", cu_txt)

                _check_hygiene(cu_p, root / f"hyg_av_{tag}.json", self, f"attn_verify/{tag}")
                if io_d == "i8_ue8m7":
                    if sp_kv != "off":
                        s1_cu = root / f"av_{tag}_s1.cu"
                        s1_cu.write_text(
                            cu_txt[:cu_txt.index(f"void {kname}_reduce(")].rsplit('extern "C"', 1)[0],
                            encoding="utf-8",
                        )
                        _check_faial_all(
                            s1_cu, self, f"attn_verify/{tag}:stage1",
                            params=["-b", "128", "-p", "head_dim=128", "-p", "max_pages=4", "-p", "n_kv_heads=2",
                                    "-p", "n_q_heads=8", "-p", "n_splits=2", "-p", "n_tok=4", "-p", "prefix_len=16", "-p", "seq_len=32"],
                        )
                        _check_faial_all(
                            cu_p, self, f"attn_verify/{tag}:reduce",
                            kernel=f"{kname}_reduce",
                            params=["-b", "128", "-p", "n_q_heads=8", "-p", "n_splits=2", "-p", "n_tok=4"],
                        )
                    else:
                        _check_faial_all(cu_p, self, f"attn_verify/{tag}")
                _compile_and_parity(
                    nvcc, root, bench_p, exe_p, self, f"attn_verify/{tag}",
                    check_cos=(io_d == "i8_ue8m7"),
                    sanitize=(io_d == "i8_ue8m7"),
                )

    def test_02_gemv_nvfp4_i8_ue8m7_live_sm89(self) -> None:
        # M2 & M4: zero-FP32 gemv/nvfp4:i8_ue8m7 matches gemv_int4_g128_i8_ue8m7 ABI pattern,
        # preserves fp32 ABI, and passes ptxas/faial/hygiene/4x sanitize/FP64 cos>=0.999/--plant-fault rc=2.
        dev = probe_live_cuda_device()
        nvcc = shutil.which("nvcc")
        if dev is None or int(dev.get("sm_num") or 0) < 89 or not nvcc:
            self.skipTest("Requires live sm_89+ GPU and nvcc")

        with tempfile.TemporaryDirectory(prefix="e21_gnv_") as td:
            root = Path(td)
            for io_d in ("fp32", "i8_ue8m7"):
                cu_p = root / f"gnv_{io_d}.cu"
                bench_p = root / f"gnv_{io_d}_bench.cu"
                exe_p = root / f"gnv_{io_d}_bench"
                man = run_codegen(
                    op="gemv",
                    quant="nvfp4",
                    sm="sm_89",
                    io_dtype=io_d,
                    n_dim=256,
                    k_dim=512,
                    out_path=cu_p,
                    emit_bench_path=bench_p,
                    verify=True,
                )
                self.assertTrue(man.get("passed"), f"verify failed for gemv/nvfp4:{io_d}:\n{json.dumps(man, indent=2)}")
                cu_txt = cu_p.read_text(encoding="utf-8")
                kname = str(man["kernel_name"])
                abi = extract_global_c_abi(cu_txt, kname)
                self.assertIsNotNone(abi)
                pnames = [p["name"] for p in (abi or [])]
                if io_d == "i8_ue8m7":
                    self.assertEqual(
                        pnames,
                        [
                            "w_blocks", "x_f32",
                            "res_q_in", "res_scales_in",
                            "d_out_q", "d_out_scales",
                            "mix_scale", "tensor_scale",
                            "n_dim", "k_dim",
                        ],
                    )
                    self.assertNotIn("FP32_BOUNDARY", cu_txt)
                    self.assertNotIn("y_out", pnames)
                    self.assertIn("_i8_ue8m7", str(kname), kname)
                else:
                    self.assertIn("y_out", pnames)
                    self.assertNotIn("d_out_q", pnames)

                _check_hygiene(cu_p, root / f"hyg_gnv_{io_d}.json", self, f"gemv/nvfp4:{io_d}")
                if io_d == "i8_ue8m7":
                    _check_faial_all(cu_p, self, f"gemv/nvfp4:{io_d}")
                _compile_and_parity(
                    nvcc, root, bench_p, exe_p, self, f"gemv/nvfp4:{io_d}",
                    check_cos=(io_d == "i8_ue8m7"),
                    sanitize=(io_d == "i8_ue8m7"),
                )

    def test_03_pipeline_graph_zero_fp32_domain_train_and_frontier_edges(self) -> None:
        # M3: verify codegen_bundle.py <= 1500 LOC, extracted codegen_bundle_graph.py,
        # zero-FP32 attn_verify/gemv_nvfp4 wiring, and complete domain/train/frontier edges.
        bundle_loc = len((SKILL_DIR / "scripts/gpu_diag_lib/codegen_bundle.py").read_text(encoding="utf-8").splitlines())
        self.assertLessEqual(bundle_loc, 1500, f"codegen_bundle.py LOC={bundle_loc} > 1500")
        self.assertTrue((SKILL_DIR / "scripts/gpu_diag_lib/codegen_bundle_graph.py").is_file())

        def _edges(m: dict) -> set[tuple[str, str, str, str, str]]:
            return {
                (e["mode"], e["from_role"], e["from_param"], e["to_role"], e["to_param"])
                for e in (m.get("pipeline_graph") or {}).get("edges") or []
            }

        with tempfile.TemporaryDirectory(prefix="e21_pg_") as td:
            root = Path(td)

            # 1. llm_dense default (resid=i8_ue8m7): attn_verify outputs i8_ue8m7 -> proj res_*_in
            m_dense = emit_multirung_bundle(
                out_dir=root / "llm_dense", rungs="r2b_ada", profile="llm_dense",
                fusion_level="L1", verify=False, deep_verify=False, variants="1",
            )
            av_params = {p["name"] for p in m_dense["roles_spec"]["attn_verify"]["c_abi_params"]}
            self.assertIn("d_out_q", av_params, av_params)
            self.assertIn("d_out_scales", av_params, av_params)
            self.assertNotIn("out_f32", av_params, av_params)
            ed_dense = _edges(m_dense)
            self.assertIn(("verify", "attn_verify", "d_out_q", "proj", "res_q_in"), ed_dense)
            self.assertIn(("verify", "attn_verify", "d_out_scales", "proj", "res_scales_in"), ed_dense)

            # 2. llm_dense weight_quant=nvfp4: proj_decode(nvfp4) emits i8_ue8m7 outgoing edges
            m_nv = emit_multirung_bundle(
                out_dir=root / "nvfp4", rungs="r2b_ada", profile="llm_dense",
                fusion_level="L1", model_traits="weight_quant=nvfp4",
                verify=False, deep_verify=False, variants="1",
            )
            pd_params = {p["name"] for p in m_nv["roles_spec"]["proj_decode"]["c_abi_params"]}
            self.assertIn("d_out_q", pd_params, pd_params)
            self.assertIn("d_out_scales", pd_params, pd_params)
            ed_nv = _edges(m_nv)
            self.assertIn(("decode", "proj_decode", "d_out_q", "norm_quant", "x_q_in"), ed_nv)
            self.assertIn(("decode", "proj_decode", "d_out_scales", "norm_quant", "x_scales_in"), ed_nv)
            self.assertIn(("decode", "proj_decode", "d_out_q", "norm_qk_rope_kv", "k_q_in"), ed_nv)
            self.assertIn(("decode", "proj_decode", "d_out_q", "norm_qk_rope_q", "q_q_in"), ed_nv)

            # 3. llm_hybrid_gdn: recur_conv1d_silu -> recur_wy_chunk & recur_decode
            m_gdn = emit_multirung_bundle(
                out_dir=root / "gdn", rungs="r2b_ada", profile="llm_hybrid_gdn",
                fusion_level="L1", verify=False, deep_verify=False, variants="1",
            )
            ed_gdn = _edges(m_gdn)
            self.assertTrue(
                any(m == "recur" and fr == "recur_conv1d_silu" and tr == "recur_wy_chunk" for m, fr, _, tr, _ in ed_gdn),
                f"Missing recur_conv1d_silu -> recur_wy_chunk: {ed_gdn}",
            )
            self.assertTrue(
                any(m == "recur" and fr == "recur_conv1d_silu" and tr == "recur_decode" for m, fr, _, tr, _ in ed_gdn),
                f"Missing recur_conv1d_silu -> recur_decode: {ed_gdn}",
            )

            # 4. llm_diffusion: diffusion_unmask_step incoming edge from lm_head_screen (R6 forbids bogus attn->logits edge)
            m_diff = emit_multirung_bundle(
                out_dir=root / "diff", rungs="r2b_ada", profile="llm_diffusion",
                fusion_level="L1", verify=False, deep_verify=False, variants="1",
            )
            ed_diff = _edges(m_diff)
            self.assertIn(("diffusion", "lm_head_screen", "out_cta_val", "diffusion_unmask_step", "logits"), ed_diff)
            self.assertNotIn(("diffusion", "attn_prefill_bidir", "out_f32", "diffusion_unmask_step", "logits"), ed_diff)

            # 5. llm_speculative: spec_accept_reject & retrieve_2stage edges
            m_spec = emit_multirung_bundle(
                out_dir=root / "spec", rungs="r2b_ada", profile="llm_speculative",
                fusion_level="L1", verify=False, deep_verify=False, variants="1",
            )
            ed_spec = _edges(m_spec)
            self.assertIn(("verify", "norm_qk_rope_kv", "k_b1", "retrieve_2stage", "k_b1"), ed_spec)
            self.assertIn(("verify", "retrieve_2stage", "out_page_ids", "attn_verify", "block_tables"), ed_spec)
            self.assertIn(("verify", "retrieve_2stage", "out_page_ids", "attn_verify_imma", "block_tables"), ed_spec)
            self.assertIn(("verify", "retrieve_2stage", "out_n_selected", "spec_accept_reject", "d_n_accepted"), ed_spec)

            # 6. llm_frontier: NO dangling norm_qk_rope_kv in step["verify"]
            m_fr = emit_multirung_bundle(
                out_dir=root / "frontier", rungs="r2b_ada", profile="llm_frontier",
                fusion_level="L1", verify=False, deep_verify=False, variants="1",
            )
            fr_ver_roles = [s["role"] for s in m_fr["pipeline_graph"]["steps"].get("verify") or []]
            self.assertNotIn("norm_qk_rope_kv", fr_ver_roles, f"Dangling norm_qk_rope_kv in llm_frontier verify: {fr_ver_roles}")

            # 7. train_full: ALL 15 train_* roles present in step["train"]
            m_tr = emit_multirung_bundle(
                out_dir=root / "train", rungs="r2b_ada", profile="train_full",
                fusion_level="L1", include_training=True, verify=False, deep_verify=False, variants="1",
            )
            tr_spec_roles = {r for r in m_tr["roles_spec"] if r.startswith("train_")}
            tr_step_roles = {s["role"] for s in m_tr["pipeline_graph"]["steps"].get("train") or []}
            self.assertEqual(len(tr_spec_roles), 15, f"Expected 15 train_* roles, got {sorted(tr_spec_roles)}")
            self.assertEqual(tr_step_roles, tr_spec_roles, f"Missing train_* in step['train']: {sorted(tr_spec_roles - tr_step_roles)}")


if __name__ == "__main__":
    unittest.main()
