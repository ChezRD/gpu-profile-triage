"""Unit and live C11 contracts for autotune scalar/pointer safety, 9-rung `all`, and C11 cache-backed launch."""
from __future__ import annotations

import json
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

from gpu_diag_lib.codegen_autotune import _is_index_or_ctrl_ptr, _non_gemm_grid, _scalar_arg_expr  # noqa: E402
from gpu_diag_lib.codegen_bundle_api import render_cg_bundle_api_h  # noqa: E402
from gpu_diag_lib.codegen_multirung import emit_multirung_bundle, parse_rungs_spec  # noqa: E402
from gpu_diag_lib.codegen_wave import SUPPORTED_RUNGS  # noqa: E402
from gpu_diag_lib.cuda_caps import probe_live_cuda_device  # noqa: E402


class AutotuneScalarsAndC11CacheTests(unittest.TestCase):
    def test_autotune_scalar_defaults_and_split_k(self) -> None:
        _, sk4 = _scalar_arg_expr({"name": "n_splits", "c_type": "int"}, m_dim=64, n_dim=4096, k_dim=4096, split_k=4)
        self.assertEqual(sk4, "4")
        _, sk_u = _scalar_arg_expr({"name": "split_k", "c_type": "uint32_t"}, m_dim=64, n_dim=4096, k_dim=4096, split_k=3)
        self.assertEqual(sk_u, "3u")
        for pnm, floor in (
            ("seq_len", 256),
            ("kv_len", 256),
            ("vocab_size", 4096),
            ("hidden_size", 256),
            ("n_q_heads", 8),
            ("n_kv_heads", 2),
            ("n_pages", 8),
            ("num_experts", 8),
            ("top_k", 2),
            ("n_slots", 2),
            ("rotary_dim", 64),
            ("win_len", 64),
        ):
            _, val = _scalar_arg_expr({"name": pnm, "c_type": "int"}, m_dim=64, n_dim=4096, k_dim=4096)
            self.assertGreaterEqual(int(val), floor, f"{pnm} returned {val} < {floor}")

    def test_autotune_non_gemm_grid_sizing(self) -> None:
        self.assertEqual(
            _non_gemm_grid(role_op="attn_decode", p_names_l={"n_q_heads", "n_splits"}, m_dim=1, n_dim=128, sk=4, th=128, sm_count=34, is_moe_slot_role=False),
            (8, 4, 1),
        )
        self.assertEqual(
            _non_gemm_grid(role_op="attn_prefill", p_names_l={"n_kv_heads"}, m_dim=256, n_dim=128, sk=1, th=128, sm_count=34, is_moe_slot_role=False),
            (16, 2, 1),
        )
        self.assertEqual(
            _non_gemm_grid(role_op="norm_quant", p_names_l={"n_rows", "n_kv_heads"}, m_dim=128, n_dim=128, sk=1, th=64, sm_count=34, is_moe_slot_role=False),
            (128, 2, 1),
        )
        self.assertEqual(
            _non_gemm_grid(role_op="lm_head_screen", p_names_l={"vocab_size"}, m_dim=1, n_dim=4096, sk=1, th=128, sm_count=34, is_moe_slot_role=False),
            (64, 1, 1),
        )

    def test_autotune_index_ptr_classification(self) -> None:
        for nm, ct in (
            ("slot_experts", "const int32_t*"),
            ("d_done_ctr", "uint32_t*"),
            ("block_tables", "const int*"),
            ("token_ids", "const int32_t*"),
            ("cu_seqlens", "const int*"),
            ("d_m_ptr", "const int32_t*"),
        ):
            self.assertTrue(_is_index_or_ctrl_ptr(nm, ct), nm)
        for nm, ct in (
            ("w_experts_i8", "const int8_t*"),
            ("route_weights", "const float*"),
            ("scale_a", "const float*"),
            ("out_slots", "float*"),
        ):
            self.assertFalse(_is_index_or_ctrl_ptr(nm, ct), nm)

    def test_parse_rungs_all_includes_all_nine_rungs(self) -> None:
        r_all = parse_rungs_spec("all")
        r_ext = parse_rungs_spec("all_ext")
        self.assertEqual(len(SUPPORTED_RUNGS), 9)
        self.assertEqual(r_all, list(SUPPORTED_RUNGS))
        self.assertEqual(r_ext, list(SUPPORTED_RUNGS))
        self.assertIn("r0b_volta", r_all)
        self.assertIn("r2_ampere_dc", r_all)

    def test_launcher_registers_companion_symbols_in_launch_info_and_role_map(self) -> None:
        with tempfile.TemporaryDirectory(prefix="cg_comp_sym_") as td:
            bdir = Path(td) / "fa2_b"
            emit_multirung_bundle(
                out_dir=bdir,
                rungs="r2b_ada",
                op="train_bwd",
                quant="flash_attn_bwd",
                head_dim=128,
                variants="regime",
                verify=False,
            )
            man = json.loads((bdir / "bundle_manifest.json").read_text(encoding="utf-8"))
            v0_sym = str(man["rungs"]["r2b_ada"]["role_tables"]["train_bwd"]["variants"][0]["symbol"])
            lsrc = (bdir / "common" / "cg_launcher.cu").read_text(encoding="utf-8")
            for comp in (f"{v0_sym}_fwd_lse", f"{v0_sym}_dq"):
                self.assertIn(f'{{"{comp}", "train_bwd",', lsrc, f"Missing {comp} in unified k_syms[]")

    def test_c11_header_compiles_strict_and_cache_overrides_variant(self) -> None:
        cc = shutil.which("gcc") or shutil.which("cc")
        nvcc = shutil.which("nvcc")
        cmake = shutil.which("cmake")
        api_h = render_cg_bundle_api_h()
        for sym in ("cg_bundle_symbol_launch_info", "cg_bundle_role_owns_symbol", "cg_bundle_clear_autotune_cache", "cg_bundle_set_cached_winner_for_shape"):
            self.assertIn(sym, api_h)
        if not (cc and nvcc and cmake):
            self.fail("Expected gcc, nvcc, and cmake to be installed for live C11 API test")
        dev = probe_live_cuda_device()
        live_sm_cnt = int((dev or {}).get("sm_count") or 0)
        self.assertGreater(live_sm_cnt, 0)
        with tempfile.TemporaryDirectory(prefix="cg_c11_cache_") as td:
            bdir = Path(td) / "ring_b"
            bld = Path(td) / "ring_bld"
            emit_multirung_bundle(
                out_dir=bdir,
                rungs="r2b_ada",
                profile="autonomous_ring",
                variants="regime",
                verify=False,
            )
            man = json.loads((bdir / "bundle_manifest.json").read_text(encoding="utf-8"))
            rtab = man["rungs"]["r2b_ada"]["role_tables"]["moe_vram_ring_stream"]
            vars_l = rtab["variants"]
            self.assertGreaterEqual(len(vars_l), 3)
            v0, v1, v2 = vars_l[0], vars_l[1], vars_l[2]
            self.assertNotEqual(v0["launch"]["threads_per_cta"], v1["launch"]["threads_per_cta"])

            subprocess.run(["cmake", "-S", str(bdir), "-B", str(bld)], check=True, capture_output=True, text=True)
            subprocess.run(["cmake", "--build", str(bld), "--target", "cg_kernels", "-j", "4"], check=True, capture_output=True, text=True)

            cache_p = Path(td) / "autotune_cache.json"
            cache_p.write_text(
                json.dumps(
                    {
                        "schema": "cg_autotune_cache_v1",
                        "entries": {
                            "k_m1": {
                                "rung": "r2b_ada",
                                "role": "moe_vram_ring_stream",
                                "table_sha256": rtab["table_sha256"],
                                "shape_key": f"M1_N4096_K4096_SM{live_sm_cnt}",
                                "winner_symbol": v0["symbol"],
                            },
                            "k_m512": {
                                "rung": "r2b_ada",
                                "role": "moe_vram_ring_stream",
                                "table_sha256": rtab["table_sha256"],
                                "shape_key": f"M512_N4096_K4096_SM{live_sm_cnt}",
                                "winner_symbol": v1["symbol"],
                            },
                            "k_foreign_sm": {
                                "rung": "r2b_ada",
                                "role": "moe_vram_ring_stream",
                                "table_sha256": rtab["table_sha256"],
                                "shape_key": "M777_N4096_K4096_SM999",
                                "winner_symbol": v1["symbol"],
                            },
                        },
                    }
                ),
                encoding="utf-8",
            )
            bad_cache_p = Path(td) / "bad_cache.json"
            bad_cache_p.write_text("{}", encoding="utf-8")
            drv_txt = (
                load_fixture("codegen/bundle_gate/c11_cache_driver_tmpl.c")
                .replace("@@ROLE@@", "moe_vram_ring_stream")
                .replace("@@FOREIGN_ROLE@@", "ring_poll_ctrl")
                .replace("@@SYM0@@", str(v0["symbol"]))
                .replace("@@SYM1@@", str(v1["symbol"]))
                .replace("@@SYM2@@", str(v2["symbol"]))
                .replace("@@TH0@@", str(int(v0["launch"]["threads_per_cta"])))
                .replace("@@TH1@@", str(int(v1["launch"]["threads_per_cta"])))
                .replace("@@TH2@@", str(int(v2["launch"]["threads_per_cta"])))
                .replace("@@TSHA@@", str(rtab["table_sha256"]))
                .replace("@@CACHE_PATH@@", str(cache_p))
                .replace("@@BAD_CACHE@@", str(bad_cache_p))
            )
            drv_c = Path(td) / "c11_cache_drv.c"
            drv_o = Path(td) / "c11_cache_drv.o"
            gpu_cu = Path(td) / "c11_cache_gpu.cu"
            gpu_o = Path(td) / "c11_cache_gpu.o"
            drv_exe = Path(td) / "c11_cache_drv"
            drv_c.write_text(drv_txt, encoding="utf-8")
            gpu_cu.write_text(load_fixture("codegen/bundle_gate/c11_cache_gpu_launch_tmpl.cu"), encoding="utf-8")
            subprocess.run(
                [cc, "-std=c11", "-Wall", "-Wextra", "-Werror", "-I", str(bdir / "common"), "-c", str(drv_c), "-o", str(drv_o)],
                check=True,
                capture_output=True,
                text=True,
            )
            subprocess.run(
                [nvcc, "-O3", "-std=c++20", "-I", str(bdir / "common"), "-c", str(gpu_cu), "-o", str(gpu_o)],
                check=True,
                capture_output=True,
                text=True,
            )
            subprocess.run(
                [nvcc, "-std=c++20", str(drv_o), str(gpu_o), str(bld / "libcg_kernels.a"), "-o", str(drv_exe)],
                check=True,
                capture_output=True,
                text=True,
            )
            res = subprocess.run([str(drv_exe)], capture_output=True, text=True, check=False)
            self.assertEqual(res.returncode, 0, f"C11 driver failed rc={res.returncode}: {res.stderr}")
