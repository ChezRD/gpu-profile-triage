"""Round 4 Task D3.2 tests: multi-executor graph capture, decode update/WHILE subgraph, and token step."""
from __future__ import annotations

import ctypes
import importlib
import math
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SKILL_DIR = Path(__file__).resolve().parents[3]
SCRIPTS_DIR = SKILL_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from gpu_diag_lib.codegen_bundle_build import build_bundle  # noqa: E402
from gpu_diag_lib.codegen_multirung import emit_multirung_bundle  # noqa: E402
from gpu_diag_lib.codegen_pipeline_api import render_cg_pipeline_exec_c  # noqa: E402
from gpu_diag_lib.cuda_caps import probe_live_cuda_device  # noqa: E402

_EXPECTED_CAPTURE_EXPORTS = (
    "cg_exec_layer_decode_capture_graph",
    "cg_exec_layer_decode_update_graph",
    "cg_exec_layer_decode_while_build_graph",
    "cg_exec_layer_prefill_capture_graph",
    "cg_exec_layer_verify_capture_graph",
    "cg_exec_layer_moe_capture_graph",
    "cg_exec_layer_gdn_capture_graph",
    "cg_exec_vision_block_capture_graph",
    "cg_exec_frontier_layer_capture_graph",
    "cg_exec_diffusion_block_step_capture_graph",
    "cg_exec_l2_sublayer_ffn_capture_graph",
    "cg_exec_token_step",
    "cg_exec_token_step_capture_graph",
)

_EXPECTED_FFI_METHODS = (
    "exec_decode_update_graph",
    "exec_decode_while_build_graph",
    "exec_prefill_capture_graph",
    "exec_verify_capture_graph",
    "exec_moe_capture_graph",
    "exec_gdn_capture_graph",
    "exec_vision_capture_graph",
    "exec_frontier_capture_graph",
    "exec_diffusion_capture_graph",
    "exec_l2_sublayer_ffn_capture_graph",
    "exec_token_step",
    "exec_token_step_capture_graph",
)


def _load_cg_ffi(bundle_dir: Path):
    py_dir = str(bundle_dir / "bindings" / "python")
    sys.path.insert(0, py_dir)
    try:
        if "cg_ffi" in sys.modules:
            del sys.modules["cg_ffi"]
        return importlib.import_module("cg_ffi")
    finally:
        sys.path.pop(0)


class FullGraphsD3Tests(unittest.TestCase):
    """Contract tests for D3.2."""

    def _require_gpu(self) -> None:
        dev = probe_live_cuda_device()
        if dev is None or int(dev.get("sm_num") or 0) < 89 or not shutil.which("nvcc"):
            self.skipTest("requires live sm_89+ GPU and nvcc")

    def test_01_multi_profile_strict_c11_compile_and_exports(self) -> None:
        profiles = [
            ("llm_dense", "L2"),
            ("llm_moe", "L1"),
            ("llm_hybrid_gdn", "L1"),
            ("vlm", "L1"),
            ("llm_frontier", "L1"),
            ("llm_diffusion", "L1"),
        ]
        with tempfile.TemporaryDirectory(prefix="gd_d32_c11_") as td:
            for prof, fl in profiles:
                od = Path(td) / f"{prof}_{fl}"
                man = emit_multirung_bundle(
                    out_dir=od, rungs="r2b_ada", fusion_level=fl,
                    profile=prof, variants="1", verify=False, emit_py_demo=True,
                )
                self.assertTrue(man.get("passed"), f"{prof}/{fl} emit failed")
                common = od / "common"
                for fname in ("cg_pipeline_api.h", "cg_pipeline_exec.c"):
                    txt = (common / fname).read_text(encoding="utf-8")
                    self.assertNotIn("@@", txt, f"{prof}/{fname} has unexpanded @@ token")
                    self.assertNotIn("#include <cuda.h>", txt)
                    self.assertNotIn("#if __CUDA_ARCH__", txt)
                r = subprocess.run(
                    [
                        "cc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", "-fsyntax-only",
                        f"-I{common}", str(common / "cg_pipeline_exec.c"),
                    ],
                    text=True, capture_output=True, check=False,
                )
                self.assertEqual(r.returncode, 0, f"{prof}/{fl} C11 failed:\n{r.stderr}")

                api_h = (common / "cg_pipeline_api.h").read_text(encoding="utf-8")
                for sym in _EXPECTED_CAPTURE_EXPORTS:
                    self.assertIn(f"{sym}(", api_h, f"{prof}/{fl} missing decl {sym}")

            # Verify forward-compatible i8_ue8m7 bindings on @@BIND_ATTN_PREFILL@@
            ap_c = render_cg_pipeline_exec_c(
                roles_spec={
                    "attn_prefill": {
                        "c_abi_params": [
                            {"name": "q_i8", "ptr_depth": 1},
                            {"name": "d_out_q", "ptr_depth": 1},
                            {"name": "d_out_scales", "ptr_depth": 1},
                            {"name": "out_f32", "ptr_depth": 1},
                        ],
                    }
                }
            )
            self.assertIn("pa.d_out_q = sc->pong_q;", ap_c)
            self.assertIn("pa.d_out_scales = sc->pong_scales;", ap_c)
            self.assertIn("pa.out_f32 = sc->d_out_f32;", ap_c)

            cg_ffi = _load_cg_ffi(Path(td) / "llm_dense_L2")
            for meth in _EXPECTED_FFI_METHODS:
                self.assertTrue(hasattr(cg_ffi.CgRuntime, meth), f"CgRuntime missing {meth}")

    def test_02_token_step_desc_sizeof_and_offset_parity(self) -> None:
        with tempfile.TemporaryDirectory(prefix="gd_d32_sz_") as td:
            od = Path(td) / "b"
            emit_multirung_bundle(
                out_dir=od, rungs="r2b_ada", fusion_level="L2",
                profile="llm_dense", variants="1", verify=False, emit_py_demo=True,
            )
            cg_ffi = _load_cg_ffi(od)
            self.assertTrue(hasattr(cg_ffi, "CgTokenStepDesc"))
            scls = cg_ffi.CgTokenStepDesc
            lines = [
                "#include <stddef.h>",
                "#include <stdio.h>",
                '#include "cg_pipeline_api.h"',
                "int main(void) {",
                '    printf("SIZE %zu\\n", sizeof(CgTokenStepDesc));',
            ]
            for fnm, _ in scls._fields_:
                lines.append(f'    printf("{fnm} %zu\\n", offsetof(CgTokenStepDesc, {fnm}));')
            lines.append("    return 0;\n}")
            cp = Path(td) / "sz.c"
            exe = Path(td) / "sz"
            cp.write_text("\n".join(lines), encoding="utf-8")
            subprocess.run(
                ["cc", "-std=c11", "-Wall", "-Wextra", "-Werror", f"-I{od / 'common'}", str(cp), "-o", str(exe)],
                check=True, capture_output=True, text=True,
            )
            parsed = dict(line.split() for line in subprocess.run([str(exe)], check=True, capture_output=True, text=True).stdout.strip().splitlines())
            self.assertEqual(ctypes.sizeof(scls), int(parsed["SIZE"]))
            for fnm, _ in scls._fields_:
                self.assertEqual(getattr(scls, fnm).offset, int(parsed[fnm]), f"offset mismatch on {fnm}")

    def _build_l2_bundle(self, td: Path) -> tuple[Path, Path]:
        od = td / "l2_bundle"
        emit_multirung_bundle(
            out_dir=od, rungs="r2b_ada", fusion_level="L2",
            profile="llm_dense", variants="1", verify=False, emit_py_demo=True,
        )
        br = build_bundle(od, rungs="r2b_ada")
        self.assertTrue(br["passed"], br.get("failures"))
        return od, Path(br["runtime_so"])

    def _alloc_decode_buffers(self, rt, n_tok: int = 1, hidden: int = 128, n_qh: int = 2, n_kvh: int = 2, head_dim: int = 128):
        allocs: list[int] = []

        def _a(nb: int) -> int:
            p = rt.alloc(max(256, nb))
            rt.memset_zero(p, max(256, nb))
            allocs.append(p)
            return p

        seq_len, max_pages, n_splits = 32, 4, 2
        n_grps_h = max(1, (hidden + 127) // 128)
        d_ping_q = _a(n_tok * hidden)
        d_ping_sc = _a(n_tok * n_grps_h * 2)
        d_act_q = _a(n_tok * hidden)
        d_act_sc = _a(n_tok * 4)
        d_gam = _a(head_dim * 4)
        d_q_q = _a(n_tok * n_qh * head_dim)
        d_q_sc = _a(n_tok * n_qh * 2)
        d_part_o = _a(n_splits * n_tok * n_qh * head_dim * 4)
        d_part_m = _a(n_splits * n_tok * n_qh * 4)
        d_part_l = _a(n_splits * n_tok * n_qh * 4)
        d_kv_pg = _a(n_kvh * max_pages * 8192)
        d_k_b1 = _a(n_kvh * seq_len * (head_dim // 32) * 4)
        d_bt = _a(n_kvh * max_pages * 4)
        d_pos = _a(seq_len * 4)
        d_sm = _a(seq_len * 4)
        in_kv_elems = seq_len * n_kvh * head_dim
        in_kv_sc = seq_len * n_kvh
        d_k_in = _a(in_kv_elems)
        d_v_in = _a(in_kv_elems)
        d_k_sc = _a(in_kv_sc * 2)
        d_v_sc = _a(in_kv_sc * 2)
        d_k_mean = _a(n_kvh * head_dim * 4)

        x_q = bytes((((r * 13 + c * 5 + 3) % 61) - 30) & 0xFF for r in range(n_tok) for c in range(hidden))
        rt.h2d(d_ping_q, x_q)
        rt.h2d(d_ping_sc, struct.pack(f"<{n_tok * n_grps_h}H", *([0x3F80] * (n_tok * n_grps_h))))
        rt.h2d(d_gam, struct.pack(f"<{head_dim}f", *[0.5 + 0.004 * (i % 32) for i in range(head_dim)]))
        rt.h2d(d_q_q, bytes((((i * 11 + 7) % 51) - 25) & 0xFF for i in range(n_tok * n_qh * head_dim)))
        rt.h2d(d_q_sc, struct.pack(f"<{n_tok * n_qh}H", *([0x3F80] * (n_tok * n_qh))))
        rt.h2d(d_k_in, bytes((((i * 7 + 3) % 41) - 20) & 0xFF for i in range(in_kv_elems)))
        rt.h2d(d_v_in, bytes((((i * 5 + 9) % 41) - 20) & 0xFF for i in range(in_kv_elems)))
        rt.h2d(d_k_sc, struct.pack(f"<{in_kv_sc}H", *([0x3F80] * in_kv_sc)))
        rt.h2d(d_v_sc, struct.pack(f"<{in_kv_sc}H", *([0x3F80] * in_kv_sc)))
        rt.h2d(d_pos, struct.pack(f"<{seq_len}i", *range(seq_len)))
        rt.h2d(d_sm, struct.pack(f"<{seq_len}i", *range(seq_len)))
        rt.h2d(d_bt, struct.pack(f"<{n_kvh * max_pages}i", *([i % max_pages for i in range(n_kvh * max_pages)])))

        return allocs, {
            "d_ping_q": d_ping_q, "d_ping_sc": d_ping_sc,
            "d_act_q": d_act_q, "d_act_sc": d_act_sc, "d_gam": d_gam,
            "d_q_q": d_q_q, "d_q_sc": d_q_sc,
            "d_k_in": d_k_in, "d_v_in": d_v_in, "d_k_sc": d_k_sc, "d_v_sc": d_v_sc, "d_k_mean": d_k_mean,
            "d_part_o": d_part_o, "d_part_m": d_part_m, "d_part_l": d_part_l,
            "d_kv_pg": d_kv_pg, "d_k_b1": d_k_b1, "d_bt": d_bt, "d_pos": d_pos, "d_sm": d_sm,
        }

    def test_03_live_decode_update_graph(self) -> None:
        self._require_gpu()
        with tempfile.TemporaryDirectory(prefix="gd_d32_upd_") as td:
            od, rt_so = self._build_l2_bundle(Path(td))
            cg_ffi = _load_cg_ffi(od)
            n_tok, hidden, n_qh, n_kvh, head_dim = 1, 128, 2, 2, 128
            out_q_bytes = n_tok * n_qh * head_dim
            out_sc_bytes = n_tok * n_qh * 2
            with cg_ffi.CgRuntime(rt_so, od, device_id=0) as rt:
                stream = rt.stream_create()
                allocs, b = self._alloc_decode_buffers(rt, n_tok, hidden, n_qh, n_kvh, head_dim)
                gexec = 0
                try:
                    def _a(nb: int) -> int:
                        p = rt.alloc(max(256, nb))
                        rt.memset_zero(p, max(256, nb))
                        allocs.append(p)
                        return p

                    d_pong_a, d_pong_sc_a = _a(out_q_bytes), _a(out_sc_bytes)
                    d_pong_b, d_pong_sc_b = _a(out_q_bytes), _a(out_sc_bytes)
                    self.assertEqual(rt._lib.cg_exec_layer_decode_update_graph(None, None, None, None, None, None, stream, None), -1)

                    w = cg_ffi.CgLayerWeights(norm_attn_gamma=b["d_gam"], qk_gamma_k=b["d_gam"], qk_gamma_v=b["d_gam"], k_mean=b["d_k_mean"])
                    kv = cg_ffi.CgKvView(kv_pages=b["d_kv_pg"], k_b1=b["d_k_b1"], block_tables=b["d_bt"], slot_mapping=b["d_sm"], pos=b["d_pos"], max_pages=4, page_tokens=32, rotary_dim=64)
                    step = cg_ffi.CgStepDesc(n_tokens=n_tok, seq_len=32, hidden_size=hidden, intermediate_size=hidden, n_q_heads=n_qh, n_kv_heads=n_kvh, head_dim=head_dim, batch_size=1, split_kv=1, split_k=1, eps=1e-5, inv_sqrt_d=1.0 / math.sqrt(head_dim), mix_scale=1.0, neg_two_log2_theta_over_d=-2.0 * math.log2(10000.0) / head_dim)
                    sc_a = cg_ffi.CgLayerScratch(ping_q=b["d_ping_q"], ping_scales=b["d_ping_sc"], pong_q=d_pong_a, pong_scales=d_pong_sc_a, act_q=b["d_act_q"], act_scale_f32=b["d_act_sc"], k_in=b["d_k_in"], v_in=b["d_v_in"], k_scales_in=b["d_k_sc"], v_scales_in=b["d_v_sc"], q_q=b["d_q_q"], q_scales_ue8m7=b["d_q_sc"], part_o=b["d_part_o"], part_m=b["d_part_m"], part_l=b["d_part_l"])
                    sc_b = cg_ffi.CgLayerScratch(ping_q=b["d_ping_q"], ping_scales=b["d_ping_sc"], pong_q=d_pong_b, pong_scales=d_pong_sc_b, act_q=b["d_act_q"], act_scale_f32=b["d_act_sc"], k_in=b["d_k_in"], v_in=b["d_v_in"], k_scales_in=b["d_k_sc"], v_scales_in=b["d_v_sc"], q_q=b["d_q_q"], q_scales_ue8m7=b["d_q_sc"], part_o=b["d_part_o"], part_m=b["d_part_m"], part_l=b["d_part_l"])

                    rt.exec_decode(w, kv, sc_a, step)
                    rt.sync()
                    ref_q, ref_sc = rt.d2h(d_pong_a, out_q_bytes), rt.d2h(d_pong_sc_a, out_sc_bytes)
                    self.assertNotEqual(ref_q, bytes(out_q_bytes))

                    rt.memset_zero(d_pong_a, out_q_bytes)
                    rt.memset_zero(d_pong_sc_a, out_sc_bytes)
                    gexec = rt.exec_decode_capture_graph(w, kv, sc_a, step, stream)
                    rt.graph_launch(gexec, stream)
                    rt.sync(stream)
                    self.assertEqual(rt.d2h(d_pong_a, out_q_bytes), ref_q)
                    self.assertEqual(rt.d2h(d_pong_sc_a, out_sc_bytes), ref_sc)

                    rt.memset_zero(d_pong_a, out_q_bytes)
                    rt.memset_zero(d_pong_sc_a, out_sc_bytes)
                    rt.memset_zero(d_pong_b, out_q_bytes)
                    rt.memset_zero(d_pong_sc_b, out_sc_bytes)
                    rc, reinst = rt.exec_decode_update_graph(gexec, w, kv, sc_b, step, stream)
                    self.assertEqual(rc, 0)
                    self.assertFalse(reinst)
                    rt.graph_launch(gexec, stream)
                    rt.sync(stream)
                    self.assertEqual(rt.d2h(d_pong_b, out_q_bytes), ref_q)
                    self.assertEqual(rt.d2h(d_pong_sc_b, out_sc_bytes), ref_sc)
                    self.assertEqual(rt.d2h(d_pong_a, out_q_bytes), bytes(out_q_bytes), "buffer A modified after swap")
                finally:
                    if gexec:
                        rt.graph_destroy(gexec)
                    rt.stream_destroy(stream)
                    for p in allocs:
                        rt.free(p)

    def test_04_live_decode_while_subgraph_and_token_step(self) -> None:
        self._require_gpu()
        with tempfile.TemporaryDirectory(prefix="gd_d32_live_") as td:
            od, rt_so = self._build_l2_bundle(Path(td))
            cg_ffi = _load_cg_ffi(od)

            n_tok, hidden, n_qh, n_kvh, head_dim = 1, 128, 2, 2, 128
            out_q_bytes = n_tok * n_qh * head_dim
            out_sc_bytes = n_tok * n_qh * 2
            vocab_size = 256
            embed_row_bytes = hidden  # int8_per_token / raw row
            k_dim_lm = 128

            with cg_ffi.CgRuntime(rt_so, od, device_id=0) as rt:
                stream = rt.stream_create()
                allocs, b = self._alloc_decode_buffers(rt, n_tok, hidden, n_qh, n_kvh, head_dim)
                while_gexec = 0
                tok_gexec = 0
                try:
                    def _a(nb: int) -> int:
                        p = rt.alloc(max(256, nb))
                        rt.memset_zero(p, max(256, nb))
                        allocs.append(p)
                        return p

                    d_pong_b = _a(out_q_bytes)
                    d_pong_sc_b = _a(out_sc_bytes)
                    d_state = _a(256)
                    d_ring = _a(256)
                    d_m = _a(256)

                    # Fail-closed check on NULL args
                    out_g = ctypes.c_void_p()
                    self.assertEqual(rt._lib.cg_exec_layer_decode_while_build_graph(None, None, None, None, None, None, stream, ctypes.byref(out_g)), -1)
                    self.assertEqual(rt._lib.cg_exec_token_step(None, None, stream), -1)
                    empty_tok = cg_ffi.CgTokenStepDesc()
                    self.assertEqual(rt._lib.cg_exec_token_step(rt._ctx, ctypes.byref(empty_tok), stream), -1)

                    w = cg_ffi.CgLayerWeights(norm_attn_gamma=b["d_gam"], qk_gamma_k=b["d_gam"], qk_gamma_v=b["d_gam"], k_mean=b["d_k_mean"])
                    kv = cg_ffi.CgKvView(
                        kv_pages=b["d_kv_pg"], k_b1=b["d_k_b1"], block_tables=b["d_bt"], slot_mapping=b["d_sm"], pos=b["d_pos"],
                        max_pages=4, page_tokens=32, rotary_dim=64,
                    )
                    step = cg_ffi.CgStepDesc(
                        n_tokens=n_tok, seq_len=32, hidden_size=hidden, intermediate_size=hidden,
                        n_q_heads=n_qh, n_kv_heads=n_kvh, head_dim=head_dim,
                        batch_size=1, split_kv=1, split_k=1,
                        eps=1e-5, inv_sqrt_d=1.0 / math.sqrt(head_dim), mix_scale=1.0,
                        neg_two_log2_theta_over_d=-2.0 * math.log2(10000.0) / head_dim,
                    )
                    sc_b = cg_ffi.CgLayerScratch(
                        ping_q=b["d_ping_q"], ping_scales=b["d_ping_sc"],
                        pong_q=d_pong_b, pong_scales=d_pong_sc_b,
                        act_q=b["d_act_q"], act_scale_f32=b["d_act_sc"],
                        k_in=b["d_k_in"], v_in=b["d_v_in"],
                        k_scales_in=b["d_k_sc"], v_scales_in=b["d_v_sc"],
                        q_q=b["d_q_q"], q_scales_ue8m7=b["d_q_sc"],
                        part_o=b["d_part_o"], part_m=b["d_part_m"], part_l=b["d_part_l"],
                    )

                    rt.exec_decode(w, kv, sc_b, step)
                    rt.sync()
                    ref_q = rt.d2h(d_pong_b, out_q_bytes)
                    ref_sc = rt.d2h(d_pong_sc_b, out_sc_bytes)
                    self.assertNotEqual(ref_q, bytes(out_q_bytes))

                    # (d) Live cg_exec_layer_decode_while_build_graph (3 iterations in ONE graph launch)
                    seed, max_steps = 0x3C6EF372, 3
                    rt.h2d(d_state, struct.pack("<iiiiI", 0, max_steps, 0, 1, seed))
                    rt.memset_zero(d_ring, 256)
                    rt.h2d(d_m, struct.pack("<i", 11))
                    rt.memset_zero(d_pong_b, out_q_bytes)
                    rt.memset_zero(d_pong_sc_b, out_sc_bytes)
                    wdesc = cg_ffi.CgL2WhileDesc(state_ptr=d_state, ring_out_ptr=d_ring, d_m_ptr=d_m, ring_cap=4)
                    while_gexec = rt.exec_decode_while_build_graph(w, kv, sc_b, step, wdesc, stream)
                    self.assertGreater(while_gexec, 0)
                    rt.graph_launch(while_gexec, stream)
                    rt.sync(stream)
                    st_out = struct.unpack("<iiiiI", rt.d2h(d_state, 20))
                    ring_out = struct.unpack(f"<{max_steps}I", rt.d2h(d_ring, max_steps * 4))
                    self.assertEqual(st_out[0], max_steps, f"expected {max_steps} iters, got {st_out}")
                    expected_ring = tuple(((seed ^ (i * 0x9E3779B9) ^ 11) & 0xFFFFFFFF) for i in range(max_steps))
                    self.assertEqual(ring_out, expected_ring)
                    self.assertEqual(rt.d2h(d_pong_b, out_q_bytes), ref_q)
                    self.assertEqual(rt.d2h(d_pong_sc_b, out_sc_bytes), ref_sc)

                    # (e) Live cg_exec_token_step: embed_lookup -> layer_decode -> lm_head_screen -> gpu_sample
                    d_tok_ids = _a(16)
                    d_embed_tbl = _a(vocab_size * embed_row_bytes)
                    d_embed_y = _a(hidden)
                    d_embed_sc = _a(16)
                    d_lm_w = _a(vocab_size * k_dim_lm)
                    d_lm_wsc = _a(vocab_size * (k_dim_lm // 32) * 2)
                    d_lm_bound = _a(vocab_size * 4)
                    d_lm_x = _a(k_dim_lm)
                    d_lm_xsc = _a(4)
                    d_lm_seed = _a(16)
                    d_lm_val = _a(16 * 4)
                    d_lm_idx = _a(16 * 4)
                    d_logits = _a(vocab_size * 4)
                    d_out_tok_eager = _a(16)
                    d_out_tok_graph = _a(16)

                    rt.h2d(d_tok_ids, struct.pack("<i", 5))
                    rt.h2d(d_embed_tbl, bytes(((i * 23 + 9) % 71) & 0xFF for i in range(vocab_size * embed_row_bytes)))
                    rt.h2d(d_lm_w, bytes((i * 17 + 3) & 0xFF for i in range(vocab_size * k_dim_lm)))
                    rt.h2d(d_lm_wsc, struct.pack(f"<{vocab_size * (k_dim_lm // 32)}H", *([0x3C00] * (vocab_size * (k_dim_lm // 32)))))
                    rt.h2d(d_lm_bound, struct.pack(f"<{vocab_size}f", *([10.0] * vocab_size)))
                    rt.h2d(d_lm_x, bytes(((i * 5 + 1) % 31) & 0xFF for i in range(k_dim_lm)))
                    rt.h2d(d_lm_xsc, struct.pack("<f", 0.25))
                    rt.h2d(d_lm_seed, struct.pack("<f", -1e9))
                    # Make token 173 uniquely dominant in logits so greedy/top-k sampling is deterministic
                    logits_host = [-5.0 + 0.01 * (i % 50) for i in range(vocab_size)]
                    logits_host[173] = 42.0
                    rt.h2d(d_logits, struct.pack(f"<{vocab_size}f", *logits_host))

                    tdesc_eager = cg_ffi.CgTokenStepDesc(
                        layer_w=ctypes.addressof(w),
                        kv=ctypes.addressof(kv),
                        sc=ctypes.addressof(sc_b),
                        step=ctypes.addressof(step),
                        token_ids=d_tok_ids, table_bytes=d_embed_tbl,
                        embed_y_out=d_embed_y, embed_y_scales=d_embed_sc,
                        lm_w_q_u4=d_lm_w, lm_w_scales_f16=d_lm_wsc, lm_w_row_bound=d_lm_bound,
                        lm_x_q_u4=d_lm_x, lm_x_scales=d_lm_xsc, lm_seed_best_ptr=d_lm_seed,
                        lm_out_cta_val=d_lm_val, lm_out_cta_idx=d_lm_idx,
                        logits=d_logits, out_token_ids=d_out_tok_eager,
                        rng_seed=12345, step_offset=0,
                        n_tokens=1, n_batch=1, vocab_size=vocab_size, d_dim=hidden,
                        row_bytes=embed_row_bytes, embed_fmt=0,
                        lm_k_dim=k_dim_lm, lm_grid_x=4, lm_x_norm=1.0,
                        hist_len=0, inv_temp=1.0, rep_penalty=1.0,
                        freq_penalty=0.0, pres_penalty=0.0, top_k=1, top_p=1.0,
                        min_p=0.0, rectifier_pen=0.0, repeat_triggered=0,
                    )
                    rt.memset_zero(d_embed_y, hidden)
                    rt.memset_zero(d_pong_b, out_q_bytes)
                    rt.memset_zero(d_lm_val, 16)
                    rt.memset_zero(d_out_tok_eager, 16)
                    rt.exec_token_step(tdesc_eager, stream)
                    rt.sync(stream)
                    eager_embed = rt.d2h(d_embed_y, hidden)
                    eager_val = rt.d2h(d_lm_val, 16)
                    eager_tok = struct.unpack("<i", rt.d2h(d_out_tok_eager, 4))[0]
                    self.assertNotEqual(eager_embed, bytes(hidden), "embed_lookup did not write output")
                    self.assertEqual(eager_tok, 173, f"expected greedy sampled token 173, got {eager_tok}")

                    tdesc_graph = cg_ffi.CgTokenStepDesc()
                    ctypes.memmove(ctypes.byref(tdesc_graph), ctypes.byref(tdesc_eager), ctypes.sizeof(tdesc_eager))
                    tdesc_graph.out_token_ids = d_out_tok_graph
                    rt.memset_zero(d_embed_y, hidden)
                    rt.memset_zero(d_pong_b, out_q_bytes)
                    rt.memset_zero(d_lm_val, 16)
                    rt.memset_zero(d_out_tok_graph, 16)
                    tok_gexec = rt.exec_token_step_capture_graph(tdesc_graph, stream)
                    rt.graph_launch(tok_gexec, stream)
                    rt.sync(stream)
                    self.assertEqual(rt.d2h(d_embed_y, hidden), eager_embed)
                    self.assertEqual(rt.d2h(d_pong_b, out_q_bytes), ref_q)
                    self.assertEqual(rt.d2h(d_lm_val, 16), eager_val)
                    graph_tok = struct.unpack("<i", rt.d2h(d_out_tok_graph, 4))[0]
                    self.assertEqual(graph_tok, eager_tok)
                finally:
                    if tok_gexec:
                        rt.graph_destroy(tok_gexec)
                    if while_gexec:
                        rt.graph_destroy(while_gexec)
                    rt.stream_destroy(stream)
                    for p in allocs:
                        rt.free(p)


if __name__ == "__main__":
    unittest.main()
