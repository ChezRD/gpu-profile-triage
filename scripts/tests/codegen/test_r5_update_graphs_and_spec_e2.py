"""Round 5 Task E2.2 tests: DRY *_update_graph across all executors, attn_verify i8 bind, and cg_exec_spec_step."""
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

_EXPECTED_UPDATE_EXPORTS = (
    "cg_exec_layer_decode_update_graph",
    "cg_exec_layer_prefill_update_graph",
    "cg_exec_layer_verify_update_graph",
    "cg_exec_layer_moe_update_graph",
    "cg_exec_layer_gdn_update_graph",
    "cg_exec_vision_block_update_graph",
    "cg_exec_train_step_update_graph",
    "cg_exec_frontier_layer_update_graph",
    "cg_exec_diffusion_block_step_update_graph",
    "cg_exec_l2_sublayer_ffn_update_graph",
    "cg_exec_token_step_update_graph",
    "cg_exec_spec_step",
    "cg_exec_spec_step_capture_graph",
    "cg_exec_spec_step_update_graph",
)

_EXPECTED_FFI_METHODS = (
    "exec_decode_update_graph",
    "exec_prefill_update_graph",
    "exec_verify_update_graph",
    "exec_moe_update_graph",
    "exec_gdn_update_graph",
    "exec_vision_update_graph",
    "exec_train_step_update_graph",
    "exec_frontier_update_graph",
    "exec_diffusion_update_graph",
    "exec_l2_sublayer_ffn_update_graph",
    "exec_token_step_update_graph",
    "exec_spec_step",
    "exec_spec_step_capture_graph",
    "exec_spec_step_update_graph",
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


def _compile_c11_strict(common_dir: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            "cc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", "-fsyntax-only",
            f"-I{common_dir}", str(common_dir / "cg_pipeline_exec.c"),
        ],
        text=True, capture_output=True, check=False,
    )


def _verify_struct_parity(tc: unittest.TestCase, common_dir: Path, td: Path, struct_name: str, py_cls) -> None:
    lines = [
        "#include <stddef.h>",
        "#include <stdio.h>",
        '#include "cg_pipeline_api.h"',
        "int main(void) {",
        f'    printf("SIZE %zu\\n", sizeof({struct_name}));',
    ]
    for fnm, _ in py_cls._fields_:
        lines.append(f'    printf("{fnm} %zu\\n", offsetof({struct_name}, {fnm}));')
    lines.append("    return 0;\n}")
    cp = td / f"sz_{struct_name}.c"
    exe = td / f"sz_{struct_name}"
    cp.write_text("\n".join(lines), encoding="utf-8")
    subprocess.run(
        ["cc", "-std=c11", "-Wall", "-Wextra", "-Werror", f"-I{common_dir}", str(cp), "-o", str(exe)],
        check=True, capture_output=True, text=True,
    )
    out = subprocess.run([str(exe)], check=True, capture_output=True, text=True).stdout
    parsed = dict(line.split() for line in out.strip().splitlines())
    tc.assertEqual(ctypes.sizeof(py_cls), int(parsed["SIZE"]), f"{struct_name} sizeof mismatch")
    for fnm, _ in py_cls._fields_:
        tc.assertEqual(getattr(py_cls, fnm).offset, int(parsed[fnm]), f"{struct_name}.{fnm} offset mismatch")


class UpdateGraphsAndSpecE2Tests(unittest.TestCase):
    """Contract tests for Round 5 Task E2.2."""

    def _require_gpu(self) -> None:
        dev = probe_live_cuda_device()
        if dev is None or int(dev.get("sm_num") or 0) < 89 or not shutil.which("nvcc"):
            self.skipTest("requires live sm_89+ GPU and nvcc")

    def test_01_all_8_profiles_strict_c11_compile_and_update_exports(self) -> None:
        profiles = [
            ("llm_dense", "L2"),
            ("llm_speculative", "L1"),
            ("llm_moe", "L1"),
            ("llm_hybrid_gdn", "L1"),
            ("vlm", "L1"),
            ("train_full", "L1"),
            ("llm_frontier", "L1"),
            ("llm_diffusion", "L1"),
        ]
        with tempfile.TemporaryDirectory(prefix="gd_e22_c11_") as td:
            for prof, fl in profiles:
                od = Path(td) / f"{prof}_{fl}"
                man = emit_multirung_bundle(
                    out_dir=od, rungs="r2b_ada", fusion_level=fl,
                    profile=prof, variants="1", verify=False, emit_py_demo=True,
                )
                self.assertTrue(man.get("passed"), f"{prof}/{fl} emit failed")
                common = od / "common"
                r = _compile_c11_strict(common)
                self.assertEqual(r.returncode, 0, f"{prof}/{fl} -std=c11 -Werror failed:\n{r.stderr}")

                api_h = (common / "cg_pipeline_api.h").read_text(encoding="utf-8")
                exec_c = (common / "cg_pipeline_exec.c").read_text(encoding="utf-8")
                for sym in _EXPECTED_UPDATE_EXPORTS:
                    self.assertIn(f"{sym}(", api_h, f"{prof}/{fl} missing decl {sym}")
                self.assertIn("cg_pipe_end_update_or_abort", exec_c)
                self.assertIn("CG_DEFINE_UPDATE_LAYER_FN(", exec_c)
                self.assertIn("CG_DEFINE_UPDATE_DESC_FN(", exec_c)
                self.assertNotIn("@@", exec_c, f"{prof}/{fl} has unexpanded @@ token")

            cg_ffi = _load_cg_ffi(Path(td) / "llm_speculative_L1")
            self.assertTrue(hasattr(cg_ffi, "CgSpecExecDesc"))
            for meth in _EXPECTED_FFI_METHODS:
                self.assertTrue(hasattr(cg_ffi.CgRuntime, meth), f"CgRuntime missing {meth}")

        # Forward-compat i8_ue8m7 binding check on @@BIND_ATTN_VERIFY@@
        av_c = render_cg_pipeline_exec_c(
            roles_spec={
                "attn_verify": {
                    "c_abi_params": [
                        {"name": "q_q", "ptr_depth": 1},
                        {"name": "d_out_q", "ptr_depth": 1},
                        {"name": "d_out_scales", "ptr_depth": 1},
                        {"name": "out_f32", "ptr_depth": 1},
                    ],
                }
            }
        )
        self.assertIn("va.d_out_q = sc->pong_q;", av_c)
        self.assertIn("va.d_out_scales = sc->pong_scales;", av_c)
        self.assertIn("va.out_f32 = sc->d_out_f32;", av_c)

    def test_02_spec_exec_desc_sizeof_and_offset_parity(self) -> None:
        with tempfile.TemporaryDirectory(prefix="gd_e22_sz_") as td:
            od = Path(td) / "spec"
            emit_multirung_bundle(
                out_dir=od, rungs="r2b_ada", fusion_level="L1",
                profile="llm_speculative", variants="1", verify=False, emit_py_demo=True,
            )
            cg_ffi = _load_cg_ffi(od)
            self.assertTrue(hasattr(cg_ffi, "CgSpecExecDesc"))
            _verify_struct_parity(self, od / "common", Path(td), "CgSpecExecDesc", cg_ffi.CgSpecExecDesc)

    def test_03_live_prefill_update_graph_swap(self) -> None:
        self._require_gpu()
        with tempfile.TemporaryDirectory(prefix="gd_e22_pf_") as td:
            od = Path(td) / "l2"
            emit_multirung_bundle(
                out_dir=od, rungs="r2b_ada", fusion_level="L2",
                profile="llm_dense", variants="1", verify=False, emit_py_demo=True,
            )
            br = build_bundle(od, rungs="r2b_ada")
            self.assertTrue(br["passed"], br.get("failures"))
            cg_ffi = _load_cg_ffi(od)

            n_tok, hidden, n_qh, n_kvh, head_dim = 4, 128, 2, 2, 128
            seq_len, max_pages = 32, 4
            out_q_bytes = n_tok * n_qh * head_dim
            out_sc_bytes = n_tok * n_qh * 2
            in_kv_elems = seq_len * n_kvh * head_dim
            in_kv_sc = seq_len * n_kvh

            with cg_ffi.CgRuntime(br["runtime_so"], od, device_id=0) as rt:
                stream = rt.stream_create()
                allocs: list[int] = []
                gexec = 0
                try:
                    def _a(nb: int) -> int:
                        p = rt.alloc(max(256, nb))
                        rt.memset_zero(p, max(256, nb))
                        allocs.append(p)
                        return p

                    d_ping_q = _a(n_tok * hidden)
                    d_ping_sc = _a(256)
                    d_act_q = _a(n_tok * hidden)
                    d_act_sc = _a(256)
                    d_gam = _a(head_dim * 4)
                    d_q_q = _a(n_tok * n_qh * head_dim)
                    d_q_sc = _a(256)
                    d_q_sc_f32 = _a(n_tok * n_qh * 4)
                    d_k_in = _a(in_kv_elems)
                    d_v_in = _a(in_kv_elems)
                    d_k_sc = _a(in_kv_sc * 2)
                    d_v_sc = _a(in_kv_sc * 2)
                    d_k_sc_f32 = _a(in_kv_sc * 4)
                    d_v_sc_f32 = _a(in_kv_sc * 4)
                    d_k_mean = _a(n_kvh * head_dim * 4)
                    d_kv_pg = _a(n_kvh * max_pages * 8192)
                    d_k_b1 = _a(n_kvh * seq_len * (head_dim // 32) * 4)
                    d_bt = _a(256)
                    d_pos = _a(seq_len * 4)
                    d_sm = _a(seq_len * 4)
                    d_pong_a, d_sc_a = _a(out_q_bytes), _a(out_sc_bytes)
                    d_pong_b, d_sc_b = _a(out_q_bytes), _a(out_sc_bytes)

                    rt.h2d(d_ping_q, bytes((((i * 13 + 3) % 61) - 30) & 0xFF for i in range(n_tok * hidden)))
                    rt.h2d(d_ping_sc, struct.pack(f"<{n_tok}H", *([0x3F80] * n_tok)))
                    rt.h2d(d_gam, struct.pack(f"<{head_dim}f", *[0.6 + 0.004 * (i % 24) for i in range(head_dim)]))
                    rt.h2d(d_q_q, bytes((((i * 11 + 5) % 51) - 25) & 0xFF for i in range(n_tok * n_qh * head_dim)))
                    rt.h2d(d_q_sc, struct.pack(f"<{n_tok * n_qh}H", *([0x3F80] * (n_tok * n_qh))))
                    rt.h2d(d_q_sc_f32, struct.pack(f"<{n_tok * n_qh}f", *([0.25] * (n_tok * n_qh))))
                    rt.h2d(d_k_in, bytes((((i * 7 + 3) % 41) - 20) & 0xFF for i in range(in_kv_elems)))
                    rt.h2d(d_v_in, bytes((((i * 5 + 9) % 41) - 20) & 0xFF for i in range(in_kv_elems)))
                    rt.h2d(d_k_sc, struct.pack(f"<{in_kv_sc}H", *([0x3F80] * in_kv_sc)))
                    rt.h2d(d_v_sc, struct.pack(f"<{in_kv_sc}H", *([0x3F80] * in_kv_sc)))
                    rt.h2d(d_k_sc_f32, struct.pack(f"<{in_kv_sc}f", *([0.25] * in_kv_sc)))
                    rt.h2d(d_v_sc_f32, struct.pack(f"<{in_kv_sc}f", *([0.25] * in_kv_sc)))
                    rt.h2d(d_pos, struct.pack(f"<{seq_len}i", *range(seq_len)))
                    rt.h2d(d_sm, struct.pack(f"<{seq_len}i", *range(seq_len)))
                    rt.h2d(d_bt, struct.pack(f"<{n_kvh * max_pages}i", *[i % max_pages for i in range(n_kvh * max_pages)]))

                    w = cg_ffi.CgLayerWeights(norm_attn_gamma=d_gam, qk_gamma_k=d_gam, qk_gamma_v=d_gam, k_mean=d_k_mean)
                    kv = cg_ffi.CgKvView(kv_pages=d_kv_pg, k_b1=d_k_b1, block_tables=d_bt, slot_mapping=d_sm, pos=d_pos, max_pages=max_pages, page_tokens=32, rotary_dim=64)
                    step = cg_ffi.CgStepDesc(n_tokens=n_tok, seq_len=seq_len, hidden_size=hidden, intermediate_size=hidden, n_q_heads=n_qh, n_kv_heads=n_kvh, head_dim=head_dim, batch_size=1, split_kv=1, split_k=1, eps=1e-5, inv_sqrt_d=1.0 / math.sqrt(head_dim), mix_scale=1.0, neg_two_log2_theta_over_d=-2.0 * math.log2(10000.0) / head_dim)
                    sc_a = cg_ffi.CgLayerScratch(ping_q=d_ping_q, ping_scales=d_ping_sc, pong_q=d_pong_a, pong_scales=d_sc_a, act_q=d_act_q, act_scale_f32=d_act_sc, k_in=d_k_in, v_in=d_v_in, k_scales_in=d_k_sc, v_scales_in=d_v_sc, q_q=d_q_q, q_scales_ue8m7=d_q_sc, q_scales_f32=d_q_sc_f32, k_scales_f32=d_k_sc_f32, v_scales_f32=d_v_sc_f32)
                    sc_b = cg_ffi.CgLayerScratch(ping_q=d_ping_q, ping_scales=d_ping_sc, pong_q=d_pong_b, pong_scales=d_sc_b, act_q=d_act_q, act_scale_f32=d_act_sc, k_in=d_k_in, v_in=d_v_in, k_scales_in=d_k_sc, v_scales_in=d_v_sc, q_q=d_q_q, q_scales_ue8m7=d_q_sc, q_scales_f32=d_q_sc_f32, k_scales_f32=d_k_sc_f32, v_scales_f32=d_v_sc_f32)

                    rt.exec_prefill(w, kv, sc_a, step)
                    rt.sync()
                    ref_q, ref_sc = rt.d2h(d_pong_a, out_q_bytes), rt.d2h(d_sc_a, out_sc_bytes)
                    self.assertNotEqual(ref_q, bytes(out_q_bytes))

                    rt.memset_zero(d_pong_a, out_q_bytes)
                    rt.memset_zero(d_sc_a, out_sc_bytes)
                    gexec = rt.exec_prefill_capture_graph(w, kv, sc_a, step, stream)
                    rt.graph_launch(gexec, stream)
                    rt.sync(stream)
                    self.assertEqual(rt.d2h(d_pong_a, out_q_bytes), ref_q)
                    self.assertEqual(rt.d2h(d_sc_a, out_sc_bytes), ref_sc)

                    # Fail-closed invalid step must return -1 and cleanly abort partial raw CgGraph*
                    bad_step = cg_ffi.CgStepDesc(n_tokens=0, seq_len=seq_len, hidden_size=hidden, n_q_heads=n_qh, n_kv_heads=n_kvh, head_dim=head_dim)
                    reinst_bad = ctypes.c_int32(-1)
                    self.assertEqual(
                        rt._lib.cg_exec_layer_prefill_update_graph(
                            rt._ctx, ctypes.c_void_p(gexec), ctypes.byref(w), ctypes.byref(kv),
                            ctypes.byref(sc_b), ctypes.byref(bad_step), ctypes.c_void_p(stream), ctypes.byref(reinst_bad),
                        ),
                        -1,
                    )
                    self.assertEqual(reinst_bad.value, 0)

                    # In-place swap A -> B
                    rt.memset_zero(d_pong_a, out_q_bytes)
                    rt.memset_zero(d_sc_a, out_sc_bytes)
                    rt.memset_zero(d_pong_b, out_q_bytes)
                    rt.memset_zero(d_sc_b, out_sc_bytes)
                    rc, reinst = rt.exec_prefill_update_graph(gexec, w, kv, sc_b, step, stream)
                    self.assertEqual(rc, 0)
                    self.assertFalse(reinst)
                    rt.graph_launch(gexec, stream)
                    rt.sync(stream)
                    self.assertEqual(rt.d2h(d_pong_b, out_q_bytes), ref_q)
                    self.assertEqual(rt.d2h(d_sc_b, out_sc_bytes), ref_sc)
                    self.assertEqual(rt.d2h(d_pong_a, out_q_bytes), bytes(out_q_bytes), "buffer A modified after prefill update")
                finally:
                    if gexec:
                        rt.graph_destroy(gexec)
                    rt.stream_destroy(stream)
                    for p in allocs:
                        rt.free(p)

    def test_04_live_train_step_update_graph_swap(self) -> None:
        self._require_gpu()
        with tempfile.TemporaryDirectory(prefix="gd_e22_tr_") as td:
            od = Path(td) / "train"
            emit_multirung_bundle(
                out_dir=od, rungs="r2b_ada", fusion_level="L1",
                profile="train_full", variants="1", verify=False, emit_py_demo=True,
            )
            br = build_bundle(od, rungs="r2b_ada")
            self.assertTrue(br["passed"], br.get("failures"))
            cg_ffi = _load_cg_ffi(od)

            n_rows, vocab_size, n_parts = 4, 128, 2
            n_elems = n_rows * vocab_size
            logits_h = [math.sin(0.19 * (r * 11 + v) + 0.2) * 2.1 for r in range(n_rows) for v in range(vocab_size)]
            targets_h = [5, 33, 88, 121]

            with cg_ffi.CgRuntime(br["runtime_so"], od, device_id=0) as rt:
                stream = rt.stream_create()
                allocs: list[int] = []
                gexec = 0
                try:
                    def _a(nb: int) -> int:
                        p = rt.alloc(max(256, nb))
                        rt.memset_zero(p, max(256, nb))
                        allocs.append(p)
                        return p

                    d_logits, d_targets = _a(n_elems * 4), _a(n_rows * 4)
                    rt.h2d(d_logits, struct.pack(f"<{n_elems}f", *logits_h))
                    rt.h2d(d_targets, struct.pack(f"<{n_rows}i", *targets_h))

                    d_dl_a, d_ls_a, d_psq_a, d_pmx_a = _a(n_elems * 4), _a(n_rows * 4), _a(n_parts * 4), _a(n_parts * 4)
                    d_dl_b, d_ls_b, d_psq_b, d_pmx_b = _a(n_elems * 4), _a(n_rows * 4), _a(n_parts * 4), _a(n_parts * 4)

                    desc_a = cg_ffi.CgTrainExecDesc(
                        logits=d_logits, targets=d_targets, dlogits=d_dl_a, losses=d_ls_a,
                        grad_buf=0, part_sq=d_psq_a, part_max=d_pmx_a,
                        n_rows=n_rows, vocab_size=vocab_size, n_grad_elems=n_elems, n_grad_parts=n_parts, inv_active_rows=0.25,
                    )
                    desc_b = cg_ffi.CgTrainExecDesc(
                        logits=d_logits, targets=d_targets, dlogits=d_dl_b, losses=d_ls_b,
                        grad_buf=0, part_sq=d_psq_b, part_max=d_pmx_b,
                        n_rows=n_rows, vocab_size=vocab_size, n_grad_elems=n_elems, n_grad_parts=n_parts, inv_active_rows=0.25,
                    )

                    rt.exec_train_step(desc_a, stream)
                    rt.sync(stream)
                    ref_dl = rt.d2h(d_dl_a, n_elems * 4)
                    ref_ls = rt.d2h(d_ls_a, n_rows * 4)
                    ref_psq = rt.d2h(d_psq_a, n_parts * 4)
                    ref_pmx = rt.d2h(d_pmx_a, n_parts * 4)
                    self.assertNotEqual(ref_dl, bytes(n_elems * 4))

                    gexec = rt.exec_train_step_capture_graph(desc_a, stream)
                    for p, nb in ((d_dl_a, n_elems * 4), (d_ls_a, n_rows * 4), (d_psq_a, n_parts * 4), (d_pmx_a, n_parts * 4)):
                        rt.memset_zero(p, nb)
                    rc, reinst = rt.exec_train_step_update_graph(gexec, desc_b, stream)
                    self.assertEqual(rc, 0)
                    self.assertFalse(reinst)
                    rt.graph_launch(gexec, stream)
                    rt.sync(stream)
                    self.assertEqual(rt.d2h(d_dl_b, n_elems * 4), ref_dl)
                    self.assertEqual(rt.d2h(d_ls_b, n_rows * 4), ref_ls)
                    self.assertEqual(rt.d2h(d_psq_b, n_parts * 4), ref_psq)
                    self.assertEqual(rt.d2h(d_pmx_b, n_parts * 4), ref_pmx)
                    self.assertEqual(rt.d2h(d_dl_a, n_elems * 4), bytes(n_elems * 4), "buffer A modified after train update")
                finally:
                    if gexec:
                        rt.graph_destroy(gexec)
                    rt.stream_destroy(stream)
                    for p in allocs:
                        rt.free(p)

    def test_05_live_spec_step_capture_and_update_graph(self) -> None:
        self._require_gpu()
        with tempfile.TemporaryDirectory(prefix="gd_e22_spec_") as td:
            od = Path(td) / "spec"
            emit_multirung_bundle(
                out_dir=od, rungs="r2b_ada", fusion_level="L1",
                profile="llm_speculative", variants="1", verify=False, emit_py_demo=True,
            )
            br = build_bundle(od, rungs="r2b_ada")
            self.assertTrue(br["passed"], br.get("failures"))
            cg_ffi = _load_cg_ffi(od)

            with cg_ffi.CgRuntime(br["runtime_so"], od, device_id=0) as rt:
                stream = rt.stream_create()
                allocs: list[int] = []
                gexec = 0
                try:
                    def _a(nb: int) -> int:
                        p = rt.alloc(max(256, nb))
                        rt.memset_zero(p, max(256, nb))
                        allocs.append(p)
                        return p

                    # Fail-closed NULL & empty-desc checks
                    out_g = ctypes.c_void_p()
                    empty = cg_ffi.CgSpecExecDesc()
                    reinst_z = ctypes.c_int32(-1)
                    self.assertEqual(rt._lib.cg_exec_spec_step(None, None, ctypes.c_void_p(stream)), -1)
                    self.assertEqual(rt._lib.cg_exec_spec_step(rt._ctx, ctypes.byref(empty), ctypes.c_void_p(stream)), -1)
                    self.assertEqual(rt._lib.cg_exec_spec_step_capture_graph(None, None, ctypes.c_void_p(stream), ctypes.byref(out_g)), -1)
                    self.assertEqual(rt._lib.cg_exec_spec_step_update_graph(None, None, None, ctypes.c_void_p(stream), ctypes.byref(reinst_z)), -1)

                    m_verify = 4
                    d_draft = _a(64)
                    d_target = _a(64)
                    rt.h2d(d_draft, struct.pack("<4i", 11, 22, 33, 44))
                    rt.h2d(d_target, struct.pack("<4i", 11, 22, 99, 44))

                    def _make_set():
                        return {
                            "out": _a(64), "m": _a(16), "kv_pos": _a(16),
                            "gdn_rb": _a(16), "gdn_rbs": _a(16), "upd_ckv": _a(16),
                            "fault": _a(16), "idx_pos": _a(16), "idx_rb": _a(16),
                            "eos": _a(16), "b_in": _a(16), "tree_m": _a(16),
                            "n_acc": _a(16), "n_emit": _a(16),
                        }

                    sa = _make_set()
                    sb = _make_set()

                    def _reset(s: dict[str, int], base_pos: int) -> None:
                        for k, p in s.items():
                            rt.memset_zero(p, 64 if k == "out" else 16)
                        rt.h2d(s["kv_pos"], struct.pack("<i", base_pos))

                    def _desc(s: dict[str, int]):
                        return cg_ffi.CgSpecExecDesc(
                            draft_token_ids=d_draft, target_token_ids=d_target,
                            out_token_ids=s["out"], d_m_ptr=s["m"], d_kv_pos=s["kv_pos"],
                            d_gdn_rollback=s["gdn_rb"], d_gdn_rollback_steps=s["gdn_rbs"],
                            d_update_coarse_kv=s["upd_ckv"], d_fault_code=s["fault"],
                            d_indexer_rollback_pos=s["idx_pos"], d_indexer_do_rollback=s["idx_rb"],
                            d_eos_seen=s["eos"], d_b_in=s["b_in"], d_tree_m=s["tree_m"],
                            d_n_accepted=s["n_acc"], d_n_emitted=s["n_emit"],
                            m_verify=m_verify, vocab_size=128, eos_token_id=2,
                            swa_win=16, swa_cap=64, rng_seed=0, step_offset=0,
                        )

                    def _check_outputs(s: dict[str, int], base_pos: int, label: str) -> None:
                        self.assertEqual(struct.unpack("<i", rt.d2h(s["fault"], 4))[0], 0, label)
                        self.assertEqual(struct.unpack("<i", rt.d2h(s["n_acc"], 4))[0], 2, label)
                        self.assertEqual(struct.unpack("<i", rt.d2h(s["n_emit"], 4))[0], 3, label)
                        self.assertEqual(struct.unpack("<3i", rt.d2h(s["out"], 12)), (11, 22, 99), label)
                        self.assertEqual(struct.unpack("<i", rt.d2h(s["kv_pos"], 4))[0], base_pos + 3, label)
                        self.assertEqual(struct.unpack("<i", rt.d2h(s["upd_ckv"], 4))[0], 1, label)
                        self.assertEqual(struct.unpack("<i", rt.d2h(s["gdn_rb"], 4))[0], 1, label)
                        self.assertEqual(struct.unpack("<i", rt.d2h(s["gdn_rbs"], 4))[0], 2, label)
                        self.assertEqual(struct.unpack("<i", rt.d2h(s["idx_rb"], 4))[0], 1, label)
                        self.assertEqual(struct.unpack("<i", rt.d2h(s["idx_pos"], 4))[0], base_pos + 3, label)

                    da, db = _desc(sa), _desc(sb)
                    _reset(sa, 10)
                    rt.exec_spec_step(da, stream)
                    rt.sync(stream)
                    _check_outputs(sa, 10, "eager")

                    _reset(sa, 10)
                    gexec = rt.exec_spec_step_capture_graph(da, stream)
                    self.assertGreater(gexec, 0)
                    rt.graph_launch(gexec, stream)
                    rt.sync(stream)
                    _check_outputs(sa, 10, "capture")

                    _reset(sa, 10)
                    _reset(sb, 25)
                    rc, reinst = rt.exec_spec_step_update_graph(gexec, db, stream)
                    self.assertEqual(rc, 0)
                    self.assertFalse(reinst)
                    rt.graph_launch(gexec, stream)
                    rt.sync(stream)
                    _check_outputs(sb, 25, "update_b")
                    self.assertEqual(rt.d2h(sa["out"], 12), bytes(12), "set A modified after spec update")
                    self.assertEqual(struct.unpack("<i", rt.d2h(sa["n_acc"], 4))[0], 0, "set A n_acc modified")
                finally:
                    if gexec:
                        rt.graph_destroy(gexec)
                    rt.stream_destroy(stream)
                    for p in allocs:
                        rt.free(p)


if __name__ == "__main__":
    unittest.main()
