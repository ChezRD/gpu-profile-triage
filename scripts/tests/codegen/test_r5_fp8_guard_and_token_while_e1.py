"""Round 5 Task E1.2 tests: FP8->INT8 C11 fail-closed guards, train_step capture/FFI parity, and token_step WHILE graph."""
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


def _reference_ce_and_grad_norm(
    logits: list[float], targets: list[int], n_rows: int, vocab_size: int, inv_active_rows: float,
) -> tuple[list[float], list[float], float, float]:
    losses: list[float] = []
    dlogits: list[float] = [0.0] * (n_rows * vocab_size)
    for r in range(n_rows):
        row = logits[r * vocab_size : (r + 1) * vocab_size]
        tgt = targets[r]
        m = max(row)
        exps = [math.exp(z - m) for z in row]
        gl = sum(exps)
        losses.append((m - row[tgt]) + math.log(gl))
        for v in range(vocab_size):
            p = exps[v] / gl
            dlogits[r * vocab_size + v] = (p - (1.0 if v == tgt else 0.0)) * inv_active_rows
    part_sq = sum(g * g for g in dlogits)
    part_max = max(abs(g) for g in dlogits)
    return losses, dlogits, part_sq, part_max


class Fp8GuardAndTokenWhileE1Tests(unittest.TestCase):
    """Contract tests for Round 5 Task E1.2."""

    def _require_gpu(self) -> None:
        dev = probe_live_cuda_device()
        if dev is None or int(dev.get("sm_num") or 0) < 89 or not shutil.which("nvcc"):
            self.skipTest("requires live sm_89+ GPU and nvcc")

    def test_01_fp8_guards_macros_and_strict_c11_compile(self) -> None:
        cases = [
            ("dense_l2", {"rungs": "r2b_ada", "fusion_level": "L2", "profile": "llm_dense"}, 0, 0),
            ("fp8_l1", {"rungs": "r2b_ada", "fusion_level": "L1", "profile": "llm_dense", "model_traits": "weight_quant=fp8_e4m3_b128"}, 1, 1),
            ("fp8_l2", {"rungs": "r2b_ada", "fusion_level": "L2", "profile": "llm_dense", "model_traits": "weight_quant=fp8_e4m3_b128"}, 1, 1),
            ("train_full", {"rungs": "r2b_ada", "fusion_level": "L1", "profile": "train_full"}, 0, 0),
        ]
        with tempfile.TemporaryDirectory(prefix="gd_e12_c11_") as td:
            for name, kw, exp_fp8, exp_f32 in cases:
                od = Path(td) / name
                man = emit_multirung_bundle(out_dir=od, variants="1", verify=False, emit_py_demo=True, **kw)
                self.assertTrue(man.get("passed"), f"{name} emit failed")
                common = od / "common"
                r = _compile_c11_strict(common)
                self.assertEqual(r.returncode, 0, f"{name} -std=c11 -Werror failed:\n{r.stderr}")

                exec_c = (common / "cg_pipeline_exec.c").read_text(encoding="utf-8")
                self.assertIn(f"#define CG_PIPE_NORM_IS_FP8 {exp_fp8}", exec_c, f"{name}: CG_PIPE_NORM_IS_FP8")
                self.assertIn(f"#define CG_PIPE_PROJ_DECODE_NEEDS_F32 {exp_f32}", exec_c, f"{name}: CG_PIPE_PROJ_DECODE_NEEDS_F32")
                if exp_fp8 == 1:
                    self.assertIn("na.gamma = gamma_ptr;", exec_c, f"{name}: FP8 norm_quant missing gamma binding")
                    self.assertIn("na.y_e4m3_u32 = sc->act_q;", exec_c, f"{name}: FP8 norm_quant missing y_e4m3_u32 binding")
                self.assertIn("#if CG_PIPE_HAS_PROJ_S4 && !CG_PIPE_NORM_IS_FP8", exec_c)
                self.assertIn("#if CG_PIPE_PROJ_DECODE_NEEDS_F32", exec_c)
                self.assertIn("if (sc->resid_f32 == 0u) return -1;", exec_c)

                api_h = (common / "cg_pipeline_api.h").read_text(encoding="utf-8")
                self.assertIn("cg_exec_train_step_capture_graph(", api_h)
                self.assertIn("cg_exec_token_step_while_build_graph(", api_h)

                cg_ffi = _load_cg_ffi(od)
                self.assertTrue(hasattr(cg_ffi, "CgTrainExecDesc"))
                for meth in ("exec_train_step", "exec_train_step_capture_graph", "exec_token_step_while_build_graph"):
                    self.assertTrue(hasattr(cg_ffi.CgRuntime, meth), f"{name}: CgRuntime missing {meth}")

        # Verify independent trigger conditions on synthetic roles_spec
        c_y_fp8 = render_cg_pipeline_exec_c(
            roles_spec={"norm_quant": {"mode": "custom", "c_abi_params": [{"name": "y_e4m3_u32", "ptr_depth": 1}]}}
        )
        self.assertIn("#define CG_PIPE_NORM_IS_FP8 1", c_y_fp8)
        c_mode_fp8 = render_cg_pipeline_exec_c(
            roles_spec={"norm_quant": {"mode": "rmsnorm_quant_fp8", "c_abi_params": [{"name": "y_q_u32", "ptr_depth": 1}]}}
        )
        self.assertIn("#define CG_PIPE_NORM_IS_FP8 1", c_mode_fp8)
        c_f32_only = render_cg_pipeline_exec_c(
            roles_spec={"proj_decode": {"c_abi_params": [{"name": "x_f32", "ptr_depth": 1}]}}
        )
        self.assertIn("#define CG_PIPE_PROJ_DECODE_NEEDS_F32 1", c_f32_only)
        c_f32_and_q = render_cg_pipeline_exec_c(
            roles_spec={"proj_decode": {"c_abi_params": [{"name": "x_f32", "ptr_depth": 1}, {"name": "x_q_u4", "ptr_depth": 1}]}}
        )
        self.assertIn("#define CG_PIPE_PROJ_DECODE_NEEDS_F32 0", c_f32_and_q)

    def test_02_train_exec_desc_sizeof_and_offset_parity(self) -> None:
        with tempfile.TemporaryDirectory(prefix="gd_e12_sz_") as td:
            od = Path(td) / "train"
            emit_multirung_bundle(
                out_dir=od, rungs="r2b_ada", fusion_level="L1",
                profile="train_full", variants="1", verify=False, emit_py_demo=True,
            )
            cg_ffi = _load_cg_ffi(od)
            self.assertTrue(hasattr(cg_ffi, "CgTrainExecDesc"))
            _verify_struct_parity(self, od / "common", Path(td), "CgTrainExecDesc", cg_ffi.CgTrainExecDesc)

    def test_03_live_fp8_fail_closed_and_no_proj_s4_dispatch(self) -> None:
        self._require_gpu()
        with tempfile.TemporaryDirectory(prefix="gd_e12_fp8_") as td:
            od = Path(td) / "fp8_l1"
            emit_multirung_bundle(
                out_dir=od, rungs="r2b_ada", fusion_level="L1",
                profile="llm_dense", model_traits="weight_quant=fp8_e4m3_b128",
                variants="1", verify=False, emit_py_demo=True,
            )
            br = build_bundle(od, rungs="r2b_ada")
            self.assertTrue(br["passed"], br.get("failures"))
            rt_so = Path(br["runtime_so"])
            cg_ffi = _load_cg_ffi(od)

            # Confirm static cg_pipe_run_proj_s4 was compiled OUT of the FP8 runtime library
            nm_out = subprocess.run(["nm", str(rt_so)], capture_output=True, text=True, check=True).stdout
            self.assertNotIn("cg_pipe_run_proj_s4", nm_out, "cg_pipe_run_proj_s4 must be compiled out when CG_PIPE_NORM_IS_FP8==1")

            with cg_ffi.CgRuntime(rt_so, od, device_id=0) as rt:
                stream = rt.stream_create()
                allocs: list[int] = []
                try:
                    def _a(nb: int) -> int:
                        p = rt.alloc(max(256, nb))
                        rt.memset_zero(p, max(256, nb))
                        allocs.append(p)
                        return p

                    n_tok, hidden, n_qh, n_kvh, head_dim, seq_len, max_pages = 1, 128, 2, 2, 128, 32, 4
                    d_ping_q = _a(n_tok * hidden)
                    d_ping_sc = _a(256)
                    d_act_q = _a(n_tok * hidden)
                    d_act_sc = _a(256)
                    d_d_out_f32 = _a(n_tok * (n_qh + 2 * n_kvh) * head_dim * 4)
                    d_w_qkv = _a(hidden * (n_qh + 2 * n_kvh) * head_dim)
                    d_w_qkv_sc = _a(256)
                    d_gam = _a(head_dim * 4)
                    d_q_q = _a(n_tok * n_qh * head_dim)
                    d_q_sc = _a(256)
                    d_part_o = _a(2 * n_tok * n_qh * head_dim * 4)
                    d_part_m = _a(256)
                    d_part_l = _a(256)
                    d_kv_pg = _a(n_kvh * max_pages * 8192)
                    d_k_b1 = _a(n_kvh * seq_len * (head_dim // 32) * 4)
                    d_bt = _a(256)
                    d_pos = _a(seq_len * 4)
                    d_sm = _a(seq_len * 4)
                    d_w_ffn = _a(hidden * hidden)
                    d_w_ffn_keep = _a(hidden * hidden)
                    d_ffn_keep_sc = _a(256)
                    d_x_keep = _a(hidden)
                    d_x_keep_sc = _a(256)

                    # Populate non-zero finite inputs so rmsnorm_quant_fp8 runs cleanly before proj_decode fails closed
                    rt.h2d(d_ping_q, bytes((((i * 11 + 5) % 41) - 20) & 0xFF for i in range(n_tok * hidden)))
                    rt.h2d(d_ping_sc, struct.pack("<H", 0x3F80))
                    rt.h2d(d_gam, struct.pack(f"<{head_dim}f", *[0.75 + 0.005 * (i % 16) for i in range(head_dim)]))

                    # Trigger proj_decode (n_tokens=1, pong_q=0, d_out_f32!=0) with resid_f32==0 -> MUST fail closed (-1)!
                    w = cg_ffi.CgLayerWeights(
                        norm_attn_gamma=d_gam,
                        w_qkv=cg_ffi.CgWeightDesc(data_ptr=d_w_qkv, scales_ptr=d_w_qkv_sc),
                        w_ffn=cg_ffi.CgWeightDesc(data_ptr=d_w_ffn, keeper_w_ptr=d_w_ffn_keep, keeper_scales_ptr=d_ffn_keep_sc),
                    )
                    kv = cg_ffi.CgKvView(
                        kv_pages=d_kv_pg, k_b1=d_k_b1, block_tables=d_bt, slot_mapping=d_sm, pos=d_pos,
                        max_pages=max_pages, page_tokens=32, rotary_dim=64,
                    )
                    sc_no_resid = cg_ffi.CgLayerScratch(
                        ping_q=d_ping_q, ping_scales=d_ping_sc, pong_q=0, pong_scales=0,
                        act_q=d_act_q, act_scale_f32=d_act_sc,
                        x_keep_u4=d_x_keep, x_keep_scale_f32=d_x_keep_sc,
                        q_q=d_q_q, q_scales_ue8m7=d_q_sc,
                        part_o=d_part_o, part_m=d_part_m, part_l=d_part_l,
                        d_out_f32=d_d_out_f32, resid_f32=0,
                    )
                    step = cg_ffi.CgStepDesc(
                        n_tokens=n_tok, seq_len=seq_len, hidden_size=hidden, intermediate_size=hidden,
                        n_q_heads=n_qh, n_kv_heads=n_kvh, head_dim=head_dim,
                        batch_size=1, split_kv=1, split_k=1,
                        eps=1e-5, inv_sqrt_d=1.0 / math.sqrt(head_dim), mix_scale=1.0,
                        neg_two_log2_theta_over_d=-2.0 * math.log2(10000.0) / head_dim,
                    )
                    rc = rt._lib.cg_exec_layer_decode(
                        rt._ctx, ctypes.byref(w), ctypes.byref(kv), ctypes.byref(sc_no_resid),
                        ctypes.byref(step), ctypes.c_void_p(stream),
                    )
                    self.assertEqual(rc, -1, "FP8 proj_decode with resid_f32==0 must fail closed returning -1")
                    rt.sync(stream)
                    self.assertNotEqual(rt.d2h(d_act_q, hidden), bytes(hidden), "rmsnorm_quant_fp8 should have produced FP8 bytes cleanly")
                    self.assertEqual(rt.d2h(d_d_out_f32, 256), bytes(256), "failed proj_decode must not write d_out_f32")
                finally:
                    rt.stream_destroy(stream)
                    for p in allocs:
                        rt.free(p)

    def test_04_live_train_step_and_capture_graph_parity(self) -> None:
        self._require_gpu()
        with tempfile.TemporaryDirectory(prefix="gd_e12_train_") as td:
            od = Path(td) / "train_l1"
            emit_multirung_bundle(
                out_dir=od, rungs="r2b_ada", fusion_level="L1",
                profile="train_full", variants="1", verify=False, emit_py_demo=True,
            )
            br = build_bundle(od, rungs="r2b_ada")
            self.assertTrue(br["passed"], br.get("failures"))
            cg_ffi = _load_cg_ffi(od)

            n_rows, vocab_size = 4, 128
            n_elems = n_rows * vocab_size
            n_parts = 2
            inv_active = 1.0 / float(n_rows)
            logits_h = [math.sin(0.17 * (r * 13 + v) + 0.3) * 2.5 for r in range(n_rows) for v in range(vocab_size)]
            targets_h = [3, 41, 77, 120]
            ref_losses, ref_dlog, ref_sq, ref_max = _reference_ce_and_grad_norm(
                logits_h, targets_h, n_rows, vocab_size, inv_active,
            )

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

                    # Fail-closed NULL checks
                    out_g = ctypes.c_void_p()
                    self.assertEqual(rt._lib.cg_exec_train_step(None, None, ctypes.c_void_p(stream)), -1)
                    self.assertEqual(rt._lib.cg_exec_train_step_capture_graph(None, None, ctypes.c_void_p(stream), ctypes.byref(out_g)), -1)
                    self.assertEqual(rt._lib.cg_exec_train_step_capture_graph(rt._ctx, None, ctypes.c_void_p(stream), ctypes.byref(out_g)), -1)

                    d_logits = _a(n_elems * 4)
                    d_targets = _a(n_rows * 4)
                    d_dlogits = _a(n_elems * 4)
                    d_losses = _a(n_rows * 4)
                    d_part_sq = _a(n_parts * 4)
                    d_part_max = _a(n_parts * 4)

                    rt.h2d(d_logits, struct.pack(f"<{n_elems}f", *logits_h))
                    rt.h2d(d_targets, struct.pack(f"<{n_rows}i", *targets_h))

                    desc = cg_ffi.CgTrainExecDesc(
                        logits=d_logits, targets=d_targets, dlogits=d_dlogits, losses=d_losses,
                        grad_buf=0, part_sq=d_part_sq, part_max=d_part_max,
                        n_rows=n_rows, vocab_size=vocab_size,
                        n_grad_elems=n_elems, n_grad_parts=n_parts, inv_active_rows=inv_active,
                    )

                    # Eager execution + FP64 math parity
                    rt.exec_train_step(desc, stream)
                    rt.sync(stream)
                    e_dlog_raw = rt.d2h(d_dlogits, n_elems * 4)
                    e_loss_raw = rt.d2h(d_losses, n_rows * 4)
                    e_psq_raw = rt.d2h(d_part_sq, n_parts * 4)
                    e_pmax_raw = rt.d2h(d_part_max, n_parts * 4)

                    got_losses = struct.unpack(f"<{n_rows}f", e_loss_raw)
                    got_dlog = struct.unpack(f"<{n_elems}f", e_dlog_raw)
                    got_psq = struct.unpack(f"<{n_parts}f", e_psq_raw)
                    got_pmax = struct.unpack(f"<{n_parts}f", e_pmax_raw)
                    for i, (g, r) in enumerate(zip(got_losses, ref_losses, strict=True)):
                        self.assertAlmostEqual(g, r, places=4, msg=f"loss[{i}] mismatch")
                    max_dlog_err = max(abs(g - r) for g, r in zip(got_dlog, ref_dlog, strict=True))
                    self.assertLess(max_dlog_err, 1e-5, f"max dlogits error {max_dlog_err}")
                    self.assertAlmostEqual(sum(got_psq), ref_sq, places=5)
                    self.assertAlmostEqual(max(got_pmax), ref_max, places=5)

                    # Capture & replay twice -> bit-identical to eager
                    gexec = rt.exec_train_step_capture_graph(desc, stream)
                    self.assertGreater(gexec, 0)
                    for it in range(2):
                        rt.memset_zero_async(d_dlogits, n_elems * 4, stream)
                        rt.memset_zero_async(d_losses, n_rows * 4, stream)
                        rt.memset_zero_async(d_part_sq, n_parts * 4, stream)
                        rt.memset_zero_async(d_part_max, n_parts * 4, stream)
                        rt.graph_launch(gexec, stream)
                        rt.sync(stream)
                        self.assertEqual(rt.d2h(d_dlogits, n_elems * 4), e_dlog_raw, f"iter {it} dlogits")
                        self.assertEqual(rt.d2h(d_losses, n_rows * 4), e_loss_raw, f"iter {it} losses")
                        self.assertEqual(rt.d2h(d_part_sq, n_parts * 4), e_psq_raw, f"iter {it} part_sq")
                        self.assertEqual(rt.d2h(d_part_max, n_parts * 4), e_pmax_raw, f"iter {it} part_max")
                finally:
                    if gexec:
                        rt.graph_destroy(gexec)
                    rt.stream_destroy(stream)
                    for p in allocs:
                        rt.free(p)

    def test_05_live_token_step_while_build_graph_3iter_bit_exact(self) -> None:
        self._require_gpu()
        with tempfile.TemporaryDirectory(prefix="gd_e12_tokw_") as td:
            od = Path(td) / "l2_bundle"
            emit_multirung_bundle(
                out_dir=od, rungs="r2b_ada", fusion_level="L2",
                profile="llm_dense", variants="1", verify=False, emit_py_demo=True,
            )
            br = build_bundle(od, rungs="r2b_ada")
            self.assertTrue(br["passed"], br.get("failures"))
            cg_ffi = _load_cg_ffi(od)

            n_tok, hidden, n_qh, n_kvh, head_dim = 1, 128, 2, 2, 128
            seq_len, max_pages, n_splits = 32, 4, 2
            out_q_bytes = n_tok * n_qh * head_dim
            out_sc_bytes = n_tok * n_qh * 2
            vocab_size = 256
            embed_row_bytes = hidden
            k_dim_lm = 128
            in_kv_elems = seq_len * n_kvh * head_dim
            in_kv_sc = seq_len * n_kvh

            with cg_ffi.CgRuntime(br["runtime_so"], od, device_id=0) as rt:
                stream = rt.stream_create()
                allocs: list[int] = []
                while_gexec = 0
                try:
                    def _a(nb: int) -> int:
                        p = rt.alloc(max(256, nb))
                        rt.memset_zero(p, max(256, nb))
                        allocs.append(p)
                        return p

                    d_ping_q = _a(n_tok * hidden)
                    d_ping_sc = _a(256)
                    d_pong_q = _a(out_q_bytes)
                    d_pong_sc = _a(out_sc_bytes)
                    d_act_q = _a(n_tok * hidden)
                    d_act_sc = _a(256)
                    d_gam = _a(head_dim * 4)
                    d_q_q = _a(n_tok * n_qh * head_dim)
                    d_q_sc = _a(256)
                    d_part_o = _a(n_splits * n_tok * n_qh * head_dim * 4)
                    d_part_m = _a(256)
                    d_part_l = _a(256)
                    d_kv_pg = _a(n_kvh * max_pages * 8192)
                    d_k_b1 = _a(n_kvh * seq_len * (head_dim // 32) * 4)
                    d_bt = _a(256)
                    d_pos = _a(seq_len * 4)
                    d_sm = _a(seq_len * 4)
                    d_k_in = _a(in_kv_elems)
                    d_v_in = _a(in_kv_elems)
                    d_k_sc = _a(in_kv_sc * 2)
                    d_v_sc = _a(in_kv_sc * 2)
                    d_k_mean = _a(n_kvh * head_dim * 4)

                    d_state = _a(256)
                    d_ring = _a(256)
                    d_m = _a(256)

                    d_tok_ids = _a(16)
                    d_embed_tbl = _a(vocab_size * embed_row_bytes)
                    d_embed_y = _a(hidden)
                    d_embed_sc = _a(16)
                    d_lm_w = _a(vocab_size * (k_dim_lm // 2))
                    d_lm_wsc = _a(vocab_size * (k_dim_lm // 32) * 2)
                    d_lm_bound = _a(vocab_size * 4)
                    d_lm_x = _a(k_dim_lm)
                    d_lm_xsc = _a(k_dim_lm // 32 * 4)
                    d_lm_seed = _a(16)
                    d_lm_val = _a(16 * 4)
                    d_lm_idx = _a(16 * 4)
                    d_logits = _a(vocab_size * 4)
                    d_out_tok = _a(16)

                    rt.h2d(d_ping_q, bytes((((r * 13 + c * 5 + 3) % 61) - 30) & 0xFF for r in range(n_tok) for c in range(hidden)))
                    rt.h2d(d_ping_sc, struct.pack("<H", 0x3F80))
                    rt.h2d(d_gam, struct.pack(f"<{head_dim}f", *[0.5 + 0.004 * (i % 32) for i in range(head_dim)]))
                    rt.h2d(d_q_q, bytes((((i * 11 + 7) % 51) - 25) & 0xFF for i in range(n_tok * n_qh * head_dim)))
                    rt.h2d(d_q_sc, struct.pack(f"<{n_tok * n_qh}H", *([0x3F80] * (n_tok * n_qh))))
                    rt.h2d(d_k_in, bytes((((i * 7 + 3) % 41) - 20) & 0xFF for i in range(in_kv_elems)))
                    rt.h2d(d_v_in, bytes((((i * 5 + 9) % 41) - 20) & 0xFF for i in range(in_kv_elems)))
                    rt.h2d(d_k_sc, struct.pack(f"<{in_kv_sc}H", *([0x3F80] * in_kv_sc)))
                    rt.h2d(d_v_sc, struct.pack(f"<{in_kv_sc}H", *([0x3F80] * in_kv_sc)))
                    rt.h2d(d_pos, struct.pack(f"<{seq_len}i", *range(seq_len)))
                    rt.h2d(d_sm, struct.pack(f"<{seq_len}i", *range(seq_len)))
                    rt.h2d(d_bt, struct.pack(f"<{n_kvh * max_pages}i", *[i % max_pages for i in range(n_kvh * max_pages)]))
                    rt.h2d(d_tok_ids, struct.pack("<i", 7))
                    rt.h2d(d_embed_tbl, bytes(((i * 29 + 11) % 73) & 0xFF for i in range(vocab_size * embed_row_bytes)))
                    rt.h2d(d_lm_w, bytes((i * 17 + 3) & 0xFF for i in range(vocab_size * (k_dim_lm // 2))))
                    rt.h2d(d_lm_wsc, struct.pack(f"<{vocab_size * (k_dim_lm // 32)}H", *([0x3C00] * (vocab_size * (k_dim_lm // 32)))))
                    rt.h2d(d_lm_bound, struct.pack(f"<{vocab_size}f", *([10.0] * vocab_size)))
                    rt.h2d(d_lm_x, bytes(((i * 5 + 1) % 31) & 0xFF for i in range(k_dim_lm)))
                    rt.h2d(d_lm_xsc, struct.pack(f"<{k_dim_lm // 32}f", *([0.25] * (k_dim_lm // 32))))
                    rt.h2d(d_lm_seed, struct.pack("<f", -1e9))
                    logits_host = [-5.0 + 0.01 * (i % 50) for i in range(vocab_size)]
                    logits_host[191] = 42.0
                    rt.h2d(d_logits, struct.pack(f"<{vocab_size}f", *logits_host))

                    w = cg_ffi.CgLayerWeights(norm_attn_gamma=d_gam, qk_gamma_k=d_gam, qk_gamma_v=d_gam, k_mean=d_k_mean)
                    kv = cg_ffi.CgKvView(
                        kv_pages=d_kv_pg, k_b1=d_k_b1, block_tables=d_bt, slot_mapping=d_sm, pos=d_pos,
                        max_pages=max_pages, page_tokens=32, rotary_dim=64,
                    )
                    step = cg_ffi.CgStepDesc(
                        n_tokens=n_tok, seq_len=seq_len, hidden_size=hidden, intermediate_size=hidden,
                        n_q_heads=n_qh, n_kv_heads=n_kvh, head_dim=head_dim,
                        batch_size=1, split_kv=1, split_k=1,
                        eps=1e-5, inv_sqrt_d=1.0 / math.sqrt(head_dim), mix_scale=1.0,
                        neg_two_log2_theta_over_d=-2.0 * math.log2(10000.0) / head_dim,
                    )
                    sc = cg_ffi.CgLayerScratch(
                        ping_q=d_ping_q, ping_scales=d_ping_sc, pong_q=d_pong_q, pong_scales=d_pong_sc,
                        act_q=d_act_q, act_scale_f32=d_act_sc,
                        k_in=d_k_in, v_in=d_v_in, k_scales_in=d_k_sc, v_scales_in=d_v_sc,
                        q_q=d_q_q, q_scales_ue8m7=d_q_sc,
                        part_o=d_part_o, part_m=d_part_m, part_l=d_part_l,
                    )
                    tdesc = cg_ffi.CgTokenStepDesc(
                        layer_w=ctypes.addressof(w), kv=ctypes.addressof(kv),
                        sc=ctypes.addressof(sc), step=ctypes.addressof(step),
                        token_ids=d_tok_ids, table_bytes=d_embed_tbl,
                        embed_y_out=d_embed_y, embed_y_scales=d_embed_sc,
                        lm_w_q_u4=d_lm_w, lm_w_scales_f16=d_lm_wsc, lm_w_row_bound=d_lm_bound,
                        lm_x_q_u4=d_lm_x, lm_x_scales=d_lm_xsc, lm_seed_best_ptr=d_lm_seed,
                        lm_out_cta_val=d_lm_val, lm_out_cta_idx=d_lm_idx,
                        logits=d_logits, out_token_ids=d_out_tok,
                        rng_seed=98765, step_offset=0,
                        n_tokens=1, n_batch=1, vocab_size=vocab_size, d_dim=hidden,
                        row_bytes=embed_row_bytes, embed_fmt=0,
                        lm_k_dim=k_dim_lm, lm_grid_x=4, lm_x_norm=1.0,
                        hist_len=0, inv_temp=1.0, rep_penalty=1.0,
                        freq_penalty=0.0, pres_penalty=0.0, top_k=1, top_p=1.0,
                        min_p=0.0, rectifier_pen=0.0, repeat_triggered=0,
                    )
                    wdesc = cg_ffi.CgL2WhileDesc(state_ptr=d_state, ring_out_ptr=d_ring, d_m_ptr=d_m, ring_cap=4)

                    # Fail-closed NULL & error-path cleanup checks
                    out_g = ctypes.c_void_p()
                    self.assertEqual(rt._lib.cg_exec_token_step_while_build_graph(None, None, None, ctypes.c_void_p(stream), ctypes.byref(out_g)), -1)
                    self.assertEqual(rt._lib.cg_exec_token_step_while_build_graph(rt._ctx, ctypes.byref(tdesc), None, ctypes.c_void_p(stream), ctypes.byref(out_g)), -1)
                    self.assertEqual(rt._lib.cg_exec_token_step_while_build_graph(rt._ctx, ctypes.byref(tdesc), ctypes.byref(wdesc), None, ctypes.byref(out_g)), -1)
                    empty_tdesc = cg_ffi.CgTokenStepDesc()
                    self.assertEqual(
                        rt._lib.cg_exec_token_step_while_build_graph(
                            rt._ctx, ctypes.byref(empty_tdesc), ctypes.byref(wdesc), ctypes.c_void_p(stream), ctypes.byref(out_g),
                        ),
                        -1,
                    )
                    self.assertFalse(bool(out_g.value), "error path must leave *out_exec == NULL")

                    seed, max_steps = 0x51A7F00D, 3
                    def _reset_outputs() -> None:
                        rt.memset_zero(d_kv_pg, n_kvh * max_pages * 8192)
                        rt.memset_zero(d_k_b1, n_kvh * seq_len * (head_dim // 32) * 4)
                        rt.memset_zero(d_embed_y, hidden)
                        rt.memset_zero(d_pong_q, out_q_bytes)
                        rt.memset_zero(d_pong_sc, out_sc_bytes)
                        rt.memset_zero(d_lm_val, 16)
                        rt.memset_zero(d_lm_idx, 16)
                        rt.memset_zero(d_out_tok, 16)
                        rt.memset_zero(d_ring, 256)
                        rt.h2d(d_state, struct.pack("<iiiiI", 0, max_steps, 0, 1, seed))
                        rt.h2d(d_m, struct.pack("<i", 17))

                    # 3-step eager reference
                    _reset_outputs()
                    for _ in range(max_steps):
                        rt.exec_token_step(tdesc, stream)
                        rt.exec_l2_while_step(wdesc, stream)
                    rt.sync(stream)
                    ref_embed = rt.d2h(d_embed_y, hidden)
                    ref_pong_q = rt.d2h(d_pong_q, out_q_bytes)
                    ref_pong_sc = rt.d2h(d_pong_sc, out_sc_bytes)
                    ref_lm_val = rt.d2h(d_lm_val, 16)
                    ref_lm_idx = rt.d2h(d_lm_idx, 16)
                    ref_tok = rt.d2h(d_out_tok, 4)
                    ref_state = rt.d2h(d_state, 20)
                    ref_ring = rt.d2h(d_ring, max_steps * 4)
                    self.assertNotEqual(ref_embed, bytes(hidden))
                    self.assertNotEqual(ref_pong_q, bytes(out_q_bytes))
                    self.assertEqual(struct.unpack("<i", ref_tok)[0], 191)
                    self.assertEqual(struct.unpack("<iiiiI", ref_state)[0], max_steps)

                    # 3-iteration autonomous Conditional WHILE graph in ONE graph_launch
                    _reset_outputs()
                    while_gexec = rt.exec_token_step_while_build_graph(tdesc, wdesc, stream)
                    self.assertGreater(while_gexec, 0)
                    rt.graph_launch(while_gexec, stream)
                    rt.sync(stream)

                    self.assertEqual(rt.d2h(d_embed_y, hidden), ref_embed, "embed_y mismatch")
                    self.assertEqual(rt.d2h(d_pong_q, out_q_bytes), ref_pong_q, "pong_q mismatch")
                    self.assertEqual(rt.d2h(d_pong_sc, out_sc_bytes), ref_pong_sc, "pong_sc mismatch")
                    self.assertEqual(rt.d2h(d_lm_val, 16), ref_lm_val, "lm_val mismatch")
                    self.assertEqual(rt.d2h(d_lm_idx, 16), ref_lm_idx, "lm_idx mismatch")
                    self.assertEqual(rt.d2h(d_out_tok, 4), ref_tok, "out_tok mismatch")
                    self.assertEqual(rt.d2h(d_state, 20), ref_state, "while state mismatch")
                    self.assertEqual(rt.d2h(d_ring, max_steps * 4), ref_ring, "while ring mismatch")
                    expected_ring = tuple(((seed ^ (i * 0x9E3779B9) ^ 17) & 0xFFFFFFFF) for i in range(max_steps))
                    self.assertEqual(struct.unpack(f"<{max_steps}I", ref_ring), expected_ring)
                finally:
                    if while_gexec:
                        rt.graph_destroy(while_gexec)
                    rt.stream_destroy(stream)
                    for p in allocs:
                        rt.free(p)


if __name__ == "__main__":
    unittest.main()
