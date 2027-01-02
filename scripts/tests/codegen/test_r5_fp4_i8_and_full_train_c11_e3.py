"""Round 5 Task E3.2 tests: FP4/FP8 i8_ue8m7 C11 wiring and full 6-stage train_step dispatch/FFI/graphs."""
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
from gpu_diag_lib.codegen_pipeline_api import render_cg_pipeline_api_h, render_cg_pipeline_exec_c  # noqa: E402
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


def _all_finite_f32(raw: bytes) -> bool:
    vals = struct.unpack(f"<{len(raw) // 4}f", raw)
    return all(math.isfinite(v) for v in vals)


def _synthetic_fp4_roles(*, i8: bool) -> dict[str, dict]:
    def _p(nm: str, ct: str, depth: int = 1, kind: str = "dev_ptr") -> dict:
        return {"name": nm, "c_type": ct, "ptr_depth": depth, "kind": kind}

    if i8:
        omma_params = [
            _p("a_fp4", "const uint32_t*"), _p("b_fp4", "const uint32_t*"),
            _p("sfa_words", "const uint32_t*"), _p("sfb_words", "const uint32_t*"),
            _p("res_q_in", "const uint32_t*"), _p("res_scales_in", "const uint16_t*"),
            _p("d_out_q", "uint32_t*"), _p("d_out_scales", "uint16_t*"),
            _p("mix_scale", "float", 0, "f32"),
            _p("m_dim", "int", 0, "i32"), _p("n_dim", "int", 0, "i32"), _p("k_dim", "int", 0, "i32"),
        ]
        tcg_params = [
            _p("desc_a", "uint64_t", 0, "u64"), _p("desc_b", "uint64_t", 0, "u64"),
            _p("idesc", "uint32_t", 0, "u32"), _p("tmem_sfa", "uint32_t", 0, "u32"), _p("tmem_sfb", "uint32_t", 0, "u32"),
            _p("d_out_q", "uint32_t*"), _p("d_out_scales", "uint16_t*"), _p("d_row_max", "float*"),
            _p("m_dim", "int", 0, "i32"), _p("n_dim", "int", 0, "i32"), _p("k_tiles", "int", 0, "i32"),
        ]
    else:
        omma_params = [
            _p("a_fp4", "const uint32_t*"), _p("b_fp4", "const uint32_t*"),
            _p("sfa_words", "const uint32_t*"), _p("sfb_words", "const uint32_t*"),
            _p("d_c", "float*"),
            _p("m_dim", "int", 0, "i32"), _p("n_dim", "int", 0, "i32"), _p("k_dim", "int", 0, "i32"),
        ]
        tcg_params = [
            _p("desc_a", "uint64_t", 0, "u64"), _p("desc_b", "uint64_t", 0, "u64"),
            _p("idesc", "uint32_t", 0, "u32"), _p("tmem_sfa", "uint32_t", 0, "u32"), _p("tmem_sfb", "uint32_t", 0, "u32"),
            _p("d_c", "float*"), _p("d_row_max", "float*"),
            _p("m_dim", "int", 0, "i32"), _p("n_dim", "int", 0, "i32"), _p("k_tiles", "int", 0, "i32"),
        ]
    return {
        "attn_decode": {"c_abi_params": [_p("q_q", "const int32_t*")]},
        "proj_fp4_omma": {"c_abi_params": omma_params},
        "proj_fp4_tcgen05": {"c_abi_params": tcg_params},
        "proj": {
            "c_abi_params": [
                _p("x_e4m3_u32", "const uint32_t*"), _p("w_e4m3_u32", "const uint32_t*"),
                _p("scale_a", "const float*"), _p("w_scales", "const void*"),
                _p("res_q_in", "const uint32_t*"), _p("res_scales_in", "const uint16_t*"),
                _p("d_out_q", "uint32_t*"), _p("d_out_scales", "uint16_t*"),
                _p("mix_scale", "float", 0, "f32"),
                _p("m_dim", "int", 0, "i32"), _p("n_dim", "int", 0, "i32"), _p("k_dim", "int", 0, "i32"),
            ]
        },
    }


class Fp4I8AndFullTrainC11E3Tests(unittest.TestCase):
    """Contract tests for Round 5 Task E3.2."""

    def _require_gpu(self) -> None:
        dev = probe_live_cuda_device()
        if dev is None or int(dev.get("sm_num") or 0) < 89 or not shutil.which("nvcc"):
            self.skipTest("requires live sm_89+ GPU and nvcc")

    def test_01_fp4_i8_and_fp8_i8_codegen_and_strict_c11_compile(self) -> None:
        with tempfile.TemporaryDirectory(prefix="gd_e32_fp4_") as td:
            # Copy real cg_bundle_api.h & cg_runtime_loader.h from a fresh minimal bundle
            base_od = Path(td) / "base"
            emit_multirung_bundle(
                out_dir=base_od, rungs="r2b_ada", fusion_level="L1",
                profile="train_full", variants="1", verify=False, emit_py_demo=True,
            )
            train_c = (base_od / "common" / "cg_pipeline_exec.c").read_text(encoding="utf-8")
            for macro in (
                "#define CG_PIPE_HAS_TRAIN_FLASH_ATTN_BWD 1",
                "#define CG_PIPE_HAS_TRAIN_RMSNORM_BWD 1",
                "#define CG_PIPE_HAS_TRAIN_ACT_BWD 1",
                "#define CG_PIPE_HAS_TRAIN_OPT_8BIT 1",
            ):
                self.assertIn(macro, train_c)
            self.assertEqual(_compile_c11_strict(base_od / "common").returncode, 0)

            for i8, exp_val in ((True, 1), (False, 0)):
                rs = _synthetic_fp4_roles(i8=i8)
                sub = Path(td) / f"syn_{int(i8)}"
                sub.mkdir()
                for hdr in ("cg_bundle_api.h", "cg_runtime_loader.h"):
                    shutil.copy2(base_od / "common" / hdr, sub / hdr)
                api_h = render_cg_pipeline_api_h(roles_spec=rs)
                exec_c = render_cg_pipeline_exec_c(roles_spec=rs)
                (sub / "cg_pipeline_api.h").write_text(api_h, encoding="utf-8")
                (sub / "cg_pipeline_exec.c").write_text(exec_c, encoding="utf-8")

                r = _compile_c11_strict(sub)
                self.assertEqual(r.returncode, 0, f"syn_{int(i8)} -std=c11 -Werror failed:\n{r.stderr}")
                self.assertIn(f"#define CG_PIPE_PROJ_FP4_OMMA_I8 {exp_val}", exec_c)
                self.assertIn(f"#define CG_PIPE_PROJ_FP4_TCGEN05_I8 {exp_val}", exec_c)
                self.assertIn("pa.w_e4m3_u32 = w_raw;", exec_c)
                self.assertIn("pa.x_e4m3_u32 = in_q;", exec_c)
                self.assertIn("pa.d_out_q = out_q;", exec_c)
                self.assertIn("pa.d_out_scales = out_sc;", exec_c)
                self.assertIn("pa.res_q_in = res_q;", exec_c)
                self.assertIn("pa.res_scales_in = res_sc;", exec_c)
                self.assertIn("pa.mix_scale = mix_scale;", exec_c)
                if i8:
                    self.assertIn("fo.d_out_q = out_q;", exec_c)
                    self.assertIn("fo.d_out_scales = out_sc;", exec_c)
                    self.assertIn("fo.res_q_in = res_q;", exec_c)
                    self.assertIn("fo.res_scales_in = res_sc;", exec_c)
                    self.assertIn("fo.mix_scale = mix_scale;", exec_c)
                    self.assertIn("ft.d_out_q = out_q;", exec_c)
                    self.assertIn("ft.d_out_scales = out_sc;", exec_c)
                    self.assertIn("ft.d_row_max = sc->d_out_f32;", exec_c)
                    self.assertNotIn("ft.d_row_max = out_sc;", exec_c)
                    # Check i8_ue8m7 branch inside proj_fp4_omma does NOT require sc->d_out_f32
                    omm_idx = exec_c.find("cg_pipe_run_proj_fp4_omma(")
                    omm_blk = exec_c[omm_idx : omm_idx + 900]
                    self.assertIn("#if CG_PIPE_PROJ_FP4_OMMA_I8", omm_blk)
                    self.assertIn("out_q == 0u || out_sc == 0u", omm_blk)
                    tcg_idx = exec_c.find("cg_pipe_run_proj_fp4_tcgen05(")
                    tcg_blk = exec_c[tcg_idx : tcg_idx + 900]
                    self.assertIn("#if CG_PIPE_PROJ_FP4_TCGEN05_I8", tcg_blk)
                    self.assertIn("out_q == 0u || out_sc == 0u", tcg_blk)
                else:
                    self.assertIn("ft.d_row_max = out_sc;", exec_c)

    def test_02_extended_train_exec_desc_sizeof_and_offset_parity(self) -> None:
        with tempfile.TemporaryDirectory(prefix="gd_e32_sz_") as td:
            od = Path(td) / "train"
            emit_multirung_bundle(
                out_dir=od, rungs="r2b_ada", fusion_level="L1",
                profile="train_full", variants="1", verify=False, emit_py_demo=True,
            )
            cg_ffi = _load_cg_ffi(od)
            scls = cg_ffi.CgTrainExecDesc
            field_names = [f[0] for f in scls._fields_]
            for req in ("fa_q", "fa_dk", "rn_dy", "rn_dx", "act_dy", "act_dgate", "opt_w", "opt_m_q", "opt_sr_seed"):
                self.assertIn(req, field_names, f"CgTrainExecDesc missing field {req}")

            lines = [
                "#include <stddef.h>",
                "#include <stdio.h>",
                '#include "cg_pipeline_api.h"',
                "int main(void) {",
                '    printf("SIZE %zu\\n", sizeof(CgTrainExecDesc));',
            ]
            for fnm in field_names:
                lines.append(f'    printf("{fnm} %zu\\n", offsetof(CgTrainExecDesc, {fnm}));')
            lines.append("    return 0;\n}")
            cp = Path(td) / "sz.c"
            exe = Path(td) / "sz"
            cp.write_text("\n".join(lines), encoding="utf-8")
            subprocess.run(
                ["cc", "-std=c11", "-Wall", "-Wextra", "-Werror", f"-I{od / 'common'}", str(cp), "-o", str(exe)],
                check=True, capture_output=True, text=True,
            )
            parsed = dict(
                line.split()
                for line in subprocess.run([str(exe)], check=True, capture_output=True, text=True).stdout.strip().splitlines()
            )
            self.assertEqual(ctypes.sizeof(scls), int(parsed["SIZE"]))
            for fnm in field_names:
                self.assertEqual(getattr(scls, fnm).offset, int(parsed[fnm]), f"offset mismatch on CgTrainExecDesc.{fnm}")

    def test_03_live_train_full_all_6_stages_eager_capture_update_parity(self) -> None:
        self._require_gpu()
        with tempfile.TemporaryDirectory(prefix="gd_e32_live_") as td:
            od = Path(td) / "train_l1"
            emit_multirung_bundle(
                out_dir=od, rungs="r2b_ada", fusion_level="L1",
                profile="train_full", variants="1", verify=False, emit_py_demo=True,
            )
            br = build_bundle(od, rungs="r2b_ada")
            self.assertTrue(br["passed"], br.get("failures"))
            cg_ffi = _load_cg_ffi(od)

            n_rows, vocab, n_parts = 4, 128, 2
            n_ce = n_rows * vocab
            rn_rows, rn_dim = 4, 64
            rn_elems = rn_rows * rn_dim
            act_n = 256
            fa_b, fa_nq, fa_nkv, fa_s, fa_hd = 1, 2, 2, 16, 32
            fa_elems = fa_b * fa_nq * fa_s * fa_hd
            fa_lse_n = fa_b * fa_nq * fa_s
            opt_n = 128
            opt_blks = (opt_n + 31) // 32

            with cg_ffi.CgRuntime(br["runtime_so"], od, device_id=0) as rt:
                stream = rt.stream_create()
                allocs: list[int] = []
                gexec = 0
                try:
                    def _a(nb: int) -> int:
                        p = rt.alloc(max(256, nb))
                        rt.memset_zero_async(p, max(256, nb), stream)
                        allocs.append(p)
                        return p

                    # Shared non-uniform read-only inputs
                    d_logits, d_targets = _a(n_ce * 4), _a(n_rows * 4)
                    rt.h2d(d_logits, struct.pack(f"<{n_ce}f", *[math.sin(0.17 * i + 0.3) * 2.0 for i in range(n_ce)]))
                    rt.h2d(d_targets, struct.pack(f"<{n_rows}i", 3, 41, 77, 120))

                    d_rn_dy, d_rn_x, d_rn_g, d_rn_rstd = _a(rn_elems * 4), _a(rn_elems * 4), _a(rn_dim * 4), _a(rn_rows * 4)
                    rt.h2d(d_rn_dy, struct.pack(f"<{rn_elems}f", *[math.cos(0.11 * i) * 0.8 for i in range(rn_elems)]))
                    rt.h2d(d_rn_x, struct.pack(f"<{rn_elems}f", *[math.sin(0.23 * i + 0.5) * 1.4 for i in range(rn_elems)]))
                    rt.h2d(d_rn_g, struct.pack(f"<{rn_dim}f", *[0.7 + 0.01 * i for i in range(rn_dim)]))
                    rt.h2d(d_rn_rstd, struct.pack(f"<{rn_rows}f", 0.9, 1.1, 0.85, 1.05))

                    d_act_dy, d_act_gate, d_act_up = _a(act_n * 4), _a(act_n * 4), _a(act_n * 4)
                    rt.h2d(d_act_dy, struct.pack(f"<{act_n}f", *[math.sin(0.13 * i + 0.1) for i in range(act_n)]))
                    rt.h2d(d_act_gate, struct.pack(f"<{act_n}f", *[math.cos(0.09 * i) * 1.5 for i in range(act_n)]))
                    rt.h2d(d_act_up, struct.pack(f"<{act_n}f", *[math.sin(0.07 * i + 0.4) * 1.2 for i in range(act_n)]))

                    d_fa_q, d_fa_k, d_fa_v = _a(fa_elems * 4), _a(fa_elems * 4), _a(fa_elems * 4)
                    d_fa_o, d_fa_do, d_fa_lse = _a(fa_elems * 4), _a(fa_elems * 4), _a(fa_lse_n * 4)
                    rt.h2d(d_fa_q, struct.pack(f"<{fa_elems}f", *[math.sin(0.15 * i + 0.2) * 0.5 for i in range(fa_elems)]))
                    rt.h2d(d_fa_k, struct.pack(f"<{fa_elems}f", *[math.cos(0.19 * i + 0.1) * 0.5 for i in range(fa_elems)]))
                    rt.h2d(d_fa_v, struct.pack(f"<{fa_elems}f", *[math.sin(0.21 * i + 0.7) * 0.6 for i in range(fa_elems)]))
                    rt.h2d(d_fa_o, struct.pack(f"<{fa_elems}f", *[math.cos(0.08 * i) * 0.4 for i in range(fa_elems)]))
                    rt.h2d(d_fa_do, struct.pack(f"<{fa_elems}f", *[math.sin(0.29 * i + 0.3) * 0.7 for i in range(fa_elems)]))
                    rt.h2d(d_fa_lse, struct.pack(f"<{fa_lse_n}f", *[1.5 + 0.05 * i for i in range(fa_lse_n)]))

                    opt_w_init = struct.pack(f"<{opt_n}f", *[0.5 + 0.01 * ((i % 23) - 11) for i in range(opt_n)])
                    opt_g_h = struct.pack(f"<{opt_n}f", *[math.sin(0.31 * i + 0.4) * 0.2 for i in range(opt_n)])
                    d_opt_g = _a(opt_n * 4)
                    rt.h2d(d_opt_g, opt_g_h)

                    def _make_out_set():
                        return {
                            "dlogits": (_a(n_ce * 4), n_ce * 4),
                            "losses": (_a(n_rows * 4), n_rows * 4),
                            "part_sq": (_a(n_parts * 4), n_parts * 4),
                            "part_max": (_a(n_parts * 4), n_parts * 4),
                            "rn_dx": (_a(rn_elems * 4), rn_elems * 4),
                            "rn_dg": (_a(rn_elems * 4), rn_elems * 4),
                            "act_dg": (_a(act_n * 4), act_n * 4),
                            "act_du": (_a(act_n * 4), act_n * 4),
                            "fa_dk": (_a(fa_elems * 4), fa_elems * 4),
                            "fa_dv": (_a(fa_elems * 4), fa_elems * 4),
                            "opt_w": (_a(opt_n * 4), opt_n * 4),
                            "opt_mq": (_a(opt_n), opt_n),
                            "opt_msc": (_a(opt_blks * 2), opt_blks * 2),
                            "opt_vq": (_a(opt_n), opt_n),
                            "opt_vsc": (_a(opt_blks * 2), opt_blks * 2),
                        }

                    sa = _make_out_set()
                    sb = _make_out_set()

                    def _reset(s: dict[str, tuple[int, int]], *, init_opt_w: bool) -> None:
                        for k, (p, nb) in s.items():
                            if k == "opt_w" and init_opt_w:
                                rt.h2d(p, opt_w_init)
                            else:
                                rt.memset_zero_async(p, nb, stream)
                        rt.sync(stream)

                    def _desc(s: dict[str, tuple[int, int]]):
                        return cg_ffi.CgTrainExecDesc(
                            logits=d_logits, targets=d_targets, dlogits=s["dlogits"][0], losses=s["losses"][0],
                            grad_buf=0, part_sq=s["part_sq"][0], part_max=s["part_max"][0],
                            n_rows=n_rows, vocab_size=vocab, n_grad_elems=n_ce, n_grad_parts=n_parts, inv_active_rows=0.25,
                            fa_q=d_fa_q, fa_k=d_fa_k, fa_v=d_fa_v, fa_o=d_fa_o, fa_do=d_fa_do, fa_lse=d_fa_lse,
                            fa_dk=s["fa_dk"][0], fa_dv=s["fa_dv"][0],
                            fa_batch=fa_b, fa_n_q_heads=fa_nq, fa_n_kv_heads=fa_nkv, fa_seq_len=fa_s, fa_head_dim=fa_hd,
                            fa_sm_scale=1.0 / math.sqrt(fa_hd),
                            rn_dy=d_rn_dy, rn_x=d_rn_x, rn_gamma=d_rn_g, rn_rstd=d_rn_rstd,
                            rn_dx=s["rn_dx"][0], rn_dg_part=s["rn_dg"][0],
                            rn_n_rows=rn_rows, rn_dim=rn_dim,
                            act_dy=d_act_dy, act_gate=d_act_gate, act_up=d_act_up,
                            act_dgate=s["act_dg"][0], act_dup=s["act_du"][0], act_n_elems=act_n,
                            opt_w=s["opt_w"][0], opt_m_q=s["opt_mq"][0], opt_m_sc=s["opt_msc"][0],
                            opt_v_q=s["opt_vq"][0], opt_v_sc=s["opt_vsc"][0], opt_g=d_opt_g,
                            opt_n_elems=opt_n, opt_lr=1e-3, opt_wd=1e-2, opt_b1=0.9, opt_b2=0.999,
                            opt_inv_bc1=10.0, opt_inv_bc2=1000.0, opt_eps=1e-8, opt_clip_scale=1.0, opt_sr_seed=0,
                        )

                    da, db = _desc(sa), _desc(sb)

                    # 1) Eager reference across ALL 6 stages
                    _reset(sa, init_opt_w=True)
                    rt.exec_train_step(da, stream)
                    rt.sync(stream)
                    ref = {k: rt.d2h(p, nb) for k, (p, nb) in sa.items()}
                    f32_keys = ("dlogits", "losses", "part_sq", "part_max", "rn_dx", "rn_dg", "act_dg", "act_du", "fa_dk", "fa_dv", "opt_w")
                    for k, val in ref.items():
                        self.assertNotEqual(val, bytes(sa[k][1]), f"stage output {k} was all zero")
                    for k in f32_keys:
                        self.assertTrue(_all_finite_f32(ref[k]), f"stage output {k} has non-finite FP32 value")
                    self.assertNotEqual(ref["opt_w"], opt_w_init, "train_opt_8bit did not update opt_w")

                    # 2) Capture & replay bit-exact vs eager
                    _reset(sa, init_opt_w=True)
                    gexec = rt.exec_train_step_capture_graph(da, stream)
                    self.assertGreater(gexec, 0)
                    rt.graph_launch(gexec, stream)
                    rt.sync(stream)
                    for k, (p, nb) in sa.items():
                        self.assertEqual(rt.d2h(p, nb), ref[k], f"capture mismatch on {k}")

                    # 3) Update graph A -> B (in-place, reinst=False, A untouched)
                    _reset(sa, init_opt_w=False)
                    _reset(sb, init_opt_w=True)
                    rc, reinst = rt.exec_train_step_update_graph(gexec, db, stream)
                    self.assertEqual(rc, 0)
                    self.assertFalse(reinst)
                    rt.graph_launch(gexec, stream)
                    rt.sync(stream)
                    for k, (p, nb) in sb.items():
                        self.assertEqual(rt.d2h(p, nb), ref[k], f"update B mismatch on {k}")
                    for k in ("dlogits", "rn_dx", "act_dg", "fa_dk", "opt_w"):
                        self.assertEqual(rt.d2h(sa[k][0], sa[k][1]), bytes(sa[k][1]), f"buffer A {k} modified after update")
                finally:
                    if gexec:
                        rt.graph_destroy(gexec)
                    rt.stream_destroy(stream)
                    for p in allocs:
                        rt.free(p)


if __name__ == "__main__":
    unittest.main()
