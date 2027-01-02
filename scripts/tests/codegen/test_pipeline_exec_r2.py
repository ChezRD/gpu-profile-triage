"""Round 2 tests for runtime rung-aware dispatch, complete codec/MLA bindings, and decode graph capture helper."""
from __future__ import annotations

import ctypes
import math
import re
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
from gpu_diag_lib.codegen_pipeline_api import _build_bindings, _param_map  # noqa: E402
from gpu_diag_lib.cuda_caps import probe_live_cuda_device  # noqa: E402


def _extract_struct_fields(header_txt: str, struct_name: str) -> list[str]:
    m = re.search(rf"typedef\s+struct\s+{re.escape(struct_name)}\s*\{{([^}}]+)\}}\s*{re.escape(struct_name)};", header_txt, re.DOTALL)
    if not m:
        return []
    fields = []
    for ln in m.group(1).splitlines():
        s = ln.strip().rstrip(";")
        if not s or s.startswith("/*"):
            continue
        toks = s.split()
        if len(toks) >= 2:
            fields.append(toks[-1])
    return fields


def _extract_bound_fields(block_txt: str, var_nm: str) -> set[str]:
    return set(re.findall(rf"\b{re.escape(var_nm)}\.([A-Za-z_][A-Za-z0-9_]*)\s*=", block_txt))


class PipelineExecR2Tests(unittest.TestCase):
    def test_01_multirung_all_compiles_runtime_dispatch_without_elif_proj_decode_bug(self) -> None:
        # Contract: multi-rung bundle compiles proj, proj_decode, proj_dp4a, proj_s8 independently
        # and dispatches at runtime via cg_runtime_has_role(ctx, ...) with zero #elif CG_PIPE_HAS_PROJ_DECODE.
        with tempfile.TemporaryDirectory(prefix="cg_r2_disp_") as td:
            od = Path(td) / "multi_r0_r2b"
            bld = Path(td) / "multi_bld"
            m = emit_multirung_bundle(
                out_dir=od,
                rungs="r0_dp4a,r2b_ada",
                profile="llm_dense",
                fusion_level="L1",
                verify=False,
                deep_verify=False,
                variants="1",
            )
            self.assertEqual(len(m["emitted_rungs"]), 2)
            exec_c = (od / "common" / "cg_pipeline_exec.c").read_text(encoding="utf-8")
            self.assertNotIn("#elif CG_PIPE_HAS_PROJ_DECODE", exec_c)
            self.assertNotIn("CG_PIPE_HAS_PROJ_DECODE && !CG_PIPE_HAS_PROJ", exec_c)
            self.assertIn('cg_runtime_has_role(ctx, "proj")', exec_c)
            self.assertIn('cg_runtime_has_role(ctx, "proj_decode")', exec_c)
            self.assertIn('cg_runtime_has_role(ctx, "proj_dp4a")', exec_c)
            self.assertIn('cg_runtime_has_role(ctx, "proj_s8")', exec_c)
            self.assertIn("#define CG_PIPE_HAS_PROJ_DP4A 1", exec_c)
            self.assertIn("#define CG_PIPE_HAS_PROJ_S8 1", exec_c)

            c1 = subprocess.run(
                ["cmake", "-S", str(od), "-B", str(bld), "-DCG_BUILD_CUDA_TARGETS=OFF", "-Wno-author"],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(c1.returncode, 0, c1.stderr)
            c2 = subprocess.run(
                ["cmake", "--build", str(bld), "--target", "cg_runtime", "cg_runtime_static"],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(c2.returncode, 0, c2.stdout + c2.stderr)

    def test_02_all_24_weight_quants_and_mla_and_rot_fwht_have_complete_bindings(self) -> None:
        # Contract: every pointer field in CgArgs_{proj,proj_decode,proj_dp4a,proj_s8,proj_ffn_act,
        # norm_rot_quant,attn_decode} is explicitly bound in codegen_pipeline_api._build_bindings,
        # with zero silently zeroed required pointer args, and strict C11 compiles cleanly.
        from gpu_diag_lib.codegen_bundle import MODEL_TRAIT_SCHEMA

        role_to_bind = [
            ("proj", "@@BIND_PROJ@@", "pa"),
            ("proj_decode", "@@BIND_PROJ_DECODE@@", "da"),
            ("proj_dp4a", "@@BIND_PROJ_DP4A@@", "dp"),
            ("proj_s8", "@@BIND_PROJ_S8@@", "s8"),
            ("proj_ffn_act", "@@BIND_PROJ_FFN_ACT@@", "ffn"),
            ("norm_rot_quant", "@@BIND_NORM_ROT_QUANT@@", "na"),
            ("attn_decode", "@@BIND_ATTN_DECODE@@", "aa"),
        ]
        # Representative fast matrix + all 24 weight_quants via plan+emit on r2b_ada
        cases: list[tuple[str, dict]] = [
            (f"wq_{wq}", {"rungs": "r2b_ada", "profile": "llm_dense", "fusion_level": "L1", "model_traits": f"weight_quant={wq}"})
            for wq in MODEL_TRAIT_SCHEMA["weight_quant"]
        ] + [
            ("mla", {"rungs": "r2b_ada", "profile": "llm_mla", "fusion_level": "L1"}),
            ("rot_fwht", {"rungs": "r2b_ada", "profile": "llm_dense", "fusion_level": "L1", "model_traits": "rot=fwht128"}),
            ("act_sqrelu", {"rungs": "r2b_ada", "profile": "llm_dense", "fusion_level": "L1", "model_traits": "act=sqrelu"}),
            ("r0_dp4a", {"rungs": "r0_dp4a", "profile": "llm_dense", "fusion_level": "L1"}),
        ]
        missing: list[str] = []
        with tempfile.TemporaryDirectory(prefix="cg_r2_bind_") as td:
            for lbl, kw in cases:
                od = Path(td) / lbl
                m = emit_multirung_bundle(out_dir=od, verify=False, deep_verify=False, variants="1", **kw)
                rs = m["roles_spec"]
                binds = _build_bindings(rs)
                for rname, tok, var_nm in role_to_bind:
                    if rname not in rs:
                        continue
                    pm = _param_map(rs, rname)
                    ptr_fields = {k for k, p in pm.items() if int(p.get("ptr_depth") or 0) > 0}
                    if tok not in binds:
                        missing.append(f"{lbl}/{rname}: missing binding token {tok}")
                        continue
                    bound = _extract_bound_fields(binds[tok], var_nm)
                    unb = sorted(ptr_fields - bound)
                    if unb:
                        missing.append(f"{lbl}/{rname}: unbound ptrs={unb}")
                if lbl in ("wq_int4_g128", "wq_nvfp4", "wq_exl3_bytesum_4b", "mla", "rot_fwht", "act_sqrelu", "r0_dp4a"):
                    gcc = subprocess.run(
                        ["gcc", "-std=c11", "-Wall", "-Wextra", "-Werror", "-fsyntax-only",
                         f"-I{od / 'common'}", str(od / "common" / "cg_pipeline_exec.c")],
                        capture_output=True, text=True, check=False,
                    )
                    self.assertEqual(gcc.returncode, 0, f"{lbl} C11 syntax failed:\n{gcc.stderr}")
                    api_h = (od / "common" / "cg_pipeline_api.h").read_text(encoding="utf-8")
                    self.assertIn("cg_exec_layer_decode_capture_graph", api_h)
        self.assertEqual(missing, [], "Unbound pointer parameters found:\n" + "\n".join(missing))

    def test_03_live_gpu_exec_layer_decode_capture_graph_parity(self) -> None:
        # Contract: cg_exec_layer_decode_capture_graph captures a full decode layer on a
        # non-default stream, replays twice with bit-identical outputs vs eager cg_exec_layer_decode,
        # verifies C struct field parity between cg_pipeline_api.h and cg_ffi.py, and fails closed on NULL.
        dev = probe_live_cuda_device()
        if dev is None or int(dev.get("sm_num") or 0) < 89 or not shutil.which("nvcc"):
            self.skipTest("Requires live sm_89+ GPU and nvcc")

        with tempfile.TemporaryDirectory(prefix="cg_r2_graph_") as td:
            od = Path(td) / "dense"
            emit_multirung_bundle(
                out_dir=od, rungs="r2b_ada", profile="llm_dense", fusion_level="L1",
                verify=False, deep_verify=False, variants="1", emit_py_demo=True,
            )
            br = build_bundle(od, rungs="r2b_ada")
            self.assertTrue(br["passed"], br.get("failures"))

            sys.path.insert(0, str(od / "bindings" / "python"))
            try:
                import importlib

                import cg_ffi as cg_ffi_mod
                cg_ffi_mod = importlib.reload(cg_ffi_mod)
            finally:
                sys.path.pop(0)

            # Struct layout parity check between generated cg_pipeline_api.h and cg_ffi.py
            api_h = (od / "common" / "cg_pipeline_api.h").read_text(encoding="utf-8")
            for st_name, py_cls in (
                ("CgKvView", cg_ffi_mod.CgKvView),
                ("CgLayerScratch", cg_ffi_mod.CgLayerScratch),
                ("CgStepDesc", cg_ffi_mod.CgStepDesc),
            ):
                c_fields = _extract_struct_fields(api_h, st_name)
                py_fields = [f[0] for f in py_cls._fields_]
                self.assertEqual(py_fields, c_fields, f"{st_name} field mismatch")

            # Verify exact sizeof parity via tiny C11 probe
            sz_c = Path(td) / "sz.c"
            sz_exe = Path(td) / "sz"
            sz_c.write_text(
                '#include <stdio.h>\n#include "cg_pipeline_api.h"\n'
                'int main(void){printf("%zu %zu %zu\\n", sizeof(CgKvView), sizeof(CgLayerScratch), sizeof(CgStepDesc));return 0;}\n',
                encoding="utf-8",
            )
            subprocess.run(
                ["gcc", "-std=c11", "-Wall", "-Wextra", "-Werror", f"-I{od / 'common'}", str(sz_c), "-o", str(sz_exe)],
                check=True, capture_output=True, text=True,
            )
            c_kv, c_sc, c_st = (int(x) for x in subprocess.run([str(sz_exe)], check=True, capture_output=True, text=True).stdout.split())
            self.assertEqual(ctypes.sizeof(cg_ffi_mod.CgKvView), c_kv)
            self.assertEqual(ctypes.sizeof(cg_ffi_mod.CgLayerScratch), c_sc)
            self.assertEqual(ctypes.sizeof(cg_ffi_mod.CgStepDesc), c_st)

            n_q, n_kv, hd, ptok, seq_len, max_pages, n_splits = 8, 2, 128, 32, 256, 8, 4
            kv_words = n_kv * max_pages * (8192 // 4)
            q_w = n_q * (hd // 4)
            part_rows = n_splits * n_q
            in_w = seq_len * n_kv * (hd // 4)
            in_sc = seq_len * n_kv

            with cg_ffi_mod.CgRuntime(br["runtime_so"], od, device_id=0) as rt:
                allocs: list[int] = []

                def _a(nb: int) -> int:
                    p = rt.alloc(max(256, nb))
                    allocs.append(p)
                    return p

                stream = rt.stream_create()
                gexec = 0
                try:
                    dk = _a(in_w * 4)
                    dv = _a(in_w * 4)
                    dksc = _a(in_sc * 2)
                    dvsc = _a(in_sc * 2)
                    dgam = _a(hd * 4)
                    dkmean = _a(n_kv * hd * 4)
                    dpos = _a(seq_len * 4)
                    dslot = _a(seq_len * 4)
                    dbt = _a(n_kv * max_pages * 4)
                    dkv = _a(kv_words * 4)
                    dkb1 = _a(n_kv * seq_len * (hd // 32) * 4)
                    dq = _a(q_w * 4)
                    dqsc = _a(n_q * 2)
                    dpart_o = _a(part_rows * hd * 4)
                    dpart_m = _a(part_rows * 4)
                    dpart_l = _a(part_rows * 4)
                    dping_q = _a(q_w * 4)
                    dping_sc = _a(256)
                    dpong_q = _a(q_w * 4)
                    dpong_sc = _a(256)

                    rt.h2d(dk, struct.pack(f"<{in_w}I", *([0x05050505] * in_w)))
                    rt.h2d(dv, struct.pack(f"<{in_w}I", *([0x03030303] * in_w)))
                    rt.h2d(dksc, struct.pack(f"<{in_sc}H", *([0x3F80] * in_sc)))
                    rt.h2d(dvsc, struct.pack(f"<{in_sc}H", *([0x3F80] * in_sc)))
                    rt.h2d(dgam, struct.pack(f"<{hd}f", *([1.0] * hd)))
                    rt.memset_zero(dkmean, n_kv * hd * 4)
                    rt.h2d(dpos, struct.pack(f"<{seq_len}i", *range(seq_len)))
                    rt.h2d(dslot, struct.pack(f"<{seq_len}i", *range(seq_len)))
                    rt.h2d(dbt, struct.pack(f"<{n_kv * max_pages}i", *([i % max_pages for i in range(n_kv * max_pages)])))
                    rt.memset_zero(dkv, kv_words * 4)
                    rt.memset_zero(dkb1, n_kv * seq_len * (hd // 32) * 4)
                    rt.h2d(dq, struct.pack(f"<{q_w}I", *([0x07070707] * q_w)))
                    rt.h2d(dqsc, struct.pack(f"<{n_q}H", *([0x3F80] * n_q)))

                    lw = cg_ffi_mod.CgLayerWeights(qk_gamma_k=dgam, qk_gamma_v=dgam, k_mean=dkmean)
                    kv = cg_ffi_mod.CgKvView(
                        kv_pages=dkv, k_b1=dkb1, block_tables=dbt, slot_mapping=dslot, pos=dpos,
                        max_pages=max_pages, page_tokens=ptok, rotary_dim=hd,
                    )
                    sc = cg_ffi_mod.CgLayerScratch(
                        ping_q=dping_q, ping_scales=dping_sc, pong_q=dpong_q, pong_scales=dpong_sc,
                        k_in=dk, v_in=dv, k_scales_in=dksc, v_scales_in=dvsc,
                        q_q=dq, q_scales_ue8m7=dqsc, part_o=dpart_o, part_m=dpart_m, part_l=dpart_l,
                    )
                    stp = cg_ffi_mod.CgStepDesc(
                        n_tokens=1, seq_len=seq_len, hidden_size=n_q * hd, intermediate_size=n_q * hd,
                        n_q_heads=n_q, n_kv_heads=n_kv, head_dim=hd, batch_size=1, split_kv=n_splits,
                        eps=1e-6, inv_sqrt_d=1.0 / math.sqrt(hd), neg_two_log2_theta_over_d=-2.0 * math.log2(10000.0) / hd,
                    )

                    # Fail-closed NULL checks on raw C symbol
                    raw_fn = rt._lib.cg_exec_layer_decode_capture_graph
                    self.assertEqual(raw_fn(None, ctypes.byref(lw), ctypes.byref(kv), ctypes.byref(sc), ctypes.byref(stp), ctypes.c_void_p(stream), ctypes.byref(ctypes.c_void_p())), -1)
                    self.assertEqual(raw_fn(rt._ctx, ctypes.byref(lw), ctypes.byref(kv), ctypes.byref(sc), ctypes.byref(stp), None, ctypes.byref(ctypes.c_void_p())), -1)

                    # Populate KV once eagerly
                    rt.exec_decode(lw, kv, sc, stp)
                    rt.sync()
                    ref_q = rt.d2h(dpong_q, q_w * 4)
                    ref_sc = rt.d2h(dpong_sc, n_q * 2)
                    self.assertTrue(any(b != 0 for b in ref_q))

                    # Capture and replay twice via cg_exec_layer_decode_capture_graph
                    gexec = rt.exec_decode_capture_graph(lw, kv, sc, stp, stream)
                    self.assertGreater(gexec, 0)
                    for replay_i in range(2):
                        rt.memset_zero_async(dpong_q, q_w * 4, stream)
                        rt.memset_zero_async(dpong_sc, 256, stream)
                        rt.graph_launch(gexec, stream)
                        rt.sync(stream)
                        got_q = rt.d2h(dpong_q, q_w * 4)
                        got_sc = rt.d2h(dpong_sc, n_q * 2)
                        self.assertEqual(got_q, ref_q, f"replay {replay_i}: q output mismatch")
                        self.assertEqual(got_sc, ref_sc, f"replay {replay_i}: scale output mismatch")
                finally:
                    if gexec:
                        rt.graph_destroy(gexec)
                    rt.stream_destroy(stream)
                    for p in reversed(allocs):
                        rt.free(p)


if __name__ == "__main__":
    unittest.main()
