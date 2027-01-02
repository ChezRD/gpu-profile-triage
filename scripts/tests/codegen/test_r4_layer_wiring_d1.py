"""Round 4 D1.1 tests: proj_decode i8_ue8m7, norm_qk_rope_q, attn=mla guard, contiguous FP8 rungs."""
from __future__ import annotations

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

from gpu_diag_lib.codegen_bundle import plan_fusion_bundle  # noqa: E402
from gpu_diag_lib.codegen_bundle_build import build_bundle  # noqa: E402
from gpu_diag_lib.codegen_bundle_gate import verify_bundle  # noqa: E402
from gpu_diag_lib.codegen_multirung import emit_multirung_bundle  # noqa: E402
from gpu_diag_lib.codegen_pipeline_api import _build_bindings, _param_map  # noqa: E402
from gpu_diag_lib.cuda_caps import probe_live_cuda_device  # noqa: E402


def _all_step_roles(manifest: dict) -> set[str]:
    steps = (manifest.get("pipeline_graph") or {}).get("steps") or {}
    return {
        str(s.get("role"))
        for mode_steps in steps.values()
        for s in (mode_steps or [])
        if isinstance(s, dict) and s.get("role")
    }


def _extract_bound_fields(block_txt: str, var_nm: str) -> set[str]:
    return set(re.findall(rf"\b{re.escape(var_nm)}\.([A-Za-z_][A-Za-z0-9_]*)\s*=", block_txt))


def _decode_ue8m7(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", (bits & 0xFFFF) << 16))[0]


def _pack_int4_g128_matrix(rows: int, cols: int, val_fn) -> tuple[bytes, bytes]:
    """Pack int4_g128 weight matrix (k_b32 = cols/32 uint4 blocks/row, f16 scales per 128 cols)."""
    k_b32 = cols // 32
    n_g = cols // 128
    w_buf = bytearray(rows * k_b32 * 16)
    s_buf = bytearray(rows * n_g * 2)
    for r in range(rows):
        for b in range(k_b32):
            off = (r * k_b32 + b) * 16
            for w in range(4):
                word = 0
                for byte_i in range(4):
                    idx_lo = b * 32 + w * 4 + byte_i
                    idx_hi = b * 32 + 16 + w * 4 + byte_i
                    lo = int(val_fn(r, idx_lo))
                    hi = int(val_fn(r, idx_hi))
                    nib = ((lo + 8) & 0xF) | (((hi + 8) & 0xF) << 4)
                    word |= nib << (byte_i * 8)
                struct.pack_into("<I", w_buf, off + w * 4, word)
        for g in range(n_g):
            struct.pack_into("<H", s_buf, (r * n_g + g) * 2, 0x3800)  # f16(0.5)
    return bytes(w_buf), bytes(s_buf)


class R4LayerWiringD1Tests(unittest.TestCase):
    def test_01_proj_decode_i8_ue8m7_norm_qk_rope_q_and_pipeline_graph_edges(self) -> None:
        with tempfile.TemporaryDirectory(prefix="cg_r4_d1_pg_") as td:
            od = Path(td) / "dense_all"
            m = emit_multirung_bundle(
                out_dir=od,
                rungs="all",
                profile="llm_dense",
                fusion_level="L1",
                verify=False,
                deep_verify=False,
                variants="1",
            )
            self.assertEqual(len(m["emitted_rungs"]), 9)
            rs = m["roles_spec"]

            # M1: proj_decode emits i8_ue8m7 11-param ABI across all 9 rungs (no float* d_out)
            self.assertIn("proj_decode", rs)
            pd_params = [p["name"] for p in rs["proj_decode"]["c_abi_params"]]
            self.assertEqual(
                pd_params,
                [
                    "w_q4_u4", "w_scales_f16", "x_q_u4", "x_scale_row",
                    "res_q_in", "res_scales_in", "d_out_q", "d_out_scales",
                    "mix_scale", "n_out", "k_dim",
                ],
            )
            self.assertNotIn("d_out", pd_params)
            for r_id in m["emitted_rungs"]:
                self.assertIn("proj_decode", m["rungs"][r_id]["role_tables"], r_id)
                self.assertIn("norm_qk_rope_q", m["rungs"][r_id]["role_tables"], r_id)

            # M2: norm_qk_rope_q emitted alongside norm_qk_rope_kv with q_q + q_scales_ue8m7
            self.assertIn("norm_qk_rope_q", rs)
            qq_params = {p["name"] for p in rs["norm_qk_rope_q"]["c_abi_params"]}
            self.assertTrue({"q_q_in", "q_scales_in", "gamma_q", "pos", "q_q", "q_scales_ue8m7"}.issubset(qq_params))

            pg = m.get("pipeline_graph") or {}
            edges = pg.get("edges") or []
            # No duplicate identical edges
            edge_keys = [
                (e["mode"], e["from_role"], e["from_param"], e["to_role"], e["to_param"], e["tensor"])
                for e in edges
            ]
            self.assertEqual(len(edge_keys), len(set(edge_keys)), "Duplicate identical edges in pipeline_graph")

            edge_set = {(e["mode"], e["from_role"], e["from_param"], e["to_role"], e["to_param"]) for e in edges}
            self.assertIn(("decode", "norm_qk_rope_q", "q_q", "attn_decode", "q_q"), edge_set)
            self.assertIn(("decode", "norm_qk_rope_q", "q_scales_ue8m7", "attn_decode", "q_scales_ue8m7"), edge_set)
            self.assertIn(("prefill", "proj", "d_out_q", "norm_qk_rope_q", "q_q_in"), edge_set)
            self.assertIn(("prefill", "proj", "d_out_scales", "norm_qk_rope_q", "q_scales_in"), edge_set)
            self.assertIn(("decode", "proj", "d_out_q", "norm_qk_rope_q", "q_q_in"), edge_set)
            self.assertIn(("decode", "proj", "d_out_scales", "norm_qk_rope_q", "q_scales_in"), edge_set)
            self.assertIn(("decode", "proj_decode", "d_out_q", "norm_qk_rope_q", "q_q_in"), edge_set)
            self.assertIn(("decode", "proj_decode", "d_out_scales", "norm_qk_rope_q", "q_scales_in"), edge_set)
            self.assertIn(("decode", "proj_decode", "d_out_q", "norm_qk_rope_kv", "k_q_in"), edge_set)
            self.assertIn(("decode", "proj_decode", "d_out_scales", "norm_qk_rope_kv", "k_scales_in"), edge_set)
            self.assertIn(("decode", "proj_decode", "d_out_q", "norm_quant", "x_q_in"), edge_set)
            self.assertIn(("decode", "proj_decode", "d_out_scales", "norm_quant", "x_scales_in"), edge_set)

            step_roles = _all_step_roles(m)
            for role in ("norm_qk_rope_q", "proj_decode", "residual_bias_cast", "proj_s8"):
                self.assertIn(role, step_roles, f"{role} missing from pipeline_graph.steps")

            vr = verify_bundle(od, strict=False)
            self.assertTrue(vr["passed"], vr["failures"])

            # Speculative profile includes spec_accept_reject and retrieve_2stage steps
            od_spec = Path(td) / "spec"
            m_spec = emit_multirung_bundle(
                out_dir=od_spec,
                rungs="r2b_ada",
                profile="llm_speculative",
                fusion_level="L1",
                verify=False,
                deep_verify=False,
                variants="1",
            )
            spec_steps = _all_step_roles(m_spec)
            for role in ("spec_accept_reject", "retrieve_2stage", "proj_s8"):
                self.assertIn(role, spec_steps, f"{role} missing from speculative pipeline_graph.steps")
            vr_spec = verify_bundle(od_spec, strict=False, profile="llm_speculative")
            self.assertTrue(vr_spec["passed"], vr_spec["failures"])

    def test_02_attn_mla_guard_llm_dense_passes_verify_bundle(self) -> None:
        # M3: llm_dense + attn=mla must never emit norm_qk_rope_kv or norm_qk_rope_q
        with tempfile.TemporaryDirectory(prefix="cg_r4_d1_mla_") as td:
            for extra in ("", ",norm=qk_norm"):
                od = Path(td) / f"mla_{len(extra)}"
                m = emit_multirung_bundle(
                    out_dir=od,
                    rungs="all",
                    profile="llm_dense",
                    fusion_level="L1",
                    model_traits=f"attn=mla{extra}",
                    verify=False,
                    deep_verify=False,
                    variants="1",
                )
                self.assertEqual(len(m["emitted_rungs"]), 6, m["emitted_rungs"])
                self.assertEqual(
                    [s["rung"] for s in m["skipped_rungs"]],
                    ["r0_dp4a", "r0b_volta", "r1_turing"],
                )
                self.assertNotIn("norm_qk_rope_kv", m["roles_spec"])
                self.assertNotIn("norm_qk_rope_q", m["roles_spec"])
                vr = verify_bundle(od, strict=False)
                self.assertTrue(vr["passed"], vr["failures"])

    def test_03_fp8_e4m3_b128_contiguous_rungs_zero_hole(self) -> None:
        # M4: FP8 traits require sm_89+ so --rungs all emits contiguous r2b_ada..r5_bw_rtx (4 rungs)
        for wq in ("fp8_e4m3_b128", "fp8_e5m2_b128", "mxfp8"):
            for bad_rung in ("r0_dp4a", "r0b_volta", "r1_turing", "r2_ampere_dc", "r2_ampere"):
                with self.assertRaises(ValueError, msg=f"{wq} must reject {bad_rung}"):
                    plan_fusion_bundle(rung=bad_rung, profile="llm_dense", model_traits=f"weight_quant={wq}")

        with tempfile.TemporaryDirectory(prefix="cg_r4_d1_fp8_") as td:
            od = Path(td) / "fp8_all"
            m = emit_multirung_bundle(
                out_dir=od,
                rungs="all",
                profile="llm_dense",
                fusion_level="L1",
                model_traits="weight_quant=fp8_e4m3_b128",
                verify=False,
                deep_verify=False,
                variants="1",
            )
            self.assertEqual(
                m["emitted_rungs"],
                ["r2b_ada", "r3_hopper", "r4_bw_dc", "r5_bw_rtx"],
            )
            self.assertEqual(
                sorted(s["rung"] for s in m["skipped_rungs"]),
                ["r0_dp4a", "r0b_volta", "r1_turing", "r2_ampere", "r2_ampere_dc"],
            )
            vr = verify_bundle(od, strict=False)
            self.assertTrue(vr["passed"], vr["failures"])

    def test_04_c11_bindings_complete_and_strict_compile(self) -> None:
        # M5: 100% of proj_decode and norm_qk_rope_q ptr params bound + strict C11 -Werror
        with tempfile.TemporaryDirectory(prefix="cg_r4_d1_c11_") as td:
            for resid in ("i8_ue8m7", "i16_ue8m7", "fp32"):
                od = Path(td) / f"res_{resid}"
                m = emit_multirung_bundle(
                    out_dir=od,
                    rungs="r2b_ada",
                    profile="llm_dense",
                    fusion_level="L1",
                    model_traits=f"resid={resid}",
                    verify=False,
                    deep_verify=False,
                    variants="1",
                )
                rs = m["roles_spec"]
                binds = _build_bindings(rs)
                for rname, tok, var_nm in (
                    ("proj_decode", "@@BIND_PROJ_DECODE@@", "da"),
                    ("norm_qk_rope_q", "@@BIND_QK_ROPE_Q@@", "qq"),
                ):
                    pm = _param_map(rs, rname)
                    ptr_fields = {k for k, p in pm.items() if int(p.get("ptr_depth") or 0) > 0}
                    bound = _extract_bound_fields(binds[tok], var_nm)
                    self.assertEqual(sorted(ptr_fields - bound), [], f"{resid}/{rname} unbound ptrs")

                exec_c = (od / "common" / "cg_pipeline_exec.c").read_text(encoding="utf-8")
                self.assertNotRegex(exec_c, r"@@[A-Z0-9_]+@@")
                self.assertIn("#define CG_PIPE_HAS_QK_ROPE_Q 1", exec_c)
                if resid == "i8_ue8m7":
                    self.assertIn("#define CG_PIPE_PROJ_DECODE_I8 1", exec_c)
                    self.assertIn("(n_dim + 127) / 128", exec_c)
                    self.assertIn("out_q != 0u && out_sc != 0u", exec_c)
                else:
                    self.assertIn("#define CG_PIPE_PROJ_DECODE_I8 0", exec_c)

                self.assertIn("(step->n_q_heads + 2 * step->n_kv_heads) * step->head_dim", exec_c)
                self.assertIn("sc->o_in_q == sc->pong_q", exec_c)

                cc = subprocess.run(
                    [
                        "cc", "-std=c11", "-Wall", "-Wextra", "-Werror", "-fsyntax-only",
                        f"-I{od / 'common'}", str(od / "common" / "cg_pipeline_exec.c"),
                    ],
                    capture_output=True, text=True, check=False,
                )
                self.assertEqual(cc.returncode, 0, f"{resid} C11 compile failed:\n{cc.stderr}")

    def test_05_live_gpu_m1_proj_decode_qk_rope_q_kv_attn_and_aliasing_guard(self) -> None:
        dev = probe_live_cuda_device()
        if dev is None or int(dev.get("sm_num") or 0) < 89 or not shutil.which("nvcc"):
            self.skipTest("Requires live sm_89+ GPU and nvcc")

        with tempfile.TemporaryDirectory(prefix="cg_r4_d1_gpu_") as td:
            od = Path(td) / "dense_l1"
            emit_multirung_bundle(
                out_dir=od,
                rungs="r2b_ada",
                profile="llm_dense",
                fusion_level="L1",
                verify=False,
                deep_verify=False,
                variants="1",
                emit_py_demo=True,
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

            n_q, n_kv, hd, ptok, seq_len, max_pages, n_splits = 4, 2, 128, 32, 256, 8, 2
            h_dim = n_q * hd  # 512
            qkv_dim = (n_q + 2 * n_kv) * hd  # 1024
            kv_words = n_kv * max_pages * (8192 // 4)
            q_w = n_q * (hd // 4)
            part_rows = n_splits * n_q
            in_w = seq_len * n_kv * (hd // 4)
            in_sc = seq_len * n_kv

            w_qkv_b, ws_qkv_b = _pack_int4_g128_matrix(qkv_dim, h_dim, lambda r, c: ((r * 3 + c * 5) % 13) - 6)
            w_o_b, ws_o_b = _pack_int4_g128_matrix(h_dim, h_dim, lambda r, c: ((r * 7 + c * 2) % 11) - 5)

            with cg_ffi_mod.CgRuntime(br["runtime_so"], od, device_id=0) as rt:
                allocs: list[int] = []

                def _a(nb: int) -> int:
                    p = rt.alloc(max(256, nb))
                    allocs.append(p)
                    return p

                try:
                    d_ping_q = _a(h_dim)
                    d_ping_sc = _a((h_dim // 128) * 2)
                    d_pong_q = _a(qkv_dim)
                    d_pong_sc = _a((qkv_dim // 128) * 2)
                    d_act_q = _a(h_dim)
                    d_act_sc = _a(256)
                    d_norm_gam = _a(h_dim * 4)
                    d_w_qkv = _a(len(w_qkv_b))
                    d_ws_qkv = _a(len(ws_qkv_b))
                    d_w_o = _a(len(w_o_b))
                    d_ws_o = _a(len(ws_o_b))
                    d_o_in_q = _a(h_dim)
                    d_o_in_sc = _a(256)
                    d_gam_q = _a(n_q * hd * 4)
                    d_gam_k = _a(n_kv * hd * 4)
                    d_kmean = _a(n_kv * hd * 4)
                    d_k_in = _a(in_w * 4)
                    d_v_in = _a(in_w * 4)
                    d_k_sc = _a(in_sc * 2)
                    d_v_sc = _a(in_sc * 2)
                    d_pos = _a(seq_len * 4)
                    d_slot = _a(seq_len * 4)
                    d_bt = _a(n_kv * max_pages * 4)
                    d_kv = _a(kv_words * 4)
                    d_kb1 = _a(n_kv * seq_len * (hd // 32) * 4)
                    d_q_q = _a(q_w * 4)
                    d_q_sc = _a(n_q * 2)
                    d_part_o = _a(part_rows * hd * 4)
                    d_part_m = _a(part_rows * 4)
                    d_part_l = _a(part_rows * 4)

                    h_in_bytes = bytes([((i * 11 + 3) % 81) - 40 & 0xFF for i in range(h_dim)])
                    rt.h2d(d_ping_q, h_in_bytes)
                    rt.h2d(d_ping_sc, struct.pack(f"<{h_dim // 128}H", *([0x3F80] * (h_dim // 128))))
                    rt.h2d(d_norm_gam, struct.pack(f"<{h_dim}f", *([1.0 + 0.01 * (i % 7) for i in range(h_dim)])))
                    rt.h2d(d_w_qkv, w_qkv_b)
                    rt.h2d(d_ws_qkv, ws_qkv_b)
                    rt.h2d(d_w_o, w_o_b)
                    rt.h2d(d_ws_o, ws_o_b)
                    rt.h2d(d_o_in_q, bytes([((i * 5 + 1) % 61) - 30 & 0xFF for i in range(h_dim)]))
                    rt.h2d(d_o_in_sc, struct.pack("<f", 0.02))
                    rt.h2d(d_gam_q, struct.pack(f"<{n_q * hd}f", *([1.0 + 0.005 * (i % 11) for i in range(n_q * hd)])))
                    rt.h2d(d_gam_k, struct.pack(f"<{n_kv * hd}f", *([1.0] * (n_kv * hd))))
                    rt.memset_zero(d_kmean, n_kv * hd * 4)
                    rt.h2d(d_k_in, struct.pack(f"<{in_w}I", *([0x05040302] * in_w)))
                    rt.h2d(d_v_in, struct.pack(f"<{in_w}I", *([0x03020104] * in_w)))
                    rt.h2d(d_k_sc, struct.pack(f"<{in_sc}H", *([0x3F80] * in_sc)))
                    rt.h2d(d_v_sc, struct.pack(f"<{in_sc}H", *([0x3F80] * in_sc)))
                    rt.h2d(d_pos, struct.pack(f"<{seq_len}i", *range(seq_len)))
                    rt.h2d(d_slot, struct.pack(f"<{seq_len}i", *range(seq_len)))
                    rt.h2d(d_bt, struct.pack(f"<{n_kv * max_pages}i", *([i % max_pages for i in range(n_kv * max_pages)])))
                    rt.memset_zero(d_kv, kv_words * 4)
                    rt.memset_zero(d_kb1, n_kv * seq_len * (hd // 32) * 4)
                    rt.memset_zero(d_q_q, q_w * 4)
                    rt.memset_zero(d_q_sc, n_q * 2)
                    rt.memset_zero(d_pong_q, qkv_dim)
                    rt.memset_zero(d_pong_sc, (qkv_dim // 128) * 2)

                    lw = cg_ffi_mod.CgLayerWeights(
                        norm_attn_gamma=d_norm_gam,
                        w_qkv=cg_ffi_mod.CgWeightDesc(data_ptr=d_w_qkv, scales_ptr=d_ws_qkv),
                        qk_gamma_k=d_gam_q,
                        qk_gamma_v=d_gam_k,
                        k_mean=d_kmean,
                    )
                    kv = cg_ffi_mod.CgKvView(
                        kv_pages=d_kv, k_b1=d_kb1, block_tables=d_bt, slot_mapping=d_slot, pos=d_pos,
                        max_pages=max_pages, page_tokens=ptok, rotary_dim=hd,
                    )
                    sc = cg_ffi_mod.CgLayerScratch(
                        ping_q=d_ping_q, ping_scales=d_ping_sc,
                        pong_q=d_pong_q, pong_scales=d_pong_sc,
                        act_q=d_act_q, act_scale_f32=d_act_sc,
                        k_in=d_k_in, v_in=d_v_in, k_scales_in=d_k_sc, v_scales_in=d_v_sc,
                        q_q=d_q_q, q_scales_ue8m7=d_q_sc,
                        part_o=d_part_o, part_m=d_part_m, part_l=d_part_l,
                    )
                    stp = cg_ffi_mod.CgStepDesc(
                        n_tokens=1, seq_len=seq_len, hidden_size=h_dim, intermediate_size=h_dim,
                        n_q_heads=n_q, n_kv_heads=n_kv, head_dim=hd, batch_size=1, split_kv=n_splits,
                        eps=1e-6, inv_sqrt_d=1.0 / math.sqrt(hd),
                        neg_two_log2_theta_over_d=-2.0 * math.log2(10000.0) / hd,
                        mix_scale=1.0,
                    )

                    # Full M=1 decode: norm -> proj_decode(i8_ue8m7) -> norm_qk_rope_q -> norm_qk_rope_kv -> attn_decode
                    rt.exec_decode(lw, kv, sc, stp)
                    rt.sync()

                    got_q = rt.d2h(d_q_q, q_w * 4)
                    got_qsc = struct.unpack(f"<{n_q}H", rt.d2h(d_q_sc, n_q * 2))
                    self.assertTrue(any(b != 0 for b in got_q), "norm_qk_rope_q did not write non-zero q_q")
                    self.assertTrue(all(math.isfinite(_decode_ue8m7(s)) and _decode_ue8m7(s) > 0.0 for s in got_qsc))

                    got_out = rt.d2h(d_pong_q, h_dim)
                    got_osc = struct.unpack(f"<{n_q}H", rt.d2h(d_pong_sc, n_q * 2))
                    self.assertTrue(any(b != 0 for b in got_out), "attn_decode did not produce non-zero pong_q")
                    self.assertTrue(all(math.isfinite(_decode_ue8m7(s)) and _decode_ue8m7(s) > 0.0 for s in got_osc))

                    # Verify o_in_q == pong_q aliasing fails closed when w_o.data_ptr != 0
                    lw_o = cg_ffi_mod.CgLayerWeights(
                        norm_attn_gamma=d_norm_gam,
                        w_qkv=cg_ffi_mod.CgWeightDesc(data_ptr=d_w_qkv, scales_ptr=d_ws_qkv),
                        qk_gamma_k=d_gam_q,
                        qk_gamma_v=d_gam_k,
                        k_mean=d_kmean,
                        w_o=cg_ffi_mod.CgWeightDesc(data_ptr=d_w_o, scales_ptr=d_ws_o),
                    )
                    sc_alias = cg_ffi_mod.CgLayerScratch(
                        ping_q=d_ping_q, ping_scales=d_ping_sc,
                        pong_q=d_pong_q, pong_scales=d_pong_sc,
                        act_q=d_act_q, act_scale_f32=d_act_sc,
                        o_in_q=d_pong_q, o_in_scale_f32=d_o_in_sc,
                        k_in=d_k_in, v_in=d_v_in, k_scales_in=d_k_sc, v_scales_in=d_v_sc,
                        q_q=d_q_q, q_scales_ue8m7=d_q_sc,
                        part_o=d_part_o, part_m=d_part_m, part_l=d_part_l,
                    )
                    with self.assertRaises(RuntimeError):
                        rt.exec_decode(lw_o, kv, sc_alias, stp)

                    # With distinct o_in_q, W_o via M=1 proj_decode (i8_ue8m7) succeeds with non-zero finite output
                    sc_ok = cg_ffi_mod.CgLayerScratch(
                        ping_q=d_ping_q, ping_scales=d_ping_sc,
                        pong_q=d_pong_q, pong_scales=d_pong_sc,
                        act_q=d_act_q, act_scale_f32=d_act_sc,
                        o_in_q=d_o_in_q, o_in_scale_f32=d_o_in_sc,
                        k_in=d_k_in, v_in=d_v_in, k_scales_in=d_k_sc, v_scales_in=d_v_sc,
                        q_q=d_q_q, q_scales_ue8m7=d_q_sc,
                        part_o=d_part_o, part_m=d_part_m, part_l=d_part_l,
                    )
                    rt.memset_zero(d_pong_q, h_dim)
                    rt.memset_zero(d_pong_sc, n_q * 2)
                    rt.exec_decode(lw_o, kv, sc_ok, stp)
                    rt.sync()
                    got_wo = rt.d2h(d_pong_q, h_dim)
                    got_wo_sc = struct.unpack(f"<{n_q}H", rt.d2h(d_pong_sc, n_q * 2))
                    self.assertTrue(any(b != 0 for b in got_wo), "W_o via proj_decode produced all zeros")
                    self.assertTrue(all(math.isfinite(_decode_ue8m7(s)) and _decode_ue8m7(s) > 0.0 for s in got_wo_sc))
                finally:
                    for p in reversed(allocs):
                        rt.free(p)


if __name__ == "__main__":
    unittest.main()
