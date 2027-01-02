"""Round 6 Task F3.2 tests: chained ue8m7_to_row in C11 decode/prefill, CUDA Graph parity, and live demo_layer_cycle."""
from __future__ import annotations

import ctypes
import importlib
import math
import operator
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
from gpu_diag_lib.codegen_bundle_gate import verify_bundle  # noqa: E402
from gpu_diag_lib.codegen_multirung import emit_multirung_bundle  # noqa: E402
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


def _splitmix64(state: int) -> tuple[int, int]:
    state = (state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return state, z ^ (z >> 31)


def _f32_to_f16_bits(v: float) -> int:
    raw = struct.unpack("<I", struct.pack("<f", v))[0]
    s = (raw >> 16) & 0x8000
    e = ((raw >> 23) & 0xFF) - 127 + 15
    m = (raw >> 13) & 0x3FF
    if e <= 0:
        return s
    if e >= 31:
        return s | 0x7BFF
    return s | (e << 10) | m


def _f16_bits_to_f32(h: int) -> float:
    s = -1.0 if (h & 0x8000) else 1.0
    e = (h >> 10) & 0x1F
    m = h & 0x3FF
    if e == 0:
        return s * math.ldexp(float(m), -24)
    if e == 31:
        return 0.0
    return s * math.ldexp(float(1024 + m), e - 25)


def _f32_to_ue8m7_bits(v: float) -> int:
    raw = struct.unpack("<I", struct.pack("<f", v))[0]
    if (raw & 0x80000000) != 0 or raw > 0x7F800000:
        return 0
    return ((raw + 0xFFFF) >> 16) & 0xFFFF


def _ue8m7_bits_to_f32(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", (bits & 0xFFFF) << 16))[0]


def _cosine_sim(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return (dot / (na * nb)) if (na > 0.0 and nb > 0.0) else 0.0


def _round_clamp_i8(x: float) -> int:
    q = math.floor(x + 0.5) if x >= 0.0 else math.ceil(x - 0.5)
    return max(-127, min(127, q))


def _quant_row_i8(vals: list[float]) -> tuple[list[int], float]:
    gmax = max(abs(x) for x in vals)
    sc = gmax / 127.0
    inv = (127.0 / gmax) if gmax > 1e-30 else 0.0
    return [_round_clamp_i8(x * inv) for x in vals], sc


def _quant_i8_ue8m7_row(vals: list[float], n_grp: int) -> tuple[list[int], list[int]]:
    q_out = [0] * len(vals)
    sc_out = [0] * n_grp
    for g in range(n_grp):
        seg = vals[g * 128 : (g + 1) * 128]
        gmax = max(abs(x) for x in seg)
        sb = _f32_to_ue8m7_bits(gmax / 127.0)
        sc_out[g] = sb
        sf = _ue8m7_bits_to_f32(sb)
        inv = (1.0 / sf) if sf > 0.0 else 0.0
        for i, x in enumerate(seg):
            q_out[g * 128 + i] = _round_clamp_i8(x * inv)
    return q_out, sc_out


def _rmsnorm_quant_i8_ref(q_row: list[int], sc_u16: list[int], gamma: list[float], eps: float) -> tuple[list[int], float]:
    xs = [float(q_row[i]) * _ue8m7_bits_to_f32(sc_u16[i >> 7]) for i in range(len(q_row))]
    inv_rms = 1.0 / math.sqrt(sum(x * x for x in xs) / float(len(xs)) + eps)
    ys = [xs[i] * inv_rms * gamma[i] for i in range(len(xs))]
    return _quant_row_i8(ys)


def _gemv_int4_g128_res_ref(
    w_s4: list[list[int]], ws_f32: list[list[float]], x_row: list[int], x_sc: float,
    res_q: list[int] | None, res_sc_u16: list[int] | None, mix_scale: float = 1.0,
) -> list[float]:
    n_rows = len(w_s4)
    n_grp = len(ws_f32[0])
    out = [0.0] * n_rows
    for n in range(n_rows):
        acc = 0.0
        for g in range(n_grp):
            s = g * 128
            acc += float(sum(map(operator.mul, w_s4[n][s : s + 128], x_row[s : s + 128]))) * ws_f32[n][g]
        res = float(res_q[n]) * _ue8m7_bits_to_f32(res_sc_u16[n >> 7]) if (res_q is not None and res_sc_u16 is not None) else 0.0
        out[n] = mix_scale * (acc * x_sc) + res
    return out


def _make_int4_g128(rng: int, n_rows: int, k_dim: int, base: float, step: float):
    n_blk, n_grp = k_dim // 32, k_dim // 128
    packed = bytearray()
    ws_u16, w_s4, ws_f32 = [], [], []
    for _ in range(n_rows):
        row = [0] * k_dim
        for b in range(n_blk):
            blk = []
            for _ in range(32):
                rng, r = _splitmix64(rng)
                blk.append(int(r & 15) - 8)
            row[b * 32 : (b + 1) * 32] = blk
            for j in range(16):
                packed.append(((blk[j] + 8) & 0xF) | (((blk[j + 16] + 8) & 0xF) << 4))
        rsc = []
        for _ in range(n_grp):
            rng, r = _splitmix64(rng)
            sb = _f32_to_f16_bits(base + step * float(r & 15))
            ws_u16.append(sb)
            rsc.append(_f16_bits_to_f32(sb))
        w_s4.append(row)
        ws_f32.append(rsc)
    return rng, bytes(packed), ws_u16, w_s4, ws_f32


class ChainedLayerFp64F3Tests(unittest.TestCase):
    """Contract tests for Round 6 Task F3.2."""

    def _require_gpu(self) -> None:
        dev = probe_live_cuda_device()
        if dev is None or int(dev.get("sm_num") or 0) < 89 or not shutil.which("nvcc"):
            self.skipTest("requires live sm_89+ GPU and nvcc")

    def _setup_layer(self, rt, cg_ffi, *, n_tok: int, seq_len: int, n_q: int = 8, n_kv: int = 2, hd: int = 128):
        ptok = 32
        max_pages = (seq_len + ptok - 1) // ptok
        h_dim = n_q * hd
        n_grp = h_dim // 128
        allocs: list[int] = []

        def _a(nb: int) -> int:
            p = rt.alloc(max(256, nb))
            rt.memset_zero(p, max(256, nb))
            allocs.append(p)
            return p

        rng = 0xCAFEBABE51A7F00D
        h_ping_q = []
        h_ping_sc = []
        h_norm_gam = []
        h_q_i8, h_k_i8, h_v_i8 = [], [], []
        h_qs, h_ks, h_vs = [], [], []
        for _ in range(n_tok * h_dim):
            rng, r = _splitmix64(rng)
            h_ping_q.append(int(r % 193) - 96)
        for _ in range(n_tok * n_grp):
            rng, r = _splitmix64(rng)
            h_ping_sc.append(_f32_to_ue8m7_bits(0.015 + 0.004 * float(r & 15)))
        for _ in range(h_dim):
            rng, r = _splitmix64(rng)
            h_norm_gam.append(0.75 + 0.03 * float(r & 15))
        for _ in range(n_q * n_tok * hd):
            rng, r = _splitmix64(rng)
            h_q_i8.append((r & 31) - 16)
        for _ in range(n_kv * n_tok * hd):
            rng, r = _splitmix64(rng)
            h_k_i8.append((r & 31) - 16)
        for _ in range(n_kv * n_tok * hd):
            rng, r = _splitmix64(rng)
            h_v_i8.append((r & 31) - 16)
        for _ in range(n_q):
            rng, r = _splitmix64(rng)
            h_qs.append(0.02 + 0.003 * float(r & 7))
        for _ in range(n_kv * n_tok):
            rng, r = _splitmix64(rng)
            h_ks.append(0.02 + 0.003 * float(r & 7))
        for _ in range(n_kv * n_tok):
            rng, r = _splitmix64(rng)
            h_vs.append(0.02 + 0.008 * float(r & 7))

        rng, w_o_b, ws_o_u16, w_o_s4, ws_o_f32 = _make_int4_g128(rng, h_dim, h_dim, 0.0625, 0.015625)
        rng, w_ffn_b, ws_ffn_u16, w_ffn_s4, ws_ffn_f32 = _make_int4_g128(rng, h_dim, h_dim, 0.0625, 0.015625)
        rng, w_dn_b, ws_dn_u16, w_dn_s4, ws_dn_f32 = _make_int4_g128(rng, h_dim, h_dim, 0.046875, 0.01171875)

        d_ping_q, d_ping_sc = _a(n_tok * h_dim), _a(n_tok * n_grp * 2)
        d_pong_q, d_pong_sc = _a(n_tok * h_dim), _a(n_tok * n_grp * 2)
        d_act_q, d_act_sc, d_act_sum = _a(n_tok * h_dim), _a(n_tok * 4), _a(n_tok * 4)
        d_o_in_q, d_o_in_sc = _a(n_tok * h_dim), _a(n_tok * 4)
        d_dn_in_q, d_dn_in_sc = _a(n_tok * h_dim), _a(n_tok * 4)
        d_q, d_k, d_v = _a(len(h_q_i8)), _a(len(h_k_i8)), _a(len(h_v_i8))
        d_q_sc_f32, d_k_sc_f32, d_v_sc_f32 = _a(n_q * 4), _a(n_kv * n_tok * 4), _a(n_kv * n_tok * 4)
        d_q_sc_u16 = _a(n_q * 2)
        d_kv = _a(n_kv * max_pages * 8192)
        d_kb1 = _a(n_kv * seq_len * (hd // 32) * 4)
        d_bt = _a(n_kv * max_pages * 4)
        d_part_o, d_part_m, d_part_l = _a(4 * n_q * hd * 4), _a(4 * n_q * 4), _a(4 * n_q * 4)
        d_norm_gam = _a(h_dim * 4)
        d_w_o, d_ws_o = _a(len(w_o_b)), _a(len(ws_o_u16) * 2)
        d_w_ffn, d_ws_ffn = _a(len(w_ffn_b)), _a(len(ws_ffn_u16) * 2)
        d_w_dn, d_ws_dn = _a(len(w_dn_b)), _a(len(ws_dn_u16) * 2)
        d_row_ones = _a(h_dim * 2)
        d_pos, d_slot = _a(seq_len * 4), _a(seq_len * 4)
        d_k_sc_u16, d_v_sc_u16 = _a(n_tok * n_kv * 2), _a(n_tok * n_kv * 2)
        d_gam_qk = _a(n_q * hd * 4)
        d_kmean = _a(n_kv * hd * 4)

        rt.h2d(d_ping_q, struct.pack(f"<{len(h_ping_q)}b", *h_ping_q))
        rt.h2d(d_ping_sc, struct.pack(f"<{len(h_ping_sc)}H", *h_ping_sc))
        rt.h2d(d_norm_gam, struct.pack(f"<{h_dim}f", *h_norm_gam))
        rt.h2d(d_q, struct.pack(f"<{len(h_q_i8)}b", *h_q_i8))
        rt.h2d(d_k, struct.pack(f"<{len(h_k_i8)}b", *h_k_i8))
        rt.h2d(d_v, struct.pack(f"<{len(h_v_i8)}b", *h_v_i8))
        rt.h2d(d_q_sc_f32, struct.pack(f"<{len(h_qs)}f", *h_qs))
        rt.h2d(d_k_sc_f32, struct.pack(f"<{len(h_ks)}f", *h_ks))
        rt.h2d(d_v_sc_f32, struct.pack(f"<{len(h_vs)}f", *h_vs))
        rt.h2d(d_q_sc_u16, struct.pack(f"<{n_q}H", *[_f32_to_ue8m7_bits(0.25)] * n_q))
        rt.h2d(d_k_sc_u16, struct.pack(f"<{n_tok * n_kv}H", *[_f32_to_ue8m7_bits(0.5)] * (n_tok * n_kv)))
        rt.h2d(d_v_sc_u16, struct.pack(f"<{n_tok * n_kv}H", *[_f32_to_ue8m7_bits(0.5)] * (n_tok * n_kv)))
        rt.h2d(d_gam_qk, struct.pack(f"<{n_q * hd}f", *([1.0] * (n_q * hd))))
        rt.h2d(d_w_o, w_o_b)
        rt.h2d(d_ws_o, struct.pack(f"<{len(ws_o_u16)}H", *ws_o_u16))
        rt.h2d(d_w_ffn, w_ffn_b)
        rt.h2d(d_ws_ffn, struct.pack(f"<{len(ws_ffn_u16)}H", *ws_ffn_u16))
        rt.h2d(d_w_dn, w_dn_b)
        rt.h2d(d_ws_dn, struct.pack(f"<{len(ws_dn_u16)}H", *ws_dn_u16))
        rt.h2d(d_row_ones, struct.pack(f"<{h_dim}H", *([_f32_to_f16_bits(1.0)] * h_dim)))
        rt.h2d(d_pos, struct.pack(f"<{seq_len}i", *range(seq_len)))
        rt.h2d(d_slot, struct.pack(f"<{seq_len}i", *range(seq_len)))
        rt.h2d(d_bt, struct.pack(f"<{n_kv * max_pages}i", *[lp for _ in range(n_kv) for lp in range(max_pages)]))

        lw_attn = cg_ffi.CgLayerWeights(
            norm_attn_gamma=d_norm_gam, qk_gamma_k=d_gam_qk, qk_gamma_v=d_gam_qk, k_mean=d_kmean,
        )
        lw_full = cg_ffi.CgLayerWeights(
            norm_attn_gamma=d_norm_gam, norm_ffn_gamma=d_norm_gam,
            qk_gamma_k=d_gam_qk, qk_gamma_v=d_gam_qk, k_mean=d_kmean,
            w_o=cg_ffi.CgWeightDesc(data_ptr=d_w_o, aux_ptr=d_ws_o, scales_ptr=d_row_ones),
            w_ffn=cg_ffi.CgWeightDesc(data_ptr=d_w_ffn, aux_ptr=d_ws_ffn, scales_ptr=d_row_ones),
            w_down=cg_ffi.CgWeightDesc(data_ptr=d_w_dn, aux_ptr=d_ws_dn, scales_ptr=d_row_ones),
        )
        kv = cg_ffi.CgKvView(
            kv_pages=d_kv, k_b1=d_kb1, block_tables=d_bt, slot_mapping=d_slot,
            pos=d_pos, max_pages=max_pages, page_tokens=ptok, rotary_dim=hd,
        )
        sc = cg_ffi.CgLayerScratch(
            ping_q=d_ping_q, ping_scales=d_ping_sc, pong_q=d_pong_q, pong_scales=d_pong_sc,
            act_q=d_act_q, act_scale_f32=d_act_sc, act_sum_i32=d_act_sum,
            o_in_q=d_o_in_q, o_in_scale_f32=d_o_in_sc,
            down_in_q=d_dn_in_q, down_in_scale_f32=d_dn_in_sc,
            k_in=d_k, v_in=d_v, k_scales_in=d_k_sc_u16, v_scales_in=d_v_sc_u16,
            q_q=d_q, q_scales_ue8m7=d_q_sc_u16,
            q_scales_f32=d_q_sc_f32, k_scales_f32=d_k_sc_f32, v_scales_f32=d_v_sc_f32,
            part_o=d_part_o, part_m=d_part_m, part_l=d_part_l,
        )
        inv_s = 1.0 / math.sqrt(float(hd))
        neg_theta = -2.0 * math.log2(10000.0) / float(hd)
        step = cg_ffi.CgStepDesc(
            n_tokens=n_tok, seq_len=seq_len, prefix_len=0,
            hidden_size=h_dim, intermediate_size=h_dim,
            n_q_heads=n_q, n_kv_heads=n_kv, head_dim=hd, batch_size=1,
            split_kv=1, split_k=1, eps=1e-6, inv_sqrt_d=inv_s, mix_scale=1.0,
            neg_two_log2_theta_over_d=neg_theta, chain_ue8m7_bridge=1,
        )
        return {
            "allocs": allocs, "h_dim": h_dim, "n_grp": n_grp, "n_tok": n_tok,
            "ping_q_bytes": struct.pack(f"<{len(h_ping_q)}b", *h_ping_q),
            "ping_sc_bytes": struct.pack(f"<{len(h_ping_sc)}H", *h_ping_sc),
            "h_ping_q": h_ping_q, "h_ping_sc": h_ping_sc, "h_norm_gam": h_norm_gam,
            "w_o_s4": w_o_s4, "ws_o_f32": ws_o_f32,
            "w_ffn_s4": w_ffn_s4, "ws_ffn_f32": ws_ffn_f32,
            "w_dn_s4": w_dn_s4, "ws_dn_f32": ws_dn_f32,
            "lw_attn": lw_attn, "lw_full": lw_full, "kv": kv, "sc": sc, "step": step,
            "d_ping_q": d_ping_q, "d_ping_sc": d_ping_sc, "d_pong_q": d_pong_q, "d_pong_sc": d_pong_sc,
            "d_o_in_q": d_o_in_q, "d_o_in_sc": d_o_in_sc, "d_dn_in_q": d_dn_in_q, "d_dn_in_sc": d_dn_in_sc,
            "d_k": d_k, "d_v": d_v, "d_kv": d_kv, "len_k": len(h_k_i8), "len_v": len(h_v_i8),
            "kv_bytes": n_kv * max_pages * 8192,
        }

    def _ref_chain_row(self, st: dict, attn_q_row: list[int], attn_sc_row: list[int], m: int) -> list[float]:
        hd = st["h_dim"]
        ng = st["n_grp"]
        p_off, g_off = m * hd, m * ng
        attn_f = [float(attn_q_row[d]) * _ue8m7_bits_to_f32(attn_sc_row[d >> 7]) for d in range(hd)]
        o_in_q, o_in_sc = _quant_row_i8(attn_f)
        mid_f = _gemv_int4_g128_res_ref(
            st["w_o_s4"], st["ws_o_f32"], o_in_q, o_in_sc,
            st["h_ping_q"][p_off : p_off + hd], st["h_ping_sc"][g_off : g_off + ng],
        )
        mid_q, mid_sc = _quant_i8_ue8m7_row(mid_f, ng)
        nq_q, nq_sc = _rmsnorm_quant_i8_ref(mid_q, mid_sc, st["h_norm_gam"], 1e-6)
        ffn_f = _gemv_int4_g128_res_ref(st["w_ffn_s4"], st["ws_ffn_f32"], nq_q, nq_sc, None, None)
        ffn_q, ffn_sc = _quant_i8_ue8m7_row(ffn_f, ng)
        ffn_deq = [float(ffn_q[d]) * _ue8m7_bits_to_f32(ffn_sc[d >> 7]) for d in range(hd)]
        dn_q, dn_sc = _quant_row_i8(ffn_deq)
        return _gemv_int4_g128_res_ref(st["w_dn_s4"], st["ws_dn_f32"], dn_q, dn_sc, mid_q, mid_sc)

    def test_01_ue8m7_to_row_flag_bindings_and_verify_bundle(self) -> None:
        # contract: r6_connectivity_remediation_plan.md#L224-L233
        with tempfile.TemporaryDirectory(prefix="cg_r6_f32_bind_") as td:
            od = Path(td) / "dense"
            man = emit_multirung_bundle(
                out_dir=od, rungs="r2b_ada", profile="llm_dense", variants="1", verify=False, emit_py_demo=True
            )
            self.assertTrue(man.get("passed"))
            exec_c = (od / "common" / "cg_pipeline_exec.c").read_text(encoding="utf-8")
            self.assertIn("#define CG_PIPE_HAS_UE8M7_TO_ROW 1", exec_c)
            pat = re.compile(r"CgArgs_ue8m7_to_row\s+(\w+)\s*;\s*memset\(&\1,\s*0,\s*sizeof\(\1\)\);\s*(.*?cg_launch_ue8m7_to_row\s*\()", re.DOTALL)
            m = pat.search(exec_c)
            self.assertIsNotNone(m, "missing CgArgs_ue8m7_to_row block")
            assigned = set(re.findall(rf"\b{re.escape(m.group(1))}\.(\w+)\s*=", m.group(2)))
            expected = {str(p["name"]) for p in man["roles_spec"]["ue8m7_to_row"]["c_abi_params"]}
            self.assertEqual(sorted(expected - assigned), [])
            vb = verify_bundle(od, strict=False, profile="llm_dense")
            unbound = [f for f in (vb.get("failures") or []) if "BUNDLE_C11_UNBOUND_PARAM" in str(f)]
            self.assertEqual(unbound, [], f"unexpected unbound failures: {unbound}")
            demo_src = (od / "bindings" / "python" / "demo_layer_cycle.py").read_text(encoding="utf-8")
            self.assertNotIn("h_o_in_q", demo_src)
            self.assertNotIn("h_dn_in_q", demo_src)

    def test_02_live_chained_decode_prefill_fp64_and_graph_parity(self) -> None:
        # contract: task_F3_2.json M1, M2, M3
        self._require_gpu()
        with tempfile.TemporaryDirectory(prefix="cg_r6_f32_chain_") as td:
            od = Path(td) / "dense"
            emit_multirung_bundle(
                out_dir=od, rungs="r2b_ada", profile="llm_dense", variants="1", verify=False, emit_py_demo=True
            )
            br = build_bundle(od, rungs="r2b_ada")
            self.assertTrue(br["passed"], br.get("failures"))
            cg_ffi = _load_cg_ffi(od)
            with cg_ffi.CgRuntime(Path(br["runtime_so"]), od, device_id=0) as rt:
                stream = rt.stream_create()
                # Prefill (M=16)
                sp = self._setup_layer(rt, cg_ffi, n_tok=16, seq_len=16)
                try:
                    rt.exec_prefill(sp["lw_attn"], sp["kv"], sp["sc"], sp["step"])
                    rt.sync()
                    p_aq = list(struct.unpack(f"<{16 * sp['h_dim']}b", rt.d2h(sp["d_pong_q"], 16 * sp["h_dim"])))
                    p_as = list(struct.unpack(f"<{16 * sp['n_grp']}H", rt.d2h(sp["d_pong_sc"], 16 * sp["n_grp"] * 2)))
                    rt.memset_zero(sp["d_o_in_q"], 16 * sp["h_dim"])
                    rt.memset_zero(sp["d_o_in_sc"], 16 * 4)
                    rt.memset_zero(sp["d_dn_in_q"], 16 * sp["h_dim"])
                    rt.memset_zero(sp["d_dn_in_sc"], 16 * 4)
                    rt.exec_prefill(sp["lw_full"], sp["kv"], sp["sc"], sp["step"])
                    rt.sync()
                    self.assertTrue(any(rt.d2h(sp["d_o_in_q"], 16 * sp["h_dim"])))
                    self.assertTrue(any(rt.d2h(sp["d_dn_in_q"], 16 * sp["h_dim"])))
                    pre_q = list(struct.unpack(f"<{16 * sp['h_dim']}b", rt.d2h(sp["d_ping_q"], 16 * sp["h_dim"])))
                    pre_s = list(struct.unpack(f"<{16 * sp['n_grp']}H", rt.d2h(sp["d_ping_sc"], 16 * sp["n_grp"] * 2)))
                    for m in (0, 8, 15):
                        hd, ng = sp["h_dim"], sp["n_grp"]
                        gpu_r = [float(pre_q[m * hd + d]) * _ue8m7_bits_to_f32(pre_s[m * ng + (d >> 7)]) for d in range(hd)]
                        ref_r = self._ref_chain_row(sp, p_aq[m * hd : (m + 1) * hd], p_as[m * ng : (m + 1) * ng], m)
                        cos = _cosine_sim(gpu_r, ref_r)
                        self.assertGreaterEqual(cos, 0.99, f"prefill chained row {m} cos={cos:.6f}")
                finally:
                    for p in sp["allocs"]:
                        rt.free(p)

                # Decode (M=1) + fail-closed NULL o_in + CUDA Graph bit-exact parity
                sd = self._setup_layer(rt, cg_ffi, n_tok=1, seq_len=1)
                gexec = 0
                try:
                    sc_bad = cg_ffi.CgLayerScratch.from_buffer_copy(sd["sc"])
                    sc_bad.o_in_q = 0
                    rc_bad = rt._lib.cg_exec_layer_decode(
                        rt._ctx, ctypes.byref(sd["lw_full"]), ctypes.byref(sd["kv"]),
                        ctypes.byref(sc_bad), ctypes.byref(sd["step"]), ctypes.c_void_p(stream),
                    )
                    self.assertNotEqual(rc_bad, 0, "chained decode must fail closed when o_in_q == 0")

                    rt.exec_decode(sd["lw_attn"], sd["kv"], sd["sc"], sd["step"])
                    rt.sync()
                    d_aq = list(struct.unpack(f"<{sd['h_dim']}b", rt.d2h(sd["d_pong_q"], sd["h_dim"])))
                    d_as = list(struct.unpack(f"<{sd['n_grp']}H", rt.d2h(sd["d_pong_sc"], sd["n_grp"] * 2)))

                    def _reset_dec():
                        rt.h2d(sd["d_ping_q"], sd["ping_q_bytes"])
                        rt.h2d(sd["d_ping_sc"], sd["ping_sc_bytes"])
                        rt.memset_zero(sd["d_o_in_q"], sd["h_dim"])
                        rt.memset_zero(sd["d_o_in_sc"], 4)
                        rt.memset_zero(sd["d_dn_in_q"], sd["h_dim"])
                        rt.memset_zero(sd["d_dn_in_sc"], 4)
                        rt.sync()

                    _reset_dec()
                    rt.exec_decode(sd["lw_full"], sd["kv"], sd["sc"], sd["step"])
                    rt.sync()
                    self.assertTrue(any(rt.d2h(sd["d_o_in_q"], sd["h_dim"])))
                    self.assertTrue(any(rt.d2h(sd["d_dn_in_q"], sd["h_dim"])))
                    dec_q_raw = rt.d2h(sd["d_ping_q"], sd["h_dim"])
                    dec_sc_raw = rt.d2h(sd["d_ping_sc"], sd["n_grp"] * 2)
                    dec_q = list(struct.unpack(f"<{sd['h_dim']}b", dec_q_raw))
                    dec_s = list(struct.unpack(f"<{sd['n_grp']}H", dec_sc_raw))
                    gpu_d = [float(dec_q[d]) * _ue8m7_bits_to_f32(dec_s[d >> 7]) for d in range(sd["h_dim"])]
                    ref_d = self._ref_chain_row(sd, d_aq, d_as, 0)
                    self.assertGreaterEqual(_cosine_sim(gpu_d, ref_d), 0.99)

                    # CUDA Graph capture + launch bit-exact match
                    _reset_dec()
                    gexec = rt.exec_decode_capture_graph(sd["lw_full"], sd["kv"], sd["sc"], sd["step"], stream)
                    rt.sync(stream)
                    _reset_dec()
                    rt.graph_launch(gexec, stream)
                    rt.sync(stream)
                    self.assertEqual(rt.d2h(sd["d_ping_q"], sd["h_dim"]), dec_q_raw)
                    self.assertEqual(rt.d2h(sd["d_ping_sc"], sd["n_grp"] * 2), dec_sc_raw)
                finally:
                    if gexec:
                        rt.graph_destroy(gexec)
                    rt.stream_destroy(stream)
                    for p in sd["allocs"]:
                        rt.free(p)

    def test_03_live_kv_perturbation_propagates_through_wo_and_wdown(self) -> None:
        # contract: task_F3_2.json M1, M2
        self._require_gpu()
        with tempfile.TemporaryDirectory(prefix="cg_r6_f32_kvprop_") as td:
            od = Path(td) / "dense"
            emit_multirung_bundle(
                out_dir=od, rungs="r2b_ada", profile="llm_dense", variants="1", verify=False, emit_py_demo=True
            )
            br = build_bundle(od, rungs="r2b_ada")
            self.assertTrue(br["passed"], br.get("failures"))
            cg_ffi = _load_cg_ffi(od)
            with cg_ffi.CgRuntime(Path(br["runtime_so"]), od, device_id=0) as rt:
                sd = self._setup_layer(rt, cg_ffi, n_tok=1, seq_len=1)
                try:
                    def _run_once(seed_off: int):
                        rt.h2d(sd["d_ping_q"], sd["ping_q_bytes"])
                        rt.h2d(sd["d_ping_sc"], sd["ping_sc_bytes"])
                        rt.memset_zero(sd["d_kv"], sd["kv_bytes"])
                        rt.memset_zero(sd["d_o_in_q"], sd["h_dim"])
                        rt.memset_zero(sd["d_o_in_sc"], 4)
                        rt.memset_zero(sd["d_dn_in_q"], sd["h_dim"])
                        rt.memset_zero(sd["d_dn_in_sc"], 4)
                        v_pat = bytes((((i * 13 + seed_off) % 97) - 48) & 0xFF for i in range(sd["len_v"]))
                        rt.h2d(sd["d_v"], v_pat)
                        rt.exec_decode(sd["lw_full"], sd["kv"], sd["sc"], sd["step"])
                        rt.sync()
                        return (
                            rt.d2h(sd["d_o_in_q"], sd["h_dim"]),
                            rt.d2h(sd["d_dn_in_q"], sd["h_dim"]),
                            rt.d2h(sd["d_ping_q"], sd["h_dim"]),
                        )

                    o1, d1, out1 = _run_once(3)
                    o2, d2, out2 = _run_once(41)
                    self.assertNotEqual(o1, o2, "KV perturbation did not reach o_in_q via ue8m7_to_row")
                    self.assertNotEqual(d1, d2, "KV perturbation did not reach down_in_q via W_o->norm->FFN->ue8m7_to_row")
                    self.assertNotEqual(out1, out2, "KV perturbation did not reach final residual output via W_down")
                finally:
                    for p in sd["allocs"]:
                        rt.free(p)

    def test_04_live_demo_layer_cycle_verify_fp64_and_plant_fault(self) -> None:
        # contract: task_F3_2.json M4
        self._require_gpu()
        with tempfile.TemporaryDirectory(prefix="cg_r6_f32_demo_") as td:
            od = Path(td) / "dense"
            emit_multirung_bundle(
                out_dir=od, rungs="r2b_ada", profile="llm_dense", variants="regime", verify=False, emit_py_demo=True
            )
            br = build_bundle(od, rungs="r2b_ada")
            self.assertTrue(br["passed"], br.get("failures"))
            demo = od / "bindings" / "python" / "demo_layer_cycle.py"
            ok_r = subprocess.run(
                [sys.executable, str(demo), "--bundle-dir", str(od), "--lib", str(br["runtime_so"]), "--verify-fp64"],
                text=True, capture_output=True, check=False,
            )
            self.assertEqual(ok_r.returncode, 0, ok_r.stdout + ok_r.stderr)
            self.assertIn("DEMO_LAYER_CYCLE: PASS", ok_r.stdout)

            bad_r = subprocess.run(
                [sys.executable, str(demo), "--bundle-dir", str(od), "--lib", str(br["runtime_so"]), "--verify-fp64", "--plant-fault"],
                text=True, capture_output=True, check=False,
            )
            self.assertNotEqual(bad_r.returncode, 0, bad_r.stdout + bad_r.stderr)
            self.assertIn("DEMO_LAYER_CYCLE: FAIL", bad_r.stderr)


if __name__ == "__main__":
    unittest.main()
