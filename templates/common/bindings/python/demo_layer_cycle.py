"""Pure-stdlib `ctypes` end-to-end single-layer cycle demo over `libcg_runtime.so`."""
from __future__ import annotations

import argparse
import ctypes
import json
import math
import operator
import struct
import sys
from pathlib import Path

from cg_ffi import (
    CgBatchGeom,
    CgKvView,
    CgLayerScratch,
    CgLayerWeights,
    CgModelGeom,
    CgRuntime,
    CgStepDesc,
    CgWeightDesc,
)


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
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def _make_int4_g128_matrix(
    rng: int, n_rows: int, k_dim: int, scale_base: float, scale_step: float,
) -> tuple[int, bytes, list[int], list[list[int]], list[list[float]]]:
    """Generate deterministic non-uniform `int4_g128` weights + f16 group scales."""
    n_blk32 = k_dim // 32
    n_grp = k_dim // 128
    packed = bytearray()
    ws_u16: list[int] = []
    w_s4_rows: list[list[int]] = []
    ws_f32_rows: list[list[float]] = []
    for _ in range(n_rows):
        row_vals = [0] * k_dim
        for b in range(n_blk32):
            off = b * 32
            blk_vals: list[int] = []
            for _ in range(32):
                rng, r = _splitmix64(rng)
                blk_vals.append(int(r & 15) - 8)
            row_vals[off : off + 32] = blk_vals
            for j in range(16):
                lo = blk_vals[j] + 8
                hi = blk_vals[j + 16] + 8
                packed.append((lo & 0xF) | ((hi & 0xF) << 4))
        row_sc_f32: list[float] = []
        for _ in range(n_grp):
            rng, r = _splitmix64(rng)
            sb = _f32_to_f16_bits(scale_base + scale_step * float(r & 15))
            ws_u16.append(sb)
            row_sc_f32.append(_f16_bits_to_f32(sb))
        w_s4_rows.append(row_vals)
        ws_f32_rows.append(row_sc_f32)
    return rng, bytes(packed), ws_u16, w_s4_rows, ws_f32_rows


def _round_clamp_i8(x: float) -> int:
    q = math.floor(x + 0.5) if x >= 0.0 else math.ceil(x - 0.5)
    return max(-127, min(127, q))


def _quant_row_i8(vals: list[float]) -> tuple[list[int], float]:
    """Quantize a float row to symmetric per-row INT8 matching `ue8m7_to_row_i8_impl`."""
    gmax = max(abs(x) for x in vals)
    sc = gmax / 127.0
    inv = (127.0 / gmax) if gmax > 1e-30 else 0.0
    return [_round_clamp_i8(x * inv) for x in vals], sc


def _rmsnorm_quant_i8_ref_fp64(
    q_row: list[int], sc_u16: list[int], gamma: list[float], eps: float,
) -> tuple[list[int], float]:
    xs = [float(q_row[i]) * _ue8m7_bits_to_f32(sc_u16[i >> 7]) for i in range(len(q_row))]
    inv_rms = 1.0 / math.sqrt(sum(x * x for x in xs) / float(len(xs)) + eps)
    return _quant_row_i8([xs[i] * inv_rms * gamma[i] for i in range(len(xs))])


def _quant_i8_ue8m7_row(vals: list[float], n_grp: int) -> tuple[list[int], list[int]]:
    """Quantize a float row to `i8_ue8m7` (group=128, ceil scale) matching `swapab_res_ue8m7_store`."""
    q_out = [0] * len(vals)
    sc_out = [0] * n_grp
    for g in range(n_grp):
        base = g * 128
        seg = vals[base : base + 128]
        gmax = max(abs(x) for x in seg)
        sb = _f32_to_ue8m7_bits(gmax / 127.0)
        sc_out[g] = sb
        sf = _ue8m7_bits_to_f32(sb)
        inv = (1.0 / sf) if sf > 0.0 else 0.0
        for i, x in enumerate(seg):
            q_out[base + i] = _round_clamp_i8(x * inv)
    return q_out, sc_out


def _gemv_int4_g128_res_ref_fp64(
    w_s4_rows: list[list[int]],
    ws_f32_rows: list[list[float]],
    x_row: list[int],
    x_sc: float,
    res_q_row: list[int] | None,
    res_sc_u16_row: list[int] | None,
    mix_scale: float,
) -> list[float]:
    n_rows = len(w_s4_rows)
    n_grp = len(ws_f32_rows[0])
    res_sc_f = [_ue8m7_bits_to_f32(b) for b in res_sc_u16_row] if res_sc_u16_row is not None else None
    out = [0.0] * n_rows
    for n in range(n_rows):
        w_r = w_s4_rows[n]
        ws_r = ws_f32_rows[n]
        acc = 0.0
        for g in range(n_grp):
            s = g * 128
            e = s + 128
            dot = sum(map(operator.mul, w_r[s:e], x_row[s:e]))
            acc += float(dot) * ws_r[g]
        res_v = float(res_q_row[n]) * res_sc_f[n >> 7] if (res_q_row is not None and res_sc_f is not None) else 0.0
        out[n] = mix_scale * (acc * x_sc) + res_v
    return out


def _find_lib(bundle_dir: Path, explicit: Path | None) -> Path:
    if explicit is not None:
        return explicit
    for cand in (
        bundle_dir / "build_runtime" / "libcg_runtime.so",
        bundle_dir / "build_rt" / "libcg_runtime.so",
        bundle_dir / "libcg_runtime.so",
    ):
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"Could not find libcg_runtime.so under {bundle_dir}; pass --lib.")


def _detect_bundle_modes(bundle_dir: Path) -> tuple[bool, bool, bool, bool, bool, str]:
    """Return `(attn_prefill_is_i8, attn_verify_is_i8, attn_decode_is_i8, attn_decode_is_mla, kv_is_paged, profile)`."""
    man_path = bundle_dir / "bundle_manifest.json"
    if not man_path.is_file():
        return False, False, False, False, True, "unknown"
    man_obj = json.loads(man_path.read_text(encoding="utf-8"))
    rs_map = man_obj.get("roles_spec") or {}
    ap_params = (rs_map.get("attn_prefill") or {}).get("c_abi_params") or []
    av_params = (rs_map.get("attn_verify") or {}).get("c_abi_params") or []
    ad_params = (rs_map.get("attn_decode") or {}).get("c_abi_params") or []
    qk_kv = (rs_map.get("norm_qk_rope_kv") or {}).get("kv_contract") or {}
    kv_pack = str(qk_kv.get("kv_pack") or "paged_4k").strip().lower()
    ad_has_split = any(str(p.get("name") or "") == "n_splits" for p in ad_params)
    ad_is_i8 = (
        any(str(p.get("name") or "") == "q_scales_ue8m7" or ("uint16_t" in str(p.get("c_type") or "") and str(p.get("name") or "") == "q_scales") for p in ad_params)
        if ad_has_split
        else any(str(p.get("name") or "") == "d_out_q" for p in ad_params)
    )
    ad_is_mla = any(str(p.get("name") or "") == "c_kv_i8" for p in ad_params)
    return (
        any(str(p.get("name") or "") == "d_out_q" for p in ap_params),
        any(str(p.get("name") or "") == "d_out_q" for p in av_params),
        ad_is_i8,
        ad_is_mla,
        kv_pack == "paged_4k",
        str(man_obj.get("profile") or "unknown"),
    )


def _detect_attn_i8_modes(bundle_dir: Path) -> tuple[bool, bool]:
    """Return `(attn_prefill_is_i8, attn_verify_is_i8)` from `bundle_manifest.json`."""
    pre_i8, ver_i8, _, _, _, _ = _detect_bundle_modes(bundle_dir)
    return pre_i8, ver_i8


def _read_i8_ue8m7_out(
    rt: CgRuntime, d_q: int, d_sc: int, n_rows: int, hd: int, n_grps: int
) -> list[float]:
    q_vals = struct.unpack(f"<{n_rows * hd}b", rt.d2h(d_q, n_rows * hd))
    sc_vals = struct.unpack(f"<{n_rows * n_grps}H", rt.d2h(d_sc, n_rows * n_grps * 2))
    return [
        float(q_vals[r * hd + d]) * _ue8m7_bits_to_f32(sc_vals[r * n_grps + (d >> 7)])
        for r in range(n_rows)
        for d in range(hd)
    ]


def _resolve_cache_path(bundle_dir: Path, explicit: Path | None) -> tuple[Path | None, int]:
    if explicit is not None:
        if not explicit.is_file():
            raise FileNotFoundError(f"Autotune cache not found: {explicit}")
        return explicit, 1
    auto_cand = bundle_dir / "autotune_cache.json"
    if auto_cand.is_file():
        return auto_cand, 1
    return None, 0


def run_demo(
    *,
    bundle_dir: Path,
    lib_path: Path,
    device_id: int,
    seq_len: int,
    verify_fp64: bool,
    plant_fault: bool,
    autotune_cache: Path | None = None,
    no_cuda_graph: bool = False,
) -> int:
    if seq_len < 17:
        raise ValueError("--seq-len must be >= 17 (16 prefill + 1 decode)")
    resolved_cache, cache_loaded = _resolve_cache_path(bundle_dir, autotune_cache)
    use_graph = not no_cuda_graph
    n_prefill = seq_len - 1
    n_verify = 4
    n_q = 8
    n_kv = 2
    hd = 128
    ptok = 32
    max_pages = (seq_len + n_verify + ptok - 1) // ptok
    page_bytes = 8192
    vocab_lm = 96
    k_lm = 128
    nb_lm = k_lm // 32
    vocab_smp = 256
    h_dim = n_q * hd
    qkv_dim = (n_q + 2 * n_kv) * hd
    n_grp_h = h_dim // 128
    n_grp_qkv = qkv_dim // 128
    n_pre_grps = (hd + 127) // 128
    attn_pre_is_i8, attn_ver_is_i8, attn_dec_is_i8, attn_dec_is_mla, kv_is_paged, prof_name = _detect_bundle_modes(bundle_dir)
    allocs: list[int] = []

    def _alloc(rt: CgRuntime, nb: int) -> int:
        p = rt.alloc(max(256, nb))
        allocs.append(p)
        return p

    cache_str = str(resolved_cache) if resolved_cache is not None else None
    with CgRuntime(lib_path, bundle_dir, device_id=device_id, cache_path=cache_str) as rt:
        try:
            prof = rt.profile()
            model = CgModelGeom(
                hidden_size=h_dim,
                intermediate_size=h_dim,
                vocab_size=vocab_smp,
                n_q_heads=n_q,
                n_kv_heads=n_kv,
                head_dim=hd,
                n_layers=1,
                page_tokens=ptok,
                max_pages_per_layer=max_pages,
                num_experts=0,
                top_k=0,
                kv_page_bytes=page_bytes,
                resid_elem_bytes=2,
            )
            batch = CgBatchGeom(
                max_prefill_tokens=n_prefill,
                max_decode_batch=1,
                max_verify_tokens=n_verify,
                max_seq_len=seq_len + n_verify,
                max_split_k=1,
                max_split_kv=4,
            )
            plan = rt.plan_buffers(model, batch)
            if not plan.valid or plan.alignment_bytes < 256:
                raise RuntimeError("Invalid CgBufferPlan")

            rng = 0x5EED1234CAFEBABE
            h_q_i8: list[int] = []
            h_k_i8: list[int] = []
            h_v_i8: list[int] = []
            for _ in range(n_q * n_prefill * hd):
                rng, r = _splitmix64(rng)
                h_q_i8.append((r & 31) - 16)
            for _ in range(n_kv * n_prefill * hd):
                rng, r = _splitmix64(rng)
                h_k_i8.append((r & 31) - 16)
            for _ in range(n_kv * n_prefill * hd):
                rng, r = _splitmix64(rng)
                h_v_i8.append((r & 31) - 16)

            # Non-layer specialized profiles (e.g. autonomous_ring, repack) run runtime + role-selection smoke check.
            has_layer_core = rt.has_role("ue8m7_to_row") and (rt.has_role("attn_prefill") or rt.has_role("attn_decode"))
            if not has_layer_core:
                if plant_fault:
                    print(f"DEMO_LAYER_CYCLE: FAIL profile={prof_name} plant_fault=1", file=sys.stderr)
                    return 2
                man_path = bundle_dir / "bundle_manifest.json"
                rs_names = sorted((json.loads(man_path.read_text(encoding="utf-8")).get("roles_spec") or {}).keys()) if man_path.is_file() else []
                checked = 0
                for rn in rs_names:
                    if rt.has_role(rn):
                        rt.select_variant(rn, 1, h_dim, h_dim)
                        checked += 1
                print(
                    f"DEMO_LAYER_CYCLE: PASS rung={rt.active_rung} sm={prof.sm_major}{prof.sm_minor} "
                    f"profile={prof_name} mode=profile_smoke roles_checked={checked} cache_loaded={cache_loaded}"
                )
                return 0
            h_ping_q_init: list[int] = []
            h_ping_sc_init: list[int] = []
            for _ in range(n_prefill * h_dim):
                rng, r = _splitmix64(rng)
                h_ping_q_init.append(int(r % 193) - 96)
            for _ in range(n_prefill * n_grp_h):
                rng, r = _splitmix64(rng)
                h_ping_sc_init.append(_f32_to_ue8m7_bits(0.015 + 0.004 * float(r & 15)))

            h_gam: list[float] = []
            h_norm_gam: list[float] = []
            h_row_ones: list[int] = []
            for _ in range(n_q * hd):
                rng, r = _splitmix64(rng)
                h_gam.append(0.75 + 0.03 * float(r & 15))
            for _ in range(h_dim):
                rng, r = _splitmix64(rng)
                h_norm_gam.append(0.75 + 0.03 * float(r & 15))
                h_row_ones.append(_f32_to_f16_bits(1.0))

            rng, w_qkv_bytes, ws_qkv_u16, _, _ = _make_int4_g128_matrix(rng, qkv_dim, h_dim, 0.0625, 0.015625)
            rng, w_o_bytes, ws_o_u16, w_o_s4, ws_o_f32 = _make_int4_g128_matrix(rng, h_dim, h_dim, 0.0625, 0.015625)
            rng, w_ffn_bytes, ws_ffn_u16, w_ffn_s4, ws_ffn_f32 = _make_int4_g128_matrix(rng, h_dim, h_dim, 0.0625, 0.015625)
            rng, w_dn_bytes, ws_dn_u16, w_dn_s4, ws_dn_f32 = _make_int4_g128_matrix(rng, h_dim, h_dim, 0.046875, 0.01171875)

            h_qs: list[float] = []
            h_ks: list[float] = []
            h_vs: list[float] = []
            for _ in range(n_q):
                rng, r = _splitmix64(rng)
                h_qs.append(0.02 + 0.003 * float(r & 7))
            for _ in range(n_kv * n_prefill):
                rng, r = _splitmix64(rng)
                h_ks.append(0.02 + 0.003 * float(r & 7))
            for _ in range(n_kv * n_prefill):
                rng, r = _splitmix64(rng)
                h_vs.append(0.02 + 0.008 * float(r & 7))
            h_kv_sc_u16 = [_f32_to_ue8m7_bits(0.5 + 0.125 * float((i * 3) & 7)) for i in range(n_prefill * n_kv)]
            h_q_sc_u16 = [_f32_to_ue8m7_bits(0.5 + 0.125 * float((i * 5) & 7)) for i in range(n_verify * n_q)]

            d_q = _alloc(rt, len(h_q_i8))
            d_k = _alloc(rt, len(h_k_i8))
            d_v = _alloc(rt, len(h_v_i8))
            d_q_sc_f32 = _alloc(rt, n_q * 4)
            d_k_sc_f32 = _alloc(rt, n_kv * n_prefill * 4)
            d_v_sc_f32 = _alloc(rt, n_kv * n_prefill * 4)
            d_k_sc_u16 = _alloc(rt, n_prefill * n_kv * 2)
            d_v_sc_u16 = _alloc(rt, n_prefill * n_kv * 2)
            d_q_sc_u16 = _alloc(rt, n_verify * n_q * 2)
            d_gam = _alloc(rt, len(h_gam) * 4)
            d_kmean = _alloc(rt, n_kv * hd * 4)
            d_pos = _alloc(rt, (seq_len + n_verify) * 4)
            d_slot = _alloc(rt, (seq_len + n_verify) * 4)
            d_bt = _alloc(rt, plan.block_tables_bytes)
            d_act_pg = _alloc(rt, n_kv * 4)
            d_tree = _alloc(rt, n_verify * 4)
            d_kv = _alloc(rt, plan.kv_pages_bytes_per_layer)
            d_kb1 = _alloc(rt, plan.kv_b1_bytes_per_layer)
            kv_pl_bytes = max(4096, (seq_len + n_verify) * n_kv * hd * 4)
            d_kp0 = _alloc(rt, kv_pl_bytes) if not kv_is_paged else 0
            d_kp1 = _alloc(rt, kv_pl_bytes) if not kv_is_paged else 0
            d_ksc = _alloc(rt, kv_pl_bytes) if not kv_is_paged else 0
            d_vp0 = _alloc(rt, kv_pl_bytes) if not kv_is_paged else 0
            d_vp1 = _alloc(rt, kv_pl_bytes) if not kv_is_paged else 0
            d_vsc = _alloc(rt, kv_pl_bytes) if not kv_is_paged else 0
            d_part_o = _alloc(rt, 4 * n_q * max(hd, 512) * 4)
            d_part_m = _alloc(rt, 4 * n_q * 4)
            d_part_l = _alloc(rt, 4 * n_q * 4)
            mla_dc, mla_dr = 512, 64
            d_qn = _alloc(rt, n_q * mla_dc) if attn_dec_is_mla else 0
            d_qn_sc = _alloc(rt, n_q * 4) if attn_dec_is_mla else 0
            d_qr = _alloc(rt, n_q * mla_dr) if attn_dec_is_mla else 0
            d_qr_sc = _alloc(rt, n_q * 4) if attn_dec_is_mla else 0
            d_ckv = _alloc(rt, (seq_len + n_verify) * mla_dc) if attn_dec_is_mla else 0
            d_ckv_sc = _alloc(rt, (seq_len + n_verify) * 4) if attn_dec_is_mla else 0
            d_kr = _alloc(rt, (seq_len + n_verify) * mla_dr) if attn_dec_is_mla else 0
            d_kr_sc = _alloc(rt, (seq_len + n_verify) * 4) if attn_dec_is_mla else 0
            if attn_dec_is_mla:
                rt.h2d(d_qn, struct.pack(f"<{n_q * mla_dc}b", *[((i % 15) - 7) for i in range(n_q * mla_dc)]))
                rt.h2d(d_qn_sc, struct.pack(f"<{n_q}f", *([0.05] * n_q)))
                rt.h2d(d_qr, struct.pack(f"<{n_q * mla_dr}b", *[((i % 15) - 7) for i in range(n_q * mla_dr)]))
                rt.h2d(d_qr_sc, struct.pack(f"<{n_q}f", *([0.05] * n_q)))
                rt.h2d(d_ckv, struct.pack(f"<{(seq_len + n_verify) * mla_dc}b", *[((i % 15) - 7) for i in range((seq_len + n_verify) * mla_dc)]))
                rt.h2d(d_ckv_sc, struct.pack(f"<{seq_len + n_verify}f", *([0.05] * (seq_len + n_verify))))
                rt.h2d(d_kr, struct.pack(f"<{(seq_len + n_verify) * mla_dr}b", *[((i % 15) - 7) for i in range((seq_len + n_verify) * mla_dr)]))
                rt.h2d(d_kr_sc, struct.pack(f"<{seq_len + n_verify}f", *([0.05] * (seq_len + n_verify))))
            d_ping_q = _alloc(rt, plan.scratch_ping_bytes)
            d_ping_sc = _alloc(rt, plan.act_scale_bytes)
            pong_q_bytes = max(plan.scratch_pong_bytes, qkv_dim, n_q * n_prefill * hd, n_q * n_verify * hd)
            pong_sc_bytes = max(
                plan.act_scale_bytes,
                n_grp_qkv * 2,
                n_q * n_prefill * n_pre_grps * 2,
                n_q * n_verify * n_pre_grps * 2,
            )
            d_pong_q = _alloc(rt, pong_q_bytes)
            d_pong_sc = _alloc(rt, pong_sc_bytes)
            d_act_q = _alloc(rt, plan.act_q_bytes)
            d_act_sc = _alloc(rt, max(n_prefill, n_verify) * 4)
            d_act_sum = _alloc(rt, max(n_prefill, n_verify) * 4)
            d_o_in_q = _alloc(rt, n_prefill * h_dim)
            d_o_in_sc = _alloc(rt, n_prefill * 4)
            d_dn_in_q = _alloc(rt, n_prefill * h_dim)
            d_dn_in_sc = _alloc(rt, n_prefill * 4)
            d_norm_gam = _alloc(rt, h_dim * 4)
            d_w_qkv = _alloc(rt, len(w_qkv_bytes))
            d_ws_qkv = _alloc(rt, len(ws_qkv_u16) * 2)
            d_w_o = _alloc(rt, len(w_o_bytes))
            d_ws_o = _alloc(rt, len(ws_o_u16) * 2)
            d_w_ffn = _alloc(rt, len(w_ffn_bytes))
            d_ws_ffn = _alloc(rt, len(ws_ffn_u16) * 2)
            d_w_dn = _alloc(rt, len(w_dn_bytes))
            d_ws_dn = _alloc(rt, len(ws_dn_u16) * 2)
            d_row_ones = _alloc(rt, h_dim * 2)
            d_out_f32 = _alloc(rt, max(n_q * n_prefill, n_q * n_verify) * hd * 4)

            ping_q_bytes = struct.pack(f"<{len(h_ping_q_init)}b", *h_ping_q_init)
            ping_sc_bytes = struct.pack(f"<{len(h_ping_sc_init)}H", *h_ping_sc_init)
            dec_ping_q_bytes = struct.pack(f"<{h_dim}b", *h_ping_q_init[:h_dim])
            dec_ping_sc_bytes = struct.pack(f"<{n_grp_h}H", *h_ping_sc_init[:n_grp_h])

            rt.h2d(d_q, struct.pack(f"<{len(h_q_i8)}b", *h_q_i8))
            rt.h2d(d_k, struct.pack(f"<{len(h_k_i8)}b", *h_k_i8))
            rt.h2d(d_v, struct.pack(f"<{len(h_v_i8)}b", *h_v_i8))
            rt.h2d(d_q_sc_f32, struct.pack(f"<{len(h_qs)}f", *h_qs))
            rt.h2d(d_k_sc_f32, struct.pack(f"<{len(h_ks)}f", *h_ks))
            rt.h2d(d_v_sc_f32, struct.pack(f"<{len(h_vs)}f", *h_vs))
            rt.h2d(d_k_sc_u16, struct.pack(f"<{len(h_kv_sc_u16)}H", *h_kv_sc_u16))
            rt.h2d(d_v_sc_u16, struct.pack(f"<{len(h_kv_sc_u16)}H", *h_kv_sc_u16))
            rt.h2d(d_q_sc_u16, struct.pack(f"<{len(h_q_sc_u16)}H", *h_q_sc_u16))
            rt.h2d(d_gam, struct.pack(f"<{len(h_gam)}f", *h_gam))
            rt.h2d(d_norm_gam, struct.pack(f"<{h_dim}f", *h_norm_gam))
            rt.h2d(d_ping_q, ping_q_bytes)
            rt.h2d(d_ping_sc, ping_sc_bytes)
            rt.memset_zero(d_o_in_q, n_prefill * h_dim)
            rt.memset_zero(d_o_in_sc, n_prefill * 4)
            rt.memset_zero(d_act_sum, max(n_prefill, n_verify) * 4)
            rt.memset_zero(d_dn_in_q, n_prefill * h_dim)
            rt.memset_zero(d_dn_in_sc, n_prefill * 4)
            rt.h2d(d_w_qkv, w_qkv_bytes)
            rt.h2d(d_ws_qkv, struct.pack(f"<{len(ws_qkv_u16)}H", *ws_qkv_u16))
            rt.h2d(d_w_o, w_o_bytes)
            rt.h2d(d_ws_o, struct.pack(f"<{len(ws_o_u16)}H", *ws_o_u16))
            rt.h2d(d_w_ffn, w_ffn_bytes)
            rt.h2d(d_ws_ffn, struct.pack(f"<{len(ws_ffn_u16)}H", *ws_ffn_u16))
            rt.h2d(d_w_dn, w_dn_bytes)
            rt.h2d(d_ws_dn, struct.pack(f"<{len(ws_dn_u16)}H", *ws_dn_u16))
            rt.h2d(d_row_ones, struct.pack(f"<{h_dim}H", *h_row_ones))
            rt.memset_zero(d_kmean, n_kv * hd * 4)
            rt.h2d(d_pos, struct.pack(f"<{seq_len + n_verify}i", *range(seq_len + n_verify)))
            rt.h2d(d_slot, struct.pack(f"<{seq_len + n_verify}i", *range(seq_len + n_verify)))
            h_bt = [max_pages - 1 - lp for _ in range(n_kv) for lp in range(max_pages)]
            rt.h2d(d_bt, struct.pack(f"<{len(h_bt)}i", *h_bt))
            rt.h2d(d_act_pg, struct.pack(f"<{n_kv}i", *([max_pages] * n_kv)))
            rt.h2d(d_tree, struct.pack(f"<{n_verify}I", *[(1 << (i + 1)) - 1 for i in range(n_verify)]))
            rt.memset_zero(d_kv, plan.kv_pages_bytes_per_layer)
            rt.memset_zero(d_kb1, plan.kv_b1_bytes_per_layer)
            rt.memset_zero(d_pong_q, pong_q_bytes)
            rt.memset_zero(d_pong_sc, pong_sc_bytes)
            rt.memset_zero(d_out_f32, max(n_q * n_prefill, n_q * n_verify) * hd * 4)

            lw = CgLayerWeights(
                norm_attn_gamma=d_norm_gam, norm_ffn_gamma=d_norm_gam,
                qk_gamma_k=d_gam, qk_gamma_v=d_gam, k_mean=d_kmean,
                w_qkv=CgWeightDesc(data_ptr=d_w_qkv, aux_ptr=d_ws_qkv, scales_ptr=d_row_ones),
                w_o=CgWeightDesc(data_ptr=d_w_o, aux_ptr=d_ws_o, scales_ptr=d_row_ones),
                w_ffn=CgWeightDesc(data_ptr=d_w_ffn, aux_ptr=d_ws_ffn, scales_ptr=d_row_ones),
                w_down=CgWeightDesc(data_ptr=d_w_dn, aux_ptr=d_ws_dn, scales_ptr=d_row_ones),
            )
            kv = CgKvView(
                kv_pages=(d_kv if kv_is_paged else 0),
                k_p0=d_kp0, k_p1=d_kp1, k_scales=d_ksc,
                v_p0=d_vp0, v_p1=d_vp1, v_scales=d_vsc,
                k_b1=d_kb1, block_tables=d_bt, slot_mapping=d_slot,
                active_pages=d_act_pg, pos=d_pos, max_pages=max_pages, page_tokens=ptok, rotary_dim=hd,
            )
            sc = CgLayerScratch(
                ping_q=d_ping_q, ping_scales=d_ping_sc, pong_q=d_pong_q, pong_scales=d_pong_sc,
                act_q=d_act_q, act_scale_f32=d_act_sc, act_sum_i32=d_act_sum,
                o_in_q=d_o_in_q, o_in_scale_f32=d_o_in_sc,
                down_in_q=d_dn_in_q, down_in_scale_f32=d_dn_in_sc,
                k_in=d_k, v_in=d_v, k_scales_in=d_k_sc_u16, v_scales_in=d_v_sc_u16,
                q_q=d_q, q_scales_ue8m7=d_q_sc_u16,
                q_scales_f32=d_q_sc_f32, k_scales_f32=d_k_sc_f32, v_scales_f32=d_v_sc_f32,
                q_nope_i8=d_qn, q_nope_sc=d_qn_sc, q_rope_i8=d_qr, q_rope_sc=d_qr_sc,
                tree_mask=d_tree, part_o=d_part_o, part_m=d_part_m, part_l=d_part_l,
                d_out_f32=d_out_f32,
            )
            inv_s = 1.0 / math.sqrt(float(hd))
            neg_theta = -2.0 * math.log2(10000.0) / float(hd)

            # 1. Prefill (M = n_prefill): populates kv cache + writes attn_prefill output & chained hidden ping output.
            st_pre = CgStepDesc(
                n_tokens=n_prefill, seq_len=n_prefill, prefix_len=0,
                hidden_size=h_dim, intermediate_size=h_dim,
                n_q_heads=n_q, n_kv_heads=n_kv, head_dim=hd, batch_size=1,
                split_kv=1, split_k=1, eps=1e-6, inv_sqrt_d=inv_s,
                neg_two_log2_theta_over_d=neg_theta, chain_ue8m7_bridge=(1 if attn_pre_is_i8 else 0),
            )
            lw_pre = CgLayerWeights(
                norm_attn_gamma=d_norm_gam, norm_ffn_gamma=d_norm_gam,
                qk_gamma_k=d_gam, qk_gamma_v=d_gam, k_mean=d_kmean,
                w_o=(CgWeightDesc(data_ptr=d_w_o, aux_ptr=d_ws_o, scales_ptr=d_row_ones) if attn_pre_is_i8 else CgWeightDesc()),
                w_ffn=CgWeightDesc(data_ptr=d_w_ffn, aux_ptr=d_ws_ffn, scales_ptr=d_row_ones),
                w_down=CgWeightDesc(data_ptr=d_w_dn, aux_ptr=d_ws_dn, scales_ptr=d_row_ones),
            )
            has_prefill = rt.has_role("attn_prefill")
            if has_prefill and attn_pre_is_i8:
                lw_pre_attn = CgLayerWeights(
                    norm_attn_gamma=d_norm_gam, norm_ffn_gamma=0,
                    qk_gamma_k=d_gam, qk_gamma_v=d_gam, k_mean=d_kmean,
                )
                rt.exec_prefill(lw_pre_attn, kv, sc, st_pre)
                rt.sync()
                pre_aq_raw = list(struct.unpack(f"<{n_prefill * h_dim}b", rt.d2h(d_pong_q, n_prefill * h_dim)))
                pre_asc_raw = list(struct.unpack(f"<{n_prefill * n_grp_h}H", rt.d2h(d_pong_sc, n_prefill * n_grp_h * 2)))
                h_pre = _read_i8_ue8m7_out(rt, d_pong_q, d_pong_sc, n_q * n_prefill, hd, n_pre_grps)
                rt.memset_zero(d_o_in_q, n_prefill * h_dim)
                rt.memset_zero(d_o_in_sc, n_prefill * 4)
                rt.memset_zero(d_dn_in_q, n_prefill * h_dim)
                rt.memset_zero(d_dn_in_sc, n_prefill * 4)
                rt.exec_prefill(lw_pre, kv, sc, st_pre)
                rt.sync()
                if not any(rt.d2h(d_o_in_q, n_prefill * h_dim)) or not any(rt.d2h(d_dn_in_q, n_prefill * h_dim)):
                    raise RuntimeError("prefill ue8m7_to_row bridge left o_in_q or down_in_q zero")
            elif has_prefill:
                rt.exec_prefill(lw_pre, kv, sc, st_pre)
                rt.sync()
                pre_raw = rt.d2h(d_out_f32, n_q * n_prefill * hd * 4)
                h_pre = list(struct.unpack(f"<{n_q * n_prefill * hd}f", pre_raw))
                if not all(math.isfinite(x) for x in h_pre):
                    raise RuntimeError("prefill FP32 output non-finite")
                pre_aq_raw = [0] * (n_prefill * h_dim)
                pre_asc_raw = [0] * (n_prefill * n_grp_h)
            else:
                h_pre = [0.0] * (n_q * n_prefill * hd)
                pre_aq_raw = [0] * (n_prefill * h_dim)
                pre_asc_raw = [0] * (n_prefill * n_grp_h)
            pre_hout_q = list(struct.unpack(f"<{n_prefill * h_dim}b", rt.d2h(d_ping_q, n_prefill * h_dim)))
            pre_hout_sc = list(struct.unpack(f"<{n_prefill * n_grp_h}H", rt.d2h(d_ping_sc, n_prefill * n_grp_h * 2)))

            proj_m1_sym = rt.select_variant("proj", 1, h_dim, h_dim) if rt.has_role("proj") else "n/a"
            proj_m64_sym = rt.select_variant("proj", 64, h_dim, h_dim) if rt.has_role("proj") else "n/a"
            proj_dec_sym = rt.select_variant("proj_decode", 1, h_dim, h_dim) if rt.has_role("proj_decode") else "n/a"

            # 2. Eager Decode (M = 1, seq = seq_len) with zeroed o_in / down_in intermediates
            kv_dec = CgKvView(
                kv_pages=(d_kv if kv_is_paged else 0),
                k_p0=d_kp0, k_p1=d_kp1, k_scales=d_ksc,
                v_p0=d_vp0, v_p1=d_vp1, v_scales=d_vsc,
                c_kv_i8=d_ckv, c_kv_sc=d_ckv_sc, k_rope_i8=d_kr, k_rope_sc=d_kr_sc,
                k_b1=d_kb1, block_tables=d_bt,
                slot_mapping=d_slot + n_prefill * 4, active_pages=d_act_pg,
                pos=d_pos + n_prefill * 4, max_pages=max_pages, page_tokens=ptok, rotary_dim=hd,
            )
            st_dec = CgStepDesc(
                n_tokens=1, seq_len=seq_len, prefix_len=n_prefill,
                hidden_size=h_dim, intermediate_size=h_dim,
                n_q_heads=n_q, n_kv_heads=n_kv, head_dim=hd, batch_size=1,
                split_kv=1, split_k=1, eps=1e-6, inv_sqrt_d=inv_s, mix_scale=1.0,
                neg_two_log2_theta_over_d=neg_theta, chain_ue8m7_bridge=(1 if attn_dec_is_i8 else 0),
            )
            lw_dec = lw if attn_dec_is_i8 else CgLayerWeights(
                norm_attn_gamma=d_norm_gam, norm_ffn_gamma=d_norm_gam,
                qk_gamma_k=d_gam, qk_gamma_v=d_gam, k_mean=d_kmean,
                w_qkv=CgWeightDesc(data_ptr=d_w_qkv, aux_ptr=d_ws_qkv, scales_ptr=d_row_ones),
                w_ffn=CgWeightDesc(data_ptr=d_w_ffn, aux_ptr=d_ws_ffn, scales_ptr=d_row_ones),
                w_down=CgWeightDesc(data_ptr=d_w_dn, aux_ptr=d_ws_dn, scales_ptr=d_row_ones),
            )
            has_decode = rt.has_role("attn_decode")
            dec_aq_raw = [0] * h_dim
            dec_asc_raw = [0] * n_grp_h
            dec_sc_eager = [0] * n_grp_h
            dec_hout_q = [0] * h_dim
            if has_decode:
                lw_dec_attn = CgLayerWeights(
                    norm_attn_gamma=d_norm_gam, qk_gamma_k=d_gam, qk_gamma_v=d_gam, k_mean=d_kmean,
                    w_qkv=CgWeightDesc(data_ptr=d_w_qkv, aux_ptr=d_ws_qkv, scales_ptr=d_row_ones),
                )
                rt.h2d(d_ping_q, dec_ping_q_bytes)
                rt.h2d(d_ping_sc, dec_ping_sc_bytes)
                rt.exec_decode(lw_dec_attn, kv_dec, sc, st_dec)
                rt.sync()
                dec_aq_raw = list(struct.unpack(f"<{h_dim}b", rt.d2h(d_pong_q, h_dim)))
                dec_asc_raw = list(struct.unpack(f"<{n_grp_h}H", rt.d2h(d_pong_sc, n_grp_h * 2)))

                rt.h2d(d_ping_q, dec_ping_q_bytes)
                rt.h2d(d_ping_sc, dec_ping_sc_bytes)
                rt.memset_zero(d_o_in_q, h_dim)
                rt.memset_zero(d_o_in_sc, 4)
                rt.memset_zero(d_dn_in_q, h_dim)
                rt.memset_zero(d_dn_in_sc, 4)
                rt.exec_decode(lw_dec, kv_dec, sc, st_dec)
                rt.sync()
                if attn_dec_is_i8 and (not any(rt.d2h(d_o_in_q, h_dim)) or not any(rt.d2h(d_dn_in_q, h_dim))):
                    raise RuntimeError("decode ue8m7_to_row bridge left o_in_q or down_in_q zero")
                dec_q_eager = rt.d2h(d_ping_q, h_dim)
                dec_sc_eager_raw = rt.d2h(d_ping_sc, n_grp_h * 2)
                dec_sc_eager = list(struct.unpack(f"<{n_grp_h}H", dec_sc_eager_raw))
                if not any(dec_q_eager) or not any(dec_sc_eager):
                    raise RuntimeError("decode output was all zeros")
                if rt.has_role("norm_qk_rope_q"):
                    q_after_dec = rt.d2h(d_q, n_q * hd)
                    q_sc_after_dec = struct.unpack(f"<{n_q}H", rt.d2h(d_q_sc_u16, n_q * 2))
                    if not any(q_after_dec) or not any(q_sc_after_dec) or not all(
                        math.isfinite(_ue8m7_bits_to_f32(b)) for b in q_sc_after_dec
                    ):
                        raise RuntimeError("norm_qk_rope_q output during M=1 decode was zero or non-finite")

                # 2b. CUDA Graph decode capture + 2x replay (bit-identical vs eager decode)
                if use_graph:
                    stream = rt.stream_create()
                    gexec = 0
                    try:
                        rt.h2d(d_ping_q, dec_ping_q_bytes)
                        rt.h2d(d_ping_sc, dec_ping_sc_bytes)
                        rt.memset_zero(d_o_in_q, h_dim)
                        rt.memset_zero(d_o_in_sc, 4)
                        rt.memset_zero(d_dn_in_q, h_dim)
                        rt.memset_zero(d_dn_in_sc, 4)
                        rt.sync()
                        gexec = rt.exec_decode_capture_graph(lw_dec, kv_dec, sc, st_dec, stream)
                        rt.sync(stream)
                        for replay_idx in range(2):
                            rt.h2d(d_ping_q, dec_ping_q_bytes)
                            rt.h2d(d_ping_sc, dec_ping_sc_bytes)
                            rt.memset_zero(d_o_in_q, h_dim)
                            rt.memset_zero(d_o_in_sc, 4)
                            rt.memset_zero(d_dn_in_q, h_dim)
                            rt.memset_zero(d_dn_in_sc, 4)
                            rt.sync()
                            rt.graph_launch(gexec, stream)
                            rt.sync(stream)
                            dec_q_g = rt.d2h(d_ping_q, h_dim)
                            dec_sc_g_raw = rt.d2h(d_ping_sc, n_grp_h * 2)
                            if dec_q_g != dec_q_eager or dec_sc_g_raw != dec_sc_eager_raw:
                                print(
                                    f"DEMO_LAYER_CYCLE: FAIL graph_mismatch replay={replay_idx}",
                                    file=sys.stderr,
                                )
                                return 2
                    finally:
                        if gexec:
                            rt.graph_destroy(gexec)
                        if stream:
                            rt.stream_destroy(stream)

                dec_hout_q = list(struct.unpack(f"<{h_dim}b", dec_q_eager))

            # 3. Speculative verify (K = 4): optional per profile (requires KV writer role).
            if rt.has_role("attn_verify") and rt.has_role("norm_qk_rope_kv"):
                if attn_ver_is_i8:
                    rt.memset_zero(d_pong_q, pong_q_bytes)
                    rt.memset_zero(d_pong_sc, pong_sc_bytes)
                else:
                    rt.memset_zero(d_out_f32, n_q * n_verify * hd * 4)
                kv_ver = CgKvView(
                    kv_pages=(d_kv if kv_is_paged else 0),
                    k_p0=d_kp0, k_p1=d_kp1, k_scales=d_ksc,
                    v_p0=d_vp0, v_p1=d_vp1, v_scales=d_vsc,
                    k_b1=d_kb1, block_tables=d_bt,
                    slot_mapping=d_slot + seq_len * 4, active_pages=d_act_pg,
                    pos=d_pos + seq_len * 4, max_pages=max_pages, page_tokens=ptok, rotary_dim=hd,
                )
                st_ver = CgStepDesc(
                    n_tokens=n_verify, seq_len=seq_len, prefix_len=n_prefill,
                    hidden_size=h_dim, intermediate_size=h_dim,
                    n_q_heads=n_q, n_kv_heads=n_kv, head_dim=hd, batch_size=1,
                    split_kv=1, split_k=1, eps=1e-6, inv_sqrt_d=inv_s,
                    neg_two_log2_theta_over_d=neg_theta,
                )
                rt.exec_verify(lw, kv_ver, sc, st_ver)
                rt.sync()
                if attn_ver_is_i8:
                    ver_out = _read_i8_ue8m7_out(rt, d_pong_q, d_pong_sc, n_q * n_verify, hd, n_pre_grps)
                else:
                    ver_out = struct.unpack(f"<{n_q * n_verify * hd}f", rt.d2h(d_out_f32, n_q * n_verify * hd * 4))
                if not all(math.isfinite(x) for x in ver_out) or not any(abs(x) > 0.0 for x in ver_out):
                    raise RuntimeError("verify output invalid or zero")

            # 4. lm_head_screen (q8_cert) — optional per profile
            has_lm_head = rt.has_role("lm_head_screen")
            lm_best_idx = -1
            lm_best_val = 0.0
            h_w_lm: list[int] = []
            h_x_lm: list[int] = []
            h_ws_lm: list[int] = []
            h_xs_lm = [0.03] * nb_lm
            if has_lm_head:
                h_bnd: list[float] = []
                for _ in range(k_lm):
                    rng, r = _splitmix64(rng)
                    h_x_lm.append((r % 19) - 9)
                x_norm = math.sqrt(sum((h_x_lm[b * 32 + i] * h_xs_lm[b]) ** 2 for b in range(nb_lm) for i in range(32)))
                for v in range(vocab_lm):
                    wn = 0.0
                    for b in range(nb_lm):
                        d_bits = _f32_to_f16_bits(0.02 + 0.004 * ((v + b) & 7))
                        h_ws_lm.append(d_bits)
                        sc_b = _f16_bits_to_f32(d_bits)
                        for _ in range(32):
                            rng, r = _splitmix64(rng)
                            qv = (r % 19) - 9
                            h_w_lm.append(qv)
                            wn += (qv * sc_b) ** 2
                    h_bnd.append(math.sqrt(wn) * 1.01)

                lm_sym = rt.select_variant("lm_head_screen", 1, vocab_lm, k_lm)
                lm_th = rt.symbol_threads(lm_sym)
                rpc = max(1, lm_th // 32)
                g_lm = (vocab_lm + rpc - 1) // rpc
                d_w_lm = _alloc(rt, len(h_w_lm))
                d_ws_lm = _alloc(rt, len(h_ws_lm) * 2)
                d_bnd = _alloc(rt, vocab_lm * 4)
                d_x_lm = _alloc(rt, len(h_x_lm))
                d_xs_lm = _alloc(rt, len(h_xs_lm) * 4)
                d_seed = _alloc(rt, 4)
                d_ov = _alloc(rt, g_lm * 4)
                d_oi = _alloc(rt, g_lm * 4)
                rt.h2d(d_w_lm, struct.pack(f"<{len(h_w_lm)}b", *h_w_lm))
                rt.h2d(d_ws_lm, struct.pack(f"<{len(h_ws_lm)}H", *h_ws_lm))
                rt.h2d(d_bnd, struct.pack(f"<{vocab_lm}f", *h_bnd))
                rt.h2d(d_x_lm, struct.pack(f"<{len(h_x_lm)}b", *h_x_lm))
                rt.h2d(d_xs_lm, struct.pack(f"<{len(h_xs_lm)}f", *h_xs_lm))
                rt.h2d(d_seed, struct.pack("<f", -1e20))
                rt.launch_role(
                    "lm_head_screen", lm_sym, g_lm, 1, 1,
                    [
                        ctypes.c_uint64(d_w_lm), ctypes.c_uint64(d_ws_lm), ctypes.c_uint64(d_bnd),
                        ctypes.c_uint64(d_x_lm), ctypes.c_uint64(d_xs_lm), ctypes.c_uint64(d_seed),
                        ctypes.c_uint64(d_ov), ctypes.c_uint64(d_oi),
                        ctypes.c_int32(vocab_lm), ctypes.c_int32(k_lm), ctypes.c_float(x_norm),
                    ],
                )
                rt.sync()
                h_ov = struct.unpack(f"<{g_lm}f", rt.d2h(d_ov, g_lm * 4))
                h_oi = struct.unpack(f"<{g_lm}i", rt.d2h(d_oi, g_lm * 4))
                best_g = max(range(g_lm), key=lambda i: h_ov[i])
                lm_best_idx = h_oi[best_g]
                lm_best_val = h_ov[best_g]

            # 5. gpu_sample (greedy argmax check with deterministic reference token) — optional per profile
            target_tok = 173
            has_gpu_sample = rt.has_role("gpu_sample")
            sampled_tok = target_tok
            if has_gpu_sample:
                h_logits = [-1.0 + 0.001 * (i % 97) for i in range(vocab_smp)]
                h_logits[target_tok] = 7.5
                d_logits = _alloc(rt, vocab_smp * 4)
                d_tok_out = _alloc(rt, 4)
                rt.h2d(d_logits, struct.pack(f"<{vocab_smp}f", *h_logits))
                smp_sym = rt.select_variant("gpu_sample", 1, vocab_smp, 1)
                rt.launch_role(
                    "gpu_sample", smp_sym, 1, 1, 1,
                    [
                        ctypes.c_uint64(d_logits), ctypes.c_uint64(0), ctypes.c_uint64(0),
                        ctypes.c_uint64(0), ctypes.c_uint64(0), ctypes.c_uint64(d_tok_out),
                        ctypes.c_int32(1), ctypes.c_int32(vocab_smp), ctypes.c_int32(0),
                        ctypes.c_float(0.0), ctypes.c_float(1.0), ctypes.c_float(0.0), ctypes.c_float(0.0),
                        ctypes.c_int32(1), ctypes.c_float(1.0), ctypes.c_float(0.0), ctypes.c_float(0.0),
                        ctypes.c_int32(0), ctypes.c_uint64(42), ctypes.c_uint64(0),
                    ],
                )
                rt.sync()
                sampled_tok = struct.unpack("<i", rt.d2h(d_tok_out, 4))[0]

            if plant_fault:
                sampled_tok = (sampled_tok + 1) % vocab_smp

            max_pre_err = 0.0
            max_hout_err = 0.0
            dec_cos = 0.0
            hout_failed = False
            max_hout_tol = 0.0
            lm_ref_idx = -1
            lm_ref_val = -1e30
            if verify_fp64:
                gqa = n_q // n_kv
                for h in range(n_q):
                    kvh = h // gqa
                    for t in range(n_prefill):
                        ve = t + 1
                        scores: list[float] = []
                        mx = -1e30
                        for s in range(ve):
                            q_off = (h * n_prefill + t) * hd
                            k_off = (kvh * n_prefill + s) * hd
                            dot = sum(h_q_i8[q_off + d] * h_k_i8[k_off + d] for d in range(hd))
                            val = dot * h_qs[h] * h_ks[kvh * n_prefill + s] * inv_s
                            scores.append(val)
                            mx = max(mx, val)
                        exps = [math.exp(sc_v - mx) for sc_v in scores]
                        ls = sum(exps)
                        for d in range(hd):
                            acc = sum(exps[s] * h_vs[kvh * n_prefill + s] * h_v_i8[(kvh * n_prefill + s) * hd + d] for s in range(ve))
                            ref = acc / ls
                            err = abs(h_pre[(h * n_prefill + t) * hd + d] - ref)
                            max_pre_err = max(max_pre_err, err)

                # Chained CPU FP64 reference: attn_out -> row_quant -> W_o + res -> norm -> W_ffn -> row_quant -> W_down + res
                def _chain_row_fp64(aq_row: list[int], asc_row: list[int], m_idx: int) -> list[float]:
                    p_off_r = m_idx * h_dim
                    g_off_r = m_idx * n_grp_h
                    attn_f = [float(aq_row[d]) * _ue8m7_bits_to_f32(asc_row[d >> 7]) for d in range(h_dim)]
                    o_q_r, o_sc_r = _quant_row_i8(attn_f)
                    mid_f = _gemv_int4_g128_res_ref_fp64(
                        w_o_s4, ws_o_f32, o_q_r, o_sc_r,
                        h_ping_q_init[p_off_r : p_off_r + h_dim], h_ping_sc_init[g_off_r : g_off_r + n_grp_h],
                        1.0,
                    )
                    mid_q, mid_sc = _quant_i8_ue8m7_row(mid_f, n_grp_h)
                    nq_q, nq_sc = _rmsnorm_quant_i8_ref_fp64(mid_q, mid_sc, h_norm_gam, 1e-6)
                    ffn_f = _gemv_int4_g128_res_ref_fp64(w_ffn_s4, ws_ffn_f32, nq_q, nq_sc, None, None, 1.0)
                    ffn_q, ffn_sc = _quant_i8_ue8m7_row(ffn_f, n_grp_h)
                    ffn_deq = [float(ffn_q[d]) * _ue8m7_bits_to_f32(ffn_sc[d >> 7]) for d in range(h_dim)]
                    dn_q_r, dn_sc_r = _quant_row_i8(ffn_deq)
                    return _gemv_int4_g128_res_ref_fp64(w_dn_s4, ws_dn_f32, dn_q_r, dn_sc_r, mid_q, mid_sc, 1.0)

                check_rows = sorted({0, n_prefill // 2, n_prefill - 1})
                for m in check_rows:
                    p_off = m * h_dim
                    g_off = m * n_grp_h
                    out_f = _chain_row_fp64(
                        pre_aq_raw[p_off : p_off + h_dim], pre_asc_raw[g_off : g_off + n_grp_h], m
                    )
                    gpu_row = [float(pre_hout_q[p_off + n]) * _ue8m7_bits_to_f32(pre_hout_sc[g_off + (n >> 7)]) for n in range(h_dim)]
                    row_cos = _cosine_sim(gpu_row, out_f)
                    if row_cos < 0.99:
                        hout_failed = True
                    _, ref_sc = _quant_i8_ue8m7_row(out_f, n_grp_h)
                    for n in range(h_dim):
                        err = abs(gpu_row[n] - out_f[n])
                        max_hout_err = max(max_hout_err, err)
                        max_hout_tol = max(max_hout_tol, max(0.05, 2.5 * _ue8m7_bits_to_f32(ref_sc[n >> 7])))

                dec_out_f = _chain_row_fp64(dec_aq_raw, dec_asc_raw, 0)
                dec_gpu_row = [float(dec_hout_q[n]) * _ue8m7_bits_to_f32(dec_sc_eager[n >> 7]) for n in range(h_dim)]
                dec_cos = _cosine_sim(dec_gpu_row, dec_out_f)
                for n in range(h_dim):
                    max_hout_err = max(max_hout_err, abs(dec_gpu_row[n] - dec_out_f[n]))

                if has_lm_head:
                    for v in range(vocab_lm):
                        sc_v = 0.0
                        for b in range(nb_lm):
                            dot = sum(h_w_lm[v * k_lm + b * 32 + i] * h_x_lm[b * 32 + i] for i in range(32))
                            sc_v += dot * _f16_bits_to_f32(h_ws_lm[v * nb_lm + b]) * h_xs_lm[b]
                        if sc_v > lm_ref_val:
                            lm_ref_val = sc_v
                            lm_ref_idx = v
                    lm_err = abs(lm_best_val - lm_ref_val)
                else:
                    lm_ref_idx = lm_best_idx
                    lm_err = 0.0
                ok = (
                    (max_pre_err <= 0.05)
                    and (not hout_failed)
                    and ((not has_decode) or (not attn_dec_is_i8) or (dec_cos >= 0.99))
                    and (lm_best_idx == lm_ref_idx)
                    and (lm_err <= 1e-4)
                    and (sampled_tok == target_tok)
                )
                if not ok:
                    print(
                        f"DEMO_LAYER_CYCLE: FAIL pre_err={max_pre_err:.6g} hout_err={max_hout_err:.6g}/{max_hout_tol:.6g} "
                        f"dec_cos={dec_cos:.6f} lm={lm_best_idx}/{lm_ref_idx} lm_err={lm_err:.6g} "
                        f"sample={sampled_tok}/{target_tok} plant_fault={int(plant_fault)}",
                        file=sys.stderr,
                    )
                    return 2
            elif sampled_tok != target_tok:
                print(f"DEMO_LAYER_CYCLE: FAIL sample={sampled_tok}/{target_tok}", file=sys.stderr)
                return 2

            print(
                f"DEMO_LAYER_CYCLE: PASS rung={rt.active_rung} sm={prof.sm_major}{prof.sm_minor} "
                f"pre_err={max_pre_err:.4g} hout_err={max_hout_err:.4g} dec_cos={dec_cos:.6f} "
                f"proj_m1={proj_m1_sym} proj_m64={proj_m64_sym} proj_dec={proj_dec_sym} "
                f"lm_idx={lm_best_idx} sample={sampled_tok} verify_fp64={int(verify_fp64)} "
                f"graph_replay={int(use_graph)} cache_loaded={cache_loaded}"
            )
            return 0
        finally:
            for p in reversed(allocs):
                rt.free(p)


def main() -> int:
    ap = argparse.ArgumentParser(description="Standalone stdlib ctypes full-layer inference cycle demo.")
    ap.add_argument("--bundle-dir", type=Path, required=True)
    ap.add_argument("--lib", type=Path, default=None, help="Path to libcg_runtime.so")
    ap.add_argument("--autotune-cache", type=Path, default=None, help="Path to autotune_cache.json (auto-detected under bundle dir if omitted)")
    ap.add_argument("--no-cuda-graph", action="store_true", help="Disable CUDA Graph decode capture/replay")
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--seq-len", type=int, default=17)
    ap.add_argument("--verify-fp64", action="store_true")
    ap.add_argument("--plant-fault", action="store_true")
    args = ap.parse_args()
    lib_p = _find_lib(args.bundle_dir, args.lib)
    return run_demo(
        bundle_dir=args.bundle_dir,
        lib_path=lib_p,
        device_id=args.device,
        seq_len=args.seq_len,
        verify_fp64=args.verify_fp64,
        plant_fault=args.plant_fault,
        autotune_cache=args.autotune_cache,
        no_cuda_graph=args.no_cuda_graph,
    )


if __name__ == "__main__":
    raise SystemExit(main())
