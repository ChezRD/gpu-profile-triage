"""Self-contained CUDA renderer, GSQ fail-closed guard, and exact CPU FP64 references for `skel_encode_lattice_scalar.cuh`."""
from __future__ import annotations

import math
import struct
from typing import Any

from .codegen_core import resolve_template_dir

TEMPLATE_PATH = resolve_template_dir("kernels", "cuda") / "skel_encode_lattice_scalar.cuh"
ARCH_PRIM_PATH = resolve_template_dir("kernels", "cuda") / "arch_primitives.cuh"

E2M1_LEVELS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)

GSQ_DEFAULTS = {
    "std": 0.01,
    "strength": 6.0,
    "tau_start": 2.0,
    "tau_end": 0.05,
    "kappa_start": 100.0,
    "kappa_end": 500.0,
}

# Canonical @prim tags reused from arch_primitives.cuh (0 duplicated helpers across templates/).
_PRIM_DEPS: dict[str, tuple[str, ...]] = {
    "fp8_e4m3_b128": ("quant_pack_e4m3_legacy",),
    "mxfp8": ("e8m0_to_f32", "f32_to_e8m0_ceil", "quant_pack_e4m3_legacy"),
    "mxint8": ("e8m0_to_f32", "f32_to_e8m0_ceil"),
    "int8_g128_ue8m7": ("ue8m7_to_f32", "f32_to_ue8m7"),
    "plain8_g32": ("ue8m7_to_f32", "f32_to_ue8m7"),
    "q8_0": ("f16_bits_to_f32", "f32_to_f16_bits"),
    "int6_g128_peel": ("ue8m7_to_f32", "f32_to_ue8m7"),
    "int7_g128_peel": ("ue8m7_to_f32", "f32_to_ue8m7"),
    "w8_w4_ksplit": ("ue8m7_to_f32", "f32_to_ue8m7"),
    "mxfp6_e2m3": ("e8m0_to_f32", "f32_to_e8m0_ceil"),
    "q6_k": ("f16_bits_to_f32", "f32_to_f16_bits"),
    "nvfp4": ("f32_to_ue4m3_ceil", "quant_pack_e2m1_legacy"),
    "mxfp4": ("e8m0_to_f32", "f32_to_e8m0_ceil", "quant_pack_e2m1_legacy"),
    "int4_g128": (),
    "q4_k": ("f16_bits_to_f32", "f32_to_f16_bits"),
    "shq": ("f32_to_ue4m3_ceil", "quant_pack_e2m1_legacy"),
    "gsq": (),
    "trit5": ("f16_bits_to_f32", "f32_to_f16_bits"),
    "w158a4": ("ue8m7_to_f32", "f32_to_ue8m7"),
}

_ALL_PRIMS: tuple[str, ...] = (
    "f16_bits_to_f32",
    "e8m0_to_f32",
    "ue8m7_to_f32",
    "f32_to_ue8m7",
    "f32_to_f16_bits",
    "f32_to_e8m0_ceil",
    "quant_pack_e4m3_legacy",
    "quant_pack_e2m1_legacy",
    "f32_to_ue4m3_ceil",
)

# Exact section dependency map so per-mode `.cu` stays lean with 0 dead helpers.
_MODE_SPECS: dict[str, tuple[tuple[str, ...], str]] = {
    "fp8_e4m3_b128": (
        ("enc_h_hwmax", "enc_h_wmax", "enc_h_rbase", "enc_h_rowctx", "enc_8b_g128_common", "enc_8b_fp8_b128"),
        "template __global__ void gpu_triage_cg::k_quant_encode_fp8_e4m3_b128<{t}>(const float*, uint32_t*, float*, int, int, int);",
    ),
    "mxfp8": (
        ("enc_h_hwmax", "enc_h_wmax", "enc_h_rbase", "enc_h_rowctx", "enc_h_shfl4", "enc_8b_g32_common", "enc_8b_mxfp8"),
        "template __global__ void gpu_triage_cg::k_quant_encode_mxfp8<{t}>(const float*, uint32_t*, uint8_t*, int, int, int);",
    ),
    "mxint8": (
        ("enc_h_hwmax", "enc_h_wmax", "enc_h_rclamp", "enc_h_rbase", "enc_h_rowctx", "enc_8b_mxint8"),
        "template __global__ void gpu_triage_cg::k_quant_encode_mxint8<{t}>(const float*, uint8_t*, int, int, int);",
    ),
    "int8_g128_ue8m7": (
        ("enc_h_hwmax", "enc_h_wmax", "enc_h_rclamp", "enc_h_i8pack", "enc_h_rbase", "enc_h_rowctx", "enc_8b_g128_common", "enc_8b_int8_g128_ue8m7"),
        "template __global__ void gpu_triage_cg::k_quant_encode_int8_g128_ue8m7<{t}>(const float*, uint32_t*, uint16_t*, int, int, int);",
    ),
    "plain8_g32": (
        ("enc_h_hwmax", "enc_h_wmax", "enc_h_rclamp", "enc_h_rbase", "enc_h_rowctx", "enc_h_shfl4", "enc_8b_g32_common", "enc_8b_plain8_g32"),
        "template __global__ void gpu_triage_cg::k_quant_encode_plain8_g32<{t}>(const float*, uint32_t*, uint16_t*, int, int, int);",
    ),
    "q8_0": (
        ("enc_h_hwmax", "enc_h_wmax", "enc_h_rclamp", "enc_h_rbase", "enc_h_rowctx", "enc_8b_q8_0"),
        "template __global__ void gpu_triage_cg::k_quant_encode_q8_0<{t}>(const float*, uint8_t*, int, int, int);",
    ),
    "int6_g128_peel": (
        ("enc_h_hwmax", "enc_h_wmax", "enc_h_rclamp", "enc_h_rbase", "enc_h_rowctx", "enc_h_shfl4", "enc_h_shfl2", "enc_peel_common", "enc_peel_int6_g128"),
        "template __global__ void gpu_triage_cg::k_quant_encode_int6_g128_peel<{t}>(const float*, uint32_t*, uint32_t*, uint16_t*, int, int, int);",
    ),
    "int7_g128_peel": (
        ("enc_h_hwmax", "enc_h_wmax", "enc_h_rclamp", "enc_h_rbase", "enc_h_rowctx", "enc_h_shfl4", "enc_h_shfl2", "enc_peel_common", "enc_peel_int7_g128"),
        "template __global__ void gpu_triage_cg::k_quant_encode_int7_g128_peel<{t}>(const float*, uint32_t*, uint32_t*, uint32_t*, uint16_t*, int, int, int);",
    ),
    "w8_w4_ksplit": (
        ("enc_h_hwmax", "enc_h_wmax", "enc_h_rclamp", "enc_h_i8pack", "enc_h_rbase", "enc_h_rowctx", "enc_h_shfl2", "enc_peel_w8_w4_ksplit"),
        "template __global__ void gpu_triage_cg::k_quant_encode_w8_w4_ksplit<{t}>(const float*, const int32_t*, uint32_t*, uint16_t*, uint32_t*, uint16_t*, int, int, int, int);",
    ),
    "mxfp6_e2m3": (
        ("enc_h_hwmax", "enc_h_wmax", "enc_h_rbase", "enc_fmt_e2m3", "enc_6b_mxfp6_e2m3"),
        "template __global__ void gpu_triage_cg::k_quant_encode_mxfp6_e2m3<{t}>(const float*, uint8_t*, int, int, int);",
    ),
    "q6_k": (
        ("enc_h_hwmax", "enc_h_wmax", "enc_h_rclamp", "enc_h_rbase", "enc_h_rowctx", "enc_6b_q6_k"),
        "template __global__ void gpu_triage_cg::k_quant_encode_q6_k<{t}>(const float*, uint8_t*, int, int, int);",
    ),
    "nvfp4": (
        ("enc_h_hwmax", "enc_h_hwsum", "enc_h_rbase", "enc_h_rowctx", "enc_h_shfl4", "enc_fmt_ue4m3_mag", "enc_h_nvfp4", "enc_4b_nvfp4"),
        "template __global__ void gpu_triage_cg::k_quant_encode_nvfp4<{t}>(const float*, uint32_t*, float, int, uint32_t*, int, int, int);",
    ),
    "mxfp4": (
        ("enc_h_hwmax", "enc_h_wmax", "enc_h_rbase", "enc_h_rowctx", "enc_4b_mxfp4"),
        "template __global__ void gpu_triage_cg::k_quant_encode_mxfp4<{t}>(const float*, uint32_t*, uint8_t*, int, int, int);",
    ),
    "int4_g128": (
        ("enc_h_hwmax", "enc_h_wmax", "enc_h_rclamp", "enc_h_rbase", "enc_h_shfl4", "enc_4b_int4_g128"),
        "template __global__ void gpu_triage_cg::k_quant_encode_int4_g128<{t}>(const float*, uint32_t*, float*, float*, int, int, int, int, int);",
    ),
    "q4_k": (
        ("enc_h_hwmax", "enc_h_wmax", "enc_h_rclamp", "enc_h_rbase", "enc_h_rowctx", "enc_h_shfl4", "enc_4b_q4_k"),
        "template __global__ void gpu_triage_cg::k_quant_encode_q4_k<{t}>(const float*, uint32_t*, int, int, int);",
    ),
    "shq": (
        ("enc_h_hwmax", "enc_h_hwsum", "enc_h_rbase", "enc_h_rowctx", "enc_h_shfl4", "enc_fmt_ue4m3_mag", "enc_h_nvfp4", "enc_shq"),
        "template __global__ void gpu_triage_cg::k_quant_encode_shq<{t}>(const float*, uint32_t*, float*, float, int, int, int, int, int);",
    ),
    "gsq": (
        ("enc_h_hwsum", "enc_h_wsum", "enc_h_rbase", "enc_gsq"),
        "template __global__ void gpu_triage_cg::k_quant_encode_gsq<{t}>(const float*, const int8_t*, float*, const float*, int8_t*, int32_t*, float*, int, int, int, int, int, int, float);",
    ),
    "trit5": (
        ("enc_h_hwsum", "enc_h_wsum", "enc_h_rbase", "enc_ternary_trit5"),
        "template __global__ void gpu_triage_cg::k_quant_encode_trit5<{t}>(const float*, uint32_t*, int, int, int);",
    ),
    "w158a4": (
        ("enc_h_hwsum", "enc_h_wsum", "enc_h_rbase", "enc_h_rowctx", "enc_h_shfl4", "enc_ternary_w158a4"),
        "template __global__ void gpu_triage_cg::k_quant_encode_w158a4<{t}>(const float*, uint32_t*, uint16_t*, int, int, int);",
    ),
}

SCALAR_ENCODE_MODES: tuple[str, ...] = tuple(_MODE_SPECS.keys())


def _parse_tagged_blocks(src: str, prefix: str) -> dict[str, str]:
    blocks: dict[str, str] = {}
    cur: str | None = None
    buf: list[str] = []
    b_tok = f"// @{prefix}:begin "
    e_tok = f"// @{prefix}:end "
    for line in src.splitlines():
        st = line.strip()
        if st.startswith(b_tok):
            cur = st[len(b_tok) :].strip()
            buf = [line]
        elif st.startswith(e_tok):
            if cur is not None:
                buf.append(line)
                blocks[cur] = "\n".join(buf)
                cur = None
                buf = []
        elif cur is not None:
            buf.append(line)
    return blocks


def _extract_single_fn(block_src: str, fn_name: str) -> str:
    lines = block_src.splitlines()
    out: list[str] = []
    capturing = False
    depth = 0
    for ln in lines:
        if not capturing and f" {fn_name}(" in ln:
            capturing = True
        if capturing:
            out.append(ln)
            depth += ln.count("{") - ln.count("}")
            if depth <= 0 and "}" in ln:
                break
    return "\n".join(out)


def _trim_prim(mode: str, prim_name: str, prim_src: str) -> str:
    if mode == "mxfp8" and prim_name == "quant_pack_e4m3_legacy":
        return _extract_single_fn(prim_src, "f32_to_e4m3_byte_legacy")
    if mode in ("nvfp4", "mxfp4", "shq") and prim_name == "quant_pack_e2m1_legacy":
        return _extract_single_fn(prim_src, "f32_to_e2m1_nib_legacy")
    return prim_src


def render_encode_scalar_cu(*, mode: str = "all", block_threads: int = 128) -> str:
    """Render a self-contained `.cu` inlining `arch_primitives.cuh` `@prim` blocks + `skel_encode_lattice_scalar.cuh`."""
    if block_threads not in (32, 64, 128, 256):
        raise ValueError(f"Unsupported block_threads={block_threads}")
    if mode != "all" and mode not in _MODE_SPECS:
        raise ValueError(f"Unsupported mode={mode!r}")
    src = TEMPLATE_PATH.read_text(encoding="utf-8")
    prims = _parse_tagged_blocks(ARCH_PRIM_PATH.read_text(encoding="utf-8"), "prim")
    if mode == "all":
        prim_parts = [prims[name] for name in _ALL_PRIMS]
        body = "\n".join(
            line for line in src.splitlines()
            if line.strip() != "#pragma once" and not line.strip().startswith("#include ")
        )
        marker = "namespace gpu_triage_cg {"
        idx = body.index(marker) + len(marker)
        combined = (
            "#include <cstdint>\n#include <math.h>\n\n"
            + body[:idx]
            + "\n\n"
            + "\n\n".join(prim_parts)
            + "\n"
            + body[idx:]
        )
        insts = [tmpl.format(t=block_threads) for _, tmpl in _MODE_SPECS.values()]
        return combined + "\n\n" + "\n".join(insts) + "\n"
    secs = _parse_tagged_blocks(src, "section")
    needed, tmpl = _MODE_SPECS[mode]
    prim_parts = [_trim_prim(mode, name, prims[name]) for name in _PRIM_DEPS[mode]]
    parts = [
        "#include <cstdint>",
        "#include <math.h>",
        "",
        "namespace gpu_triage_cg {",
        "",
        *prim_parts,
        "",
        *[secs[name] for name in needed],
        "",
        "} // namespace gpu_triage_cg",
        "",
        tmpl.format(t=block_threads),
        "",
    ]
    return "\n".join(parts)


def run_gsq_guard(cal_tokens: int, k_cols: int) -> None:
    """Fail-closed guard: GSQ requires strictly over-determined calibration tokens (cal_tokens > k_cols)."""
    if int(cal_tokens) <= int(k_cols):
        raise ValueError(f"GSQ rejected: cal_tokens ({cal_tokens}) <= k_cols ({k_cols})")


# ---- Exact bit-level FP64 format conversion helpers ----

def _f32_bits(v: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(v)))[0]


def _bits_f32(u: int) -> float:
    return float(struct.unpack("<f", struct.pack("<I", u & 0xFFFFFFFF))[0])


def _rne_int(v: float, lo: int, hi: int) -> int:
    # Matches IEEE round-to-nearest-even (__float2int_rn).
    q = round(float(v))
    return max(lo, min(hi, int(q)))


def f32_to_ue8m7_ceil(v: float) -> int:
    raw = _f32_bits(v)
    u = 0 if ((raw & 0x80000000) != 0 or raw > 0x7F800000) else raw
    return ((u + 0xFFFF) >> 16) & 0xFFFF


def ue8m7_to_f32(bits: int) -> float:
    return _bits_f32((bits & 0xFFFF) << 16)


def f32_to_e8m0_ceil(v: float) -> int:
    raw = _f32_bits(v)
    if (raw & 0x80000000) != 0 or raw >= 0x7F800000 or raw == 0:
        return 0
    return min(254, (raw + 0x007FFFFF) >> 23)


def e8m0_to_f32(eb: int) -> float:
    return _bits_f32((eb & 0xFF) << 23)


def f32_to_f16_bits(v: float) -> int:
    x = _f32_bits(v)
    sign = (x >> 16) & 0x8000
    mag = x & 0x7FFFFFFF
    if mag > 0x7F800000:
        return sign | 0x7E00
    if mag >= 0x477FE000:
        return sign | 0x7BFF
    if mag < 0x38800000:
        e = (mag >> 23) & 0xFF
        if e < 102:
            return sign
        mant = (mag & 0x007FFFFF) | 0x00800000
        shift = 126 - e
        half_lsb = 1 << (shift - 1)
        sub = (mant + half_lsb - 1 + ((mant >> shift) & 1)) >> shift
        return sign | sub
    h = mag - 0x38000000
    round_bias = 0x00000FFF + ((h >> 13) & 1)
    return sign | ((h + round_bias) >> 13)


def f16_to_f32(h: int) -> float:
    h &= 0xFFFF
    sign = (h & 0x8000) << 16
    exp = (h >> 10) & 0x1F
    mant = h & 0x03FF
    if exp == 0:
        sub = float(mant) / 16777216.0
        return -sub if sign else sub
    if exp == 31:
        return _bits_f32(sign | (0x7FC00000 if mant else 0x7F800000))
    return _bits_f32(sign | ((exp + 112) << 23) | (mant << 13))


def f32_to_e4m3_byte(v: float) -> int:
    x = _f32_bits(v)
    sign = (x >> 24) & 0x80
    mag = x & 0x7FFFFFFF
    if mag > 0x7F800000:
        return sign
    if mag >= 0x43E00000:
        return sign | 0x7E
    if mag < 0x3C800000:
        sub = _f32_bits(_bits_f32(mag) * 512.0 + 12582912.0) - 0x4B400000
        return sign | min(0x7E, max(0, sub))
    bits = mag - 0x3C000000
    r_bias = 0x0007FFFF + ((bits >> 20) & 1)
    code = (bits + r_bias) >> 20
    return sign | min(0x7E, code)


def e4m3_to_f32(b: int) -> float:
    b &= 0xFF
    sgn = (b & 0x80) << 24
    exp = (b >> 3) & 0xF
    man = b & 0x7
    if exp == 0:
        mag = float(man) / 512.0
        return -mag if sgn else mag
    if exp == 15 and man == 7:
        return math.nan
    return _bits_f32(sgn | ((exp + 120) << 23) | (man << 20))


def f32_to_ue4m3_ceil(v: float) -> int:
    raw = _f32_bits(v)
    if raw == 0 or (raw & 0x80000000) != 0 or raw > 0x7F800000:
        return 0
    if raw >= 0x43E00000:
        return 0x7E
    if raw < 0x3C800000:
        exp = (raw >> 23) & 0xFF
        if exp < 118:
            return 1
        mant = (raw & 0x007FFFFF) | 0x00800000
        shift = 141 - exp
        c = (mant + ((1 << shift) - 1)) >> shift
        return min(0x7E, c)
    bits = raw - 0x3C000000
    return min(0x7E, (bits + 0x000FFFFF) >> 20)


def ue4m3_mag_to_f32(b: int) -> float:
    c = b & 0x7F
    exp = (c >> 3) & 0xF
    man = c & 7
    if exp == 0:
        return float(man) / 512.0
    if exp == 15 and man == 7:
        return 448.0
    return _bits_f32(((exp + 120) << 23) | (man << 20))


def f32_to_e2m1_nib(x: float) -> int:
    s = 8 if x < 0.0 else 0
    a = abs(float(x))
    c = (
        int(a > 0.25)
        + int(a >= 0.75)
        + int(a > 1.25)
        + int(a >= 1.75)
        + int(a > 2.5)
        + int(a >= 3.5)
        + int(a > 5.0)
    )
    return 0 if c == 0 else (s | c)


def e2m1_nib_to_f32(nib: int) -> float:
    v = E2M1_LEVELS[nib & 7]
    return -v if (nib & 8) else v


def f32_to_e2m3_code(x: float) -> int:
    s = 0x20 if x < 0.0 else 0
    a = min(abs(float(x)), 7.5)
    best_c = 0
    best_d = abs(a)
    for c in range(1, 32):
        e = c >> 3
        m = c & 7
        val = float(m if e == 0 else ((8 + m) << (e - 1))) * 0.125
        d = abs(a - val)
        if d < best_d:
            best_d = d
            best_c = c
    return 0 if best_c == 0 else (s | best_c)


def e2m3_code_to_f32(c: int) -> float:
    e = (c >> 3) & 3
    m = c & 7
    mag = float(m if e == 0 else ((8 + m) << (e - 1))) * 0.125
    return -mag if (c & 0x20) else mag


# ---- Exact CPU FP64 encode/decode reference functions ----

def encode_decode_fp8_e4m3_b128_fp64(rows: list[list[float]]) -> tuple[bytes, list[float], list[list[float]]]:
    k_cols = len(rows[0])
    out_b = bytearray()
    scales: list[float] = []
    dec: list[list[float]] = []
    for row in rows:
        drow: list[float] = []
        for g in range(0, k_cols, 128):
            blk = row[g : g + 128]
            amax = max(abs(x) for x in blk)
            sc = (amax / 448.0) if amax > 0.0 else 0.0
            sc_f = _bits_f32(_f32_bits(sc))
            inv_sc = (1.0 / sc_f) if sc_f > 0.0 else 0.0
            scales.append(sc_f)
            for x in blk:
                cb = f32_to_e4m3_byte(x * inv_sc)
                out_b.append(cb)
                drow.append(e4m3_to_f32(cb) * sc_f)
        dec.append(drow)
    return bytes(out_b), scales, dec


def encode_decode_mxfp8_fp64(rows: list[list[float]]) -> tuple[bytes, bytes, list[list[float]]]:
    k_cols = len(rows[0])
    out_b = bytearray()
    scales = bytearray()
    dec: list[list[float]] = []
    for row in rows:
        drow: list[float] = []
        for g in range(0, k_cols, 32):
            blk = row[g : g + 32]
            amax = max(abs(x) for x in blk)
            eb = f32_to_e8m0_ceil(amax / 448.0)
            sc = e8m0_to_f32(eb)
            inv_sc = (1.0 / sc) if sc > 0.0 else 0.0
            scales.append(eb)
            for x in blk:
                cb = f32_to_e4m3_byte(x * inv_sc)
                out_b.append(cb)
                drow.append(e4m3_to_f32(cb) * sc)
        dec.append(drow)
    return bytes(out_b), bytes(scales), dec


def encode_decode_mxint8_fp64(rows: list[list[float]]) -> tuple[bytes, list[list[float]]]:
    k_cols = len(rows[0])
    out_b = bytearray()
    dec: list[list[float]] = []
    for row in rows:
        drow: list[float] = []
        for g in range(0, k_cols, 32):
            blk = row[g : g + 32]
            amax = max(abs(x) for x in blk)
            eb = f32_to_e8m0_ceil(amax / 127.0)
            sc = e8m0_to_f32(eb)
            inv_sc = (1.0 / sc) if sc > 0.0 else 0.0
            out_b.append(eb)
            for x in blk:
                q = _rne_int(x * inv_sc, -127, 127)
                out_b.append(q & 0xFF)
                drow.append(float(q) * sc)
        dec.append(drow)
    return bytes(out_b), dec


def encode_decode_int8_grouped_fp64(rows: list[list[float]], group_size: int) -> tuple[bytes, list[int], list[list[float]]]:
    k_cols = len(rows[0])
    out_b = bytearray()
    scales: list[int] = []
    dec: list[list[float]] = []
    for row in rows:
        drow: list[float] = []
        for g in range(0, k_cols, group_size):
            blk = row[g : g + group_size]
            amax = max(abs(x) for x in blk)
            sc_u16 = f32_to_ue8m7_ceil(amax / 127.0)
            sc = ue8m7_to_f32(sc_u16)
            inv_sc = (1.0 / sc) if sc > 0.0 else 0.0
            scales.append(sc_u16)
            for x in blk:
                q = _rne_int(x * inv_sc, -127, 127)
                out_b.append(q & 0xFF)
                drow.append(float(q) * sc)
        dec.append(drow)
    return bytes(out_b), scales, dec


def encode_decode_q8_0_fp64(rows: list[list[float]]) -> tuple[bytes, list[list[float]]]:
    k_cols = len(rows[0])
    out_b = bytearray()
    dec: list[list[float]] = []
    for row in rows:
        drow: list[float] = []
        for g in range(0, k_cols, 32):
            blk = row[g : g + 32]
            amax = max(abs(x) for x in blk)
            d_f16 = f32_to_f16_bits(amax / 127.0)
            d = f16_to_f32(d_f16)
            inv_d = (1.0 / d) if d > 0.0 else 0.0
            out_b.extend(struct.pack("<H", d_f16))
            for x in blk:
                q = _rne_int(x * inv_d, -127, 127)
                out_b.append(q & 0xFF)
                drow.append(float(q) * d)
        dec.append(drow)
    return bytes(out_b), dec


def decode_int6_peel_planes(hi4: bytes, lo2: bytes, scales_u16: list[int], n_rows: int, k_cols: int, *, peel_hi4_only: bool = False) -> list[list[float]]:
    n_grp = k_cols // 128
    out: list[list[float]] = []
    for r in range(n_rows):
        drow: list[float] = []
        for g in range(n_grp):
            sc = ue8m7_to_f32(scales_u16[r * n_grp + g])
            hb = (r * n_grp + g) * 64
            lb = (r * n_grp + g) * 32
            for j in range(128):
                h4 = (hi4[hb + (j >> 1)] >> ((j & 1) * 4)) & 0xF
                if peel_hi4_only:
                    drow.append(sc * (float((h4 << 2) - 32) + 1.5))
                else:
                    l2 = (lo2[lb + (j >> 2)] >> ((j & 3) * 2)) & 3
                    drow.append(sc * float(((h4 << 2) | l2) - 32))
        out.append(drow)
    return out


def decode_int7_peel_planes(
    hi4: bytes, lo2: bytes, lo1: bytes, scales_u16: list[int], n_rows: int, k_cols: int, *, peel_mode: str = "full"
) -> list[list[float]]:
    n_grp = k_cols // 128
    out: list[list[float]] = []
    for r in range(n_rows):
        drow: list[float] = []
        for g in range(n_grp):
            sc = ue8m7_to_f32(scales_u16[r * n_grp + g])
            hb = (r * n_grp + g) * 64
            l2b = (r * n_grp + g) * 32
            l1b = (r * n_grp + g) * 16
            for j in range(128):
                h4 = (hi4[hb + (j >> 1)] >> ((j & 1) * 4)) & 0xF
                if peel_mode == "hi4":
                    drow.append(sc * (float((h4 << 3) - 64) + 3.5))
                elif peel_mode == "int6":
                    l2 = (lo2[l2b + (j >> 2)] >> ((j & 3) * 2)) & 3
                    drow.append(sc * (float(((h4 << 3) | (l2 << 1)) - 64) + 0.5))
                else:
                    l2 = (lo2[l2b + (j >> 2)] >> ((j & 3) * 2)) & 3
                    l1 = (lo1[l1b + (j >> 3)] >> (j & 7)) & 1
                    drow.append(sc * float(((h4 << 3) | (l2 << 1) | l1) - 64))
        out.append(drow)
    return out


def encode_decode_mxfp6_e2m3_fp64(rows: list[list[float]]) -> tuple[bytes, list[list[float]]]:
    k_cols = len(rows[0])
    out_b = bytearray()
    dec: list[list[float]] = []
    for row in rows:
        drow: list[float] = []
        for g in range(0, k_cols, 32):
            blk = row[g : g + 32]
            amax = max(abs(x) for x in blk)
            eb = f32_to_e8m0_ceil(amax / 7.5)
            sc = e8m0_to_f32(eb)
            inv_sc = (1.0 / sc) if sc > 0.0 else 0.0
            out_b.append(eb)
            for j in range(0, 32, 4):
                codes = [f32_to_e2m3_code(blk[j + i] * inv_sc) for i in range(4)]
                b24 = codes[0] | (codes[1] << 6) | (codes[2] << 12) | (codes[3] << 18)
                out_b.extend((b24 & 0xFF, (b24 >> 8) & 0xFF, (b24 >> 16) & 0xFF))
                drow.extend(e2m3_code_to_f32(c) * sc for c in codes)
        dec.append(drow)
    return bytes(out_b), dec


def decode_nvfp4_bytes(buf: bytes, n_rows: int, k_cols: int, *, tensor_scale: float = 1.0, row_c: list[float] | None = None) -> list[list[float]]:
    n_blk = k_cols // 64
    out: list[list[float]] = []
    for r in range(n_rows):
        drow: list[float] = []
        c_abs = float(row_c[r]) if row_c is not None else 0.0
        for b in range(n_blk):
            off = (r * n_blk + b) * 36
            for s in range(4):
                db = buf[off + s]
                s_dir = -1.0 if (row_c is not None and (db & 0x80)) else 1.0
                alpha = ue4m3_mag_to_f32(db & 0x7F) * tensor_scale
                for j in range(8):
                    byte_q = buf[off + 4 + s * 8 + j]
                    drow.append(alpha * e2m1_nib_to_f32(byte_q & 0xF) + s_dir * c_abs)
                for j in range(8):
                    byte_q = buf[off + 4 + s * 8 + j]
                    drow.append(alpha * e2m1_nib_to_f32((byte_q >> 4) & 0xF) + s_dir * c_abs)
        out.append(drow)
    return out


def encode_decode_nvfp4_fp64(
    rows: list[list[float]], *, tensor_scale: float = 1.0, use_4over6: bool = True
) -> tuple[bytes, int, list[list[float]]]:
    k_cols = len(rows[0])
    out_b = bytearray()
    wins = 0
    for row in rows:
        for b in range(0, k_cols, 64):
            blk = row[b : b + 64]
            d_bytes = [0] * 4
            qs = bytearray(32)
            for s in range(4):
                sub = blk[s * 16 : s * 16 + 16]
                amax = max(abs(x) for x in sub)
                d6 = f32_to_ue4m3_ceil(amax / (6.0 * tensor_scale)) if amax > 0.0 else 0
                s6 = ue4m3_mag_to_f32(d6) * tensor_scale
                n6 = [f32_to_e2m1_nib(x / s6) if s6 > 0.0 else 0 for x in sub]
                e6 = sum((x - e2m1_nib_to_f32(n) * s6) ** 2 for x, n in zip(sub, n6, strict=True))
                d4 = f32_to_ue4m3_ceil(amax / (4.0 * tensor_scale)) if amax > 0.0 else 0
                s4 = ue4m3_mag_to_f32(d4) * tensor_scale
                n4 = [f32_to_e2m1_nib(x / s4) if s4 > 0.0 else 0 for x in sub]
                e4 = sum((x - e2m1_nib_to_f32(n) * s4) ** 2 for x, n in zip(sub, n4, strict=True))
                pick4 = use_4over6 and (e4 < e6)
                if pick4:
                    wins += 1
                d_bytes[s] = d4 if pick4 else d6
                n_sel = n4 if pick4 else n6
                for j in range(8):
                    qs[s * 8 + j] = n_sel[j] | (n_sel[j + 8] << 4)
            out_b.extend(d_bytes)
            out_b.extend(qs)
    raw = bytes(out_b)
    return raw, wins, decode_nvfp4_bytes(raw, len(rows), k_cols, tensor_scale=tensor_scale)


def decode_mxfp4_bytes(qs: bytes, scales_u8: bytes, n_rows: int, k_cols: int) -> list[list[float]]:
    n_blk = k_cols // 32
    out: list[list[float]] = []
    for r in range(n_rows):
        drow: list[float] = []
        for b in range(n_blk):
            sc = e8m0_to_f32(scales_u8[r * n_blk + b])
            base = (r * n_blk + b) * 16
            for j in range(16):
                bq = qs[base + j]
                drow.append(e2m1_nib_to_f32(bq & 0xF) * sc)
                drow.append(e2m1_nib_to_f32((bq >> 4) & 0xF) * sc)
        out.append(drow)
    return out


def decode_int4_g128_bytes(
    qs: bytes, scales: list[float], zps: list[float] | None, n_rows: int, k_cols: int, *, is_asym: bool = False
) -> list[list[float]]:
    n_grp = k_cols // 128
    out: list[list[float]] = []
    for r in range(n_rows):
        drow: list[float] = []
        for g in range(n_grp):
            sc = float(scales[r * n_grp + g])
            zp = float(zps[r * n_grp + g]) if (is_asym and zps is not None) else 8.0
            base = (r * n_grp + g) * 64
            for sb in range(4):
                vals_hi: list[float] = []
                for j in range(16):
                    bq = qs[base + sb * 16 + j]
                    q0 = bq & 0xF
                    q1 = (bq >> 4) & 0xF
                    drow.append((float(q0) - zp) * sc)
                    vals_hi.append((float(q1) - zp) * sc)
                drow.extend(vals_hi)
        out.append(drow)
    return out


def decode_q4_k_bytes(buf: bytes, n_rows: int, k_cols: int) -> list[list[float]]:
    n_blk = k_cols // 256
    out: list[list[float]] = []
    for r in range(n_rows):
        drow: list[float] = []
        for b in range(n_blk):
            off = (r * n_blk + b) * 144
            d = f16_to_f32(struct.unpack_from("<H", buf, off)[0])
            dm = f16_to_f32(struct.unpack_from("<H", buf, off + 2)[0])
            sc_b = buf[off + 4 : off + 16]
            w0, w1, w2 = struct.unpack_from("<III", sc_b, 0)
            scs: list[int] = []
            mns: list[int] = []
            for j in range(8):
                if j < 4:
                    scs.append((w0 >> (j * 8)) & 63)
                    mns.append((w1 >> (j * 8)) & 63)
                else:
                    s = (j - 4) * 8
                    scs.append(((w2 >> s) & 0xF) | (((w0 >> (s + 6)) & 3) << 4))
                    mns.append(((w2 >> (s + 4)) & 0xF) | (((w1 >> (s + 6)) & 3) << 4))
            for g in range(4):
                qs_off = off + 16 + g * 32
                for half in range(2):
                    eff = d * float(scs[g * 2 + half])
                    moff = dm * float(mns[g * 2 + half])
                    for li in range(32):
                        qb = buf[qs_off + li]
                        q = (qb >> 4) if half else (qb & 0xF)
                        drow.append(eff * float(q) - moff)
        out.append(drow)
    return out


def decode_q6_k_bytes(buf: bytes, n_rows: int, k_cols: int) -> list[list[float]]:
    n_blk = k_cols // 256
    out: list[list[float]] = []
    for r in range(n_rows):
        drow: list[float] = []
        for b in range(n_blk):
            off = (r * n_blk + b) * 210
            d = f16_to_f32(struct.unpack_from("<H", buf, off + 208)[0])
            for e in range(256):
                n = e >> 7
                rr = e & 127
                qg = rr >> 5
                li = rr & 31
                sc = struct.unpack_from("<b", buf, off + 192 + (li >> 4) + qg * 2 + n * 8)[0]
                ql_b = buf[off + n * 64 + (qg & 1) * 32 + li]
                qh_b = buf[off + 128 + n * 32 + li]
                lo = (ql_b >> 4) if qg >= 2 else (ql_b & 0xF)
                hi = (qh_b >> (qg * 2)) & 3
                q = (lo | (hi << 4)) - 32
                drow.append(d * float(sc) * float(q))
        out.append(drow)
    return out


def decode_trit5_bytes(buf: bytes, n_rows: int, k_cols: int) -> list[list[float]]:
    n_blk = k_cols // 128
    out: list[list[float]] = []
    for r in range(n_rows):
        drow: list[float] = []
        for b in range(n_blk):
            off = (r * n_blk + b) * 28
            d = f16_to_f32(struct.unpack_from("<H", buf, off + 26)[0])
            for idx in range(128):
                b_idx = (idx // 5) if idx < 120 else (24 + ((idx - 120) >> 2))
                step = (idx % 5) if idx < 120 else ((idx - 120) & 3)
                v = buf[off + b_idx]
                t = 0
                for _ in range(step + 1):
                    w = v * 3
                    t = w >> 8
                    v = w & 0xFF
                drow.append(float(t - 1) * d)
        out.append(drow)
    return out


def decode_w158a4_bytes(qs: bytes, scales_u16: list[int], n_rows: int, k_cols: int) -> list[list[float]]:
    n_grp = k_cols // 128
    out: list[list[float]] = []
    for r in range(n_rows):
        drow: list[float] = []
        for g in range(n_grp):
            sc = ue8m7_to_f32(scales_u16[r * n_grp + g])
            base = (r * n_grp + g) * 32
            for j in range(32):
                bv = qs[base + j]
                for s in range(4):
                    c = (bv >> (s * 2)) & 3
                    tv = 1.0 if c == 1 else (-1.0 if c == 2 else 0.0)
                    drow.append(tv * sc)
        out.append(drow)
    return out


def _cholesky_inv_fp64(mat: list[list[float]], damp: float = 0.02) -> list[list[float]]:
    n = len(mat)
    a = [[float(mat[i][j]) for j in range(n)] for i in range(n)]
    diag_mean = sum(max(0.0, a[i][i]) for i in range(n)) / max(1, n)
    reg = max(1.0e-6, damp * diag_mean)
    for i in range(n):
        a[i][i] += reg
    # Cholesky L * L^T = A
    chol = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1):
            s = a[i][j] - sum(chol[i][k] * chol[j][k] for k in range(j))
            if i == j:
                chol[i][j] = math.sqrt(max(s, 1.0e-12))
            else:
                chol[i][j] = s / chol[j][j]
    # Invert L
    inv_l = [[0.0] * n for _ in range(n)]
    for i in range(n):
        inv_l[i][i] = 1.0 / chol[i][i]
        for j in range(i):
            inv_l[i][j] = -sum(chol[i][k] * inv_l[k][j] for k in range(j, i)) / chol[i][i]
    # H^{-1} = inv_L^T @ inv_L
    h_inv = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            h_inv[i][j] = sum(inv_l[k][i] * inv_l[k][j] for k in range(max(i, j), n))
    return h_inv


def gptq_warm_start_fp64(
    w_rows: list[list[float]],
    h_cal: list[list[float]],
    *,
    group_size: int = 32,
    bits: int = 2,
    damp: float = 0.02,
) -> tuple[list[list[int]], list[list[float]]]:
    """Column-wise GPTQ warm-start over Hessian `h_cal` (G2={-2,-1,0,1} for bits==2)."""
    k_cols = len(w_rows[0])
    h_inv = _cholesky_inv_fp64(h_cal, damp=damp)
    q_min = -2 if bits == 2 else -(1 << (bits - 1))
    q_max = 1 if bits == 2 else ((1 << (bits - 1)) - 1)
    q_rows: list[list[int]] = []
    sc_rows: list[list[float]] = []
    for row in w_rows:
        w = [float(x) for x in row]
        q_out = [0] * k_cols
        s_out: list[float] = []
        for c in range(k_cols):
            if c % group_size == 0:
                end = min(k_cols, c + group_size)
                amax = max(abs(w[j]) for j in range(c, end))
                sc = (amax / float(max(abs(q_min), abs(q_max)))) if amax > 0.0 else 1.0
                s_out.append(sc)
            sc = s_out[-1]
            q = _rne_int(w[c] / sc, q_min, q_max) if sc > 0.0 else 0
            q_out[c] = q
            err = (w[c] - float(q) * sc) / max(h_inv[c][c], 1.0e-12)
            for j in range(c + 1, k_cols):
                w[j] -= err * h_inv[c][j]
        q_rows.append(q_out)
        sc_rows.append(s_out)
    return q_rows, sc_rows


def gsq_refine_fp64(
    w_rows: list[list[float]],
    h_cal: list[list[float]],
    *,
    cal_tokens: int,
    group_size: int = 32,
    bits: int = 2,
    n_iters: int = 40,
    lr: float = 0.25,
) -> dict[str, Any]:
    """Reference IST-DASLab/GSQ joint code+scale refinement strictly warm-started from GPTQ."""
    k_cols = len(w_rows[0])
    run_gsq_guard(cal_tokens, k_cols)
    q0_rows, s0_rows = gptq_warm_start_fp64(w_rows, h_cal, group_size=group_size, bits=bits)
    is_g2 = bits == 2
    n_cand = 4 if is_g2 else 5
    q_min = -2 if is_g2 else -(1 << (bits - 1))
    q_max = 1 if is_g2 else ((1 << (bits - 1)) - 1)
    q_out_rows: list[list[int]] = []
    s_out_rows: list[list[float]] = []

    for r_idx, row in enumerate(w_rows):
        q0 = q0_rows[r_idx]
        s0 = list(s0_rows[r_idx])
        n_grp = len(s0)
        logits = [[-1.0e9] * n_cand for _ in range(k_cols)]
        adam_m = [[0.0] * n_cand for _ in range(k_cols)]
        adam_v = [[0.0] * n_cand for _ in range(k_cols)]
        m_sc = [1.0] * n_grp
        m_sc_m = [0.0] * n_grp
        m_sc_v = [0.0] * n_grp
        for c in range(k_cols):
            for k in range(n_cand):
                cand_q = (k - 2) if is_g2 else (q0[c] + k - 2)
                if is_g2 or (q_min <= cand_q <= q_max):
                    h = ((r_idx * 73856093) ^ (c * 19349663) ^ (k * 83492791)) & 0xFFFFFFFF
                    jit = ((h & 1023) / 511.5 - 1.0) * GSQ_DEFAULTS["std"]
                    is_ws = (cand_q == q0[c]) if is_g2 else (k == 2)
                    logits[c][k] = (GSQ_DEFAULTS["strength"] if is_ws else 0.0) + jit
        b1, b2, eps = 0.9, 0.999, 1.0e-8
        b1_p = b2_p = 1.0
        for step in range(n_iters):
            frac = float(step) / float(max(1, n_iters - 1))
            tau = GSQ_DEFAULTS["tau_start"] + (GSQ_DEFAULTS["tau_end"] - GSQ_DEFAULTS["tau_start"]) * frac
            kappa = GSQ_DEFAULTS["kappa_start"] + (GSQ_DEFAULTS["kappa_end"] - GSQ_DEFAULTS["kappa_start"]) * frac
            inv_tau = 1.0 / tau
            b1_p *= b1
            b2_p *= b2
            q_soft = [0.0] * k_cols
            probs: list[list[float]] = []
            w_err = [0.0] * k_cols
            for c in range(k_cols):
                ml = max(lk * inv_tau for lk in logits[c] if lk > -1.0e8)
                ex = [math.exp(lk * inv_tau - ml) if lk > -1.0e8 else 0.0 for lk in logits[c]]
                se = sum(ex)
                pk = [e / se for e in ex]
                probs.append(pk)
                qs = sum(pk[k] * ((k - 2) if is_g2 else (q0[c] + k - 2)) for k in range(n_cand))
                q_soft[c] = qs
                g = c // group_size
                w_err[c] = qs * (s0[g] * m_sc[g]) - row[c]
            gw = [2.0 * sum(h_cal[c][j] * w_err[j] for j in range(k_cols)) for c in range(k_cols)]
            for c in range(k_cols):
                g = c // group_size
                s_eff = s0[g] * m_sc[g]
                for k in range(n_cand):
                    if logits[c][k] <= -1.0e8:
                        continue
                    qv = float((k - 2) if is_g2 else (q0[c] + k - 2))
                    pk = probs[c][k]
                    grad = gw[c] * s_eff * pk * inv_tau * (qv - q_soft[c]) + kappa * 1.0e-5 * pk * (1.0 - 2.0 * pk)
                    adam_m[c][k] = b1 * adam_m[c][k] + (1.0 - b1) * grad
                    adam_v[c][k] = b2 * adam_v[c][k] + (1.0 - b2) * grad * grad
                    mhat = adam_m[c][k] / (1.0 - b1_p)
                    vhat = adam_v[c][k] / (1.0 - b2_p)
                    logits[c][k] -= lr * mhat / (math.sqrt(vhat) + eps)
            for g in range(n_grp):
                c0 = g * group_size
                c1 = min(k_cols, c0 + group_size)
                gm = sum(gw[c] * s0[g] * q_soft[c] for c in range(c0, c1))
                m_sc_m[g] = b1 * m_sc_m[g] + (1.0 - b1) * gm
                m_sc_v[g] = b2 * m_sc_v[g] + (1.0 - b2) * gm * gm
                nxt = m_sc[g] - (lr * 0.25) * (m_sc_m[g] / (1.0 - b1_p)) / (math.sqrt(m_sc_v[g] / (1.0 - b2_p)) + eps)
                m_sc[g] = max(-2.5 if is_g2 else 0.25, min(2.5, nxt))
        q_fin = [
            ((max(range(n_cand), key=lambda k: logits[c][k]) - 2) if is_g2 else (q0[c] + max(range(n_cand), key=lambda k: logits[c][k]) - 2))
            for c in range(k_cols)
        ]
        s_fin = [s0[g] * m_sc[g] for g in range(n_grp)]
        e_base = sum((float(q0[c]) * s0[c // group_size] - row[c]) * sum(h_cal[c][j] * (float(q0[j]) * s0[j // group_size] - row[j]) for j in range(k_cols)) for c in range(k_cols))
        e_fin = sum((float(q_fin[c]) * s_fin[c // group_size] - row[c]) * sum(h_cal[c][j] * (float(q_fin[j]) * s_fin[j // group_size] - row[j]) for j in range(k_cols)) for c in range(k_cols))
        if e_fin <= e_base:
            q_out_rows.append(q_fin)
            s_out_rows.append(s_fin)
        else:
            q_out_rows.append(q0)
            s_out_rows.append(s0)
    return {
        "gptq_q": q0_rows,
        "gptq_scales": s0_rows,
        "gsq_q": q_out_rows,
        "gsq_scales": s_out_rows,
    }
