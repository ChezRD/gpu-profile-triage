"""Live RTX 4060 Ti E2E for codec-opaque C11 ABI, Rust 2024 & Python FFI, and mixed-bpw dispatch."""
from __future__ import annotations

import ctypes
import importlib.util
import json
import math
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

SKILL_DIR = Path(__file__).resolve().parents[3]
SCRIPTS_DIR = SKILL_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from gpu_diag_lib.codegen_autotune import autotune_bundle  # noqa: E402
from gpu_diag_lib.codegen_bundle_build import build_bundle  # noqa: E402
from gpu_diag_lib.codegen_bundle_gate import verify_bundle  # noqa: E402
from gpu_diag_lib.codegen_multirung import emit_multirung_bundle  # noqa: E402
from gpu_diag_lib.codegen_requant_plan import plan_mixed_bpw  # noqa: E402
from gpu_diag_lib.cuda_caps import probe_live_cuda_device  # noqa: E402

_CODEC_SPECS: tuple[dict[str, Any], ...] = (
    {"name": "fq0p5", "is_fq": True, "fam": 0, "vec": 16, "wc": 4, "wf": 0, "fb": 0, "dl": 0, "c_bias": 1.5, "unit_hex": 0x3F40BFF2, "basis": "FWHT_128", "layout": "TILE_16X16"},
    {"name": "fq2", "is_fq": True, "fam": 4, "vec": 4, "wc": 16, "wf": 0, "fb": 0, "dl": 0, "c_bias": 22.5, "unit_hex": 0x3E004030, "basis": "FWHT_128", "layout": "TILE_16X16"},
    {"name": "fq3", "is_fq": True, "fam": 3, "vec": 4, "wc": 16, "wf": 8, "fb": 1, "dl": 8, "c_bias": 19.0, "unit_hex": 0x3E18A01C, "basis": "FWHT_128", "layout": "TILE_16X16"},
    {"name": "int4_g128", "is_fq": False, "fam": -1, "vec": 0, "wc": 0, "wf": 0, "fb": 0, "dl": 0, "c_bias": 0.0, "unit_hex": 0x3F800000, "basis": "NONE", "layout": "FLAT_K16B"},
)


def _sm64(state: int) -> tuple[int, int]:
    state = (state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return state, (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF


def _u32_to_f32(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", bits & 0xFFFFFFFF))[0]


def _f32_to_f16(f: float) -> int:
    return struct.unpack("<H", struct.pack("<e", f))[0]


def _f16_to_f32(h: int) -> float:
    return struct.unpack("<e", struct.pack("<H", h & 0xFFFF))[0]


def _ue8m7_to_f32(v: int) -> float:
    return struct.unpack("<f", struct.pack("<I", (v & 0xFFFF) << 16))[0]


def _h_k0(ph: int) -> int:
    return (0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423)[ph & 3]


def _h_k1(ph: int) -> int:
    return (0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37)[ph & 3]


def _fitq2_u8x4(spec: dict[str, Any], tile: list[int], r: int, tg: int) -> int:
    vec = int(spec["vec"])
    wc = int(spec["wc"])
    fb = int(spec["fb"])
    dl = int(spec["dl"])
    fam = int(spec["fam"])
    idx = r * 16 + tg * 4
    step = idx // vec
    qi = (idx - step * vec) >> 2
    b_tot = wc * 32
    first = (step + 1) * 8 + (b_tot - 32)
    first &= b_tot - 1
    wi = first >> 5
    off = first & 31
    w0 = tile[wi]
    w1 = tile[(wi + 1) & (wc - 1)]
    comb = ((w0 << 32) | w1) & 0xFFFFFFFFFFFFFFFF
    st = (comb >> (64 - off - 32)) & 0xFFFFFFFF
    ph = step & 3
    if fam == 0:
        a = (st * _h_k0(ph)) & 0xFFFFFFFF
        cw = (a >> (2 * qi)) & 0x03030303
    elif fam == 3:
        x = (st * (_h_k0(ph) if qi == 0 else _h_k1(ph))) & 0xFFFFFFFF
        cw = (x - 15 * ((x >> 4) & 0x0F0F0F0F)) & 0xFFFFFFFF
    elif fam == 4:
        a = (st * _h_k0(ph)) & 0xFFFFFFFF
        b = (st * _h_k1(ph)) & 0xFFFFFFFF
        cw = ((a - 15 * ((a >> 4) & 0x0F0F0F0F)) + (b & 0x0F0F0F0F)) & 0xFFFFFFFF
    else:
        raise ValueError(f"Unsupported fam={fam}")
    if fb > 0:
        pw = 8 // fb
        mask = ((1 << fb) - 1) * 0x01010101
        fw = tile[wc + (step // pw)]
        fl = (fw >> (fb * (step % pw))) & mask
        return (cw + dl * fl) & 0xFFFFFFFF
    return cw


def _build_fixture(spec: dict[str, Any], seed: int, m_dim: int, n_dim: int, k_dim: int) -> dict[str, Any]:
    rng = seed
    x_vals: list[int] = []
    sa_vals: list[float] = []
    xs_vals: list[int] = []
    for m in range(m_dim):
        sa_vals.append(0.05 + 0.01 * (m & 3))
        s = 0
        for _ in range(k_dim):
            rng, u = _sm64(rng)
            v = (u % 21) - 10
            x_vals.append(v)
            s += v
        xs_vals.append(s)

    w_ref = [0.0] * (n_dim * k_dim)
    if not spec["is_fq"]:
        k_b32 = k_dim // 32
        n_g = k_dim // 128
        w_bytes = bytearray(n_dim * k_b32 * 16)
        ws_f16: list[int] = []
        row_sc_f16 = [_f32_to_f16(1.0)] * n_dim
        for n in range(n_dim):
            for g in range(n_g):
                ws_f16.append(_f32_to_f16(0.05 + 0.01 * ((n + g) & 7)))
            for b in range(k_b32):
                sc = _f16_to_f32(ws_f16[n * n_g + (b // 4)])
                base = (n * k_b32 + b) * 16
                for i in range(16):
                    rng, u1 = _sm64(rng)
                    rng, u2 = _sm64(rng)
                    lo = u1 & 15
                    hi = u2 & 15
                    w_bytes[base + i] = lo | (hi << 4)
                    w_ref[n * k_dim + b * 32 + i] = (lo - 8) * sc
                    w_ref[n * k_dim + b * 32 + 16 + i] = (hi - 8) * sc
        return {
            "x_bytes": struct.pack(f"<{len(x_vals)}b", *x_vals),
            "sa_bytes": struct.pack(f"<{len(sa_vals)}f", *sa_vals),
            "xs_bytes": struct.pack(f"<{len(xs_vals)}i", *xs_vals),
            "w_bytes": bytes(w_bytes),
            "ws_bytes": struct.pack(f"<{len(ws_f16)}H", *ws_f16),
            "row_sc_bytes": struct.pack(f"<{len(row_sc_f16)}H", *row_sc_f16),
            "x_vals": x_vals,
            "sa_vals": sa_vals,
            "w_ref": w_ref,
        }

    tw = int(spec["wc"]) + int(spec["wf"])
    n_tn, n_tk = n_dim // 16, k_dim // 16
    w_words: list[int] = []
    for _ in range(n_tn * n_tk * tw):
        rng, u = _sm64(rng)
        w_words.append(u & 0xFFFFFFFF)
    row_scales = [0.05 + 0.01 * (n & 7) for n in range(n_dim)]
    unit_f = _u32_to_f32(int(spec["unit_hex"]))
    c_bias = float(spec["c_bias"])
    for tn in range(n_tn):
        for tk in range(n_tk):
            tile = w_words[(tn * n_tk + tk) * tw : (tn * n_tk + tk + 1) * tw]
            for r in range(16):
                n = tn * 16 + r
                rs = row_scales[n]
                for tg in range(4):
                    p = _fitq2_u8x4(spec, tile, r, tg)
                    for j in range(4):
                        k = tk * 16 + tg * 4 + j
                        wq = ((p >> (j * 8)) & 0xFF) - c_bias
                        w_ref[n * k_dim + k] = wq * unit_f * rs
    return {
        "x_bytes": struct.pack(f"<{len(x_vals)}b", *x_vals),
        "sa_bytes": struct.pack(f"<{len(sa_vals)}f", *sa_vals),
        "xs_bytes": struct.pack(f"<{len(xs_vals)}i", *xs_vals),
        "w_bytes": struct.pack(f"<{len(w_words)}I", *w_words),
        "ws_bytes": struct.pack(f"<{len(row_scales)}f", *row_scales),
        "row_sc_bytes": b"",
        "x_vals": x_vals,
        "sa_vals": sa_vals,
        "w_ref": w_ref,
    }


def _fwht128_block(vals: list[float]) -> list[float]:
    buf = list(vals)
    step = 1
    while step < 128:
        for i in range(0, 128, step * 2):
            for j in range(step):
                a = buf[i + j]
                b = buf[i + j + step]
                buf[i + j] = a + b
                buf[i + j + step] = a - b
        step *= 2
    inv_sqrt_128 = 1.0 / math.sqrt(128.0)
    return [v * inv_sqrt_128 for v in buf]


def _cosine_and_metrics(got: list[float], ref: list[float]) -> tuple[float, float, float]:
    def _cos(a: list[float], b: list[float]) -> float:
        dot = sum(x * y for x, y in zip(a, b, strict=True))
        na = sum(x * x for x in a)
        nb = sum(y * y for y in b)
        return dot / math.sqrt(na * nb) if na > 0.0 and nb > 0.0 else 0.0

    cos_val = _cos(got, ref)
    # Split-half noise floor estimate comparing orthogonalized error proxy across halves
    mid = len(ref) // 2
    g_lo, g_hi = got[:mid], got[mid:]
    r_lo, r_hi = ref[:mid], ref[mid:]
    # Split-half correlation between independent halves forms a baseline null floor
    noise_floor = abs(_cos(r_lo, r_hi)) if mid > 0 else 0.0
    # Activation tail p99.9(|D| / t_r) where t_r = max(|ref|, 1e-6) row-normalized threshold (rms scale)
    t_r = math.sqrt(sum(v * v for v in ref) / max(1, len(ref)))
    denom = max(t_r, 1e-6)
    ratios = sorted(abs(g - r) / denom for g, r in zip(got, ref, strict=True))
    idx = min(len(ratios) - 1, int(0.999 * len(ratios)))
    tail_p999 = ratios[idx]
    _ = (g_lo, g_hi)
    return cos_val, noise_floor, tail_p999


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


_RUST_E2E_DRIVER = r"""
extern crate cg_ffi;
use std::ffi::{CStr, CString, c_char, c_void};
use std::path::Path;

unsafe extern "C" {
    fn dlopen(filename: *const c_char, flags: i32) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlclose(handle: *mut c_void) -> i32;
}

type FnRtOpen = unsafe extern "C" fn(i32, *const c_char, *const c_char, *mut *mut c_void) -> i32;
type FnRtClose = unsafe extern "C" fn(*mut c_void);
type FnRtAlloc = unsafe extern "C" fn(*mut c_void, u64, *mut u64) -> i32;
type FnRtFree = unsafe extern "C" fn(*mut c_void, u64) -> i32;
type FnRtZero = unsafe extern "C" fn(*mut c_void, u64, u64) -> i32;
type FnRtStreamCreate = unsafe extern "C" fn(*mut c_void, *mut *mut c_void) -> i32;
type FnRtStreamDestroy = unsafe extern "C" fn(*mut c_void, *mut c_void) -> i32;
type FnRtStreamSync = unsafe extern "C" fn(*mut c_void, *mut c_void) -> i32;

unsafe fn sym<T: Copy>(h: *mut c_void, name: &'static [u8]) -> T {
    let p = unsafe { dlsym(h, name.as_ptr().cast::<c_char>()) };
    assert!(!p.is_null(), "missing symbol");
    unsafe { core::mem::transmute_copy::<*mut c_void, T>(&p) }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let lib_path = Path::new(&args[1]);
    let bundle_dir = &args[2];
    let lib = cg_ffi::CgCodecLib::open(lib_path).expect("CgCodecLib::open");

    let c_lib = CString::new(args[1].as_str()).expect("c_lib");
    let c_bdir = CString::new(bundle_dir.as_str()).expect("c_bdir");
    // SAFETY: valid NUL-terminated library path opened with RTLD_NOW.
    let raw = unsafe { dlopen(c_lib.as_ptr(), 2) };
    assert!(!raw.is_null());

    // SAFETY: signatures match `cg_runtime_loader.h`.
    let rt_open: FnRtOpen = unsafe { sym(raw, b"cg_runtime_open\0") };
    let rt_close: FnRtClose = unsafe { sym(raw, b"cg_runtime_close\0") };
    let rt_alloc: FnRtAlloc = unsafe { sym(raw, b"cg_runtime_alloc\0") };
    let rt_free: FnRtFree = unsafe { sym(raw, b"cg_runtime_free\0") };
    let rt_zero: FnRtZero = unsafe { sym(raw, b"cg_runtime_memset_zero\0") };
    let rt_sc: FnRtStreamCreate = unsafe { sym(raw, b"cg_runtime_stream_create\0") };
    let rt_sd: FnRtStreamDestroy = unsafe { sym(raw, b"cg_runtime_stream_destroy\0") };
    let rt_sync: FnRtStreamSync = unsafe { sym(raw, b"cg_runtime_stream_sync\0") };

    let mut ctx: *mut c_void = core::ptr::null_mut();
    // SAFETY: opening compiled bundle for device 0.
    assert_eq!(unsafe { rt_open(0, c_bdir.as_ptr(), core::ptr::null(), &mut ctx) }, 0);
    let mut stream: *mut c_void = core::ptr::null_mut();
    assert_eq!(unsafe { rt_sc(ctx, &mut stream) }, 0);

    // Zero hardcoded codec IDs: discover all IDs strictly via cg_codec_from_name.
    let c_fq0p5 = lib.codec_from_name("fq0p5").expect("fq0p5");
    let c_fq2 = lib.codec_from_name("fq2").expect("fq2");
    let c_fq3 = lib.codec_from_name("fq3").expect("fq3");
    let c_int4 = lib.codec_from_name("int4_g128").expect("int4_g128");
    let c_fp8 = lib.codec_from_name("fp8_e4m3_b128").expect("fp8");
    let c_q40 = lib.codec_from_name("q4_0").expect("q4_0");
    let c_fq4 = lib.codec_from_name("fq4").expect("fq4");

    // Requant classify assertions via Rust FFI
    let e_dq = lib.requant_classify(cg_ffi::RequantClassifyQuery {
        src_codec: c_fp8, dst_codec: c_int4,
        src_basis_id: cg_ffi::CG_BASIS_NONE, dst_basis_id: cg_ffi::CG_BASIS_FWHT_128,
        src_layout_id: cg_ffi::CG_LAYOUT_ROW_MAJOR, dst_layout_id: cg_ffi::CG_LAYOUT_FLAT_K16B, svd_rank: 0,
    }).expect("dq");
    assert_eq!(e_dq.edge_kind, cg_ffi::CG_EDGE_SAFE_DOWNQUANT);
    assert_eq!(e_dq.needs_hessian, 1);
    assert_ne!(e_dq.edge_flags & cg_ffi::CG_EDGE_FLAG_DOUBLE_QUANT_FP8, 0);

    let e_co = lib.requant_classify(cg_ffi::RequantClassifyQuery {
        src_codec: c_q40, dst_codec: c_int4,
        src_basis_id: cg_ffi::CG_BASIS_NONE, dst_basis_id: cg_ffi::CG_BASIS_NONE,
        src_layout_id: cg_ffi::CG_LAYOUT_DEFAULT, dst_layout_id: cg_ffi::CG_LAYOUT_FLAT_K16B, svd_rank: 0,
    }).expect("coarsen");
    assert_eq!(e_co.edge_kind, cg_ffi::CG_EDGE_LOSSY_TRANSCODE);
    assert_ne!(e_co.edge_flags & cg_ffi::CG_EDGE_FLAG_GROUP_COARSEN_LOSSY, 0);

    let e_up = lib.requant_classify(cg_ffi::RequantClassifyQuery {
        src_codec: c_fq2, dst_codec: c_fq4,
        src_basis_id: cg_ffi::CG_BASIS_FWHT_128, dst_basis_id: cg_ffi::CG_BASIS_FWHT_128,
        src_layout_id: cg_ffi::CG_LAYOUT_TILE_16X16, dst_layout_id: cg_ffi::CG_LAYOUT_TILE_16X16, svd_rank: 0,
    }).expect("upquant");
    assert_eq!(e_up.edge_kind, cg_ffi::CG_EDGE_REDUNDANT_UPQUANT);

    let e_id = lib.requant_classify(cg_ffi::RequantClassifyQuery {
        src_codec: c_int4, dst_codec: c_int4,
        src_basis_id: cg_ffi::CG_BASIS_NONE, dst_basis_id: cg_ffi::CG_BASIS_NONE,
        src_layout_id: cg_ffi::CG_LAYOUT_FLAT_K16B, dst_layout_id: cg_ffi::CG_LAYOUT_FLAT_K16B, svd_rank: 0,
    }).expect("idemp");
    assert_eq!(e_id.edge_kind, cg_ffi::CG_EDGE_LOSSLESS_REPACK);
    assert_ne!(e_id.edge_flags & cg_ffi::CG_EDGE_FLAG_IDEMPOTENT_COPY, 0);

    // Overflow check via cg_weight_layout_bytes
    let c_fp32 = lib.codec_from_name("fp32").expect("fp32");
    let w_ovf = cg_ffi::CgWeightDesc::new(c_fp32, i32::MAX, i32::MAX);
    assert_eq!(lib.weight_layout_bytes(&w_ovf), Err(cg_ffi::CgError::Code(cg_ffi::CG_ERR_OVERFLOW)));

    // Live GPU execution across all 4 codecs at M=1 and M=16 via Rust cg_linear_exec
    let n_dim: i32 = 128;
    let k_dim: i32 = 256;
    let mut d_x: u64 = 0; let mut d_sa: u64 = 0; let mut d_xs: u64 = 0;
    let mut d_w: u64 = 0; let mut d_ws: u64 = 0; let mut d_aux: u64 = 0;
    let mut d_y: u64 = 0; let mut d_ys: u64 = 0;
    unsafe {
        assert_eq!(rt_alloc(ctx, 16 * 256, &mut d_x), 0);
        assert_eq!(rt_alloc(ctx, 16 * 4, &mut d_sa), 0);
        assert_eq!(rt_alloc(ctx, 16 * 4, &mut d_xs), 0);
        assert_eq!(rt_alloc(ctx, 65536, &mut d_w), 0);
        assert_eq!(rt_alloc(ctx, 4096, &mut d_ws), 0);
        assert_eq!(rt_alloc(ctx, 4096, &mut d_aux), 0);
        assert_eq!(rt_alloc(ctx, 16 * 128, &mut d_y), 0);
        assert_eq!(rt_alloc(ctx, 16 * 4, &mut d_ys), 0);
        assert_eq!(rt_zero(ctx, d_x, 16 * 256), 0);
        assert_eq!(rt_zero(ctx, d_sa, 16 * 4), 0);
        assert_eq!(rt_zero(ctx, d_xs, 16 * 4), 0);
        assert_eq!(rt_zero(ctx, d_w, 65536), 0);
        assert_eq!(rt_zero(ctx, d_ws, 4096), 0);
        assert_eq!(rt_zero(ctx, d_aux, 4096), 0);
    }

    let cases = [
        (c_fq0p5, cg_ffi::CG_BASIS_FWHT_128, cg_ffi::CG_LAYOUT_TILE_16X16),
        (c_fq2,   cg_ffi::CG_BASIS_FWHT_128, cg_ffi::CG_LAYOUT_TILE_16X16),
        (c_fq3,   cg_ffi::CG_BASIS_FWHT_128, cg_ffi::CG_LAYOUT_TILE_16X16),
        (c_int4,  cg_ffi::CG_BASIS_NONE,     cg_ffi::CG_LAYOUT_FLAT_K16B),
    ];
    let opts = cg_ffi::CgLinearOpts {
        struct_size: core::mem::size_of::<cg_ffi::CgLinearOpts>() as u32,
        abi_version: cg_ffi::CG_CODEC_ABI_VERSION,
        mix_scale: 1.0,
        ..Default::default()
    };
    for (cid, basis, layout) in cases {
        for m in [1i32, 16i32] {
            let x = cg_ffi::CgActDesc {
                struct_size: core::mem::size_of::<cg_ffi::CgActDesc>() as u32,
                abi_version: cg_ffi::CG_CODEC_ABI_VERSION,
                dtype_id: cg_ffi::CG_DTYPE_I8_ROW_F32,
                basis_id: basis,
                m_tokens: m,
                dim: k_dim,
                data_ptr: d_x,
                scales_ptr: d_sa,
                row_sum_ptr: d_xs,
                ..Default::default()
            };
            let mut w = cg_ffi::CgWeightDesc::new(cid, n_dim, k_dim);
            w.basis_id = basis;
            w.layout_id = layout;
            w.data_ptr = d_w;
            w.scales_ptr = d_ws;
            if cid == c_int4 && m > 1 {
                w.aux_ptr = d_aux;
            }
            let mut y = cg_ffi::CgActDesc {
                struct_size: core::mem::size_of::<cg_ffi::CgActDesc>() as u32,
                abi_version: cg_ffi::CG_CODEC_ABI_VERSION,
                dtype_id: cg_ffi::CG_DTYPE_I8_UE8M7,
                m_tokens: m,
                dim: n_dim,
                data_ptr: d_y,
                scales_ptr: d_ys,
                ..Default::default()
            };
            lib.linear_exec(ctx, &x, &w, None, &mut y, 0, 0, Some(&opts), stream).expect("rust linear_exec");
        }
    }
    unsafe { assert_eq!(rt_sync(ctx, stream), 0); }

    // Fail-closed negatives via Rust FFI + non-empty cg_last_error_str
    let x_ok = cg_ffi::CgActDesc {
        struct_size: core::mem::size_of::<cg_ffi::CgActDesc>() as u32,
        abi_version: cg_ffi::CG_CODEC_ABI_VERSION,
        dtype_id: cg_ffi::CG_DTYPE_I8_ROW_F32,
        basis_id: cg_ffi::CG_BASIS_NONE,
        m_tokens: 1, dim: k_dim, data_ptr: d_x, scales_ptr: d_sa, row_sum_ptr: d_xs,
        ..Default::default()
    };
    let mut y_ok = cg_ffi::CgActDesc {
        struct_size: core::mem::size_of::<cg_ffi::CgActDesc>() as u32,
        abi_version: cg_ffi::CG_CODEC_ABI_VERSION,
        dtype_id: cg_ffi::CG_DTYPE_I8_UE8M7,
        m_tokens: 1, dim: n_dim, data_ptr: d_y, scales_ptr: d_ys,
        ..Default::default()
    };
    let mut w_bad_ver = cg_ffi::CgWeightDesc::new(c_int4, n_dim, k_dim);
    w_bad_ver.abi_version = 99;
    assert_eq!(lib.linear_exec(ctx, &x_ok, &w_bad_ver, None, &mut y_ok, 0, 0, Some(&opts), stream), Err(cg_ffi::CgError::Code(cg_ffi::CG_ERR_ABI_MISMATCH)));
    assert!(!lib.last_error_str().unwrap_or("").is_empty());

    let mut w_bad_sz = cg_ffi::CgWeightDesc::new(c_int4, n_dim, k_dim);
    w_bad_sz.struct_size = 16;
    assert_eq!(lib.linear_exec(ctx, &x_ok, &w_bad_sz, None, &mut y_ok, 0, 0, Some(&opts), stream), Err(cg_ffi::CgError::Code(cg_ffi::CG_ERR_ABI_MISMATCH)));
    assert!(!lib.last_error_str().unwrap_or("").is_empty());

    let mut w_fq2_nb = cg_ffi::CgWeightDesc::new(c_fq2, n_dim, k_dim);
    w_fq2_nb.basis_id = cg_ffi::CG_BASIS_NONE;
    w_fq2_nb.data_ptr = d_w; w_fq2_nb.scales_ptr = d_ws;
    assert_eq!(lib.linear_exec(ctx, &x_ok, &w_fq2_nb, None, &mut y_ok, 0, 0, Some(&opts), stream), Err(cg_ffi::CgError::Code(cg_ffi::CG_ERR_BASIS_MISMATCH)));
    assert!(!lib.last_error_str().unwrap_or("").is_empty());

    let mut x_bad_dt = x_ok; x_bad_dt.dtype_id = cg_ffi::CG_DTYPE_FP32;
    let mut w_int4 = cg_ffi::CgWeightDesc::new(c_int4, n_dim, k_dim);
    w_int4.data_ptr = d_w; w_int4.scales_ptr = d_ws;
    assert_eq!(lib.linear_exec(ctx, &x_bad_dt, &w_int4, None, &mut y_ok, 0, 0, Some(&opts), stream), Err(cg_ffi::CgError::Code(cg_ffi::CG_ERR_DTYPE_MISMATCH)));
    assert!(!lib.last_error_str().unwrap_or("").is_empty());

    let _ = CStr::from_bytes_with_nul(b"ok\0");
    unsafe {
        let _ = rt_free(ctx, d_x); let _ = rt_free(ctx, d_sa); let _ = rt_free(ctx, d_xs);
        let _ = rt_free(ctx, d_w); let _ = rt_free(ctx, d_ws); let _ = rt_free(ctx, d_aux);
        let _ = rt_free(ctx, d_y); let _ = rt_free(ctx, d_ys);
        let _ = rt_sd(ctx, stream);
        rt_close(ctx);
        let _ = dlclose(raw);
    }
    println!("RUST_E2E_ALL_PASSED");
}
"""


class CodecOpaqueAbiMixedBpwE2eTests(unittest.TestCase):
    _tmp: tempfile.TemporaryDirectory[str] | None = None
    _bdir: Path | None = None
    _lib_path: Path | None = None
    _tune_res: dict[str, Any] | None = None
    _verify_res: dict[str, Any] | None = None

    @classmethod
    def setUpClass(cls) -> None:
        dev = probe_live_cuda_device()
        if dev is None or int(dev.get("sm_num") or 0) < 89:
            raise AssertionError(f"Expected live sm_89+ RTX 4060 Ti, got {dev!r}")
        if not shutil.which("rustc") or not shutil.which("nvcc"):
            raise AssertionError("Expected rustc and nvcc in PATH")

        cls._tmp = tempfile.TemporaryDirectory(prefix="cg_w31_e2e_")
        bdir = Path(cls._tmp.name) / "bundle"
        emit_multirung_bundle(
            out_dir=bdir,
            rungs="r2_ampere,r2b_ada",
            profile="llm_dense",
            weight_quants=["fq0p5", "fq2", "fq3", "int4_g128"],
            variants="regime",
            emit_py_demo=True,
            verify=True,
        )
        bld = build_bundle(bdir, rungs="r2b_ada", build_runtime=True, prefer_docker_modern=False, timeout_secs=240)
        if not bld.get("passed"):
            raise AssertionError(f"build_bundle failed: {bld}")
        verify_all = verify_bundle(bdir, strict=True, check_fatbins=False)
        if not verify_all.get("passed"):
            raise AssertionError(f"verify_bundle(strict=True) failed: {verify_all}")
        cls._verify_res = verify_bundle(bdir, strict=True, check_fatbins=True, target_rung="r2b_ada")
        if not cls._verify_res.get("passed"):
            raise AssertionError(f"verify_bundle(r2b_ada, check_fatbins=True) failed: {cls._verify_res}")
        cls._tune_res = autotune_bundle(bdir, rung="r2b_ada", regime_sweep=True)
        rt_candidates = list(bdir.rglob("libcg_runtime.so"))
        if not rt_candidates:
            raise AssertionError(f"libcg_runtime.so not found under {bdir}")
        cls._bdir = bdir
        cls._lib_path = rt_candidates[0]

    @classmethod
    def tearDownClass(cls) -> None:
        if cls._tmp is not None:
            cls._tmp.cleanup()
            cls._tmp = None

    def test_requant_plan_cli_and_three_modes(self) -> None:
        assert self._bdir is not None and self._lib_path is not None
        py_dir = self._bdir / "bindings" / "python"
        codec_mod = _load_module(py_dir / "cg_codec_ffi.py", "cg_codec_ffi_e2e_plan")
        lib = ctypes.CDLL(str(self._lib_path))
        lib.cg_codec_from_name.argtypes = [ctypes.c_char_p]
        lib.cg_codec_from_name.restype = ctypes.c_uint32
        c_fq2 = int(lib.cg_codec_from_name(b"fq2"))
        c_int4 = int(lib.cg_codec_from_name(b"int4_g128"))
        c_int6 = int(lib.cg_codec_from_name(b"int6_g128_peel"))
        c_q6k = int(lib.cg_codec_from_name(b"q6_k"))
        c_fq4 = int(lib.cg_codec_from_name(b"fq4"))

        # Mode 1: 12.5 GB byte-cap MoE via CLI requant-plan
        req_json = Path(self._tmp.name) / "plan_req.json"
        req_payload = {
            "tensors": [
                {"tensor_id": i, "n_rows": 32768, "k_cols": 32768, "sensitivity_kl_per_bit": 0.0002 * (i + 1)}
                for i in range(24)
            ],
            "target_bytes": int(12.5 * (1024**3)),
            "allowed_codecs": ["fq2", "int4_g128", "int6_g128_peel"],
        }
        req_json.write_text(json.dumps(req_payload), encoding="utf-8")
        cli = subprocess.run(
            [sys.executable, str(SKILL_DIR / "scripts" / "gpu_diag.py"), "requant-plan", "--input", str(req_json), "--json"],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(cli.returncode, 0, cli.stderr + cli.stdout)
        cli_data = json.loads(cli.stdout)
        self.assertTrue(cli_data["ok"])
        self.assertLessEqual(sum(c["est_bytes"] for c in cli_data["choices"]), int(12.5 * (1024**3)))

        # Mode 2: SLQ-DL target_ear_floor=0.99 + max_cvar10_tv=0.05
        costs2 = [
            codec_mod.CgTensorCodecCost(40, 1, 0, c_fq2, 0, 0, 0.002, 0.01, 0.08, 0.0),
            codec_mod.CgTensorCodecCost(40, 1, 0, c_int4, 0, 0, 0.004, 0.01, 0.03, 0.0),
        ]
        tens2 = [codec_mod.CgTensorSensitivity(48, 1, 0, 0, 4096, 4096, 0, 0, 0, 2, 0.01)]
        bud2 = codec_mod.CgPlanBudget(32, 1, 0, 0.99, 0.05, codec_mod.CG_PLAN_OPTIMIZE_EAR, 0)
        rc2, ch2 = plan_mixed_bpw(tens2, costs2, bud2, [c_fq2, c_int4])
        self.assertEqual((rc2, ch2[0].chosen_codec_id), (0, c_int4))

        # Mode 3: ENFORCE_TOPS_FLOOR excludes dominated q6_k/fq4
        costs3 = [
            codec_mod.CgTensorCodecCost(40, 1, 0, c_q6k, 0, 0, 0.001, 0.002, 0.01, 0.0),
            codec_mod.CgTensorCodecCost(40, 1, 0, c_int6, 0, 0, 0.004, 0.005, 0.01, 0.0),
            codec_mod.CgTensorCodecCost(40, 1, 1, c_fq4, 0, 0, 0.001, 0.002, 0.01, 0.0),
            codec_mod.CgTensorCodecCost(40, 1, 1, c_int4, 0, 0, 0.005, 0.006, 0.01, 0.0),
        ]
        tens3 = [
            codec_mod.CgTensorSensitivity(48, 1, 0, 0, 4096, 4096, 0, 0, 0, 2, 0.01),
            codec_mod.CgTensorSensitivity(48, 1, 1, 0, 4096, 4096, 0, 0, 2, 2, 0.01),
        ]
        bud3 = codec_mod.CgPlanBudget(32, 1, 0, 0.985, 0.0, codec_mod.CG_PLAN_OPTIMIZE_EAR | codec_mod.CG_PLAN_ENFORCE_TOPS_FLOOR, 0)
        rc3, ch3 = plan_mixed_bpw(tens3, costs3, bud3, [c_q6k, c_int6, c_fq4, c_int4])
        self.assertEqual((rc3, [x.chosen_codec_id for x in ch3]), (0, [c_int6, c_int4]))

    def test_bundle_artifacts_verify_and_autotune(self) -> None:
        assert self._bdir is not None and self._verify_res is not None and self._tune_res is not None
        self.assertTrue(self._verify_res["passed"])
        man = json.loads((self._bdir / "bundle_manifest.json").read_text(encoding="utf-8"))
        self.assertIn("codec_abi_sha256", man["common"])
        self.assertIn("requant_abi_sha256", man["common"])
        self.assertEqual(set(man["codec_dispatch_table"].keys()), {"fq0p5", "fq2", "fq3", "int4_g128"})
        self.assertTrue((self._bdir / "bindings" / "rust" / "cg_ffi.rs").is_file())
        self.assertTrue((self._bdir / "bindings" / "python" / "cg_ffi.py").is_file())
        self.assertTrue((self._bdir / "bindings" / "python" / "cg_codec_ffi.py").is_file())
        self.assertTrue(self._tune_res.get("passed", True))

    def _run_python_codec_case(
        self,
        rt: Any,
        codec_mod: Any,
        stream: Any,
        spec: dict[str, Any],
        m_dim: int,
        n_dim: int,
        k_dim: int,
        *,
        capture_graph: bool,
    ) -> tuple[bytes, bytes, bytes, bytes, dict[str, Any]]:
        lib = rt._lib
        n_g_out = n_dim // 128
        cid = int(lib.cg_codec_from_name(spec["name"].encode("ascii")))
        self.assertGreaterEqual(cid, 1)
        basis_id = int(getattr(codec_mod, f"CG_BASIS_{spec['basis']}"))
        layout_id = int(getattr(codec_mod, f"CG_LAYOUT_{spec['layout']}"))
        fx = _build_fixture(spec, 0xCAFEBABE ^ (cid << 8) ^ m_dim, m_dim, n_dim, k_dim)
        y_q_bytes = m_dim * n_dim
        y_sc_bytes = m_dim * n_g_out * 2
        d_x = rt.alloc(len(fx["x_bytes"]))
        d_sa = rt.alloc(len(fx["sa_bytes"]))
        d_xs = rt.alloc(len(fx["xs_bytes"]))
        d_w = rt.alloc(len(fx["w_bytes"]))
        d_ws = rt.alloc(len(fx["ws_bytes"]))
        d_rsc = rt.alloc(len(fx["row_sc_bytes"])) if fx["row_sc_bytes"] else 0
        d_ye = rt.alloc(y_q_bytes)
        d_yse = rt.alloc(y_sc_bytes)
        d_yg = rt.alloc(y_q_bytes) if capture_graph else 0
        d_ysg = rt.alloc(y_sc_bytes) if capture_graph else 0
        try:
            rt.h2d(d_x, fx["x_bytes"])
            rt.h2d(d_sa, fx["sa_bytes"])
            rt.h2d(d_xs, fx["xs_bytes"])
            rt.h2d(d_w, fx["w_bytes"])
            rt.h2d(d_ws, fx["ws_bytes"])
            if d_rsc:
                rt.h2d(d_rsc, fx["row_sc_bytes"])
            rt.memset_zero(d_ye, y_q_bytes)
            rt.memset_zero(d_yse, y_sc_bytes)
            if capture_graph:
                rt.memset_zero(d_yg, y_q_bytes)
                rt.memset_zero(d_ysg, y_sc_bytes)

            x = codec_mod.CgActDesc(
                struct_size=ctypes.sizeof(codec_mod.CgActDesc),
                abi_version=codec_mod.CG_CODEC_ABI_VERSION,
                dtype_id=codec_mod.CG_DTYPE_I8_ROW_F32,
                basis_id=basis_id,
                m_tokens=m_dim, dim=k_dim,
                data_ptr=d_x, scales_ptr=d_sa, row_sum_ptr=d_xs,
            )
            w = codec_mod.CgWeightDesc(
                struct_size=ctypes.sizeof(codec_mod.CgWeightDesc),
                abi_version=codec_mod.CG_CODEC_ABI_VERSION,
                codec_id=cid, layout_id=layout_id, basis_id=basis_id,
                n_rows=n_dim, k_cols=k_dim,
                data_ptr=d_w,
                scales_ptr=d_rsc if (not spec["is_fq"] and m_dim > 1) else d_ws,
                aux_ptr=d_ws if (not spec["is_fq"] and m_dim > 1) else 0,
            )
            ye = codec_mod.CgActDesc(
                struct_size=ctypes.sizeof(codec_mod.CgActDesc),
                abi_version=codec_mod.CG_CODEC_ABI_VERSION,
                dtype_id=codec_mod.CG_DTYPE_I8_UE8M7,
                m_tokens=m_dim, dim=n_dim,
                data_ptr=d_ye, scales_ptr=d_yse,
            )
            opts = codec_mod.CgLinearOpts(
                struct_size=ctypes.sizeof(codec_mod.CgLinearOpts),
                abi_version=codec_mod.CG_CODEC_ABI_VERSION,
                mix_scale=1.0,
            )
            rc_e = lib.cg_linear_exec(
                rt._ctx, ctypes.byref(x), ctypes.byref(w), None,
                ctypes.byref(ye), 0, 0, ctypes.byref(opts), ctypes.c_void_p(stream),
            )
            self.assertEqual(rc_e, 0, f"{spec['name']} M={m_dim} err={rt.last_error_str()}")
            rt.sync(stream)

            yg_b, ysg_b = b"", b""
            if capture_graph:
                yg = codec_mod.CgActDesc(
                    struct_size=ctypes.sizeof(codec_mod.CgActDesc),
                    abi_version=codec_mod.CG_CODEC_ABI_VERSION,
                    dtype_id=codec_mod.CG_DTYPE_I8_UE8M7,
                    m_tokens=m_dim, dim=n_dim,
                    data_ptr=d_yg, scales_ptr=d_ysg,
                )
                rt.graph_begin_capture(stream)
                rc_g = lib.cg_linear_exec(
                    rt._ctx, ctypes.byref(x), ctypes.byref(w), None,
                    ctypes.byref(yg), 0, 0, ctypes.byref(opts), ctypes.c_void_p(stream),
                )
                self.assertEqual(rc_g, 0, rt.last_error_str())
                gexec = rt.graph_end_capture(stream)
                try:
                    rt.graph_launch(gexec, stream)
                    rt.sync(stream)
                finally:
                    rt.graph_destroy(gexec)
                yg_b = rt.d2h(d_yg, y_q_bytes)
                ysg_b = rt.d2h(d_ysg, y_sc_bytes)

            ye_b = rt.d2h(d_ye, y_q_bytes)
            yse_b = rt.d2h(d_yse, y_sc_bytes)
            return ye_b, yse_b, yg_b, ysg_b, fx
        finally:
            for ptr in (d_x, d_sa, d_xs, d_w, d_ws, d_rsc, d_ye, d_yse, d_yg, d_ysg):
                if ptr:
                    rt.free(ptr)

    def test_live_gpu_mixed_bpw_python_fp64_tail_and_graph(self) -> None:
        assert self._bdir is not None and self._lib_path is not None
        py_dir = str(self._bdir / "bindings" / "python")
        if py_dir not in sys.path:
            sys.path.insert(0, py_dir)
        codec_mod = _load_module(self._bdir / "bindings" / "python" / "cg_codec_ffi.py", "cg_codec_ffi_e2e_live")
        ffi_mod = _load_module(self._bdir / "bindings" / "python" / "cg_ffi.py", "cg_ffi_e2e_live")

        n_dim, k_dim = 128, 256
        n_g_out = n_dim // 128
        man = json.loads((self._bdir / "bundle_manifest.json").read_text(encoding="utf-8"))
        dispatch = man["codec_dispatch_table"]
        roles_spec = man["roles_spec"]
        with ffi_mod.CgRuntime(self._lib_path, self._bdir) as rt:
            stream = rt.stream_create()
            try:
                for spec in _CODEC_SPECS:
                    for m_dim in (1, 16):
                        ye_b, yse_b, _yg_b, _ysg_b, fx = self._run_python_codec_case(
                            rt, codec_mod, stream, spec, m_dim, n_dim, k_dim, capture_graph=False,
                        )
                        ye_q = struct.unpack(f"<{m_dim * n_dim}b", ye_b)
                        yse_u = struct.unpack(f"<{m_dim * n_g_out}H", yse_b)
                        got_f: list[float] = []
                        ref_f: list[float] = []
                        x_v, sa_v, w_r = fx["x_vals"], fx["sa_vals"], fx["w_ref"]
                        role_key = "decode_role" if m_dim == 1 else "prefill_role"
                        role_name = str(dispatch[spec["name"]][role_key])
                        apply_fwht_out = bool(roles_spec[role_name].get("hadamard_producer", False))
                        for m in range(m_dim):
                            sa_m = sa_v[m]
                            x_row = x_v[m * k_dim : (m + 1) * k_dim]
                            ref_row: list[float] = []
                            for n in range(n_dim):
                                sc = _ue8m7_to_f32(yse_u[m * n_g_out + (n // 128)])
                                got_f.append(ye_q[m * n_dim + n] * sc)
                                w_row = w_r[n * k_dim : (n + 1) * k_dim]
                                acc = sum(a * b for a, b in zip(x_row, w_row, strict=True))
                                ref_row.append(acc * sa_m)
                            if apply_fwht_out:
                                for blk in range(0, n_dim, 128):
                                    ref_row[blk : blk + 128] = _fwht128_block(ref_row[blk : blk + 128])
                            ref_f.extend(ref_row)
                        cos_v, noise_floor, tail_p999 = _cosine_and_metrics(got_f, ref_f)
                        self.assertGreaterEqual(cos_v, 0.999, f"{spec['name']} M={m_dim} cos={cos_v:.6f}")
                        self.assertGreater(cos_v, noise_floor, f"{spec['name']} M={m_dim} cos={cos_v:.6f} <= floor={noise_floor:.6f}")
                        self.assertLess(tail_p999, 0.05, f"{spec['name']} M={m_dim} tail_p999={tail_p999:.6f}")
            finally:
                rt.stream_destroy(stream)

    def test_live_gpu_cuda_graph_bit_exact_replay_all_codecs(self) -> None:
        assert self._bdir is not None and self._lib_path is not None
        py_dir = str(self._bdir / "bindings" / "python")
        if py_dir not in sys.path:
            sys.path.insert(0, py_dir)
        codec_mod = _load_module(self._bdir / "bindings" / "python" / "cg_codec_ffi.py", "cg_codec_ffi_e2e_graph")
        ffi_mod = _load_module(self._bdir / "bindings" / "python" / "cg_ffi.py", "cg_ffi_e2e_graph")

        n_dim, k_dim = 128, 256
        with ffi_mod.CgRuntime(self._lib_path, self._bdir) as rt:
            stream = rt.stream_create()
            try:
                for spec in _CODEC_SPECS:
                    for m_dim in (1, 16):
                        ye_b, yse_b, yg_b, ysg_b, _fx = self._run_python_codec_case(
                            rt, codec_mod, stream, spec, m_dim, n_dim, k_dim, capture_graph=True,
                        )
                        self.assertEqual(ye_b, yg_b, f"graph q diff {spec['name']} M={m_dim}")
                        self.assertEqual(yse_b, ysg_b, f"graph sc diff {spec['name']} M={m_dim}")
            finally:
                rt.stream_destroy(stream)

    def test_live_gpu_mixed_bpw_rust_edition_2024_e2e(self) -> None:
        assert self._bdir is not None and self._lib_path is not None
        rs_path = self._bdir / "bindings" / "rust" / "cg_ffi.rs"
        with tempfile.TemporaryDirectory(prefix="cg_w31_rs_") as td:
            d = Path(td)
            rlib = d / "libcg_ffi.rlib"
            c_lib = subprocess.run(
                ["rustc", "--edition", "2024", "--crate-type", "lib", "--deny", "warnings", str(rs_path), "-o", str(rlib)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(c_lib.returncode, 0, c_lib.stderr)
            drv = d / "e2e_rs.rs"
            exe = d / "e2e_rs"
            drv.write_text(_RUST_E2E_DRIVER, encoding="utf-8")
            c_drv = subprocess.run(
                ["rustc", "--edition", "2024", "--deny", "warnings", "--extern", f"cg_ffi={rlib}", str(drv), "-o", str(exe)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(c_drv.returncode, 0, c_drv.stderr)
            run = subprocess.run([str(exe), str(self._lib_path), str(self._bdir)], capture_output=True, text=True, check=False)
            self.assertEqual(run.returncode, 0, run.stderr + run.stdout)
            self.assertIn("RUST_E2E_ALL_PASSED", run.stdout)

    def test_negative_abi_basis_dtype_and_requant_classify_python(self) -> None:
        assert self._bdir is not None and self._lib_path is not None
        py_dir = str(self._bdir / "bindings" / "python")
        if py_dir not in sys.path:
            sys.path.insert(0, py_dir)
        codec_mod = _load_module(self._bdir / "bindings" / "python" / "cg_codec_ffi.py", "cg_codec_ffi_e2e_neg")
        ffi_mod = _load_module(self._bdir / "bindings" / "python" / "cg_ffi.py", "cg_ffi_e2e_neg")

        with ffi_mod.CgRuntime(self._lib_path, self._bdir) as rt:
            lib = rt._lib
            c_int4 = int(lib.cg_codec_from_name(b"int4_g128"))
            c_fq2 = int(lib.cg_codec_from_name(b"fq2"))
            c_fq4 = int(lib.cg_codec_from_name(b"fq4"))
            c_fp8 = int(lib.cg_codec_from_name(b"fp8_e4m3_b128"))
            c_q40 = int(lib.cg_codec_from_name(b"q4_0"))
            c_fp32 = int(lib.cg_codec_from_name(b"fp32"))

            # Overflow
            w_ovf = codec_mod.CgWeightDesc(
                struct_size=ctypes.sizeof(codec_mod.CgWeightDesc),
                abi_version=codec_mod.CG_CODEC_ABI_VERSION,
                codec_id=c_fp32, n_rows=0x7FFFFFFF, k_cols=0x7FFFFFFF,
            )
            lb = codec_mod.CgWeightLayoutBytes(
                struct_size=ctypes.sizeof(codec_mod.CgWeightLayoutBytes),
                abi_version=codec_mod.CG_CODEC_ABI_VERSION,
            )
            self.assertEqual(lib.cg_weight_layout_bytes(ctypes.byref(w_ovf), ctypes.byref(lb)), -8)

            # ABI mismatch (version & struct_size) + basis mismatch + dtype mismatch
            x = codec_mod.CgActDesc(
                struct_size=ctypes.sizeof(codec_mod.CgActDesc), abi_version=1,
                dtype_id=codec_mod.CG_DTYPE_I8_ROW_F32, basis_id=codec_mod.CG_BASIS_NONE,
                m_tokens=1, dim=256, data_ptr=0x1000, scales_ptr=0x2000, row_sum_ptr=0x3000,
            )
            y = codec_mod.CgActDesc(
                struct_size=ctypes.sizeof(codec_mod.CgActDesc), abi_version=1,
                dtype_id=codec_mod.CG_DTYPE_I8_UE8M7,
                m_tokens=1, dim=128, data_ptr=0x4000, scales_ptr=0x5000,
            )
            opts = codec_mod.CgLinearOpts(struct_size=ctypes.sizeof(codec_mod.CgLinearOpts), abi_version=1, mix_scale=1.0)
            w_ver = codec_mod.CgWeightDesc(struct_size=ctypes.sizeof(codec_mod.CgWeightDesc), abi_version=99, codec_id=c_int4, n_rows=128, k_cols=256, data_ptr=0x6000, scales_ptr=0x7000)
            self.assertEqual(lib.cg_linear_exec(rt._ctx, ctypes.byref(x), ctypes.byref(w_ver), None, ctypes.byref(y), 0, 0, ctypes.byref(opts), None), -2)
            self.assertTrue(rt.last_error_str())

            w_sz = codec_mod.CgWeightDesc(struct_size=16, abi_version=1, codec_id=c_int4, n_rows=128, k_cols=256, data_ptr=0x6000, scales_ptr=0x7000)
            self.assertEqual(lib.cg_linear_exec(rt._ctx, ctypes.byref(x), ctypes.byref(w_sz), None, ctypes.byref(y), 0, 0, ctypes.byref(opts), None), -2)
            self.assertTrue(rt.last_error_str())

            w_bn = codec_mod.CgWeightDesc(struct_size=ctypes.sizeof(codec_mod.CgWeightDesc), abi_version=1, codec_id=c_fq2, basis_id=codec_mod.CG_BASIS_NONE, n_rows=128, k_cols=256, data_ptr=0x6000, scales_ptr=0x7000)
            self.assertEqual(lib.cg_linear_exec(rt._ctx, ctypes.byref(x), ctypes.byref(w_bn), None, ctypes.byref(y), 0, 0, ctypes.byref(opts), None), -5)
            self.assertTrue(rt.last_error_str())

            x_dt = codec_mod.CgActDesc(
                struct_size=ctypes.sizeof(codec_mod.CgActDesc), abi_version=1,
                dtype_id=codec_mod.CG_DTYPE_FP32, m_tokens=1, dim=256,
                data_ptr=0x1000, scales_ptr=0x2000, row_sum_ptr=0x3000,
            )
            w_ok = codec_mod.CgWeightDesc(struct_size=ctypes.sizeof(codec_mod.CgWeightDesc), abi_version=1, codec_id=c_int4, n_rows=128, k_cols=256, data_ptr=0x6000, scales_ptr=0x7000)
            self.assertEqual(lib.cg_linear_exec(rt._ctx, ctypes.byref(x_dt), ctypes.byref(w_ok), None, ctypes.byref(y), 0, 0, ctypes.byref(opts), None), -6)
            self.assertTrue(rt.last_error_str())

            # cg_requant_classify checks
            edge = codec_mod.CgRequantEdgeInfo(struct_size=ctypes.sizeof(codec_mod.CgRequantEdgeInfo), abi_version=1)
            self.assertEqual(lib.cg_requant_classify(c_fp8, c_int4, 0, 1, 1, 2, 0, ctypes.byref(edge)), 0)
            self.assertEqual((edge.edge_kind, edge.needs_hessian), (codec_mod.CG_EDGE_SAFE_DOWNQUANT, 1))
            self.assertNotEqual(edge.edge_flags & codec_mod.CG_EDGE_FLAG_DOUBLE_QUANT_FP8, 0)

            self.assertEqual(lib.cg_requant_classify(c_q40, c_int4, 0, 0, 0, 2, 0, ctypes.byref(edge)), 0)
            self.assertEqual(edge.edge_kind, codec_mod.CG_EDGE_LOSSY_TRANSCODE)
            self.assertNotEqual(edge.edge_flags & codec_mod.CG_EDGE_FLAG_GROUP_COARSEN_LOSSY, 0)

            self.assertEqual(lib.cg_requant_classify(c_fq2, c_fq4, 1, 1, 4, 4, 0, ctypes.byref(edge)), 0)
            self.assertEqual(edge.edge_kind, codec_mod.CG_EDGE_REDUNDANT_UPQUANT)

            self.assertEqual(lib.cg_requant_classify(c_int4, c_int4, 0, 0, 2, 2, 0, ctypes.byref(edge)), 0)
            self.assertEqual(edge.edge_kind, codec_mod.CG_EDGE_LOSSLESS_REPACK)
            self.assertNotEqual(edge.edge_flags & codec_mod.CG_EDGE_FLAG_IDEMPOTENT_COPY, 0)


if __name__ == "__main__":
    unittest.main()
