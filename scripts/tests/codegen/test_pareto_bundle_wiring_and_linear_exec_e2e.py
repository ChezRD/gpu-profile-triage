"""Live GPU E2E proving all Pareto codec families emit into `libcg_runtime.so` and run via `cg_linear_exec`."""
from __future__ import annotations

import ctypes
import random
import shutil
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

SKILL_DIR = Path(__file__).resolve().parents[3]
SCRIPTS_DIR = SKILL_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from gpu_diag_lib.cg_ffi import load_codec_abi_module  # noqa: E402
from gpu_diag_lib.codegen_aqlm_vptq import (  # noqa: E402
    aqlm_vptq_matmul_fp64,
    pack_aqlm_vptq_block,
)
from gpu_diag_lib.codegen_bmf_nanoquant import (  # noqa: E402
    bmf_matmul_fp64,
    pack_bmf_tiles_u32,
)
from gpu_diag_lib.codegen_bundle_build import build_bundle  # noqa: E402
from gpu_diag_lib.codegen_bundle_gate import verify_bundle  # noqa: E402
from gpu_diag_lib.codegen_encode_scalar import ue8m7_to_f32  # noqa: E402
from gpu_diag_lib.codegen_exl3_half import exl3_half_matmul_fp64  # noqa: E402
from gpu_diag_lib.codegen_ik_trellis import (  # noqa: E402
    block_words_for_variant,
    ik_trellis_matmul_fp64,
)
from gpu_diag_lib.codegen_int67_ksplit import (  # noqa: E402
    cosine_sim_fp64,
    decode_peel_mode_fp64,
    dequant_i8_ue8m7_matrix,
    encode_int6_peel_planes_fp64,
    encode_int7_peel_planes_fp64,
    encode_w8_w4_ksplit_fp64,
    matmul_fp64,
    quant_i8_ue8m7_fp64,
)
from gpu_diag_lib.codegen_lattice_e8_leech import (  # noqa: E402
    e8_matmul_fp64,
    leech24_matmul_fp64,
)
from gpu_diag_lib.codegen_multirung import emit_multirung_bundle  # noqa: E402
from gpu_diag_lib.codegen_qtip_trellis import qtip_matmul_fp64  # noqa: E402
from gpu_diag_lib.codegen_svd_residual import svd_residual_linear_fp64  # noqa: E402

_WEIGHT_QUANTS: tuple[str, ...] = (
    "int6_g128_peel",
    "int7_g128_peel",
    "w8_w4_ksplit_6p125b",
    "e8_nestquant_2b",
    "leech24_g24_2b",
    "qtip_hyb_2b",
    "aqlm_2cb_2b",
    "iq2_kt",
    "exl3_half_mcg_2p5b",
    "bmf_nanoquant_1p0b",
)


class _CgGpuSession:
    """Thin ctypes session wrapper over `libcg_runtime.so` for `cg_linear_exec`."""

    def __init__(self, lib_path: Path, bundle_dir: Path) -> None:
        self.abi = load_codec_abi_module()
        self.lib = ctypes.CDLL(str(lib_path))
        self.ctx = ctypes.c_void_p()
        self.stream = ctypes.c_void_p()
        self._allocs: list[int] = []

        self.lib.cg_runtime_open.argtypes = [ctypes.c_int32, ctypes.c_char_p, ctypes.c_char_p, ctypes.POINTER(ctypes.c_void_p)]
        self.lib.cg_runtime_open.restype = ctypes.c_int32
        self.lib.cg_runtime_close.argtypes = [ctypes.c_void_p]
        self.lib.cg_runtime_close.restype = None
        self.lib.cg_runtime_stream_create.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)]
        self.lib.cg_runtime_stream_create.restype = ctypes.c_int32
        self.lib.cg_runtime_stream_destroy.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        self.lib.cg_runtime_stream_destroy.restype = ctypes.c_int32
        self.lib.cg_runtime_stream_sync.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        self.lib.cg_runtime_stream_sync.restype = ctypes.c_int32
        self.lib.cg_runtime_alloc.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.POINTER(ctypes.c_uint64)]
        self.lib.cg_runtime_alloc.restype = ctypes.c_int32
        self.lib.cg_runtime_free.argtypes = [ctypes.c_void_p, ctypes.c_uint64]
        self.lib.cg_runtime_free.restype = ctypes.c_int32
        self.lib.cg_runtime_memcpy_h2d.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_uint64]
        self.lib.cg_runtime_memcpy_h2d.restype = ctypes.c_int32
        self.lib.cg_runtime_memcpy_d2h.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64]
        self.lib.cg_runtime_memcpy_d2h.restype = ctypes.c_int32
        self.lib.cg_runtime_memset_zero.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64]
        self.lib.cg_runtime_memset_zero.restype = ctypes.c_int32
        self.lib.cg_last_error_str.argtypes = [ctypes.c_void_p]
        self.lib.cg_last_error_str.restype = ctypes.c_char_p
        self.lib.cg_codec_from_name.argtypes = [ctypes.c_char_p]
        self.lib.cg_codec_from_name.restype = ctypes.c_uint32
        self.lib.cg_linear_exec.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(self.abi.CgActDesc),
            ctypes.POINTER(self.abi.CgWeightDesc),
            ctypes.POINTER(self.abi.CgActDesc),
            ctypes.POINTER(self.abi.CgActDesc),
            ctypes.c_uint64,
            ctypes.c_uint64,
            ctypes.POINTER(self.abi.CgLinearOpts),
            ctypes.c_void_p,
        ]
        self.lib.cg_linear_exec.restype = ctypes.c_int32

        rc = self.lib.cg_runtime_open(0, str(bundle_dir).encode("utf-8"), None, ctypes.byref(self.ctx))
        if rc != 0 or not self.ctx:
            raise RuntimeError(f"cg_runtime_open failed rc={rc}: {self.last_error()}")
        rc = self.lib.cg_runtime_stream_create(self.ctx, ctypes.byref(self.stream))
        if rc != 0 or not self.stream:
            raise RuntimeError(f"cg_runtime_stream_create failed rc={rc}: {self.last_error()}")

    def last_error(self) -> str:
        raw = self.lib.cg_last_error_str(self.ctx)
        return raw.decode("utf-8", errors="replace") if raw else ""

    def codec_id(self, name: str) -> int:
        return int(self.lib.cg_codec_from_name(name.encode("utf-8")))

    def alloc(self, nbytes: int) -> int:
        ptr = ctypes.c_uint64(0)
        rc = self.lib.cg_runtime_alloc(self.ctx, max(nbytes, 16), ctypes.byref(ptr))
        if rc != 0 or ptr.value == 0:
            raise RuntimeError(f"cg_runtime_alloc({nbytes}) failed rc={rc}: {self.last_error()}")
        self._allocs.append(ptr.value)
        return int(ptr.value)

    def upload(self, data: bytes) -> int:
        ptr = self.alloc(len(data))
        buf = ctypes.create_string_buffer(data, len(data))
        rc = self.lib.cg_runtime_memcpy_h2d(self.ctx, ptr, ctypes.addressof(buf), len(data))
        if rc != 0:
            raise RuntimeError(f"cg_runtime_memcpy_h2d failed rc={rc}: {self.last_error()}")
        return ptr

    def alloc_zero(self, nbytes: int) -> int:
        ptr = self.alloc(nbytes)
        rc = self.lib.cg_runtime_memset_zero(self.ctx, ptr, max(nbytes, 16))
        if rc != 0:
            raise RuntimeError(f"cg_runtime_memset_zero failed rc={rc}: {self.last_error()}")
        return ptr

    def download(self, ptr: int, nbytes: int) -> bytes:
        buf = ctypes.create_string_buffer(nbytes)
        rc = self.lib.cg_runtime_memcpy_d2h(self.ctx, ctypes.addressof(buf), ptr, nbytes)
        if rc != 0:
            raise RuntimeError(f"cg_runtime_memcpy_d2h failed rc={rc}: {self.last_error()}")
        return buf.raw

    def exec_linear(
        self,
        x_d: Any,
        w_d: Any,
        y_d: Any,
        *,
        scratch_ptr: int = 0,
        scratch_bytes: int = 0,
        mix_scale: float = 1.0,
    ) -> None:
        opts = self.abi.CgLinearOpts(
            struct_size=ctypes.sizeof(self.abi.CgLinearOpts),
            abi_version=self.abi.CG_CODEC_ABI_VERSION,
            mix_scale=float(mix_scale),
        )
        rc = self.lib.cg_linear_exec(
            self.ctx,
            ctypes.byref(x_d),
            ctypes.byref(w_d),
            None,
            ctypes.byref(y_d),
            scratch_ptr,
            scratch_bytes,
            ctypes.byref(opts),
            self.stream,
        )
        if rc != 0:
            raise RuntimeError(f"cg_linear_exec failed rc={rc}: {self.last_error()}")
        s_rc = self.lib.cg_runtime_stream_sync(self.ctx, self.stream)
        if s_rc != 0:
            raise RuntimeError(f"cg_runtime_stream_sync failed rc={s_rc}: {self.last_error()}")

    def close(self) -> None:
        for p in reversed(self._allocs):
            self.lib.cg_runtime_free(self.ctx, p)
        self._allocs.clear()
        if self.stream:
            self.lib.cg_runtime_stream_destroy(self.ctx, self.stream)
            self.stream = ctypes.c_void_p()
        if self.ctx:
            self.lib.cg_runtime_close(self.ctx)
            self.ctx = ctypes.c_void_p()


def _flatten(mat: list[list[float]]) -> list[float]:
    return [v for row in mat for v in row]


def _pack_i8_rows(rows: list[list[int]]) -> bytes:
    flat = [v for row in rows for v in row]
    return struct.pack(f"<{len(flat)}b", *flat)


def _pack_f32(vals: list[float]) -> bytes:
    return struct.pack(f"<{len(vals)}f", *vals)


def _pack_u16(vals: list[int]) -> bytes:
    return struct.pack(f"<{len(vals)}H", *vals)


def _pack_u32(vals: list[int]) -> bytes:
    return struct.pack(f"<{len(vals)}I", *[v & 0xFFFFFFFF for v in vals])


def _pack_i32(vals: list[int]) -> bytes:
    return struct.pack(f"<{len(vals)}i", *vals)


def _pack_u64(vals: list[int]) -> bytes:
    return struct.pack(f"<{len(vals)}Q", *[v & 0xFFFFFFFFFFFFFFFF for v in vals])


class TestParetoBundleWiringAndLinearExecE2E(unittest.TestCase):
    """Build one heterogeneous r2b_ada runtime bundle and run all 8 Pareto codec families live."""

    def test_all_pareto_families_bundle_build_and_cg_linear_exec_parity(self) -> None:
        if not shutil.which("nvcc") or not shutil.which("cmake"):
            self.skipTest("nvcc/cmake not found")

        rng = random.Random(20260419)
        with tempfile.TemporaryDirectory(prefix="cg_pareto_wiring_e2e_") as td:
            bdir = Path(td) / "bundle"
            emit_multirung_bundle(
                profile="llm_dense",
                rungs="r2b_ada",
                out_dir=bdir,
                fusion_level="L0",
                weight_quants=list(_WEIGHT_QUANTS),
                verify=False,
            )
            bres = build_bundle(bdir, rungs="r2b_ada", build_runtime=True, prefer_docker_modern=False, timeout_secs=300)
            self.assertTrue(bres.get("passed"), f"build_bundle failed: {bres}")
            vres = verify_bundle(bdir, strict=False, check_fatbins=True, target_rung="r2b_ada")
            self.assertTrue(vres.get("passed"), f"verify_bundle failed: {vres}")

            so_list = list(bdir.rglob("libcg_runtime.so"))
            self.assertTrue(so_list, f"Missing libcg_runtime.so under {bdir}")
            lib_path = so_list[0]

            sess = _CgGpuSession(lib_path, bdir)
            try:
                abi = sess.abi
                n_dim = 128
                # K=384 is divisible by 128 (g128), 256? No, use K=768 = lcm(128, 256, 96, 24, 32, 16) = 768!
                k_dim = 768
                d_scratch = sess.alloc_zero(4 * 1024 * 1024)

                def _make_act_x(m: int, dtype_id: int, basis_id: int, data_ptr: int, scales_ptr: int) -> Any:
                    return abi.CgActDesc(
                        struct_size=ctypes.sizeof(abi.CgActDesc),
                        abi_version=abi.CG_CODEC_ABI_VERSION,
                        dtype_id=dtype_id,
                        basis_id=basis_id,
                        m_tokens=m,
                        dim=k_dim,
                        data_ptr=data_ptr,
                        scales_ptr=scales_ptr,
                    )

                def _make_act_y(m: int, yq_ptr: int, ysc_ptr: int) -> Any:
                    return abi.CgActDesc(
                        struct_size=ctypes.sizeof(abi.CgActDesc),
                        abi_version=abi.CG_CODEC_ABI_VERSION,
                        dtype_id=abi.CG_DTYPE_I8_UE8M7,
                        basis_id=abi.CG_BASIS_NONE,
                        m_tokens=m,
                        dim=n_dim,
                        data_ptr=yq_ptr,
                        scales_ptr=ysc_ptr,
                    )

                def _check_ue8m7_output(label: str, m: int, dyq: int, dysc: int, ref_rows: list[list[float]], min_cos: float = 0.998) -> None:
                    yq_bytes = sess.download(dyq, m * n_dim)
                    ysc_u16 = list(struct.unpack(f"<{m * (n_dim // 128)}H", sess.download(dysc, m * (n_dim // 128) * 2)))
                    got = dequant_i8_ue8m7_matrix(yq_bytes, ysc_u16, m, n_dim)
                    cos_v = cosine_sim_fp64(_flatten(ref_rows), _flatten(got))
                    self.assertGreaterEqual(cos_v, min_cos, f"{label}: cos={cos_v:.6f} < {min_cos}")

                # Shared activations for M=1 and M=16 (both i8_ue8m7 and i8_row_f32 forms).
                x_f_by_m: dict[int, list[list[float]]] = {}
                x_ue_q: dict[int, tuple[int, int, list[list[float]]]] = {}
                x_row_i8: dict[int, tuple[int, int, list[list[int]], list[float]]] = {}
                for m in (1, 16):
                    x_f = [[rng.uniform(-1.0, 1.0) for _ in range(k_dim)] for _ in range(m)]
                    x_f_by_m[m] = x_f
                    xq_u, xsc_u, xdec_u = quant_i8_ue8m7_fp64(x_f)
                    x_ue_q[m] = (sess.upload(_pack_i8_rows(xq_u)), sess.upload(_pack_u16(xsc_u)), xdec_u)
                    xr_i8 = [[rng.randint(-96, 96) for _ in range(k_dim)] for _ in range(m)]
                    xr_sc = [rng.uniform(0.01, 0.05) for _ in range(m)]
                    x_row_i8[m] = (sess.upload(_pack_i8_rows(xr_i8)), sess.upload(_pack_f32(xr_sc)), xr_i8, xr_sc)

                w_f = [[rng.uniform(-0.8, 0.8) for _ in range(k_dim)] for _ in range(n_dim)]

                # 1. int6_g128_peel (M=1 decode + M=16 prefill)
                hi6, lo2_6, sc6 = encode_int6_peel_planes_fp64(w_f)
                w6_dec = decode_peel_mode_fp64(hi6, lo2_6, b"", sc6, n_dim, k_dim, 6)
                w6_desc = abi.CgWeightDesc(
                    struct_size=ctypes.sizeof(abi.CgWeightDesc),
                    abi_version=abi.CG_CODEC_ABI_VERSION,
                    codec_id=sess.codec_id("int6_g128_peel"),
                    basis_id=abi.CG_BASIS_NONE,
                    n_rows=n_dim,
                    k_cols=k_dim,
                    data_ptr=sess.upload(hi6),
                    aux_ptr=sess.upload(lo2_6),
                    scales_ptr=sess.upload(_pack_u16(sc6)),
                )
                for m in (1, 16):
                    dx, dxsc, xdec = x_ue_q[m]
                    dyq, dysc = sess.alloc_zero(m * n_dim), sess.alloc_zero(m * (n_dim // 128) * 2)
                    sess.exec_linear(_make_act_x(m, abi.CG_DTYPE_I8_UE8M7, abi.CG_BASIS_NONE, dx, dxsc), w6_desc, _make_act_y(m, dyq, dysc))
                    _check_ue8m7_output(f"int6_g128_peel M={m}", m, dyq, dysc, matmul_fp64(xdec, w6_dec))

                # 1b. int6_g128_peel + SVD residual rank=32 (M=1 and M=16)
                svd_r = 32
                u_i8 = [[rng.randint(-90, 90) for _ in range(svd_r)] for _ in range(n_dim)]
                u_sc = [rng.uniform(0.005, 0.02) for _ in range(n_dim)]
                v_i8 = [[rng.randint(-90, 90) for _ in range(k_dim)] for _ in range(svd_r)]
                v_sc = [rng.uniform(0.005, 0.02) for _ in range(svd_r)]
                u_f = [[u_i8[n][t] * u_sc[n] for t in range(svd_r)] for n in range(n_dim)]
                v_f = [[v_i8[t][k] * v_sc[t] for k in range(k_dim)] for t in range(svd_r)]
                w6_svd = abi.CgWeightDesc(
                    struct_size=ctypes.sizeof(abi.CgWeightDesc),
                    abi_version=abi.CG_CODEC_ABI_VERSION,
                    codec_id=w6_desc.codec_id,
                    basis_id=abi.CG_BASIS_NONE,
                    n_rows=n_dim,
                    k_cols=k_dim,
                    data_ptr=w6_desc.data_ptr,
                    aux_ptr=w6_desc.aux_ptr,
                    scales_ptr=w6_desc.scales_ptr,
                    svd_rank=svd_r,
                    svd_u_ptr=sess.upload(_pack_i8_rows(u_i8)),
                    svd_v_ptr=sess.upload(_pack_i8_rows(v_i8)),
                    svd_u_scales_ptr=sess.upload(_pack_f32(u_sc)),
                    svd_v_scales_ptr=sess.upload(_pack_f32(v_sc)),
                )
                for m in (1, 16):
                    dx, dxsc, xdec = x_ue_q[m]
                    dyq, dysc = sess.alloc_zero(m * n_dim), sess.alloc_zero(m * (n_dim // 128) * 2)
                    sess.exec_linear(
                        _make_act_x(m, abi.CG_DTYPE_I8_UE8M7, abi.CG_BASIS_NONE, dx, dxsc),
                        w6_svd,
                        _make_act_y(m, dyq, dysc),
                        scratch_ptr=d_scratch,
                        scratch_bytes=4 * 1024 * 1024,
                        mix_scale=0.5,
                    )
                    ref_svd = svd_residual_linear_fp64(xdec, matmul_fp64(xdec, w6_dec), u_f, v_f, mix_scale=0.5)
                    _check_ue8m7_output(f"int6_g128_peel+svd32 M={m}", m, dyq, dysc, ref_svd, min_cos=0.995)

                # 2. int7_g128_peel (M=1 decode + M=16 prefill, testing contiguous aux=[lo2|lo1] with lut_ptr=0)
                hi7, lo2_7, lo1_7, sc7 = encode_int7_peel_planes_fp64(w_f)
                w7_dec = decode_peel_mode_fp64(hi7, lo2_7, lo1_7, sc7, n_dim, k_dim, 7)
                w7_desc = abi.CgWeightDesc(
                    struct_size=ctypes.sizeof(abi.CgWeightDesc),
                    abi_version=abi.CG_CODEC_ABI_VERSION,
                    codec_id=sess.codec_id("int7_g128_peel"),
                    basis_id=abi.CG_BASIS_NONE,
                    n_rows=n_dim,
                    k_cols=k_dim,
                    data_ptr=sess.upload(hi7),
                    aux_ptr=sess.upload(lo2_7 + lo1_7),
                    scales_ptr=sess.upload(_pack_u16(sc7)),
                )
                for m in (1, 16):
                    dx, dxsc, xdec = x_ue_q[m]
                    dyq, dysc = sess.alloc_zero(m * n_dim), sess.alloc_zero(m * (n_dim // 128) * 2)
                    sess.exec_linear(_make_act_x(m, abi.CG_DTYPE_I8_UE8M7, abi.CG_BASIS_NONE, dx, dxsc), w7_desc, _make_act_y(m, dyq, dysc))
                    _check_ue8m7_output(f"int7_g128_peel M={m}", m, dyq, dysc, matmul_fp64(xdec, w7_dec))

                # 3. w8_w4_ksplit_6p125b (M=1 decode + M=16 prefill)
                k_split = k_dim // 2
                w8_b, w8_sc, w4_b, w4_sc, w_ks_dec = encode_w8_w4_ksplit_fp64(w_f, k_split)
                wks_desc = abi.CgWeightDesc(
                    struct_size=ctypes.sizeof(abi.CgWeightDesc),
                    abi_version=abi.CG_CODEC_ABI_VERSION,
                    codec_id=sess.codec_id("w8_w4_ksplit_6p125b"),
                    basis_id=abi.CG_BASIS_PERM_K_SORT,
                    n_rows=n_dim,
                    k_cols=k_dim,
                    k_split=k_split,
                    data_ptr=sess.upload(w8_b),
                    scales_ptr=sess.upload(_pack_u16(w8_sc)),
                    aux_ptr=sess.upload(w4_b),
                    lut_ptr=sess.upload(_pack_u16(w4_sc)),
                )
                for m in (1, 16):
                    dx, dxsc, xdec = x_ue_q[m]
                    dyq, dysc = sess.alloc_zero(m * n_dim), sess.alloc_zero(m * (n_dim // 128) * 2)
                    sess.exec_linear(
                        _make_act_x(m, abi.CG_DTYPE_I8_UE8M7, abi.CG_BASIS_PERM_K_SORT, dx, dxsc),
                        wks_desc,
                        _make_act_y(m, dyq, dysc),
                    )
                    _check_ue8m7_output(f"w8_w4_ksplit_6p125b M={m}", m, dyq, dysc, matmul_fp64(xdec, w_ks_dec))

                row_sc = [rng.uniform(0.01, 0.05) for _ in range(n_dim)]
                d_row_sc = sess.upload(_pack_f32(row_sc))

                # 4. e8_nestquant_2b (M=1 + M=16)
                e8_rows = [
                    [rng.getrandbits(16) for _ in range(k_dim // 8)]
                    for _ in range(n_dim)
                ]
                e8_flat = [v for row in e8_rows for v in row]
                e8_desc = abi.CgWeightDesc(
                    struct_size=ctypes.sizeof(abi.CgWeightDesc),
                    abi_version=abi.CG_CODEC_ABI_VERSION,
                    codec_id=sess.codec_id("e8_nestquant_2b"),
                    basis_id=abi.CG_BASIS_FWHT_128,
                    n_rows=n_dim,
                    k_cols=k_dim,
                    data_ptr=sess.upload(_pack_u32(e8_flat)),
                    scales_ptr=d_row_sc,
                )
                for m in (1, 16):
                    dx, dxsc, xr_i8, xr_sc = x_row_i8[m]
                    dyq, dysc = sess.alloc_zero(m * n_dim), sess.alloc_zero(m * (n_dim // 128) * 2)
                    sess.exec_linear(_make_act_x(m, abi.CG_DTYPE_I8_ROW_F32, abi.CG_BASIS_FWHT_128, dx, dxsc), e8_desc, _make_act_y(m, dyq, dysc))
                    _check_ue8m7_output(f"e8_nestquant_2b M={m}", m, dyq, dysc, e8_matmul_fp64(e8_rows, row_sc, xr_i8, xr_sc, 2))

                # 5. leech24_g24_2b (M=1 + M=16)
                l24_rows = [
                    [rng.getrandbits(48) for _ in range(k_dim // 24)]
                    for _ in range(n_dim)
                ]
                l24_flat = [v for row in l24_rows for v in row]
                l24_desc = abi.CgWeightDesc(
                    struct_size=ctypes.sizeof(abi.CgWeightDesc),
                    abi_version=abi.CG_CODEC_ABI_VERSION,
                    codec_id=sess.codec_id("leech24_g24_2b"),
                    basis_id=abi.CG_BASIS_FWHT_128,
                    n_rows=n_dim,
                    k_cols=k_dim,
                    data_ptr=sess.upload(_pack_u64(l24_flat)),
                    scales_ptr=d_row_sc,
                )
                for m in (1, 16):
                    dx, dxsc, xr_i8, xr_sc = x_row_i8[m]
                    dyq, dysc = sess.alloc_zero(m * n_dim), sess.alloc_zero(m * (n_dim // 128) * 2)
                    sess.exec_linear(_make_act_x(m, abi.CG_DTYPE_I8_ROW_F32, abi.CG_BASIS_FWHT_128, dx, dxsc), l24_desc, _make_act_y(m, dyq, dysc))
                    _check_ue8m7_output(f"leech24_g24_2b M={m}", m, dyq, dysc, leech24_matmul_fp64(l24_rows, row_sc, xr_i8, xr_sc))

                # 6. qtip_hyb_2b (M=1 + M=16)
                qtip_words = [rng.getrandbits(32) for _ in range((n_dim // 16) * (k_dim // 16) * 16)]
                qtip_desc = abi.CgWeightDesc(
                    struct_size=ctypes.sizeof(abi.CgWeightDesc),
                    abi_version=abi.CG_CODEC_ABI_VERSION,
                    codec_id=sess.codec_id("qtip_hyb_2b"),
                    basis_id=abi.CG_BASIS_FWHT_128,
                    n_rows=n_dim,
                    k_cols=k_dim,
                    data_ptr=sess.upload(_pack_u32(qtip_words)),
                    scales_ptr=d_row_sc,
                )
                for m in (1, 16):
                    dx, dxsc, xr_i8, xr_sc = x_row_i8[m]
                    dyq, dysc = sess.alloc_zero(m * n_dim), sess.alloc_zero(m * (n_dim // 128) * 2)
                    sess.exec_linear(_make_act_x(m, abi.CG_DTYPE_I8_ROW_F32, abi.CG_BASIS_FWHT_128, dx, dxsc), qtip_desc, _make_act_y(m, dyq, dysc))
                    ref = qtip_matmul_fp64(qtip_words, row_sc, xr_i8, xr_sc, n_dim=n_dim, k_dim=k_dim, family=0, bpw=2)
                    _check_ue8m7_output(f"qtip_hyb_2b M={m}", m, dyq, dysc, ref)

                # 7. aqlm_2cb_2b (M=1 + M=16)
                cb0 = [
                    struct.unpack("<i", struct.pack("<4b", *(rng.randint(-40, 40) for _ in range(4))))[0]
                    for _ in range(256)
                ]
                cb1 = [
                    struct.unpack("<i", struct.pack("<4b", *(rng.randint(-40, 40) for _ in range(4))))[0]
                    for _ in range(256)
                ]
                aqlm_words: list[int] = []
                for _ in range(n_dim * (k_dim // 128)):
                    aqlm_words.extend(pack_aqlm_vptq_block([rng.getrandbits(16) for _ in range(16)], 1))
                aqlm_desc = abi.CgWeightDesc(
                    struct_size=ctypes.sizeof(abi.CgWeightDesc),
                    abi_version=abi.CG_CODEC_ABI_VERSION,
                    codec_id=sess.codec_id("aqlm_2cb_2b"),
                    basis_id=abi.CG_BASIS_NONE,
                    n_rows=n_dim,
                    k_cols=k_dim,
                    cb_entries=8,
                    data_ptr=sess.upload(_pack_u32(aqlm_words)),
                    aux_ptr=sess.upload(_pack_i32(cb0 + cb1)),
                    scales_ptr=d_row_sc,
                )
                for m in (1, 16):
                    dx, dxsc, xr_i8, xr_sc = x_row_i8[m]
                    dyq, dysc = sess.alloc_zero(m * n_dim), sess.alloc_zero(m * (n_dim // 128) * 2)
                    sess.exec_linear(_make_act_x(m, abi.CG_DTYPE_I8_ROW_F32, abi.CG_BASIS_NONE, dx, dxsc), aqlm_desc, _make_act_y(m, dyq, dysc))
                    ref = aqlm_vptq_matmul_fp64(aqlm_words, cb0, cb1, row_sc, xr_i8, xr_sc, n_dim=n_dim, k_dim=k_dim, k_mode=0, k_rate=1)
                    _check_ue8m7_output(f"aqlm_2cb_2b M={m}", m, dyq, dysc, ref)

                # 8. iq2_kt (M=1 + M=16)
                ik_words = [rng.getrandbits(32) for _ in range(n_dim * (k_dim // 256) * block_words_for_variant(1))]
                ik_desc = abi.CgWeightDesc(
                    struct_size=ctypes.sizeof(abi.CgWeightDesc),
                    abi_version=abi.CG_CODEC_ABI_VERSION,
                    codec_id=sess.codec_id("iq2_kt"),
                    basis_id=abi.CG_BASIS_FWHT_128,
                    n_rows=n_dim,
                    k_cols=k_dim,
                    data_ptr=sess.upload(_pack_u32(ik_words)),
                    scales_ptr=d_row_sc,
                )
                for m in (1, 16):
                    dx, dxsc, xr_i8, xr_sc = x_row_i8[m]
                    dyq, dysc = sess.alloc_zero(m * n_dim), sess.alloc_zero(m * (n_dim // 128) * 2)
                    sess.exec_linear(_make_act_x(m, abi.CG_DTYPE_I8_ROW_F32, abi.CG_BASIS_FWHT_128, dx, dxsc), ik_desc, _make_act_y(m, dyq, dysc))
                    ref = ik_trellis_matmul_fp64(ik_words, row_sc, xr_i8, xr_sc, m, n_dim, k_dim, 1)
                    _check_ue8m7_output(f"iq2_kt M={m}", m, dyq, dysc, ref)

                # 9. exl3_half_mcg_2p5b (cb=1, two_k=5; M=1 + M=16)
                row_stride = (k_dim // 16) * 5
                exl_bytes = bytes(rng.getrandbits(8) for _ in range(n_dim * row_stride))
                exl_desc = abi.CgWeightDesc(
                    struct_size=ctypes.sizeof(abi.CgWeightDesc),
                    abi_version=abi.CG_CODEC_ABI_VERSION,
                    codec_id=sess.codec_id("exl3_half_mcg_2p5b"),
                    basis_id=abi.CG_BASIS_FWHT_128,
                    n_rows=n_dim,
                    k_cols=k_dim,
                    data_ptr=sess.upload(exl_bytes),
                    scales_ptr=d_row_sc,
                )
                for m in (1, 16):
                    dx, dxsc, xr_i8, xr_sc = x_row_i8[m]
                    dyq, dysc = sess.alloc_zero(m * n_dim), sess.alloc_zero(m * (n_dim // 128) * 2)
                    sess.exec_linear(_make_act_x(m, abi.CG_DTYPE_I8_ROW_F32, abi.CG_BASIS_FWHT_128, dx, dxsc), exl_desc, _make_act_y(m, dyq, dysc))
                    ref = exl3_half_matmul_fp64(exl_bytes, row_sc, xr_i8, xr_sc, n_dim, k_dim, row_stride, cb=1, two_k=5)
                    _check_ue8m7_output(f"exl3_half_mcg_2p5b M={m}", m, dyq, dysc, ref)

                # 10. bmf_nanoquant_1p0b (tile_rows=16, rank=4; M=1 + M=16)
                tile_rows, bmf_rank = 16, 4
                n_tiles = n_dim // tile_rows
                u_tiles = [[[1.0 if rng.getrandbits(1) else -1.0 for _ in range(bmf_rank)] for _ in range(tile_rows)] for _ in range(n_tiles)]
                v_tiles = [[[1.0 if rng.getrandbits(1) else -1.0 for _ in range(k_dim)] for _ in range(bmf_rank)] for _ in range(n_tiles)]
                alphas = [rng.uniform(0.01, 0.05) for _ in range(n_tiles)]
                u_bits, v_bits = pack_bmf_tiles_u32(u_tiles, v_tiles, tile_rows=tile_rows, k_cols=k_dim, rank=bmf_rank)
                bmf_desc = abi.CgWeightDesc(
                    struct_size=ctypes.sizeof(abi.CgWeightDesc),
                    abi_version=abi.CG_CODEC_ABI_VERSION,
                    codec_id=sess.codec_id("bmf_nanoquant_1p0b"),
                    basis_id=abi.CG_BASIS_NONE,
                    group_size=tile_rows,
                    bmf_rank=bmf_rank,
                    n_rows=n_dim,
                    k_cols=k_dim,
                    data_ptr=sess.upload(_pack_u32(u_bits)),
                    aux_ptr=sess.upload(_pack_u32(v_bits)),
                    scales_ptr=sess.upload(_pack_f32(alphas)),
                )
                for m in (1, 16):
                    dx, dxsc, xr_i8, xr_sc = x_row_i8[m]
                    dyq, dysc = sess.alloc_zero(m * n_dim), sess.alloc_zero(m * 2)
                    sess.exec_linear(
                        _make_act_x(m, abi.CG_DTYPE_I8_ROW_F32, abi.CG_BASIS_NONE, dx, dxsc),
                        bmf_desc,
                        _make_act_y(m, dyq, dysc),
                        scratch_ptr=d_scratch,
                        scratch_bytes=4 * 1024 * 1024,
                    )
                    _, ref_f, _, _ = bmf_matmul_fp64(u_bits, v_bits, alphas, xr_i8, xr_sc, n_out=n_dim, k_cols=k_dim, tile_rows=tile_rows, rank=bmf_rank)
                    yq_bytes = sess.download(dyq, m * n_dim)
                    ysc_u16 = list(struct.unpack(f"<{m}H", sess.download(dysc, m * 2)))
                    got = [
                        [struct.unpack_from("<b", yq_bytes, r * n_dim + c)[0] * ue8m7_to_f32(ysc_u16[r]) for c in range(n_dim)]
                        for r in range(m)
                    ]
                    cos_v = cosine_sim_fp64(_flatten(ref_f), _flatten(got))
                    self.assertGreaterEqual(cos_v, 0.998, f"bmf_nanoquant_1p0b M={m}: cos={cos_v:.6f} < 0.998")
            finally:
                sess.close()


if __name__ == "__main__":
    unittest.main()
