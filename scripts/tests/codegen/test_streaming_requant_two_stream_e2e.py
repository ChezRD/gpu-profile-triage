"""Live RTX 4060 Ti 2-stream streaming requant + Rust 2024 & Python cg_linear_exec E2E suite."""
from __future__ import annotations

import ctypes
import importlib.util
import json
import math
import re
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

from gpu_diag_lib.codegen_basis_xform import render_basis_xform_cu  # noqa: E402
from gpu_diag_lib.codegen_bundle_build import build_bundle  # noqa: E402
from gpu_diag_lib.codegen_bundle_gate import verify_bundle  # noqa: E402
from gpu_diag_lib.codegen_encode_scalar import render_encode_scalar_cu  # noqa: E402
from gpu_diag_lib.codegen_multirung import emit_multirung_bundle  # noqa: E402
from gpu_diag_lib.codegen_requant_stats import (  # noqa: E402
    finalize_requant_stats_host,
    render_requant_stats_cu,
)
from gpu_diag_lib.codegen_svd_keeper import render_svd_keeper_cu  # noqa: E402
from gpu_diag_lib.codegen_tool import run_codegen  # noqa: E402
from gpu_diag_lib.codegen_trellis_encode import (  # noqa: E402
    load_fitq2_descriptors,
    render_trellis_encode_cu,
)
from gpu_diag_lib.cuda_caps import probe_live_cuda_device  # noqa: E402
from gpu_diag_lib.ptxas_tool import nvcc_arch_flags  # noqa: E402

_DRIVER_CU = (Path(__file__).resolve().parent / "fixtures" / "streaming_requant_driver.cu").read_text(encoding="utf-8")

_BASIS_WRAP = r"""
extern "C" __global__ __launch_bounds__(128) void k_basis_fwht128_wrap(
    const float* in_slab, const float* signs, float* out_slab, int row_offset, int slab_rows, int k_cols, int is_inverse
) { gpu_triage_cg::basis_fwht128_slab_impl<128>(in_slab, signs, out_slab, row_offset, slab_rows, k_cols, is_inverse); }
"""

_ENC_WRAP = r"""
extern "C" void launch_enc_nvfp4(const float* src, uint32_t* dst, float ts, int u46, uint32_t* wins, int ro, int sr, int kc, cudaStream_t st) {
    gpu_triage_cg::k_quant_encode_nvfp4<128><<<sr, 128, 0, st>>>(src, dst, ts, u46, wins, ro, sr, kc);
}
extern "C" void launch_enc_shq(const float* src, uint32_t* dst, float* rc, float ts, int u46, int mir, int ro, int sr, int kc, cudaStream_t st) {
    gpu_triage_cg::k_quant_encode_shq<128><<<sr, 128, 0, st>>>(src, dst, rc, ts, u46, mir, ro, sr, kc);
}
extern "C" void launch_enc_int4_g128(const float* src, uint32_t* dst, float* sc, float* zp, int asym, int pres, int ro, int sr, int kc, cudaStream_t st) {
    gpu_triage_cg::k_quant_encode_int4_g128<128><<<sr, 128, 0, st>>>(src, dst, sc, zp, asym, pres, ro, sr, kc);
}
"""

_STATS_WRAP_P1 = r"""
extern "C" __global__ __launch_bounds__(128) void k_stats_p1_wrap(
    const float* ref_slab, float* row_amax, gpu_triage_cg::RequantPass1Stats* out_stats, int row_offset, int slab_rows, int k_cols
) { gpu_triage_cg::requant_stats_pass1_amax_impl<128>(ref_slab, row_amax, out_stats, row_offset, slab_rows, k_cols); }
"""

_STATS_WRAP_EV = r"""
extern "C" __global__ __launch_bounds__(128) void k_stats_ev_wrap(
    const float* ref_slab, const float* quant_slab, const float* imatrix_diag, const float* row_tr,
    gpu_triage_cg::RequantStatsAccum* accum, float* tail_buf, unsigned int tail_cap, float tail_thresh, int row_offset, int slab_rows, int k_cols
) { gpu_triage_cg::requant_stats_eval_slab_impl<128>(ref_slab, quant_slab, imatrix_diag, row_tr, accum, tail_buf, tail_cap, tail_thresh, row_offset, slab_rows, k_cols); }
"""

_RUST_LINEAR_DRIVER = (Path(__file__).resolve().parent / "fixtures" / "streaming_requant_linear_driver.rs").read_text(encoding="utf-8")


def _sm64(state: int) -> tuple[int, int]:
    state = (state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = ((state ^ (state >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return state, (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF


def _g_f(state: int) -> tuple[int, float]:
    acc = 0.0
    for _ in range(6):
        state, u = _sm64(state)
        acc += ((u & 0xFFFFFF) / 16777216.0) * 2.0 - 1.0
    return state, acc * 0.70710678


def _ue8m7_to_f32(v: int) -> float:
    return struct.unpack("<f", struct.pack("<I", (v & 0xFFFF) << 16))[0]


def _f32_to_e4m3_byte(val: float) -> int:
    sign, a, best_c, best_d = (0x80 if val < 0.0 else 0x00), min(abs(val), 448.0), 0, min(abs(val), 448.0)
    for c in range(1, 127):
        e, m = (c >> 3) & 0xF, c & 7
        dec = math.ldexp(float(m), -9) if e == 0 else math.ldexp(1.0 + m * 0.125, e - 7)
        d = abs(a - dec)
        if d < best_d:
            best_d, best_c = d, c
    return sign | best_c


def _fwht128_block(vals: list[float]) -> list[float]:
    buf, step = list(vals), 1
    while step < 128:
        for i in range(0, 128, step * 2):
            for j in range(step):
                buf[i + j], buf[i + j + step] = buf[i + j] + buf[i + j + step], buf[i + j] - buf[i + j + step]
        step *= 2
    inv = 1.0 / math.sqrt(128.0)
    return [v * inv for v in buf]


def _cosine_metrics(got: list[float], ref: list[float]) -> tuple[float, float, float]:
    def _cos(a: list[float], b: list[float]) -> float:
        na, nb = sum(x * x for x in a), sum(y * y for y in b)
        return sum(x * y for x, y in zip(a, b, strict=True)) / math.sqrt(na * nb) if na > 0.0 and nb > 0.0 else 0.0

    mid = len(ref) // 2
    denom = max(math.sqrt(sum(v * v for v in ref) / max(1, len(ref))), 1e-6)
    ratios = sorted(abs(g - r) / denom for g, r in zip(got, ref, strict=True))
    return _cos(got, ref), (abs(_cos(ref[:mid], ref[mid:])) if mid > 0 else 0.0), ratios[min(len(ratios) - 1, int(0.999 * len(ratios)))]


def _stats_summary(raw: dict[str, Any]) -> dict[str, float]:
    fin = finalize_requant_stats_host(dict(raw))
    return {k: float(fin[k]) for k in ("sqnr_db", "cos_sim", "cos_noise_floor", "hessian_err", "tail_p999_ratio", "frac_broken_gt1", "saddle_j")}


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_activations_i8(seed: int, m_dim: int, k_dim: int) -> dict[str, Any]:
    rng, x_vals, sa_vals, xs_vals = seed, [], [], []
    for m in range(m_dim):
        sa_vals.append(0.05 + 0.01 * (m & 3))
        s = 0
        for _ in range(k_dim):
            rng, u = _sm64(rng)
            v = (u % 21) - 10
            x_vals.append(v)
            s += v
        xs_vals.append(s)
    return {
        "x_bytes": struct.pack(f"<{len(x_vals)}b", *x_vals),
        "sa_bytes": struct.pack(f"<{len(sa_vals)}f", *sa_vals),
        "xs_bytes": struct.pack(f"<{len(xs_vals)}i", *xs_vals),
        "x_vals": x_vals,
        "sa_vals": sa_vals,
    }


class StreamingRequantTwoStreamE2eTests(unittest.TestCase):
    _tmp: tempfile.TemporaryDirectory[str] | None = None
    _work: Path | None = None
    _bdir: Path | None = None
    _lib_path: Path | None = None
    _drv_exe: Path | None = None
    _rs_exe: Path | None = None
    _fq_descs: dict[str, dict[str, Any]] | None = None
    _manifest: dict[str, Any] | None = None

    @classmethod
    def setUpClass(cls) -> None:
        dev = probe_live_cuda_device()
        if dev is None or int(dev.get("sm_num") or 0) < 89:
            raise AssertionError(f"Expected live sm_89+ RTX 4060 Ti, got {dev!r}")
        if not shutil.which("nvcc") or not shutil.which("rustc"):
            raise AssertionError("Expected nvcc and rustc in PATH")
        cls._tmp = tempfile.TemporaryDirectory(prefix="cg_r84c_")
        work = Path(cls._tmp.name)
        cls._work, cls._fq_descs = work, load_fitq2_descriptors()

        bdir = work / "bundle"
        emit_multirung_bundle(
            out_dir=bdir, rungs="r2_ampere,r2b_ada", profile="llm_dense",
            weight_quants=["fq0p5", "fq2", "fq3", "int4_g128"], variants="regime", emit_py_demo=True, verify=True,
        )
        bld = build_bundle(bdir, rungs="r2b_ada", build_runtime=True, prefer_docker_modern=False, timeout_secs=240)
        if not bld.get("passed"):
            raise AssertionError(f"build_bundle failed: {bld}")
        ver = verify_bundle(bdir, strict=True, check_fatbins=True, target_rung="r2b_ada")
        if not ver.get("passed"):
            raise AssertionError(f"verify_bundle failed: {ver}")
        rt_candidates = list(bdir.rglob("libcg_runtime.so"))
        if not rt_candidates:
            raise AssertionError(f"libcg_runtime.so not found under {bdir}")
        cls._bdir, cls._lib_path = bdir, rt_candidates[0]
        cls._manifest = json.loads((bdir / "bundle_manifest.json").read_text(encoding="utf-8"))

        rs_path, rlib, rs_drv, rs_exe = bdir / "bindings" / "rust" / "cg_ffi.rs", work / "libcg_ffi.rlib", work / "rs_lin_drv.rs", work / "rs_lin_drv"
        rs_drv.write_text(_RUST_LINEAR_DRIVER, encoding="utf-8")
        for cmd, tag in (
            (["rustc", "--edition", "2024", "--crate-type", "lib", "--deny", "warnings", str(rs_path), "-o", str(rlib)], "rlib"),
            (["rustc", "--edition", "2024", "--deny", "warnings", "--extern", f"cg_ffi={rlib}", str(rs_drv), "-o", str(rs_exe)], "drv"),
        ):
            r = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if r.returncode != 0:
                raise AssertionError(f"rustc {tag} failed:\n{r.stderr}")
        cls._rs_exe = rs_exe

        cu_dir = work / "cu"
        cu_dir.mkdir()
        sources: list[Path] = []
        dq_cu = cu_dir / "dq_fp8.cu"
        if not run_codegen(op="dequant_tile", quant="fp8_e4m3_b128", sm="sm_89", out_path=dq_cu, verify=False).get("passed"):
            raise AssertionError("dequant_tile codegen failed")
        sources.append(dq_cu)
        for m in ("hessian_prep", "chol_inv", "step_tile16"):
            mp = cu_dir / f"ldlq_{m}.cu"
            if not run_codegen(op="block_ldlq", quant=m, sm="sm_89", out_path=mp, verify=False).get("passed"):
                raise AssertionError(f"block_ldlq {m} codegen failed")
            sources.append(mp)

        repack_txt = (SKILL_DIR / "templates" / "backends" / "cuda" / "skel_repack.cuh").read_text(encoding="utf-8")
        tca_parts = []
        for tag in ("repack_tca_tbe_common", "repack_tca_tbe_bf16"):
            m = re.search(rf"// @section:begin {tag}\n(.*?)// @section:end {tag}", repack_txt, re.DOTALL)
            if m is None:
                raise AssertionError(f"Missing @section {tag}")
            tca_parts.append(m.group(0))
        (cu_dir / "tca_bf16_sec.cuh").write_text("\n\n".join(tca_parts), encoding="utf-8")

        for name, body in {
            "basis_fwht.cu": render_basis_xform_cu(mode="fwht128", block_threads=128) + "\n" + _BASIS_WRAP,
            "svd_keeper.cu": render_svd_keeper_cu(mode="all", block_threads=128),
            "stats_p1.cu": render_requant_stats_cu(block_threads=128, pass_mode="pass1") + "\n" + _STATS_WRAP_P1,
            "stats_ev.cu": render_requant_stats_cu(block_threads=128, pass_mode="eval") + "\n" + _STATS_WRAP_EV,
            "enc_scalar.cu": render_encode_scalar_cu(mode="all", block_threads=128) + "\n" + _ENC_WRAP,
            "trellis_dp.cu": render_trellis_encode_cu(section="all"),
            "driver.cu": _DRIVER_CU,
        }.items():
            p = cu_dir / name
            p.write_text(body, encoding="utf-8")
            sources.append(p)

        inc_dir, arch_flags, objs = SKILL_DIR / "templates" / "backends" / "cuda", nvcc_arch_flags("sm_89"), []
        for src in sources:
            obj = cu_dir / f"{src.stem}.o"
            c = subprocess.run(["nvcc", "-O2", "-std=c++17", *arch_flags, f"-I{inc_dir}", "-c", str(src), "-o", str(obj)], capture_output=True, text=True, check=False)
            if c.returncode != 0:
                raise AssertionError(f"nvcc failed for {src.name}:\n{c.stderr}\n{c.stdout}")
            objs.append(str(obj))
        drv_exe = work / "requant_e2e_drv"
        lnk = subprocess.run(["nvcc", "-O2", *arch_flags, *objs, "-o", str(drv_exe)], capture_output=True, text=True, check=False)
        if lnk.returncode != 0:
            raise AssertionError(f"nvcc link failed:\n{lnk.stderr}\n{lnk.stdout}")
        cls._drv_exe = drv_exe

    @classmethod
    def tearDownClass(cls) -> None:
        if cls._tmp is not None:
            cls._tmp.cleanup()
            cls._tmp = None

    def _run_py_and_rust_linear_parity(
        self, *, codec_name: str, m_dim: int, n_dim: int, k_dim: int,
        w_path: Path, ws_path: Path, aux_path: Path | None, w_ref: list[float], is_fq: bool, min_cos: float = 0.99,
    ) -> tuple[float, float, float]:
        assert self._bdir and self._lib_path and self._rs_exe and self._manifest and self._work
        py_dir = str(self._bdir / "bindings" / "python")
        if py_dir not in sys.path:
            sys.path.insert(0, py_dir)
        codec_mod = _load_module(self._bdir / "bindings" / "python" / "cg_codec_ffi.py", f"cg_codec_ffi_{codec_name}_{m_dim}")
        ffi_mod = _load_module(self._bdir / "bindings" / "python" / "cg_ffi.py", f"cg_ffi_{codec_name}_{m_dim}")
        act = _make_activations_i8(0xD1B54A32 ^ (m_dim << 4) ^ n_dim, m_dim, k_dim)
        x_b, sa_b, xs_b = self._work / f"x_{codec_name}_{m_dim}.bin", self._work / f"sa_{codec_name}_{m_dim}.bin", self._work / f"xs_{codec_name}_{m_dim}.bin"
        yr_b, ysr_b = self._work / f"yrs_{codec_name}_{m_dim}.bin", self._work / f"ysrs_{codec_name}_{m_dim}.bin"
        x_b.write_bytes(act["x_bytes"])
        sa_b.write_bytes(act["sa_bytes"])
        xs_b.write_bytes(act["xs_bytes"])

        role_name = str(self._manifest["codec_dispatch_table"][codec_name]["decode_role" if m_dim == 1 else "prefill_role"])
        apply_fwht_out = bool(self._manifest["roles_spec"][role_name].get("hadamard_producer", False))
        ref_f: list[float] = []
        for m in range(m_dim):
            xr = act["x_vals"][m * k_dim : (m + 1) * k_dim]
            row = [sum(a * b for a, b in zip(xr, w_ref[n * k_dim : (n + 1) * k_dim], strict=True)) * act["sa_vals"][m] for n in range(n_dim)]
            if apply_fwht_out:
                for blk in range(0, n_dim, 128):
                    row[blk : blk + 128] = _fwht128_block(row[blk : blk + 128])
            ref_f.extend(row)

        rs_run = subprocess.run(
            [str(self._rs_exe), str(self._lib_path), str(self._bdir), codec_name, str(m_dim), str(n_dim), str(k_dim),
             str(x_b), str(sa_b), str(xs_b), str(w_path), str(ws_path), str(aux_path) if aux_path else "-", str(yr_b), str(ysr_b)],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(rs_run.returncode, 0, rs_run.stderr + rs_run.stdout)
        self.assertIn("RUST_LINEAR_OK", rs_run.stdout)
        n_g_out = n_dim // 128
        rs_yq, rs_ys = struct.unpack(f"<{m_dim * n_dim}b", yr_b.read_bytes()), struct.unpack(f"<{m_dim * n_g_out}H", ysr_b.read_bytes())
        rs_got = [rs_yq[m * n_dim + n] * _ue8m7_to_f32(rs_ys[m * n_g_out + (n // 128)]) for m in range(m_dim) for n in range(n_dim)]

        basis_id = int(codec_mod.CG_BASIS_FWHT_128 if is_fq else codec_mod.CG_BASIS_NONE)
        layout_id = int(codec_mod.CG_LAYOUT_TILE_16X16 if is_fq else codec_mod.CG_LAYOUT_FLAT_K16B)
        w_bytes, ws_bytes, aux_bytes = w_path.read_bytes(), ws_path.read_bytes(), (aux_path.read_bytes() if aux_path else b"")
        with ffi_mod.CgRuntime(self._lib_path, self._bdir) as rt:
            lib = rt._lib
            cid = int(lib.cg_codec_from_name(codec_name.encode("ascii")))
            self.assertGreaterEqual(cid, 1)
            st = rt.stream_create()
            ptrs = [rt.alloc(len(act["x_bytes"])), rt.alloc(len(act["sa_bytes"])), rt.alloc(len(act["xs_bytes"])),
                    rt.alloc(len(w_bytes)), rt.alloc(len(ws_bytes)), (rt.alloc(len(aux_bytes)) if aux_bytes else 0),
                    rt.alloc(m_dim * n_dim), rt.alloc(m_dim * n_g_out * 2)]
            try:
                for p, b in zip(ptrs[:5], (act["x_bytes"], act["sa_bytes"], act["xs_bytes"], w_bytes, ws_bytes), strict=True):
                    rt.h2d(p, b)
                if ptrs[5]:
                    rt.h2d(ptrs[5], aux_bytes)
                rt.memset_zero(ptrs[6], m_dim * n_dim)
                rt.memset_zero(ptrs[7], m_dim * n_g_out * 2)
                xd = codec_mod.CgActDesc(struct_size=ctypes.sizeof(codec_mod.CgActDesc), abi_version=codec_mod.CG_CODEC_ABI_VERSION, dtype_id=codec_mod.CG_DTYPE_I8_ROW_F32, basis_id=basis_id, m_tokens=m_dim, dim=k_dim, data_ptr=ptrs[0], scales_ptr=ptrs[1], row_sum_ptr=ptrs[2])
                wd = codec_mod.CgWeightDesc(struct_size=ctypes.sizeof(codec_mod.CgWeightDesc), abi_version=codec_mod.CG_CODEC_ABI_VERSION, codec_id=cid, layout_id=layout_id, basis_id=basis_id, n_rows=n_dim, k_cols=k_dim, data_ptr=ptrs[3], scales_ptr=ptrs[4], aux_ptr=ptrs[5])
                yd = codec_mod.CgActDesc(struct_size=ctypes.sizeof(codec_mod.CgActDesc), abi_version=codec_mod.CG_CODEC_ABI_VERSION, dtype_id=codec_mod.CG_DTYPE_I8_UE8M7, m_tokens=m_dim, dim=n_dim, data_ptr=ptrs[6], scales_ptr=ptrs[7])
                opts = codec_mod.CgLinearOpts(struct_size=ctypes.sizeof(codec_mod.CgLinearOpts), abi_version=codec_mod.CG_CODEC_ABI_VERSION, mix_scale=1.0)
                rc = lib.cg_linear_exec(rt._ctx, ctypes.byref(xd), ctypes.byref(wd), None, ctypes.byref(yd), 0, 0, ctypes.byref(opts), ctypes.c_void_p(st))
                self.assertEqual(rc, 0, f"{codec_name} M={m_dim} err={rt.last_error_str()}")
                rt.sync(st)
                py_yq_b, py_ys_b = rt.d2h(ptrs[6], m_dim * n_dim), rt.d2h(ptrs[7], m_dim * n_g_out * 2)
            finally:
                for p in ptrs:
                    if p:
                        rt.free(p)
                rt.stream_destroy(st)

        self.assertEqual((py_yq_b, py_ys_b), (yr_b.read_bytes(), ysr_b.read_bytes()), f"Rust vs Python diff {codec_name} M={m_dim}")
        cos_v, floor_v, tail_p999 = _cosine_metrics(rs_got, ref_f)
        self.assertGreaterEqual(cos_v, min_cos, f"{codec_name} M={m_dim} cos={cos_v:.6f}")
        self.assertGreater(cos_v, floor_v, f"{codec_name} M={m_dim} cos <= floor")
        self.assertLess(tail_p999, 0.25, f"{codec_name} M={m_dim} tail_p999={tail_p999:.6f}")
        return cos_v, floor_v, tail_p999

    def test_01_two_stream_8192x4096_tca_tbe_svd_and_nvfp4_shq(self) -> None:
        assert self._drv_exe is not None
        r = subprocess.run([str(self._drv_exe), "stream_big", "8192", "4096", "512", "0"], capture_output=True, text=True, check=False, timeout=180)
        self.assertEqual(r.returncode, 0, r.stderr + r.stdout)
        d = json.loads(r.stdout.strip().splitlines()[-1])
        self.assertEqual((d["n_rows"], d["k_cols"], d["slab_rows"], d["n_slabs"], d["total_elems"]), (8192, 4096, 512, 16, 33554432))
        self.assertEqual(d["bf16_bit_flips"], 0)
        self.assertLess(d["bf16_ratio"], 0.90)
        self.assertLess(d["svd_res_norm2"], d["svd_w_norm2"] * 0.95)
        self.assertLess(d["svd_g_max_diff"], 1e-5)
        self.assertGreater(d["global_amax"], 0.0)
        s66, s46, sshq = _stats_summary(d["stats_nv4_66"]), _stats_summary(d["stats_nv4_46"]), _stats_summary(d["stats_shq_46"])
        self.assertGreater(d["nv4_4over6_wins"], 0)
        self.assertGreater(s46["sqnr_db"], s66["sqnr_db"])
        self.assertLessEqual(s46["tail_p999_ratio"], s66["tail_p999_ratio"])
        self.assertGreater(sshq["sqnr_db"], s46["sqnr_db"])
        self.assertLess(sshq["tail_p999_ratio"], s46["tail_p999_ratio"])
        self.assertGreater(sshq["cos_sim"], sshq["cos_noise_floor"])
        self.assertEqual((d["nv4_slab_diff"], d["shq_slab_diff"]), (0, 0))
        print(f"[8192x4096 2-stream] bf16_flips={d['bf16_bit_flips']} ratio={d['bf16_ratio']:.4f} svd_red={d['svd_res_norm2']/d['svd_w_norm2']:.4f} "
              f"svd_diff={d['svd_g_max_diff']:.2e} amax={d['global_amax']:.3f} nv4_66={s66['sqnr_db']:.2f}dB(t={s66['tail_p999_ratio']:.3f}) "
              f"nv4_46={s46['sqnr_db']:.2f}dB(t={s46['tail_p999_ratio']:.3f}) shq_46={sshq['sqnr_db']:.2f}dB(t={sshq['tail_p999_ratio']:.3f}) wins={d['nv4_4over6_wins']}")

    def test_02_fp8_ldlq_gptaq_foem_int4_g128_and_linear_exec_rust_py(self) -> None:
        assert self._drv_exe is not None and self._work is not None
        n_rows, k_cols, slab_rows = 1024, 256, 512
        n_grp, sub = k_cols // 128, self._work / "p4"
        sub.mkdir(exist_ok=True)
        rng, factors = 0x13579BDF2468ACE0, []
        for _ in range(16):
            row_f = []
            for c in range(k_cols):
                rng, v = _g_f(rng)
                row_f.append(v * (1.8 if (c % 8 == 0) else 0.4))
            factors.append(row_f)

        def _gen_x(cnt: int) -> list[list[float]]:
            nonlocal rng
            rows = []
            for _ in range(cnt):
                coeffs = []
                for _ in range(16):
                    rng, g = _g_f(rng)
                    coeffs.append(g)
                r = []
                for c in range(k_cols):
                    rng, nz = _g_f(rng)
                    r.append(nz * 0.15 + sum(coeffs[t] * factors[t][c] for t in range(16)))
                rows.append(r)
            return rows

        x_cal, x_val = _gen_x(256), _gen_x(128)
        fp8_w, fp8_sc, row_sc = bytearray(n_rows * k_cols), [], []
        for r in range(n_rows):
            row_vals = []
            for g in range(n_grp):
                sc = 0.02 + 0.005 * ((r + g) & 3)
                fp8_sc.append(sc)
                for c in range(128):
                    rng, v = _g_f(rng)
                    fv = v * 0.45
                    fp8_w[r * k_cols + g * 128 + c] = _f32_to_e4m3_byte(fv / sc)
                    row_vals.append(fv)
            row_sc.append(max(max(abs(x) for x in row_vals) / 7.0, 1e-4))
        h_mat, inv_m = [0.0] * (k_cols * k_cols), 1.0 / len(x_cal)
        for row in x_cal:
            for i in range(k_cols):
                ri, base = row[i] * inv_m, i * k_cols
                for j in range(k_cols):
                    h_mat[base + j] += ri * row[j]
        (sub / "fp8_w.bin").write_bytes(bytes(fp8_w))
        (sub / "fp8_sc.bin").write_bytes(struct.pack(f"<{len(fp8_sc)}f", *fp8_sc))
        (sub / "H_fp64.bin").write_bytes(struct.pack(f"<{len(h_mat)}d", *h_mat))
        (sub / "dxxt_fp64.bin").write_bytes(struct.pack(f"<{len(h_mat)}d", *(0.35 * v for v in h_mat)))
        (sub / "int4_row_sc.bin").write_bytes(struct.pack(f"<{len(row_sc)}f", *row_sc))

        run = subprocess.run([str(self._drv_exe), "fp8_ldlq_int4", str(sub), str(n_rows), str(k_cols), str(slab_rows)], capture_output=True, text=True, check=False, timeout=180)
        self.assertEqual(run.returncode, 0, run.stderr + run.stdout)
        d = json.loads(run.stdout.strip().splitlines()[-1])
        self.assertEqual(d["chol_status"], 0)
        s_ldlq, s_rtn = _stats_summary(d["stats_ldlq"]), _stats_summary(d["stats_rtn"])
        self.assertGreater(s_ldlq["cos_sim"], s_ldlq["cos_noise_floor"])

        w_deq = struct.unpack(f"<{n_rows * k_cols}f", (sub / "w_fp8_deq.bin").read_bytes())
        w_ldlq = struct.unpack(f"<{n_rows * k_cols}f", (sub / "w_ldlq_f32.bin").read_bytes())
        w_rtn = struct.unpack(f"<{n_rows * k_cols}f", (sub / "w_rtn_f32.bin").read_bytes())
        mse_l, mse_r, ref_acc, el, er = 0.0, 0.0, 0.0, [], []
        for xr in x_val[:64]:
            for r in range(128):
                off = r * k_cols
                yr = sum(xr[c] * w_deq[off + c] for c in range(k_cols))
                dl = abs(sum(xr[c] * w_ldlq[off + c] for c in range(k_cols)) - yr)
                dr = abs(sum(xr[c] * w_rtn[off + c] for c in range(k_cols)) - yr)
                mse_l, mse_r, ref_acc = mse_l + dl * dl, mse_r + dr * dr, ref_acc + yr * yr
                el.append(dl)
                er.append(dr)
        el.sort()
        er.sort()
        denom, i999 = max(math.sqrt(ref_acc / len(el)), 1e-6), min(len(el) - 1, int(0.999 * len(el)))
        tail_l, tail_r = el[i999] / denom, er[i999] / denom
        self.assertLess(mse_l, mse_r)
        self.assertLess(tail_l, tail_r)

        n_lin, wp, wsp, rscp = 128, sub / "int4_w_128.bin", sub / "int4_ws_128.bin", sub / "int4_rsc_128.bin"
        wp.write_bytes((sub / "int4_w_bytes.bin").read_bytes()[: n_lin * n_grp * 64])
        wsp.write_bytes((sub / "int4_ws_f16.bin").read_bytes()[: n_lin * n_grp * 2])
        rscp.write_bytes((sub / "int4_rsc_f16.bin").read_bytes()[: n_lin * 2])
        c1, f1, t1 = self._run_py_and_rust_linear_parity(codec_name="int4_g128", m_dim=1, n_dim=n_lin, k_dim=k_cols, w_path=wp, ws_path=wsp, aux_path=None, w_ref=list(w_ldlq[: n_lin * k_cols]), is_fq=False)
        c16, f16, t16 = self._run_py_and_rust_linear_parity(codec_name="int4_g128", m_dim=16, n_dim=n_lin, k_dim=k_cols, w_path=wp, ws_path=rscp, aux_path=wsp, w_ref=list(w_ldlq[: n_lin * k_cols]), is_fq=False)
        print(f"[FP8->LDLQ+GPTAQ+FOEM->int4_g128] sqnr_ldlq={s_ldlq['sqnr_db']:.2f}dB sqnr_rtn={s_rtn['sqnr_db']:.2f}dB val_mse={mse_l:.4f}<{mse_r:.4f} tail={tail_l:.4f}<{tail_r:.4f} M1_cos={c1:.5f}(fl={f1:.3f},t={t1:.4f}) M16_cos={c16:.5f}(fl={f16:.3f},t={t16:.4f})")

    def test_03_fwht128_ldlq_fitq2_ols_and_linear_exec_rust_py(self) -> None:
        assert self._drv_exe is not None and self._work is not None and self._fq_descs is not None
        n_rows, k_cols, slab_rows, sub = 512, 256, 256, self._work / "p5"
        sub.mkdir(exist_ok=True)
        rng, w_in, init_rs, signs = 0x243F6A8885A308D3, [], [], []
        for _ in range(n_rows):
            row = []
            for _ in range(k_cols):
                rng, g = _g_f(rng)
                row.append(g * 0.45)
            w_in.extend(row)
            init_rs.append(max(math.sqrt(sum(v * v for v in row) / k_cols) * 1.35, 1e-3))
        for _ in range(k_cols):
            rng, u = _sm64(rng)
            signs.append(1.0 if (u & 1) == 0 else -1.0)
        diag = [0.5 + 0.05 * (c & 15) for c in range(k_cols)]
        (sub / "fitq2_w_in.bin").write_bytes(struct.pack(f"<{len(w_in)}f", *w_in))
        (sub / "fwht_signs.bin").write_bytes(struct.pack(f"<{len(signs)}f", *signs))
        (sub / "fitq2_init_rs.bin").write_bytes(struct.pack(f"<{len(init_rs)}f", *init_rs))
        (sub / "fitq2_diag.bin").write_bytes(struct.pack(f"<{len(diag)}f", *diag))

        sqnr_by_codec, n_lin, n_tn_lin, n_tk = {}, 128, 8, k_cols // 16
        for tag in ("fq0p5", "fq2", "fq3"):
            desc = self._fq_descs[tag]
            run = subprocess.run(
                [str(self._drv_exe), "fwht_fitq2_ols", str(sub), str(n_rows), str(k_cols), str(slab_rows), tag, "8",
                 str(desc["fam"]), str(desc["vec"]), str(desc["bits_l"]), str(desc["ksc"]), str(desc["wc"]), str(desc["wf"]),
                 str(desc["fb"]), str(desc["sc"]), str(desc["dl"]), str(desc["c256"]), f"{desc['unit']:.12g}", str(desc["max_c"])],
                capture_output=True, text=True, check=False, timeout=180,
            )
            self.assertEqual(run.returncode, 0, run.stderr + run.stdout)
            d = json.loads(run.stdout.strip().splitlines()[-1])
            self.assertLess(d["fwht_inv_err"], 1e-5)
            si, so = _stats_summary(d["stats_init"]), _stats_summary(d["stats_ols"])
            self.assertGreater(so["sqnr_db"], si["sqnr_db"])
            self.assertLessEqual(so["tail_p999_ratio"], si["tail_p999_ratio"])
            self.assertGreater(so["cos_sim"], so["cos_noise_floor"])
            sqnr_by_codec[tag] = so["sqnr_db"]

            # Verify FWHT-128 orthogonality: W_rot @ FWHT_128(S * x) == W_in @ x in FP64
            w_rot_all = struct.unpack(f"<{n_rows * k_cols}f", (sub / f"{tag}_w_rot_f32.bin").read_bytes())
            x_pr = [float(((i * 37) % 19) - 9) * 0.1 for i in range(k_cols)]
            sx_pr = [signs[i] * x_pr[i] for i in range(k_cols)]
            x_rot_pr = [v for blk in range(0, k_cols, 128) for v in _fwht128_block(sx_pr[blk : blk + 128])]
            y_orig, y_rot = sum(w_in[i] * x_pr[i] for i in range(k_cols)), sum(w_rot_all[i] * x_rot_pr[i] for i in range(k_cols))
            self.assertLess(abs(y_orig - y_rot), 1e-4 * max(1.0, abs(y_orig)))

            tw = int(desc["wc"]) + int(desc["wf"])
            t128, r128 = sub / f"{tag}_tiles_128.bin", sub / f"{tag}_rs_128.bin"
            t128.write_bytes((sub / f"{tag}_tiles.bin").read_bytes()[: n_tn_lin * n_tk * tw * 4])
            r128.write_bytes((sub / f"{tag}_ols_rs.bin").read_bytes()[: n_lin * 4])
            q_rot_all = struct.unpack(f"<{n_rows * k_cols}f", (sub / f"{tag}_q_rot_f32.bin").read_bytes())
            c1, f1, t1 = self._run_py_and_rust_linear_parity(codec_name=tag, m_dim=1, n_dim=n_lin, k_dim=k_cols, w_path=t128, ws_path=r128, aux_path=None, w_ref=list(q_rot_all[: n_lin * k_cols]), is_fq=True)
            c16, f16, t16 = self._run_py_and_rust_linear_parity(codec_name=tag, m_dim=16, n_dim=n_lin, k_dim=k_cols, w_path=t128, ws_path=r128, aux_path=None, w_ref=list(q_rot_all[: n_lin * k_cols]), is_fq=True)
            print(f"[FWHT-128+LDLQ+FITQ2+OLS {tag}] init={si['sqnr_db']:.2f}dB ols={so['sqnr_db']:.2f}dB fwht_err={d['fwht_inv_err']:.2e} M1_cos={c1:.5f}(fl={f1:.3f},t={t1:.4f}) M16_cos={c16:.5f}(fl={f16:.3f},t={t16:.4f})")

        self.assertGreater(sqnr_by_codec["fq2"], sqnr_by_codec["fq0p5"])
        self.assertGreater(sqnr_by_codec["fq3"], sqnr_by_codec["fq2"])

    def test_04_two_stream_memcheck_and_bitflip_negative(self) -> None:
        assert self._drv_exe is not None
        neg = subprocess.run([str(self._drv_exe), "stream_big", "1024", "512", "512", "1"], capture_output=True, text=True, check=False, timeout=120)
        self.assertEqual(neg.returncode, 0, neg.stderr + neg.stdout)
        nd = json.loads(neg.stdout.strip().splitlines()[-1])
        self.assertGreater(nd["bf16_bit_flips"], 0)
        if not shutil.which("compute-sanitizer"):
            raise AssertionError("Expected compute-sanitizer in PATH")
        cs = subprocess.run(["compute-sanitizer", "--tool", "memcheck", "--error-exitcode", "99", str(self._drv_exe), "stream_big", "1024", "512", "512", "0"], capture_output=True, text=True, check=False, timeout=180)
        self.assertEqual(cs.returncode, 0, f"compute-sanitizer failed:\n{cs.stdout}\n{cs.stderr}")
        self.assertIn("ERROR SUMMARY: 0 errors", cs.stdout + cs.stderr)
        cd = json.loads([ln for ln in cs.stdout.splitlines() if ln.strip().startswith("{")][-1])
        self.assertEqual((cd["bf16_bit_flips"], cd["nv4_slab_diff"], cd["shq_slab_diff"]), (0, 0, 0))
        print(f"[memcheck 2-stream] PASS 0 errors; M1 bitflip caught={nd['bf16_bit_flips']}")


if __name__ == "__main__":
    unittest.main()
