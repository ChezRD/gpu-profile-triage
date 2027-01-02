"""Pure-C11 CUDA Graph Driver API, async mem ops, has_role, and wildcard cache tests (C1.2)."""
from __future__ import annotations

import ctypes
import importlib
import json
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

from gpu_diag_lib.codegen_multirung import emit_multirung_bundle  # noqa: E402

from scripts.tests.helpers import _detect_local_gpu_arch  # noqa: E402

_NEW_C11_EXPORTS = (
    "cg_runtime_has_role",
    "cg_runtime_stream_create",
    "cg_runtime_stream_destroy",
    "cg_runtime_memcpy_h2d_async",
    "cg_runtime_memcpy_d2h_async",
    "cg_runtime_memset_zero_async",
    "cg_runtime_graph_begin_capture",
    "cg_runtime_graph_end_capture",
    "cg_runtime_graph_launch",
    "cg_runtime_graph_destroy",
    "cg_runtime_supports_graph_conditionals",
)


def _load_cg_ffi(bundle_dir: Path):
    py_dir = str(bundle_dir / "bindings" / "python")
    sys.path.insert(0, py_dir)
    try:
        if "cg_ffi" in sys.modules:
            del sys.modules["cg_ffi"]
        return importlib.import_module("cg_ffi")
    finally:
        sys.path.pop(0)


def _pack_norm_quant_inputs(m_rows: int = 4, d_dim: int = 256) -> tuple[bytes, bytes, bytes]:
    x_q = bytes(((r * 17 + c * 7 + 13) % 121) - 60 & 0xFF for r in range(m_rows) for c in range(d_dim))
    n_grp = max(1, d_dim // 128)
    # UE8M7(1.0) = 0x3F80
    x_sc = struct.pack(f"<{m_rows * n_grp}H", *([0x3F80] * (m_rows * n_grp)))
    gamma = struct.pack(f"<{d_dim}f", *[0.5 + 0.002 * (i % 64) for i in range(d_dim)])
    return x_q, x_sc, gamma


def _make_cache_json(
    rung: str,
    role: str,
    table_sha: str,
    entries: dict[str, tuple[str, str]],
) -> str:
    payload = {
        "schema_version": "cg_autotune_cache_v1",
        "entries": {
            key: {
                "rung": rung,
                "role": role,
                "table_sha256": table_sha,
                "shape_key": shape_key,
                "winner_symbol": sym,
            }
            for key, (shape_key, sym) in entries.items()
        },
    }
    return json.dumps(payload, indent=2)


class RuntimeCudaGraphsR1Tests(unittest.TestCase):
    """Contract tests for Task C1.2: C11 Graph API, async memcpy/memset, has_role, and '*' cache."""

    _td: tempfile.TemporaryDirectory[str] | None = None
    _bdir: Path
    _build_rt: Path
    _rt_so: Path
    _man: dict

    @classmethod
    def setUpClass(cls) -> None:
        if not shutil.which("gcc") or not shutil.which("cmake"):
            raise unittest.SkipTest("requires gcc and cmake")
        cls._td = tempfile.TemporaryDirectory(prefix="gd_rt_graphs_r1_")
        td_p = Path(cls._td.name)
        cls._bdir = td_p / "bundle"
        cls._man = emit_multirung_bundle(
            out_dir=cls._bdir,
            rungs="r2b_ada",
            fusion_level="L1",
            profile="llm_dense",
            variants="regime",
            verify=False,
            emit_py_demo=True,
        )
        if not cls._man.get("passed"):
            raise AssertionError(f"emit_multirung_bundle failed: {cls._man}")

        cls._build_rt = td_p / "build_rt"
        cfg_rt = subprocess.run(
            ["cmake", "-S", str(cls._bdir), "-B", str(cls._build_rt), "-DCG_BUILD_CUDA_TARGETS=OFF"],
            text=True, capture_output=True, check=False,
        )
        if cfg_rt.returncode != 0:
            raise AssertionError(f"cmake rt configure failed: {cfg_rt.stderr}")
        bld_rt = subprocess.run(
            ["cmake", "--build", str(cls._build_rt), "--target", "cg_runtime", "cg_runtime_static", "-j4"],
            text=True, capture_output=True, check=False,
        )
        if bld_rt.returncode != 0:
            raise AssertionError(f"cmake rt build failed: {bld_rt.stdout}\n{bld_rt.stderr}")
        cls._rt_so = cls._build_rt / "libcg_runtime.so"

        if _detect_local_gpu_arch():
            build_cuda = td_p / "build_cuda"
            cfg_cuda = subprocess.run(
                [
                    "cmake", "-S", str(cls._bdir), "-B", str(build_cuda),
                    "-DCG_TARGET_RUNG=r2b_ada", "-DCG_FATBIN_WITH_PTX=ON",
                ],
                text=True, capture_output=True, check=False,
            )
            if cfg_cuda.returncode != 0:
                raise AssertionError(f"cmake cuda configure failed: {cfg_cuda.stderr}")
            bld_fb = subprocess.run(
                ["cmake", "--build", str(build_cuda), "--target", "cg_fatbins", "-j4"],
                text=True, capture_output=True, check=False,
            )
            if bld_fb.returncode != 0:
                raise AssertionError(f"cmake fatbins build failed: {bld_fb.stdout}\n{bld_fb.stderr}")

    @classmethod
    def tearDownClass(cls) -> None:
        if cls._td is not None:
            cls._td.cleanup()

    def _require_gpu(self) -> None:
        if not _detect_local_gpu_arch():
            self.skipTest("requires live NVIDIA GPU")

    def _run_norm_quant_on_stream(
        self,
        rt,
        sym: str,
        m_rows: int,
        d_dim: int,
        d_xq: int,
        d_xsc: int,
        d_gam: int,
        d_yq: int,
        d_ysc: int,
        stream: int,
        dyn_smem: int = 0,
    ) -> None:
        args = [
            ctypes.c_uint64(d_xq),
            ctypes.c_uint64(d_xsc),
            ctypes.c_uint64(d_gam),
            ctypes.c_uint64(d_yq),
            ctypes.c_uint64(d_ysc),
            ctypes.c_int32(m_rows),
            ctypes.c_int32(d_dim),
            ctypes.c_float(1e-5),
        ]
        rt.launch_role("norm_quant", sym, m_rows, 1, 1, args, dyn_smem=dyn_smem, stream=stream)

    def test_01_c11_runtime_compiles_strict_and_exports_graph_api(self) -> None:
        rt_h = (self._bdir / "common" / "cg_runtime_loader.h").read_text(encoding="utf-8")
        rt_c = (self._bdir / "common" / "cg_runtime_loader.c").read_text(encoding="utf-8")
        self.assertNotIn("#include <cuda.h>", rt_h)
        self.assertNotIn("#include <cuda.h>", rt_c)

        strict_chk = subprocess.run(
            [
                "gcc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", "-fsyntax-only",
                f"-I{self._bdir / 'common'}",
                str(self._bdir / "common" / "cg_runtime_loader.c"),
            ],
            text=True, capture_output=True, check=False,
        )
        self.assertEqual(strict_chk.returncode, 0, strict_chk.stderr)

        lib = ctypes.CDLL(str(self._rt_so))
        for sym in _NEW_C11_EXPORTS:
            self.assertTrue(hasattr(lib, sym), f"libcg_runtime.so missing exported symbol {sym}")

        # Fail-closed on NULL context before live GPU check
        lib.cg_runtime_has_role.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        lib.cg_runtime_has_role.restype = ctypes.c_int32
        lib.cg_runtime_supports_graph_conditionals.argtypes = [ctypes.c_void_p]
        lib.cg_runtime_supports_graph_conditionals.restype = ctypes.c_int32
        self.assertEqual(lib.cg_runtime_has_role(None, b"proj"), 0)
        self.assertEqual(lib.cg_runtime_supports_graph_conditionals(None), 0)

        self._require_gpu()
        cg_ffi = _load_cg_ffi(self._bdir)
        with cg_ffi.CgRuntime(self._rt_so, self._bdir, device_id=0) as rt:
            self.assertTrue(rt.has_role("proj"))
            self.assertTrue(rt.has_role("norm_quant"))
            self.assertFalse(rt.has_role("proj_dp4a"))
            self.assertFalse(rt.has_role("nonexistent"))
            self.assertEqual(lib.cg_runtime_has_role(rt._ctx, None), 0)
            prof = rt.profile()
            sm_num = prof.sm_major * 10 + prof.sm_minor
            has_cond = getattr(ctypes.CDLL("libcuda.so.1"), "cuGraphConditionalHandleCreate", None) is not None
            expected_cond = bool(has_cond and sm_num >= 70)
            self.assertEqual(rt.supports_graph_conditionals(), expected_cond)

    def test_02_live_cuda_graph_capture_launch_and_parity(self) -> None:
        self._require_gpu()
        cg_ffi = _load_cg_ffi(self._bdir)
        m_rows, d_dim = 4, 256
        x_q, x_sc, gamma = _pack_norm_quant_inputs(m_rows, d_dim)
        yq_bytes = m_rows * d_dim
        ysc_bytes = m_rows * 4

        with cg_ffi.CgRuntime(self._rt_so, self._bdir, device_id=0) as rt:
            # Fail-closed checks on NULL / invalid handles
            lib = rt._lib
            self.assertEqual(lib.cg_runtime_stream_create(rt._ctx, None), -1)
            self.assertEqual(lib.cg_runtime_stream_create(None, None), -1)
            self.assertEqual(lib.cg_runtime_graph_begin_capture(rt._ctx, None), -1)
            self.assertEqual(lib.cg_runtime_graph_end_capture(rt._ctx, None, None), -1)
            self.assertEqual(lib.cg_runtime_graph_launch(rt._ctx, None, None), -1)
            self.assertEqual(lib.cg_runtime_graph_destroy(None, None), -1)

            sym = rt.select_variant("norm_quant", m_rows, d_dim, d_dim)
            stream = rt.stream_create()
            self.assertNotEqual(stream, 0)
            allocs: list[int] = []
            gexec = 0
            try:
                def _a(nb: int) -> int:
                    p = rt.alloc(max(256, nb))
                    allocs.append(p)
                    return p

                d_xq = _a(len(x_q))
                d_xsc = _a(len(x_sc))
                d_gam = _a(len(gamma))
                d_yq = _a(yq_bytes)
                d_ysc = _a(ysc_bytes)
                rt.h2d(d_xq, x_q)
                rt.h2d(d_xsc, x_sc)
                rt.h2d(d_gam, gamma)
                rt.memset_zero(d_yq, yq_bytes)
                rt.memset_zero(d_ysc, ysc_bytes)

                # Eager run
                self._run_norm_quant_on_stream(rt, sym, m_rows, d_dim, d_xq, d_xsc, d_gam, d_yq, d_ysc, stream)
                rt.sync(stream)
                eager_yq = rt.d2h(d_yq, yq_bytes)
                eager_ysc = rt.d2h(d_ysc, ysc_bytes)
                self.assertNotEqual(eager_yq, bytes(yq_bytes), "eager norm_quant produced all zeros")
                self.assertNotEqual(eager_ysc, bytes(ysc_bytes), "eager norm_quant scales produced all zeros")

                # Zero outputs, capture graph, replay twice with zeroing between replays
                rt.memset_zero_async(d_yq, yq_bytes, stream)
                rt.memset_zero_async(d_ysc, ysc_bytes, stream)
                rt.sync(stream)

                rt.graph_begin_capture(stream)
                self._run_norm_quant_on_stream(rt, sym, m_rows, d_dim, d_xq, d_xsc, d_gam, d_yq, d_ysc, stream)
                gexec = rt.graph_end_capture(stream)
                self.assertNotEqual(gexec, 0)

                for replay_idx in range(2):
                    rt.memset_zero_async(d_yq, yq_bytes, stream)
                    rt.memset_zero_async(d_ysc, ysc_bytes, stream)
                    rt.graph_launch(gexec, stream)
                    rt.sync(stream)
                    got_yq = rt.d2h(d_yq, yq_bytes)
                    got_ysc = rt.d2h(d_ysc, ysc_bytes)
                    self.assertEqual(got_yq, eager_yq, f"replay {replay_idx} y_q mismatch vs eager")
                    self.assertEqual(got_ysc, eager_ysc, f"replay {replay_idx} y_scale mismatch vs eager")
            finally:
                if gexec:
                    rt.graph_destroy(gexec)
                rt.stream_destroy(stream)
                for p in allocs:
                    rt.free(p)

    def test_03_wildcard_star_autotune_cache_hits_any_shape(self) -> None:
        self._require_gpu()
        # R6 safe wildcard isolation: regime-uniform multi-variant role (`norm_quant`) honors `*` and `""`
        # for any uncalibrated shape, with exact shape key taking priority; multi-regime `proj` refuses `*`.
        rt_nq = self._man["rungs"]["r2b_ada"]["role_tables"]["norm_quant"]
        vars_n = [str(v["symbol"]) for v in rt_nq["variants"]]
        self.assertGreaterEqual(len(vars_n), 3)
        tsha_n = str(rt_nq["table_sha256"])

        probe_shapes = ((1, 1024, 1024), (77, 512, 2048), (129, 4096, 4096))
        cg_ffi = _load_cg_ffi(self._bdir)
        with cg_ffi.CgRuntime(self._rt_so, self._bdir, device_id=0) as rt:
            sm_cnt = rt.profile().sm_count
            defaults = {rt.select_variant("norm_quant", m, n, k) for m, n, k in probe_shapes}
            exact_default = rt.select_variant("norm_quant", 512, 1024, 1024)

        non_defaults = [s for s in vars_n if s not in defaults]
        self.assertTrue(non_defaults, f"need a variant distinct from defaults {defaults}")
        cached_sym = non_defaults[0]
        exact_sym = next(s for s in vars_n if s != cached_sym and s != exact_default)

        with tempfile.TemporaryDirectory(prefix="gd_wc_cache_") as td:
            star_cache = Path(td) / "star_cache.json"
            star_cache.write_text(
                _make_cache_json(
                    "r2b_ada", "norm_quant", tsha_n,
                    {
                        "r2b_ada::norm_quant::*": ("*", cached_sym),
                        f"r2b_ada::norm_quant::M512_N1024_K1024_SM{sm_cnt}": (f"M512_N1024_K1024_SM{sm_cnt}", exact_sym),
                    },
                ),
                encoding="utf-8",
            )
            with cg_ffi.CgRuntime(self._rt_so, self._bdir, device_id=0, cache_path=str(star_cache)) as rt:
                for m_dim, n_dim, k_dim in probe_shapes:
                    self.assertEqual(
                        rt.select_variant("norm_quant", m_dim, n_dim, k_dim),
                        cached_sym,
                        f"wildcard '*' cache missed for shape ({m_dim},{n_dim},{k_dim})",
                    )
                # Exact shape key (pass 0) takes priority over '*' wildcard
                self.assertEqual(rt.select_variant("norm_quant", 512, 1024, 1024), exact_sym)

            # Empty-string wildcard "" must also be accepted and matched for regime-uniform roles
            empty_cache = Path(td) / "empty_cache.json"
            empty_cache.write_text(
                _make_cache_json("r2b_ada", "norm_quant", tsha_n, {"r2b_ada::norm_quant::empty": ("", cached_sym)}),
                encoding="utf-8",
            )
            with cg_ffi.CgRuntime(self._rt_so, self._bdir, device_id=0, cache_path=str(empty_cache)) as rt:
                self.assertEqual(rt.select_variant("norm_quant", 77, 512, 2048), cached_sym)

    def test_04_async_memcpy_memset_and_no_func_set_attr_in_capture(self) -> None:
        self._require_gpu()
        cg_ffi = _load_cg_ffi(self._bdir)
        m_rows, d_dim = 4, 256
        x_q, x_sc, gamma = _pack_norm_quant_inputs(m_rows, d_dim)
        yq_bytes = m_rows * d_dim
        ysc_bytes = m_rows * 4

        with cg_ffi.CgRuntime(self._rt_so, self._bdir, device_id=0) as rt:
            stream = rt.stream_create()
            self.assertNotEqual(stream, 0)
            allocs: list[int] = []
            gexec = 0
            try:
                def _a(nb: int) -> int:
                    p = rt.alloc(max(256, nb))
                    allocs.append(p)
                    return p

                # Async H2D / D2H / memset roundtrip
                n_buf = 1024
                d_buf = _a(n_buf)
                pat = bytes((i * 37 + 11) & 0xFF for i in range(n_buf))
                src_cbuf = ctypes.create_string_buffer(pat, n_buf)
                dst_cbuf = ctypes.create_string_buffer(n_buf)

                rt.h2d_async(d_buf, src_cbuf, n_buf, stream)
                rt.d2h_async(d_buf, dst_cbuf, n_buf, stream)
                rt.sync(stream)
                self.assertEqual(dst_cbuf.raw, pat)

                rt.memset_zero_async(d_buf, n_buf, stream)
                rt.d2h_async(d_buf, dst_cbuf, n_buf, stream)
                rt.sync(stream)
                self.assertEqual(dst_cbuf.raw, bytes(n_buf))

                # Fail-closed on invalid async args
                self.assertEqual(rt._lib.cg_runtime_memcpy_h2d_async(rt._ctx, 0, src_cbuf, n_buf, stream), -1)
                self.assertEqual(rt._lib.cg_runtime_memcpy_d2h_async(rt._ctx, None, d_buf, n_buf, stream), -1)
                self.assertEqual(rt._lib.cg_runtime_memset_zero_async(rt._ctx, 0, n_buf, stream), -1)

                # Launch with non-zero dyn_smem=256 inside stream capture:
                # unconditional cuFuncSetAttribute fails or invalidates CUDA Graph capture.
                sym = rt.select_variant("norm_quant", m_rows, d_dim, d_dim)
                d_xq = _a(len(x_q))
                d_xsc = _a(len(x_sc))
                d_gam = _a(len(gamma))
                d_yq = _a(yq_bytes)
                d_ysc = _a(ysc_bytes)
                rt.h2d(d_xq, x_q)
                rt.h2d(d_xsc, x_sc)
                rt.h2d(d_gam, gamma)
                rt.memset_zero_async(d_yq, yq_bytes, stream)
                rt.memset_zero_async(d_ysc, ysc_bytes, stream)
                self._run_norm_quant_on_stream(
                    rt, sym, m_rows, d_dim, d_xq, d_xsc, d_gam, d_yq, d_ysc, stream, dyn_smem=256,
                )
                rt.sync(stream)
                eager_yq = rt.d2h(d_yq, yq_bytes)

                rt.memset_zero_async(d_yq, yq_bytes, stream)
                rt.memset_zero_async(d_ysc, ysc_bytes, stream)
                rt.sync(stream)

                rt.graph_begin_capture(stream)
                self._run_norm_quant_on_stream(
                    rt, sym, m_rows, d_dim, d_xq, d_xsc, d_gam, d_yq, d_ysc, stream, dyn_smem=256,
                )
                gexec = rt.graph_end_capture(stream)
                self.assertNotEqual(gexec, 0)
                rt.graph_launch(gexec, stream)
                rt.sync(stream)
                self.assertEqual(rt.d2h(d_yq, yq_bytes), eager_yq)
                # Warm up and capture with dyn_smem=49152 (48 KiB): on sm_80+ default opt-out limit
                # is 49152 - static_smem - reserved_smem_per_cta (1024 B), so slow-path
                # cuFuncSetAttribute raises and caches func_max_dyn_smem[sidx] = 49152,
                # enabling capture/replay without redundant cuFuncSetAttribute calls.
                rt.memset_zero_async(d_yq, yq_bytes, stream)
                rt.memset_zero_async(d_ysc, ysc_bytes, stream)
                self._run_norm_quant_on_stream(
                    rt, sym, m_rows, d_dim, d_xq, d_xsc, d_gam, d_yq, d_ysc, stream, dyn_smem=49152,
                )
                rt.sync(stream)
                eager_48k_yq = rt.d2h(d_yq, yq_bytes)
                self.assertEqual(eager_48k_yq, eager_yq)

                rt.memset_zero_async(d_yq, yq_bytes, stream)
                rt.memset_zero_async(d_ysc, ysc_bytes, stream)
                rt.sync(stream)

                gexec_48k = 0
                try:
                    rt.graph_begin_capture(stream)
                    self._run_norm_quant_on_stream(
                        rt, sym, m_rows, d_dim, d_xq, d_xsc, d_gam, d_yq, d_ysc, stream, dyn_smem=49152,
                    )
                    gexec_48k = rt.graph_end_capture(stream)
                    self.assertNotEqual(gexec_48k, 0)
                    rt.graph_launch(gexec_48k, stream)
                    rt.sync(stream)
                    self.assertEqual(rt.d2h(d_yq, yq_bytes), eager_yq)
                finally:
                    if gexec_48k:
                        rt.graph_destroy(gexec_48k)
            finally:
                if gexec:
                    rt.graph_destroy(gexec)
                rt.stream_destroy(stream)
                for p in allocs:
                    rt.free(p)

        # Verify source-level guards: reserved_smem_per_cta subtraction in cg_runtime_open,
        # cached func_max_dyn_smem update after slow-path cuFuncSetAttribute in launch_role.
        rt_c = (self._bdir / "common" / "cg_runtime_loader.c").read_text(encoding="utf-8")
        launch_idx = rt_c.index("int32_t cg_runtime_launch_role(")
        open_body = rt_c[:launch_idx]
        launch_body = rt_c[launch_idx:rt_c.index("\n}\n", launch_idx)]
        self.assertIn("func_max_dyn_smem", launch_body)
        self.assertIn("__atomic_store_n(&ctx->func_max_dyn_smem[sidx], (int32_t)dyn_smem_bytes, __ATOMIC_RELAXED);", launch_body)
        self.assertIn("func_max_dyn_smem", open_body)
        self.assertIn("ctx->prof.reserved_smem_per_cta", open_body)


if __name__ == "__main__":
    unittest.main()
