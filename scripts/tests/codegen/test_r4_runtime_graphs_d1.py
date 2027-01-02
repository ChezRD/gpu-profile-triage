"""Round 4 Task D1.2 tests: pure-C11 CUDA Graph raw capture, child-graph WHILE, and in-place update."""
from __future__ import annotations

import ctypes
import importlib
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
from gpu_diag_lib.cuda_caps import probe_live_cuda_device  # noqa: E402

_NEW_C11_GRAPH_EXPORTS = (
    "cg_runtime_graph_end_capture_raw",
    "cg_runtime_graph_raw_destroy",
    "cg_runtime_graph_instantiate",
    "cg_runtime_graph_update_from_capture",
    "cg_runtime_graph_while_build_subgraph",
)

_NEW_FFI_METHODS = (
    "graph_end_capture_raw",
    "graph_raw_destroy",
    "graph_instantiate",
    "graph_update_from_capture",
    "graph_while_build_subgraph",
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
    x_q = bytes(((r * 19 + c * 11 + 7) % 121) - 60 & 0xFF for r in range(m_rows) for c in range(d_dim))
    n_grp = max(1, d_dim // 128)
    x_sc = struct.pack(f"<{m_rows * n_grp}H", *([0x3F80] * (m_rows * n_grp)))
    gamma = struct.pack(f"<{d_dim}f", *[0.4 + 0.003 * (i % 64) for i in range(d_dim)])
    return x_q, x_sc, gamma


class RuntimeGraphsD1Tests(unittest.TestCase):
    """Contract tests for D1.2: CgGraph raw capture, child-graph WHILE, and cuGraphExecUpdate."""

    _td: tempfile.TemporaryDirectory[str] | None = None
    _l2_dir: Path
    _l2_so: Path
    _l1_dir: Path
    _l1_so: Path

    @classmethod
    def setUpClass(cls) -> None:
        if not shutil.which("cc") or not shutil.which("cmake"):
            raise unittest.SkipTest("requires cc and cmake")
        cls._td = tempfile.TemporaryDirectory(prefix="gd_r4_d12_")
        td_p = Path(cls._td.name)

        cls._l1_dir = td_p / "l1_bundle"
        man1 = emit_multirung_bundle(
            out_dir=cls._l1_dir,
            rungs="r2b_ada",
            fusion_level="L1",
            profile="llm_dense",
            variants="1",
            verify=False,
            emit_py_demo=True,
        )
        if not man1.get("passed"):
            raise AssertionError(f"L1 emit failed: {man1}")
        br1 = build_bundle(cls._l1_dir, rungs="r2b_ada")
        if not br1.get("passed"):
            raise AssertionError(f"L1 build failed: {br1.get('failures')}")
        cls._l1_so = Path(br1["runtime_so"])

        cls._l2_dir = td_p / "l2_bundle"
        man2 = emit_multirung_bundle(
            out_dir=cls._l2_dir,
            rungs="r2b_ada",
            fusion_level="L2",
            profile="llm_dense",
            variants="1",
            verify=False,
            emit_py_demo=True,
        )
        if not man2.get("passed"):
            raise AssertionError(f"L2 emit failed: {man2}")
        br2 = build_bundle(cls._l2_dir, rungs="r2b_ada")
        if not br2.get("passed"):
            raise AssertionError(f"L2 build failed: {br2.get('failures')}")
        cls._l2_so = Path(br2["runtime_so"])

    @classmethod
    def tearDownClass(cls) -> None:
        if cls._td is not None:
            cls._td.cleanup()

    def _require_gpu(self) -> None:
        dev = probe_live_cuda_device()
        if dev is None or int(dev.get("sm_num") or 0) < 89 or not shutil.which("nvcc"):
            self.skipTest("requires live sm_89+ GPU and nvcc")

    def _launch_norm_quant(
        self, rt, sym: str, m_rows: int, d_dim: int,
        d_xq: int, d_xsc: int, d_gam: int, d_yq: int, d_ysc: int, stream: int,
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
        rt.launch_role("norm_quant", sym, m_rows, 1, 1, args, dyn_smem=0, stream=stream)

    def test_01_c11_strict_compile_dlsym_and_exports(self) -> None:
        rt_h = (self._l1_dir / "common" / "cg_runtime_loader.h").read_text(encoding="utf-8")
        rt_c = (self._l1_dir / "common" / "cg_runtime_loader.c").read_text(encoding="utf-8")

        self.assertNotIn("#include <cuda.h>", rt_h)
        self.assertNotIn("#include <cuda.h>", rt_c)
        self.assertIn("typedef struct CgGraph CgGraph;", rt_h)

        for dlsym_name in ("cuGraphAddChildGraphNode", "cuGraphExecUpdate_v2", "cuGraphExecUpdate"):
            self.assertIn(f'"{dlsym_name}"', rt_c, f"missing dynamic dlsym lookup for {dlsym_name}")

        # Verify ABI static asserts exist for CgCuGraphExecUpdateResultInfo
        self.assertIn("sizeof(CgCuGraphExecUpdateResultInfo) == 24u", rt_c)
        # Verify child->ctrl dependency contract in WHILE subgraph builder
        self.assertIn("cuGraphAddChildGraphNode(&child_node, body_graph, NULL, 0u, body_subgraph->handle)", rt_c)
        self.assertIn("cuGraphAddKernelNode(&ctrl_node, body_graph, dep_node, 1u, &ctrl_kp)", rt_c)
        self.assertIn("&child_node, cond_handle", rt_c)

        # Verify zero mutable file-scope globals (any file-scope `static` var must be `static const`)
        for line in rt_c.splitlines():
            if re.match(r"^static\s+(?!const\b|inline\b)[A-Za-z_][A-Za-z0-9_*\s]*=\s*", line) and "(" not in line.split("=")[0]:
                self.fail(f"mutable file-scope static global detected: {line}")

        strict = subprocess.run(
            [
                "cc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", "-fsyntax-only",
                f"-I{self._l1_dir / 'common'}",
                str(self._l1_dir / "common" / "cg_runtime_loader.c"),
            ],
            text=True, capture_output=True, check=False,
        )
        self.assertEqual(strict.returncode, 0, strict.stderr)

        lib = ctypes.CDLL(str(self._l1_so))
        for sym in _NEW_C11_GRAPH_EXPORTS:
            self.assertTrue(hasattr(lib, sym), f"libcg_runtime.so missing {sym}")

        cg_ffi = _load_cg_ffi(self._l1_dir)
        for meth in _NEW_FFI_METHODS:
            self.assertTrue(hasattr(cg_ffi.CgRuntime, meth), f"CgRuntime missing {meth}")

    def test_02_fail_closed_null_and_invalid_args(self) -> None:
        self._require_gpu()
        cg_ffi = _load_cg_ffi(self._l1_dir)
        with cg_ffi.CgRuntime(self._l1_so, self._l1_dir, device_id=0) as rt:
            lib = rt._lib
            out_p = ctypes.c_void_p()
            reinst = ctypes.c_int32(-99)
            stream = rt.stream_create()
            try:
                # raw end capture
                self.assertEqual(lib.cg_runtime_graph_end_capture_raw(None, stream, ctypes.byref(out_p)), -1)
                self.assertEqual(lib.cg_runtime_graph_end_capture_raw(rt._ctx, None, ctypes.byref(out_p)), -1)
                self.assertEqual(lib.cg_runtime_graph_end_capture_raw(rt._ctx, stream, None), -1)

                # raw destroy
                self.assertEqual(lib.cg_runtime_graph_raw_destroy(None, None), -1)
                self.assertEqual(lib.cg_runtime_graph_raw_destroy(rt._ctx, None), 0)

                # instantiate
                self.assertEqual(lib.cg_runtime_graph_instantiate(None, None, ctypes.byref(out_p)), -1)
                self.assertEqual(lib.cg_runtime_graph_instantiate(rt._ctx, None, ctypes.byref(out_p)), -1)
                self.assertEqual(lib.cg_runtime_graph_instantiate(rt._ctx, out_p, None), -1)

                # update from capture
                self.assertEqual(lib.cg_runtime_graph_update_from_capture(None, None, stream, ctypes.byref(reinst)), -1)
                self.assertEqual(lib.cg_runtime_graph_update_from_capture(rt._ctx, None, stream, ctypes.byref(reinst)), -1)
                self.assertEqual(lib.cg_runtime_graph_update_from_capture(rt._ctx, out_p, None, ctypes.byref(reinst)), -1)
                self.assertEqual(lib.cg_runtime_graph_update_from_capture(rt._ctx, out_p, stream, None), -1)

                # while_build_subgraph: NULL args and unsupported ctrl_role
                dummy_params = (ctypes.c_void_p * 2)()
                self.assertEqual(
                    lib.cg_runtime_graph_while_build_subgraph(
                        None, None, b"role", b"sym", dummy_params, 1, 1, ctypes.byref(out_p),
                    ),
                    -1,
                )
                self.assertEqual(
                    lib.cg_runtime_graph_while_build_subgraph(
                        rt._ctx, None, b"role", b"sym", dummy_params, 1, 1, ctypes.byref(out_p),
                    ),
                    -1,
                )

                # Capture a tiny valid raw graph so we test unsupported ctrl_role & negative handle_idx
                # past the body_subgraph == NULL guard
                m_rows, d_dim = 2, 128
                sym = rt.select_variant("norm_quant", m_rows, d_dim, d_dim)
                x_q, x_sc, gamma = _pack_norm_quant_inputs(m_rows, d_dim)
                d_xq = rt.alloc(len(x_q))
                d_xsc = rt.alloc(max(256, len(x_sc)))
                d_gam = rt.alloc(len(gamma))
                d_yq = rt.alloc(m_rows * d_dim)
                d_ysc = rt.alloc(256)
                raw_g = 0
                try:
                    rt.h2d(d_xq, x_q)
                    rt.h2d(d_xsc, x_sc)
                    rt.h2d(d_gam, gamma)
                    rt.graph_begin_capture(stream)
                    self._launch_norm_quant(rt, sym, m_rows, d_dim, d_xq, d_xsc, d_gam, d_yq, d_ysc, stream)
                    raw_g = rt.graph_end_capture_raw(stream)
                    self.assertGreater(raw_g, 0)

                    self.assertEqual(
                        lib.cg_runtime_graph_while_build_subgraph(
                            rt._ctx, raw_g, None, b"sym", dummy_params, 1, 1, ctypes.byref(out_p),
                        ),
                        -1,
                    )
                    self.assertEqual(
                        lib.cg_runtime_graph_while_build_subgraph(
                            rt._ctx, raw_g, b"no_such_role", b"no_such_sym", dummy_params, 1, 1, ctypes.byref(out_p),
                        ),
                        -1,
                    )
                    # Cross-role ownership rejection: valid symbol owned by norm_quant, wrong role proj
                    self.assertEqual(
                        lib.cg_runtime_graph_while_build_subgraph(
                            rt._ctx, raw_g, b"proj", sym.encode("utf-8"), dummy_params, 1, 1, ctypes.byref(out_p),
                        ),
                        -1,
                    )
                    self.assertEqual(
                        lib.cg_runtime_graph_while_build_subgraph(
                            rt._ctx, raw_g, b"norm_quant", sym.encode("utf-8"), None, 1, 1, ctypes.byref(out_p),
                        ),
                        -1,
                    )
                    self.assertEqual(
                        lib.cg_runtime_graph_while_build_subgraph(
                            rt._ctx, raw_g, b"norm_quant", sym.encode("utf-8"), dummy_params, -1, 1, ctypes.byref(out_p),
                        ),
                        -1,
                    )
                    self.assertEqual(
                        lib.cg_runtime_graph_while_build_subgraph(
                            rt._ctx, raw_g, b"norm_quant", sym.encode("utf-8"), dummy_params, 1, 1, None,
                        ),
                        -1,
                    )
                finally:
                    if raw_g:
                        rt.graph_raw_destroy(raw_g)
                    for p in (d_ysc, d_yq, d_gam, d_xsc, d_xq):
                        rt.free(p)
            finally:
                rt.stream_destroy(stream)

    def test_03_live_while_subgraph_multi_iteration_and_dmptr_replay(self) -> None:
        # Capture a 2-kernel body subgraph (2 consecutive l2_graph_while steps), embed it inside
        # a CUDA 12.4+ Conditional WHILE loop via cuGraphAddChildGraphNode, and execute 4 WHILE
        # iterations (8 total steps) in ONE graph_launch.
        self._require_gpu()
        cg_ffi = _load_cg_ffi(self._l2_dir)
        with cg_ffi.CgRuntime(self._l2_so, self._l2_dir, device_id=0) as rt:
            self.assertTrue(rt.supports_graph_conditionals())
            self.assertTrue(rt.has_role("l2_graph_while"))
            step_sym = rt.select_variant("l2_graph_while", 1, 1, 1)
            ctrl_sym = f"{step_sym}_ctrl"

            stream = rt.stream_create()
            d_state = rt.alloc(256)
            d_ring = rt.alloc(256)
            d_m = rt.alloc(256)
            body_g = 0
            single_exec = 0
            while_exec = 0
            try:
                seed = 0x5A17C3D1
                max_steps = 8

                # Capture a 2-kernel body subgraph
                c_state = ctypes.c_uint64(d_state)
                c_ring = ctypes.c_uint64(d_ring)
                c_dm = ctypes.c_uint64(d_m)
                c_cap = ctypes.c_int32(max_steps)
                step_args = [c_state, c_ring, c_dm, c_cap]

                rt.graph_begin_capture(stream)
                rt.launch_role("l2_graph_while", step_sym, 1, 1, 1, step_args, stream=stream)
                rt.launch_role("l2_graph_while", step_sym, 1, 1, 1, step_args, stream=stream)
                body_g = rt.graph_end_capture_raw(stream)
                self.assertGreater(body_g, 0)

                # Verify graph_instantiate does NOT destroy body_g
                rt.h2d(d_state, struct.pack("<iiiiI", 0, max_steps, 0, 1, seed))
                rt.memset_zero(d_ring, 256)
                rt.h2d(d_m, struct.pack("<i", 5))
                single_exec = rt.graph_instantiate(body_g)
                self.assertGreater(single_exec, 0)
                rt.graph_launch(single_exec, stream)
                rt.sync(stream)
                st_single = struct.unpack("<iiiiI", rt.d2h(d_state, 20))
                self.assertEqual(st_single[0], 2, f"single child subgraph launch expected step=2, got {st_single}")

                # Embed body_g into Conditional WHILE (4 iterations x 2 steps/iter = 8 steps)
                ctrl_handle_slot = ctypes.c_uint64(0)
                ctrl_args = [c_state, ctrl_handle_slot]
                while_exec = rt.graph_while_build_subgraph(
                    body_g, "l2_graph_while", ctrl_sym, ctrl_args,
                    ctrl_handle_idx=1, default_launch_value=1,
                )
                self.assertGreater(while_exec, 0)

                # Destroy body_g BEFORE launching while_exec to prove child graph ownership/cloning
                rt.graph_raw_destroy(body_g)
                body_g = 0

                # Launch 1: *d_m_ptr == 7
                rt.h2d(d_state, struct.pack("<iiiiI", 0, max_steps, 0, 3, seed))
                rt.memset_zero(d_ring, 256)
                rt.h2d(d_m, struct.pack("<i", 7))
                rt.graph_launch(while_exec, stream)
                rt.sync(stream)

                st_out = struct.unpack("<iiiiI", rt.d2h(d_state, 20))
                ring_out = struct.unpack(f"<{max_steps}I", rt.d2h(d_ring, max_steps * 4))
                self.assertEqual(st_out[0], max_steps, f"expected step={max_steps}, got {st_out}")
                expected_7 = tuple(((seed ^ (i * 0x9E3779B9) ^ 7) & 0xFFFFFFFF) for i in range(max_steps))
                self.assertEqual(ring_out, expected_7)

                # Launch 2: mutate *d_m_ptr == 13 without rebuilding while_exec
                rt.h2d(d_state, struct.pack("<iiiiI", 0, max_steps, 0, 3, seed))
                rt.memset_zero(d_ring, 256)
                rt.h2d(d_m, struct.pack("<i", 13))
                rt.graph_launch(while_exec, stream)
                rt.sync(stream)

                st_out2 = struct.unpack("<iiiiI", rt.d2h(d_state, 20))
                ring_out2 = struct.unpack(f"<{max_steps}I", rt.d2h(d_ring, max_steps * 4))
                self.assertEqual(st_out2[0], max_steps)
                expected_13 = tuple(((seed ^ (i * 0x9E3779B9) ^ 13) & 0xFFFFFFFF) for i in range(max_steps))
                self.assertEqual(ring_out2, expected_13)
            finally:
                if while_exec:
                    rt.graph_destroy(while_exec)
                if single_exec:
                    rt.graph_destroy(single_exec)
                if body_g:
                    rt.graph_raw_destroy(body_g)
                rt.stream_destroy(stream)
                for p in (d_m, d_ring, d_state):
                    rt.free(p)

    def test_04_live_graph_update_buffer_swap_and_topology_mismatch(self) -> None:
        self._require_gpu()
        cg_ffi = _load_cg_ffi(self._l1_dir)
        m_rows, d_dim = 4, 256
        x_q, x_sc, gamma = _pack_norm_quant_inputs(m_rows, d_dim)
        yq_bytes = m_rows * d_dim
        ysc_bytes = m_rows * 4

        with cg_ffi.CgRuntime(self._l1_so, self._l1_dir, device_id=0) as rt:
            sym = rt.select_variant("norm_quant", m_rows, d_dim, d_dim)
            stream = rt.stream_create()
            allocs: list[int] = []
            raw_a = 0
            gexec = 0
            try:
                def _a(nb: int) -> int:
                    p = rt.alloc(max(256, nb))
                    allocs.append(p)
                    return p

                d_xq = _a(len(x_q))
                d_xsc = _a(len(x_sc))
                d_gam = _a(len(gamma))
                d_yq_a = _a(yq_bytes)
                d_ysc_a = _a(ysc_bytes)
                d_yq_b = _a(yq_bytes)
                d_ysc_b = _a(ysc_bytes)
                rt.h2d(d_xq, x_q)
                rt.h2d(d_xsc, x_sc)
                rt.h2d(d_gam, gamma)
                rt.memset_zero(d_yq_a, yq_bytes)
                rt.memset_zero(d_ysc_a, ysc_bytes)
                rt.memset_zero(d_yq_b, yq_bytes)
                rt.memset_zero(d_ysc_b, ysc_bytes)

                # Eager reference into A
                self._launch_norm_quant(rt, sym, m_rows, d_dim, d_xq, d_xsc, d_gam, d_yq_a, d_ysc_a, stream)
                rt.sync(stream)
                ref_yq = rt.d2h(d_yq_a, yq_bytes)
                ref_ysc = rt.d2h(d_ysc_a, ysc_bytes)
                self.assertNotEqual(ref_yq, bytes(yq_bytes))
                self.assertNotEqual(ref_ysc, bytes(ysc_bytes))

                # Capture initial graph targeting buffer A via raw capture + instantiate
                rt.memset_zero_async(d_yq_a, yq_bytes, stream)
                rt.memset_zero_async(d_ysc_a, ysc_bytes, stream)
                rt.graph_begin_capture(stream)
                self._launch_norm_quant(rt, sym, m_rows, d_dim, d_xq, d_xsc, d_gam, d_yq_a, d_ysc_a, stream)
                raw_a = rt.graph_end_capture_raw(stream)
                gexec = rt.graph_instantiate(raw_a)
                rt.graph_raw_destroy(raw_a)
                raw_a = 0

                rt.graph_launch(gexec, stream)
                rt.sync(stream)
                self.assertEqual(rt.d2h(d_yq_a, yq_bytes), ref_yq)
                self.assertEqual(rt.d2h(d_ysc_a, ysc_bytes), ref_ysc)
                self.assertEqual(rt.d2h(d_yq_b, yq_bytes), bytes(yq_bytes))

                # Clear both A and B, update gexec IN PLACE to write buffer B
                rt.memset_zero_async(d_yq_a, yq_bytes, stream)
                rt.memset_zero_async(d_ysc_a, ysc_bytes, stream)
                rt.memset_zero_async(d_yq_b, yq_bytes, stream)
                rt.memset_zero_async(d_ysc_b, ysc_bytes, stream)

                rt.graph_begin_capture(stream)
                self._launch_norm_quant(rt, sym, m_rows, d_dim, d_xq, d_xsc, d_gam, d_yq_b, d_ysc_b, stream)
                rc, reinstantiated = rt.graph_update_from_capture(gexec, stream)
                self.assertEqual(rc, 0)
                self.assertFalse(reinstantiated)

                rt.graph_launch(gexec, stream)
                rt.sync(stream)
                self.assertEqual(rt.d2h(d_yq_b, yq_bytes), ref_yq, "updated graph failed to write buffer B y_q")
                self.assertEqual(rt.d2h(d_ysc_b, ysc_bytes), ref_ysc, "updated graph failed to write buffer B y_sc")
                self.assertEqual(rt.d2h(d_yq_a, yq_bytes), bytes(yq_bytes), "buffer A must stay untouched after swap")
                self.assertEqual(rt.d2h(d_ysc_a, ysc_bytes), bytes(ysc_bytes), "buffer A scale must stay untouched")

                # Topology mismatch: capture 2 kernels instead of 1 -> must fail closed returning -2
                rt.graph_begin_capture(stream)
                self._launch_norm_quant(rt, sym, m_rows, d_dim, d_xq, d_xsc, d_gam, d_yq_a, d_ysc_a, stream)
                self._launch_norm_quant(rt, sym, m_rows, d_dim, d_xq, d_xsc, d_gam, d_yq_b, d_ysc_b, stream)
                rc_mm, _ = rt.graph_update_from_capture(gexec, stream)
                self.assertEqual(rc_mm, -2, f"expected -2 on topology mismatch, got {rc_mm}")

                # Verify existing gexec remains intact and usable (still targets buffer B)
                rt.memset_zero_async(d_yq_a, yq_bytes, stream)
                rt.memset_zero_async(d_yq_b, yq_bytes, stream)
                rt.memset_zero_async(d_ysc_b, ysc_bytes, stream)
                rt.graph_launch(gexec, stream)
                rt.sync(stream)
                self.assertEqual(rt.d2h(d_yq_b, yq_bytes), ref_yq)
                self.assertEqual(rt.d2h(d_ysc_b, ysc_bytes), ref_ysc)
                self.assertEqual(rt.d2h(d_yq_a, yq_bytes), bytes(yq_bytes))
            finally:
                if raw_a:
                    rt.graph_raw_destroy(raw_a)
                if gexec:
                    rt.graph_destroy(gexec)
                rt.stream_destroy(stream)
                for p in allocs:
                    rt.free(p)


if __name__ == "__main__":
    unittest.main()
