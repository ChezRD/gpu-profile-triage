"""Contract tests for Rust 2024 FFI, Python codec FFI + DLPack, and 1:1 C11/Python R-D/EAR/TOPS planner."""
from __future__ import annotations

import ctypes
import importlib.util
import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SKILL_DIR = Path(__file__).resolve().parents[3]
SCRIPTS_DIR = SKILL_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

EXPECTED_STRUCT_SIZES: dict[str, int] = {
    "CgWeightDesc": 192,
    "CgActDesc": 80,
    "CgCodecInfo": 64,
    "CgWeightLayoutBytes": 104,
    "CgLinearOpts": 32,
    "CgRequantEdgeInfo": 40,
    "CgRequantDesc": 120,
    "CgRequantWorkspaceReq": 48,
    "CgRequantStats": 64,
    "CgHessianView": 88,
    "CgTensorCodecCost": 40,
    "CgTensorSensitivity": 48,
    "CgPlanBudget": 32,
    "CgTensorCodecChoice": 32,
}


def _load_py_module(path: Path, mod_name: str):
    spec = importlib.util.spec_from_file_location(mod_name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_dlpack_capsule(
    buf_ptr: int,
    shape: tuple[int, ...],
    strides: tuple[int, ...] | None = None,
    byte_offset: int = 0,
):
    class DLDevice(ctypes.Structure):
        _fields_ = [("device_type", ctypes.c_int32), ("device_id", ctypes.c_int32)]

    class DLDataType(ctypes.Structure):
        _fields_ = [("code", ctypes.c_uint8), ("bits", ctypes.c_uint8), ("lanes", ctypes.c_uint16)]

    class DLTensor(ctypes.Structure):
        _fields_ = [
            ("data", ctypes.c_void_p),
            ("device", DLDevice),
            ("ndim", ctypes.c_int32),
            ("dtype", DLDataType),
            ("shape", ctypes.POINTER(ctypes.c_int64)),
            ("strides", ctypes.POINTER(ctypes.c_int64)),
            ("byte_offset", ctypes.c_uint64),
        ]

    class DLManagedTensor(ctypes.Structure):
        _fields_ = [
            ("dl_tensor", DLTensor),
            ("manager_ctx", ctypes.c_void_p),
            ("deleter", ctypes.c_void_p),
        ]

    shape_arr = (ctypes.c_int64 * len(shape))(*shape)
    strides_arr = (ctypes.c_int64 * len(strides))(*strides) if strides is not None else None
    mt = DLManagedTensor()
    mt.dl_tensor.data = ctypes.c_void_p(buf_ptr)
    mt.dl_tensor.device = DLDevice(2, 0)
    mt.dl_tensor.ndim = len(shape)
    mt.dl_tensor.dtype = DLDataType(0, 8, 1)
    mt.dl_tensor.shape = ctypes.cast(shape_arr, ctypes.POINTER(ctypes.c_int64))
    mt.dl_tensor.strides = (
        ctypes.cast(strides_arr, ctypes.POINTER(ctypes.c_int64)) if strides_arr is not None else None
    )
    mt.dl_tensor.byte_offset = byte_offset
    mt.manager_ctx = None
    mt.deleter = None

    py_cap_new = ctypes.pythonapi.PyCapsule_New
    py_cap_new.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]
    py_cap_new.restype = ctypes.py_object
    cap = py_cap_new(ctypes.byref(mt), b"dltensor", None)
    return cap, (mt, shape_arr, strides_arr)


class _DummyDlpackTensor:
    def __init__(self, cap: object, keepalive: object) -> None:
        self._cap = cap
        self._keepalive = keepalive

    def __dlpack__(self, stream: object = None) -> object:
        return self._cap


class RustPythonFfiAndAllocatorTests(unittest.TestCase):
    def _build_abi_shared_lib(self, out_dir: Path) -> Path:
        from gpu_diag_lib.codegen_abi_gen import (
            render_cg_codec_abi_h,
            render_cg_codec_table_c,
            render_cg_requant_abi_h,
            render_cg_requant_plan_c,
            render_cg_requant_table_c,
        )

        (out_dir / "cg_codec_abi.h").write_text(render_cg_codec_abi_h(), encoding="utf-8")
        (out_dir / "cg_requant_abi.h").write_text(render_cg_requant_abi_h(), encoding="utf-8")
        (out_dir / "cg_codec_table.c").write_text(render_cg_codec_table_c(), encoding="utf-8")
        (out_dir / "cg_requant_table.c").write_text(render_cg_requant_table_c(), encoding="utf-8")
        (out_dir / "cg_requant_plan.c").write_text(render_cg_requant_plan_c(), encoding="utf-8")
        so_path = out_dir / "libcg_abi_test.so"
        res = subprocess.run(
            [
                "cc",
                "-std=c11",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-Wpadded",
                "-shared",
                "-fPIC",
                str(out_dir / "cg_codec_table.c"),
                str(out_dir / "cg_requant_table.c"),
                str(out_dir / "cg_requant_plan.c"),
                "-I",
                str(out_dir),
                "-o",
                str(so_path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, res.stderr)
        return so_path

    def _run_c_plan(self, mod, so_path: Path, tensors, costs, budget, allowed):
        lib = ctypes.CDLL(str(so_path))
        lib.cg_codec_from_name.argtypes = [ctypes.c_char_p]
        lib.cg_codec_from_name.restype = ctypes.c_uint32
        lib.cg_requant_plan_mixed_bpw.argtypes = [
            ctypes.POINTER(mod.CgTensorSensitivity),
            ctypes.c_int32,
            ctypes.POINTER(mod.CgTensorCodecCost),
            ctypes.c_int32,
            ctypes.POINTER(mod.CgPlanBudget),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_int32,
            ctypes.POINTER(mod.CgTensorCodecChoice),
        ]
        lib.cg_requant_plan_mixed_bpw.restype = ctypes.c_int32

        t_arr = (mod.CgTensorSensitivity * len(tensors))(*tensors)
        c_arr = (mod.CgTensorCodecCost * len(costs))(*costs) if costs else None
        a_arr = (ctypes.c_uint32 * len(allowed))(*allowed)
        out_arr = (mod.CgTensorCodecChoice * len(tensors))()
        rc = lib.cg_requant_plan_mixed_bpw(
            t_arr,
            len(tensors),
            c_arr,
            len(costs),
            ctypes.byref(budget),
            a_arr,
            len(allowed),
            out_arr,
        )
        return rc, list(out_arr)

    def _codec_id(self, name: str) -> int:
        from gpu_diag_lib.config_loader import load_codecs_cfg

        return int(load_codecs_cfg()["weight_codecs"][name]["codec_id"])

    def test_rust_ffi_compiles_edition_2024_and_calls_c_shared_lib(self) -> None:
        from gpu_diag_lib.codegen_abi_gen import render_cg_ffi_rs

        rs_src = render_cg_ffi_rs()
        self.assertIn('unsafe extern "C"', rs_src)
        self.assertIn("// SAFETY:", rs_src)
        self.assertIn("#[must_use]", rs_src)
        self.assertIn("CgRequantDesc", rs_src)
        self.assertIn("CgHessianView", rs_src)
        self.assertNotIn("extern crate ", rs_src)
        self.assertNotIn("#[allow(", rs_src)
        self.assertIn("pub fn linear_exec(", rs_src)
        self.assertIn("offset_of!(CgRequantDesc, holdout_flags) == 116", rs_src)
        self.assertIn("offset_of!(CgHessianView, h_out_ptr) == 80", rs_src)

        with tempfile.TemporaryDirectory(prefix="cg_rs_ffi_") as td:
            d = Path(td)
            so_path = self._build_abi_shared_lib(d)
            rs_path = d / "cg_ffi.rs"
            rs_path.write_text(rs_src, encoding="utf-8")
            lib_r = d / "libcg_ffi.rlib"
            res = subprocess.run(
                [
                    "rustc",
                    "--edition",
                    "2024",
                    "--crate-type",
                    "lib",
                    "--deny",
                    "warnings",
                    str(rs_path),
                    "-o",
                    str(lib_r),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 0, res.stderr)

            driver = d / "driver.rs"
            driver.write_text(
                f"""
extern crate cg_ffi;
use std::path::Path;
fn main() {{
    let lib = cg_ffi::CgCodecLib::open(Path::new({json.dumps(str(so_path))})).expect("dlopen");
    let cid = lib.codec_from_name("int4_g128").expect("lookup");
    assert_eq!(cid, 20);
    assert_eq!(lib.codec_to_name(cid), Some("int4_g128"));
    let info = lib.codec_query(cid).expect("query");
    assert_eq!(info.bpw_x1000, 4125);
    let mut w = cg_ffi::CgWeightDesc::new(cid, 16, 128);
    w.codec_id = lib.codec_from_name("fq2").expect("fq2");
    w.layout_id = cg_ffi::CG_LAYOUT_TILE_16X16;
    let lb = lib.weight_layout_bytes(&w).expect("layout");
    assert_eq!(lb.data_bytes, 512);
    let edge = lib.requant_classify(cg_ffi::RequantClassifyQuery {{
        src_codec: lib.codec_from_name("fp8_e4m3_b128").expect("fp8"),
        dst_codec: cid,
        src_basis_id: cg_ffi::CG_BASIS_NONE,
        dst_basis_id: cg_ffi::CG_BASIS_FWHT_128,
        src_layout_id: cg_ffi::CG_LAYOUT_ROW_MAJOR,
        dst_layout_id: cg_ffi::CG_LAYOUT_FLAT_K16B,
        svd_rank: 0,
    }}).expect("classify");
    assert_eq!(edge.edge_kind, cg_ffi::CG_EDGE_SAFE_DOWNQUANT);
    assert_eq!(edge.needs_hessian, 1);
    let x = cg_ffi::CgActDesc {{
        struct_size: core::mem::size_of::<cg_ffi::CgActDesc>() as u32,
        abi_version: cg_ffi::CG_CODEC_ABI_VERSION,
        ..Default::default()
    }};
    let mut y = x;
    assert_eq!(
        lib.linear_exec(core::ptr::null(), &x, &w, None, &mut y, 0, 0, None, core::ptr::null_mut()),
        Err(cg_ffi::CgError::SymbolMissing("cg_linear_exec"))
    );
    let ts = [cg_ffi::CgTensorSensitivity {{
        struct_size: 48, abi_version: 1, tensor_id: 0, role_class: 0,
        n_rows: 4096, k_cols: 4096, min_codec_id: 0, max_codec_id: 0,
        cost_offset: 0, cost_count: 0, sensitivity_kl_per_bit: 0.001,
    }}];
    let budget = cg_ffi::CgPlanBudget {{
        struct_size: 32, abi_version: 1, target_bytes: 16 * 1024 * 1024,
        target_ear_floor: 0.0, max_cvar10_tv: 0.0, flags: 0, _pad0: 0,
    }};
    let choices = lib.requant_plan_mixed_bpw(&ts, &[], &budget, &[cid]).expect("plan");
    assert_eq!(choices.len(), 1);
    assert_eq!(choices[0].chosen_codec_id, cid);
    println!("RUST_FFI_LIVE_OK");
}}
""",
                encoding="utf-8",
            )
            exe = d / "driver"
            r_drv = subprocess.run(
                [
                    "rustc",
                    "--edition",
                    "2024",
                    "--deny",
                    "warnings",
                    "--extern",
                    f"cg_ffi={lib_r}",
                    str(driver),
                    "-o",
                    str(exe),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(r_drv.returncode, 0, r_drv.stderr)
            r_run = subprocess.run([str(exe)], capture_output=True, text=True, check=False)
            self.assertEqual(r_run.returncode, 0, r_run.stderr + r_run.stdout)
            self.assertIn("RUST_FFI_LIVE_OK", r_run.stdout)

            # Live C stub cg_linear_exec + CgRuntime lifecycle call via Rust CgCodecLib::open_runtime
            stub_c = d / "linear_stub.c"
            stub_c.write_text(
                '#include "cg_codec_abi.h"\n'
                '#include <string.h>\n'
                'typedef struct CgLiveGpuProfile {\n'
                '    _Alignas(64) int32_t sm_major; int32_t sm_minor; int32_t sm_count; int32_t l2_bytes;\n'
                '    int32_t max_smem_per_sm; int32_t max_smem_optin; int32_t reserved_smem_per_cta;\n'
                '    int32_t max_warps_per_sm; int32_t max_ctas_per_sm; int32_t fp32_to_int8_ratio_x10;\n'
                '    uint32_t isa_op_mask; int32_t async_engine_count; int32_t has_live_tensor_cores;\n'
                '    int32_t live_ratio_override_x10; int32_t reserved[2];\n'
                '} CgLiveGpuProfile;\n'
                'struct CgRuntimeCtx { int32_t dev; int32_t closed; };\n'
                'static struct CgRuntimeCtx g_ctx = {0, 0};\n'
                'int32_t cg_runtime_open(int32_t dev, const char* bdir, const char* cache, CgRuntimeCtx** out) {\n'
                '    (void)cache;\n'
                '    if (!bdir || !out) { return -1; }\n'
                '    g_ctx.dev = dev; g_ctx.closed = 0; *out = &g_ctx; return 0;\n'
                '}\n'
                'void cg_runtime_close(CgRuntimeCtx* ctx) { if (ctx) { ctx->closed = 1; } }\n'
                'int32_t cg_runtime_get_profile(const CgRuntimeCtx* ctx, CgLiveGpuProfile* p) {\n'
                '    if (!ctx || !p) { return -1; }\n'
                '    memset(p, 0, sizeof(*p)); p->sm_major = 8; p->sm_minor = 9; p->sm_count = 34; return 0;\n'
                '}\n'
                'const char* cg_runtime_active_rung(const CgRuntimeCtx* ctx) { return ctx ? "r2b_ada" : NULL; }\n'
                'int32_t cg_runtime_device_id(const CgRuntimeCtx* ctx) { return ctx ? ctx->dev : -1; }\n'
                'int32_t cg_runtime_module_count(const CgRuntimeCtx* ctx) { return ctx ? 7 : -1; }\n'
                'int32_t cg_runtime_has_role(const CgRuntimeCtx* ctx, const char* r) { return (ctx && r && strcmp(r, "proj") == 0) ? 1 : 0; }\n'
                'int32_t cg_runtime_select_variant(const CgRuntimeCtx* ctx, const char* r, int32_t m, int32_t n, int32_t k, const char** sym) {\n'
                '    (void)m; (void)n; (void)k;\n'
                '    if (!ctx || !r || !sym) { return -1; }\n'
                '    *sym = "k_proj_v0"; return 0;\n'
                '}\n'
                'int32_t cg_linear_exec(const CgRuntimeCtx* ctx, const CgActDesc* x, const CgWeightDesc* w, '
                'const CgActDesc* res_opt, CgActDesc* y, uint64_t sp, uint64_t sb, const CgLinearOpts* opts, void* st) {\n'
                '    (void)res_opt; (void)sp; (void)sb; (void)opts; (void)st;\n'
                '    if (!ctx || !x || !w || !y) { return CG_ERR_INVALID_ARG; }\n'
                '    y->m_tokens = x->m_tokens; y->dim = w->n_rows; return CG_ERR_OK;\n'
                '}\n',
                encoding="utf-8",
            )
            stub_so = d / "libcg_abi_stub.so"
            r_sc = subprocess.run(
                ["cc", "-std=c11", "-Wall", "-Wextra", "-Werror", "-Wpadded", "-shared", "-fPIC",
                 str(d / "cg_codec_table.c"), str(d / "cg_requant_table.c"), str(d / "cg_requant_plan.c"),
                 str(stub_c), "-I", str(d), "-o", str(stub_so)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(r_sc.returncode, 0, r_sc.stderr)
            drv_lin = d / "driver_lin.rs"
            drv_lin.write_text(
                f"""
extern crate cg_ffi;
use std::path::Path;
fn main() {{
    let lib = cg_ffi::CgCodecLib::open(Path::new({json.dumps(str(stub_so))})).expect("dlopen");
    let rt = lib.open_runtime(0, Path::new("/tmp/bundle"), None).expect("open_runtime");
    assert_eq!(rt.active_rung().expect("rung"), "r2b_ada");
    assert_eq!(rt.device_id().expect("dev"), 0);
    assert_eq!(rt.module_count().expect("mods"), 7);
    assert!(rt.has_role("proj").expect("has_role"));
    assert!(!rt.has_role("missing").expect("has_role_missing"));
    assert_eq!(rt.select_variant("proj", 16, 128, 64).expect("sel"), "k_proj_v0");
    let prof = rt.profile().expect("profile");
    assert_eq!((prof.sm_major, prof.sm_minor, prof.sm_count), (8, 9, 34));
    let cid = lib.codec_from_name("int4_g128").expect("cid");
    let x = cg_ffi::CgActDesc {{
        struct_size: core::mem::size_of::<cg_ffi::CgActDesc>() as u32,
        abi_version: cg_ffi::CG_CODEC_ABI_VERSION,
        m_tokens: 7,
        ..Default::default()
    }};
    let w = cg_ffi::CgWeightDesc::new(cid, 128, 64);
    let mut y = x;
    rt.linear_exec(&x, &w, None, &mut y, 0, 0, None, core::ptr::null_mut()).expect("linear_exec");
    assert_eq!(y.m_tokens, 7);
    assert_eq!(y.dim, 128);
    drop(rt);
    println!("RUST_LINEAR_EXEC_OK");
}}
""",
                encoding="utf-8",
            )
            exe_lin = d / "driver_lin"
            r_ld = subprocess.run(
                ["rustc", "--edition", "2024", "--deny", "warnings", "--extern", f"cg_ffi={lib_r}", str(drv_lin), "-o", str(exe_lin)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(r_ld.returncode, 0, r_ld.stderr)
            r_lr = subprocess.run([str(exe_lin)], capture_output=True, text=True, check=False)
            self.assertEqual(r_lr.returncode, 0, r_lr.stderr + r_lr.stdout)
            self.assertIn("RUST_LINEAR_EXEC_OK", r_lr.stdout)

    def test_rust_ffi_mutated_struct_offset_fails_rustc_compile_assert(self) -> None:
        from gpu_diag_lib.codegen_abi_gen import render_cg_codec_ffi_py, render_cg_ffi_rs

        rs_src = render_cg_ffi_rs()
        for old, new in (
            ("size_of::<CgRequantDesc>() == 120", "size_of::<CgRequantDesc>() == 116"),
            ("offset_of!(CgRequantDesc, holdout_flags) == 116", "offset_of!(CgRequantDesc, holdout_flags) == 112"),
            ("offset_of!(CgHessianView, h_out_ptr) == 80", "offset_of!(CgHessianView, h_out_ptr) == 72"),
        ):
            mutated = rs_src.replace(old, new, 1)
            self.assertNotEqual(rs_src, mutated)
            with tempfile.TemporaryDirectory(prefix="cg_rs_mut_") as td:
                d = Path(td)
                p = d / "cg_ffi.rs"
                p.write_text(mutated, encoding="utf-8")
                res = subprocess.run(
                    ["rustc", "--edition", "2024", "--crate-type", "lib", str(p), "-o", str(d / "lib.rlib")],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertNotEqual(res.returncode, 0, f"expected compile-time assert failure for {old}")

        py_src = render_cg_codec_ffi_py()
        self.assertIn("assert CgRequantDesc.holdout_flags.offset == 116", py_src)
        self.assertIn("assert CgHessianView.h_out_ptr.offset == 80", py_src)
        py_mut = py_src.replace("assert CgRequantDesc.holdout_flags.offset == 116", "assert CgRequantDesc.holdout_flags.offset == 112", 1)
        with tempfile.TemporaryDirectory(prefix="cg_py_mut_") as td:
            pm = Path(td) / "cg_codec_ffi_mut.py"
            pm.write_text(py_mut, encoding="utf-8")
            with self.assertRaises(AssertionError):
                _load_py_module(pm, "cg_codec_ffi_mut_test")

    def test_python_codec_ffi_structs_and_dlpack_contiguity_guards(self) -> None:
        from gpu_diag_lib.codegen_abi_gen import render_cg_codec_ffi_py

        src = render_cg_codec_ffi_py()
        self.assertNotIn("import torch", src)
        self.assertNotIn("import numpy", src)
        self.assertNotIn("import cupy", src)

        with tempfile.TemporaryDirectory(prefix="cg_py_ffi_") as td:
            p = Path(td) / "cg_codec_ffi.py"
            p.write_text(src, encoding="utf-8")
            mod = _load_py_module(p, "cg_codec_ffi_test")
            for name, sz in EXPECTED_STRUCT_SIZES.items():
                cls = getattr(mod, name)
                self.assertEqual(ctypes.sizeof(cls), sz, name)
                self.assertEqual(cls.struct_size.offset, 0, name)
                self.assertEqual(cls.abi_version.offset, 4, name)

            raw_buf = (ctypes.c_uint8 * 512)()
            base_ptr = ctypes.addressof(raw_buf)
            cap_ok, ka_ok = _make_dlpack_capsule(base_ptr, (4, 64), (64, 1), byte_offset=16)
            act = mod.CgActDesc.from_dlpack(_DummyDlpackTensor(cap_ok, ka_ok), dtype_id=mod.CG_DTYPE_I8_UE8M7)
            self.assertEqual(act.struct_size, ctypes.sizeof(mod.CgActDesc))
            self.assertEqual(act.abi_version, mod.CG_CODEC_ABI_VERSION)
            self.assertEqual(act.m_tokens, 4)
            self.assertEqual(act.dim, 64)
            self.assertEqual(act.data_ptr, base_ptr + 16)

            cap_bad, ka_bad = _make_dlpack_capsule(base_ptr, (4, 64), (1, 4))
            with self.assertRaises(ValueError):
                mod.CgActDesc.from_dlpack(_DummyDlpackTensor(cap_bad, ka_bad), dtype_id=mod.CG_DTYPE_I8_UE8M7)

            cap_3d, ka_3d = _make_dlpack_capsule(base_ptr, (2, 4, 8))
            with self.assertRaises(ValueError):
                mod.CgActDesc.from_dlpack(_DummyDlpackTensor(cap_3d, ka_3d), dtype_id=mod.CG_DTYPE_I8_UE8M7)

            # 1D and 2D with strides=None succeed cleanly
            cap_1d, ka_1d = _make_dlpack_capsule(base_ptr, (64,), None)
            act_1d = mod.CgActDesc.from_dlpack(_DummyDlpackTensor(cap_1d, ka_1d), dtype_id=mod.CG_DTYPE_I8_UE8M7)
            self.assertEqual((act_1d.m_tokens, act_1d.dim, act_1d.data_ptr), (1, 64, base_ptr))

            cap_2d_ns, ka_2d_ns = _make_dlpack_capsule(base_ptr, (3, 32), None)
            act_2d_ns = mod.CgActDesc.from_dlpack(_DummyDlpackTensor(cap_2d_ns, ka_2d_ns), dtype_id=mod.CG_DTYPE_I8_UE8M7)
            self.assertEqual((act_2d_ns.m_tokens, act_2d_ns.dim), (3, 32))

            # Null data pointer (0) must fail closed
            cap_null, ka_null = _make_dlpack_capsule(0, (4, 16), None, byte_offset=0)
            with self.assertRaises(ValueError):
                mod.CgActDesc.from_dlpack(_DummyDlpackTensor(cap_null, ka_null), dtype_id=mod.CG_DTYPE_I8_UE8M7)

            # Invalid capsule name / non-capsule must fail closed
            py_cap_new = ctypes.pythonapi.PyCapsule_New
            py_cap_new.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p]
            py_cap_new.restype = ctypes.py_object
            bad_cap = py_cap_new(ctypes.c_void_p(base_ptr), b"not_dltensor", None)
            with self.assertRaises(ValueError):
                mod.CgActDesc.from_dlpack(bad_cap, dtype_id=mod.CG_DTYPE_I8_UE8M7)
            with self.assertRaises(ValueError):
                mod.CgActDesc.from_dlpack(object(), dtype_id=mod.CG_DTYPE_I8_UE8M7)

    def test_python_cg_ffi_stays_under_loc_limit_and_emits_codec_ffi(self) -> None:
        from gpu_diag_lib.codegen_py_demo import emit_py_demo

        cg_ffi_p = SKILL_DIR / "templates" / "common" / "bindings" / "python" / "cg_ffi.py"
        loc = len(cg_ffi_p.read_text(encoding="utf-8").splitlines())
        self.assertLessEqual(loc, 1500, f"cg_ffi.py is {loc} LOC")
        with tempfile.TemporaryDirectory(prefix="cg_py_emit_") as td:
            out_dir = Path(td)
            paths = emit_py_demo(out_dir)
            names = {p.name for p in paths}
            self.assertIn("cg_ffi.py", names)
            self.assertIn("cg_codec_ffi.py", names)
            txt = (out_dir / "bindings" / "python" / "cg_ffi.py").read_text(encoding="utf-8")
            self.assertIn("hasattr(lib, \"cg_last_error_str\")", txt)
            self.assertIn("hasattr(lib, \"cg_requant_plan_mixed_bpw\")", txt)

    def test_planner_byte_cap_mode_c_and_python_parity(self) -> None:
        from gpu_diag_lib.codegen_abi_gen import render_cg_codec_ffi_py
        from gpu_diag_lib.codegen_requant_plan import plan_mixed_bpw

        with tempfile.TemporaryDirectory(prefix="cg_plan_bc_") as td:
            d = Path(td)
            so_path = self._build_abi_shared_lib(d)
            py_p = d / "cg_codec_ffi.py"
            py_p.write_text(render_cg_codec_ffi_py(), encoding="utf-8")
            mod = _load_py_module(py_p, "cg_codec_ffi_plan_bc")

            allowed = [self._codec_id("fq2"), self._codec_id("int4_g128"), self._codec_id("int6_g128_peel")]
            # 35B MoE scale synthetic mix under 12.5 GB cap (4 large tensors representing blocks)
            tensors = [
                mod.CgTensorSensitivity(
                    struct_size=48, abi_version=1, tensor_id=i, role_class=i % 2,
                    n_rows=32768, k_cols=32768, min_codec_id=0, max_codec_id=0,
                    cost_offset=0, cost_count=0,
                    sensitivity_kl_per_bit=0.001 * (1 + i * 3),
                )
                for i in range(6)
            ]
            # 6 * 32768 * 32768 elems = 6.44B elems -> at ~2 bpw ~1.6 GB, at 4.125 bpw ~3.32 GB
            # Use 24 tensors (25.77B elems -> 2 bpw = 6.44 GB, 4.125 bpw = 13.28 GB) with 12.5 GB cap!
            tensors = [
                mod.CgTensorSensitivity(
                    struct_size=48, abi_version=1, tensor_id=i, role_class=i % 2,
                    n_rows=32768, k_cols=32768, min_codec_id=0, max_codec_id=0,
                    cost_offset=0, cost_count=0,
                    sensitivity_kl_per_bit=0.0002 * (1 + i),
                )
                for i in range(24)
            ]
            target_bytes = int(12.5 * (1024**3))
            budget = mod.CgPlanBudget(
                struct_size=32, abi_version=1, target_bytes=target_bytes,
                target_ear_floor=0.0, max_cvar10_tv=0.0, flags=0, _pad0=0,
            )
            rc_c, out_c = self._run_c_plan(mod, so_path, tensors, [], budget, allowed)
            rc_p, out_p = plan_mixed_bpw(tensors, [], budget, allowed)
            self.assertEqual(rc_c, 0)
            self.assertEqual(rc_p, 0)
            self.assertLessEqual(sum(x.est_bytes for x in out_c), target_bytes)
            for c_ch, p_ch in zip(out_c, out_p, strict=True):
                self.assertEqual(c_ch.tensor_id, p_ch.tensor_id)
                self.assertEqual(c_ch.chosen_codec_id, p_ch.chosen_codec_id)
                self.assertEqual(c_ch.svd_rank, p_ch.svd_rank)
                self.assertEqual(c_ch.est_bytes, p_ch.est_bytes)
                self.assertTrue(math.isclose(c_ch.est_delta_ear, p_ch.est_delta_ear, rel_tol=1e-5, abs_tol=1e-6))

    def test_planner_slq_dl_ear_cvar_and_shapley_parity(self) -> None:
        from gpu_diag_lib.codegen_abi_gen import render_cg_codec_ffi_py
        from gpu_diag_lib.codegen_requant_plan import plan_mixed_bpw

        with tempfile.TemporaryDirectory(prefix="cg_plan_slq_") as td:
            d = Path(td)
            so_path = self._build_abi_shared_lib(d)
            py_p = d / "cg_codec_ffi.py"
            py_p.write_text(render_cg_codec_ffi_py(), encoding="utf-8")
            mod = _load_py_module(py_p, "cg_codec_ffi_plan_slq")

            c_fq2 = self._codec_id("fq2")
            c_int4 = self._codec_id("int4_g128")
            c_int6 = self._codec_id("int6_g128_peel")
            allowed = [c_fq2, c_int4, c_int6]
            # Without Shapley, fq2 looks cheap enough; with interaction_adj=+0.03 it breaks target_ear_floor=0.99.
            # With max_cvar10_tv=0.05, fq2 (cvar=0.08) is rejected directly for tensor 1.
            costs = [
                mod.CgTensorCodecCost(40, 1, 0, c_fq2, 0, 0, 0.005, 0.02, 0.04, 0.030),
                mod.CgTensorCodecCost(40, 1, 0, c_int4, 0, 0, 0.004, 0.01, 0.02, 0.000),
                mod.CgTensorCodecCost(40, 1, 1, c_fq2, 0, 0, 0.002, 0.01, 0.08, 0.000),
                mod.CgTensorCodecCost(40, 1, 1, c_int4, 0, 0, 0.003, 0.01, 0.03, 0.000),
            ]
            tensors = [
                mod.CgTensorSensitivity(48, 1, 0, 0, 4096, 4096, 0, 0, 0, 2, 0.01),
                mod.CgTensorSensitivity(48, 1, 1, 0, 4096, 4096, 0, 0, 2, 2, 0.01),
            ]
            budget = mod.CgPlanBudget(
                struct_size=32, abi_version=1, target_bytes=0,
                target_ear_floor=0.99, max_cvar10_tv=0.05,
                flags=mod.CG_PLAN_OPTIMIZE_EAR | mod.CG_PLAN_USE_SHAPLEY_INTERACTION, _pad0=0,
            )
            rc_c, out_c = self._run_c_plan(mod, so_path, tensors, costs, budget, allowed)
            rc_p, out_p = plan_mixed_bpw(tensors, costs, budget, allowed)
            self.assertEqual(rc_c, 0)
            self.assertEqual(rc_p, 0)
            self.assertEqual(out_c[0].chosen_codec_id, c_int4)
            self.assertEqual(out_c[1].chosen_codec_id, c_int4)
            self.assertEqual([x.chosen_codec_id for x in out_c], [x.chosen_codec_id for x in out_p])
            self.assertTrue(math.isclose(out_c[0].est_delta_ear, out_p[0].est_delta_ear, abs_tol=1e-6))

    def test_planner_prefer_asymmetric_penalty_parity(self) -> None:
        from gpu_diag_lib.codegen_abi_gen import render_cg_codec_ffi_py
        from gpu_diag_lib.codegen_requant_plan import plan_mixed_bpw

        with tempfile.TemporaryDirectory(prefix="cg_plan_asym_") as td:
            d = Path(td)
            so_path = self._build_abi_shared_lib(d)
            py_p = d / "cg_codec_ffi.py"
            py_p.write_text(render_cg_codec_ffi_py(), encoding="utf-8")
            mod = _load_py_module(py_p, "cg_codec_ffi_plan_asym")

            c_sym = self._codec_id("w4a4")            # T3, 4.125b, symmetric
            c_asym = self._codec_id("awq_u4_zp_g128") # T3, 4.250b, asymmetric
            allowed = [c_sym, c_asym]
            # Symmetric is smaller & looks better raw (0.008 vs 0.009), so without 1.44x penalty planner keeps w4a4.
            # With CG_PLAN_PREFER_ASYMMETRIC, w4a4 pays 0.008*1.44 = 0.01152 (> 0.01 budget drop), forcing awq_u4_zp_g128!
            costs = [
                mod.CgTensorCodecCost(40, 1, 0, c_sym, 0, 0, 0.008, 0.01, 0.02, 0.0),
                mod.CgTensorCodecCost(40, 1, 0, c_asym, 0, 0, 0.009, 0.01, 0.02, 0.0),
            ]
            tensors = [mod.CgTensorSensitivity(48, 1, 0, 0, 4096, 4096, 0, 0, 0, 2, 0.01)]
            budget_asym = mod.CgPlanBudget(
                struct_size=32, abi_version=1, target_bytes=0,
                target_ear_floor=0.99, max_cvar10_tv=0.0,
                flags=mod.CG_PLAN_OPTIMIZE_EAR | mod.CG_PLAN_PREFER_ASYMMETRIC, _pad0=0,
            )
            budget_raw = mod.CgPlanBudget(
                struct_size=32, abi_version=1, target_bytes=0,
                target_ear_floor=0.99, max_cvar10_tv=0.0,
                flags=mod.CG_PLAN_OPTIMIZE_EAR, _pad0=0,
            )
            rc_c, out_c = self._run_c_plan(mod, so_path, tensors, costs, budget_asym, allowed)
            rc_p, out_p = plan_mixed_bpw(tensors, costs, budget_asym, allowed)
            rc_raw, out_raw = self._run_c_plan(mod, so_path, tensors, costs, budget_raw, allowed)
            self.assertEqual(rc_c, 0)
            self.assertEqual(rc_p, 0)
            self.assertEqual(rc_raw, 0)
            self.assertEqual(out_raw[0].chosen_codec_id, c_sym)
            self.assertEqual(out_c[0].chosen_codec_id, c_asym)
            self.assertEqual(out_p[0].chosen_codec_id, c_asym)
            self.assertLess(out_c[0].est_delta_ear, 0.010)

    def test_planner_enforce_tops_floor_excludes_dominated_and_handles_l24(self) -> None:
        from gpu_diag_lib.codegen_abi_gen import render_cg_codec_ffi_py
        from gpu_diag_lib.codegen_requant_plan import plan_mixed_bpw

        with tempfile.TemporaryDirectory(prefix="cg_plan_tops_") as td:
            d = Path(td)
            so_path = self._build_abi_shared_lib(d)
            py_p = d / "cg_codec_ffi.py"
            py_p.write_text(render_cg_codec_ffi_py(), encoding="utf-8")
            mod = _load_py_module(py_p, "cg_codec_ffi_plan_tops")

            c_q6k = self._codec_id("q6_k")
            c_int6 = self._codec_id("int6_g128_peel")
            c_fq4 = self._codec_id("fq4")
            c_int4 = self._codec_id("int4_g128")
            c_fq3p5 = self._codec_id("fq3p5")
            allowed = [c_q6k, c_int6, c_fq4, c_int4, c_fq3p5]
            costs = [
                mod.CgTensorCodecCost(40, 1, 0, c_q6k, 0, 0, 0.001, 0.002, 0.01, 0.0),
                mod.CgTensorCodecCost(40, 1, 0, c_int6, 0, 0, 0.004, 0.005, 0.01, 0.0),
                mod.CgTensorCodecCost(40, 1, 1, c_fq4, 0, 0, 0.001, 0.002, 0.01, 0.0),
                mod.CgTensorCodecCost(40, 1, 1, c_int4, 0, 0, 0.005, 0.006, 0.01, 0.0),
                mod.CgTensorCodecCost(40, 1, 2, c_fq3p5, 0, 0, 0.006, 0.007, 0.01, 0.0),
                mod.CgTensorCodecCost(40, 1, 2, c_int4, 0, 0, 0.005, 0.006, 0.01, 0.0),
            ]
            tensors = [
                mod.CgTensorSensitivity(48, 1, 0, 0, 4096, 4096, 0, 0, 0, 2, 0.01),
                mod.CgTensorSensitivity(48, 1, 1, 0, 4096, 4096, 0, 0, 2, 2, 0.01),
                mod.CgTensorSensitivity(48, 1, 2, 0, 2048, 2048, 0, 0, 4, 2, 0.01),
            ]
            budget_tops = mod.CgPlanBudget(
                struct_size=32, abi_version=1, target_bytes=0,
                target_ear_floor=0.985, max_cvar10_tv=0.0,
                flags=mod.CG_PLAN_OPTIMIZE_EAR | mod.CG_PLAN_ENFORCE_TOPS_FLOOR, _pad0=0,
            )
            budget_no_tops = mod.CgPlanBudget(
                struct_size=32, abi_version=1, target_bytes=0,
                target_ear_floor=0.992, max_cvar10_tv=0.0,
                flags=mod.CG_PLAN_OPTIMIZE_EAR, _pad0=0,
            )
            rc_c, out_c = self._run_c_plan(mod, so_path, tensors, costs, budget_tops, allowed)
            rc_p, out_p = plan_mixed_bpw(tensors, costs, budget_tops, allowed)
            rc_nt, out_nt = self._run_c_plan(mod, so_path, tensors, costs, budget_no_tops, allowed)
            self.assertEqual(rc_c, 0)
            self.assertEqual(rc_p, 0)
            self.assertEqual(rc_nt, 0)
            self.assertEqual(out_nt[0].chosen_codec_id, c_q6k)
            self.assertEqual(out_nt[1].chosen_codec_id, c_fq4)
            self.assertEqual(out_c[0].chosen_codec_id, c_int6)
            self.assertEqual(out_c[1].chosen_codec_id, c_int4)
            # L=24 bonus gives fq3p5 (0.006 - 0.0025 = 0.0035) edge over int4 (0.005) at small K=2048
            self.assertEqual(out_c[2].chosen_codec_id, c_fq3p5)
            self.assertEqual([x.chosen_codec_id for x in out_c], [x.chosen_codec_id for x in out_p])

    def test_planner_fail_closed_infeasible_and_invalid_inputs(self) -> None:
        from gpu_diag_lib.codegen_abi_gen import render_cg_codec_ffi_py
        from gpu_diag_lib.codegen_requant_plan import plan_mixed_bpw

        with tempfile.TemporaryDirectory(prefix="cg_plan_err_") as td:
            d = Path(td)
            so_path = self._build_abi_shared_lib(d)
            py_p = d / "cg_codec_ffi.py"
            py_p.write_text(render_cg_codec_ffi_py(), encoding="utf-8")
            mod = _load_py_module(py_p, "cg_codec_ffi_plan_err")

            c_int4 = self._codec_id("int4_g128")
            tensors = [mod.CgTensorSensitivity(48, 1, 0, 0, 4096, 4096, 0, 0, 0, 1, 0.01)]
            costs = [mod.CgTensorCodecCost(40, 1, 0, c_int4, 0, 0, 0.05, 0.1, 0.1, 0.0)]

            # Impossible byte-cap
            b_tiny = mod.CgPlanBudget(32, 1, 1024, 0.0, 0.0, 0, 0)
            self.assertEqual(self._run_c_plan(mod, so_path, tensors, costs, b_tiny, [c_int4])[0], mod.CG_ERR_BUDGET_INFEASIBLE)
            self.assertEqual(plan_mixed_bpw(tensors, costs, b_tiny, [c_int4])[0], mod.CG_ERR_BUDGET_INFEASIBLE)

            # Unreachable EAR floor
            b_ear = mod.CgPlanBudget(32, 1, 0, 0.999, 0.0, mod.CG_PLAN_OPTIMIZE_EAR, 0)
            self.assertEqual(self._run_c_plan(mod, so_path, tensors, costs, b_ear, [c_int4])[0], mod.CG_ERR_BUDGET_INFEASIBLE)
            self.assertEqual(plan_mixed_bpw(tensors, costs, b_ear, [c_int4])[0], mod.CG_ERR_BUDGET_INFEASIBLE)

            # ABI mismatch
            b_abi = mod.CgPlanBudget(32, 99, 0, 0.9, 0.0, 0, 0)
            self.assertEqual(self._run_c_plan(mod, so_path, tensors, costs, b_abi, [c_int4])[0], mod.CG_ERR_ABI_MISMATCH)
            self.assertEqual(plan_mixed_bpw(tensors, costs, b_abi, [c_int4])[0], mod.CG_ERR_ABI_MISMATCH)

            # Invalid codec
            b_ok = mod.CgPlanBudget(32, 1, 10**9, 0.0, 0.0, 0, 0)
            self.assertEqual(self._run_c_plan(mod, so_path, tensors, costs, b_ok, [254])[0], mod.CG_ERR_INVALID_CODEC)
            self.assertEqual(plan_mixed_bpw(tensors, costs, b_ok, [254])[0], mod.CG_ERR_INVALID_CODEC)

            # Invalid args (no budget target)
            b_zero = mod.CgPlanBudget(32, 1, 0, 0.0, 0.0, 0, 0)
            self.assertEqual(self._run_c_plan(mod, so_path, tensors, costs, b_zero, [c_int4])[0], mod.CG_ERR_INVALID_ARG)
            self.assertEqual(plan_mixed_bpw(tensors, costs, b_zero, [c_int4])[0], mod.CG_ERR_INVALID_ARG)

    def test_abi_gen_uses_new_templates(self) -> None:
        from gpu_diag_lib.config_loader import load_codecs_cfg

        src = (SKILL_DIR / "scripts" / "gpu_diag_lib" / "codegen_abi_gen.py").read_text(encoding="utf-8")
        for tmpl_rel in (
            "cg_ffi.rs.tmpl",
            "cg_codec_ffi.py.tmpl",
            "cg_requant_plan.c.tmpl",
        ):
            self.assertIn(tmpl_rel, src)
        pf = load_codecs_cfg()["plan_tops_floors"]
        self.assertNotIn("default_min_prefill_tops", pf)
        self.assertNotIn("default_min_decode_gbs", pf)
        self.assertGreaterEqual(len(pf["dominated_pairs"]), 8)

    def test_planner_bpw_bounds_min_max_codec_id(self) -> None:
        from gpu_diag_lib.codegen_abi_gen import render_cg_codec_ffi_py
        from gpu_diag_lib.codegen_requant_plan import plan_mixed_bpw

        with tempfile.TemporaryDirectory(prefix="cg_plan_bpw_") as td:
            d = Path(td)
            so_path = self._build_abi_shared_lib(d)
            py_p = d / "cg_codec_ffi.py"
            py_p.write_text(render_cg_codec_ffi_py(), encoding="utf-8")
            mod = _load_py_module(py_p, "cg_codec_ffi_plan_bpw")

            c_fq1 = self._codec_id("fq1")        # id=32, 1000 bpw_x1000
            c_fq2 = self._codec_id("fq2")        # id=36, 2000 bpw_x1000
            c_int4 = self._codec_id("int4_g128") # id=20, 4125 bpw_x1000 (< 36 numerically, > 2000 in bpw!)
            allowed = [c_fq1, c_fq2, c_int4]
            tensors = [mod.CgTensorSensitivity(48, 1, 0, 0, 4096, 4096, c_fq2, 0, 0, 0, 0.01)]
            budget = mod.CgPlanBudget(32, 1, 16 * 1024 * 1024, 0.0, 0.0, mod.CG_PLAN_OPTIMIZE_EAR, 0)
            rc_c, out_c = self._run_c_plan(mod, so_path, tensors, [], budget, allowed)
            rc_p, out_p = plan_mixed_bpw(tensors, [], budget, allowed)
            self.assertEqual((rc_c, rc_p), (0, 0))
            self.assertEqual(out_c[0].chosen_codec_id, c_int4)
            self.assertEqual(out_p[0].chosen_codec_id, c_int4)

            # Invalid min_codec_id -> CG_ERR_INVALID_CODEC
            t_bad = [mod.CgTensorSensitivity(48, 1, 0, 0, 4096, 4096, 254, 0, 0, 0, 0.01)]
            self.assertEqual(self._run_c_plan(mod, so_path, t_bad, [], budget, allowed)[0], mod.CG_ERR_INVALID_CODEC)
            self.assertEqual(plan_mixed_bpw(t_bad, [], budget, allowed)[0], mod.CG_ERR_INVALID_CODEC)

    def test_planner_optimize_ear_vs_delta_kl_objective_parity(self) -> None:
        from gpu_diag_lib.codegen_abi_gen import render_cg_codec_ffi_py
        from gpu_diag_lib.codegen_requant_plan import plan_mixed_bpw

        with tempfile.TemporaryDirectory(prefix="cg_plan_kl_") as td:
            d = Path(td)
            so_path = self._build_abi_shared_lib(d)
            py_p = d / "cg_codec_ffi.py"
            py_p.write_text(render_cg_codec_ffi_py(), encoding="utf-8")
            mod = _load_py_module(py_p, "cg_codec_ffi_plan_kl")

            c_fq2 = self._codec_id("fq2")
            c_int4 = self._codec_id("int4_g128")
            allowed = [c_fq2, c_int4]
            # Tensor 0 has larger EAR gain; Tensor 1 has larger KL gain.
            # Under byte-cap fitting only one upgrade, OPTIMIZE_EAR=1 upgrades T0, OPTIMIZE_EAR=0 upgrades T1!
            costs = [
                mod.CgTensorCodecCost(40, 1, 0, c_fq2, 0, 0, 0.020, 0.010, 0.02, 0.0),
                mod.CgTensorCodecCost(40, 1, 0, c_int4, 0, 0, 0.005, 0.008, 0.01, 0.0),
                mod.CgTensorCodecCost(40, 1, 1, c_fq2, 0, 0, 0.010, 0.050, 0.02, 0.0),
                mod.CgTensorCodecCost(40, 1, 1, c_int4, 0, 0, 0.006, 0.005, 0.01, 0.0),
            ]
            tensors = [
                mod.CgTensorSensitivity(48, 1, 0, 0, 4096, 4096, 0, 0, 0, 2, 0.01),
                mod.CgTensorSensitivity(48, 1, 1, 0, 4096, 4096, 0, 0, 2, 2, 0.01),
            ]
            # fq2=4MB, int4=8.25MB -> 1 upgrade fits in 13MB, both don't (16.5MB).
            b_ear = mod.CgPlanBudget(32, 1, 13 * 1024 * 1024, 0.0, 0.0, mod.CG_PLAN_OPTIMIZE_EAR, 0)
            b_kl = mod.CgPlanBudget(32, 1, 13 * 1024 * 1024, 0.0, 0.0, 0, 0)
            rc_ec, out_ec = self._run_c_plan(mod, so_path, tensors, costs, b_ear, allowed)
            rc_ep, out_ep = plan_mixed_bpw(tensors, costs, b_ear, allowed)
            rc_kc, out_kc = self._run_c_plan(mod, so_path, tensors, costs, b_kl, allowed)
            rc_kp, out_kp = plan_mixed_bpw(tensors, costs, b_kl, allowed)
            self.assertEqual((rc_ec, rc_ep, rc_kc, rc_kp), (0, 0, 0, 0))
            self.assertEqual([x.chosen_codec_id for x in out_ec], [c_int4, c_fq2])
            self.assertEqual([x.chosen_codec_id for x in out_ep], [c_int4, c_fq2])
            self.assertEqual([x.chosen_codec_id for x in out_kc], [c_fq2, c_int4])
            self.assertEqual([x.chosen_codec_id for x in out_kp], [c_fq2, c_int4])

    def test_planner_rejects_mismatched_cost_tensor_id(self) -> None:
        from gpu_diag_lib.codegen_abi_gen import render_cg_codec_ffi_py
        from gpu_diag_lib.codegen_requant_plan import plan_mixed_bpw

        with tempfile.TemporaryDirectory(prefix="cg_plan_tid_") as td:
            d = Path(td)
            so_path = self._build_abi_shared_lib(d)
            py_p = d / "cg_codec_ffi.py"
            py_p.write_text(render_cg_codec_ffi_py(), encoding="utf-8")
            mod = _load_py_module(py_p, "cg_codec_ffi_plan_tid")

            c_int4 = self._codec_id("int4_g128")
            tensors = [mod.CgTensorSensitivity(48, 1, 7, 0, 4096, 4096, 0, 0, 0, 1, 0.01)]
            costs = [mod.CgTensorCodecCost(40, 1, 99, c_int4, 0, 0, 0.01, 0.01, 0.01, 0.0)]
            budget = mod.CgPlanBudget(32, 1, 10**9, 0.0, 0.0, mod.CG_PLAN_OPTIMIZE_EAR, 0)
            self.assertEqual(self._run_c_plan(mod, so_path, tensors, costs, budget, [c_int4])[0], mod.CG_ERR_INVALID_ARG)
            self.assertEqual(plan_mixed_bpw(tensors, costs, budget, [c_int4])[0], mod.CG_ERR_INVALID_ARG)


if __name__ == "__main__":
    unittest.main()
