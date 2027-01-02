"""Tests for pure-C11 `cg_requant_exec.c`, policy/escalation gates, and Rust/Python FFI bindings."""
from __future__ import annotations

import ctypes
import importlib.util
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from gpu_diag_lib.codegen_abi_gen import (  # noqa: E402
    render_cg_codec_abi_h,
    render_cg_codec_ffi_py,
    render_cg_codec_table_c,
    render_cg_ffi_rs,
    render_cg_requant_abi_h,
    render_cg_requant_exec_c,
    render_cg_requant_plan_c,
    render_cg_requant_table_c,
)

_MOCK_LOADER_C = (Path(__file__).resolve().parent / "fixtures" / "c11_requant_mock_loader.c").read_text(encoding="utf-8")

_MOCK_STUBS_C = (Path(__file__).resolve().parent / "fixtures" / "c11_requant_mock_stubs.c").read_text(encoding="utf-8")

_RUST_DRIVER = (Path(__file__).resolve().parent / "fixtures" / "c11_requant_rust_driver.rs").read_text(encoding="utf-8")


class TestC11RequantExecAndEscalation(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory(prefix="cg_requant_exec_")
        cls.out = Path(cls._tmp.name)

        (cls.out / "cg_codec_abi.h").write_text(render_cg_codec_abi_h(), encoding="utf-8")
        (cls.out / "cg_requant_abi.h").write_text(render_cg_requant_abi_h(), encoding="utf-8")
        rt_hdr = (REPO_ROOT / "templates" / "common" / "runtime" / "cg_runtime_loader.h").read_text(encoding="utf-8")
        rt_hdr = rt_hdr.replace('#include "cg_bundle_api.h"', "typedef struct CgLiveGpuProfile CgLiveGpuProfile;")
        (cls.out / "cg_runtime_loader.h").write_text(rt_hdr, encoding="utf-8")
        (cls.out / "cg_codec_table.c").write_text(render_cg_codec_table_c(), encoding="utf-8")
        (cls.out / "cg_requant_table.c").write_text(render_cg_requant_table_c(), encoding="utf-8")
        (cls.out / "cg_requant_plan.c").write_text(render_cg_requant_plan_c(), encoding="utf-8")
        cls.exec_c = render_cg_requant_exec_c()
        (cls.out / "cg_requant_exec.c").write_text(cls.exec_c, encoding="utf-8")
        (cls.out / "mock_loader.c").write_text(_MOCK_LOADER_C, encoding="utf-8")
        (cls.out / "mock_stubs.c").write_text(_MOCK_STUBS_C, encoding="utf-8")

        # Strict pure-C11 compilation of cg_requant_exec.c to object for nm -u inspection
        cls.exec_obj = cls.out / "cg_requant_exec.o"
        subprocess.run(
            ["cc", "-std=c11", "-Wall", "-Wextra", "-Werror", "-fPIC", "-O2", "-c",
             str(cls.out / "cg_requant_exec.c"), "-I", str(cls.out), "-o", str(cls.exec_obj)],
            check=True,
        )

        cls.so_path = cls.out / "libcg_runtime.so"
        subprocess.run(
            ["cc", "-std=c11", "-Wall", "-Wextra", "-Werror", "-fPIC", "-shared", "-O2",
             str(cls.out / "cg_codec_table.c"),
             str(cls.out / "cg_requant_table.c"),
             str(cls.out / "cg_requant_plan.c"),
             str(cls.out / "cg_requant_exec.c"),
             str(cls.out / "mock_loader.c"),
             str(cls.out / "mock_stubs.c"),
             "-I", str(cls.out), "-o", str(cls.so_path)],
            check=True,
        )

        # Python FFI modules
        cls.codec_ffi_src = render_cg_codec_ffi_py()
        (cls.out / "cg_codec_ffi.py").write_text(cls.codec_ffi_src, encoding="utf-8")
        shutil.copy2(REPO_ROOT / "templates" / "common" / "bindings" / "python" / "cg_ffi.py", cls.out / "cg_ffi.py")
        sys.path.insert(0, str(cls.out))
        spec = importlib.util.spec_from_file_location("cg_codec_ffi_test", cls.out / "cg_codec_ffi.py")
        assert spec and spec.loader
        cls.cmod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.cmod)

        cls.lib = ctypes.CDLL(str(cls.so_path))
        cls.lib.cg_codec_from_name.argtypes = [ctypes.c_char_p]
        cls.lib.cg_codec_from_name.restype = ctypes.c_uint32
        cls.lib.cg_requant_classify.argtypes = [
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_int32, ctypes.c_void_p,
        ]
        cls.lib.cg_requant_classify.restype = ctypes.c_int32
        cls.lib.cg_requant_workspace_bytes.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        cls.lib.cg_requant_workspace_bytes.restype = ctypes.c_int32
        cls.lib.cg_requant_stats_slab.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32,
            ctypes.c_int32, ctypes.c_uint64, ctypes.c_uint64, ctypes.c_void_p,
        ]
        cls.lib.cg_requant_stats_slab.restype = ctypes.c_int32
        cls.lib.cg_requant_finalize_stats.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint64,
            ctypes.c_void_p, ctypes.c_void_p,
        ]
        cls.lib.cg_requant_finalize_stats.restype = ctypes.c_int32
        cls.lib.cg_requant_slab.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_uint64,
            ctypes.c_uint64, ctypes.c_void_p, ctypes.c_void_p,
        ]
        cls.lib.cg_requant_slab.restype = ctypes.c_int32
        cls.lib.mock_reset.argtypes = [ctypes.c_uint32]
        cls.lib.mock_set_escalate_hook.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p]
        cls.lib.mock_launch_count.restype = ctypes.c_int32
        cls.lib.mock_role_at.argtypes = [ctypes.c_int32]
        cls.lib.mock_role_at.restype = ctypes.c_char_p
        cls.lib.mock_dst_codec_at.argtypes = [ctypes.c_int32]
        cls.lib.mock_dst_codec_at.restype = ctypes.c_uint32
        cls.lib.mock_alpha_at.argtypes = [ctypes.c_int32]
        cls.lib.mock_alpha_at.restype = ctypes.c_float
        cls.lib.mock_beta_at.argtypes = [ctypes.c_int32]
        cls.lib.mock_beta_at.restype = ctypes.c_float
        cls.lib.mock_damp_at.argtypes = [ctypes.c_int32]
        cls.lib.mock_damp_at.restype = ctypes.c_float
        cls.lib.mock_ctx_ptr.restype = ctypes.c_void_p

    @classmethod
    def tearDownClass(cls) -> None:
        if str(cls.out) in sys.path:
            sys.path.remove(str(cls.out))
        cls._tmp.cleanup()

    def _cid(self, name: str) -> int:
        v = int(self.lib.cg_codec_from_name(name.encode("utf-8")))
        self.assertGreater(v, 0, f"unknown codec {name}")
        return v

    def _wdesc(self, codec: str, n: int = 256, k: int = 256, basis: int = 0, ptr: int = 0x10000) -> object:
        cm = self.cmod
        return cm.CgWeightDesc(
            struct_size=ctypes.sizeof(cm.CgWeightDesc),
            abi_version=cm.CG_CODEC_ABI_VERSION,
            codec_id=self._cid(codec),
            layout_id=cm.CG_LAYOUT_DEFAULT,
            basis_id=basis,
            n_rows=n,
            k_cols=k,
            data_ptr=ptr,
        )

    def _rdesc(self, src: str, dst: str, n: int = 256, k: int = 256, slab: int = 128, **kw: object) -> object:
        cm = self.cmod
        return cm.CgRequantDesc(
            struct_size=ctypes.sizeof(cm.CgRequantDesc),
            abi_version=cm.CG_CODEC_ABI_VERSION,
            src_codec_id=self._cid(src),
            dst_codec_id=self._cid(dst),
            src_basis_id=int(kw.pop("src_basis_id", cm.CG_BASIS_NONE)),
            dst_layout_id=int(kw.pop("dst_layout_id", cm.CG_LAYOUT_DEFAULT)),
            dst_basis_id=int(kw.pop("dst_basis_id", cm.CG_BASIS_NONE)),
            n_rows=n,
            k_cols=k,
            slab_rows=slab,
            **kw,
        )

    def _stats(self, **kw: object) -> object:
        cm = self.cmod
        return cm.CgRequantStats(
            struct_size=ctypes.sizeof(cm.CgRequantStats),
            abi_version=cm.CG_CODEC_ABI_VERSION,
            **kw,
        )

    def _hess(self, k: int = 256, h_ptr: int = 0x40000, dxxt_ptr: int = 0) -> object:
        cm = self.cmod
        return cm.CgHessianView(
            struct_size=ctypes.sizeof(cm.CgHessianView),
            abi_version=cm.CG_CODEC_ABI_VERSION,
            k_cols=k,
            block_size=16,
            h_ptr=h_ptr,
            dxxt_ptr=dxxt_ptr,
        )

    def _ws(self, desc: object) -> object:
        cm = self.cmod
        req = cm.CgRequantWorkspaceReq(
            struct_size=ctypes.sizeof(cm.CgRequantWorkspaceReq),
            abi_version=cm.CG_CODEC_ABI_VERSION,
        )
        rc = self.lib.cg_requant_workspace_bytes(None, ctypes.byref(desc), ctypes.byref(req))
        self.assertEqual(rc, cm.CG_ERR_OK)
        return req

    def test_zero_unexpanded_markers_and_zero_host_allocs(self) -> None:
        self.assertNotIn("@@", self.exec_c)
        self.assertNotIn("@@", render_cg_ffi_rs())
        self.assertNotIn("@@", self.codec_ffi_src)
        py_ffi_loc = len((REPO_ROOT / "templates" / "common" / "bindings" / "python" / "cg_ffi.py").read_text(encoding="utf-8").splitlines())
        self.assertLessEqual(py_ffi_loc, 1500, f"cg_ffi.py exceeded 1500 LOC: {py_ffi_loc}")

        nm = subprocess.run(["nm", "-u", str(self.exec_obj)], check=True, capture_output=True, text=True).stdout
        undef_syms = {line.split()[-1] for line in nm.splitlines() if line.strip()}
        for forbidden in ("malloc", "calloc", "realloc", "free"):
            self.assertNotIn(forbidden, undef_syms, f"forbidden host alloc symbol `{forbidden}` in cg_requant_exec.o")

        cmake_txt = (REPO_ROOT / "templates" / "backends" / "cuda" / "runtime" / "CMakeLists.txt.tmpl").read_text(encoding="utf-8")
        self.assertIn("common/cg_requant_exec.c", cmake_txt)
        mr_txt = (REPO_ROOT / "scripts" / "gpu_diag_lib" / "codegen_multirung.py").read_text(encoding="utf-8")
        self.assertIn("render_cg_requant_exec_c", mr_txt)

    def test_all_seven_edge_classes_and_fail_closed_policies(self) -> None:
        cm = self.cmod
        ctx = self.lib.mock_ctx_ptr()
        self.lib.mock_reset(0x7fff)

        # 1. ENTROPY_LOSSLESS (both compress and decompress allowed without ALLOW_UPQUANT)
        for s, d in (("bf16", "bf16_tca_tbe"), ("bf16_tca_tbe", "bf16")):
            desc = self._rdesc(s, d)
            req = self._ws(desc)
            st = self._stats()
            rc = self.lib.cg_requant_slab(
                ctx, ctypes.byref(desc), ctypes.byref(self._wdesc(s)), ctypes.byref(self._wdesc(d, ptr=0x20000)),
                None, 0, 128, 0x30000, req.scratch_bytes, ctypes.byref(st), None,
            )
            self.assertEqual(rc, cm.CG_ERR_OK, f"ENTROPY_LOSSLESS {s}->{d} failed")
            self.assertEqual(st.passed_gate, 1)

        # 2. LOSSLESS_REPACK + asymmetric idempotent PRESERVE_SCALE_ZP guard
        desc_asym_bad = self._rdesc("int4_g128", "int4_g128")
        req = self._ws(desc_asym_bad)
        rc = self.lib.cg_requant_slab(
            ctx, ctypes.byref(desc_asym_bad),
            ctypes.byref(self._wdesc("int4_g128")), ctypes.byref(self._wdesc("int4_g128", ptr=0x20000)),
            None, 0, 128, 0x30000, req.scratch_bytes, None, None,
        )
        self.assertEqual(rc, cm.CG_ERR_LOSSY_REQUANT_FORBIDDEN)
        desc_asym_ok = self._rdesc("int4_g128", "int4_g128", flags=cm.CG_REQUANT_PRESERVE_SCALE_ZP)
        rc = self.lib.cg_requant_slab(
            ctx, ctypes.byref(desc_asym_ok),
            ctypes.byref(self._wdesc("int4_g128")), ctypes.byref(self._wdesc("int4_g128", ptr=0x20000)),
            None, 0, 128, 0x30000, req.scratch_bytes, None, None,
        )
        self.assertEqual(rc, cm.CG_ERR_OK)

        # 3. ZERO_REPACK_PEEL
        desc_peel = self._rdesc("int7_g128_peel", "int4_g128")
        req = self._ws(desc_peel)
        rc = self.lib.cg_requant_slab(
            ctx, ctypes.byref(desc_peel),
            ctypes.byref(self._wdesc("int7_g128_peel")), ctypes.byref(self._wdesc("int4_g128", ptr=0x20000)),
            None, 0, 128, 0x30000, req.scratch_bytes, None, None,
        )
        self.assertEqual(rc, cm.CG_ERR_OK)

        # 4. NEAR_LOSSLESS_REPACK enforces CG_NEAR_LOSSLESS_MIN_SQNR_DB (40.0 dB)
        desc_nl = self._rdesc("fp8_e4m3_b128", "int8")
        req = self._ws(desc_nl)
        st_low = self._stats(sqnr_db=39.5)
        rc = self.lib.cg_requant_slab(
            ctx, ctypes.byref(desc_nl),
            ctypes.byref(self._wdesc("fp8_e4m3_b128")), ctypes.byref(self._wdesc("int8", ptr=0x20000)),
            None, 0, 128, 0x30000, req.scratch_bytes, ctypes.byref(st_low), None,
        )
        self.assertEqual(rc, cm.CG_ERR_QUALITY_GATE_FAILED)
        st_ok = self._stats(sqnr_db=42.0)
        rc = self.lib.cg_requant_slab(
            ctx, ctypes.byref(desc_nl),
            ctypes.byref(self._wdesc("fp8_e4m3_b128")), ctypes.byref(self._wdesc("int8", ptr=0x20000)),
            None, 0, 128, 0x30000, req.scratch_bytes, ctypes.byref(st_ok), None,
        )
        self.assertEqual(rc, cm.CG_ERR_OK)

        # 5. SAFE_DOWNQUANT requiring Hessian: FP8->INT4, <3 bpw, and FP8->fq2 (128->256 block_elems SAFE_DOWNQUANT)
        for s, d, db in (
            ("fp8_e4m3_b128", "int4_g128", cm.CG_BASIS_NONE),
            ("bf16", "fq2", cm.CG_BASIS_FWHT_128),
            ("fp8_e4m3_b128", "fq2", cm.CG_BASIS_FWHT_128),
        ):
            desc_h = self._rdesc(s, d, dst_basis_id=db)
            req = self._ws(desc_h)
            rc = self.lib.cg_requant_slab(
                ctx, ctypes.byref(desc_h),
                ctypes.byref(self._wdesc(s)), ctypes.byref(self._wdesc(d, basis=db, ptr=0x20000)),
                None, 0, 128, 0x30000, req.scratch_bytes, None, None,
            )
            self.assertEqual(rc, cm.CG_ERR_HESSIAN_REQUIRED, f"{s}->{d} should require Hessian")
            hess = self._hess()
            rc = self.lib.cg_requant_slab(
                ctx, ctypes.byref(desc_h),
                ctypes.byref(self._wdesc(s)), ctypes.byref(self._wdesc(d, basis=db, ptr=0x20000)),
                ctypes.byref(hess), 0, 128, 0x30000, req.scratch_bytes, None, None,
            )
            self.assertEqual(rc, cm.CG_ERR_OK)

        # 6. LOSSY_TRANSCODE & GROUP_COARSEN_LOSSY (g32->g512 / g64->g128)
        for s, d in (("plain8_g32", "plain8_g512"), ("int8_g64", "int8")):
            desc_l = self._rdesc(s, d)
            req = self._ws(desc_l)
            rc = self.lib.cg_requant_slab(
                ctx, ctypes.byref(desc_l),
                ctypes.byref(self._wdesc(s)), ctypes.byref(self._wdesc(d, ptr=0x20000)),
                None, 0, 128, 0x30000, req.scratch_bytes, None, None,
            )
            self.assertEqual(rc, cm.CG_ERR_LOSSY_REQUANT_FORBIDDEN)
            desc_la = self._rdesc(s, d, flags=cm.CG_REQUANT_ALLOW_LOSSY)
            rc = self.lib.cg_requant_slab(
                ctx, ctypes.byref(desc_la),
                ctypes.byref(self._wdesc(s)), ctypes.byref(self._wdesc(d, ptr=0x20000)),
                None, 0, 128, 0x30000, req.scratch_bytes, None, None,
            )
            self.assertEqual(rc, cm.CG_ERR_OK)

        # 7. REDUNDANT_UPQUANT
        desc_up = self._rdesc("int4_g128", "bf16")
        req = self._ws(desc_up)
        rc = self.lib.cg_requant_slab(
            ctx, ctypes.byref(desc_up),
            ctypes.byref(self._wdesc("int4_g128")), ctypes.byref(self._wdesc("bf16", ptr=0x20000)),
            None, 0, 128, 0x30000, req.scratch_bytes, None, None,
        )
        self.assertEqual(rc, cm.CG_ERR_UPQUANT_FORBIDDEN)
        desc_up_ok = self._rdesc("int4_g128", "bf16", flags=cm.CG_REQUANT_ALLOW_UPQUANT)
        rc = self.lib.cg_requant_slab(
            ctx, ctypes.byref(desc_up_ok),
            ctypes.byref(self._wdesc("int4_g128")), ctypes.byref(self._wdesc("bf16", ptr=0x20000)),
            None, 0, 128, 0x30000, req.scratch_bytes, None, None,
        )
        self.assertEqual(rc, cm.CG_ERR_OK)

        # Additional fail-closed checks: ROUTED_EXPERT + dxxt_ptr, GSQ N<=K, BCJR L>12, BASIS_MISMATCH, SCRATCH_TOO_SMALL, ABI_MISMATCH
        desc_re = self._rdesc("fp8_e4m3_b128", "int4_g128", flags=cm.CG_REQUANT_ROUTED_EXPERT)
        req = self._ws(desc_re)
        bad_h = self._hess(dxxt_ptr=0x50000)
        self.assertEqual(
            self.lib.cg_requant_slab(
                ctx, ctypes.byref(desc_re),
                ctypes.byref(self._wdesc("fp8_e4m3_b128")), ctypes.byref(self._wdesc("int4_g128", ptr=0x20000)),
                ctypes.byref(bad_h), 0, 128, 0x30000, req.scratch_bytes, None, None,
            ),
            cm.CG_ERR_INVALID_ARG,
        )
        desc_gsq = self._rdesc("bf16", "int4_g128", flags=cm.CG_REQUANT_USE_GSQ, cal_tokens=256)
        bad_req = cm.CgRequantWorkspaceReq(struct_size=ctypes.sizeof(cm.CgRequantWorkspaceReq), abi_version=1)
        self.assertEqual(
            self.lib.cg_requant_workspace_bytes(None, ctypes.byref(desc_gsq), ctypes.byref(bad_req)),
            cm.CG_ERR_INVALID_ARG,
        )
        desc_bcjr = self._rdesc("bf16", "fq2", dst_basis_id=cm.CG_BASIS_FWHT_128, bcjr_iters=2, trellis_l=16)
        self.assertEqual(
            self.lib.cg_requant_workspace_bytes(None, ctypes.byref(desc_bcjr), ctypes.byref(bad_req)),
            cm.CG_ERR_INVALID_ARG,
        )
        desc_bm = self._rdesc("bf16", "fq2", dst_basis_id=cm.CG_BASIS_NONE, flags=cm.CG_REQUANT_DATA_FREE_NO_HESSIAN)
        req_bm = self._ws(desc_bm)
        self.assertEqual(
            self.lib.cg_requant_slab(
                ctx, ctypes.byref(desc_bm),
                ctypes.byref(self._wdesc("bf16")), ctypes.byref(self._wdesc("fq2", ptr=0x20000)),
                None, 0, 128, 0x30000, req_bm.scratch_bytes, None, None,
            ),
            cm.CG_ERR_BASIS_MISMATCH,
        )
        desc_ok = self._rdesc("bf16", "int4_g128")
        req_ok = self._ws(desc_ok)
        self.assertEqual(
            self.lib.cg_requant_slab(
                ctx, ctypes.byref(desc_ok),
                ctypes.byref(self._wdesc("bf16")), ctypes.byref(self._wdesc("int4_g128", ptr=0x20000)),
                None, 0, 128, 0x30000, req_ok.scratch_bytes - 1, None, None,
            ),
            cm.CG_ERR_SCRATCH_TOO_SMALL,
        )
        desc_abi = self._rdesc("bf16", "int4_g128")
        desc_abi.abi_version = 99
        self.assertEqual(
            self.lib.cg_requant_workspace_bytes(None, ctypes.byref(desc_abi), ctypes.byref(bad_req)),
            cm.CG_ERR_ABI_MISMATCH,
        )
        # Overflow check on huge k_cols for Hessian bytes
        desc_ov = self._rdesc("fp8_e4m3_b128", "int4_g128", n=512, k=0x7FFFFFFF, slab=128)
        self.assertEqual(
            self.lib.cg_requant_workspace_bytes(None, ctypes.byref(desc_ov), ctypes.byref(bad_req)),
            cm.CG_ERR_OVERFLOW,
        )

    def test_auto_presets_and_holdout_rank_deficiency_clamp(self) -> None:
        cm = self.cmod
        ctx = self.lib.mock_ctx_ptr()
        hess = self._hess()

        # T3 auto-preset: (0.25, 0.20, 0.05)
        self.lib.mock_reset(0x7fff)
        d_t3 = self._rdesc(
            "fp8_e4m3_b128", "int4_g128", cal_tokens=512,
            holdout_flags=cm.CG_HOLDOUT_AUTO_PRESET_ALPHA_BETA,
        )
        req = self._ws(d_t3)
        self.assertEqual(
            self.lib.cg_requant_slab(
                ctx, ctypes.byref(d_t3),
                ctypes.byref(self._wdesc("fp8_e4m3_b128")), ctypes.byref(self._wdesc("int4_g128", ptr=0x20000)),
                ctypes.byref(hess), 0, 128, 0x30000, req.scratch_bytes, None, None,
            ),
            cm.CG_ERR_OK,
        )
        self.assertAlmostEqual(self.lib.mock_alpha_at(1), 0.25, places=5)
        self.assertAlmostEqual(self.lib.mock_beta_at(1), 0.20, places=5)
        self.assertAlmostEqual(self.lib.mock_damp_at(1), 0.05, places=5)

        # T5 with N >= K: (0.0, 0.0, 0.05)
        self.lib.mock_reset(0x7fff)
        d_t5_hi = self._rdesc(
            "bf16", "fq2", dst_basis_id=cm.CG_BASIS_FWHT_128, cal_tokens=256,
            holdout_flags=cm.CG_HOLDOUT_AUTO_PRESET_ALPHA_BETA,
        )
        req = self._ws(d_t5_hi)
        self.assertEqual(
            self.lib.cg_requant_slab(
                ctx, ctypes.byref(d_t5_hi),
                ctypes.byref(self._wdesc("bf16")), ctypes.byref(self._wdesc("fq2", basis=cm.CG_BASIS_FWHT_128, ptr=0x20000)),
                ctypes.byref(hess), 0, 128, 0x30000, req.scratch_bytes, None, None,
            ),
            cm.CG_ERR_OK,
        )
        self.assertAlmostEqual(self.lib.mock_alpha_at(2), 0.0, places=5)
        self.assertAlmostEqual(self.lib.mock_beta_at(2), 0.0, places=5)
        self.assertAlmostEqual(self.lib.mock_damp_at(2), 0.05, places=5)

        # T5 with N < K: (0.25, 0.20, 0.05)
        self.lib.mock_reset(0x7fff)
        d_t5_lo = self._rdesc(
            "bf16", "fq2", dst_basis_id=cm.CG_BASIS_FWHT_128, cal_tokens=128,
            holdout_flags=cm.CG_HOLDOUT_AUTO_PRESET_ALPHA_BETA,
        )
        req = self._ws(d_t5_lo)
        self.assertEqual(
            self.lib.cg_requant_slab(
                ctx, ctypes.byref(d_t5_lo),
                ctypes.byref(self._wdesc("bf16")), ctypes.byref(self._wdesc("fq2", basis=cm.CG_BASIS_FWHT_128, ptr=0x20000)),
                ctypes.byref(hess), 0, 128, 0x30000, req.scratch_bytes, None, None,
            ),
            cm.CG_ERR_OK,
        )
        self.assertAlmostEqual(self.lib.mock_alpha_at(2), 0.25, places=5)
        self.assertAlmostEqual(self.lib.mock_beta_at(2), 0.20, places=5)
        self.assertAlmostEqual(self.lib.mock_damp_at(2), 0.05, places=5)

        # ROUTED_EXPERT forces alpha=0 even with explicit gptaq_alpha=0.5, and AUTO_DAMP clamps damp>=0.05 when N<K
        self.lib.mock_reset(0x7fff)
        d_routed = self._rdesc(
            "fp8_e4m3_b128", "int4_g128", flags=cm.CG_REQUANT_ROUTED_EXPERT,
            gptaq_alpha=0.5, foem_beta=0.2, hessian_damp=0.01, cal_tokens=64,
            holdout_flags=cm.CG_HOLDOUT_AUTO_DAMP_ON_RANK_DEF,
        )
        req = self._ws(d_routed)
        self.assertEqual(
            self.lib.cg_requant_slab(
                ctx, ctypes.byref(d_routed),
                ctypes.byref(self._wdesc("fp8_e4m3_b128")), ctypes.byref(self._wdesc("int4_g128", ptr=0x20000)),
                ctypes.byref(hess), 0, 128, 0x30000, req.scratch_bytes, None, None,
            ),
            cm.CG_ERR_OK,
        )
        self.assertAlmostEqual(self.lib.mock_alpha_at(1), 0.0, places=5)
        self.assertAlmostEqual(self.lib.mock_beta_at(1), 0.2, places=5)
        self.assertAlmostEqual(self.lib.mock_damp_at(1), 0.05, places=5)

    def test_all_quality_gates_and_bounded_escalation(self) -> None:
        cm = self.cmod
        ctx = self.lib.mock_ctx_ptr()
        base_ok = {
            "mse": 0.001, "sqnr_db": 35.0, "cos_sim": 0.99, "cos_noise_floor": 0.95,
            "tail_p999_ratio": 1.1, "frac_broken_gt1": 0.01, "saddle_j": 0.05,
        }
        cases = [
            ("max_mse", {"max_mse": 0.01}, {"mse": 0.02}),
            ("min_sqnr_db", {"min_sqnr_db": 30.0}, {"sqnr_db": 25.0}),
            ("min_cos_sim", {"min_cos_sim": 0.98}, {"cos_sim": 0.97}),
            ("cos_noise_margin", {"min_cos_margin": 0.02}, {"cos_sim": 0.965, "cos_noise_floor": 0.95}),
            ("max_tail_p999", {"max_tail_p999": 1.5}, {"tail_p999_ratio": 2.0}),
            ("max_frac_broken", {"max_frac_broken": 0.05}, {"frac_broken_gt1": 0.08}),
            ("max_saddle_j", {"max_saddle_j": 0.1}, {"saddle_j": 0.25}),
        ]
        for label, thr, bad in cases:
            self.lib.mock_reset(0x7fff)
            desc = self._rdesc("bf16", "int4_g128", **thr)
            req = self._ws(desc)
            st_bad = self._stats(**{**base_ok, **bad})
            rc = self.lib.cg_requant_slab(
                ctx, ctypes.byref(desc),
                ctypes.byref(self._wdesc("bf16")), ctypes.byref(self._wdesc("int4_g128", ptr=0x20000)),
                None, 0, 128, 0x30000, req.scratch_bytes, ctypes.byref(st_bad), None,
            )
            self.assertEqual(rc, cm.CG_ERR_QUALITY_GATE_FAILED, f"gate `{label}` did not fail")
            self.assertEqual(st_bad.passed_gate, 0)

        # Escalation cycle rejection (bpw(esc) <= bpw(dst))
        bad_req = cm.CgRequantWorkspaceReq(struct_size=ctypes.sizeof(cm.CgRequantWorkspaceReq), abi_version=1)
        desc_cyc = self._rdesc(
            "bf16", "int4_g128", flags=cm.CG_REQUANT_AUTO_ESCALATE, escalate_codec_id=self._cid("int4_g128"),
        )
        self.assertEqual(
            self.lib.cg_requant_workspace_bytes(None, ctypes.byref(desc_cyc), ctypes.byref(bad_req)),
            cm.CG_ERR_INVALID_ARG,
        )

        # 1-step AUTO_ESCALATE pass (int4_g128 -> int8)
        self.lib.mock_reset(0x7fff)
        esc_id = self._cid("int8")
        desc_esc = self._rdesc(
            "bf16", "int4_g128", flags=cm.CG_REQUANT_AUTO_ESCALATE,
            escalate_codec_id=esc_id, max_mse=0.01,
        )
        req = self._ws(desc_esc)
        st_esc = self._stats(**{**base_ok, "mse": 0.05})
        st_good = self._stats(**{**base_ok, "mse": 0.002})
        self.lib.mock_set_escalate_hook(ctypes.byref(st_esc), esc_id, ctypes.byref(st_good))
        rc = self.lib.cg_requant_slab(
            ctx, ctypes.byref(desc_esc),
            ctypes.byref(self._wdesc("bf16")), ctypes.byref(self._wdesc("int4_g128", ptr=0x20000)),
            None, 0, 128, 0x30000, req.scratch_bytes, ctypes.byref(st_esc), None,
        )
        self.assertEqual(rc, cm.CG_ERR_OK)
        self.assertEqual(st_esc.passed_gate, 1)
        self.assertEqual(st_esc.escalated_codec_id, esc_id)

        # Double-fail returns CG_ERR_QUALITY_GATE_FAILED with escalated_codec_id set
        self.lib.mock_reset(0x7fff)
        st_df = self._stats(**{**base_ok, "mse": 0.05})
        rc = self.lib.cg_requant_slab(
            ctx, ctypes.byref(desc_esc),
            ctypes.byref(self._wdesc("bf16")), ctypes.byref(self._wdesc("int4_g128", ptr=0x20000)),
            None, 0, 128, 0x30000, req.scratch_bytes, ctypes.byref(st_df), None,
        )
        self.assertEqual(rc, cm.CG_ERR_QUALITY_GATE_FAILED)
        self.assertEqual(st_df.passed_gate, 0)
        self.assertEqual(st_df.escalated_codec_id, esc_id)

    def test_stats_slab_finalize_and_python_rust_ffi(self) -> None:
        cm = self.cmod
        ctx = self.lib.mock_ctx_ptr()
        self.lib.mock_reset(0x7fff)

        desc = self._rdesc("bf16", "int4_g128", svd_rank=16)
        req = self._ws(desc)
        self.assertGreater(req.stats_scratch_bytes, 0)
        src = self._wdesc("bf16")
        dst = self._wdesc("int4_g128", ptr=0x20000)
        dst.svd_v_ptr = 0x60000
        self.assertEqual(
            self.lib.cg_requant_stats_slab(ctx, ctypes.byref(desc), ctypes.byref(src), 0, 128, 0x50000, req.stats_scratch_bytes, None),
            cm.CG_ERR_OK,
        )
        # Missing svd_v_scales_ptr must fail closed
        self.assertEqual(
            self.lib.cg_requant_finalize_stats(ctx, ctypes.byref(desc), 0x50000, req.stats_scratch_bytes, ctypes.byref(dst), None),
            cm.CG_ERR_INVALID_ARG,
        )
        dst.svd_v_scales_ptr = 0x68000
        self.assertEqual(
            self.lib.cg_requant_finalize_stats(ctx, ctypes.byref(desc), 0x50000, req.stats_scratch_bytes, ctypes.byref(dst), None),
            cm.CG_ERR_OK,
        )

        # Python CgRuntime live ctypes call
        import cg_ffi as py_ffi  # type: ignore[import-not-found]

        with py_ffi.CgRuntime(self.so_path, self.out) as rt:
            edesc = self._rdesc("bf16", "bf16_tca_tbe")
            py_req = rt.requant_workspace_bytes(edesc)
            self.assertGreater(py_req.scratch_bytes, 0)
            esrc = self._wdesc("bf16")
            edst = self._wdesc("bf16_tca_tbe", ptr=0x20000)
            st = self._stats()
            rt.requant_slab(edesc, esrc, edst, None, 0, 128, 0x30000, py_req.scratch_bytes, st, None)
            self.assertEqual(st.passed_gate, 1)

        # Rust 2024 compile & run against compiled libcg_runtime.so
        if shutil.which("rustc") is None:
            self.skipTest("rustc not installed")
        rs_dir = self.out / "rs_test"
        rs_dir.mkdir(exist_ok=True)
        (rs_dir / "cg_ffi.rs").write_text(render_cg_ffi_rs(), encoding="utf-8")
        (rs_dir / "main.rs").write_text(_RUST_DRIVER, encoding="utf-8")
        bin_path = rs_dir / "rs_requant_test"
        rlib_path = rs_dir / "libcg_ffi.rlib"
        subprocess.run(
            ["rustc", "--edition", "2024", "--crate-type", "lib", "--crate-name", "cg_ffi",
             "-D", "warnings", str(rs_dir / "cg_ffi.rs"), "-o", str(rlib_path)],
            check=True,
        )
        subprocess.run(
            ["rustc", "--edition", "2024", "-D", "warnings",
             "--extern", f"cg_ffi={rlib_path}", str(rs_dir / "main.rs"), "-o", str(bin_path)],
            check=True,
        )
        subprocess.run([str(bin_path), str(self.so_path)], check=True)


if __name__ == "__main__":
    unittest.main()
