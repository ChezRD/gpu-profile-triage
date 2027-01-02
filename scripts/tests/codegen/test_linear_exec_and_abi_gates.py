"""Tests for C11 `cg_linear_exec` (live RTX 4060 Ti + CUDA Graph), `cg_runtime_set_last_error`, and ABI/dispatch bundle gates."""
from __future__ import annotations

import copy
import hashlib
import json
import re
import shutil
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

from gpu_diag_lib.codegen_abi_gen import (  # noqa: E402
    render_cg_codec_abi_h,
    render_cg_codec_table_c,
    render_cg_requant_abi_h,
    render_cg_requant_table_c,
)
from gpu_diag_lib.codegen_bundle_api import render_cg_bundle_api_h  # noqa: E402
from gpu_diag_lib.codegen_bundle_gate import (  # noqa: E402
    compute_abi_sha256,
    extract_global_c_abi,
    verify_bundle,
)
from gpu_diag_lib.codegen_pipeline_api import (  # noqa: E402
    render_cg_pipeline_api_h,
    render_cg_pipeline_exec_c,
)
from gpu_diag_lib.codegen_regime_basis import (  # noqa: E402
    BUNDLE_ABI_VERSION,
    BUNDLE_SCHEMA_VERSION,
    compute_config_sha256,
    compute_table_sha256,
    isa_features_to_mask,
)
from gpu_diag_lib.codegen_runtime_api import (  # noqa: E402
    render_cg_runtime_loader_c,
    render_cg_runtime_loader_h,
)
from gpu_diag_lib.codegen_tool import run_codegen  # noqa: E402
from gpu_diag_lib.config_loader import load_abi_schema_cfg, load_codecs_cfg  # noqa: E402
from gpu_diag_lib.cuda_caps import probe_live_cuda_device  # noqa: E402

_LIVE_DRIVER_CPP = (Path(__file__).resolve().parent / "fixtures" / "linear_exec_live_driver.cpp").read_text(encoding="utf-8")


def _write_synthetic_gate_bundle(root: Path) -> tuple[Path, dict[str, Any]]:
    """Build a minimal valid bundle with ABI headers, Rust/Python binding stubs, and `codec_dispatch_table`."""
    bdir = root / "bundle"
    common = bdir / "common"
    r_ada = bdir / "rungs" / "r2b_ada"
    py_dir = bdir / "bindings" / "python"
    rs_dir = bdir / "bindings" / "rust"
    for d in (common, r_ada, py_dir, rs_dir):
        d.mkdir(parents=True, exist_ok=True)

    (bdir / "CMakeLists.txt").write_text("# test bundle\n", encoding="utf-8")
    (common / "primitives.cuh").write_text("// primitives\n", encoding="utf-8")
    (common / "dispatch.hpp").write_text("// dispatch\n", encoding="utf-8")
    ring_bytes = b"// ring abi\n"
    (common / "cg_ring_abi.h").write_bytes(ring_bytes)
    api_bytes = render_cg_bundle_api_h().encode("utf-8")
    (common / "cg_bundle_api.h").write_bytes(api_bytes)
    (common / "cg_launcher.cu").write_text("// launcher\n", encoding="utf-8")
    codec_h = render_cg_codec_abi_h().encode("utf-8")
    req_h = render_cg_requant_abi_h().encode("utf-8")
    (common / "cg_codec_abi.h").write_bytes(codec_h)
    (common / "cg_requant_abi.h").write_bytes(req_h)

    (r_ada / "primitives.cuh").write_text("// r2b prims\n", encoding="utf-8")
    (r_ada / "overrides.cuh").write_text("// r2b overrides\n", encoding="utf-8")
    (r_ada / "rung.cmake").write_text("# r2b cmake\n", encoding="utf-8")

    schema = load_abi_schema_cfg()
    wc = load_codecs_cfg()["weight_codecs"]
    py_lines = [f"assert ctypes.sizeof({sn}) == {int(schema['structs'][sn]['size_bytes'])}" for sn in schema["struct_order"]]
    (py_dir / "cg_codec_ffi.py").write_text("\n".join(py_lines) + "\n", encoding="utf-8")
    rs_lines = [f"const _: () = assert!(core::mem::size_of::<{sn}>() == {int(schema['structs'][sn]['size_bytes'])});" for sn in schema["struct_order"]]
    (rs_dir / "cg_ffi.rs").write_text("\n".join(rs_lines) + "\n", encoding="utf-8")

    cu_src = (
        'extern "C" __global__ void k_stub_int4(const uint4* x_u4, const void* w_raw, float* d_out, int m_dim, int n_dim, int k_dim) {}\n'
        'extern "C" __global__ void k_stub_fq2(const uint4* x_u4, const void* w_raw, float* d_out, int m_dim, int n_dim, int k_dim) {}\n'
        'extern "C" __global__ void k_stub_dec_fq2(const uint32_t* w_tiles, const float* row_scales, const uint32_t* x_u32, float* d_out, int n_dim, int k_dim) {}\n'
        'extern "C" __global__ void k_stub_norm(const float* x_in, float* y_out, int n_rows, int d_dim) {}\n'
    )
    (r_ada / "kernels.cu").write_text(cu_src, encoding="utf-8")

    def _mk_var(sym: str) -> dict[str, Any]:
        abi = extract_global_c_abi(cu_src, sym)
        assert abi is not None
        feats = ["imma_s8", "cp_async"]
        v: dict[str, Any] = {
            "symbol": sym,
            "path": "rungs/r2b_ada/kernels.cu",
            "tile": {"bm": 64, "bn": 64, "bk": 64, "stages": 2, "group_m": 8, "split_k": 1},
            "launch": {"threads_per_cta": 128, "min_blocks_per_sm": 2, "max_regs": 64, "static_smem_bytes": 4096, "dyn_smem_bytes": 0},
            "regime_bounds": {"min_m": 1, "max_m": 128},
            "required_isa_features": feats,
            "required_isa_mask": isa_features_to_mask(feats),
            "abi_sha256": compute_abi_sha256(abi),
        }
        v["config_sha256"] = compute_config_sha256(v)
        return v

    def _mk_role(op: str, mode: str, sym: str, wcodec: str | None = None, cid: int | None = None) -> dict[str, Any]:
        abi = extract_global_c_abi(cu_src, sym)
        assert abi is not None
        rm: dict[str, Any] = {
            "op": op,
            "mode": mode,
            "c_abi_params": abi,
            "abi_sha256": compute_abi_sha256(abi),
        }
        if wcodec is not None:
            rm["weight_codec"] = wcodec
        if cid is not None:
            rm["codec_id"] = cid
        return rm

    roles_spec = {
        "norm_quant": _mk_role("norm_quant", "rmsnorm_quant", "k_stub_norm"),
        "norm_rot_quant": _mk_role("norm_quant", "rmsnorm_rot_quant", "k_stub_norm"),
        "proj": _mk_role("imma", "int4_g128", "k_stub_int4", "int4_g128", int(wc["int4_g128"]["codec_id"])),
        "proj_fq2": _mk_role("imma", "fq2", "k_stub_fq2", "fq2", int(wc["fq2"]["codec_id"])),
        "proj_decode_fq2": _mk_role("gemv", "fq2", "k_stub_dec_fq2", "fq2", int(wc["fq2"]["codec_id"])),
    }

    role_tables: dict[str, Any] = {}
    for rn, sym in (
        ("norm_quant", "k_stub_norm"),
        ("norm_rot_quant", "k_stub_norm"),
        ("proj", "k_stub_int4"),
        ("proj_fq2", "k_stub_fq2"),
        ("proj_decode_fq2", "k_stub_dec_fq2"),
    ):
        vs = [_mk_var(sym)]
        role_tables[rn] = {"variants": vs, "table_sha256": compute_table_sha256(vs)}

    (common / "cg_pipeline_api.h").write_text(render_cg_pipeline_api_h(roles_spec=roles_spec), encoding="utf-8")
    (common / "cg_pipeline_exec.c").write_text(render_cg_pipeline_exec_c(roles_spec=roles_spec), encoding="utf-8")

    manifest: dict[str, Any] = {
        "schema_version": BUNDLE_SCHEMA_VERSION,
        "abi_version": BUNDLE_ABI_VERSION,
        "verified": True,
        "passed": True,
        "variants_mode": "1",
        "emitted_rungs": ["r2b_ada"],
        "common": {
            "ring_abi_sha256": hashlib.sha256(ring_bytes).hexdigest(),
            "bundle_api_sha256": hashlib.sha256(api_bytes).hexdigest(),
            "codec_abi_sha256": hashlib.sha256(codec_h).hexdigest(),
            "requant_abi_sha256": hashlib.sha256(req_h).hexdigest(),
        },
        "roles_spec": roles_spec,
        "codec_dispatch_table": {
            "int4_g128": {
                "codec_id": int(wc["int4_g128"]["codec_id"]),
                "prefill_role": "proj",
                "decode_role": None,
                "required_basis": "NONE",
                "norm_role": "norm_quant",
                "rungs": {"r2b_ada": {"available": True, "reason": None}},
            },
            "fq2": {
                "codec_id": int(wc["fq2"]["codec_id"]),
                "prefill_role": "proj_fq2",
                "decode_role": "proj_decode_fq2",
                "required_basis": "FWHT_128",
                "norm_role": "norm_rot_quant",
                "rungs": {"r2b_ada": {"available": True, "reason": None}},
            },
            "fp8_e4m3_b128": {
                "codec_id": int(wc["fp8_e4m3_b128"]["codec_id"]),
                "prefill_role": None,
                "decode_role": None,
                "required_basis": "NONE",
                "norm_role": "norm_quant",
                "rungs": {"r2b_ada": {"available": False, "reason": "not emitted"}},
            },
        },
        "rungs": {"r2b_ada": {"anchor_sm": "sm_89", "role_tables": role_tables}},
    }
    (bdir / "bundle_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return bdir, manifest


def _clone_mutated_bundle(src_dir: Path, dst_dir: Path) -> None:
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    shutil.copytree(src_dir, dst_dir)


class LinearExecAndAbiGatesTests(unittest.TestCase):
    _live_tmp: tempfile.TemporaryDirectory[str] | None = None
    _live_drv: Path | None = None
    _live_bdir: Path | None = None

    @classmethod
    def tearDownClass(cls) -> None:
        if cls._live_tmp is not None:
            cls._live_tmp.cleanup()
            cls._live_tmp = None
        cls._live_drv = None
        cls._live_bdir = None

    @classmethod
    def _ensure_live_driver(cls) -> tuple[Path, Path]:
        if cls._live_drv is not None and cls._live_bdir is not None:
            return cls._live_drv, cls._live_bdir
        dev = probe_live_cuda_device()
        nvcc = shutil.which("nvcc")
        cc = shutil.which("cc")
        cxx = shutil.which("c++")
        if dev is None or int(dev.get("sm_num") or 0) < 89 or not nvcc or not cc or not cxx:
            raise unittest.SkipTest("requires live sm_89+ GPU, nvcc, cc, and c++")

        wc = load_codecs_cfg()["weight_codecs"]
        specs = [
            ("proj", "imma", "int4_g128", "int4_g128"),
            ("proj_decode", "gemv", "int4_g128", "int4_g128"),
            ("proj_fq2", "imma", "fq2", "fq2"),
            ("proj_decode_fq2", "gemv", "fq2", "fq2"),
            ("proj_fq4", "imma", "fq4", "fq4"),
            ("proj_decode_fq4", "gemv", "fq4", "fq4"),
        ]
        cls._live_tmp = tempfile.TemporaryDirectory(prefix="cg_lin_live_")
        root = Path(cls._live_tmp.name)
        bdir = root / "bundle"
        common = bdir / "common"
        r_ada = bdir / "rungs" / "r2b_ada"
        common.mkdir(parents=True)
        r_ada.mkdir(parents=True)

        roles_spec: dict[str, dict[str, Any]] = {}
        role_tables: dict[str, dict[str, Any]] = {}
        kernels: list[dict[str, Any]] = []
        for role, op, quant, wcodec in specs:
            cu_p = r_ada / f"{role}.cu"
            res = run_codegen(op=op, quant=quant, sm="sm_89", io_dtype="i8_ue8m7", out_path=cu_p, verify=False)
            sym = str(res["kernel_name"])
            src = cu_p.read_text(encoding="utf-8")
            abi = extract_global_c_abi(src, sym)
            if abi is None:
                raise AssertionError(f"Missing ABI for {role} ({sym})")
            fb_p = r_ada / f"{role}.fatbin"
            nv = subprocess.run(
                [nvcc, "-fatbin", "-O3", "-std=c++20", "-gencode", "arch=compute_89,code=sm_89", str(cu_p), "-o", str(fb_p)],
                text=True, capture_output=True, check=False, timeout=120,
            )
            if nv.returncode != 0:
                raise AssertionError(f"nvcc fatbin failed for {role}:\n{nv.stderr}")
            pol = res["selected_policy"]
            bm = int(pol.get("bm") or 64)
            bn = int(pol.get("bn") or 64)
            bk = int(pol.get("bk") or 64)
            threads = int(pol.get("threads") or 128)
            min_ctas = int(pol.get("min_ctas") or 2)
            max_regs = int(pol.get("max_regs") or 128)
            static_smem = int(pol.get("static_smem_bytes") or 0)
            feats = ["imma_s8", "cp_async"] if op == "imma" else ["dp4a"]
            var = {
                "symbol": sym,
                "path": f"rungs/r2b_ada/{role}.cu",
                "tile": {"bm": bm, "bn": bn, "bk": bk, "stages": 2, "group_m": 8, "split_k": 1},
                "launch": {
                    "threads_per_cta": threads,
                    "min_blocks_per_sm": min_ctas,
                    "max_regs": max_regs,
                    "static_smem_bytes": static_smem,
                    "dyn_smem_bytes": 0,
                },
                "regime_bounds": {"min_m": 1, "max_m": 128},
                "required_isa_features": feats,
                "required_isa_mask": isa_features_to_mask(feats),
                "abi_sha256": compute_abi_sha256(abi),
            }
            var["config_sha256"] = compute_config_sha256(var)
            role_tables[role] = {"variants": [var], "table_sha256": compute_table_sha256([var])}
            roles_spec[role] = {
                "op": op,
                "mode": quant,
                "weight_codec": wcodec,
                "codec_id": int(wc[wcodec]["codec_id"]),
                "c_abi_params": abi,
                "abi_sha256": compute_abi_sha256(abi),
            }
            kernels.append({
                "role": role,
                "path": f"rungs/r2b_ada/{role}.cu",
                "decls": [(sym, "")],
                "threads": threads,
                "min_ctas": min_ctas,
                "max_regs": max_regs,
                "static_smem_bytes": static_smem,
                "mode": quant,
                "kernel_name": sym,
            })

        (common / "cg_bundle_api.h").write_text(render_cg_bundle_api_h(), encoding="utf-8")
        (common / "cg_codec_abi.h").write_text(render_cg_codec_abi_h(), encoding="utf-8")
        (common / "cg_requant_abi.h").write_text(render_cg_requant_abi_h(), encoding="utf-8")
        (common / "cg_codec_table.c").write_text(render_cg_codec_table_c(), encoding="utf-8")
        (common / "cg_requant_table.c").write_text(render_cg_requant_table_c(), encoding="utf-8")
        (common / "cg_runtime_loader.h").write_text(render_cg_runtime_loader_h(), encoding="utf-8")
        (common / "cg_runtime_loader.c").write_text(
            render_cg_runtime_loader_c(
                emitted_rungs=["r2b_ada"],
                rung_meta={"r2b_ada": {"anchor_sm": "sm_89", "sm_num": 89, "kernels": kernels, "role_tables": role_tables}},
            ),
            encoding="utf-8",
        )
        (common / "cg_pipeline_api.h").write_text(render_cg_pipeline_api_h(roles_spec=roles_spec), encoding="utf-8")
        (common / "cg_pipeline_exec.c").write_text(render_cg_pipeline_exec_c(roles_spec=roles_spec), encoding="utf-8")

        lib_so = root / "libcg_runtime.so"
        c_bld = subprocess.run(
            [
                cc, "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC",
                f"-I{common}",
                str(common / "cg_runtime_loader.c"),
                str(common / "cg_codec_table.c"),
                str(common / "cg_requant_table.c"),
                str(common / "cg_pipeline_exec.c"),
                "-ldl", "-o", str(lib_so),
            ],
            text=True, capture_output=True, check=False,
        )
        if c_bld.returncode != 0:
            raise AssertionError(f"libcg_runtime.so build failed:\n{c_bld.stderr}")

        drv_cpp = root / "drv.cpp"
        drv_exe = root / "drv"
        drv_cpp.write_text(_LIVE_DRIVER_CPP, encoding="utf-8")
        d_bld = subprocess.run(
            [
                cxx, "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
                f"-I{common}", str(drv_cpp),
                f"-L{root}", f"-Wl,-rpath,{root}", "-lcg_runtime", "-ldl", "-o", str(drv_exe),
            ],
            text=True, capture_output=True, check=False,
        )
        if d_bld.returncode != 0:
            raise AssertionError(f"driver build failed:\n{d_bld.stderr}")

        cls._live_drv = drv_exe
        cls._live_bdir = bdir
        return drv_exe, bdir

    def _run_live_mode(self, mode: str) -> str:
        drv_exe, bdir = self._ensure_live_driver()
        run = subprocess.run([str(drv_exe), str(bdir), mode], text=True, capture_output=True, check=False, timeout=90)
        self.assertEqual(run.returncode, 0, f"live driver ({mode}) failed:\nstdout={run.stdout}\nstderr={run.stderr}")
        self.assertIn(f"LINEAR_EXEC_{mode}: PASS", run.stdout)
        return run.stdout

    def test_runtime_set_last_error_and_legacy_pipeline_exec_compat(self) -> None:
        cc = shutil.which("cc")
        if not cc:
            self.skipTest("requires cc compiler")
        rt_h = render_cg_runtime_loader_h()
        rt_c = render_cg_runtime_loader_c(emitted_rungs=[], rung_meta={})
        self.assertIn("void cg_runtime_set_last_error(const char* msg);", rt_h)
        self.assertIn("void cg_runtime_set_last_error(const char* msg)", rt_c)

        with tempfile.TemporaryDirectory(prefix="cg_legacy_pipe_") as td:
            p = Path(td)
            (p / "cg_bundle_api.h").write_text(render_cg_bundle_api_h(), encoding="utf-8")
            (p / "cg_runtime_loader.h").write_text(rt_h, encoding="utf-8")
            (p / "cg_runtime_loader.c").write_text(rt_c, encoding="utf-8")
            roles_spec: dict[str, dict[str, Any]] = {}
            (p / "cg_pipeline_api.h").write_text(render_cg_pipeline_api_h(roles_spec=roles_spec), encoding="utf-8")
            (p / "cg_pipeline_exec.c").write_text(render_cg_pipeline_exec_c(roles_spec=roles_spec), encoding="utf-8")
            probe_c = p / "probe.c"
            probe_c.write_text(
                '#include "cg_runtime_loader.h"\n'
                '#include <string.h>\n'
                'int main(void) {\n'
                '    cg_runtime_set_last_error("linear_err_check");\n'
                '    if (strcmp(cg_last_error_str(NULL), "linear_err_check") != 0) return 1;\n'
                '    cg_runtime_set_last_error(NULL);\n'
                '    if (cg_last_error_str(NULL)[0] != \'\\0\') return 2;\n'
                '    return 0;\n'
                '}\n',
                encoding="utf-8",
            )
            comp = subprocess.run(
                [cc, "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", f"-I{p}", str(probe_c), str(p / "cg_runtime_loader.c"), str(p / "cg_pipeline_exec.c"), "-ldl", "-o", str(p / "probe")],
                text=True, capture_output=True, check=False,
            )
            self.assertEqual(comp.returncode, 0, comp.stderr)
            run = subprocess.run([str(p / "probe")], text=True, capture_output=True, check=False)
            self.assertEqual(run.returncode, 0, run.stderr)

    def test_linear_exec_abi_and_arg_mismatch_errors(self) -> None:
        self._run_live_mode("abi")

    def test_linear_exec_basis_mismatch_errors(self) -> None:
        self._run_live_mode("basis")

    def test_linear_exec_dtype_mismatch_errors(self) -> None:
        self._run_live_mode("dtype")

    def test_linear_exec_live_int4_fq2_fq4_graph_parity(self) -> None:
        out = self._run_live_mode("live")
        for label in ("int4_g128", "fq2", "fq4"):
            for m_tok in (1, 16):
                m_cos = re.search(rf"CASE {label} M={m_tok} cos=([0-9.]+) graph=BIT_EXACT", out)
                self.assertIsNotNone(m_cos, f"Missing live result for {label} M={m_tok}:\n{out}")
                self.assertGreaterEqual(float(m_cos.group(1)), 0.999, out)

    def test_bundle_abi_layout_mismatch_gate_tamper(self) -> None:
        with tempfile.TemporaryDirectory(prefix="cg_abi_gate_") as td:
            root = Path(td)
            base_dir, base_man = _write_synthetic_gate_bundle(root)
            ok = verify_bundle(base_dir, strict=False)
            self.assertTrue(ok["passed"], f"Baseline failed: {ok['failures']}")

            # 1. Tamper codec_abi_sha256
            d1 = root / "tamper_sha"
            _clone_mutated_bundle(base_dir, d1)
            (d1 / "common" / "cg_codec_abi.h").write_text(
                (d1 / "common" / "cg_codec_abi.h").read_text(encoding="utf-8") + "\n/* tampered */\n",
                encoding="utf-8",
            )
            r1 = verify_bundle(d1, strict=False)
            self.assertFalse(r1["passed"])
            self.assertTrue(any("BUNDLE_ABI_LAYOUT_MISMATCH" in f for f in r1["failures"]), r1["failures"])

            # 2. Tamper CgWeightDesc sizeof with re-sealed SHA (proves sizeof check itself runs!)
            d2 = root / "tamper_c_size"
            _clone_mutated_bundle(base_dir, d2)
            ch = (d2 / "common" / "cg_codec_abi.h").read_text(encoding="utf-8").replace(
                "sizeof(CgWeightDesc) == 192u", "sizeof(CgWeightDesc) == 188u"
            )
            (d2 / "common" / "cg_codec_abi.h").write_text(ch, encoding="utf-8")
            m2 = copy.deepcopy(base_man)
            m2["common"]["codec_abi_sha256"] = hashlib.sha256(ch.encode("utf-8")).hexdigest()
            (d2 / "bundle_manifest.json").write_text(json.dumps(m2, indent=2), encoding="utf-8")
            r2 = verify_bundle(d2, strict=False)
            self.assertFalse(r2["passed"])
            self.assertTrue(any("BUNDLE_ABI_LAYOUT_MISMATCH" in f and "CgWeightDesc" in f for f in r2["failures"]), r2["failures"])

            # 3. Tamper Python binding struct size
            d3 = root / "tamper_py"
            _clone_mutated_bundle(base_dir, d3)
            py_p = d3 / "bindings" / "python" / "cg_codec_ffi.py"
            py_p.write_text(py_p.read_text(encoding="utf-8").replace("== 120", "== 116"), encoding="utf-8")
            r3 = verify_bundle(d3, strict=False)
            self.assertFalse(r3["passed"])
            self.assertTrue(any("BUNDLE_ABI_LAYOUT_MISMATCH" in f and "CgRequantDesc" in f for f in r3["failures"]), r3["failures"])

            # 4. Tamper Rust binding struct size
            d4 = root / "tamper_rs"
            _clone_mutated_bundle(base_dir, d4)
            rs_p = d4 / "bindings" / "rust" / "cg_ffi.rs"
            rs_p.write_text(rs_p.read_text(encoding="utf-8").replace("CgHessianView>() == 88", "CgHessianView>() == 84"), encoding="utf-8")
            r4 = verify_bundle(d4, strict=False)
            self.assertFalse(r4["passed"])
            self.assertTrue(any("BUNDLE_ABI_LAYOUT_MISMATCH" in f and "CgHessianView" in f for f in r4["failures"]), r4["failures"])

    def test_bundle_mixed_bpw_dispatch_broken_gate_tamper(self) -> None:
        with tempfile.TemporaryDirectory(prefix="cg_disp_gate_") as td:
            root = Path(td)
            base_dir, base_man = _write_synthetic_gate_bundle(root)
            ok = verify_bundle(base_dir, strict=False)
            self.assertTrue(ok["passed"], f"Baseline failed: {ok['failures']}")

            # 1. Drop proj_fq2 from rung role_tables while available=true
            d1 = root / "drop_rtab"
            _clone_mutated_bundle(base_dir, d1)
            m1 = copy.deepcopy(base_man)
            del m1["rungs"]["r2b_ada"]["role_tables"]["proj_fq2"]
            (d1 / "bundle_manifest.json").write_text(json.dumps(m1, indent=2), encoding="utf-8")
            r1 = verify_bundle(d1, strict=False)
            self.assertFalse(r1["passed"])
            self.assertTrue(any("BUNDLE_MIXED_BPW_DISPATCH_BROKEN" in f and "proj_fq2" in f for f in r1["failures"]), r1["failures"])

            # 2. Remove C11 dispatch entry from cg_pipeline_exec.c
            d2 = root / "drop_case"
            _clone_mutated_bundle(base_dir, d2)
            ep = d2 / "common" / "cg_pipeline_exec.c"
            ep.write_text(ep.read_text(encoding="utf-8").replace("case 36u:", "case 254u:"), encoding="utf-8")
            r2 = verify_bundle(d2, strict=False)
            self.assertFalse(r2["passed"])
            self.assertTrue(any("BUNDLE_MIXED_BPW_DISPATCH_BROKEN" in f and "fq2" in f for f in r2["failures"]), r2["failures"])

            # 3. Corrupt codec_id in codec_dispatch_table
            d3 = root / "bad_cid"
            _clone_mutated_bundle(base_dir, d3)
            m3 = copy.deepcopy(base_man)
            m3["codec_dispatch_table"]["fq2"]["codec_id"] = 99
            (d3 / "bundle_manifest.json").write_text(json.dumps(m3, indent=2), encoding="utf-8")
            r3 = verify_bundle(d3, strict=False)
            self.assertFalse(r3["passed"])
            self.assertTrue(any("BUNDLE_MIXED_BPW_DISPATCH_BROKEN" in f and "codec_id" in f for f in r3["failures"]), r3["failures"])

            # 4. Drop norm_rot_quant from roles_spec
            d4 = root / "drop_norm"
            _clone_mutated_bundle(base_dir, d4)
            m4 = copy.deepcopy(base_man)
            del m4["roles_spec"]["norm_rot_quant"]
            (d4 / "bundle_manifest.json").write_text(json.dumps(m4, indent=2), encoding="utf-8")
            r4 = verify_bundle(d4, strict=False)
            self.assertFalse(r4["passed"])
            self.assertTrue(any("BUNDLE_MIXED_BPW_DISPATCH_BROKEN" in f and "norm_rot_quant" in f for f in r4["failures"]), r4["failures"])


if __name__ == "__main__":
    unittest.main()
