"""Tests for in-place `CgLayerWeights` upgrade, `update_graph` pointer swaps, and mixed-bpw dispatch."""
from __future__ import annotations

import ctypes
import importlib.util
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

ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from gpu_diag_lib.codegen_bundle_build import build_bundle  # noqa: E402
from gpu_diag_lib.codegen_multirung import emit_multirung_bundle  # noqa: E402
from gpu_diag_lib.codegen_pipeline_api import render_cg_pipeline_api_h  # noqa: E402
from gpu_diag_lib.codegen_runtime_api import render_cg_runtime_loader_h  # noqa: E402
from gpu_diag_lib.config_loader import load_abi_schema_cfg, load_codecs_cfg  # noqa: E402
from gpu_diag_lib.cuda_caps import probe_live_cuda_device  # noqa: E402


def _load_module_from_path(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load module spec for {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_bundle_cg_ffi(bundle_dir: Path) -> Any:
    py_dir = str(bundle_dir / "bindings" / "python")
    sys.path.insert(0, py_dir)
    try:
        for mod_name in ("cg_codec_ffi", "cg_ffi"):
            sys.modules.pop(mod_name, None)
        import cg_ffi as mod

        return mod
    finally:
        if sys.path and sys.path[0] == py_dir:
            sys.path.pop(0)


def _decode_ue8m7(bits: int) -> float:
    exp = (bits >> 7) & 0xFF
    mant = bits & 0x7F
    if exp == 0:
        return math.ldexp(float(mant), -133) if mant else 0.0
    if exp == 0xFF:
        return float("inf")
    return math.ldexp(1.0 + float(mant) / 128.0, exp - 127)


def _pack_f16_bits(val: float) -> int:
    return struct.unpack("<H", struct.pack("<e", val))[0]


def _make_fq2_buffers(n_rows: int, k_cols: int, seed: int) -> tuple[bytes, bytes, bytes, bytes]:
    n_blocks = n_rows * (k_cols // 256)
    raw = bytearray(n_blocks * 64)
    for i in range(len(raw)):
        raw[i] = (i * 37 + seed * 13 + 7) & 0xFF
    lut = struct.pack("<4f", -1.5, -0.5, 0.5, 1.5)
    n_grp = k_cols // 128
    aux = struct.pack(f"<{n_rows * n_grp}H", *[_pack_f16_bits(0.125 + 0.01 * ((i + seed) % 7)) for i in range(n_rows * n_grp)])
    row_sc = struct.pack(f"<{n_rows}H", *[_pack_f16_bits(0.5 + 0.02 * ((r + seed) % 5)) for r in range(n_rows)])
    return bytes(raw), lut, aux, row_sc


def _make_int4_g128_buffers(n_rows: int, k_cols: int, nib_byte: int, grp_scale: float) -> tuple[bytes, bytes, bytes]:
    n_grp = k_cols // 128
    raw = bytes([nib_byte] * (n_rows * (k_cols // 2)))
    aux = struct.pack(f"<{n_rows * n_grp}H", *([_pack_f16_bits(grp_scale)] * (n_rows * n_grp)))
    row_sc = struct.pack(f"<{n_rows}H", *([_pack_f16_bits(1.0)] * n_rows))
    return raw, aux, row_sc


class TestLayerWeightsCodecDescAndUpdateGraph(unittest.TestCase):
    _bundle_tmp: tempfile.TemporaryDirectory[str] | None = None
    _bundle_dir: Path | None = None
    _runtime_so: Path | None = None

    @classmethod
    def tearDownClass(cls) -> None:
        if cls._bundle_tmp is not None:
            cls._bundle_tmp.cleanup()
            cls._bundle_tmp = None
        cls._bundle_dir = None
        cls._runtime_so = None

    @classmethod
    def _ensure_live_bundle(cls) -> tuple[Path, Path]:
        if cls._bundle_dir is not None and cls._runtime_so is not None:
            return cls._bundle_dir, cls._runtime_so
        dev = probe_live_cuda_device()
        if dev is None or int(dev.get("sm_num") or 0) < 89 or not shutil.which("nvcc") or not shutil.which("cc"):
            raise unittest.SkipTest("requires live sm_89+ GPU, nvcc, and cc")
        cls._bundle_tmp = tempfile.TemporaryDirectory(prefix="cg_w33_live_")
        bdir = Path(cls._bundle_tmp.name) / "bundle"
        emit_multirung_bundle(
            out_dir=bdir,
            rungs="r2b_ada",
            fusion_level="L1",
            weight_quants="int4_g128,fq2",
            variants="1",
            verify=False,
            emit_py_demo=True,
        )
        br = build_bundle(bdir, rungs="r2b_ada")
        if not br.get("passed"):
            raise AssertionError(f"build_bundle failed: {br.get('failures')}")
        cls._bundle_dir = bdir
        cls._runtime_so = Path(str(br["runtime_so"]))
        return cls._bundle_dir, cls._runtime_so

    def test_layer_weights_no_stale_flat_fields_or_v2_forks(self) -> None:
        stale_re = re.compile(
            r"\bw_(?:qkv|o|ffn|down)_(?:raw|lut|aux|scales|keep_u4|keep_scales)\b"
            r"|\bCgLayerWeightsV2\b"
            r"|\bcg_exec_layer_\w*_v2\b",
        )
        offenders: list[str] = []
        for sub in ("templates", "scripts"):
            for p in sorted((ROOT / sub).rglob("*")):
                if not p.is_file() or p.suffix not in (".py", ".c", ".h", ".cu", ".cuh", ".tmpl", ".toml"):
                    continue
                if p.resolve() == Path(__file__).resolve():
                    continue
                for idx, line in enumerate(p.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
                    if stale_re.search(line):
                        # Only permit the explicit negative regression assertion on stale field absence.
                        if "assertFalse(hasattr(" in line and "w_ffn_keep_u4" in line:
                            continue
                        offenders.append(f"{p.relative_to(ROOT)}:{idx}: {line.strip()}")
        self.assertEqual(offenders, [], "stale flat CgLayerWeights fields or V2 forks found:\n" + "\n".join(offenders))

        # Standalone cg_ffi.py must stay <= 1500 LOC and import cleanly without cg_codec_ffi.py.
        cg_ffi_path = ROOT / "templates" / "common" / "bindings" / "python" / "cg_ffi.py"
        loc = len(cg_ffi_path.read_text(encoding="utf-8").splitlines())
        self.assertLessEqual(loc, 1500, f"cg_ffi.py exceeded 1500 LOC: {loc}")
        orig_path = list(sys.path)
        saved_codec = sys.modules.pop("cg_codec_ffi", None)
        saved_ffi = sys.modules.pop("cg_ffi", None)
        try:
            sys.path = [p for p in orig_path if not (Path(p) / "cg_codec_ffi.py").exists()]
            standalone = _load_module_from_path(cg_ffi_path, "cg_ffi_standalone_w33")
            self.assertEqual(ctypes.sizeof(standalone.CgWeightDesc), 192)
            self.assertEqual(ctypes.sizeof(standalone.CgLayerWeights), 840)
            self.assertFalse(hasattr(standalone.CgLayerWeights, "w_qkv_raw"))
            for field in ("w_qkv", "w_o", "w_ffn", "w_down"):
                self.assertTrue(hasattr(standalone.CgLayerWeights, field), f"missing {field}")
        finally:
            sys.path = orig_path
            sys.modules.pop("cg_ffi_standalone_w33", None)
            if saved_codec is not None:
                sys.modules["cg_codec_ffi"] = saved_codec
            if saved_ffi is not None:
                sys.modules["cg_ffi"] = saved_ffi

    def test_layer_weights_c11_cpp20_wpadded_and_python_offset_parity(self) -> None:
        cc = shutil.which("cc")
        cxx = shutil.which("c++")
        if not cc or not cxx:
            self.skipTest("requires cc and c++ compilers")

        with tempfile.TemporaryDirectory(prefix="cg_w33_abi_") as td:
            bdir = Path(td) / "b"
            emit_multirung_bundle(
                out_dir=bdir,
                rungs="r2b_ada",
                fusion_level="L1",
                weight_quants="int4_g128,fq2",
                variants="1",
                verify=False,
                emit_py_demo=True,
            )
            bundle_ffi = _load_bundle_cg_ffi(bdir)
            standalone_ffi = _load_module_from_path(
                ROOT / "templates" / "common" / "bindings" / "python" / "cg_ffi.py",
                "cg_ffi_standalone_parity_w33",
            )
            try:
                schema = load_abi_schema_cfg()
                expected_w_fields = [f["name"] for f in schema["structs"]["CgWeightDesc"]["fields"]]
                for label, mod in (("bundle", bundle_ffi), ("standalone", standalone_ffi)):
                    self.assertEqual(
                        [f[0] for f in mod.CgWeightDesc._fields_],
                        expected_w_fields,
                        f"{label} CgWeightDesc field order mismatch",
                    )
                    self.assertEqual(ctypes.sizeof(mod.CgWeightDesc), 192, f"{label} CgWeightDesc size mismatch")
                    self.assertEqual(ctypes.sizeof(mod.CgLayerWeights), 840, f"{label} CgLayerWeights size mismatch")

                lw_fields = [f[0] for f in bundle_ffi.CgLayerWeights._fields_]
                probe_lines = [
                    "#include <stddef.h>",
                    "#include <stdio.h>",
                    '#include "cg_pipeline_api.h"',
                    "int main(void) {",
                    '    printf("SZ_W %zu\\n", sizeof(CgWeightDesc));',
                    '    printf("SZ_LW %zu\\n", sizeof(CgLayerWeights));',
                ]
                for fnm in lw_fields:
                    probe_lines.append(f'    printf("LW.{fnm} %zu\\n", offsetof(CgLayerWeights, {fnm}));')
                for fnm in expected_w_fields:
                    probe_lines.append(f'    printf("WD.{fnm} %zu\\n", offsetof(CgWeightDesc, {fnm}));')
                probe_lines.append("    return 0;\n}")
                c_probe = Path(td) / "probe.c"
                cxx_probe = Path(td) / "probe.cpp"
                c_probe.write_text("\n".join(probe_lines), encoding="utf-8")
                cxx_probe.write_text("\n".join(probe_lines), encoding="utf-8")

                # 1) Strict -Wpadded -Werror check on CgWeightDesc + CgLayerWeights (C11 & C++20) and cg_codec_abi.h.
                api_h_txt = (bdir / "common" / "cg_pipeline_api.h").read_text(encoding="utf-8")
                lw_match = re.search(r"typedef struct CgLayerWeights \{.*?\} CgLayerWeights;", api_h_txt, re.DOTALL)
                self.assertIsNotNone(lw_match, "CgLayerWeights struct definition not found in cg_pipeline_api.h")
                strict_lw_lines = [
                    "#include <stddef.h>",
                    "#include <stdio.h>",
                    '#include "cg_codec_abi.h"',
                    lw_match.group(0),
                    "int main(void) {",
                    '    printf("SZ_W %zu\\n", sizeof(CgWeightDesc));',
                    '    printf("SZ_LW %zu\\n", sizeof(CgLayerWeights));',
                    *[f'    printf("LW.{fnm} %zu\\n", offsetof(CgLayerWeights, {fnm}));' for fnm in lw_fields],
                    *[f'    printf("WD.{fnm} %zu\\n", offsetof(CgWeightDesc, {fnm}));' for fnm in expected_w_fields],
                    "    return 0;\n}",
                ]
                c_lw = Path(td) / "probe_lw.c"
                cxx_lw = Path(td) / "probe_lw.cpp"
                c_lw.write_text("\n".join(strict_lw_lines), encoding="utf-8")
                cxx_lw.write_text("\n".join(strict_lw_lines), encoding="utf-8")
                r_c_lw = subprocess.run(
                    [cc, "-std=c11", "-Wall", "-Wextra", "-Werror", "-Wpadded", f"-I{bdir / 'common'}", str(c_lw), "-o", str(Path(td) / "probe_lw_c")],
                    text=True, capture_output=True, check=False,
                )
                self.assertEqual(r_c_lw.returncode, 0, f"CgLayerWeights C11 -Wpadded failed:\n{r_c_lw.stderr}")
                r_cxx_lw = subprocess.run(
                    [cxx, "-std=c++20", "-Wall", "-Wextra", "-Werror", "-Wpadded", f"-I{bdir / 'common'}", str(cxx_lw), "-o", str(Path(td) / "probe_lw_cxx")],
                    text=True, capture_output=True, check=False,
                )
                self.assertEqual(r_cxx_lw.returncode, 0, f"CgLayerWeights C++20 -Wpadded failed:\n{r_cxx_lw.stderr}")

                # 2) Full cg_pipeline_api.h compiles cleanly under C11 & C++20 -Wall -Wextra -Werror.
                c_exe = Path(td) / "probe_c"
                cxx_exe = Path(td) / "probe_cxx"
                r_c = subprocess.run(
                    [cc, "-std=c11", "-Wall", "-Wextra", "-Werror", f"-I{bdir / 'common'}", str(c_probe), "-o", str(c_exe)],
                    text=True, capture_output=True, check=False,
                )
                self.assertEqual(r_c.returncode, 0, f"full cg_pipeline_api.h C11 failed:\n{r_c.stderr}")
                r_cxx = subprocess.run(
                    [cxx, "-std=c++20", "-Wall", "-Wextra", "-Werror", f"-I{bdir / 'common'}", str(cxx_probe), "-o", str(cxx_exe)],
                    text=True, capture_output=True, check=False,
                )
                self.assertEqual(r_cxx.returncode, 0, f"full cg_pipeline_api.h C++20 failed:\n{r_cxx.stderr}")

                # 3) Fallback path without cg_codec_abi.h compiles cleanly and produces identical layout.
                no_codec_dir = Path(td) / "no_codec"
                no_codec_dir.mkdir()
                shutil.copy2(bdir / "common" / "cg_bundle_api.h", no_codec_dir / "cg_bundle_api.h")
                (no_codec_dir / "cg_runtime_loader.h").write_text(render_cg_runtime_loader_h(), encoding="utf-8")
                (no_codec_dir / "cg_pipeline_api.h").write_text(render_cg_pipeline_api_h(roles_spec={}), encoding="utf-8")
                r_fb = subprocess.run(
                    [cc, "-std=c11", "-Wall", "-Wextra", "-Werror", f"-I{no_codec_dir}", str(c_probe), "-o", str(Path(td) / "probe_fb")],
                    text=True, capture_output=True, check=False,
                )
                self.assertEqual(r_fb.returncode, 0, f"fallback C11 failed:\n{r_fb.stderr}")

                parsed_c = dict(line.split() for line in subprocess.run([str(c_exe)], check=True, capture_output=True, text=True).stdout.splitlines())
                parsed_fb = dict(line.split() for line in subprocess.run([str(Path(td) / "probe_fb")], check=True, capture_output=True, text=True).stdout.splitlines())
                self.assertEqual(parsed_c, parsed_fb, "fallback CgWeightDesc/CgLayerWeights diverged from cg_codec_abi.h")
                self.assertEqual(int(parsed_c["SZ_W"]), 192)
                self.assertEqual(int(parsed_c["SZ_LW"]), 840)

                for label, mod in (("bundle", bundle_ffi), ("standalone", standalone_ffi)):
                    for fnm in lw_fields:
                        self.assertEqual(getattr(mod.CgLayerWeights, fnm).offset, int(parsed_c[f"LW.{fnm}"]), f"{label} LW.{fnm}")
                    for fnm in expected_w_fields:
                        self.assertEqual(getattr(mod.CgWeightDesc, fnm).offset, int(parsed_c[f"WD.{fnm}"]), f"{label} WD.{fnm}")
            finally:
                sys.modules.pop("cg_ffi_standalone_parity_w33", None)

    def test_layer_update_graph_decode_and_prefill_bit_exact(self) -> None:
        bdir, rt_so = self._ensure_live_bundle()
        cg_ffi = _load_bundle_cg_ffi(bdir)

        h_dim, n_q, n_kv, hd = 256, 2, 2, 128
        n_grp = h_dim // 128
        m_pre = 16
        u16_one_ue8m7 = 0x3F80

        with cg_ffi.CgRuntime(rt_so, bdir, device_id=0) as rt:
            stream = rt.stream_create()
            allocs: list[int] = []
            g_dec = 0
            g_pre = 0
            try:
                def _a(nb: int) -> int:
                    p = rt.alloc(max(256, nb))
                    rt.memset_zero(p, max(256, nb))
                    allocs.append(p)
                    return p

                # Two distinct deterministic weight sets A and B (int4_g128)
                wo_a, wso_a, row_ones = _make_int4_g128_buffers(h_dim, h_dim, 0x99, 0.5)
                wdn_a, wsdn_a, _ = _make_int4_g128_buffers(h_dim, h_dim, 0xAA, 0.25)
                wo_b, wso_b, _ = _make_int4_g128_buffers(h_dim, h_dim, 0xBB, 0.375)
                wdn_b, wsdn_b, _ = _make_int4_g128_buffers(h_dim, h_dim, 0xCC, 0.125)

                d_wo_a, d_wso_a = _a(len(wo_a)), _a(len(wso_a))
                d_wdn_a, d_wsdn_a = _a(len(wdn_a)), _a(len(wsdn_a))
                d_wo_b, d_wso_b = _a(len(wo_b)), _a(len(wso_b))
                d_wdn_b, d_wsdn_b = _a(len(wdn_b)), _a(len(wsdn_b))
                d_row_ones = _a(len(row_ones))
                rt.h2d(d_wo_a, wo_a)
                rt.h2d(d_wso_a, wso_a)
                rt.h2d(d_wdn_a, wdn_a)
                rt.h2d(d_wsdn_a, wsdn_a)
                rt.h2d(d_wo_b, wo_b)
                rt.h2d(d_wso_b, wso_b)
                rt.h2d(d_wdn_b, wdn_b)
                rt.h2d(d_wsdn_b, wsdn_b)
                rt.h2d(d_row_ones, row_ones)

                d_gam = _a(h_dim * 4)
                rt.h2d(d_gam, struct.pack(f"<{h_dim}f", *([1.0] * h_dim)))
                d_kmean = _a(n_kv * hd * 4)
                d_pos = _a(64 * 4)
                d_slot = _a(64 * 4)
                d_bt = _a(n_kv * 4 * 4)
                rt.h2d(d_pos, struct.pack("<64i", *range(64)))
                rt.h2d(d_slot, struct.pack("<64i", *range(64)))
                rt.h2d(d_bt, struct.pack(f"<{n_kv * 4}i", *[i % 4 for i in range(n_kv * 4)]))

                d_kv = _a(n_kv * 4 * 8192)
                d_kb1 = _a(n_kv * (hd // 32) * 64 * 4)
                d_act_pg = _a(n_kv * 4)
                rt.h2d(d_act_pg, struct.pack(f"<{n_kv}i", *([4] * n_kv)))

                ping_in_bytes = bytes([1 + (i % 7) for i in range(m_pre * h_dim)])
                ping_in_sc_bytes = struct.pack(f"<{m_pre * n_grp}H", *([u16_one_ue8m7] * (m_pre * n_grp)))
                d_ping_in = _a(m_pre * h_dim)
                d_ping_in_sc = _a(m_pre * n_grp * 2)
                rt.h2d(d_ping_in, ping_in_bytes)
                rt.h2d(d_ping_in_sc, ping_in_sc_bytes)

                d_o_in = _a(m_pre * h_dim)
                d_o_in_sc = _a(m_pre * 4)
                d_dn_in = _a(m_pre * h_dim)
                d_dn_in_sc = _a(m_pre * 4)
                rt.h2d(d_o_in, bytes([2] * (m_pre * h_dim)))
                rt.h2d(d_o_in_sc, struct.pack(f"<{m_pre}f", *([0.01] * m_pre)))
                rt.h2d(d_dn_in, bytes([3] * (m_pre * h_dim)))
                rt.h2d(d_dn_in_sc, struct.pack(f"<{m_pre}f", *([0.01] * m_pre)))

                d_act_q = _a(m_pre * h_dim)
                d_act_sc = _a(m_pre * 4)
                d_act_sum = _a(m_pre * 4)
                d_q = _a(n_q * m_pre * hd)
                d_k = _a(n_kv * m_pre * hd)
                d_v = _a(n_kv * m_pre * hd)
                d_qs_u = _a(n_q * m_pre * 2)
                d_ks_u = _a(n_kv * m_pre * 2)
                d_vs_u = _a(n_kv * m_pre * 2)
                d_qs_f = _a(n_q * 4)
                d_ks_f = _a(n_kv * m_pre * 4)
                d_vs_f = _a(n_kv * m_pre * 4)
                rt.h2d(d_qs_u, struct.pack(f"<{n_q * m_pre}H", *([u16_one_ue8m7] * (n_q * m_pre))))
                rt.h2d(d_ks_u, struct.pack(f"<{n_kv * m_pre}H", *([u16_one_ue8m7] * (n_kv * m_pre))))
                rt.h2d(d_vs_u, struct.pack(f"<{n_kv * m_pre}H", *([u16_one_ue8m7] * (n_kv * m_pre))))
                rt.h2d(d_qs_f, struct.pack(f"<{n_q}f", *([0.01] * n_q)))
                rt.h2d(d_ks_f, struct.pack(f"<{n_kv * m_pre}f", *([0.01] * (n_kv * m_pre))))
                rt.h2d(d_vs_f, struct.pack(f"<{n_kv * m_pre}f", *([0.01] * (n_kv * m_pre))))

                d_pong_a = _a(m_pre * h_dim)
                d_pong_sc_a = _a(m_pre * n_grp * 2)
                d_pong_b = _a(m_pre * h_dim)
                d_pong_sc_b = _a(m_pre * n_grp * 2)
                d_out_f = _a(n_q * m_pre * hd * 4)
                d_part_o = _a(n_q * hd * 4)
                d_part_m = _a(n_q * 4)
                d_part_l = _a(n_q * 4)

                lw_a = cg_ffi.CgLayerWeights(
                    norm_attn_gamma=d_gam, norm_ffn_gamma=d_gam,
                    qk_gamma_k=d_gam, qk_gamma_v=d_gam, k_mean=d_kmean,
                    w_o=cg_ffi.CgWeightDesc(data_ptr=d_wo_a, aux_ptr=d_wso_a, scales_ptr=d_row_ones),
                    w_down=cg_ffi.CgWeightDesc(data_ptr=d_wdn_a, aux_ptr=d_wsdn_a, scales_ptr=d_row_ones),
                )
                lw_b = cg_ffi.CgLayerWeights(
                    norm_attn_gamma=d_gam, norm_ffn_gamma=d_gam,
                    qk_gamma_k=d_gam, qk_gamma_v=d_gam, k_mean=d_kmean,
                    w_o=cg_ffi.CgWeightDesc(data_ptr=d_wo_b, aux_ptr=d_wso_b, scales_ptr=d_row_ones),
                    w_down=cg_ffi.CgWeightDesc(data_ptr=d_wdn_b, aux_ptr=d_wsdn_b, scales_ptr=d_row_ones),
                )
                kv = cg_ffi.CgKvView(
                    kv_pages=d_kv, k_b1=d_kb1, block_tables=d_bt, slot_mapping=d_slot,
                    active_pages=d_act_pg, pos=d_pos, max_pages=4, page_tokens=32, rotary_dim=64,
                )

                def _make_sc(pong_q: int, pong_sc: int) -> Any:
                    return cg_ffi.CgLayerScratch(
                        ping_q=d_ping_in, ping_scales=d_ping_in_sc,
                        pong_q=pong_q, pong_scales=pong_sc,
                        act_q=d_act_q, act_scale_f32=d_act_sc, act_sum_i32=d_act_sum,
                        o_in_q=d_o_in, o_in_scale_f32=d_o_in_sc,
                        down_in_q=d_dn_in, down_in_scale_f32=d_dn_in_sc,
                        k_in=d_k, v_in=d_v, k_scales_in=d_ks_u, v_scales_in=d_vs_u,
                        q_q=d_q, q_scales_ue8m7=d_qs_u,
                        q_scales_f32=d_qs_f, k_scales_f32=d_ks_f, v_scales_f32=d_vs_f,
                        part_o=d_part_o, part_m=d_part_m, part_l=d_part_l,
                        d_out_f32=d_out_f,
                    )

                sc_a = _make_sc(d_pong_a, d_pong_sc_a)
                sc_b = _make_sc(d_pong_b, d_pong_sc_b)

                for mode in ("decode", "prefill"):
                    m_tok = 1 if mode == "decode" else m_pre
                    n_qb = m_tok * h_dim
                    n_sb = m_tok * n_grp * 2
                    step = cg_ffi.CgStepDesc(
                        n_tokens=m_tok, seq_len=m_tok, prefix_len=0,
                        hidden_size=h_dim, intermediate_size=h_dim,
                        n_q_heads=n_q, n_kv_heads=n_kv, head_dim=hd, batch_size=1,
                        split_kv=1, split_k=1, eps=1e-6, inv_sqrt_d=1.0 / math.sqrt(hd),
                        mix_scale=1.0, neg_two_log2_theta_over_d=-2.0 * math.log2(10000.0) / hd,
                    )
                    exec_fn = rt.exec_decode if mode == "decode" else rt.exec_prefill
                    cap_fn = rt.exec_decode_capture_graph if mode == "decode" else rt.exec_prefill_capture_graph
                    upd_fn = rt.exec_decode_update_graph if mode == "decode" else rt.exec_prefill_update_graph

                    # Direct reference with weight set A and B (resetting mutated ping_in each run).
                    rt.h2d(d_ping_in, ping_in_bytes)
                    rt.h2d(d_ping_in_sc, ping_in_sc_bytes)
                    rt.memset_zero(d_pong_a, n_qb)
                    rt.memset_zero(d_pong_sc_a, n_sb)
                    exec_fn(lw_a, kv, sc_a, step)
                    rt.sync()
                    ref_a_q = rt.d2h(d_pong_a, n_qb)
                    ref_a_sc = rt.d2h(d_pong_sc_a, n_sb)

                    rt.h2d(d_ping_in, ping_in_bytes)
                    rt.h2d(d_ping_in_sc, ping_in_sc_bytes)
                    rt.memset_zero(d_pong_b, n_qb)
                    rt.memset_zero(d_pong_sc_b, n_sb)
                    exec_fn(lw_b, kv, sc_b, step)
                    rt.sync()
                    ref_b_q = rt.d2h(d_pong_b, n_qb)
                    ref_b_sc = rt.d2h(d_pong_sc_b, n_sb)
                    self.assertNotEqual((ref_a_q, ref_a_sc), (ref_b_q, ref_b_sc), f"{mode}: weight sets A and B produced identical output")

                    # Capture graph on (lw_a, sc_a), then update in place to (lw_b, sc_b).
                    rt.h2d(d_ping_in, ping_in_bytes)
                    rt.h2d(d_ping_in_sc, ping_in_sc_bytes)
                    rt.memset_zero(d_pong_a, n_qb)
                    rt.memset_zero(d_pong_sc_a, n_sb)
                    rt.memset_zero(d_pong_b, n_qb)
                    rt.memset_zero(d_pong_sc_b, n_sb)
                    gexec = cap_fn(lw_a, kv, sc_a, step, stream)
                    if mode == "decode":
                        g_dec = gexec
                    else:
                        g_pre = gexec
                    rc, _reinst = upd_fn(gexec, lw_b, kv, sc_b, step, stream)
                    self.assertEqual(rc, 0, f"{mode}: update_graph failed rc={rc}")
                    rt.graph_launch(gexec, stream)
                    rt.sync(stream)
                    self.assertEqual(rt.d2h(d_pong_b, n_qb), ref_b_q, f"{mode}: updated graph q mismatch vs direct B")
                    self.assertEqual(rt.d2h(d_pong_sc_b, n_sb), ref_b_sc, f"{mode}: updated graph sc mismatch vs direct B")
                    self.assertEqual(rt.d2h(d_pong_a, n_qb), bytes(n_qb), f"{mode}: stale buffer A was modified after update")
            finally:
                if g_dec:
                    rt.graph_destroy(g_dec)
                if g_pre:
                    rt.graph_destroy(g_pre)
                rt.stream_destroy(stream)
                for p in allocs:
                    rt.free(p)

    def test_layer_mixed_bpw_per_projection_dispatch(self) -> None:
        bdir, rt_so = self._ensure_live_bundle()
        cg_ffi = _load_bundle_cg_ffi(bdir)
        wc = load_codecs_cfg()["weight_codecs"]
        cid_i4 = int(wc["int4_g128"]["codec_id"])
        cid_fq2 = int(wc["fq2"]["codec_id"])
        basis_fwht128 = 1  # CG_BASIS_FWHT_128

        h_dim, n_q, n_kv, hd = 256, 2, 2, 128
        qkv_dim = (n_q + 2 * n_kv) * hd
        n_grp_h = h_dim // 128
        n_grp_qkv = qkv_dim // 128
        m_pre = 16
        u16_one_ue8m7 = 0x3F80

        with cg_ffi.CgRuntime(rt_so, bdir, device_id=0) as rt:
            allocs: list[int] = []
            try:
                def _a(nb: int) -> int:
                    p = rt.alloc(max(256, nb))
                    rt.memset_zero(p, max(256, nb))
                    allocs.append(p)
                    return p

                # w_qkv uses fq2 (codec_id=36, FWHT_128), w_o uses int4_g128 (codec_id=20, NONE).
                qkv_raw, qkv_lut, qkv_aux, qkv_sc = _make_fq2_buffers(qkv_dim, h_dim, seed=3)
                o_raw, o_aux, o_sc = _make_int4_g128_buffers(h_dim, h_dim, 0x99, 0.5)
                d_qkv_raw, d_qkv_lut = _a(len(qkv_raw)), _a(len(qkv_lut))
                d_qkv_aux, d_qkv_sc = _a(len(qkv_aux)), _a(len(qkv_sc))
                d_o_raw, d_o_aux, d_o_sc = _a(len(o_raw)), _a(len(o_aux)), _a(len(o_sc))
                rt.h2d(d_qkv_raw, qkv_raw)
                rt.h2d(d_qkv_lut, qkv_lut)
                rt.h2d(d_qkv_aux, qkv_aux)
                rt.h2d(d_qkv_sc, qkv_sc)
                rt.h2d(d_o_raw, o_raw)
                rt.h2d(d_o_aux, o_aux)
                rt.h2d(d_o_sc, o_sc)

                d_gam = _a(h_dim * 4)
                rt.h2d(d_gam, struct.pack(f"<{h_dim}f", *([1.0] * h_dim)))
                d_kmean = _a(n_kv * hd * 4)
                d_pos = _a(64 * 4)
                d_slot = _a(64 * 4)
                d_bt = _a(n_kv * 4 * 4)
                rt.h2d(d_pos, struct.pack("<64i", *range(64)))
                rt.h2d(d_slot, struct.pack("<64i", *range(64)))
                rt.h2d(d_bt, struct.pack(f"<{n_kv * 4}i", *[i % 4 for i in range(n_kv * 4)]))
                d_kv = _a(n_kv * 4 * 8192)
                d_kb1 = _a(n_kv * (hd // 32) * 64 * 4)
                d_act_pg = _a(n_kv * 4)
                rt.h2d(d_act_pg, struct.pack(f"<{n_kv}i", *([4] * n_kv)))

                d_ping = _a(m_pre * h_dim)
                d_ping_sc = _a(m_pre * n_grp_h * 2)
                d_act_q = _a(m_pre * h_dim)
                d_act_sc = _a(m_pre * 4)
                d_act_sum = _a(m_pre * 4)
                d_o_in = _a(m_pre * h_dim)
                d_o_in_sc = _a(m_pre * 4)
                rt.h2d(d_ping, bytes([1 + (i % 5) for i in range(m_pre * h_dim)]))
                rt.h2d(d_ping_sc, struct.pack(f"<{m_pre * n_grp_h}H", *([u16_one_ue8m7] * (m_pre * n_grp_h))))
                rt.h2d(d_o_in, bytes([2] * (m_pre * h_dim)))
                rt.h2d(d_o_in_sc, struct.pack(f"<{m_pre}f", *([0.01] * m_pre)))

                d_pong_q = _a(m_pre * qkv_dim)
                d_pong_sc = _a(m_pre * n_grp_qkv * 2)
                d_ref_q = _a(m_pre * h_dim)
                d_ref_sc = _a(m_pre * n_grp_h * 2)
                d_q = _a(n_q * m_pre * hd)
                d_k = _a(n_kv * m_pre * hd)
                d_v = _a(n_kv * m_pre * hd)
                d_qs_u = _a(n_q * m_pre * 2)
                d_ks_u = _a(n_kv * m_pre * 2)
                d_vs_u = _a(n_kv * m_pre * 2)
                d_qs_f = _a(n_q * 4)
                d_ks_f = _a(n_kv * m_pre * 4)
                d_vs_f = _a(n_kv * m_pre * 4)
                d_out_f = _a(n_q * m_pre * hd * 4)
                d_part_o = _a(n_q * hd * 4)
                d_part_m = _a(n_q * 4)
                d_part_l = _a(n_q * 4)
                rt.h2d(d_qs_u, struct.pack(f"<{n_q * m_pre}H", *([u16_one_ue8m7] * (n_q * m_pre))))
                rt.h2d(d_ks_u, struct.pack(f"<{n_kv * m_pre}H", *([u16_one_ue8m7] * (n_kv * m_pre))))
                rt.h2d(d_vs_u, struct.pack(f"<{n_kv * m_pre}H", *([u16_one_ue8m7] * (n_kv * m_pre))))
                rt.h2d(d_qs_f, struct.pack(f"<{n_q}f", *([0.01] * n_q)))
                rt.h2d(d_ks_f, struct.pack(f"<{n_kv * m_pre}f", *([0.01] * (n_kv * m_pre))))
                rt.h2d(d_vs_f, struct.pack(f"<{n_kv * m_pre}f", *([0.01] * (n_kv * m_pre))))

                wd_qkv_fq2 = cg_ffi.CgWeightDesc(
                    struct_size=ctypes.sizeof(cg_ffi.CgWeightDesc),
                    abi_version=cg_ffi.CG_CODEC_ABI_VERSION,
                    codec_id=cid_fq2,
                    basis_id=basis_fwht128,
                    n_rows=qkv_dim,
                    k_cols=h_dim,
                    data_ptr=d_qkv_raw,
                    lut_ptr=d_qkv_lut,
                    aux_ptr=d_qkv_aux,
                    scales_ptr=d_qkv_sc,
                )
                wd_o_i4 = cg_ffi.CgWeightDesc(
                    struct_size=ctypes.sizeof(cg_ffi.CgWeightDesc),
                    abi_version=cg_ffi.CG_CODEC_ABI_VERSION,
                    codec_id=cid_i4,
                    basis_id=0,
                    n_rows=h_dim,
                    k_cols=h_dim,
                    data_ptr=d_o_raw,
                    aux_ptr=d_o_aux,
                    scales_ptr=d_o_sc,
                )
                lw_mixed = cg_ffi.CgLayerWeights(
                    norm_attn_gamma=d_gam,
                    qk_gamma_k=d_gam,
                    qk_gamma_v=d_gam,
                    k_mean=d_kmean,
                    w_qkv=wd_qkv_fq2,
                    w_o=wd_o_i4,
                )
                kv = cg_ffi.CgKvView(
                    kv_pages=d_kv, k_b1=d_kb1, block_tables=d_bt, slot_mapping=d_slot,
                    active_pages=d_act_pg, pos=d_pos, max_pages=4, page_tokens=32, rotary_dim=64,
                )
                sc = cg_ffi.CgLayerScratch(
                    ping_q=d_ping, ping_scales=d_ping_sc,
                    pong_q=d_pong_q, pong_scales=d_pong_sc,
                    act_q=d_act_q, act_scale_f32=d_act_sc, act_sum_i32=d_act_sum,
                    o_in_q=d_o_in, o_in_scale_f32=d_o_in_sc,
                    k_in=d_k, v_in=d_v, k_scales_in=d_ks_u, v_scales_in=d_vs_u,
                    q_q=d_q, q_scales_ue8m7=d_qs_u,
                    q_scales_f32=d_qs_f, k_scales_f32=d_ks_f, v_scales_f32=d_vs_f,
                    part_o=d_part_o, part_m=d_part_m, part_l=d_part_l,
                    d_out_f32=d_out_f,
                )

                for m_tok in (1, m_pre):
                    step = cg_ffi.CgStepDesc(
                        n_tokens=m_tok, seq_len=m_tok, prefix_len=0,
                        hidden_size=h_dim, intermediate_size=h_dim,
                        n_q_heads=n_q, n_kv_heads=n_kv, head_dim=hd, batch_size=1,
                        split_kv=1, split_k=1, eps=1e-6, inv_sqrt_d=1.0 / math.sqrt(hd),
                        mix_scale=1.0, neg_two_log2_theta_over_d=-2.0 * math.log2(10000.0) / hd,
                    )
                    rt.memset_zero(d_pong_q, m_tok * h_dim)
                    rt.memset_zero(d_pong_sc, m_tok * n_grp_h * 2)
                    if m_tok == 1:
                        rt.exec_decode(lw_mixed, kv, sc, step)
                    else:
                        rt.exec_prefill(lw_mixed, kv, sc, step)
                    rt.sync()
                    got_q = rt.d2h(d_pong_q, m_tok * h_dim)
                    got_sc = rt.d2h(d_pong_sc, m_tok * n_grp_h * 2)
                    self.assertTrue(any(b != 0 for b in got_q), f"M={m_tok}: mixed-bpw layer produced zero output")
                    sc_vals = struct.unpack(f"<{m_tok * n_grp_h}H", got_sc)
                    self.assertTrue(all(math.isfinite(_decode_ue8m7(s)) and _decode_ue8m7(s) > 0.0 for s in sc_vals))

                    # Verify w_o matches direct cg_linear_exec(int4_g128) bit-for-bit.
                    x_act = cg_ffi.CgActDesc(
                        struct_size=ctypes.sizeof(cg_ffi.CgActDesc),
                        abi_version=cg_ffi.CG_CODEC_ABI_VERSION,
                        dtype_id=2, basis_id=0, m_tokens=m_tok, dim=h_dim,
                        data_ptr=d_o_in, scales_ptr=d_o_in_sc, row_sum_ptr=d_act_sum,
                    )
                    res_act = cg_ffi.CgActDesc(
                        struct_size=ctypes.sizeof(cg_ffi.CgActDesc),
                        abi_version=cg_ffi.CG_CODEC_ABI_VERSION,
                        dtype_id=1, basis_id=0, m_tokens=m_tok, dim=h_dim,
                        data_ptr=d_ping, scales_ptr=d_ping_sc,
                    )
                    y_act = cg_ffi.CgActDesc(
                        struct_size=ctypes.sizeof(cg_ffi.CgActDesc),
                        abi_version=cg_ffi.CG_CODEC_ABI_VERSION,
                        dtype_id=1, basis_id=0, m_tokens=m_tok, dim=h_dim,
                        data_ptr=d_ref_q, scales_ptr=d_ref_sc,
                    )
                    opts = cg_ffi.CgLinearOpts(
                        struct_size=ctypes.sizeof(cg_ffi.CgLinearOpts),
                        abi_version=cg_ffi.CG_CODEC_ABI_VERSION,
                        mix_scale=1.0,
                    )
                    rt.memset_zero(d_ref_q, m_tok * h_dim)
                    rt.memset_zero(d_ref_sc, m_tok * n_grp_h * 2)
                    rc_lin = rt._lib.cg_linear_exec(
                        rt._ctx, ctypes.byref(x_act), ctypes.byref(wd_o_i4),
                        ctypes.byref(res_act), ctypes.byref(y_act),
                        0, 0, ctypes.byref(opts), None,
                    )
                    self.assertEqual(rc_lin, 0, f"M={m_tok}: direct cg_linear_exec failed rc={rc_lin}")
                    rt.sync()
                    self.assertEqual(got_q, rt.d2h(d_ref_q, m_tok * h_dim), f"M={m_tok}: layer w_o q != cg_linear_exec")
                    self.assertEqual(got_sc, rt.d2h(d_ref_sc, m_tok * n_grp_h * 2), f"M={m_tok}: layer w_o sc != cg_linear_exec")

                # Fail-closed negative checks for non-zero codec_id descriptors.
                step_neg = cg_ffi.CgStepDesc(
                    n_tokens=m_pre, seq_len=m_pre, prefix_len=0,
                    hidden_size=h_dim, intermediate_size=h_dim,
                    n_q_heads=n_q, n_kv_heads=n_kv, head_dim=hd, batch_size=1,
                    split_kv=1, split_k=1, eps=1e-6, inv_sqrt_d=1.0 / math.sqrt(hd),
                    mix_scale=1.0, neg_two_log2_theta_over_d=-2.0 * math.log2(10000.0) / hd,
                )
                lw_bad_sz = cg_ffi.CgLayerWeights(
                    w_o=cg_ffi.CgWeightDesc(struct_size=16, abi_version=1, codec_id=cid_i4, data_ptr=d_o_raw),
                )
                self.assertNotEqual(
                    rt._lib.cg_exec_layer_prefill(rt._ctx, ctypes.byref(lw_bad_sz), ctypes.byref(kv), ctypes.byref(sc), ctypes.byref(step_neg), None),
                    0,
                )
                lw_bad_cid = cg_ffi.CgLayerWeights(
                    w_o=cg_ffi.CgWeightDesc(
                        struct_size=ctypes.sizeof(cg_ffi.CgWeightDesc),
                        abi_version=cg_ffi.CG_CODEC_ABI_VERSION,
                        codec_id=99999,
                        n_rows=h_dim, k_cols=h_dim,
                        data_ptr=d_o_raw, aux_ptr=d_o_aux, scales_ptr=d_o_sc,
                    ),
                )
                self.assertNotEqual(
                    rt._lib.cg_exec_layer_prefill(rt._ctx, ctypes.byref(lw_bad_cid), ctypes.byref(kv), ctypes.byref(sc), ctypes.byref(step_neg), None),
                    0,
                )
                lw_null_ptr = cg_ffi.CgLayerWeights(
                    w_qkv=cg_ffi.CgWeightDesc(
                        struct_size=ctypes.sizeof(cg_ffi.CgWeightDesc),
                        abi_version=cg_ffi.CG_CODEC_ABI_VERSION,
                        codec_id=cid_fq2,
                        basis_id=basis_fwht128,
                        n_rows=qkv_dim, k_cols=h_dim,
                        data_ptr=0,
                    ),
                )
                self.assertNotEqual(
                    rt._lib.cg_exec_layer_prefill(rt._ctx, ctypes.byref(lw_null_ptr), ctypes.byref(kv), ctypes.byref(sc), ctypes.byref(step_neg), None),
                    0,
                )
            finally:
                for p in allocs:
                    rt.free(p)


if __name__ == "__main__":
    unittest.main()
