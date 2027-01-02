"""Round 4 Task D2.2 tests: 3-pass bucketed cache lookup, FP4/split-K/act/L2 wiring, struct parity, and live L2 sublayer exec."""
from __future__ import annotations

import ctypes
import importlib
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

SKILL_DIR = Path(__file__).resolve().parents[3]
SCRIPTS_DIR = SKILL_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from gpu_diag_lib.codegen_bundle import parse_model_traits  # noqa: E402
from gpu_diag_lib.codegen_bundle_build import build_bundle  # noqa: E402
from gpu_diag_lib.codegen_multirung import emit_multirung_bundle  # noqa: E402
from gpu_diag_lib.codegen_pipeline_api import render_cg_pipeline_exec_c  # noqa: E402
from gpu_diag_lib.cuda_caps import probe_live_cuda_device  # noqa: E402


def _load_cg_ffi(bundle_dir: Path):
    py_dir = str(bundle_dir / "bindings" / "python")
    sys.path.insert(0, py_dir)
    try:
        if "cg_ffi" in sys.modules:
            del sys.modules["cg_ffi"]
        return importlib.import_module("cg_ffi")
    finally:
        sys.path.pop(0)


def _ue8m7_to_f32(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", (bits & 0xFFFF) << 16))[0]


def _make_cache_json(rung: str, role: str, tsha: str, entries: dict[str, tuple[str, str]]) -> str:
    return json.dumps(
        {
            "schema_version": "cg_autotune_cache_v1",
            "entries": {
                k: {
                    "rung": rung,
                    "role": role,
                    "table_sha256": tsha,
                    "shape_key": sk,
                    "winner_symbol": sym,
                }
                for k, (sk, sym) in entries.items()
            },
        },
        indent=2,
    )


class PipelineWireD2Tests(unittest.TestCase):
    """Contract tests for D2.2."""

    def _require_gpu(self) -> None:
        dev = probe_live_cuda_device()
        if dev is None or int(dev.get("sm_num") or 0) < 89 or not shutil.which("nvcc"):
            self.skipTest("requires live sm_89+ GPU and nvcc")

    def test_01_bucketed_select_variant_precedence_live(self) -> None:
        self._require_gpu()
        with tempfile.TemporaryDirectory(prefix="gd_d22_bkt_") as td:
            od = Path(td) / "b"
            man = emit_multirung_bundle(
                out_dir=od, rungs="r2b_ada", fusion_level="L1",
                profile="llm_dense", variants="regime", verify=False, emit_py_demo=True,
            )
            br = build_bundle(od, rungs="r2b_ada")
            self.assertTrue(br["passed"], br.get("failures"))
            cg_ffi = _load_cg_ffi(od)

            rt_proj = man["rungs"]["r2b_ada"]["role_tables"]["proj"]
            vars_p = [str(v["symbol"]) for v in rt_proj["variants"]]
            self.assertGreaterEqual(len(vars_p), 4, f"need >=4 proj variants, got {vars_p}")
            tsha = str(rt_proj["table_sha256"])

            v_exact, v_m1, v_m17_64, v_star = vars_p[0], vars_p[1], vars_p[2], vars_p[3]
            with cg_ffi.CgRuntime(br["runtime_so"], od, device_id=0) as rt:
                sm = rt.profile().sm_count

            cache_p = Path(td) / "cache.json"
            cache_p.write_text(
                _make_cache_json(
                    "r2b_ada", "proj", tsha,
                    {
                        f"r2b_ada::proj::M1_N1024_K1024_SM{sm}": (f"M1_N1024_K1024_SM{sm}", v_exact),
                        f"r2b_ada::proj::B_M1_SM{sm}": (f"B_M1_SM{sm}", v_m1),
                        f"r2b_ada::proj::B_M17_64_SM{sm}": (f"B_M17_64_SM{sm}", v_m17_64),
                        "r2b_ada::proj::*": ("*", v_star),
                    },
                ),
                encoding="utf-8",
            )
            with cg_ffi.CgRuntime(br["runtime_so"], od, device_id=0) as rt_cold:
                cold_m16 = rt_cold.select_variant("proj", 16, 1024, 1024)
                cold_m65 = rt_cold.select_variant("proj", 65, 1024, 1024)
            with cg_ffi.CgRuntime(br["runtime_so"], od, device_id=0, cache_path=str(cache_p)) as rt:
                # Pass 0 exact overrides Pass 1 bucket and Pass 2 wildcard
                self.assertEqual(rt.select_variant("proj", 1, 1024, 1024), v_exact)
                # Pass 1 bucket overrides Pass 2 wildcard
                self.assertEqual(rt.select_variant("proj", 1, 2048, 512), v_m1)
                self.assertEqual(rt.select_variant("proj", 17, 512, 512), v_m17_64)
                self.assertEqual(rt.select_variant("proj", 64, 1024, 1024), v_m17_64)
                # R6 safe wildcard isolation: multi-regime `proj` uses cold regime heuristic (NOT `*`) on uncalibrated M.
                self.assertEqual(rt.select_variant("proj", 16, 1024, 1024), cold_m16)
                self.assertEqual(rt.select_variant("proj", 65, 1024, 1024), cold_m65)

            # Regime-uniform role (`attn_decode`) still honors Pass 2 `*` wildcard fallback.
            rt_ad = man["rungs"]["r2b_ada"]["role_tables"]["attn_decode"]
            ad_vars = [str(v["symbol"]) for v in rt_ad["variants"]]
            self.assertGreaterEqual(len(ad_vars), 2)
            ad_star = ad_vars[-1]
            ad_cache = Path(td) / "ad_cache.json"
            ad_cache.write_text(
                _make_cache_json("r2b_ada", "attn_decode", str(rt_ad["table_sha256"]), {"r2b_ada::attn_decode::*": ("*", ad_star)}),
                encoding="utf-8",
            )
            with cg_ffi.CgRuntime(br["runtime_so"], od, device_id=0, cache_path=str(ad_cache)) as rt_ad_c:
                self.assertEqual(rt_ad_c.select_variant("attn_decode", 16, 1024, 1024), ad_star)

            # Verify all remaining bucket boundaries (M2_16, M65_256, M257P)
            cache2 = Path(td) / "cache2.json"
            cache2.write_text(
                _make_cache_json(
                    "r2b_ada", "proj", tsha,
                    {
                        f"r2b_ada::proj::B_M2_16_SM{sm}": (f"B_M2_16_SM{sm}", v_m1),
                        f"r2b_ada::proj::B_M65_256_SM{sm}": (f"B_M65_256_SM{sm}", v_m17_64),
                        f"r2b_ada::proj::B_M257P_SM{sm}": (f"B_M257P_SM{sm}", v_exact),
                        "r2b_ada::proj::*": ("*", v_star),
                    },
                ),
                encoding="utf-8",
            )
            with cg_ffi.CgRuntime(br["runtime_so"], od, device_id=0, cache_path=str(cache2)) as rt:
                self.assertEqual(rt.select_variant("proj", 2, 512, 512), v_m1)
                self.assertEqual(rt.select_variant("proj", 16, 512, 512), v_m1)
                self.assertEqual(rt.select_variant("proj", 65, 512, 512), v_m17_64)
                self.assertEqual(rt.select_variant("proj", 256, 512, 512), v_m17_64)
                self.assertEqual(rt.select_variant("proj", 257, 512, 512), v_exact)

    def test_02_strict_c11_compile_and_zero_unbound_ptrs_all_configs(self) -> None:
        configs = [
            ("r2b_l1", "r2b_ada", "L1", None, ["proj_splitk"]),
            ("r3_swiglu", "r3_hopper", "L1", None, ["act_swiglu", "proj_splitk"]),
            ("r3_silu", "r3_hopper", "L1", "act=silu", ["act_silu"]),
            ("r4_nvfp4", "r4_bw_dc", "L1", "weight_quant=nvfp4", ["norm_quant_fp4", "proj_fp4_tcgen05"]),
            ("r5_nvfp4", "r5_bw_rtx", "L1", "weight_quant=nvfp4", ["norm_quant_fp4", "proj_fp4_omma"]),
            ("r2b_fp32", "r2b_ada", "L1", "resid=fp32", ["norm_qk_rope_q", "proj_splitk"]),
            ("r2b_l2", "r2b_ada", "L2", None, ["l2_gate_up_act", "l2_down_resadd_norm"]),
        ]
        var_prefix = {
            "norm_quant_fp4": "nq4",
            "proj_fp4_omma": "fo",
            "proj_fp4_tcgen05": "ft",
            "proj_splitk": "psk",
            "act_swiglu": "asg",
            "act_silu": "asl",
            "l2_gate_up_act": "gu",
            "l2_down_resadd_norm": "dn",
            "norm_qk_rope_q": "qq",
        }
        with tempfile.TemporaryDirectory(prefix="gd_d22_c11_") as td:
            for label, rung, fl, traits_s, check_roles in configs:
                od = Path(td) / label
                kw: dict = {"out_dir": od, "rungs": rung, "fusion_level": fl, "profile": "llm_dense", "variants": "1", "verify": False}
                if traits_s:
                    kw["model_traits"] = parse_model_traits(traits_s)
                man = emit_multirung_bundle(**kw)
                self.assertTrue(man.get("passed"), f"{label} emit failed")

                common = od / "common"
                for fname in ("cg_runtime_loader.c", "cg_pipeline_api.h", "cg_pipeline_exec.c"):
                    txt = (common / fname).read_text(encoding="utf-8")
                    self.assertNotIn("@@", txt, f"{label}/{fname} has unexpanded @@ token")
                    self.assertNotIn("#include <cuda.h>", txt, f"{label}/{fname} includes cuda.h")
                    self.assertNotIn("#if __CUDA_ARCH__", txt, f"{label}/{fname} has __CUDA_ARCH__")

                for cfile in ("cg_runtime_loader.c", "cg_pipeline_exec.c"):
                    r = subprocess.run(
                        [
                            "cc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", "-fsyntax-only",
                            f"-I{common}", str(common / cfile),
                        ],
                        text=True, capture_output=True, check=False,
                    )
                    self.assertEqual(r.returncode, 0, f"{label}/{cfile} C11 compile failed:\n{r.stderr}")

                exec_c = (common / "cg_pipeline_exec.c").read_text(encoding="utf-8")
                if label == "r2b_fp32":
                    self.assertIn("qq.q_in = sc->d_out_f32 ? sc->d_out_f32 : sc->pong_q;", exec_c)
                if label in ("r4_nvfp4", "r5_nvfp4"):
                    self.assertIn('cg_runtime_has_role(ctx, "proj") != 1 || (sc->d_out_f32 != 0u && out_q == 0u)', exec_c)
                    self.assertIn('cg_runtime_has_role(ctx, "norm_quant") != 1 || (sc->d_out_f32 != 0u && sc->pong_q == 0u)', exec_c)
                if label in ("r3_swiglu", "r3_silu"):
                    self.assertIn("asg.w_or_up = sc->resid_f32 ? sc->resid_f32 : sc->d_out_f32;" if label == "r3_swiglu" else "asl.w_or_up = sc->resid_f32 ? sc->resid_f32 : sc->d_out_f32;", exec_c)
                    self.assertIn("asg.y_q_u32 = sc->down_in_q;" if label == "r3_swiglu" else "asl.y_q_u32 = sc->down_in_q;", exec_c)
                if label == "r2b_l1":
                    self.assertIn("cg_launch_proj_splitk_reduce(", exec_c)

                roles_spec = man.get("roles_spec") or {}
                for role in check_roles:
                    self.assertIn(role, roles_spec, f"{label} missing role {role}")
                    pref = var_prefix[role]
                    for p in roles_spec[role].get("c_abi_params") or []:
                        if int(p.get("ptr_depth") or 0) > 0:
                            pnm = str(p["name"])
                            self.assertRegex(
                                exec_c,
                                rf"\b{re.escape(pref)}\.{re.escape(pnm)}\s*=",
                                f"{label} role {role} left ptr param {pnm} unbound",
                            )

        # Forward-compatibility check: synthetic i8_ue8m7 l2_down_resadd_norm ABI
        syn_c = render_cg_pipeline_exec_c(
            roles_spec={
                "l2_gate_up_act": {
                    "c_abi_params": [
                        {"name": "x_q", "ptr_depth": 1}, {"name": "x_scales", "ptr_depth": 1},
                        {"name": "w_gate_q", "ptr_depth": 1}, {"name": "w_gate_scale", "ptr_depth": 1},
                        {"name": "w_up_q", "ptr_depth": 1}, {"name": "w_up_scale", "ptr_depth": 1},
                        {"name": "out_q", "ptr_depth": 1}, {"name": "out_scales", "ptr_depth": 1},
                        {"name": "m_dim", "ptr_depth": 0, "kind": "i32"},
                        {"name": "n_dim", "ptr_depth": 0, "kind": "i32"},
                        {"name": "k_dim", "ptr_depth": 0, "kind": "i32"},
                        {"name": "act_mode", "ptr_depth": 0, "kind": "i32"},
                    ],
                },
                "l2_down_resadd_norm": {
                    "c_abi_params": [
                        {"name": "x_q", "ptr_depth": 1}, {"name": "x_scales", "ptr_depth": 1},
                        {"name": "w_down_q", "ptr_depth": 1}, {"name": "w_down_scale", "ptr_depth": 1},
                        {"name": "res_q_io", "ptr_depth": 1}, {"name": "res_scales_io", "ptr_depth": 1},
                        {"name": "gamma", "ptr_depth": 1},
                        {"name": "out_q", "ptr_depth": 1}, {"name": "out_scales", "ptr_depth": 1},
                        {"name": "m_dim", "ptr_depth": 0, "kind": "i32"},
                        {"name": "n_dim", "ptr_depth": 0, "kind": "i32"},
                        {"name": "k_dim", "ptr_depth": 0, "kind": "i32"},
                        {"name": "eps", "ptr_depth": 0, "kind": "f32"},
                    ],
                },
            }
        )
        for token in ("dn.x_scales = desc->mid_scales;", "dn.res_q_io = desc->res_q_io;", "dn.res_scales_io = desc->res_scales_io;", "dn.out_scales = desc->out_scales;", "gu.x_scales = desc->x_scales;", "if (desc->mid_scales == 0u || desc->res_q_io == 0u || desc->res_scales_io == 0u"):
            self.assertIn(token, syn_c)

    def test_03_sizeof_and_offset_parity_all_structs(self) -> None:
        with tempfile.TemporaryDirectory(prefix="gd_d22_sz_") as td:
            od = Path(td) / "b"
            emit_multirung_bundle(
                out_dir=od, rungs="r2b_ada", fusion_level="L2",
                profile="llm_dense", variants="1", verify=False, emit_py_demo=True,
            )
            cg_ffi = _load_cg_ffi(od)
            self.assertTrue(hasattr(cg_ffi, "CgL2SublayerDesc"))

            structs = [
                ("CgLayerWeights", cg_ffi.CgLayerWeights),
                ("CgKvView", cg_ffi.CgKvView),
                ("CgLayerScratch", cg_ffi.CgLayerScratch),
                ("CgStepDesc", cg_ffi.CgStepDesc),
                ("CgL2WhileDesc", cg_ffi.CgL2WhileDesc),
                ("CgL2SublayerDesc", cg_ffi.CgL2SublayerDesc),
            ]
            lines = ['#include <stddef.h>', '#include <stdio.h>', '#include "cg_pipeline_api.h"', 'int main(void) {']
            for sname, scls in structs:
                lines.append(f'    printf("{sname} %zu\\n", sizeof({sname}));')
                for fnm, _ in scls._fields_:
                    lines.append(f'    printf("{sname}.{fnm} %zu\\n", offsetof({sname}, {fnm}));')
            lines.append("    return 0;\n}")
            c_p = Path(td) / "sz.c"
            exe_p = Path(td) / "sz"
            c_p.write_text("\n".join(lines), encoding="utf-8")
            subprocess.run(
                ["cc", "-std=c11", "-Wall", "-Wextra", "-Werror", f"-I{od / 'common'}", str(c_p), "-o", str(exe_p)],
                check=True, capture_output=True, text=True,
            )
            got = subprocess.run([str(exe_p)], check=True, capture_output=True, text=True).stdout.strip().splitlines()
            parsed = dict(line.split() for line in got)
            for sname, scls in structs:
                self.assertEqual(ctypes.sizeof(scls), int(parsed[sname]), f"sizeof mismatch for {sname}")
                for fnm, _ in scls._fields_:
                    py_off = getattr(scls, fnm).offset
                    self.assertEqual(py_off, int(parsed[f"{sname}.{fnm}"]), f"offset mismatch for {sname}.{fnm}")

    def test_04_live_l2_sublayer_ffn_exec_and_fail_closed(self) -> None:
        self._require_gpu()
        with tempfile.TemporaryDirectory(prefix="gd_d22_l2_") as td:
            od = Path(td) / "b"
            emit_multirung_bundle(
                out_dir=od, rungs="r2b_ada", fusion_level="L2",
                model_traits=parse_model_traits("resid=fp32"),
                profile="llm_dense", variants="1", verify=False, emit_py_demo=True,
            )
            br = build_bundle(od, rungs="r2b_ada")
            self.assertTrue(br["passed"], br.get("failures"))
            cg_ffi = _load_cg_ffi(od)

            m_dim, hidden_dim, inter_dim = 4, 128, 128
            k_words = hidden_dim // 4
            n_grps = max(1, inter_dim // 128)
            x_i8 = [[((r * 7 + c * 5 + 3) % 19) - 9 for c in range(hidden_dim)] for r in range(m_dim)]
            w_gate = [[((k * 3 + n * 11 + 1) % 17) - 8 for n in range(inter_dim)] for k in range(hidden_dim)]
            w_up = [[((k * 5 + n * 7 + 2) % 17) - 8 for n in range(inter_dim)] for k in range(hidden_dim)]
            w_down = [[((k * 9 + n * 3 + 4) % 17) - 8 for n in range(hidden_dim)] for k in range(inter_dim)]
            x_sc = [0.0625 * (r + 1) for r in range(m_dim)]
            wg_sc = [0.03125 * (1 + (n % 5)) for n in range(inter_dim)]
            wu_sc = [0.03125 * (1 + (n % 7)) for n in range(inter_dim)]
            wd_sc = [0.03125 * (1 + (n % 3)) for n in range(hidden_dim)]
            mid_sc_f32 = [0.0625 * (1 + (r % 3)) for r in range(m_dim)]
            res_init = [[0.1 * ((r * 13 + n * 3) % 11) - 0.5 for n in range(hidden_dim)] for r in range(m_dim)]
            gamma = [0.5 + 0.004 * (n % 32) for n in range(hidden_dim)]

            def _pack_i8_rowmajor(mat: list[list[int]]) -> bytes:
                return struct.pack(f"<{len(mat) * len(mat[0])}b", *(v for row in mat for v in row))

            # w_gate/w_up/w_down are stored [k_words, n_dim] of uint32_t (4 int8 along k per word)
            def _pack_w_dp4a(mat_kn: list[list[int]]) -> bytes:
                k_d = len(mat_kn)
                n_d = len(mat_kn[0])
                words = []
                for kw in range(k_d // 4):
                    for n in range(n_d):
                        b0 = mat_kn[kw * 4 + 0][n] & 0xFF
                        b1 = mat_kn[kw * 4 + 1][n] & 0xFF
                        b2 = mat_kn[kw * 4 + 2][n] & 0xFF
                        b3 = mat_kn[kw * 4 + 3][n] & 0xFF
                        words.append(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24))
                return struct.pack(f"<{len(words)}I", *words)

            x_bytes = _pack_i8_rowmajor(x_i8)
            wg_bytes = _pack_w_dp4a(w_gate)
            wu_bytes = _pack_w_dp4a(w_up)
            wd_bytes = _pack_w_dp4a(w_down)
            res_bytes = struct.pack(f"<{m_dim * hidden_dim}f", *(v for row in res_init for v in row))

            with cg_ffi.CgRuntime(br["runtime_so"], od, device_id=0) as rt:
                stream = rt.stream_create()
                allocs: list[int] = []
                try:
                    def _a(nb: int) -> int:
                        p = rt.alloc(max(256, nb))
                        allocs.append(p)
                        return p

                    d_xq = _a(len(x_bytes))
                    d_xs = _a(m_dim * 4)
                    d_wg = _a(len(wg_bytes))
                    d_wgs = _a(inter_dim * 4)
                    d_wu = _a(len(wu_bytes))
                    d_wus = _a(inter_dim * 4)
                    d_mid_q = _a(m_dim * inter_dim)
                    d_mid_sc = _a(m_dim * n_grps * 2)
                    d_mid_sf = _a(m_dim * 4)
                    d_wd = _a(len(wd_bytes))
                    d_wds = _a(hidden_dim * 4)
                    d_res = _a(len(res_bytes))
                    d_gam = _a(hidden_dim * 4)
                    d_oq = _a(m_dim * hidden_dim)
                    d_os = _a(m_dim * 4)

                    rt.h2d(d_xq, x_bytes)
                    rt.h2d(d_xs, struct.pack(f"<{m_dim}f", *x_sc))
                    rt.h2d(d_wg, wg_bytes)
                    rt.h2d(d_wgs, struct.pack(f"<{inter_dim}f", *wg_sc))
                    rt.h2d(d_wu, wu_bytes)
                    rt.h2d(d_wus, struct.pack(f"<{inter_dim}f", *wu_sc))
                    rt.memset_zero(d_mid_q, m_dim * inter_dim)
                    rt.memset_zero(d_mid_sc, m_dim * n_grps * 2)
                    rt.h2d(d_mid_sf, struct.pack(f"<{m_dim}f", *mid_sc_f32))
                    rt.h2d(d_wd, wd_bytes)
                    rt.h2d(d_wds, struct.pack(f"<{hidden_dim}f", *wd_sc))
                    rt.h2d(d_res, res_bytes)
                    rt.h2d(d_gam, struct.pack(f"<{hidden_dim}f", *gamma))
                    rt.memset_zero(d_oq, m_dim * hidden_dim)
                    rt.memset_zero(d_os, m_dim * 4)

                    desc = cg_ffi.CgL2SublayerDesc(
                        x_q=d_xq, x_scale=d_xs,
                        w_gate_q=d_wg, w_gate_scale=d_wgs,
                        w_up_q=d_wu, w_up_scale=d_wus,
                        mid_q=d_mid_q, mid_scales=d_mid_sc, mid_scale_f32=d_mid_sf,
                        w_down_q=d_wd, w_down_scale=d_wds,
                        res_io=d_res, gamma=d_gam,
                        out_q=d_oq, out_scale=d_os,
                        m_dim=m_dim, hidden_dim=hidden_dim, inter_dim=inter_dim,
                        act_mode=0, eps=1e-5,
                    )

                    # Fail-closed checks
                    self.assertEqual(rt._lib.cg_exec_l2_sublayer_ffn(None, ctypes.byref(desc), stream), -1)
                    self.assertEqual(rt._lib.cg_exec_l2_sublayer_ffn(rt._ctx, None, stream), -1)
                    for bad_field in ("m_dim", "hidden_dim", "inter_dim", "x_q", "mid_q", "out_q", "gamma"):
                        bad = cg_ffi.CgL2SublayerDesc()
                        ctypes.memmove(ctypes.byref(bad), ctypes.byref(desc), ctypes.sizeof(desc))
                        setattr(bad, bad_field, 0)
                        self.assertEqual(
                            rt._lib.cg_exec_l2_sublayer_ffn(rt._ctx, ctypes.byref(bad), stream),
                            -1, f"expected -1 for {bad_field}=0",
                        )

                    # Live execution
                    rt.exec_l2_sublayer_ffn(desc, stream)
                    rt.sync(stream)

                    mid_q_raw = rt.d2h(d_mid_q, m_dim * inter_dim)
                    mid_sc_raw = struct.unpack(f"<{m_dim * n_grps}H", rt.d2h(d_mid_sc, m_dim * n_grps * 2))
                    out_q_raw = rt.d2h(d_oq, m_dim * hidden_dim)
                    out_sc_got = struct.unpack(f"<{m_dim}f", rt.d2h(d_os, m_dim * 4))
                    res_got = struct.unpack(f"<{m_dim * hidden_dim}f", rt.d2h(d_res, m_dim * hidden_dim * 4))

                    self.assertNotEqual(mid_q_raw, bytes(m_dim * inter_dim))
                    self.assertTrue(any(_ue8m7_to_f32(s) > 0.0 for s in mid_sc_raw))
                    self.assertNotEqual(out_q_raw, bytes(m_dim * hidden_dim))
                    self.assertTrue(all(math.isfinite(s) and s > 0.0 for s in out_sc_got))
                    self.assertTrue(all(math.isfinite(v) for v in res_got))

                    # Verify res_got matches exact FP64 reference computed from GPU mid_q + w_down + res_init
                    mid_i8 = struct.unpack(f"<{m_dim * inter_dim}b", mid_q_raw)
                    for r in range(m_dim):
                        for col in range(hidden_dim):
                            acc = sum(mid_i8[r * inter_dim + k] * w_down[k][col] for k in range(inter_dim))
                            exp = res_init[r][col] + float(acc) * mid_sc_f32[r] * wd_sc[col]
                            got_v = res_got[r * hidden_dim + col]
                            self.assertLessEqual(abs(got_v - exp), 1e-4 * max(1.0, abs(exp)), f"mismatch at ({r},{col}): {got_v} vs {exp}")
                    self.assertEqual(k_words, hidden_dim // 4)
                finally:
                    rt.stream_destroy(stream)
                    for p in allocs:
                        rt.free(p)

            # Default resid=i8_ue8m7 L2 bundle: zero-FP32 l2_gate_up_act -> l2_down_resadd_norm_i8
            od_i8 = Path(td) / "b_i8"
            emit_multirung_bundle(
                out_dir=od_i8, rungs="r2b_ada", fusion_level="L2",
                profile="llm_dense", variants="1", verify=False, emit_py_demo=True,
            )
            br_i8 = build_bundle(od_i8, rungs="r2b_ada")
            self.assertTrue(br_i8["passed"], br_i8.get("failures"))
            cg_ffi_i8 = _load_cg_ffi(od_i8)
            n_h_grps = max(1, hidden_dim // 128)
            res_q_init = [[((r * 13 + n * 3) % 41) - 20 for n in range(hidden_dim)] for r in range(m_dim)]
            res_sc_u16 = [0x3D80 + (r * 0x0040) for r in range(m_dim * n_h_grps)]
            with cg_ffi_i8.CgRuntime(br_i8["runtime_so"], od_i8, device_id=0) as rt:
                stream = rt.stream_create()
                allocs_i8: list[int] = []
                try:
                    def _ai(nb: int) -> int:
                        p = rt.alloc(max(256, nb))
                        allocs_i8.append(p)
                        return p

                    d_xq = _ai(len(x_bytes))
                    d_xs = _ai(m_dim * 4)
                    d_wg = _ai(len(wg_bytes))
                    d_wgs = _ai(inter_dim * 4)
                    d_wu = _ai(len(wu_bytes))
                    d_wus = _ai(inter_dim * 4)
                    d_mid_q = _ai(m_dim * inter_dim)
                    d_mid_sc = _ai(m_dim * n_grps * 2)
                    d_wd = _ai(len(wd_bytes))
                    d_wds = _ai(hidden_dim * 4)
                    d_rq = _ai(m_dim * hidden_dim)
                    d_rs = _ai(m_dim * n_h_grps * 2)
                    d_gam = _ai(hidden_dim * 4)
                    d_oq = _ai(m_dim * hidden_dim)
                    d_os = _ai(m_dim * 4)

                    rt.h2d(d_xq, x_bytes)
                    rt.h2d(d_xs, struct.pack(f"<{m_dim}f", *x_sc))
                    rt.h2d(d_wg, wg_bytes)
                    rt.h2d(d_wgs, struct.pack(f"<{inter_dim}f", *wg_sc))
                    rt.h2d(d_wu, wu_bytes)
                    rt.h2d(d_wus, struct.pack(f"<{inter_dim}f", *wu_sc))
                    rt.memset_zero(d_mid_q, m_dim * inter_dim)
                    rt.memset_zero(d_mid_sc, m_dim * n_grps * 2)
                    rt.h2d(d_wd, wd_bytes)
                    rt.h2d(d_wds, struct.pack(f"<{hidden_dim}f", *wd_sc))
                    rt.h2d(d_rq, _pack_i8_rowmajor(res_q_init))
                    rt.h2d(d_rs, struct.pack(f"<{m_dim * n_h_grps}H", *res_sc_u16))
                    rt.h2d(d_gam, struct.pack(f"<{hidden_dim}f", *gamma))
                    rt.memset_zero(d_oq, m_dim * hidden_dim)
                    rt.memset_zero(d_os, m_dim * 4)

                    desc_i8 = cg_ffi_i8.CgL2SublayerDesc(
                        x_q=d_xq, x_scale=d_xs,
                        w_gate_q=d_wg, w_gate_scale=d_wgs,
                        w_up_q=d_wu, w_up_scale=d_wus,
                        mid_q=d_mid_q, mid_scales=d_mid_sc,
                        w_down_q=d_wd, w_down_scale=d_wds,
                        res_q_io=d_rq, res_scales_io=d_rs, gamma=d_gam,
                        out_q=d_oq, out_scale=d_os,
                        m_dim=m_dim, hidden_dim=hidden_dim, inter_dim=inter_dim,
                        act_mode=0, eps=1e-5,
                    )
                    # Fail-closed when res_q_io or res_scales_io missing under CG_PIPE_L2_DOWN_I8
                    bad_i8 = cg_ffi_i8.CgL2SublayerDesc()
                    ctypes.memmove(ctypes.byref(bad_i8), ctypes.byref(desc_i8), ctypes.sizeof(desc_i8))
                    bad_i8.res_q_io = 0
                    bad_i8.res_io = d_rq
                    self.assertEqual(rt._lib.cg_exec_l2_sublayer_ffn(rt._ctx, ctypes.byref(bad_i8), stream), -1)

                    rt.exec_l2_sublayer_ffn(desc_i8, stream)
                    rt.sync(stream)
                    mid_i8 = struct.unpack(f"<{m_dim * inter_dim}b", rt.d2h(d_mid_q, m_dim * inter_dim))
                    mid_sc_u16 = struct.unpack(f"<{m_dim * n_grps}H", rt.d2h(d_mid_sc, m_dim * n_grps * 2))
                    rq_got = struct.unpack(f"<{m_dim * hidden_dim}b", rt.d2h(d_rq, m_dim * hidden_dim))
                    rs_got = struct.unpack(f"<{m_dim * n_h_grps}H", rt.d2h(d_rs, m_dim * n_h_grps * 2))
                    oq_got = struct.unpack(f"<{m_dim * hidden_dim}b", rt.d2h(d_oq, m_dim * hidden_dim))
                    os_got = struct.unpack(f"<{m_dim}f", rt.d2h(d_os, m_dim * 4))
                    self.assertTrue(all(math.isfinite(s) and s > 0.0 for s in os_got))
                    dot_r = nr_r = nr_g = 0.0
                    for r in range(m_dim):
                        sc_mid = _ue8m7_to_f32(mid_sc_u16[r * n_grps])
                        sc_res0 = _ue8m7_to_f32(res_sc_u16[r * n_h_grps])
                        sc_res1 = _ue8m7_to_f32(rs_got[r * n_h_grps])
                        for col in range(hidden_dim):
                            acc = sum(mid_i8[r * inter_dim + k] * w_down[k][col] for k in range(inter_dim))
                            exp = float(res_q_init[r][col]) * sc_res0 + float(acc) * sc_mid * wd_sc[col]
                            got = float(rq_got[r * hidden_dim + col]) * sc_res1
                            dot_r += exp * got
                            nr_r += exp * exp
                            nr_g += got * got
                    cos_r = dot_r / math.sqrt(nr_r * nr_g)
                    self.assertGreaterEqual(cos_r, 0.999, f"i8_ue8m7 L2 res_q_io cos={cos_r}")
                    self.assertTrue(any(v != 0 for v in oq_got))
                finally:
                    rt.stream_destroy(stream)
                    for p in allocs_i8:
                        rt.free(p)

    def test_05_live_proj_splitk_stage1_plus_stage2_reduce_matches_proj(self) -> None:
        # Contract: cg_exec_layer_decode with step.split_k=2 and sc.splitk_part!=0 runs
        # proj_splitk Stage 1 + Stage 2 <sym>_reduce end-to-end on RTX 4060 Ti, populating
        # sc.pong_q/sc.pong_scales (and matching split_k=1 proj output).
        self._require_gpu()
        with tempfile.TemporaryDirectory(prefix="gd_d22_sk_") as td:
            od = Path(td) / "b"
            emit_multirung_bundle(
                out_dir=od, rungs="r2b_ada", fusion_level="L1",
                profile="llm_dense", variants="1", verify=False, emit_py_demo=True,
            )
            br = build_bundle(od, rungs="r2b_ada")
            self.assertTrue(br["passed"], br.get("failures"))
            cg_ffi = _load_cg_ffi(od)

            n_tok, hidden, n_qh, n_kvh, head_dim = 2, 256, 2, 2, 128
            qkv_dim = (n_qh + 2 * n_kvh) * head_dim  # 768
            n_grps_qkv = (qkv_dim + 127) // 128
            n_grps_h = (hidden + 127) // 128
            k_grp = max(1, hidden // 128)
            n_splits = 2

            x_q = bytes((((r * 17 + c * 7 + 5) % 61) - 30) & 0xFF for r in range(n_tok) for c in range(hidden))
            x_sc = struct.pack(f"<{n_tok * n_grps_h}H", *([0x3F80] * (n_tok * n_grps_h)))
            gamma = struct.pack(f"<{hidden}f", *[0.6 + 0.002 * (i % 64) for i in range(hidden)])
            # Deterministic non-uniform INT4-packed weights + FP16 scales
            w_raw_bytes = bytes((i * 37 + 13) & 0xFF for i in range(qkv_dim * (hidden // 2)))
            w_aux_bytes = struct.pack(f"<{qkv_dim * k_grp}H", *([0x3C00] * (qkv_dim * k_grp)))
            w_sc_bytes = struct.pack(f"<{qkv_dim}H", *([0x3400] * qkv_dim))
            lut_bytes = struct.pack("<16I", *range(16))

            with cg_ffi.CgRuntime(br["runtime_so"], od, device_id=0) as rt:
                self.assertTrue(rt.has_role("proj_splitk"))
                stream = rt.stream_create()
                allocs: list[int] = []
                try:
                    def _a(nb: int) -> int:
                        p = rt.alloc(max(256, nb))
                        allocs.append(p)
                        return p

                    d_ping_q = _a(n_tok * hidden)
                    d_ping_sc = _a(n_tok * n_grps_h * 2)
                    d_pong_q_ref = _a(n_tok * qkv_dim)
                    d_pong_sc_ref = _a(n_tok * n_grps_qkv * 2)
                    d_pong_q_sk = _a(n_tok * qkv_dim)
                    d_pong_sc_sk = _a(n_tok * n_grps_qkv * 2)
                    d_act_q = _a(n_tok * hidden)
                    d_act_sc = _a(n_tok * 4)
                    d_act_sum = _a(n_tok * 4)
                    d_gam = _a(len(gamma))
                    d_w_raw = _a(len(w_raw_bytes))
                    d_w_lut = _a(len(lut_bytes))
                    d_w_aux = _a(len(w_aux_bytes))
                    d_w_sc = _a(len(w_sc_bytes))
                    d_q_q_ref = _a(n_tok * n_qh * head_dim)
                    d_q_sc_ref = _a(n_tok * n_qh * 2)
                    d_q_q_sk = _a(n_tok * n_qh * head_dim)
                    d_q_sc_sk = _a(n_tok * n_qh * 2)
                    d_part_o = _a(n_splits * n_tok * n_qh * head_dim * 4)
                    d_part_m = _a(n_splits * n_tok * n_qh * 4)
                    d_part_l = _a(n_splits * n_tok * n_qh * 4)
                    d_splitk_part = _a(n_splits * n_tok * qkv_dim * 4)
                    d_kv_pg = _a(n_kvh * 4 * 4096)
                    d_bt = _a(n_kvh * 4 * 4)
                    d_pos = _a(16)
                    d_sm = _a(n_tok * 4)

                    for p in (d_part_o, d_part_m, d_part_l, d_splitk_part, d_kv_pg, d_bt, d_pos, d_sm, d_act_sum, d_q_q_ref, d_q_sc_ref, d_q_q_sk, d_q_sc_sk):
                        rt.memset_zero(p, 256)
                    rt.h2d(d_ping_q, x_q)
                    rt.h2d(d_ping_sc, x_sc)
                    rt.h2d(d_gam, gamma)
                    rt.h2d(d_w_raw, w_raw_bytes)
                    rt.h2d(d_w_lut, lut_bytes)
                    rt.h2d(d_w_aux, w_aux_bytes)
                    rt.h2d(d_w_sc, w_sc_bytes)
                    rt.h2d(d_pos, struct.pack("<i", 1))
                    rt.h2d(d_sm, struct.pack(f"<{n_tok}i", 0, 1))

                    w = cg_ffi.CgLayerWeights(
                        norm_attn_gamma=d_gam, qk_gamma_k=d_gam,
                        w_qkv=cg_ffi.CgWeightDesc(data_ptr=d_w_raw, lut_ptr=d_w_lut, aux_ptr=d_w_aux, scales_ptr=d_w_sc),
                    )
                    kv = cg_ffi.CgKvView(
                        kv_pages=d_kv_pg, block_tables=d_bt, slot_mapping=d_sm, pos=d_pos,
                        max_pages=4, page_tokens=32, rotary_dim=64,
                    )

                    # Reference run: split_k=1 -> proj -> norm_qk_rope_q -> attn_decode
                    rt.memset_zero(d_pong_q_ref, n_tok * qkv_dim)
                    rt.memset_zero(d_pong_sc_ref, n_tok * n_grps_qkv * 2)
                    sc_ref = cg_ffi.CgLayerScratch(
                        ping_q=d_ping_q, ping_scales=d_ping_sc,
                        pong_q=d_pong_q_ref, pong_scales=d_pong_sc_ref,
                        act_q=d_act_q, act_scale_f32=d_act_sc, act_sum_i32=d_act_sum,
                        q_q=d_q_q_ref, q_scales_ue8m7=d_q_sc_ref,
                        part_o=d_part_o, part_m=d_part_m, part_l=d_part_l,
                        splitk_part=0,
                    )
                    step_ref = cg_ffi.CgStepDesc(
                        n_tokens=n_tok, seq_len=32, hidden_size=hidden, intermediate_size=hidden,
                        n_q_heads=n_qh, n_kv_heads=n_kvh, head_dim=head_dim,
                        batch_size=1, split_kv=1, split_k=1,
                        eps=1e-5, inv_sqrt_d=1.0 / math.sqrt(head_dim), mix_scale=1.0,
                        neg_two_log2_theta_over_d=-2.0 * math.log2(10000.0) / head_dim,
                    )
                    rt.exec_decode(w, kv, sc_ref, step_ref)
                    rt.sync()
                    ref_q = rt.d2h(d_q_q_ref, n_tok * n_qh * head_dim)
                    ref_sc = rt.d2h(d_q_sc_ref, n_tok * n_qh * 2)
                    self.assertNotEqual(ref_q, bytes(len(ref_q)))

                    # Split-K run: split_k=2 + splitk_part!=0 -> proj_splitk Stage 1 + Stage 2 _reduce
                    rt.memset_zero(d_pong_q_sk, n_tok * qkv_dim)
                    rt.memset_zero(d_pong_sc_sk, n_tok * n_grps_qkv * 2)
                    rt.memset_zero(d_splitk_part, n_splits * n_tok * qkv_dim * 4)
                    sc_sk = cg_ffi.CgLayerScratch(
                        ping_q=d_ping_q, ping_scales=d_ping_sc,
                        pong_q=d_pong_q_sk, pong_scales=d_pong_sc_sk,
                        act_q=d_act_q, act_scale_f32=d_act_sc, act_sum_i32=d_act_sum,
                        q_q=d_q_q_sk, q_scales_ue8m7=d_q_sc_sk,
                        part_o=d_part_o, part_m=d_part_m, part_l=d_part_l,
                        splitk_part=d_splitk_part,
                    )
                    step_sk = cg_ffi.CgStepDesc(
                        n_tokens=n_tok, seq_len=32, hidden_size=hidden, intermediate_size=hidden,
                        n_q_heads=n_qh, n_kv_heads=n_kvh, head_dim=head_dim,
                        batch_size=1, split_kv=1, split_k=n_splits,
                        eps=1e-5, inv_sqrt_d=1.0 / math.sqrt(head_dim), mix_scale=1.0,
                        neg_two_log2_theta_over_d=-2.0 * math.log2(10000.0) / head_dim,
                    )
                    rt.exec_decode(w, kv, sc_sk, step_sk)
                    rt.sync()
                    sk_part = rt.d2h(d_splitk_part, n_splits * n_tok * qkv_dim * 4)
                    sk_q = rt.d2h(d_q_q_sk, n_tok * n_qh * head_dim)
                    sk_sc = rt.d2h(d_q_sc_sk, n_tok * n_qh * 2)
                    self.assertNotEqual(sk_part, bytes(len(sk_part)), "Stage 1 splitk_part stayed all zeros")
                    self.assertNotEqual(sk_q, bytes(len(sk_q)), "Stage 2 _reduce left q_q all zeros")
                    self.assertNotEqual(sk_sc, bytes(len(sk_sc)), "Stage 2 _reduce left q_scales all zeros")

                    # Verify dequantized split-K Q output (after norm_qk_rope_q) matches proj reference
                    n_q_elems = n_tok * n_qh * head_dim
                    ref_i8 = struct.unpack(f"<{n_q_elems}b", ref_q)
                    sk_i8 = struct.unpack(f"<{n_q_elems}b", sk_q)
                    ref_s = [_ue8m7_to_f32(u) for u in struct.unpack(f"<{n_tok * n_qh}H", ref_sc)]
                    sk_s = [_ue8m7_to_f32(u) for u in struct.unpack(f"<{n_tok * n_qh}H", sk_sc)]
                    self.assertTrue(all(math.isfinite(s) for s in sk_s))
                    max_abs = 0.0
                    for r in range(n_tok * n_qh):
                        for c in range(head_dim):
                            a = ref_i8[r * head_dim + c] * ref_s[r]
                            b = sk_i8[r * head_dim + c] * sk_s[r]
                            max_abs = max(max_abs, abs(a - b))
                    scale_max = max(max(abs(s) for s in ref_s), 1e-6)
                    self.assertLessEqual(max_abs, 2.5 * scale_max + 1e-4, f"splitk vs proj max_abs={max_abs} scale_max={scale_max}")
                finally:
                    rt.stream_destroy(stream)
                    for p in allocs:
                        rt.free(p)


if __name__ == "__main__":
    unittest.main()
