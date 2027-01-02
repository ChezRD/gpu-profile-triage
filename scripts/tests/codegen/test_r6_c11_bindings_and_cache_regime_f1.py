"""Round 6 Task F1.2 tests: unbound C11 bindings, CgStepDesc parity, wildcard cache isolation, and live GPU verify/decode."""
from __future__ import annotations

import ctypes
import importlib
import json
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


def _load_cg_ffi(bundle_dir: Path):
    py_dir = str(bundle_dir / "bindings" / "python")
    sys.path.insert(0, py_dir)
    try:
        if "cg_ffi" in sys.modules:
            del sys.modules["cg_ffi"]
        return importlib.import_module("cg_ffi")
    finally:
        sys.path.pop(0)


def _compile_c11_strict(common_dir: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            "cc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", "-fsyntax-only",
            f"-I{common_dir}", str(common_dir / "cg_pipeline_exec.c"),
        ],
        text=True, capture_output=True, check=False,
    )


def _verify_struct_parity(tc: unittest.TestCase, common_dir: Path, td: Path, struct_name: str, py_cls) -> None:
    lines = [
        "#include <stddef.h>",
        "#include <stdio.h>",
        '#include "cg_pipeline_api.h"',
        "int main(void) {",
        f'    printf("SIZE %zu\\n", sizeof({struct_name}));',
    ]
    for fnm, _ in py_cls._fields_:
        lines.append(f'    printf("{fnm} %zu\\n", offsetof({struct_name}, {fnm}));')
    lines.append("    return 0;\n}")
    cp = td / f"sz_{struct_name}.c"
    exe = td / f"sz_{struct_name}"
    cp.write_text("\n".join(lines), encoding="utf-8")
    subprocess.run(
        ["cc", "-std=c11", "-Wall", "-Wextra", "-Werror", f"-I{common_dir}", str(cp), "-o", str(exe)],
        check=True, capture_output=True, text=True,
    )
    out = subprocess.run([str(exe)], check=True, capture_output=True, text=True).stdout
    parsed = dict(line.split() for line in out.strip().splitlines())
    c_size = int(parsed["SIZE"])
    tc.assertEqual(c_size % 8, 0, f"{struct_name} size {c_size} not 8-byte aligned")
    tc.assertEqual(ctypes.sizeof(py_cls), c_size, f"{struct_name} sizeof mismatch")
    for fnm, _ in py_cls._fields_:
        tc.assertEqual(getattr(py_cls, fnm).offset, int(parsed[fnm]), f"{struct_name}.{fnm} offset mismatch")


def _assigned_fields_for_role(exec_c: str, role: str) -> set[str]:
    """Extract all struct field names assigned before `cg_launch_<role>(...)`."""
    pat = re.compile(
        rf"CgArgs_{re.escape(role)}\s+([A-Za-z_][A-Za-z0-9_]*)\s*;\s*"
        r"memset\(&\1,\s*0,\s*sizeof\(\1\)\);\s*"
        rf"(.*?cg_launch_{re.escape(role)}\s*\()",
        re.DOTALL,
    )
    m = pat.search(exec_c)
    if not m:
        raise AssertionError(f"missing CgArgs_{role} launch block in cg_pipeline_exec.c")
    var_nm, body = m.group(1), m.group(2)
    return set(re.findall(rf"\b{re.escape(var_nm)}\.([A-Za-z_][A-Za-z0-9_]*)\s*=", body))


def _f32_to_ue8m7_u16(val: float) -> int:
    if val <= 0.0:
        return 0
    bits = struct.unpack("<I", struct.pack("<f", float(val)))[0]
    exp = (bits >> 23) & 0xFF
    mant = bits & 0x7FFFFF
    if exp == 0:
        return 0
    if exp == 0xFF:
        return 0x7FFF
    return ((exp & 0xFF) << 7) | ((mant >> 16) & 0x7F)


def _ue8m7_u16_to_f32(u: int) -> float:
    if u == 0:
        return 0.0
    exp = (u >> 7) & 0xFF
    mant = u & 0x7F
    if exp == 0:
        return 0.0
    bits = (exp << 23) | (mant << 16)
    return struct.unpack("<f", struct.pack("<I", bits))[0]


def _fill_pattern(rt, d_ptr: int, n_bytes: int, data: bytes) -> None:
    if not data:
        return
    buf = (data * ((n_bytes + len(data) - 1) // len(data)))[:n_bytes]
    rt.h2d(d_ptr, buf)


def _read_bytes(rt, d_ptr: int, n_bytes: int) -> bytes:
    return rt.d2h(d_ptr, n_bytes)


class C11BindingsAndCacheRegimeF1Tests(unittest.TestCase):
    """Contract tests for Round 6 Task F1.2."""

    def _require_gpu(self) -> dict:
        dev = probe_live_cuda_device()
        if dev is None or int(dev.get("sm_num") or 0) < 89 or not shutil.which("nvcc"):
            self.skipTest("requires live sm_89+ GPU and nvcc")
        return dev

    def test_01_static_unbound_param_audit_and_strict_c11_compile(self) -> None:
        # contract: r6_connectivity_remediation_plan.md#L78-L96
        cases = [
            ("llm_mla", {"profile": "llm_mla"}, ("attn_verify", "proj_s4"), 1),
            ("swa", {"profile": "llm_dense", "model_traits": "attn=swa"}, ("attn_verify", "proj_s4"), 1),
            ("fwht128", {"profile": "llm_dense", "model_traits": "rot=fwht128"}, ("proj_s4", "norm_rot_quant"), 0),
            ("kron", {"profile": "llm_dense", "model_traits": "rot=kronecker_fwht"}, ("norm_rot_quant", "proj_s4"), 0),
            ("ptq1_0", {"profile": "llm_dense", "model_traits": "weight_quant=ptq1_0"}, ("proj_s4",), 0),
            ("q1_0_g128", {"profile": "llm_dense", "model_traits": "weight_quant=q1_0_g128"}, ("proj_s4",), 0),
            ("exl3_bytesum_4b", {"profile": "llm_dense", "model_traits": "weight_quant=exl3_bytesum_4b"}, ("proj_s4",), 0),
            ("fq4", {"profile": "llm_dense", "model_traits": "weight_quant=fq4"}, ("proj_s4",), 0),
            ("dict2d", {"profile": "llm_dense", "model_traits": "weight_quant=dict2d"}, ("proj_s4",), 0),
        ]
        with tempfile.TemporaryDirectory(prefix="cg_r6_f12_bind_") as td:
            for name, kw, roles, exp_av_f32 in cases:
                od = Path(td) / name
                man = emit_multirung_bundle(
                    out_dir=od, rungs="r2b_ada", variants="regime", verify=False, emit_py_demo=True, **kw
                )
                self.assertTrue(man.get("passed"), f"{name}: emit failed")
                common = od / "common"
                cc_r = _compile_c11_strict(common)
                self.assertEqual(cc_r.returncode, 0, f"{name}: -std=c11 -Werror failed:\n{cc_r.stderr}")
                exec_c = (common / "cg_pipeline_exec.c").read_text(encoding="utf-8")
                self.assertIn(
                    f"#define CG_PIPE_ATTN_VERIFY_NEEDS_F32 {exp_av_f32}",
                    exec_c,
                    f"{name}: missing/wrong CG_PIPE_ATTN_VERIFY_NEEDS_F32",
                )
                rs = man["roles_spec"]
                for role in roles:
                    expected = {str(p["name"]) for p in (rs[role].get("c_abi_params") or [])}
                    assigned = _assigned_fields_for_role(exec_c, role)
                    missing = sorted(expected - assigned)
                    self.assertEqual(missing, [], f"{name}/{role}: unbound C11 params: {missing}")

                if name == "kron":
                    self.assertIn("na.q_mat = gamma_ptr;", exec_c)
                    self.assertIn("na.kron_m = (step->kron_m > 0 ? step->kron_m : 3);", exec_c)
                if name in ("fwht128", "ptq1_0", "q1_0_g128", "exl3_bytesum_4b", "fq4", "dict2d"):
                    self.assertIn("fa.d_out_q = out_q;", exec_c)
                    self.assertIn("fa.res_q_in = 0u;", exec_c)
                    self.assertIn("fa.res_scales_in = 0u;", exec_c)
                    self.assertIn("if (out_q == 0u || out_sc == 0u) return -1;", exec_c)
                if name in ("llm_mla", "swa"):
                    self.assertIn("va.d_out = sc->d_out_f32;", exec_c)
                    self.assertIn("if (sc->d_out_f32 == 0u) return -1;", exec_c)

    def test_02_cg_step_desc_c11_sizeof_and_offset_parity(self) -> None:
        # contract: r6_connectivity_remediation_plan.md#L84,L96
        with tempfile.TemporaryDirectory(prefix="cg_r6_f12_sz_") as td:
            od = Path(td) / "dense"
            emit_multirung_bundle(
                out_dir=od, rungs="r2b_ada", profile="llm_dense", variants="1", verify=False, emit_py_demo=True
            )
            cg_ffi = _load_cg_ffi(od)
            field_names = [fnm for fnm, _ in cg_ffi.CgStepDesc._fields_]
            self.assertIn("kron_m", field_names)
            self.assertIn("chain_ue8m7_bridge", field_names)
            self.assertEqual(field_names[-2:], ["kron_m", "chain_ue8m7_bridge"])
            _verify_struct_parity(self, od / "common", Path(td), "CgStepDesc", cg_ffi.CgStepDesc)

    def test_03_wildcard_cache_does_not_poison_multiregime_select(self) -> None:
        # contract: r6_connectivity_remediation_plan.md#L88,L95
        dev = self._require_gpu()
        sm_count = int(dev["sm_count"])
        with tempfile.TemporaryDirectory(prefix="cg_r6_f12_cache_") as td:
            td_p = Path(td)
            od = td_p / "dense"
            man = emit_multirung_bundle(
                out_dir=od, rungs="r2b_ada", profile="llm_dense", variants="regime", verify=False, emit_py_demo=True
            )
            self.assertTrue(man.get("passed"))
            rt_proj = man["rungs"]["r2b_ada"]["role_tables"]["proj"]
            vars_p = rt_proj["variants"]
            self.assertGreaterEqual(len(vars_p), 2)
            tsha = str(rt_proj["table_sha256"])

            br = build_bundle(od, rungs="r2b_ada")
            self.assertTrue(br["passed"], br.get("failures"))
            rt_so = Path(br["runtime_so"])
            cg_ffi = _load_cg_ffi(od)

            def _select(rt_obj, role: str, m: int, n: int, k: int) -> str:
                out_sym = ctypes.c_char_p()
                rc = rt_obj._lib.cg_runtime_select_variant(
                    rt_obj._ctx, role.encode("utf-8"), m, n, k, ctypes.byref(out_sym)
                )
                self.assertGreaterEqual(rc, 0, f"select failed for {role} M={m}")
                return out_sym.value.decode("utf-8")

            with cg_ffi.CgRuntime(rt_so, od, device_id=0) as rt:
                cold_m1 = _select(rt, "proj", 1, 4096, 4096)
                # Choose a variant with distinct regime metadata (bm/bn/split_k/min_m/max_m) from cold_m1.
                cold_meta = next(v for v in vars_p if v["symbol"] == cold_m1)
                def _sig(v: dict) -> tuple:
                    t = v.get("tile") if isinstance(v.get("tile"), dict) else {}
                    rg = v.get("regime") if isinstance(v.get("regime"), dict) else {}
                    return (
                        int(t.get("bm") or 0),
                        int(t.get("bn") or 0),
                        int(t.get("split_k") or 1),
                        int(rg.get("min_m") or v.get("min_m") or 0),
                        int(rg.get("max_m") or v.get("max_m") or 0),
                    )
                prefill_v = next((v for v in vars_p if _sig(v) != _sig(cold_meta)), None)
                self.assertIsNotNone(prefill_v, "proj must have >=2 distinct-regime variants")
                prefill_sym = str(prefill_v["symbol"])
                self.assertNotEqual(prefill_sym, cold_m1)

                # Poison cache with M=128 exact + '*' wildcard pointing to large prefill tile.
                cache_p = td_p / "autotune_cache.json"
                cache_p.write_text(
                    json.dumps({
                        "schema_version": "cg_autotune_cache_v1",
                        "entries": {
                            f"r2b_ada::proj::{tsha}::M128_N4096_K4096_SM{sm_count}": {
                                "rung": "r2b_ada", "role": "proj", "table_sha256": tsha,
                                "shape_key": f"M128_N4096_K4096_SM{sm_count}", "winner_symbol": prefill_sym,
                            },
                            f"r2b_ada::proj::{tsha}::*": {
                                "rung": "r2b_ada", "role": "proj", "table_sha256": tsha,
                                "shape_key": "*", "winner_symbol": prefill_sym,
                            },
                        },
                    }),
                    encoding="utf-8",
                )
                rt._lib.cg_runtime_load_autotune_cache.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
                rt._lib.cg_runtime_load_autotune_cache.restype = ctypes.c_int32
                rt._lib.cg_runtime_clear_autotune_cache.argtypes = [ctypes.c_void_p]
                rt._lib.cg_runtime_clear_autotune_cache.restype = ctypes.c_int32
                self.assertEqual(rt._lib.cg_runtime_load_autotune_cache(rt._ctx, str(cache_p).encode("utf-8")), 2)
                self.assertEqual(_select(rt, "proj", 128, 4096, 4096), prefill_sym)
                got_m1 = _select(rt, "proj", 1, 4096, 4096)
                self.assertNotEqual(
                    got_m1, prefill_sym,
                    f"M=128 '*' wildcard poisoned M=1 proj selection: got {got_m1}, cold was {cold_m1}",
                )
                self.assertEqual(got_m1, cold_m1)

                # Explicit B_M1_SM<sm> bucket MUST still beat the cold heuristic.
                cache_bkt_p = td_p / "autotune_cache_bkt.json"
                cache_bkt_p.write_text(
                    json.dumps({
                        "schema_version": "cg_autotune_cache_v1",
                        "entries": {
                            f"r2b_ada::proj::{tsha}::B_M1_SM{sm_count}": {
                                "rung": "r2b_ada", "role": "proj", "table_sha256": tsha,
                                "shape_key": f"B_M1_SM{sm_count}", "winner_symbol": prefill_sym,
                            },
                        },
                    }),
                    encoding="utf-8",
                )
                self.assertEqual(rt._lib.cg_runtime_clear_autotune_cache(rt._ctx), 0)
                self.assertEqual(rt._lib.cg_runtime_load_autotune_cache(rt._ctx, str(cache_bkt_p).encode("utf-8")), 1)
                self.assertEqual(_select(rt, "proj", 1, 4096, 4096), prefill_sym)

    def test_04_live_gpu_verify_llm_mla_and_swa(self) -> None:
        # contract: r6_connectivity_remediation_plan.md#L85,L93
        self._require_gpu()
        with tempfile.TemporaryDirectory(prefix="cg_r6_f12_verify_") as td:
            for name, kw in [
                ("llm_mla", {"profile": "llm_mla"}),
                ("swa", {"profile": "llm_dense", "model_traits": "attn=swa"}),
            ]:
                od = Path(td) / name
                emit_multirung_bundle(
                    out_dir=od, rungs="r2b_ada", variants="1", verify=False, emit_py_demo=True, **kw
                )
                br = build_bundle(od, rungs="r2b_ada")
                self.assertTrue(br["passed"], f"{name}: {br.get('failures')}")
                rt_so = Path(br["runtime_so"])
                cg_ffi = _load_cg_ffi(od)

                with cg_ffi.CgRuntime(rt_so, od, device_id=0) as rt:
                    stream = rt.stream_create()
                    allocs: list[int] = []
                    try:
                        def _a(nb: int, _rt=rt, _allocs=allocs) -> int:
                            p = _rt.alloc(max(256, nb))
                            _rt.memset_zero(p, max(256, nb))
                            _allocs.append(p)
                            return p

                        n_tok, n_qh, n_kvh, head_dim, seq_len, win_len = 1, 2, 2, 128, 32, 32
                        d_out = _a(n_tok * n_qh * (512 if name == "llm_mla" else head_dim) * 4)
                        sc = cg_ffi.CgLayerScratch()
                        w = cg_ffi.CgLayerWeights()
                        kv = cg_ffi.CgKvView()
                        step = cg_ffi.CgStepDesc(
                            n_tokens=n_tok,
                            seq_len=seq_len,
                            prefix_len=0,
                            hidden_size=128,
                            intermediate_size=256,
                            n_q_heads=n_qh,
                            n_kv_heads=n_kvh,
                            head_dim=head_dim,
                            batch_size=1,
                            split_kv=1,
                            split_k=1,
                            eps=1e-5,
                            inv_sqrt_d=1.0 / (128.0 ** 0.5),
                            mix_scale=1.0,
                            pos_end=seq_len,
                            win_len=win_len,
                            softcap=0.0,
                        )
                        sc_u16_bytes = struct.pack("<H", _f32_to_ue8m7_u16(0.125))
                        if name == "llm_mla":
                            sc.q_nope_i8 = _a(n_tok * n_qh * 512)
                            sc.q_nope_sc = _a(n_tok * n_qh * 2)
                            sc.q_rope_i8 = _a(n_tok * n_qh * 64)
                            sc.q_rope_sc = _a(n_tok * n_qh * 2)
                            kv.c_kv_i8 = _a(seq_len * 512)
                            kv.c_kv_sc = _a(seq_len * 2)
                            kv.k_rope_i8 = _a(seq_len * 64)
                            kv.k_rope_sc = _a(seq_len * 2)
                            _fill_pattern(rt, sc.q_nope_i8, n_tok * n_qh * 512, bytes([1, 2, 3, 4]))
                            _fill_pattern(rt, sc.q_rope_i8, n_tok * n_qh * 64, bytes([2, 1, 3, 1]))
                            _fill_pattern(rt, kv.c_kv_i8, seq_len * 512, bytes([3, 1, 2, 2]))
                            _fill_pattern(rt, kv.k_rope_i8, seq_len * 64, bytes([1, 3, 1, 2]))
                            _fill_pattern(rt, sc.q_nope_sc, n_tok * n_qh * 2, sc_u16_bytes)
                            _fill_pattern(rt, sc.q_rope_sc, n_tok * n_qh * 2, sc_u16_bytes)
                            _fill_pattern(rt, kv.c_kv_sc, seq_len * 2, sc_u16_bytes)
                            _fill_pattern(rt, kv.k_rope_sc, seq_len * 2, sc_u16_bytes)
                        else:
                            sc.q_q = _a(n_tok * n_qh * head_dim)
                            sc.q_scales_ue8m7 = _a(n_tok * n_qh * 2)
                            kv.k_p0 = _a(seq_len * n_kvh * head_dim)
                            kv.k_p1 = _a(seq_len * n_kvh * head_dim)
                            kv.k_scales = _a(seq_len * n_kvh * 2)
                            kv.v_p0 = _a(seq_len * n_kvh * head_dim)
                            kv.v_p1 = _a(seq_len * n_kvh * head_dim)
                            kv.v_scales = _a(seq_len * n_kvh * 2)
                            _fill_pattern(rt, sc.q_q, n_tok * n_qh * head_dim, bytes([1, 2, 3, 4]))
                            _fill_pattern(rt, kv.k_p0, seq_len * n_kvh * head_dim, bytes([2, 3, 1, 4]))
                            _fill_pattern(rt, kv.v_p0, seq_len * n_kvh * head_dim, bytes([1, 3, 2, 1]))
                            _fill_pattern(rt, sc.q_scales_ue8m7, n_tok * n_qh * 2, sc_u16_bytes)
                            _fill_pattern(rt, kv.k_scales, seq_len * n_kvh * 2, sc_u16_bytes)
                            _fill_pattern(rt, kv.v_scales, seq_len * n_kvh * 2, sc_u16_bytes)

                        # Fail-closed when d_out_f32 == 0
                        sc.d_out_f32 = 0
                        rc_null = rt._lib.cg_exec_layer_verify(
                            rt._ctx, ctypes.byref(w), ctypes.byref(kv), ctypes.byref(sc), ctypes.byref(step), ctypes.c_void_p(stream)
                        )
                        self.assertNotEqual(rc_null, 0, f"{name}: verify must fail closed when d_out_f32==0")

                        # Live execution with valid d_out_f32
                        sc.d_out_f32 = d_out
                        rc_ok = rt._lib.cg_exec_layer_verify(
                            rt._ctx, ctypes.byref(w), ctypes.byref(kv), ctypes.byref(sc), ctypes.byref(step), ctypes.c_void_p(stream)
                        )
                        self.assertEqual(rc_ok, 0, f"{name}: cg_exec_layer_verify failed rc={rc_ok}")
                        rt.sync(stream)
                        out_cnt = n_tok * n_qh * (512 if name == "llm_mla" else head_dim)
                        raw = _read_bytes(rt, d_out, out_cnt * 4)
                        vals = struct.unpack(f"<{out_cnt}f", raw)
                        self.assertTrue(all(x == x and abs(x) < 1e30 for x in vals), f"{name}: non-finite output")
                        self.assertTrue(any(abs(x) > 0.0 for x in vals), f"{name}: output was all zeros")
                    finally:
                        for p in allocs:
                            rt.free(p)
                        rt.stream_destroy(stream)

    def test_05_live_gpu_decode_fwht128_proj_s4(self) -> None:
        # contract: r6_connectivity_remediation_plan.md#L86,L94
        self._require_gpu()
        with tempfile.TemporaryDirectory(prefix="cg_r6_f12_s4_") as td:
            od = Path(td) / "fwht128"
            emit_multirung_bundle(
                out_dir=od, rungs="r2b_ada", profile="llm_dense", model_traits="rot=fwht128",
                variants="1", verify=False, emit_py_demo=True,
            )
            br = build_bundle(od, rungs="r2b_ada")
            self.assertTrue(br["passed"], br.get("failures"))
            rt_so = Path(br["runtime_so"])
            cg_ffi = _load_cg_ffi(od)

            with cg_ffi.CgRuntime(rt_so, od, device_id=0) as rt:
                stream = rt.stream_create()
                allocs: list[int] = []
                try:
                    def _a(nb: int) -> int:
                        p = rt.alloc(max(256, nb))
                        rt.memset_zero(p, max(256, nb))
                        allocs.append(p)
                        return p

                    n_tok, hidden, inter, n_qh, n_kvh, head_dim, seq_len, max_pages = 1, 128, 128, 2, 2, 128, 32, 4
                    d_ping_q = _a(n_tok * hidden)
                    d_ping_sc = _a(256)
                    d_pong_q = _a(max(n_tok * inter, n_tok * n_qh * head_dim))
                    d_pong_sc = _a(256)
                    d_act_q = _a(n_tok * hidden)
                    d_act_sc = _a(256)
                    d_x_keep = _a(n_tok * hidden)
                    d_x_keep_sc = _a(256)
                    d_w_ffn = _a(inter * hidden)
                    d_w_ffn_sc = _a(inter * 2)
                    d_w_keep = _a(inter * hidden)
                    d_w_keep_sc = _a(inter * 2)
                    d_q_q = _a(n_tok * n_qh * head_dim)
                    d_q_sc = _a(n_tok * n_qh * 2)
                    d_kv = _a(n_kvh * max_pages * 8192)
                    d_bt = _a(n_kvh * max_pages * 4)
                    d_part_o = _a(n_tok * n_qh * head_dim * 4 * 4)
                    d_part_m = _a(256)
                    d_part_l = _a(256)

                    _fill_pattern(rt, d_act_q, n_tok * hidden, bytes([0x11, 0x22, 0x33, 0x44]))
                    _fill_pattern(rt, d_act_sc, n_tok * 4, struct.pack("<f", 0.25))
                    _fill_pattern(rt, d_x_keep, n_tok * hidden, bytes([0x12, 0x34, 0x56, 0x78]))
                    _fill_pattern(rt, d_x_keep_sc, n_tok * 4, struct.pack("<f", 0.125))
                    _fill_pattern(rt, d_w_ffn, inter * hidden, bytes([0x13, 0x24, 0x35, 0x46]))
                    _fill_pattern(rt, d_w_ffn_sc, inter * 2, struct.pack("<H", 0x3800))  # f16 0.5
                    _fill_pattern(rt, d_w_keep, inter * hidden, bytes([0x21, 0x43, 0x65, 0x87]))
                    _fill_pattern(rt, d_w_keep_sc, inter * 2, struct.pack("<H", 0x3400))  # f16 0.25
                    _fill_pattern(rt, d_q_q, n_tok * n_qh * head_dim, bytes([1, 2, 3, 4]))
                    _fill_pattern(rt, d_q_sc, n_tok * n_qh * 2, struct.pack("<H", _f32_to_ue8m7_u16(0.125)))
                    _fill_pattern(rt, d_bt, n_kvh * max_pages * 4, struct.pack("<i", 0))

                    sc = cg_ffi.CgLayerScratch(
                        ping_q=d_ping_q, ping_scales=d_ping_sc,
                        pong_q=d_pong_q, pong_scales=d_pong_sc,
                        act_q=d_act_q, act_scale_f32=d_act_sc,
                        x_keep_u4=d_x_keep, x_keep_scale_f32=d_x_keep_sc,
                        q_q=d_q_q, q_scales_ue8m7=d_q_sc,
                        part_o=d_part_o, part_m=d_part_m, part_l=d_part_l,
                    )
                    kv = cg_ffi.CgKvView(
                        kv_pages=d_kv, block_tables=d_bt,
                        page_tokens=32, max_pages=max_pages, rotary_dim=head_dim,
                    )
                    step = cg_ffi.CgStepDesc(
                        n_tokens=n_tok, seq_len=seq_len, hidden_size=hidden, intermediate_size=inter,
                        n_q_heads=n_qh, n_kv_heads=n_kvh, head_dim=head_dim,
                        batch_size=1, split_kv=1, split_k=1, eps=1e-5,
                        inv_sqrt_d=1.0 / (head_dim ** 0.5), mix_scale=1.0,
                    )

                    # Fail-closed when proj_s4 output buffer is NULL
                    w_ffn = cg_ffi.CgLayerWeights(
                        w_ffn=cg_ffi.CgWeightDesc(
                            data_ptr=d_w_ffn, scales_ptr=d_w_ffn_sc,
                            keeper_w_ptr=d_w_keep, keeper_scales_ptr=d_w_keep_sc,
                        ),
                    )
                    sc_bad = cg_ffi.CgLayerScratch(
                        ping_q=d_ping_q, ping_scales=d_ping_sc,
                        pong_q=0, pong_scales=0,
                        act_q=d_act_q, act_scale_f32=d_act_sc,
                        x_keep_u4=d_x_keep, x_keep_scale_f32=d_x_keep_sc,
                        q_q=d_q_q, q_scales_ue8m7=d_q_sc,
                        part_o=d_part_o, part_m=d_part_m, part_l=d_part_l,
                    )
                    rc_null = rt._lib.cg_exec_layer_decode(
                        rt._ctx, ctypes.byref(w_ffn), ctypes.byref(kv), ctypes.byref(sc_bad), ctypes.byref(step), ctypes.c_void_p(stream)
                    )
                    self.assertNotEqual(rc_null, 0, "proj_s4 must fail closed when out_q/out_sc == 0")

                    # Run decode with proj_s4 active and verify non-zero finite UE8M7 output (distinct from attn-only).
                    w_no_ffn = cg_ffi.CgLayerWeights()
                    rc_a = rt._lib.cg_exec_layer_decode(
                        rt._ctx, ctypes.byref(w_no_ffn), ctypes.byref(kv), ctypes.byref(sc), ctypes.byref(step), ctypes.c_void_p(stream)
                    )
                    self.assertEqual(rc_a, 0, f"attn-only decode failed rc={rc_a}")
                    rt.sync(stream)
                    attn_only_q = _read_bytes(rt, d_pong_q, n_tok * inter)

                    rt.memset_zero(d_pong_q, n_tok * inter)
                    rt.memset_zero(d_pong_sc, 256)
                    rc_b = rt._lib.cg_exec_layer_decode(
                        rt._ctx, ctypes.byref(w_ffn), ctypes.byref(kv), ctypes.byref(sc), ctypes.byref(step), ctypes.c_void_p(stream)
                    )
                    self.assertEqual(rc_b, 0, f"fwht128 proj_s4 decode failed rc={rc_b}")
                    rt.sync(stream)
                    out_q = _read_bytes(rt, d_pong_q, n_tok * inter)
                    out_sc_u16 = struct.unpack("<H", _read_bytes(rt, d_pong_sc, 2))[0]
                    out_sc_f32 = _ue8m7_u16_to_f32(out_sc_u16)
                    self.assertNotEqual(out_q, attn_only_q, "proj_s4 did not overwrite pong_q")
                    self.assertTrue(any(b != 0 for b in out_q), "proj_s4 d_out_q was all zeros")
                    self.assertTrue(out_sc_f32 > 0.0 and out_sc_f32 == out_sc_f32 and out_sc_f32 < 1e30, f"bad UE8M7 scale: {out_sc_u16:#x}")
                finally:
                    for p in allocs:
                        rt.free(p)
                    rt.stream_destroy(stream)


if __name__ == "__main__":
    unittest.main()
