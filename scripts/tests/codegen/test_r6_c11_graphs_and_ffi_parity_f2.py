"""Round 6 Task F2.2 tests: GQA verify grid, autonomous_ring/diffusion/spec graphs, 6 domain roles, and full FFI parity."""
from __future__ import annotations

import ctypes
import importlib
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

from gpu_diag_lib import codegen_bundle as cb  # noqa: E402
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


def _fill_pattern(rt, d_ptr: int, n_bytes: int, data: bytes) -> None:
    if not data:
        return
    buf = (data * ((n_bytes + len(data) - 1) // len(data)))[:n_bytes]
    rt.h2d(d_ptr, buf)


class C11GraphsAndFfiParityF2Tests(unittest.TestCase):
    """Contract tests for Round 6 Task F2.2."""

    def _require_gpu(self) -> dict:
        dev = probe_live_cuda_device()
        if dev is None or int(dev.get("sm_num") or 0) < 89 or not shutil.which("nvcc"):
            self.skipTest("requires live sm_89+ GPU and nvcc")
        return dev

    def test_01_all_profiles_c11_compile_and_six_domain_roles_bound(self) -> None:
        # contract: r6_connectivity_remediation_plan.md#L167-L186
        role_checks = {
            "llm_speculative": ("attn_verify_imma",),
            "llm_moe": ("moe_router_last_cta",),
            "llm_hybrid_gdn": ("recur_wy_chunk", "recur_rollback"),
            "vlm": ("vision_layernorm", "vision_flash_bidir"),
        }
        required_api_fns = (
            "cg_exec_autonomous_ring_step",
            "cg_exec_autonomous_ring_poll_capture_graph",
            "cg_exec_autonomous_ring_poll_update_graph",
            "cg_exec_autonomous_ring_commit_capture_graph",
            "cg_exec_autonomous_ring_commit_update_graph",
            "cg_exec_autonomous_ring_moe_stream_capture_graph",
            "cg_exec_autonomous_ring_moe_stream_update_graph",
            "cg_exec_autonomous_ring_step_capture_graph",
            "cg_exec_autonomous_ring_step_update_graph",
            "cg_exec_autonomous_ring_while_build_graph",
            "cg_exec_diffusion_while_build_graph",
            "cg_exec_spec_step_while_build_graph",
        )
        profs = sorted(cb.BUNDLE_PROFILE_REQUIREMENTS.keys())
        self.assertEqual(len(profs), 12)
        with tempfile.TemporaryDirectory(prefix="cg_r6_f22_all_") as td:
            for prof in profs:
                od = Path(td) / prof
                man = emit_multirung_bundle(
                    out_dir=od, rungs="r2b_ada", profile=prof, variants="1", verify=False, emit_py_demo=True
                )
                self.assertTrue(man.get("passed"), f"{prof}: emit failed")
                common = od / "common"
                cc_r = _compile_c11_strict(common)
                self.assertEqual(cc_r.returncode, 0, f"{prof}: -std=c11 -Werror failed:\n{cc_r.stderr}")

                api_h = (common / "cg_pipeline_api.h").read_text(encoding="utf-8")
                exec_c = (common / "cg_pipeline_exec.c").read_text(encoding="utf-8")
                rt_c = (common / "cg_runtime_loader.c").read_text(encoding="utf-8")
                self.assertIsNone(re.search(r"^\s*#\s*ifdef\s+CG_TARGET_RUNG_", exec_c, re.MULTILINE))
                self.assertIsNone(re.search(r"^\s*#\s*ifdef\s+CG_TARGET_RUNG_", rt_c, re.MULTILINE))
                for fn in required_api_fns:
                    self.assertIn(f"{fn}(", api_h, f"{prof}: missing decl {fn}")

                if prof == "llm_mla":
                    self.assertIn("#define CG_PIPE_ATTN_VERIFY_QHEAD_GRID 1", exec_c)
                elif prof == "llm_dense":
                    self.assertIn("#define CG_PIPE_ATTN_VERIFY_QHEAD_GRID 0", exec_c)
                if prof in role_checks:
                    rs = man["roles_spec"]
                    for role in role_checks[prof]:
                        self.assertIn(role, rs, f"{prof}: missing role {role}")
                        expected = {str(p["name"]) for p in (rs[role].get("c_abi_params") or [])}
                        assigned = _assigned_fields_for_role(exec_c, role)
                        missing = sorted(expected - assigned)
                        self.assertEqual(missing, [], f"{prof}/{role}: unbound params {missing}")

            # Explicit regression check: paged k5v5 verify with resid=fp32 needs d_out_f32 guard
            # but MUST keep (n_kv_heads, n_sp, 1) grid (CG_PIPE_ATTN_VERIFY_QHEAD_GRID 0).
            for tag, kw, exp_f32, exp_qh in (
                ("dense_fp32", {"profile": "llm_dense", "model_traits": "resid=fp32"}, 1, 0),
                ("dense_swa", {"profile": "llm_dense", "model_traits": "attn=swa"}, 1, 1),
            ):
                od = Path(td) / tag
                man = emit_multirung_bundle(
                    out_dir=od, rungs="r2b_ada", variants="1", verify=False, emit_py_demo=True, **kw
                )
                self.assertTrue(man.get("passed"), f"{tag}: emit failed")
                exec_c = (od / "common" / "cg_pipeline_exec.c").read_text(encoding="utf-8")
                self.assertIn(f"#define CG_PIPE_ATTN_VERIFY_NEEDS_F32 {exp_f32}", exec_c, f"{tag}: NEEDS_F32")
                self.assertIn(f"#define CG_PIPE_ATTN_VERIFY_QHEAD_GRID {exp_qh}", exec_c, f"{tag}: QHEAD_GRID")
                self.assertIn("#if CG_PIPE_ATTN_VERIFY_QHEAD_GRID", exec_c, f"{tag}: verify grid must guard on QHEAD_GRID")

    def test_02_all_exec_desc_sizeof_and_offset_parity(self) -> None:
        # contract: r6_connectivity_remediation_plan.md#L182
        struct_names = (
            "CgMoeExecDesc",
            "CgGdnExecDesc",
            "CgVisionExecDesc",
            "CgFrontierExecDesc",
            "CgDiffusionExecDesc",
            "CgAutonomousRingDesc",
            "CgSpecExecDesc",
        )
        with tempfile.TemporaryDirectory(prefix="cg_r6_f22_sz_") as td:
            od = Path(td) / "dense"
            emit_multirung_bundle(
                out_dir=od, rungs="r2b_ada", profile="llm_dense", variants="1", verify=False, emit_py_demo=True
            )
            cg_ffi = _load_cg_ffi(od)
            for snm in struct_names:
                self.assertTrue(hasattr(cg_ffi, snm), f"cg_ffi missing {snm}")
                _verify_struct_parity(self, od / "common", Path(td), snm, getattr(cg_ffi, snm))
            for meth in (
                "exec_moe", "exec_gdn", "exec_vision", "exec_frontier", "exec_diffusion",
                "exec_autonomous_ring_step",
                "exec_autonomous_ring_poll_capture_graph", "exec_autonomous_ring_poll_update_graph",
                "exec_autonomous_ring_commit_capture_graph", "exec_autonomous_ring_commit_update_graph",
                "exec_autonomous_ring_moe_stream_capture_graph", "exec_autonomous_ring_moe_stream_update_graph",
                "exec_autonomous_ring_step_capture_graph", "exec_autonomous_ring_step_update_graph",
                "exec_autonomous_ring_while_build_graph",
                "exec_diffusion_while_build_graph",
                "exec_spec_step_while_build_graph",
            ):
                self.assertTrue(hasattr(cg_ffi.CgRuntime, meth), f"CgRuntime missing {meth}")

    def test_03_live_gpu_gqa_verify_llm_mla_and_swa(self) -> None:
        # contract: task_F2_2.json M1 (n_q_heads=4, n_kv_heads=2, n_tokens=2)
        self._require_gpu()
        with tempfile.TemporaryDirectory(prefix="cg_r6_f22_gqa_") as td:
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
                        def _a(nb: int, _rt=rt, _al=allocs) -> int:
                            p = _rt.alloc(max(256, nb))
                            _rt.memset_zero(p, max(256, nb))
                            _al.append(p)
                            return p

                        n_tok, n_qh, n_kvh, head_dim, seq_len, win_len = 2, 4, 2, 128, 32, 32
                        out_dim = 512 if name == "llm_mla" else head_dim
                        d_out = _a(n_tok * n_qh * out_dim * 4)
                        sc = cg_ffi.CgLayerScratch(d_out_f32=d_out)
                        w = cg_ffi.CgLayerWeights()
                        kv = cg_ffi.CgKvView()
                        step = cg_ffi.CgStepDesc(
                            n_tokens=n_tok, seq_len=seq_len, prefix_len=0,
                            hidden_size=128, intermediate_size=256,
                            n_q_heads=n_qh, n_kv_heads=n_kvh, head_dim=head_dim,
                            batch_size=1, split_kv=1, split_k=1,
                            eps=1e-5, inv_sqrt_d=1.0 / math.sqrt(head_dim),
                            mix_scale=1.0, pos_end=seq_len, win_len=win_len, softcap=0.0,
                        )
                        sc_u16 = struct.pack("<H", _f32_to_ue8m7_u16(0.125))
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
                            _fill_pattern(rt, sc.q_nope_sc, n_tok * n_qh * 2, sc_u16)
                            _fill_pattern(rt, sc.q_rope_sc, n_tok * n_qh * 2, sc_u16)
                            _fill_pattern(rt, kv.c_kv_sc, seq_len * 2, sc_u16)
                            _fill_pattern(rt, kv.k_rope_sc, seq_len * 2, sc_u16)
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
                            _fill_pattern(rt, sc.q_scales_ue8m7, n_tok * n_qh * 2, sc_u16)
                            _fill_pattern(rt, kv.k_scales, seq_len * n_kvh * 2, sc_u16)
                            _fill_pattern(rt, kv.v_scales, seq_len * n_kvh * 2, sc_u16)

                        rc = rt._lib.cg_exec_layer_verify(
                            rt._ctx, ctypes.byref(w), ctypes.byref(kv),
                            ctypes.byref(sc), ctypes.byref(step), ctypes.c_void_p(stream),
                        )
                        self.assertEqual(rc, 0, f"{name}: verify rc={rc}")
                        rt.sync(stream)
                        vals = struct.unpack(f"<{n_tok * n_qh * out_dim}f", rt.d2h(d_out, n_tok * n_qh * out_dim * 4))
                        for t in range(n_tok):
                            for h in range(n_qh):
                                base = (t * n_qh + h) * out_dim
                                sl = vals[base : base + out_dim]
                                self.assertTrue(all(x == x and abs(x) < 1e30 for x in sl), f"{name}: non-finite t={t} h={h}")
                                self.assertTrue(any(abs(x) > 0.0 for x in sl), f"{name}: unwritten zero slice t={t} h={h}")
                    finally:
                        rt.stream_destroy(stream)
                        for p in allocs:
                            rt.free(p)

    def test_04_live_gpu_autonomous_ring_step_capture_and_update(self) -> None:
        # contract: task_F2_2.json M3
        self._require_gpu()
        with tempfile.TemporaryDirectory(prefix="cg_r6_f22_ring_") as td:
            od = Path(td) / "autonomous_ring"
            emit_multirung_bundle(
                out_dir=od, rungs="r2b_ada", profile="autonomous_ring", variants="1", verify=False, emit_py_demo=True
            )
            br = build_bundle(od, rungs="r2b_ada")
            self.assertTrue(br["passed"], br.get("failures"))
            rt_so = Path(br["runtime_so"])
            cg_ffi = _load_cg_ffi(od)
            with cg_ffi.CgRuntime(rt_so, od, device_id=0) as rt:
                stream = rt.stream_create()
                allocs: list[int] = []
                gexec = 0
                try:
                    def _a(nb: int, _rt=rt, _al=allocs) -> int:
                        p = _rt.alloc(max(256, nb))
                        _rt.memset_zero(p, max(256, nb))
                        _al.append(p)
                        return p

                    d_hdr = _a(256)
                    d_cmd = _a(4096)
                    d_resp = _a(4096)
                    d_out_cmd = _a(256)
                    d_m_ptr = _a(256)
                    d_fault = _a(256)
                    d_exec_flag = _a(256)
                    d_metric_a = _a(256)
                    d_metric_a2 = _a(256)

                    # Minimal valid ring header: capacity=16 (power of 2) at offset 16 or zero-safe.
                    rt.h2d(d_hdr, struct.pack("<IIII", 0, 0, 0, 0))
                    desc = cg_ffi.CgAutonomousRingDesc(
                        hdr=d_hdr, cmd_ring=d_cmd, resp_ring=d_resp,
                        d_out_cmd=d_out_cmd, d_m_ptr=d_m_ptr,
                        d_fault_out=d_fault, d_exec_flag=d_exec_flag,
                        d_metric_a=d_metric_a,
                        seq_id=1, max_active_m=1, watchdog_us=0, active_m=1,
                    )
                    gexec = rt.exec_autonomous_ring_step_capture_graph(desc, stream)
                    self.assertGreater(gexec, 0)
                    rt.graph_launch(gexec, stream)
                    rt.sync(stream)

                    desc.d_metric_a = d_metric_a2
                    desc.seq_id = 2
                    rc_u, reinst = rt.exec_autonomous_ring_step_update_graph(gexec, desc, stream)
                    self.assertEqual(rc_u, 0)
                    self.assertFalse(reinst, "updating d_metric_a/seq_id should succeed in-place")
                    rt.graph_launch(gexec, stream)
                    rt.sync(stream)

                    # Also fail closed on autonomous_ring_while when l2_graph_while absent.
                    wdesc = cg_ffi.CgL2WhileDesc(state_ptr=d_hdr, ring_out_ptr=d_resp, d_m_ptr=d_m_ptr, ring_cap=4)
                    with self.assertRaises(RuntimeError):
                        rt.exec_autonomous_ring_while_build_graph(desc, wdesc, stream)
                finally:
                    if gexec:
                        rt.graph_destroy(gexec)
                    rt.stream_destroy(stream)
                    for p in allocs:
                        rt.free(p)

    def test_05_live_gpu_while_build_graph_diffusion_and_spec(self) -> None:
        # contract: task_F2_2.json M3
        self._require_gpu()
        with tempfile.TemporaryDirectory(prefix="cg_r6_f22_while_") as td:
            # 1) llm_diffusion L2 WHILE graph
            od_diff = Path(td) / "diff_l2"
            emit_multirung_bundle(
                out_dir=od_diff, rungs="r2b_ada", profile="llm_diffusion", fusion_level="L2",
                variants="1", verify=False, emit_py_demo=True,
            )
            br_d = build_bundle(od_diff, rungs="r2b_ada")
            self.assertTrue(br_d["passed"], br_d.get("failures"))
            cg_ffi_d = _load_cg_ffi(od_diff)
            with cg_ffi_d.CgRuntime(Path(br_d["runtime_so"]), od_diff, device_id=0) as rt:
                stream = rt.stream_create()
                allocs: list[int] = []
                wg = 0
                try:
                    def _a(nb: int, _rt=rt, _al=allocs) -> int:
                        p = _rt.alloc(max(256, nb))
                        _rt.memset_zero(p, max(256, nb))
                        _al.append(p)
                        return p

                    d_logits = _a(4 * 32 * 4)
                    d_toks = _a(4 * 4)
                    d_conf = _a(4 * 4)
                    d_cnt = _a(16)
                    d_state = _a(256)
                    d_ring = _a(256)
                    d_m = _a(16)
                    rt.h2d(d_state, struct.pack("<iiiiI", 0, 2, 0, 1, 0x1234))
                    rt.h2d(d_m, struct.pack("<i", 5))
                    rt.h2d(d_toks, struct.pack("<4i", 99, 99, 99, 99))
                    ddesc = cg_ffi_d.CgDiffusionExecDesc(
                        logits=d_logits, token_ids=d_toks, out_conf=d_conf, out_unmasked_count=d_cnt,
                        batch_size=1, block_len=4, vocab_size=32, mask_token_id=99,
                        max_unmask_per_step=2, conf_threshold=0.0, temperature=0.0, rng_seed=42, step_idx=0,
                    )
                    wdesc = cg_ffi_d.CgL2WhileDesc(state_ptr=d_state, ring_out_ptr=d_ring, d_m_ptr=d_m, ring_cap=4)
                    wg = rt.exec_diffusion_while_build_graph(ddesc, wdesc, stream)
                    self.assertGreater(wg, 0)
                    rt.graph_launch(wg, stream)
                    rt.sync(stream)
                    st_after = struct.unpack("<iiiiI", rt.d2h(d_state, 20))
                    self.assertEqual(st_after[0], 2, f"expected 2 diffusion WHILE iterations, got {st_after}")
                finally:
                    if wg:
                        rt.graph_destroy(wg)
                    rt.stream_destroy(stream)
                    for p in allocs:
                        rt.free(p)

            # 2) llm_speculative L2 WHILE graph
            od_spec = Path(td) / "spec_l2"
            emit_multirung_bundle(
                out_dir=od_spec, rungs="r2b_ada", profile="llm_speculative", fusion_level="L2",
                variants="1", verify=False, emit_py_demo=True,
            )
            br_s = build_bundle(od_spec, rungs="r2b_ada")
            self.assertTrue(br_s["passed"], br_s.get("failures"))
            cg_ffi_s = _load_cg_ffi(od_spec)
            with cg_ffi_s.CgRuntime(Path(br_s["runtime_so"]), od_spec, device_id=0) as rt:
                stream = rt.stream_create()
                allocs = []
                wg = 0
                try:
                    def _a2(nb: int, _rt=rt, _al=allocs) -> int:
                        p = _rt.alloc(max(256, nb))
                        _rt.memset_zero(p, max(256, nb))
                        _al.append(p)
                        return p

                    d_state = _a2(256)
                    d_ring = _a2(256)
                    d_m = _a2(16)
                    rt.h2d(d_state, struct.pack("<iiiiI", 0, 2, 0, 1, 0x5678))
                    rt.h2d(d_m, struct.pack("<i", 9))
                    sdesc = cg_ffi_s.CgSpecExecDesc(
                        draft_token_ids=_a2(16), target_token_ids=_a2(16),
                        out_token_ids=_a2(32), d_m_ptr=d_m, d_kv_pos=_a2(16),
                        d_gdn_rollback=_a2(16), d_gdn_rollback_steps=_a2(16),
                        d_update_coarse_kv=_a2(16), d_fault_code=_a2(16),
                        d_indexer_rollback_pos=_a2(16), d_indexer_do_rollback=_a2(16),
                        d_b_in=_a2(16), d_tree_m=_a2(16),
                        d_n_accepted=_a2(16), d_n_emitted=_a2(16),
                        m_verify=2, vocab_size=32, eos_token_id=2, swa_win=32, swa_cap=64,
                    )
                    wdesc = cg_ffi_s.CgL2WhileDesc(state_ptr=d_state, ring_out_ptr=d_ring, d_m_ptr=d_m, ring_cap=4)
                    wg = rt.exec_spec_step_while_build_graph(sdesc, wdesc, stream)
                    self.assertGreater(wg, 0)
                    rt.graph_launch(wg, stream)
                    rt.sync(stream)
                    st_after = struct.unpack("<iiiiI", rt.d2h(d_state, 20))
                    self.assertEqual(st_after[0], 2, f"expected 2 spec WHILE iterations, got {st_after}")
                finally:
                    if wg:
                        rt.graph_destroy(wg)
                    rt.stream_destroy(stream)
                    for p in allocs:
                        rt.free(p)


if __name__ == "__main__":
    unittest.main()
