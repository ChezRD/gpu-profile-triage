"""Round 3 tests for pure-C11 CUDA Graph Conditional WHILE, d_m_ptr replay, autonomous ring, and ctypes parity."""
from __future__ import annotations

import ctypes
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


class GraphAutonomyL2R3Tests(unittest.TestCase):
    def test_01_l2_while_conditional_graph_multi_step_and_dmptr_replay_live(self) -> None:
        # Contract: cg_exec_l2_while_build_graph builds a pure-C11 CUDA Graph Conditional WHILE loop
        # executing 8 iterations in a single graph_launch reading *d_m_ptr on device, and replaying
        # the same CgGraphExec after mutating *d_m_ptr=19 without rebuilding produces updated payloads.
        dev = probe_live_cuda_device()
        if dev is None or int(dev.get("sm_num") or 0) < 89 or not shutil.which("nvcc"):
            self.skipTest("Requires live sm_89+ GPU and nvcc")

        with tempfile.TemporaryDirectory(prefix="cg_r3_l2_") as td:
            od = Path(td) / "l2_bundle"
            emit_multirung_bundle(
                out_dir=od, rungs="r2b_ada", profile="llm_dense", fusion_level="L2",
                verify=False, deep_verify=False, variants="1", emit_py_demo=True,
            )
            br = build_bundle(od, rungs="r2b_ada")
            self.assertTrue(br["passed"], br.get("failures"))

            sys.path.insert(0, str(od / "bindings" / "python"))
            try:
                import importlib

                import cg_ffi as cg_ffi_mod
                cg_ffi_mod = importlib.reload(cg_ffi_mod)
            finally:
                sys.path.pop(0)

            with cg_ffi_mod.CgRuntime(br["runtime_so"], od, device_id=0) as rt:
                self.assertTrue(rt.supports_graph_conditionals())
                stream = rt.stream_create()
                d_state = rt.alloc(256)
                d_ring = rt.alloc(256)
                d_m = rt.alloc(256)
                gexec = 0
                try:
                    seed = 0x12345678
                    max_steps = 8
                    # L2CondLoopState: step, max_steps, stop_flag, active_m, seed
                    rt.h2d(d_state, struct.pack("<iiiiI", 0, max_steps, 0, 3, seed))
                    rt.memset_zero(d_ring, 256)
                    rt.h2d(d_m, struct.pack("<i", 7))

                    desc = cg_ffi_mod.CgL2WhileDesc(
                        state_ptr=d_state, ring_out_ptr=d_ring, d_m_ptr=d_m, ring_cap=max_steps,
                    )
                    gexec = rt.exec_l2_while_build_graph(desc)
                    self.assertGreater(gexec, 0)

                    # Single graph_launch executes all 8 WHILE iterations with *d_m_ptr == 7
                    rt.graph_launch(gexec, stream)
                    rt.sync(stream)
                    st_out = struct.unpack("<iiiiI", rt.d2h(d_state, 20))
                    ring_out = struct.unpack(f"<{max_steps}I", rt.d2h(d_ring, max_steps * 4))
                    self.assertEqual(st_out[0], max_steps, f"Expected step={max_steps}, got {st_out}")
                    expected_7 = tuple(((seed ^ (i * 0x9E3779B9) ^ 7) & 0xFFFFFFFF) for i in range(max_steps))
                    self.assertEqual(ring_out, expected_7)

                    # Single-step helper check
                    rt.h2d(d_state, struct.pack("<iiiiI", 0, max_steps, 0, 3, seed))
                    rt.memset_zero(d_ring, 256)
                    rt.exec_l2_while_step(desc, stream)
                    rt.sync(stream)
                    st_s = struct.unpack("<iiiiI", rt.d2h(d_state, 20))
                    self.assertEqual(st_s[0], 1)
                finally:
                    if gexec:
                        rt.graph_destroy(gexec)
                    rt.stream_destroy(stream)
                    rt.free(d_m)
                    rt.free(d_ring)
                    rt.free(d_state)

    def test_04_l2_while_dmptr_mutation_replay_without_rebuild_live(self) -> None:
        # Contract (M2): Mutating *d_m_ptr on device and replaying the SAME CgGraphExec
        # without rebuilding reads the new device value (19) instead of freezing host active_m (3).
        dev = probe_live_cuda_device()
        if dev is None or int(dev.get("sm_num") or 0) < 89 or not shutil.which("nvcc"):
            self.skipTest("Requires live sm_89+ GPU and nvcc")

        with tempfile.TemporaryDirectory(prefix="cg_r3_l2m_") as td:
            od = Path(td) / "l2_m2"
            emit_multirung_bundle(
                out_dir=od, rungs="r2b_ada", profile="llm_dense", fusion_level="L2",
                verify=False, deep_verify=False, variants="1", emit_py_demo=True,
            )
            br = build_bundle(od, rungs="r2b_ada")
            self.assertTrue(br["passed"], br.get("failures"))
            sys.path.insert(0, str(od / "bindings" / "python"))
            try:
                import importlib

                import cg_ffi as cg_ffi_mod
                cg_ffi_mod = importlib.reload(cg_ffi_mod)
            finally:
                sys.path.pop(0)

            with cg_ffi_mod.CgRuntime(br["runtime_so"], od, device_id=0) as rt:
                stream = rt.stream_create()
                d_state = rt.alloc(256)
                d_ring = rt.alloc(256)
                d_m = rt.alloc(256)
                gexec = 0
                try:
                    seed, max_steps = 0x12345678, 8
                    rt.h2d(d_state, struct.pack("<iiiiI", 0, max_steps, 0, 3, seed))
                    rt.memset_zero(d_ring, 256)
                    rt.h2d(d_m, struct.pack("<i", 7))
                    desc = cg_ffi_mod.CgL2WhileDesc(
                        state_ptr=d_state, ring_out_ptr=d_ring, d_m_ptr=d_m, ring_cap=max_steps,
                    )
                    gexec = rt.exec_l2_while_build_graph(desc)
                    rt.graph_launch(gexec, stream)
                    rt.sync(stream)
                    # Mutate *d_m_ptr = 19 and reset step = 0 on device; replay SAME graph without rebuild
                    rt.h2d(d_m, struct.pack("<i", 19))
                    rt.h2d(d_state, struct.pack("<iiiiI", 0, max_steps, 0, 3, seed))
                    rt.memset_zero(d_ring, 256)
                    rt.graph_launch(gexec, stream)
                    rt.sync(stream)
                    st_out2 = struct.unpack("<iiiiI", rt.d2h(d_state, 20))
                    ring_out2 = struct.unpack(f"<{max_steps}I", rt.d2h(d_ring, max_steps * 4))
                    self.assertEqual(st_out2[0], max_steps)
                    expected_19 = tuple(((seed ^ (i * 0x9E3779B9) ^ 19) & 0xFFFFFFFF) for i in range(max_steps))
                    self.assertEqual(ring_out2, expected_19)
                finally:
                    if gexec:
                        rt.graph_destroy(gexec)
                    rt.stream_destroy(stream)
                    rt.free(d_m)
                    rt.free(d_ring)
                    rt.free(d_state)

    def test_02_autonomous_ring_poll_and_commit_live(self) -> None:
        # Contract: cg_exec_autonomous_ring_poll reads CG_CMD_INFER_DECODE (active_m=5) -> *d_m_ptr==5,
        # *d_exec_flag==1; cg_exec_autonomous_ring_commit writes out_token=42 -> completed_steps==1,
        # out_head==1, in_tail==1, resp_ring[0].out_token_id==42.
        dev = probe_live_cuda_device()
        if dev is None or int(dev.get("sm_num") or 0) < 89 or not shutil.which("nvcc"):
            self.skipTest("Requires live sm_89+ GPU and nvcc")

        with tempfile.TemporaryDirectory(prefix="cg_r3_ring_") as td:
            od = Path(td) / "ring_bundle"
            emit_multirung_bundle(
                out_dir=od, rungs="r2b_ada", profile="autonomous_ring",
                verify=False, deep_verify=False, variants="1", emit_py_demo=True,
            )
            br = build_bundle(od, rungs="r2b_ada")
            self.assertTrue(br["passed"], br.get("failures"))

            sys.path.insert(0, str(od / "bindings" / "python"))
            try:
                import importlib

                import cg_ffi as cg_ffi_mod
                cg_ffi_mod = importlib.reload(cg_ffi_mod)
            finally:
                sys.path.pop(0)

            with cg_ffi_mod.CgRuntime(br["runtime_so"], od, device_id=0) as rt:
                stream = rt.stream_create()
                d_hdr = rt.alloc(128)
                d_cmd_ring = rt.alloc(256)
                d_resp_ring = rt.alloc(256)
                d_out_cmd = rt.alloc(128)
                d_m = rt.alloc(64)
                d_fault = rt.alloc(64)
                d_exec_flag = rt.alloc(64)
                d_tok = rt.alloc(64)
                try:
                    rt.memset_zero(d_hdr, 128)
                    rt.memset_zero(d_cmd_ring, 256)
                    rt.memset_zero(d_resp_ring, 256)
                    rt.memset_zero(d_out_cmd, 128)
                    rt.memset_zero(d_m, 64)
                    rt.memset_zero(d_fault, 64)
                    rt.memset_zero(d_exec_flag, 64)

                    # CgHostGpuRingHeader cacheline 0 (bytes 0..63):
                    # abi_version=1, capacity_mask=3, in_head=1, out_tail=0, stop_flag=0, mode_flags=0
                    cl0 = struct.pack("<IIQQII", 1, 3, 1, 0, 0, 0)
                    rt.h2d(d_hdr, cl0)
                    # CgRingCmdSlot 0: seq_id=7, cmd_kind=1 (CG_CMD_INFER_DECODE), flags=0, active_m=5
                    cmd0 = struct.pack("<QIIi", 7, 1, 0, 5)
                    rt.h2d(d_cmd_ring, cmd0)
                    rt.h2d(d_tok, struct.pack("<i", 42))

                    desc = cg_ffi_mod.CgAutonomousRingDesc(
                        hdr=d_hdr,
                        cmd_ring=d_cmd_ring,
                        resp_ring=d_resp_ring,
                        d_out_cmd=d_out_cmd,
                        d_m_ptr=d_m,
                        d_fault_out=d_fault,
                        d_exec_flag=d_exec_flag,
                        d_out_token=d_tok,
                        seq_id=7,
                        active_m=5,
                        max_active_m=64,
                    )
                    rt.exec_autonomous_ring_poll(desc, stream)
                    rt.sync(stream)
                    got_m = struct.unpack("<i", rt.d2h(d_m, 4))[0]
                    got_flag = struct.unpack("<i", rt.d2h(d_exec_flag, 4))[0]
                    self.assertEqual(got_m, 5)
                    self.assertEqual(got_flag, 1)

                    rt.exec_autonomous_ring_commit(desc, stream)
                    rt.sync(stream)
                    # Cacheline 1 starts at offset 64: in_tail (u64), out_head (u64), active_m (i32), gpu_state (u32),
                    # fault_code (u32), reserved_pad (u32), completed_steps (u64)
                    in_tail, out_head, _, _, _, _, completed_steps = struct.unpack("<QQIIIIQ", rt.d2h(d_hdr + 64, 40))
                    self.assertEqual(in_tail, 1)
                    self.assertEqual(out_head, 1)
                    self.assertEqual(completed_steps, 1)
                    resp_seq, resp_tok = struct.unpack("<Qi", rt.d2h(d_resp_ring, 12))
                    self.assertEqual(resp_seq, 7)
                    self.assertEqual(resp_tok, 42)
                finally:
                    rt.stream_destroy(stream)
                    for p in (d_tok, d_exec_flag, d_fault, d_m, d_out_cmd, d_resp_ring, d_cmd_ring, d_hdr):
                        rt.free(p)

    def test_03_ctypes_sizeof_parity_and_fail_closed(self) -> None:
        # Contract: exact C11 sizeof() parity for CgStepDesc, CgL2WhileDesc, CgAutonomousRingDesc
        # between cg_pipeline_api.h and cg_ffi.py, plus fail-closed -1 on NULL/invalid inputs.
        with tempfile.TemporaryDirectory(prefix="cg_r3_sz_") as td:
            od = Path(td) / "l2_sz"
            emit_multirung_bundle(
                out_dir=od, rungs="r2b_ada", profile="llm_dense", fusion_level="L2",
                verify=False, deep_verify=False, variants="1", emit_py_demo=True,
            )
            br = build_bundle(od, rungs="r2b_ada")
            self.assertTrue(br["passed"], br.get("failures"))

            sys.path.insert(0, str(od / "bindings" / "python"))
            try:
                import importlib

                import cg_ffi as cg_ffi_mod
                cg_ffi_mod = importlib.reload(cg_ffi_mod)
            finally:
                sys.path.pop(0)

            sz_c = Path(td) / "sz.c"
            sz_exe = Path(td) / "sz"
            sz_c.write_text(
                '#include <stdio.h>\n#include "cg_pipeline_api.h"\n'
                'int main(void){printf("%zu %zu %zu\\n", sizeof(CgStepDesc), sizeof(CgL2WhileDesc), sizeof(CgAutonomousRingDesc));return 0;}\n',
                encoding="utf-8",
            )
            subprocess.run(
                ["gcc", "-std=c11", "-Wall", "-Wextra", "-Werror", f"-I{od / 'common'}", str(sz_c), "-o", str(sz_exe)],
                check=True, capture_output=True, text=True,
            )
            c_st, c_l2, c_rg = (int(x) for x in subprocess.run([str(sz_exe)], check=True, capture_output=True, text=True).stdout.split())
            self.assertEqual(ctypes.sizeof(cg_ffi_mod.CgStepDesc), c_st)
            self.assertEqual(ctypes.sizeof(cg_ffi_mod.CgL2WhileDesc), c_l2)
            self.assertEqual(ctypes.sizeof(cg_ffi_mod.CgAutonomousRingDesc), c_rg)

            with cg_ffi_mod.CgRuntime(br["runtime_so"], od, device_id=0) as rt:
                # Fail-closed checks on NULL/invalid inputs
                out_g = ctypes.c_void_p()
                self.assertEqual(rt._lib.cg_runtime_graph_while_build(None, b"a", b"b", None, b"c", b"d", None, 1, 1, ctypes.byref(out_g)), -1)
                self.assertEqual(rt._lib.cg_runtime_graph_while_build(rt._ctx, None, None, None, None, None, None, -1, 1, ctypes.byref(out_g)), -1)
                self.assertEqual(rt._lib.cg_exec_l2_while_build_graph(None, None, ctypes.byref(out_g)), -1)
                bad_desc = cg_ffi_mod.CgL2WhileDesc(state_ptr=0, ring_out_ptr=0, d_m_ptr=0, ring_cap=0)
                self.assertEqual(rt._lib.cg_exec_l2_while_build_graph(rt._ctx, ctypes.byref(bad_desc), ctypes.byref(out_g)), -1)
                self.assertEqual(rt._lib.cg_exec_l2_while_step(rt._ctx, ctypes.byref(bad_desc), None), -1)

            from gpu_diag_lib.codegen_pipeline_api import render_cg_pipeline_exec_c

            qk_exec_c = render_cg_pipeline_exec_c(
                roles_spec={
                    "norm_qk_rope_kv": {
                        "c_abi_params": [{"name": "pos", "ptr_depth": 1, "c_type": "const int32_t*"}],
                        "variants": [{"symbol": "k_qk", "threads": 128}],
                    }
                }
            )
            self.assertIn("qa.pos = kv->pos ? kv->pos : step->d_kv_pos;", qk_exec_c)

    def test_05_autonomous_ring_moe_stream_live_and_fail_closed(self) -> None:
        # Contract: cg_exec_autonomous_ring_moe_stream launches grid=((n_dim+31)/32, ring_depth, 1),
        # computing exact FP64-matching out_slots across all n_dim=64 columns and publishing
        # consumed_seq == expected_seq on BOTH ring slots (r=0,1), and fails closed (-1) on invalid dims.
        dev = probe_live_cuda_device()
        if dev is None or int(dev.get("sm_num") or 0) < 89 or not shutil.which("nvcc"):
            self.skipTest("Requires live sm_89+ GPU and nvcc")

        with tempfile.TemporaryDirectory(prefix="cg_r3_moe_") as td:
            od = Path(td) / "moe_ring_bundle"
            emit_multirung_bundle(
                out_dir=od, rungs="r2b_ada", profile="autonomous_ring",
                verify=False, deep_verify=False, variants="1", emit_py_demo=True,
            )
            br = build_bundle(od, rungs="r2b_ada")
            self.assertTrue(br["passed"], br.get("failures"))

            sys.path.insert(0, str(od / "bindings" / "python"))
            try:
                import importlib

                import cg_ffi as cg_ffi_mod
                cg_ffi_mod = importlib.reload(cg_ffi_mod)
            finally:
                sys.path.pop(0)

            n_dim, k_dim, ring_depth, n_slots, top_k = 64, 32, 2, 2, 1
            sc_stride_el = (n_dim + 7) & ~7
            expected_seq = 5
            x_host = [[((t * 17 + k * 3 + 5) % 23) - 11 for k in range(k_dim)] for t in range(n_slots)]
            w_host = [
                [[((r * 29 + n * 7 + k * 5 + 3) % 25) - 12 for k in range(k_dim)] for n in range(n_dim)]
                for r in range(ring_depth)
            ]
            scale_a_host = [0.25, 0.5]
            route_w_host = [0.75, 1.25]
            w_scales_host = [
                [0.03125 * (1 + r * 3 + (n % 7)) for n in range(sc_stride_el)]
                for r in range(ring_depth)
            ]
            slot_to_ring_host = [0, 1]
            slot_experts_host = [10, 20]
            task_resident_host = [1, 1]

            x_bytes = struct.pack(f"<{n_slots * k_dim}b", *(v for row in x_host for v in row))
            w_bytes = struct.pack(
                f"<{ring_depth * n_dim * k_dim}b",
                *(v for slot in w_host for row in slot for v in row),
            )
            sa_bytes = struct.pack(f"<{n_slots}f", *scale_a_host)
            rw_bytes = struct.pack(f"<{n_slots}f", *route_w_host)
            ws_bytes = struct.pack(f"<{ring_depth * sc_stride_el}f", *(v for slot in w_scales_host for v in slot))
            s2r_bytes = struct.pack(f"<{n_slots}i", *slot_to_ring_host)
            se_bytes = struct.pack(f"<{n_slots}i", *slot_experts_host)
            tr_bytes = struct.pack(f"<{n_slots}i", *task_resident_host)
            mb_bytes = struct.pack(f"<{ring_depth}Q", expected_seq, expected_seq)

            with cg_ffi_mod.CgRuntime(br["runtime_so"], od, device_id=0) as rt:
                stream = rt.stream_create()
                d_ring_desc = rt.alloc(576)
                d_mailbox = rt.alloc(64)
                d_x = rt.alloc(len(x_bytes))
                d_w = rt.alloc(len(w_bytes))
                d_se = rt.alloc(len(se_bytes))
                d_s2r = rt.alloc(len(s2r_bytes))
                d_tr = rt.alloc(len(tr_bytes))
                d_cstate = rt.alloc(64)
                d_clast = rt.alloc(64)
                d_sa = rt.alloc(len(sa_bytes))
                d_ws = rt.alloc(len(ws_bytes))
                d_rw = rt.alloc(len(rw_bytes))
                d_out = rt.alloc(n_slots * n_dim * 4)
                d_task_to_pos = rt.alloc(n_slots * 4)
                d_fault = rt.alloc(64)
                allocs = (
                    d_fault, d_task_to_pos, d_out, d_rw, d_ws, d_sa, d_clast, d_cstate,
                    d_tr, d_s2r, d_se, d_w, d_x, d_mailbox, d_ring_desc,
                )
                try:
                    rt.memset_zero(d_ring_desc, 576)
                    rt.memset_zero(d_cstate, 64)
                    rt.memset_zero(d_clast, 64)
                    rt.memset_zero(d_out, n_slots * n_dim * 4)
                    rt.memset_zero(d_task_to_pos, n_slots * 4)
                    rt.memset_zero(d_fault, 64)
                    # CgMoeVramRingDesc header: abi_version=1, depth=ring_depth, flags=4 (vram_mailbox), pad=0, mailbox ptr
                    rt.h2d(d_ring_desc, struct.pack("<IIIIQ", 1, ring_depth, 4, 0, d_mailbox))
                    rt.h2d(d_mailbox, mb_bytes)
                    rt.h2d(d_x, x_bytes)
                    rt.h2d(d_w, w_bytes)
                    rt.h2d(d_se, se_bytes)
                    rt.h2d(d_s2r, s2r_bytes)
                    rt.h2d(d_tr, tr_bytes)
                    rt.h2d(d_sa, sa_bytes)
                    rt.h2d(d_ws, ws_bytes)
                    rt.h2d(d_rw, rw_bytes)

                    desc = cg_ffi_mod.CgAutonomousRingDesc(
                        ring_desc=d_ring_desc,
                        vram_mailbox=d_mailbox,
                        x_i8=d_x,
                        w_ring_i8=d_w,
                        slot_experts=d_se,
                        slot_to_ring=d_s2r,
                        task_resident=d_tr,
                        cache_states=d_cstate,
                        cache_last_step=d_clast,
                        scale_a=d_sa,
                        w_scales=d_ws,
                        route_weights=d_rw,
                        out_slots=d_out,
                        d_task_to_pos=d_task_to_pos,
                        d_fault_out=d_fault,
                        n_slots=n_slots,
                        top_k=top_k,
                        n_dim=n_dim,
                        k_dim=k_dim,
                        n_cache_slots=ring_depth,
                        num_anchor_slots=0,
                        expected_seq=expected_seq,
                        poll_iters=64,
                        ring_depth=ring_depth,
                    )

                    # Fail-closed checks: invalid ring_depth, n_dim, or k_dim must return -1
                    for bad_field in ("ring_depth", "n_dim", "k_dim"):
                        bad = cg_ffi_mod.CgAutonomousRingDesc()
                        ctypes.memmove(ctypes.byref(bad), ctypes.byref(desc), ctypes.sizeof(desc))
                        setattr(bad, bad_field, 0)
                        self.assertEqual(
                            rt._lib.cg_exec_autonomous_ring_moe_stream(rt._ctx, ctypes.byref(bad), stream),
                            -1,
                            f"Expected fail-closed -1 for {bad_field}=0",
                        )

                    rt.exec_autonomous_ring_moe_stream(desc, stream)
                    rt.sync(stream)

                    fault = struct.unpack("<I", rt.d2h(d_fault, 4))[0]
                    self.assertEqual(fault, 0, f"Unexpected fault code {fault}")

                    got_out = struct.unpack(f"<{n_slots * n_dim}f", rt.d2h(d_out, n_slots * n_dim * 4))
                    for s_idx in range(n_slots):
                        r_slot = slot_to_ring_host[s_idx]
                        tok_idx = s_idx // top_k
                        for col in range(n_dim):
                            dot = sum(x_host[tok_idx][k] * w_host[r_slot][col][k] for k in range(k_dim))
                            exp = float(dot) * w_scales_host[r_slot][col] * scale_a_host[tok_idx] * route_w_host[s_idx]
                            got = got_out[s_idx * n_dim + col]
                            tol = 1e-4 * max(1.0, abs(exp))
                            self.assertLessEqual(
                                abs(got - exp), tol,
                                f"Mismatch at s={s_idx} r={r_slot} col={col}: got={got} exp={exp}",
                            )

                    # CgMoeVramRingDesc.slots[r].consumed_seq is at offset 64 + r*64 + 56
                    for r_slot in range(ring_depth):
                        consumed_seq = struct.unpack("<Q", rt.d2h(d_ring_desc + 64 + r_slot * 64 + 56, 8))[0]
                        self.assertEqual(
                            consumed_seq, expected_seq,
                            f"Ring slot {r_slot} consumed_seq={consumed_seq} != expected_seq={expected_seq}",
                        )
                finally:
                    rt.stream_destroy(stream)
                    for p in allocs:
                        rt.free(p)


if __name__ == "__main__":
    unittest.main()
