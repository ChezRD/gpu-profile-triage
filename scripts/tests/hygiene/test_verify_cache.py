"""Unit tests for cross-process CPU slot semaphore and content-addressed verify cache."""
from __future__ import annotations

import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

SKILL_DIR = Path(__file__).resolve().parents[3]
SCRIPTS_DIR = SKILL_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from gpu_diag_lib.verify_cache import (  # noqa: E402
    acquire_cpu_slot,
    build_verify_cache_key,
    hash_cuda_tu_closure,
    read_verify_cache,
    write_verify_cache,
)


class VerifyCacheAndCpuSlotTests(unittest.TestCase):
    def test_01_flock_cpu_slot_enforces_hard_cap(self) -> None:
        prev = os.environ.get("GPU_TRIAGE_MAX_CONCURRENT_EXEC")
        prev_dir = os.environ.get("GPU_TRIAGE_CPU_SLOTS_DIR")
        with tempfile.TemporaryDirectory(prefix="vc_slots_") as td:
            os.environ["GPU_TRIAGE_MAX_CONCURRENT_EXEC"] = "2"
            os.environ["GPU_TRIAGE_CPU_SLOTS_DIR"] = td
            try:
                active = 0
                max_seen = 0
                lock = threading.Lock()

                def _work() -> None:
                    nonlocal active, max_seen
                    with acquire_cpu_slot():
                        with lock:
                            active += 1
                            max_seen = max(max_seen, active)
                        time.sleep(0.06)
                        with lock:
                            active -= 1

                threads = [threading.Thread(target=_work) for _ in range(6)]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join()
                self.assertEqual(max_seen, 2)
            finally:
                if prev is None:
                    os.environ.pop("GPU_TRIAGE_MAX_CONCURRENT_EXEC", None)
                else:
                    os.environ["GPU_TRIAGE_MAX_CONCURRENT_EXEC"] = prev
                if prev_dir is None:
                    os.environ.pop("GPU_TRIAGE_CPU_SLOTS_DIR", None)
                else:
                    os.environ["GPU_TRIAGE_CPU_SLOTS_DIR"] = prev_dir

    def test_02_tu_closure_hash_invalidates_on_header_edit_and_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory(prefix="vc_ut_") as td:
            p = Path(td)
            hdr = p / "defs.cuh"
            cu = p / "kernel.cu"
            hdr.write_text("#define TILE_K 32\n", encoding="utf-8")
            cu.write_text('#include "defs.cuh"\n__global__ void k(int* a) { a[0] = TILE_K; }\n', encoding="utf-8")
            h1 = hash_cuda_tu_closure(cu, [p])
            self.assertIsNotNone(h1)

            hdr.write_text("#define TILE_K 64\n", encoding="utf-8")
            h2 = hash_cuda_tu_closure(cu, [p])
            self.assertIsNotNone(h2)
            self.assertNotEqual(h1, h2)

            bad = p / "missing_inc.cu"
            bad.write_text('#include "does_not_exist.cuh"\n', encoding="utf-8")
            self.assertIsNone(hash_cuda_tu_closure(bad, [p]))

            # Identical TU isolated in two different temp dirs with rewritten absolute #include paths must match!
            dir_a = p / "tmp_a"
            dir_b = p / "tmp_b"
            dir_a.mkdir()
            dir_b.mkdir()
            (dir_a / "shared.cuh").write_text("#define X 7\n", encoding="utf-8")
            (dir_b / "shared.cuh").write_text("#define X 7\n", encoding="utf-8")
            cu_a = dir_a / "iso.cu"
            cu_b = dir_b / "iso.cu"
            cu_a.write_text(f'#include "{(dir_a / "shared.cuh").as_posix()}"\n__global__ void k(int* p){{p[0]=X;}}\n', encoding="utf-8")
            cu_b.write_text(f'#include "{(dir_b / "shared.cuh").as_posix()}"\n__global__ void k(int* p){{p[0]=X;}}\n', encoding="utf-8")
            self.assertEqual(hash_cuda_tu_closure(cu_a, [dir_a]), hash_cuda_tu_closure(cu_b, [dir_b]))

    def test_03_disk_cache_roundtrip_and_opt_out(self) -> None:
        key = build_verify_cache_key("unit_probe", {"ts": time.time_ns(), "pid": os.getpid()})
        payload = {"kind": "probe", "passed": True, "rows": [{"regs": 64}]}
        write_verify_cache(key, payload)
        got = read_verify_cache(key)
        self.assertEqual(got, payload)

        prev = os.environ.get("GPU_TRIAGE_VERIFY_CACHE")
        os.environ["GPU_TRIAGE_VERIFY_CACHE"] = "0"
        try:
            self.assertIsNone(read_verify_cache(key))
        finally:
            if prev is None:
                os.environ.pop("GPU_TRIAGE_VERIFY_CACHE", None)
            else:
                os.environ["GPU_TRIAGE_VERIFY_CACHE"] = prev

    def test_04_unbound_dim_params_hint_triggers_only_when_dims_missing(self) -> None:
        from gpu_diag_lib.faial_tool_parts import build_unbound_dim_params_hint

        meta = {"kernel_params": ["d_out", "n_q_heads", "n_kv_heads", "head_dim", "m_dim"]}
        note, cmd = build_unbound_dim_params_hint(
            ast_meta=meta,
            tool_args=["-b", "128"],
            target=Path("/tmp/k.cu"),
            block_dim=128,
            kernel=None,
            stage_label="DRF",
            reason="Z3 can assign 0",
        )
        self.assertIsNotNone(note)
        self.assertIn("UNBOUND_DIM_PARAMS_HINT", note or "")
        self.assertIn("-p n_q_heads=8", cmd or "")
        self.assertIn("-p m_dim=256", cmd or "")

        note_bound, cmd_bound = build_unbound_dim_params_hint(
            ast_meta=meta,
            tool_args=["-p", "n_q_heads=8", "-p", "n_kv_heads=2", "-p", "head_dim=128", "-p", "m_dim=256"],
            target=Path("/tmp/k.cu"),
            block_dim=128,
            kernel=None,
            stage_label="DRF",
            reason="Z3 can assign 0",
        )
        self.assertIsNone(note_bound)
        self.assertIsNone(cmd_bound)


if __name__ == "__main__":
    unittest.main()
