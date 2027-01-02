"""Tests for modular `codegen_bundle_gate` split, thread-local `cg_last_error_str`, and BMMA ISA mask invariants."""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
import unittest
from pathlib import Path

SKILL_DIR = Path(__file__).resolve().parents[3]
SCRIPTS_DIR = SKILL_DIR / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from gpu_diag_lib import codegen_bundle_gate  # noqa: E402
from gpu_diag_lib.codegen_bundle_api import render_cg_bundle_api_h  # noqa: E402
from gpu_diag_lib.codegen_regime_basis import isa_features_to_mask  # noqa: E402
from gpu_diag_lib.codegen_runtime_api import (  # noqa: E402
    render_cg_runtime_loader_c,
    render_cg_runtime_loader_h,
)

_EXPECTED_GATE_PARTS = (
    "__init__.py",
    "graph_checks.py",
    "c11_abi_checks.py",
    "fatbin_checks.py",
)

_EXPECTED_GATE_EXPORTS = (
    "verify_bundle",
    "extract_global_c_abi",
    "compute_abi_sha256",
    "_AUX_ORPHAN_ROLES_EXEMPT",
    "_check_bundle_edge_contracts",
    "_check_c11_param_bindings",
    "_extract_elf_exported_symbols",
)

_PTHREAD_PROBE_C = r"""
#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif
#include "cg_runtime_loader.h"

#include <pthread.h>
#include <stdio.h>
#include <string.h>

typedef struct ProbeShared {
    pthread_barrier_t barrier;
    int rc[2];
} ProbeShared;

typedef struct ThreadArg {
    ProbeShared* sh;
    int tid;
    int pad0;
} ThreadArg;

static int fail_msg(int tid, const char* step, const char* got) {
    fprintf(stderr, "FAIL tid=%d step=%s got='%s'\n", tid, step, got ? got : "(null)");
    return 1;
}

static void* worker_fn(void* raw) {
    ThreadArg* arg = (ThreadArg*)raw;
    ProbeShared* sh = arg->sh;
    int tid = arg->tid;
    CgRuntimeCtx* ctx = NULL;
    const char* sym = NULL;

    /* Fresh thread starts with empty error string. */
    const char* init_err = cg_last_error_str(NULL);
    if (init_err == NULL || init_err[0] != '\0') {
        sh->rc[tid] = fail_msg(tid, "initial_empty", init_err);
        pthread_barrier_wait(&sh->barrier);
        pthread_barrier_wait(&sh->barrier);
        pthread_barrier_wait(&sh->barrier);
        pthread_barrier_wait(&sh->barrier);
        return NULL;
    }

    /* Phase 1: distinct cg_runtime_open errors held across barrier. */
    if (tid == 0) {
        int32_t r = cg_runtime_open(-7, "/tmp/missing_bundle_alpha", NULL, &ctx);
        const char* e = cg_last_error_str(ctx);
        if (r >= 0 || e == NULL || strstr(e, "device_id") == NULL || strstr(e, "-7") == NULL) {
            sh->rc[tid] = fail_msg(tid, "open_neg_dev", e);
        }
    }
    pthread_barrier_wait(&sh->barrier);
    if (tid == 1) {
        int32_t r = cg_runtime_open(0, NULL, NULL, &ctx);
        const char* e = cg_last_error_str(ctx);
        if (r >= 0 || e == NULL || strstr(e, "bundle_dir") == NULL) {
            sh->rc[tid] = fail_msg(tid, "open_null_dir", e);
        }
    }
    pthread_barrier_wait(&sh->barrier);

    /* If g_cg_last_err lacks _Thread_local, tid=0 now sees tid=1's bundle_dir error. */
    const char* e_open = cg_last_error_str(NULL);
    if (tid == 0) {
        if (strstr(e_open, "device_id") == NULL || strstr(e_open, "-7") == NULL ||
            strstr(e_open, "bundle_dir") != NULL) {
            sh->rc[tid] = fail_msg(tid, "open_isolation_t0", e_open);
        }
    } else {
        if (strstr(e_open, "bundle_dir") == NULL || strstr(e_open, "device_id") != NULL) {
            sh->rc[tid] = fail_msg(tid, "open_isolation_t1", e_open);
        }
    }
    pthread_barrier_wait(&sh->barrier);

    /* Phase 2: distinct cg_runtime_select_variant errors held across barrier. */
    if (tid == 0) {
        int32_t r = cg_runtime_select_variant(NULL, "role_alpha", 1, 16, 16, &sym);
        const char* e = cg_last_error_str(NULL);
        if (r >= 0 || e == NULL || strstr(e, "select_variant") == NULL || strstr(e, "role_alpha") == NULL) {
            sh->rc[tid] = fail_msg(tid, "select_alpha", e);
        }
    } else {
        int32_t r = cg_runtime_select_variant(NULL, "role_beta", 1, 16, 16, NULL);
        const char* e = cg_last_error_str(NULL);
        if (r >= 0 || e == NULL || strstr(e, "select_variant") == NULL || strstr(e, "role_beta") == NULL) {
            sh->rc[tid] = fail_msg(tid, "select_beta", e);
        }
    }
    pthread_barrier_wait(&sh->barrier);

    const char* e_sel = cg_last_error_str(NULL);
    if (tid == 0) {
        if (strstr(e_sel, "role_alpha") == NULL || strstr(e_sel, "role_beta") != NULL) {
            sh->rc[tid] = fail_msg(tid, "select_isolation_t0", e_sel);
        }
    } else {
        if (strstr(e_sel, "role_beta") == NULL || strstr(e_sel, "role_alpha") != NULL) {
            sh->rc[tid] = fail_msg(tid, "select_isolation_t1", e_sel);
        }
    }

    /* Phase 3: remaining covered API error diagnostics are non-empty and contextual. */
    if (tid == 0) {
        int32_t r_launch = cg_runtime_launch_role(NULL, "proj", "sym", 0u, 1u, 1u, 0u, NULL, NULL);
        const char* e_launch = cg_last_error_str(NULL);
        if (r_launch >= 0 || e_launch == NULL || strstr(e_launch, "launch_role") == NULL) {
            sh->rc[tid] = fail_msg(tid, "launch_role_null", e_launch);
        }
        int32_t r_load = cg_runtime_load_autotune_cache(NULL, "/tmp/no_such_cache.json");
        const char* e_load = cg_last_error_str(NULL);
        if (r_load >= 0 || e_load == NULL || strstr(e_load, "load_autotune_cache") == NULL) {
            sh->rc[tid] = fail_msg(tid, "load_cache_null", e_load);
        }
        int32_t r_set = cg_runtime_set_cached_winner_for_shape(NULL, "proj", "sha", "sk", "sym");
        const char* e_set = cg_last_error_str(NULL);
        if (r_set >= 0 || e_set == NULL || strstr(e_set, "set_cached_winner_for_shape") == NULL) {
            sh->rc[tid] = fail_msg(tid, "set_winner_null", e_set);
        }
    }
    return NULL;
}

int main(void) {
    ProbeShared sh;
    memset(&sh, 0, sizeof(sh));
    if (pthread_barrier_init(&sh.barrier, NULL, 2u) != 0) return 2;
    ThreadArg a0 = { &sh, 0, 0 };
    ThreadArg a1 = { &sh, 1, 0 };
    pthread_t t0, t1;
    if (pthread_create(&t0, NULL, worker_fn, &a0) != 0) return 3;
    if (pthread_create(&t1, NULL, worker_fn, &a1) != 0) return 4;
    pthread_join(t0, NULL);
    pthread_join(t1, NULL);
    pthread_barrier_destroy(&sh.barrier);
    if (sh.rc[0] != 0 || sh.rc[1] != 0) return 1;
    puts("LAST_ERROR_PTHREAD_ISOLATION: PASS");
    return 0;
}
"""


def _write_minimal_runtime_sources(out_dir: Path) -> tuple[Path, Path, Path]:
    api_h = out_dir / "cg_bundle_api.h"
    rt_h = out_dir / "cg_runtime_loader.h"
    rt_c = out_dir / "cg_runtime_loader.c"
    api_h.write_text(render_cg_bundle_api_h(), encoding="utf-8")
    rt_h.write_text(render_cg_runtime_loader_h(), encoding="utf-8")
    rt_c.write_text(
        render_cg_runtime_loader_c(emitted_rungs=[], rung_meta={}),
        encoding="utf-8",
    )
    return api_h, rt_h, rt_c


class RuntimeLastErrorAndGateSplitTests(unittest.TestCase):
    def test_gate_facade_and_parts_loc_ceilings(self) -> None:
        lib_dir = SKILL_DIR / "scripts" / "gpu_diag_lib"
        facade = lib_dir / "codegen_bundle_gate.py"
        parts_dir = lib_dir / "codegen_bundle_gate_parts"
        self.assertTrue(facade.is_file(), f"Missing facade: {facade}")
        facade_loc = len(facade.read_text(encoding="utf-8").splitlines())
        self.assertLessEqual(facade_loc, 600, f"codegen_bundle_gate.py is {facade_loc} LOC (> 600)")

        self.assertTrue(parts_dir.is_dir(), f"Missing package directory: {parts_dir}")
        for fname in _EXPECTED_GATE_PARTS:
            part_p = parts_dir / fname
            self.assertTrue(part_p.is_file(), f"Missing gate part module: {part_p}")
            loc = len(part_p.read_text(encoding="utf-8").splitlines())
            self.assertLess(loc, 1100, f"{part_p.name} is {loc} LOC (>= 1100)")

    def test_gate_facade_reexports_required_symbols(self) -> None:
        for sym in _EXPECTED_GATE_EXPORTS:
            self.assertTrue(
                hasattr(codegen_bundle_gate, sym),
                f"Symbol `{sym}` is not re-exported from gpu_diag_lib.codegen_bundle_gate",
            )
        self.assertEqual(
            codegen_bundle_gate._AUX_ORPHAN_ROLES_EXEMPT,
            frozenset({"proj_s8_tiled", "proj_nvfp4_qmma"}),
        )
        for fn_name in (
            "verify_bundle",
            "extract_global_c_abi",
            "compute_abi_sha256",
            "_check_bundle_edge_contracts",
            "_check_c11_param_bindings",
            "_extract_elf_exported_symbols",
        ):
            self.assertTrue(callable(getattr(codegen_bundle_gate, fn_name)), f"{fn_name} must be callable")

    def test_runtime_loader_headers_and_source_compile_strict(self) -> None:
        cc = shutil.which("cc")
        cxx = shutil.which("c++")
        if not cc or not cxx:
            self.skipTest("requires cc and c++ compilers")

        with tempfile.TemporaryDirectory(prefix="cg_rt_strict_") as td:
            td_p = Path(td)
            _, rt_h, rt_c = _write_minimal_runtime_sources(td_p)

            rt_h_txt = rt_h.read_text(encoding="utf-8")
            rt_c_txt = rt_c.read_text(encoding="utf-8")
            self.assertIn("const char* cg_last_error_str(const CgRuntimeCtx* ctx);", rt_h_txt)
            self.assertRegex(
                rt_c_txt,
                r'static\s+_Thread_local\s+char\s+g_cg_last_err\s*\[\s*512\s*\]\s*=\s*""\s*;',
            )
            # Ensure no non-const file-scope mutable globals sneak in.
            for lineno, line in enumerate(rt_c_txt.splitlines(), 1):
                if re.match(r"^static\s+", line) and "const " not in line and "(" not in line and "_Thread_local" not in line:
                    self.fail(f"Unexpected non-thread-local mutable global at cg_runtime_loader.c:{lineno}: {line}")

            c_hdr = subprocess.run(
                [cc, "-std=c11", "-Wall", "-Wextra", "-Werror", "-Wpadded", "-fsyntax-only", f"-I{td_p}", str(rt_h)],
                text=True, capture_output=True, check=False,
            )
            self.assertEqual(c_hdr.returncode, 0, f"C11 header check failed:\n{c_hdr.stderr}")

            cpp_hdr = subprocess.run(
                [cxx, "-std=c++20", "-Wall", "-Wextra", "-Werror", "-Wpadded", "-x", "c++", "-fsyntax-only", f"-I{td_p}", str(rt_h)],
                text=True, capture_output=True, check=False,
            )
            self.assertEqual(cpp_hdr.returncode, 0, f"C++20 header check failed:\n{cpp_hdr.stderr}")

            obj_p = td_p / "cg_runtime_loader.o"
            c_src = subprocess.run(
                [cc, "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", "-Wpadded", "-pthread", "-c", f"-I{td_p}", str(rt_c), "-o", str(obj_p)],
                text=True, capture_output=True, check=False,
            )
            self.assertEqual(c_src.returncode, 0, f"C11 source compile failed:\n{c_src.stderr}")

    def test_last_error_thread_local_pthread_isolation(self) -> None:
        cc = shutil.which("cc")
        if not cc:
            self.skipTest("requires cc compiler")

        with tempfile.TemporaryDirectory(prefix="cg_rt_pthread_") as td:
            td_p = Path(td)
            _, _, rt_c = _write_minimal_runtime_sources(td_p)
            probe_c = td_p / "pthread_probe.c"
            probe_exe = td_p / "pthread_probe"
            probe_c.write_text(_PTHREAD_PROBE_C, encoding="utf-8")

            comp = subprocess.run(
                [
                    cc, "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror", "-Wpadded", "-pthread",
                    f"-I{td_p}", str(probe_c), str(rt_c), "-ldl", "-pthread", "-o", str(probe_exe),
                ],
                text=True, capture_output=True, check=False,
            )
            self.assertEqual(comp.returncode, 0, f"pthread probe compile failed:\n{comp.stderr}")

            run = subprocess.run(
                [str(probe_exe)],
                text=True, capture_output=True, check=False,
                env={**os.environ},
            )
            self.assertEqual(run.returncode, 0, f"pthread probe failed:\nstdout={run.stdout}\nstderr={run.stderr}")
            self.assertIn("LAST_ERROR_PTHREAD_ISOLATION: PASS", run.stdout)

    def test_rungs_bmma_isa_mask_invariant(self) -> None:
        rungs_path = SKILL_DIR / "config" / "cuda" / "rungs.toml"
        data = tomllib.loads(rungs_path.read_text(encoding="utf-8"))
        rungs = data["rungs"]
        bits = data["isa_feature_bits"]
        xor_bit = 1 << int(bits["bmma_xor"])
        and_bit = 1 << int(bits["bmma_and"])

        hopper_feats = list(rungs["r3_hopper"]["supported_isa_features"])
        self.assertIn("bmma_and", hopper_feats)
        self.assertNotIn("bmma_xor", hopper_feats)
        hopper_mask = isa_features_to_mask(hopper_feats)
        self.assertNotEqual(hopper_mask & and_bit, 0)
        self.assertEqual(hopper_mask & xor_bit, 0)

        for bw_rung in ("r4_bw_dc", "r5_bw_rtx"):
            bw_feats = list(rungs[bw_rung]["supported_isa_features"])
            self.assertNotIn("bmma_xor", bw_feats, f"{bw_rung} must not advertise bmma_xor")
            self.assertNotIn("bmma_and", bw_feats, f"{bw_rung} must not advertise bmma_and")
            bw_mask = isa_features_to_mask(bw_feats)
            self.assertEqual(bw_mask & xor_bit, 0)
            self.assertEqual(bw_mask & and_bit, 0)

        turing_feats = list(rungs["r1_turing"]["supported_isa_features"])
        self.assertIn("bmma_xor", turing_feats)
        self.assertNotIn("bmma_and", turing_feats)

        for amp_rung in ("r2_ampere_dc", "r2_ampere", "r2b_ada"):
            amp_feats = list(rungs[amp_rung]["supported_isa_features"])
            self.assertIn("bmma_xor", amp_feats, f"{amp_rung} must advertise bmma_xor")
            self.assertIn("bmma_and", amp_feats, f"{amp_rung} must advertise bmma_and")


if __name__ == "__main__":
    unittest.main()
