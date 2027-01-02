"""Live silicon + ThreadSanitizer regression tests for M1/M2/M4 cross-context isolation."""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from gpu_diag_lib.hygiene_scanners_parts.cross_ctx_hazards import _scan_cross_ctx_hazards
from gpu_diag_lib.ptxas_tool import nvcc_arch_flags

from ..helpers import GpuDiagTestCase

_SKILL_ROOT = Path(__file__).resolve().parents[3]
_GPU_DIAG = _SKILL_ROOT / "scripts" / "gpu_diag.py"

_NVCC = shutil.which("nvcc")
_GCC = shutil.which("gcc")
_GPP = shutil.which("g++")


def _cuda_home() -> Path | None:
    if not _NVCC:
        return None
    return Path(_NVCC).resolve().parent.parent


def _has_live_gpu() -> bool:
    if not _NVCC:
        return False
    r = subprocess.run(["nvidia-smi", "-L"], check=False, capture_output=True, text=True, timeout=10)
    return r.returncode == 0 and "GPU 0:" in r.stdout


@unittest.skipUnless(_has_live_gpu() and _GCC and _GPP, "Requires live CUDA GPU, nvcc, gcc, g++")
class CrossCtxSiliconIsolationTests(GpuDiagTestCase):
    EXEC_TIER = "gpu"

    def test_emitted_bundle_zero_ast_hits_tsan_clean_and_legacy_capture_safe(self) -> None:
        chome = _cuda_home()
        assert chome is not None
        with tempfile.TemporaryDirectory(prefix="gd_xctx_live_") as td:
            tdir = Path(td)
            bdir = tdir / "bundle"
            subprocess.run(
                [
                    sys.executable, str(_GPU_DIAG), "codegen",
                    "--profile", "llm_dense", "--rungs", "r2b_ada",
                    "--variants", "regime", "--emit-bundle", str(bdir), "--no-verify",
                ],
                check=True,
                capture_output=True,
                text=True,
                timeout=120,
            )
            subprocess.run(
                [sys.executable, str(_GPU_DIAG), "bundle-build", str(bdir), "--rung", "r2b_ada"],
                check=True,
                capture_output=True,
                text=True,
                timeout=180,
            )

            # 1. Zero cross-context AST hazards across all rendered bundle files
            bfiles = [
                p for p in sorted(bdir.rglob("*"))
                if p.is_file() and p.suffix in (".cu", ".cuh", ".c", ".h", ".hpp", ".cpp")
            ]
            viols: list[dict] = []
            counts = {"cross_ctx_hazards": 0}
            _scan_cross_ctx_hazards(bfiles, viols, counts)
            self.assertEqual(viols, [], f"Emitted bundle has cross-ctx AST hazards: {viols[:5]}")

            # 2. TSan clean on cg_launcher.cu concurrent winner cache reads/writes/clears
            launcher_cu = bdir / "common" / "cg_launcher.cu"
            syms = sorted(set(re.findall(r"&(k_r2b_[A-Za-z0-9_]+)\)", launcher_cu.read_text(encoding="utf-8"))))
            self.assertGreater(len(syms), 0)
            stubs_cpp = tdir / "stubs.cpp"
            stubs_cpp.write_text(
                'extern "C" {\n' + "\n".join(f"void {s}(void) {{}}" for s in syms) + "\n}\n",
                encoding="utf-8",
            )
            launcher_drv = tdir / "launcher_tsan.cpp"
            launcher_drv.write_text(
                r"""
#include "cg_bundle_api.h"
#include <atomic>
#include <barrier>
#include <cstdio>
#include <thread>
#include <vector>
int main() {
    const char* role = "norm_quant";
    const char* sha = cg_bundle_role_table_sha256(role);
    if (!sha) return 2;
    CgLiveGpuProfile prof{};
    prof.sm_major = 8; prof.sm_minor = 9; prof.sm_count = 34;
    prof.max_smem_per_sm = 102400; prof.max_smem_optin = 101376; prof.reserved_smem_per_cta = 1024;
    prof.max_warps_per_sm = 48; prof.max_ctas_per_sm = 24; prof.isa_op_mask = 0xFFFFFFFFu;
    const char* base_sym = nullptr;
    if (cg_bundle_select_variant_c(role, 128, 4096, 4096, &prof, &base_sym) < 0 || !base_sym) return 3;
    std::barrier bar(4);
    std::atomic<int> fails{0};
    std::vector<std::thread> ths;
    for (int t = 0; t < 4; ++t) {
        ths.emplace_back([&, t]() {
            bar.arrive_and_wait();
            for (int it = 0; it < 200; ++it) {
                char sk[64];
                std::snprintf(sk, sizeof(sk), "M%d_N4096_K4096_SM34", 1 + (it % 8));
                if (t == 0 && (it % 15 == 0)) cg_bundle_clear_autotune_cache();
                else if (t < 2) cg_bundle_set_cached_winner_for_shape(role, sha, sk, base_sym);
                else {
                    const char* out = nullptr;
                    if (cg_bundle_select_variant_c(role, 1 + (it % 8), 4096, 4096, &prof, &out) < 0 || !out) fails.fetch_add(1);
                }
            }
        });
    }
    for (auto& th : ths) th.join();
    return fails.load() == 0 ? 0 : 4;
}
""",
                encoding="utf-8",
            )
            launcher_o = tdir / "cg_launcher.o"
            launcher_bin = tdir / "launcher_tsan"
            subprocess.run(
                [
                    _GPP, "-std=c++20", "-O1", "-g", "-fsanitize=thread", "-DCG_TARGET_RUNG_R2B_ADA",
                    f"-I{bdir}", f"-I{bdir / 'common'}", f"-I{chome / 'include'}",
                    "-include", str(stubs_cpp), "-c", "-x", "c++", str(launcher_cu), "-o", str(launcher_o),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            subprocess.run(
                [
                    _GPP, "-std=c++20", "-O1", "-g", "-fsanitize=thread", f"-I{bdir / 'common'}",
                    str(launcher_o), str(launcher_drv), "-o", str(launcher_bin),
                    "-lpthread", "-lcudart", f"-L{chome / 'lib64'}",
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            env = {**os.environ, "LD_LIBRARY_PATH": f"{chome / 'lib64'}:{os.environ.get('LD_LIBRARY_PATH', '')}"}
            r_l = subprocess.run([str(launcher_bin)], check=False, env=env, capture_output=True, text=True, timeout=30)
            self.assertEqual(r_l.returncode, 0, f"cg_launcher TSan failed: {r_l.stderr}")

            # 3. Live CUDA legacy-stream capture vs concurrent cg_runtime_memset_zero / memcpy_h2d
            cap_c = tdir / "m4_legacy_cap.c"
            cap_c.write_text(
                r"""
#define _POSIX_C_SOURCE 200809L
#include "cg_runtime_loader.h"
#include <cuda.h>
#include <pthread.h>
#include <string.h>
typedef struct {
    CgRuntimeCtx* ctx; uint64_t d_buf;
    pthread_barrier_t* b0; pthread_barrier_t* b1;
    int rc_ms; int rc_h2d;
} WArg;
static void* wfn(void* vp) {
    WArg* a = (WArg*)vp;
    unsigned char h[256]; memset(h, 0x5A, sizeof(h));
    pthread_barrier_wait(a->b0);
    a->rc_ms = cg_runtime_memset_zero(a->ctx, a->d_buf + 4096, 256);
    a->rc_h2d = cg_runtime_memcpy_h2d(a->ctx, a->d_buf + 4096, h, 256);
    pthread_barrier_wait(a->b1);
    return NULL;
}
int main(int argc, char** argv) {
    CgRuntimeCtx* ctx = NULL;
    if (cg_runtime_open(0, argv[1], NULL, &ctx) != 0) return 2;
    CUdevice dev = 0; CUcontext pctx = NULL; CUstream leg = NULL;
    cuDeviceGet(&dev, 0); cuDevicePrimaryCtxRetain(&pctx, dev); cuCtxPushCurrent(pctx);
    cuStreamCreate(&leg, CU_STREAM_DEFAULT);
    uint64_t d_buf = 0; cg_runtime_alloc(ctx, 8192, &d_buf);
    pthread_barrier_t b0, b1; pthread_barrier_init(&b0, NULL, 2); pthread_barrier_init(&b1, NULL, 2);
    WArg wa = { ctx, d_buf, &b0, &b1, -1, -1 };
    pthread_t th; pthread_create(&th, NULL, wfn, &wa);
    int r0 = (int)cuStreamBeginCapture(leg, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL);
    int r1 = cg_runtime_memset_zero_async(ctx, d_buf, 256, (void*)leg);
    pthread_barrier_wait(&b0); pthread_barrier_wait(&b1);
    CUgraph gr = NULL; int r2 = (int)cuStreamEndCapture(leg, &gr);
    pthread_join(th, NULL);
    int ok = (r0 == 0 && r1 == 0 && wa.rc_ms == 0 && wa.rc_h2d == 0 && r2 == 0 && gr != NULL);
    if (gr) cuGraphDestroy(gr);
    cg_runtime_free(ctx, d_buf); cuStreamDestroy(leg);
    CUcontext pop = NULL; cuCtxPopCurrent(&pop); cuDevicePrimaryCtxRelease(dev);
    cg_runtime_close(ctx);
    return ok ? 0 : 1;
}
""",
                encoding="utf-8",
            )
            cap_bin = tdir / "m4_legacy_cap"
            subprocess.run(
                [
                    _GCC, "-std=c11", "-O2", f"-I{chome / 'include'}", f"-I{bdir / 'common'}",
                    str(bdir / "common" / "cg_runtime_loader.c"), str(cap_c),
                    "-o", str(cap_bin), "-lcuda", "-ldl", "-lpthread",
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            r_c = subprocess.run([str(cap_bin), str(bdir)], check=False, capture_output=True, text=True, timeout=30)
            self.assertEqual(r_c.returncode, 0, f"Legacy stream capture vs cg_runtime failed: {r_c.stdout} {r_c.stderr}")

    def test_live_silicon_m1_m2_m4_per_ctx_and_graph_owned_isolation(self) -> None:
        with tempfile.TemporaryDirectory(prefix="gd_xctx_m124_") as td:
            cu_p = Path(td) / "m124_live.cu"
            bin_p = Path(td) / "m124_live"
            cu_p.write_text(
                r"""
#include <cuda.h>
#include <cuda_runtime.h>
#include <atomic>
#include <barrier>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <thread>
#include <vector>

__global__ void k_write_flag(int32_t* d_ov, int32_t t0, int32_t t1, uint64_t spins) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        d_ov[0] = t0;
        uint64_t start = clock64();
        while (clock64() - start < spins) {}
        d_ov[1] = t1;
        __threadfence_system();
    }
}

struct FlagSlot { int32_t* h = nullptr; int32_t* d = nullptr; };
static std::mutex s_mu;
static FlagSlot s_shared;
static void get_buggy(int32_t** oh, int32_t** od) {
    std::lock_guard<std::mutex> lk(s_mu);
    if (!s_shared.h) {
        cudaHostAlloc(&s_shared.h, 8, cudaHostAllocMapped);
        cudaHostGetDevicePointer(&s_shared.d, s_shared.h, 0);
    }
    *oh = s_shared.h; *od = s_shared.d;
}

int main() {
    cuInit(0); cudaFree(0);
    // M1: buggy static vs safe per-stream
    auto run_m1 = [](bool buggy) -> int {
        std::barrier bar(4); std::atomic<int> clob{0};
        std::vector<std::thread> ths;
        for (int t = 0; t < 4; ++t) {
            ths.emplace_back([&, t]() {
                cudaSetDevice(0);
                cudaStream_t st; cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking);
                int32_t *h = nullptr, *d = nullptr;
                if (buggy) get_buggy(&h, &d);
                else { cudaHostAlloc(&h, 8, cudaHostAllocMapped); cudaHostGetDevicePointer(&d, h, 0); }
                for (int it = 0; it < 40; ++it) {
                    int32_t e0 = ((t + 1) << 20) | it, e1 = ((t + 1) << 20) | (it ^ 0x55AA);
                    bar.arrive_and_wait();
                    k_write_flag<<<1, 32, 0, st>>>(d, e0, e1, 150000ULL);
                    cudaStreamSynchronize(st);
                    if (h[0] != e0 || h[1] != e1) clob.fetch_add(1);
                }
                if (!buggy) cudaFreeHost(h);
                cudaStreamDestroy(st);
            });
        }
        for (auto& th : ths) th.join();
        return clob.load();
    };
    int m1_bug = run_m1(true), m1_safe = run_m1(false);

    // M4: graph-owned buffers concurrent replay
    cudaStream_t st[2]; cudaGraph_t g[2]; cudaGraphExec_t ge[2];
    int32_t *h[2], *d[2];
    for (int i = 0; i < 2; ++i) {
        cudaStreamCreateWithFlags(&st[i], cudaStreamNonBlocking);
        cudaHostAlloc(&h[i], 8, cudaHostAllocMapped);
        cudaHostGetDevicePointer(&d[i], h[i], 0);
        cudaStreamBeginCapture(st[i], cudaStreamCaptureModeThreadLocal);
        k_write_flag<<<1, 32, 0, st[i]>>>(d[i], (i + 1) << 24 | 0x111, (i + 1) << 24 | 0x222, 150000ULL);
        cudaStreamEndCapture(st[i], &g[i]);
        cudaGraphInstantiate(&ge[i], g[i], 0);
        cudaGraphDestroy(g[i]);
    }
    std::barrier bar2(2); std::atomic<int> m4_err{0};
    std::thread g0([&]() {
        cudaSetDevice(0);
        for (int it = 0; it < 30; ++it) {
            bar2.arrive_and_wait(); cudaGraphLaunch(ge[0], st[0]); cudaStreamSynchronize(st[0]);
            if (h[0][0] != ((1 << 24) | 0x111) || h[0][1] != ((1 << 24) | 0x222)) m4_err.fetch_add(1);
        }
    });
    std::thread g1([&]() {
        cudaSetDevice(0);
        for (int it = 0; it < 30; ++it) {
            bar2.arrive_and_wait(); cudaGraphLaunch(ge[1], st[1]); cudaStreamSynchronize(st[1]);
            if (h[1][0] != ((2 << 24) | 0x111) || h[1][1] != ((2 << 24) | 0x222)) m4_err.fetch_add(1);
        }
    });
    g0.join(); g1.join();
    for (int i = 0; i < 2; ++i) { cudaGraphExecDestroy(ge[i]); cudaFreeHost(h[i]); cudaStreamDestroy(st[i]); }
    if (s_shared.h) cudaFreeHost(s_shared.h);
    std::printf("M1_BUG=%d M1_SAFE=%d M4_SAFE=%d\n", m1_bug, m1_safe, m4_err.load());
    return (m1_bug > 0 && m1_safe == 0 && m4_err.load() == 0) ? 0 : 1;
}
""",
                encoding="utf-8",
            )
            subprocess.run(
                [_NVCC, "-std=c++20", "-O2", *nvcc_arch_flags("sm_89"), str(cu_p), "-o", str(bin_p), "-lcuda", "-lpthread"],
                check=True,
                capture_output=True,
                text=True,
            )
            r = subprocess.run([str(bin_p)], check=False, capture_output=True, text=True, timeout=60)
            self.assertEqual(r.returncode, 0, f"M1/M4 live isolation failed: {r.stdout} {r.stderr}")


if __name__ == "__main__":
    unittest.main()
