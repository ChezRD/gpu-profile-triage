"""Unit tests for cross-context / cross-stream / CUDA-Graph AST guards, triage/gate wiring, and M3 autotune cache."""
from __future__ import annotations

import json
import multiprocessing
import tempfile
import unittest
from pathlib import Path

from gpu_diag_lib.audit_tool import audit_binary_and_sources
from gpu_diag_lib.codegen_autotune import _load_cache, _merge_and_save_cache_locked
from gpu_diag_lib.coverage_gate import check_coverage
from gpu_diag_lib.hygiene_scanners_parts.cross_ctx_hazards import _scan_cross_ctx_hazards
from gpu_diag_lib.hygiene_tool import run_hygiene
from gpu_diag_lib.proof_packet import build_proof_packet
from gpu_diag_lib.triage_manifest import build_manifest

from ..helpers import GpuDiagTestCase

_SKILL_ROOT = Path(__file__).resolve().parents[3]


def _m3_cache_worker(pid_idx: int, cpath_str: str, n_iters: int, bar: object, err_q: object) -> None:
    cpath = Path(cpath_str)
    bar.wait()  # type: ignore[attr-defined]
    for it in range(n_iters):
        try:
            key = f"r2b_ada::role_{pid_idx}::sha_test::M{it}"
            _merge_and_save_cache_locked(cpath, {key: {"winner_symbol": f"w_{pid_idx}_{it}"}}, [])
        except Exception as exc:  # pragma: no cover
            err_q.put(repr(exc))  # type: ignore[attr-defined]


class CrossCtxAstGuardsAndTriageTests(GpuDiagTestCase):
    EXEC_TIER = "unit"

    def _scan_snippet(self, filename: str, code: str) -> list[dict]:
        with tempfile.TemporaryDirectory(prefix="gd_xctx_") as td:
            p = Path(td) / filename
            p.write_text(code, encoding="utf-8")
            viols: list[dict] = []
            counts = {"cross_ctx_hazards": 0}
            _scan_cross_ctx_hazards([p], viols, counts)
            return viols

    def test_mem06_and_ctx01_catch_flat_kv_short_lock_static_mapped_flag(self) -> None:
        buggy = r"""
#include <cuda_runtime.h>
#include <mutex>
struct HostFlag { int32_t* h_ov; int32_t* d_ov; };
static std::mutex s_ov_mu;
static HostFlag s_flags[16];
void flat_kv_get_pinned_overflow(int dev, int32_t** out_h, int32_t** out_d) {
    std::lock_guard<std::mutex> lk(s_ov_mu);
    if (!s_flags[dev].h_ov) {
        cudaHostAlloc(&s_flags[dev].h_ov, 8, cudaHostAllocMapped);
        cudaHostGetDevicePointer(&s_flags[dev].d_ov, s_flags[dev].h_ov, 0);
    }
    *out_h = s_flags[dev].h_ov;
    *out_d = s_flags[dev].d_ov;
}
"""
        viols = self._scan_snippet("flat_kv_pool.cu", buggy)
        rules = {v["rule"] for v in viols}
        self.assertIn("MEM-06_STATIC_SHARED_MUTABLE_GPU_OR_PINNED_BUF", rules)
        self.assertIn("CTX-01_SHORT_LOCK_SHARED_ASYNC_HANDLE", rules)

    def test_mem06_catches_mutable_device_global_and_exempts_static_const_lut(self) -> None:
        code = r"""
#include <cstdint>
__device__ uint32_t g_shared_counter = 0u;
static const int32_t k_lut[4] = {1, 2, 3, 4};
static _Thread_local char g_last_err[64] = "";
__global__ void k_inc() { if (threadIdx.x == 0) atomicAdd(&g_shared_counter, 1u); }
"""
        viols = self._scan_snippet("dev_global.cu", code)
        self.assertEqual(len(viols), 1)
        self.assertEqual(viols[0]["rule"], "MEM-06_STATIC_SHARED_MUTABLE_GPU_OR_PINNED_BUF")
        self.assertIn("g_shared_counter", viols[0]["snippet"])

    def test_safe_raii_lease_pool_and_per_ctx_have_zero_fp(self) -> None:
        safe = r"""
#include <cuda_runtime.h>
#include <mutex>
#include <vector>
struct Slot { int32_t* h_ptr; int32_t* d_ptr; };
struct FlagLeasePool {
    std::mutex mu;
    std::vector<Slot> free_list;
    struct Lease {
        FlagLeasePool* owner;
        Slot slot;
        ~Lease() {
            std::lock_guard<std::mutex> lk(owner->mu);
            owner->free_list.push_back(slot);
        }
    };
    Lease acquire() {
        std::lock_guard<std::mutex> lk(mu);
        if (!free_list.empty()) {
            Slot s = free_list.back();
            free_list.pop_back();
            return Lease{this, s};
        }
        Slot s{};
        cudaHostAlloc(&s.h_ptr, 8, cudaHostAllocMapped);
        cudaHostGetDevicePointer(&s.d_ptr, s.h_ptr, 0);
        return Lease{this, s};
    }
};
"""
        viols = self._scan_snippet("safe_pool.cu", safe)
        self.assertEqual(viols, [])

    def test_ctx02_catches_unguarded_global_host_cache_and_allows_mutex_guarded(self) -> None:
        buggy = r"""
#include <string>
#include <vector>
namespace {
static std::vector<std::string> g_cache;
}
extern "C" void add_winner(const char* s) {
    g_cache.push_back(s);
}
extern "C" void clear_winners(void) {
    g_cache.clear();
}
"""
        viols_bad = self._scan_snippet("launcher_bad.cu", buggy)
        self.assertEqual(len(viols_bad), 2)
        self.assertTrue(all(v["rule"] == "CTX-02_UNGUARDED_GLOBAL_HOST_CACHE" for v in viols_bad))

        safe = r"""
#include <mutex>
#include <string>
#include <vector>
namespace {
static std::mutex g_cache_mu;
static std::vector<std::string> g_cache;
}
extern "C" void add_winner(const char* s) {
    std::lock_guard<std::mutex> lk(g_cache_mu);
    g_cache.push_back(s);
}
extern "C" void clear_winners(void) {
    std::lock_guard<std::mutex> lk(g_cache_mu);
    g_cache.clear();
}
"""
        self.assertEqual(self._scan_snippet("launcher_safe.cu", safe), [])

    def test_ctx03_catches_graph_captured_leased_ptr_and_allows_graph_owned(self) -> None:
        buggy = r"""
#include <cuda_runtime.h>
__global__ void k_flag(int32_t* d_ptr) { if (threadIdx.x == 0) *d_ptr = 1; }
void capture_buggy(cudaStream_t st, cudaGraph_t* g, cudaGraphExec_t* ge, auto& pool) {
    int32_t* d_ptr = nullptr;
    {
        auto lease = pool.acquire();
        d_ptr = lease.slot.d_ptr;
        cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal);
        k_flag<<<1, 32, 0, st>>>(d_ptr);
        cudaStreamEndCapture(st, g);
        cudaGraphInstantiate(ge, *g, 0);
    }
    cudaGraphLaunch(*ge, st);
    cudaGraphExecDestroy(*ge);
}
"""
        viols_bad = self._scan_snippet("graph_bad.cu", buggy)
        rules_bad = {v["rule"] for v in viols_bad}
        self.assertIn("CTX-03_GRAPH_CAPTURE_LEASED_PTR_ALIAS", rules_bad)

        safe = r"""
#include <cuda_runtime.h>
__global__ void k_flag(int32_t* d_ptr) { if (threadIdx.x == 0) *d_ptr = 1; }
void capture_safe(cudaStream_t st, int32_t* graph_owned_d, cudaGraph_t* g, cudaGraphExec_t* ge) {
    cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal);
    k_flag<<<1, 32, 0, st>>>(graph_owned_d);
    cudaStreamEndCapture(st, g);
    cudaGraphInstantiate(ge, *g, 0);
    cudaGraphLaunch(*ge, st);
    cudaGraphExecDestroy(*ge);
}
"""
        self.assertEqual(self._scan_snippet("graph_safe.cu", safe), [])

    def test_ctx04_catches_default_stream_in_stream_aware_runtime_and_allows_aux_stream(self) -> None:
        buggy = r"""
#include <cuda.h>
void init_rt(CUstream* st) { cuStreamCreate(st, CU_STREAM_NON_BLOCKING); }
CUresult bad_copy(CUdeviceptr dst, const void* src, size_t n) {
    CUresult rc = cuMemcpyHtoD(dst, src, n);
    if (rc == CUDA_SUCCESS) rc = cuStreamSynchronize(NULL);
    return rc;
}
"""
        viols_bad = self._scan_snippet("rt_bad.c", buggy)
        self.assertEqual(len(viols_bad), 2)
        self.assertTrue(all(v["rule"] == "CTX-04_DEFAULT_STREAM_CROSS_CTX_HAZARD" for v in viols_bad))

        safe = r"""
#include <cuda.h>
void init_rt(CUstream* st) { cuStreamCreate(st, CU_STREAM_NON_BLOCKING); }
CUresult good_copy(CUstream aux_st, CUdeviceptr dst, const void* src, size_t n) {
    CUresult rc = cuMemcpyHtoDAsync(dst, src, n, aux_st);
    if (rc == CUDA_SUCCESS) rc = cuStreamSynchronize(aux_st);
    return rc;
}
CUresult explicit_sync(CUstream stream) {
    return (stream != NULL) ? cuStreamSynchronize(stream) : cuCtxSynchronize();
}
"""
        self.assertEqual(self._scan_snippet("rt_safe.c", safe), [])

    def test_sync18_catches_gpu_scope_on_mapped_host_and_allows_sys_scope(self) -> None:
        buggy = r"""
#include <cuda_runtime.h>
#include <cstdint>
__global__ void k_pub_bad(uint32_t* flag, uint32_t seq) {
    if (threadIdx.x == 0) {
        asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(flag), "r"(seq) : "memory");
    }
}
void setup_mapped(uint32_t** h_flag, uint32_t** d_flag) {
    cudaHostAlloc(h_flag, 4, cudaHostAllocMapped);
    cudaHostGetDevicePointer(d_flag, *h_flag, 0);
}
"""
        viols_bad = self._scan_snippet("scope_bad.cu", buggy)
        self.assertEqual(len(viols_bad), 1)
        self.assertEqual(viols_bad[0]["rule"], "SYNC-18_MAPPED_HOST_GPU_SCOPE_ATOMIC")

        safe = r"""
#include <cuda_runtime.h>
#include <cstdint>
__global__ void k_pub_good(uint32_t* flag, uint32_t seq) {
    if (threadIdx.x == 0) {
        __threadfence_system();
        asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(flag), "r"(seq) : "memory");
    }
}
void setup_mapped(uint32_t** h_flag, uint32_t** d_flag) {
    cudaHostAlloc(h_flag, 4, cudaHostAllocMapped);
    cudaHostGetDevicePointer(d_flag, *h_flag, 0);
}
"""
        self.assertEqual(self._scan_snippet("scope_safe.cu", safe), [])

    def test_zero_false_positives_across_all_cuda_skeleton_templates(self) -> None:
        cuhs = sorted((_SKILL_ROOT / "templates" / "backends" / "cuda").rglob("*.cuh"))
        self.assertGreaterEqual(len(cuhs), 40)
        viols: list[dict] = []
        counts = {"cross_ctx_hazards": 0}
        _scan_cross_ctx_hazards(cuhs, viols, counts)
        self.assertEqual(viols, [], f"Unexpected cross-ctx FP in CUDA templates: {viols[:5]}")

    def test_audit_triage_coverage_gate_and_proof_packet_fail_closed(self) -> None:
        buggy = r"""
#include <cuda_runtime.h>
#include <mutex>
struct HostFlag { int32_t* h_ov; int32_t* d_ov; };
static std::mutex s_mu;
static HostFlag s_flags[8];
void get_ov(int dev, int32_t** oh, int32_t** od) {
    std::lock_guard<std::mutex> lk(s_mu);
    if (!s_flags[dev].h_ov) {
        cudaHostAlloc(&s_flags[dev].h_ov, 8, cudaHostAllocMapped);
        cudaHostGetDevicePointer(&s_flags[dev].d_ov, s_flags[dev].h_ov, 0);
    }
    *oh = s_flags[dev].h_ov;
    *od = s_flags[dev].d_ov;
}
"""
        with tempfile.TemporaryDirectory(prefix="gd_xctx_pipe_") as td:
            tdir = Path(td)
            cu_p = tdir / "runtime_ov.cu"
            cu_p.write_text(buggy, encoding="utf-8")

            # 1. hygiene fails closed
            hyg = run_hygiene([cu_p], check_duplicates=False, check_dead_helpers=False)
            self.assertFalse(hyg["passed"])
            self.assertGreaterEqual(hyg["summary"]["cross_ctx_hazards"], 2)

            # 2. audit fails closed + attaches KB WIN/ANTI guidance
            aud = audit_binary_and_sources(None, [cu_p])
            self.assertFalse(aud["pure_int_gate_passed"])
            self.assertGreaterEqual(aud["summary"]["cross_ctx_high_error_count"], 2)
            kb_ids: set[str] = set()
            for pair in (aud.get("kb_guidance") or []):
                for side in ("anti", "win"):
                    ent = pair.get(side)
                    if isinstance(ent, dict) and ent.get("id"):
                        kb_ids.add(str(ent["id"]))
            self.assertIn("static-short-lock-mapped-flag-and-graph-lease-clobber", kb_ids)
            self.assertIn("per-context-owned-or-raii-leased-async-state-isolation", kb_ids)

            # 3. triage manifest surfaces AUDIT_CROSS_CTX_SHARED_STATE (HIGH)
            mf = build_manifest(audit_data=aud)
            cats = {f["category"]: f for f in mf["findings"]}
            self.assertIn("AUDIT_CROSS_CTX_SHARED_STATE", cats)
            f_xctx = cats["AUDIT_CROSS_CTX_SHARED_STATE"]
            self.assertEqual(f_xctx["severity"], "HIGH")

            # 4. coverage_gate rejects ACCEPT_TRADEOFF & PROVEN_FLOOR on AUDIT_CROSS_CTX_SHARED_STATE
            mf_p = tdir / "manifest.json"
            mf_p.write_text(json.dumps(mf), encoding="utf-8")
            for bad_verdict, expected_sub in (
                ("ACCEPT_TRADEOFF", "is FORBIDDEN on `AUDIT_CROSS_CTX_SHARED_STATE`"),
                ("PROVEN_FLOOR", "rejected on active defect(s) [AUDIT_CROSS_CTX_SHARED_STATE]"),
            ):
                resp = {
                    "manifest_sha256": mf["manifest_sha256"],
                    "dispositions": [
                        {
                            "id": f["id"],
                            "verdict": bad_verdict if f["id"] == f_xctx["id"] else "FIX_NOW",
                            "root_cause": "Shared static mapped flag with short lock causes clobber (measured 7.3 us vs 7.5 us).",
                            "evidence": "Observed MEM-06 and CTX-01 on runtime_ov.cu L9 (measured 7.3 us).",
                            "tradeoff_proof": "measured 7.3 us vs 7.5 us ablate" if bad_verdict == "ACCEPT_TRADEOFF" else "",
                            "plan_item": "Replace with per-context slot.",
                            "floor_formula": "1.0 / 1.0 = 1.0 ms" if bad_verdict == "PROVEN_FLOOR" else "",
                        }
                        for f in mf["findings"]
                    ],
                }
                rp = tdir / f"resp_{bad_verdict}.json"
                rp.write_text(json.dumps(resp), encoding="utf-8")
                ok, errs, _ = check_coverage(mf_p, rp)
                self.assertFalse(ok, f"{bad_verdict} must be rejected for AUDIT_CROSS_CTX_SHARED_STATE")
                self.assertTrue(
                    any(expected_sub in e for e in errs),
                    f"Expected {expected_sub!r} in errors for {bad_verdict}: {errs}",
                )

            # 5. proof_packet fails pure_int_zero_spill_audit when cross_ctx_high > 0
            aud_p = tdir / "audit.json"
            aud_p.write_text(json.dumps(aud), encoding="utf-8")
            pkt = build_proof_packet(workload="xctx_test", claim="test", audit_path=aud_p)
            gate_map = {g["name"]: g for g in pkt["gates"]}
            self.assertFalse(gate_map["pure_int_zero_spill_audit"]["passed"])
            self.assertIn("cross_ctx_high=", gate_map["pure_int_zero_spill_audit"]["detail"])

    def test_m3_multiprocess_autotune_cache_locked_preserves_all_160_keys(self) -> None:
        with tempfile.TemporaryDirectory(prefix="gd_m3_autotune_") as td:
            cpath = Path(td) / "autotune_cache.json"
            ctx = multiprocessing.get_context("fork")
            bar = ctx.Barrier(4)
            err_q = ctx.Queue()
            procs = [ctx.Process(target=_m3_cache_worker, args=(i, str(cpath), 40, bar, err_q)) for i in range(4)]
            for p in procs:
                p.start()
            for p in procs:
                p.join(timeout=30)
                self.assertEqual(p.exitcode, 0)
            errs = []
            while not err_q.empty():
                errs.append(err_q.get())
            self.assertEqual(errs, [])
            got = _load_cache(cpath)["entries"]
            self.assertEqual(len(got), 160)


if __name__ == "__main__":
    unittest.main()
