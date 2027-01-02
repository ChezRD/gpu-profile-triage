"""Live RTX 4060 Ti tests for 2-pass streaming HMT Randomized SVD and salient keeper extraction."""
from __future__ import annotations

import math
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SKILL_DIR = Path(__file__).resolve().parents[3]
SCRIPTS_DIR = SKILL_DIR / "scripts"
GPU_DIAG = SCRIPTS_DIR / "gpu_diag.py"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from gpu_diag_lib.codegen_svd_keeper import (  # noqa: E402
    compute_keeper_reference_fp64,
    compute_sketch_g_fp64,
    render_svd_keeper_cu,
)
from gpu_diag_lib.cuda_caps import probe_live_cuda_device  # noqa: E402
from gpu_diag_lib.ptxas_tool import nvcc_arch_flags  # noqa: E402

_N_ROWS = 64
_K_COLS = 64
_RANK = 8
_Q_DIM = 16
_KEEPER_COLS = 8

_HOST_HARNESS_CU = r"""
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

#define CHECK_CU(call) do { \
    cudaError_t err_ = (call); \
    if (err_ != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err_)); \
        return 1; \
    } \
} while (0)

extern "C" __global__ void k_svd_sketch_y_slab(const float*, const float*, double*, int, int, int);
extern "C" __global__ void k_svd_sketch_g_slab(const float*, const double*, double*, int, int, int);
extern "C" __global__ void k_svd_finalize_v(const double*, double*, double*, double*, double*, double*, int, int, int);
extern "C" __global__ void k_svd_compute_u_slab(const float*, const double*, double*, int, int, int);
extern "C" __global__ void k_svd_subtract_res_slab(const float*, const double*, const double*, float*, int, int, int);
extern "C" __global__ void k_keeper_saliency_slab(const float*, double*, int, int);
extern "C" __global__ void k_keeper_select_topk(const double*, const float*, double*, uint8_t*, int32_t*, int, int);
extern "C" __global__ void k_keeper_extract_slab(const float*, const int32_t*, const uint8_t*, float*, float*, int, int, int, int);

static bool read_floats(const char* path, std::vector<float>& out, size_t count) {
    FILE* f = std::fopen(path, "rb");
    if (!f) return false;
    out.resize(count);
    size_t got = std::fread(out.data(), 4, count, f);
    std::fclose(f);
    return got == count;
}

static bool write_doubles(const char* path, const std::vector<double>& data) {
    FILE* f = std::fopen(path, "wb");
    if (!f) return false;
    size_t put = std::fwrite(data.data(), 8, data.size(), f);
    std::fclose(f);
    return put == data.size();
}

struct SvdOut {
    std::vector<double> g;
    std::vector<double> v;
    std::vector<double> u;
    std::vector<float> w_res;
};

static int run_svd(const std::vector<float>& w, const std::vector<float>& omega, int n_rows, int k_cols, int q_dim, int rank, int n_slabs, SvdOut& out) {
    float *d_w = nullptr, *d_om = nullptr, *d_wr = nullptr;
    double *d_y = nullptr, *d_g = nullptr, *d_q = nullptr, *d_r = nullptr, *d_sym = nullptr, *d_ev = nullptr, *d_v = nullptr, *d_u = nullptr;
    int slab_rows = n_rows / n_slabs;
    CHECK_CU(cudaMalloc(&d_w, w.size() * 4));
    CHECK_CU(cudaMalloc(&d_om, omega.size() * 4));
    CHECK_CU(cudaMalloc(&d_wr, w.size() * 4));
    CHECK_CU(cudaMalloc(&d_y, static_cast<size_t>(slab_rows) * q_dim * 8));
    CHECK_CU(cudaMalloc(&d_g, static_cast<size_t>(k_cols) * q_dim * 8));
    CHECK_CU(cudaMalloc(&d_q, static_cast<size_t>(k_cols) * q_dim * 8));
    CHECK_CU(cudaMalloc(&d_r, static_cast<size_t>(q_dim) * q_dim * 8));
    CHECK_CU(cudaMalloc(&d_sym, static_cast<size_t>(q_dim) * q_dim * 8));
    CHECK_CU(cudaMalloc(&d_ev, static_cast<size_t>(q_dim) * q_dim * 8));
    CHECK_CU(cudaMalloc(&d_v, static_cast<size_t>(k_cols) * rank * 8));
    CHECK_CU(cudaMalloc(&d_u, static_cast<size_t>(n_rows) * rank * 8));
    CHECK_CU(cudaMemcpy(d_w, w.data(), w.size() * 4, cudaMemcpyHostToDevice));
    CHECK_CU(cudaMemcpy(d_om, omega.data(), omega.size() * 4, cudaMemcpyHostToDevice));
    CHECK_CU(cudaMemset(d_g, 0, static_cast<size_t>(k_cols) * q_dim * 8));

    dim3 gd_y((q_dim + 127) / 128, slab_rows);
    dim3 gd_g((q_dim + 127) / 128, k_cols);
    for (int s = 0; s < n_slabs; ++s) {
        const float* ws = d_w + static_cast<size_t>(s) * slab_rows * k_cols;
        k_svd_sketch_y_slab<<<gd_y, 128>>>(ws, d_om, d_y, slab_rows, k_cols, q_dim);
        k_svd_sketch_g_slab<<<gd_g, 128>>>(ws, d_y, d_g, slab_rows, k_cols, q_dim);
    }
    k_svd_finalize_v<<<1, 64>>>(d_g, d_q, d_r, d_sym, d_ev, d_v, k_cols, q_dim, rank);
    dim3 gd_u((rank + 127) / 128, slab_rows);
    dim3 gd_sub((k_cols + 127) / 128, slab_rows);
    for (int s = 0; s < n_slabs; ++s) {
        const float* ws = d_w + static_cast<size_t>(s) * slab_rows * k_cols;
        double* us = d_u + static_cast<size_t>(s) * slab_rows * rank;
        float* wrs = d_wr + static_cast<size_t>(s) * slab_rows * k_cols;
        k_svd_compute_u_slab<<<gd_u, 128>>>(ws, d_v, us, slab_rows, k_cols, rank);
        k_svd_subtract_res_slab<<<gd_sub, 128>>>(ws, us, d_v, wrs, slab_rows, k_cols, rank);
    }
    CHECK_CU(cudaGetLastError());
    out.g.resize(static_cast<size_t>(k_cols) * q_dim);
    out.v.resize(static_cast<size_t>(k_cols) * rank);
    out.u.resize(static_cast<size_t>(n_rows) * rank);
    out.w_res.resize(w.size());
    CHECK_CU(cudaMemcpy(out.g.data(), d_g, out.g.size() * 8, cudaMemcpyDeviceToHost));
    CHECK_CU(cudaMemcpy(out.v.data(), d_v, out.v.size() * 8, cudaMemcpyDeviceToHost));
    CHECK_CU(cudaMemcpy(out.u.data(), d_u, out.u.size() * 8, cudaMemcpyDeviceToHost));
    CHECK_CU(cudaMemcpy(out.w_res.data(), d_wr, out.w_res.size() * 4, cudaMemcpyDeviceToHost));
    CHECK_CU(cudaFree(d_w)); CHECK_CU(cudaFree(d_om)); CHECK_CU(cudaFree(d_wr));
    CHECK_CU(cudaFree(d_y)); CHECK_CU(cudaFree(d_g)); CHECK_CU(cudaFree(d_q));
    CHECK_CU(cudaFree(d_r)); CHECK_CU(cudaFree(d_sym)); CHECK_CU(cudaFree(d_ev));
    CHECK_CU(cudaFree(d_v)); CHECK_CU(cudaFree(d_u));
    return 0;
}

static int run_keeper(const std::vector<float>& w, const std::vector<float>& diag_inv, int n_rows, int k_cols, int keeper_cols, int n_slabs,
                      std::vector<double>& scores, std::vector<int32_t>& idx, std::vector<float>& kw, std::vector<float>& w_res) {
    float *d_w = nullptr, *d_dinv = nullptr, *d_kw = nullptr, *d_wr = nullptr;
    double *d_cn = nullptr, *d_sc = nullptr;
    uint8_t* d_mask = nullptr;
    int32_t* d_idx = nullptr;
    int slab_rows = n_rows / n_slabs;
    CHECK_CU(cudaMalloc(&d_w, w.size() * 4));
    CHECK_CU(cudaMalloc(&d_dinv, diag_inv.size() * 4));
    CHECK_CU(cudaMalloc(&d_cn, static_cast<size_t>(k_cols) * 8));
    CHECK_CU(cudaMalloc(&d_sc, static_cast<size_t>(k_cols) * 8));
    CHECK_CU(cudaMalloc(&d_mask, static_cast<size_t>(k_cols)));
    CHECK_CU(cudaMalloc(&d_idx, static_cast<size_t>(keeper_cols) * 4));
    CHECK_CU(cudaMalloc(&d_kw, static_cast<size_t>(n_rows) * keeper_cols * 4));
    CHECK_CU(cudaMalloc(&d_wr, w.size() * 4));
    CHECK_CU(cudaMemcpy(d_w, w.data(), w.size() * 4, cudaMemcpyHostToDevice));
    CHECK_CU(cudaMemcpy(d_dinv, diag_inv.data(), diag_inv.size() * 4, cudaMemcpyHostToDevice));
    CHECK_CU(cudaMemset(d_cn, 0, static_cast<size_t>(k_cols) * 8));
    for (int s = 0; s < n_slabs; ++s) {
        const float* ws = d_w + static_cast<size_t>(s) * slab_rows * k_cols;
        k_keeper_saliency_slab<<<(k_cols + 127) / 128, 128>>>(ws, d_cn, slab_rows, k_cols);
    }
    k_keeper_select_topk<<<1, 32>>>(d_cn, d_dinv, d_sc, d_mask, d_idx, k_cols, keeper_cols);
    dim3 gd_ext((k_cols + 127) / 128, slab_rows);
    for (int s = 0; s < n_slabs; ++s) {
        const float* ws = d_w + static_cast<size_t>(s) * slab_rows * k_cols;
        float* kws = d_kw + static_cast<size_t>(s) * slab_rows * keeper_cols;
        float* wrs = d_wr + static_cast<size_t>(s) * slab_rows * k_cols;
        k_keeper_extract_slab<<<gd_ext, 128>>>(ws, d_idx, d_mask, kws, wrs, slab_rows, k_cols, keeper_cols, 1);
    }
    CHECK_CU(cudaGetLastError());
    scores.resize(k_cols);
    idx.resize(keeper_cols);
    kw.resize(static_cast<size_t>(n_rows) * keeper_cols);
    w_res.resize(w.size());
    CHECK_CU(cudaMemcpy(scores.data(), d_sc, scores.size() * 8, cudaMemcpyDeviceToHost));
    CHECK_CU(cudaMemcpy(idx.data(), d_idx, idx.size() * 4, cudaMemcpyDeviceToHost));
    CHECK_CU(cudaMemcpy(kw.data(), d_kw, kw.size() * 4, cudaMemcpyDeviceToHost));
    CHECK_CU(cudaMemcpy(w_res.data(), d_wr, w_res.size() * 4, cudaMemcpyDeviceToHost));
    CHECK_CU(cudaFree(d_w)); CHECK_CU(cudaFree(d_dinv)); CHECK_CU(cudaFree(d_cn));
    CHECK_CU(cudaFree(d_sc)); CHECK_CU(cudaFree(d_mask)); CHECK_CU(cudaFree(d_idx));
    CHECK_CU(cudaFree(d_kw)); CHECK_CU(cudaFree(d_wr));
    return 0;
}

int main(int argc, char** argv) {
    if (argc < 5) {
        fprintf(stderr, "Usage: %s <mode> <data_dir> <out_g_f64> <out_scores_f64>\n", argv[0]);
        return 1;
    }
    const char* mode = argv[1];
    const char* data_dir = argv[2];
    const char* out_g_path = argv[3];
    const char* out_sc_path = argv[4];
    constexpr int n_rows = 64, k_cols = 64, rank = 8, q_dim = 16, keeper_cols = 8;

    char path_buf[512];
    std::vector<float> w, omega, wk, diag_inv;
    std::snprintf(path_buf, sizeof(path_buf), "%s/w_svd.bin", data_dir);
    if (!read_floats(path_buf, w, n_rows * k_cols)) return 1;
    std::snprintf(path_buf, sizeof(path_buf), "%s/omega.bin", data_dir);
    if (!read_floats(path_buf, omega, k_cols * q_dim)) return 1;
    std::snprintf(path_buf, sizeof(path_buf), "%s/w_keeper.bin", data_dir);
    if (!read_floats(path_buf, wk, n_rows * k_cols)) return 1;
    std::snprintf(path_buf, sizeof(path_buf), "%s/diag_inv.bin", data_dir);
    if (!read_floats(path_buf, diag_inv, k_cols)) return 1;

    if (std::strcmp(mode, "svd") == 0 || std::strcmp(mode, "all") == 0) {
        SvdOut o1, o4;
        if (run_svd(w, omega, n_rows, k_cols, q_dim, rank, 1, o1) != 0) return 1;
        if (run_svd(w, omega, n_rows, k_cols, q_dim, rank, 4, o4) != 0) return 1;
        double max_dg = 0.0, max_dv = 0.0, max_du = 0.0, max_dwr = 0.0;
        for (size_t i = 0; i < o1.g.size(); ++i) max_dg = std::max(max_dg, std::fabs(o1.g[i] - o4.g[i]));
        for (size_t i = 0; i < o1.v.size(); ++i) max_dv = std::max(max_dv, std::fabs(o1.v[i] - o4.v[i]));
        for (size_t i = 0; i < o1.u.size(); ++i) max_du = std::max(max_du, std::fabs(o1.u[i] - o4.u[i]));
        for (size_t i = 0; i < o1.w_res.size(); ++i) max_dwr = std::max(max_dwr, static_cast<double>(std::fabs(o1.w_res[i] - o4.w_res[i])));

        double max_orth = 0.0;
        for (int i = 0; i < rank; ++i) {
            for (int j = 0; j < rank; ++j) {
                double s = 0.0;
                for (int k = 0; k < k_cols; ++k) s += o1.v[i * k_cols + k] * o1.v[j * k_cols + k];
                double err = std::fabs(s - (i == j ? 1.0 : 0.0));
                if (err > max_orth) max_orth = err;
            }
        }
        double fro_w2 = 0.0, fro_res2 = 0.0, max_rec = 0.0;
        for (int r = 0; r < n_rows; ++r) {
            for (int k = 0; k < k_cols; ++k) {
                double uv = 0.0;
                for (int j = 0; j < rank; ++j) uv += o1.u[r * rank + j] * o1.v[j * k_cols + k];
                double wr = static_cast<double>(o1.w_res[r * k_cols + k]);
                double wv = static_cast<double>(w[r * k_cols + k]);
                fro_w2 += wv * wv;
                fro_res2 += wr * wr;
                max_rec = std::max(max_rec, std::fabs((wr + uv) - wv));
            }
        }
        double rel_fro = std::sqrt(fro_res2 / fro_w2);
        if (!write_doubles(out_g_path, o1.g)) return 1;
        printf("SVD: dG=%.2e dV=%.2e dU=%.2e dWr=%.2e orth=%.2e rec=%.2e rel_fro=%.2e\n",
               max_dg, max_dv, max_du, max_dwr, max_orth, max_rec, rel_fro);
        if (max_dg > 1e-6 || max_dv > 1e-6 || max_du > 1e-6 || max_dwr > 1e-6 ||
            max_orth > 1e-6 || max_rec > 1e-5 || rel_fro > 1e-5) {
            fprintf(stderr, "SVD parity/orth/recon gate failed\n");
            return 1;
        }
    }

    if (std::strcmp(mode, "keeper") == 0 || std::strcmp(mode, "all") == 0) {
        std::vector<double> sc1, sc4;
        std::vector<int32_t> idx1, idx4;
        std::vector<float> kw1, kw4, wr1, wr4;
        if (run_keeper(wk, diag_inv, n_rows, k_cols, keeper_cols, 1, sc1, idx1, kw1, wr1) != 0) return 1;
        if (run_keeper(wk, diag_inv, n_rows, k_cols, keeper_cols, 4, sc4, idx4, kw4, wr4) != 0) return 1;
        if (idx1 != idx4) { fprintf(stderr, "keeper 1-slab != 4-slab idx\n"); return 1; }
        std::vector<float> recon = wr1;
        for (int r = 0; r < n_rows; ++r) {
            for (int s = 0; s < keeper_cols; ++s) {
                recon[r * k_cols + idx1[s]] = kw1[r * keeper_cols + s];
            }
        }
        if (std::memcmp(recon.data(), wk.data(), wk.size() * 4) != 0) {
            fprintf(stderr, "keeper bit-exact reconstruction failed\n");
            return 1;
        }
        if (!write_doubles(out_sc_path, sc1)) return 1;
        printf("KEEPER_IDX:");
        for (int s = 0; s < keeper_cols; ++s) printf(" %d", idx1[s]);
        printf("\nKEEPER_OK\n");
    }
    return 0;
}
"""


def _sm64(state: int) -> tuple[int, int]:
    state = (state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    return state, (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF


def _rand_gauss(state: int) -> tuple[int, float]:
    state, r1 = _sm64(state)
    state, r2 = _sm64(state)
    u1 = ((r1 & 0xFFFFFF) + 1.0) / 16777217.0
    u2 = (r2 & 0xFFFFFF) / 16777216.0
    return state, math.sqrt(-2.0 * math.log(u1)) * math.cos(6.283185307179586 * u2)


def _f32_round(v: float) -> float:
    return struct.unpack("<f", struct.pack("<f", v))[0]


def _build_inputs(data_dir: Path) -> tuple[list[list[float]], list[list[float]], list[list[float]], list[float]]:
    rng = 0x20261231CAFEBABE
    a = [[0.0] * _RANK for _ in range(_N_ROWS)]
    b = [[0.0] * _K_COLS for _ in range(_RANK)]
    for r in range(_N_ROWS):
        for j in range(_RANK):
            rng, a[r][j] = _rand_gauss(rng)
    for j in range(_RANK):
        for k in range(_K_COLS):
            rng, b[j][k] = _rand_gauss(rng)
    w_svd = [
        [_f32_round(math.fsum(a[r][j] * b[j][k] for j in range(_RANK))) for k in range(_K_COLS)]
        for r in range(_N_ROWS)
    ]
    omega = [[0.0] * _Q_DIM for _ in range(_K_COLS)]
    for k in range(_K_COLS):
        for c in range(_Q_DIM):
            rng, g = _rand_gauss(rng)
            omega[k][c] = _f32_round(g)

    # Adversarial keeper matrix:
    # - Ranks 1..6: cols {1,2,4,6,7,8}, w=3.0, diag_inv=5e-3 -> S = 115,200
    # - Rank 7 (div-vs-mul winner): col 5, w=1.0, diag_inv=1e-3 -> S_div = 64,000 (S_mul = 0.064!)
    # - Ranks 8..9 (EXACT cutoff tie!): cols 12 & 47, w=2.0, diag_inv=1e-2 -> S = 25,600 (12 MUST win, 47 MUST lose)
    # - Div-vs-mul loser: col 19, w=5.0, diag_inv=20.0 -> S_div = 80 (S_mul = 32,000!)
    # - All remaining cols: w=0.1, diag_inv=1.0 -> S = 0.64
    w_keeper = [[_f32_round(0.1) for _ in range(_K_COLS)] for _ in range(_N_ROWS)]
    diag_inv = [_f32_round(1.0) for _ in range(_K_COLS)]
    for col in (1, 2, 4, 6, 7, 8):
        for r in range(_N_ROWS):
            w_keeper[r][col] = _f32_round(3.0)
        diag_inv[col] = _f32_round(5e-3)
    for r in range(_N_ROWS):
        w_keeper[r][5] = _f32_round(1.0)
    diag_inv[5] = _f32_round(1e-3)
    for col in (12, 47):
        for r in range(_N_ROWS):
            w_keeper[r][col] = _f32_round(2.0)
        diag_inv[col] = _f32_round(1e-2)
    for r in range(_N_ROWS):
        w_keeper[r][19] = _f32_round(5.0)
    diag_inv[19] = _f32_round(20.0)

    def _dump(name: str, vals: list[float]) -> None:
        (data_dir / name).write_bytes(struct.pack(f"<{len(vals)}f", *vals))

    _dump("w_svd.bin", [x for row in w_svd for x in row])
    _dump("omega.bin", [x for row in omega for x in row])
    _dump("w_keeper.bin", [x for row in w_keeper for x in row])
    _dump("diag_inv.bin", diag_inv)
    return w_svd, omega, w_keeper, diag_inv


class StreamingSvdAndSalientKeepersTests(unittest.TestCase):
    _tmp: tempfile.TemporaryDirectory[str] | None = None
    _kern_cu: Path | None = None
    _exe: Path | None = None
    _data_dir: Path | None = None
    _w_svd: list[list[float]] | None = None
    _omega: list[list[float]] | None = None
    _w_keeper: list[list[float]] | None = None
    _diag_inv: list[float] | None = None

    @classmethod
    def setUpClass(cls) -> None:
        dev = probe_live_cuda_device()
        nvcc = shutil.which("nvcc")
        if dev is None or int(dev.get("sm_num") or 0) < 89 or not nvcc:
            raise AssertionError(f"Requires live sm_89+ RTX 4060 Ti and nvcc (got dev={dev!r}, nvcc={nvcc!r})")
        cls._tmp = tempfile.TemporaryDirectory(prefix="cg_r82c_")
        root = Path(cls._tmp.name)
        cls._data_dir = root / "data"
        cls._data_dir.mkdir(parents=True, exist_ok=True)
        cls._w_svd, cls._omega, cls._w_keeper, cls._diag_inv = _build_inputs(cls._data_dir)
        kern_cu = root / "svd_keeper_kernels.cu"
        host_cu = root / "svd_keeper_host.cu"
        exe = root / "svd_keeper_test"
        kern_cu.write_text(render_svd_keeper_cu(mode="all", block_threads=128), encoding="utf-8")
        host_cu.write_text(_HOST_HARNESS_CU, encoding="utf-8")
        cc = subprocess.run(
            [nvcc, "-O3", "-std=c++20", *nvcc_arch_flags("sm_89"), str(kern_cu), str(host_cu), "-o", str(exe)],
            capture_output=True, text=True, check=False, timeout=120,
        )
        if cc.returncode != 0:
            raise AssertionError(f"nvcc failed:\n{cc.stderr}")
        cls._kern_cu = kern_cu
        cls._exe = exe

    @classmethod
    def tearDownClass(cls) -> None:
        if cls._tmp is not None:
            cls._tmp.cleanup()
            cls._tmp = None

    def _run_gpu(self, mode: str) -> tuple[str, Path, Path]:
        assert self._exe is not None and self._data_dir is not None and self._tmp is not None
        out_g = Path(self._tmp.name) / f"g_{mode}.f64"
        out_sc = Path(self._tmp.name) / f"sc_{mode}.f64"
        run = subprocess.run(
            [str(self._exe), mode, str(self._data_dir), str(out_g), str(out_sc)],
            capture_output=True, text=True, check=False, timeout=60,
        )
        self.assertEqual(run.returncode, 0, run.stdout + "\n" + run.stderr)
        return run.stdout, out_g, out_sc

    def test_streaming_svd_slab_parity_orthonormality_and_low_rank_capture(self) -> None:
        out, out_g, _out_sc = self._run_gpu("svd")
        self.assertIn("SVD:", out, out)
        # Compare all K*q entries of GPU G against exact CPU FP64 compute_sketch_g_fp64
        g_gpu = struct.unpack(f"<{_K_COLS * _Q_DIM}d", out_g.read_bytes())
        assert self._w_svd is not None and self._omega is not None
        g_cpu = compute_sketch_g_fp64(self._w_svd, self._omega)
        g_cpu_flat = [x for row in g_cpu for x in row]
        max_err = max(abs(a - b) for a, b in zip(g_gpu, g_cpu_flat, strict=True))
        self.assertLess(max_err, 1e-6, f"GPU G vs CPU FP64 max_abs_err={max_err:.3e}")

    def test_salient_keeper_exact_cpu_fp64_parity_and_bit_exact_recon(self) -> None:
        out, _out_g, out_sc = self._run_gpu("keeper")
        self.assertIn("KEEPER_OK", out, out)
        line = next(ln for ln in out.splitlines() if ln.startswith("KEEPER_IDX:"))
        got_idx = [int(x) for x in line.split(":")[1].split()]
        got_scores = struct.unpack(f"<{_K_COLS}d", out_sc.read_bytes())
        assert self._w_keeper is not None and self._diag_inv is not None
        cpu_scores, cpu_top_k = compute_keeper_reference_fp64(self._w_keeper, self._diag_inv, _KEEPER_COLS)

        # Exact full-vector index parity + all-column relative score parity < 1e-6
        self.assertEqual(got_idx, cpu_top_k, f"GPU keeper_idx={got_idx} != CPU FP64 {cpu_top_k}")
        for j in range(_K_COLS):
            denom = max(abs(cpu_scores[j]), 1e-12)
            rel = abs(got_scores[j] - cpu_scores[j]) / denom
            self.assertLess(rel, 1e-6, f"col {j}: gpu={got_scores[j]} cpu={cpu_scores[j]} rel={rel:.3e}")

    def test_svd_subtract_reconstruction_and_host_fp64_tie_break(self) -> None:
        out, _out_g, _out_sc = self._run_gpu("all")
        line = next(ln for ln in out.splitlines() if ln.startswith("KEEPER_IDX:"))
        got_idx = [int(x) for x in line.split(":")[1].split()]
        # Adversarial M2 division-vs-multiplication check: col 5 (w=1, d=1e-3) MUST beat col 19 (w=5, d=20)
        self.assertIn(5, got_idx, f"Expected div-winning col 5 in {got_idx}")
        self.assertNotIn(19, got_idx, f"Col 19 (high w, high diag_inv) must lose under w^2/diag_inv: {got_idx}")
        # Exact 8th/9th cutoff-boundary tie-break: col 12 (< 47) MUST win and col 47 MUST lose
        self.assertIn(12, got_idx, f"Expected lower tie-break col 12 at rank-8 cutoff: {got_idx}")
        self.assertNotIn(47, got_idx, f"Expected higher tie-break col 47 excluded at rank-9 cutoff: {got_idx}")
        self.assertEqual(got_idx, [1, 2, 4, 5, 6, 7, 8, 12])

    def test_static_ptxas_hygiene_faial_and_four_tool_sanitize(self) -> None:
        assert self._kern_cu is not None and self._exe is not None and self._data_dir is not None and self._tmp is not None
        out_g = Path(self._tmp.name) / "g_san.f64"
        out_sc = Path(self._tmp.name) / "sc_san.f64"
        ptx = subprocess.run(
            [sys.executable, str(GPU_DIAG), "ptxas-matrix", str(self._kern_cu), "--archs", "sm_89", "--max-regs", "64"],
            capture_output=True, text=True, check=False, timeout=90,
        )
        self.assertEqual(ptx.returncode, 0, ptx.stdout + "\n" + ptx.stderr)
        self.assertNotIn("FAIL", ptx.stdout, ptx.stdout)

        hyg = subprocess.run(
            [sys.executable, str(GPU_DIAG), "hygiene", str(self._kern_cu), "--strict"],
            capture_output=True, text=True, check=False, timeout=60,
        )
        self.assertEqual(hyg.returncode, 0, hyg.stdout + "\n" + hyg.stderr)

        san = subprocess.run(
            [sys.executable, str(GPU_DIAG), "sanitize", "--", str(self._exe), "all", str(self._data_dir), str(out_g), str(out_sc)],
            capture_output=True, text=True, check=False, timeout=180,
        )
        self.assertEqual(san.returncode, 0, san.stdout + "\n" + san.stderr)

        faial_jobs = (
            ("k_svd_sketch_y_slab", ["-p", "slab_rows=16", "-p", "k_cols=64", "-p", "q_dim=16"]),
            ("k_svd_sketch_g_slab", ["-p", "slab_rows=16", "-p", "k_cols=64", "-p", "q_dim=16"]),
            ("k_svd_finalize_v", ["-p", "k_cols=64", "-p", "q_dim=16", "-p", "rank=8"]),
            ("k_svd_compute_u_slab", ["-p", "slab_rows=16", "-p", "k_cols=64", "-p", "rank=8"]),
            ("k_svd_subtract_res_slab", ["-p", "slab_rows=16", "-p", "k_cols=64", "-p", "rank=8"]),
            ("k_keeper_saliency_slab", ["-p", "slab_rows=16", "-p", "k_cols=64"]),
            ("k_keeper_select_topk", ["-p", "k_cols=64", "-p", "keeper_cols=8"]),
            ("k_keeper_extract_slab", ["-p", "slab_rows=16", "-p", "k_cols=64", "-p", "keeper_cols=8", "-p", "zero_in_res=1"]),
        )
        for kname, kparams in faial_jobs:
            fai = subprocess.run(
                [sys.executable, str(GPU_DIAG), "faial", str(self._kern_cu), "--mode", "all", "--strict-cost", "-b", "128", "--kernel", kname, *kparams],
                capture_output=True, text=True, check=False, timeout=120,
            )
            self.assertEqual(fai.returncode, 0, f"faial failed on {kname}:\n{fai.stdout}\n{fai.stderr}")


if __name__ == "__main__":
    unittest.main()
