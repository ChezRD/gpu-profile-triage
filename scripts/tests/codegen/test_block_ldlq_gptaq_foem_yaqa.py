"""Live RTX 4060 Ti tests for --op block_ldlq (FP64 prep, Cholesky, GPTAQ, FOEM, YAQA)."""
from __future__ import annotations

import array
import math
import pathlib
import random
import re
import shutil
import struct
import subprocess
import tempfile
import tomllib
import unittest

from scripts.gpu_diag_lib.ptxas_tool import nvcc_arch_flags

_REPO = pathlib.Path(__file__).resolve().parents[3]
_DIAG = _REPO / "scripts" / "gpu_diag.py"
_MODES = ("hessian_prep", "chol_inv", "step_scalar", "step_tile16")

_DRIVER_CPP = r"""
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

extern "C" {
__global__ void k_r2b_ldlq_hessian_prep(double*, double*, int*, double*, double, int);
__global__ void k_r2b_ldlq_chol_inv(const double*, const double*, double*, double*, double*, int*, double*, double, double, int, int);
__global__ void k_r2b_ldlq_step_scalar(const float*, float*, float*, const double*, const double*, const float*, float, int, int, int);
__global__ void k_r2b_ldlq_step_tile16(const float*, float*, float*, const double*, const double*, const double*, const float*, float, int, int, int);
}

static void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA ERR %s: %s\n", what, cudaGetErrorString(e));
        std::exit(2);
    }
}

static void read_bin(const char* path, void* dst, size_t nbytes) {
    FILE* f = std::fopen(path, "rb");
    if (!f || std::fread(dst, 1, nbytes, f) != nbytes) {
        std::fprintf(stderr, "read_bin failed: %s\n", path);
        std::exit(3);
    }
    std::fclose(f);
}

static void write_bin(const char* path, const void* src, size_t nbytes) {
    FILE* f = std::fopen(path, "wb");
    if (!f || std::fwrite(src, 1, nbytes, f) != nbytes) {
        std::fprintf(stderr, "write_bin failed: %s\n", path);
        std::exit(4);
    }
    std::fclose(f);
}

int main(int argc, char** argv) {
    if (argc < 2) return 5;
    const char* cmd = argv[1];
    if (std::strcmp(cmd, "prep") == 0) {
        const int k = std::atoi(argv[2]);
        const double damp = std::atof(argv[3]);
        const size_t mb = static_cast<size_t>(k) * k * sizeof(double);
        std::vector<double> h(k * k), dx(k * k), md(1);
        std::vector<int> dead(k);
        read_bin(argv[4], h.data(), mb);
        read_bin(argv[5], dx.data(), mb);
        double *dh = nullptr, *dd = nullptr, *dm = nullptr;
        int* dmask = nullptr;
        ck(cudaMalloc(&dh, mb), "dh");
        ck(cudaMalloc(&dd, mb), "dd");
        ck(cudaMalloc(&dmask, k * sizeof(int)), "dmask");
        ck(cudaMalloc(&dm, sizeof(double)), "dm");
        ck(cudaMemcpy(dh, h.data(), mb, cudaMemcpyHostToDevice), "cp h");
        ck(cudaMemcpy(dd, dx.data(), mb, cudaMemcpyHostToDevice), "cp dx");
        k_r2b_ldlq_hessian_prep<<<1, 128>>>(dh, dd, dmask, dm, damp, k);
        ck(cudaDeviceSynchronize(), "sync prep");
        ck(cudaMemcpy(h.data(), dh, mb, cudaMemcpyDeviceToHost), "rd h");
        ck(cudaMemcpy(dx.data(), dd, mb, cudaMemcpyDeviceToHost), "rd dx");
        ck(cudaMemcpy(dead.data(), dmask, k * sizeof(int), cudaMemcpyDeviceToHost), "rd dead");
        ck(cudaMemcpy(md.data(), dm, sizeof(double), cudaMemcpyDeviceToHost), "rd md");
        write_bin(argv[6], h.data(), mb);
        write_bin(argv[7], dx.data(), mb);
        write_bin(argv[8], dead.data(), k * sizeof(int));
        write_bin(argv[9], md.data(), sizeof(double));
        cudaFree(dh); cudaFree(dd); cudaFree(dmask); cudaFree(dm);
        return 0;
    }
    if (std::strcmp(cmd, "chol") == 0) {
        const int k = std::atoi(argv[2]);
        const double damp = std::atof(argv[3]);
        const double alpha = std::atof(argv[4]);
        const int flags = std::atoi(argv[5]);
        const size_t mb = static_cast<size_t>(k) * k * sizeof(double);
        std::vector<double> h(k * k), dx(k * k), u(k * k), p(k * k), ud(1);
        std::vector<int> st(1);
        read_bin(argv[6], h.data(), mb);
        read_bin(argv[7], dx.data(), mb);
        double *dh = nullptr, *dd = nullptr, *dw = nullptr, *du = nullptr, *dp = nullptr, *dud = nullptr;
        int* dst = nullptr;
        ck(cudaMalloc(&dh, mb), "dh"); ck(cudaMalloc(&dd, mb), "dd");
        ck(cudaMalloc(&dw, mb), "dw"); ck(cudaMalloc(&du, mb), "du");
        ck(cudaMalloc(&dp, mb), "dp"); ck(cudaMalloc(&dst, sizeof(int)), "dst");
        ck(cudaMalloc(&dud, sizeof(double)), "dud");
        ck(cudaMemcpy(dh, h.data(), mb, cudaMemcpyHostToDevice), "cp h");
        ck(cudaMemcpy(dd, dx.data(), mb, cudaMemcpyHostToDevice), "cp dx");
        k_r2b_ldlq_chol_inv<<<1, 128>>>(dh, dd, dw, du, dp, dst, dud, damp, alpha, flags, k);
        ck(cudaDeviceSynchronize(), "sync chol");
        ck(cudaMemcpy(u.data(), du, mb, cudaMemcpyDeviceToHost), "rd u");
        ck(cudaMemcpy(p.data(), dp, mb, cudaMemcpyDeviceToHost), "rd p");
        ck(cudaMemcpy(st.data(), dst, sizeof(int), cudaMemcpyDeviceToHost), "rd st");
        ck(cudaMemcpy(ud.data(), dud, sizeof(double), cudaMemcpyDeviceToHost), "rd ud");
        write_bin(argv[8], u.data(), mb);
        write_bin(argv[9], p.data(), mb);
        write_bin(argv[10], st.data(), sizeof(int));
        write_bin(argv[11], ud.data(), sizeof(double));
        cudaFree(dh); cudaFree(dd); cudaFree(dw); cudaFree(du); cudaFree(dp); cudaFree(dst); cudaFree(dud);
        return 0;
    }
    if (std::strcmp(cmd, "step_s") == 0 || std::strcmp(cmd, "step_t") == 0) {
        const bool is_t = (cmd[5] == 't');
        int ai = 2;
        const int n = std::atoi(argv[ai++]);
        const int k = std::atoi(argv[ai++]);
        const float beta = static_cast<float>(std::atof(argv[ai++]));
        const int flags = std::atoi(argv[ai++]);
        const int use_p = std::atoi(argv[ai++]);
        const int use_ho = is_t ? std::atoi(argv[ai++]) : 0;
        const size_t wb = static_cast<size_t>(n) * k * sizeof(float);
        const size_t mb = static_cast<size_t>(k) * k * sizeof(double);
        const size_t hob = static_cast<size_t>(n) * n * sizeof(double);
        std::vector<float> wr(n * k), q(n * k), sc(n);
        std::vector<double> u(k * k), p(k * k), ho(n * n);
        read_bin(argv[ai++], wr.data(), wb);
        read_bin(argv[ai++], u.data(), mb);
        read_bin(argv[ai++], p.data(), mb);
        if (is_t) read_bin(argv[ai++], ho.data(), hob);
        read_bin(argv[ai++], sc.data(), n * sizeof(float));
        const char* qpath = argv[ai++];
        float *dwr = nullptr, *dww = nullptr, *dq = nullptr, *dsc = nullptr;
        double *du = nullptr, *dp = nullptr, *dho = nullptr;
        ck(cudaMalloc(&dwr, wb), "dwr"); ck(cudaMalloc(&dww, wb), "dww");
        ck(cudaMalloc(&dq, wb), "dq"); ck(cudaMalloc(&dsc, n * sizeof(float)), "dsc");
        ck(cudaMalloc(&du, mb), "du"); ck(cudaMalloc(&dp, mb), "dp");
        ck(cudaMemcpy(dwr, wr.data(), wb, cudaMemcpyHostToDevice), "cp wr");
        ck(cudaMemcpy(dww, wr.data(), wb, cudaMemcpyHostToDevice), "cp ww");
        ck(cudaMemcpy(dsc, sc.data(), n * sizeof(float), cudaMemcpyHostToDevice), "cp sc");
        ck(cudaMemcpy(du, u.data(), mb, cudaMemcpyHostToDevice), "cp u");
        ck(cudaMemcpy(dp, p.data(), mb, cudaMemcpyHostToDevice), "cp p");
        if (is_t) {
            ck(cudaMalloc(&dho, hob), "dho");
            ck(cudaMemcpy(dho, ho.data(), hob, cudaMemcpyHostToDevice), "cp ho");
            const int rpc = 128 / 16;
            const int grid = use_ho ? 1 : ((n + rpc - 1) / rpc);
            k_r2b_ldlq_step_tile16<<<grid, 128>>>(dwr, dww, dq, du, use_p ? dp : nullptr, use_ho ? dho : nullptr, dsc, beta, flags, n, k);
        } else {
            const int wpc = 128 / 32;
            const int grid = (n + wpc - 1) / wpc;
            k_r2b_ldlq_step_scalar<<<grid, 128>>>(dwr, dww, dq, du, use_p ? dp : nullptr, dsc, beta, flags, n, k);
        }
        ck(cudaDeviceSynchronize(), "sync step");
        ck(cudaMemcpy(q.data(), dq, wb, cudaMemcpyDeviceToHost), "rd q");
        write_bin(qpath, q.data(), wb);
        cudaFree(dwr); cudaFree(dww); cudaFree(dq); cudaFree(dsc); cudaFree(du); cudaFree(dp);
        if (dho) cudaFree(dho);
        return 0;
    }
    return 6;
}
"""


def _f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def _write_f64(path: pathlib.Path, mat: list[list[float]]) -> None:
    flat = array.array("d", (v for row in mat for v in row))
    path.write_bytes(flat.tobytes())


def _read_f64(path: pathlib.Path, rows: int, cols: int) -> list[list[float]]:
    arr = array.array("d")
    arr.frombytes(path.read_bytes())
    return [list(arr[r * cols : (r + 1) * cols]) for r in range(rows)]


def _write_f32(path: pathlib.Path, mat: list[list[float]] | list[float]) -> None:
    vals = (v for row in mat for v in row) if mat and isinstance(mat[0], list) else iter(mat)
    path.write_bytes(array.array("f", vals).tobytes())


def _read_f32(path: pathlib.Path, rows: int, cols: int) -> list[list[float]]:
    arr = array.array("f")
    arr.frombytes(path.read_bytes())
    return [list(arr[r * cols : (r + 1) * cols]) for r in range(rows)]


def _read_i32(path: pathlib.Path) -> list[int]:
    arr = array.array("i")
    arr.frombytes(path.read_bytes())
    return list(arr)


def _strip_main(src: str) -> str:
    idx = src.find("int main(")
    return src[:idx] if idx >= 0 else src


def _zeros(r: int, c: int) -> list[list[float]]:
    return [[0.0] * c for _ in range(r)]


def _randn_mat(rng: random.Random, r: int, c: int, scale: float = 1.0) -> list[list[float]]:
    return [[rng.gauss(0.0, scale) for _ in range(c)] for _ in range(r)]


def _mm(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    r, k, c = len(a), len(b), len(b[0])
    out = _zeros(r, c)
    for i in range(r):
        ai = a[i]
        oi = out[i]
        for p in range(k):
            aip = ai[p]
            if aip != 0.0:
                bp = b[p]
                for j in range(c):
                    oi[j] += aip * bp[j]
    return out


def _tr(a: list[list[float]]) -> list[list[float]]:
    r, c = len(a), len(a[0])
    return [[a[i][j] for i in range(r)] for j in range(c)]


def _inv_spd(a: list[list[float]]) -> list[list[float]]:
    n = len(a)
    aug = [list(a[i]) + [1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(aug[r][col]))
        aug[col], aug[piv] = aug[piv], aug[col]
        d = aug[col][col]
        row_c = aug[col]
        for j in range(col, 2 * n):
            row_c[j] /= d
        for r in range(n):
            if r != col:
                f = aug[r][col]
                if f != 0.0:
                    row_r = aug[r]
                    for j in range(col, 2 * n):
                        row_r[j] -= f * row_c[j]
    return [row[n:] for row in aug]


def _orth_mat(rng: random.Random, n: int) -> list[list[float]]:
    cols: list[list[float]] = []
    for _ in range(n):
        v = [rng.gauss(0.0, 1.0) for _ in range(n)]
        for c in cols:
            dot = sum(v[i] * c[i] for i in range(n))
            for i in range(n):
                v[i] -= dot * c[i]
        norm = math.sqrt(sum(x * x for x in v))
        cols.append([x / norm for x in v])
    return _tr(cols)


def _max_abs_diff(a: list[list[float]], b: list[list[float]]) -> float:
    return max(abs(a[i][j] - b[i][j]) for i in range(len(a)) for j in range(len(a[0])))


def _triu1(a: list[list[float]]) -> list[list[float]]:
    n = len(a)
    return [[a[i][j] if i < j else 0.0 for j in range(n)] for i in range(n)]


def _q_int4_val(x: float, s: float) -> float:
    if s <= 0.0:
        return 0.0
    v = x / s
    if v < -7.0:
        v = -7.0
    elif v > 7.0:
        v = 7.0
    return float(round(v)) * s


def _cpu_ldlq_ref(
    w_raw: list[list[float]],
    u: list[list[float]],
    p: list[list[float]] | None,
    s: list[float],
    b: int,
    beta: float,
    pullback: bool = True,
    post_mut_w1: bool = False,
    w_init: list[list[float]] | None = None,
) -> list[list[float]]:
    n, k = len(w_raw), len(w_raw[0])
    w = [[_f32(v) for v in row] for row in (w_init if w_init is not None else w_raw)]
    q = _zeros(n, k)
    for r in range(n):
        sr = _f32(s[r])
        wr = w[r]
        wraw_r = w_raw[r]
        for c in range(0, k, b):
            ce = min(c + b, k)
            e_blk = [0.0] * (ce - c)
            for j in range(c, ce):
                w1_pre = wr[j]
                qj = _f32(_q_int4_val(w1_pre, sr))
                q[r][j] = qj
                wr[j] = qj
                w1_used = wr[j] if post_mut_w1 else w1_pre
                err = ((w1_used - qj) - beta * (w1_used - wraw_r[j])) / u[j][j]
                e_blk[j - c] = err
                for jj in range(j + 1, ce):
                    upd = -err * u[j][jj]
                    if p is not None:
                        upd += wraw_r[j] * p[j][jj]
                    wr[jj] = _f32(wr[jj] + upd)
            if ce < k:
                for jj in range(ce, k):
                    upd = 0.0
                    for m in range(ce - c):
                        upd -= e_blk[m] * u[c + m][jj]
                        if p is not None:
                            upd += wraw_r[c + m] * p[c + m][jj]
                    wn = _f32(wr[jj] + upd)
                    if pullback and beta != 0.0 and jj < ce + b:
                        wn = _f32(wn - beta * (wn - wraw_r[jj]))
                    wr[jj] = wn
    return q


def _eval_e2e(
    w_fp: list[list[float]], q: list[list[float]], x_fp: list[list[float]], x_q: list[list[float]]
) -> tuple[float, float]:
    y_fp = _mm(w_fp, x_fp)
    y_q = _mm(q, x_q)
    n, m = len(y_fp), len(y_fp[0])
    sq_sum = 0.0
    ratios: list[float] = []
    for r in range(n):
        row_d = [y_fp[r][t] - y_q[r][t] for t in range(m)]
        sq_sum += sum(d * d for d in row_d)
        # Scale error by output signal RMS (matches R8_1c tail_p999_ratio definition, not ||D|| which erases error scale).
        t_r = max(math.sqrt(sum(v * v for v in y_fp[r]) / m), 1e-12)
        ratios.extend(abs(d) / t_r for d in row_d)
    ratios.sort()
    idx = min(len(ratios) - 1, int(0.999 * (len(ratios) - 1)))
    return sq_sum / (n * m), ratios[idx]


class BlockLdlqAllModesTests(unittest.TestCase):
    _root: pathlib.Path
    _exe: pathlib.Path

    @classmethod
    def setUpClass(cls) -> None:
        cls._root = pathlib.Path(tempfile.mkdtemp(prefix="ldlq_all_"))
        for m in _MODES:
            cu_path = cls._root / f"{m}.cu"
            r = subprocess.run(
                [
                    "python3", str(_DIAG), "codegen",
                    "--op", "block_ldlq", "--quant", m,
                    "--sm", "sm_89", "--variants", "1", "-o", str(cu_path),
                ],
                capture_output=True, text=True, check=False,
            )
            if r.returncode != 0:
                raise AssertionError(f"codegen failed for {m}:\n{r.stdout}\n{r.stderr}")
            txt = _strip_main(cu_path.read_text(encoding="utf-8"))
            txt = re.sub(r'extern\s+"C"\s+__global__', 'extern "C" __global__', txt)
            (cls._root / f"{m}_lib.cu").write_text(txt, encoding="utf-8")
        drv = cls._root / "driver.cu"
        drv.write_text(_DRIVER_CPP, encoding="utf-8")
        cls._exe = cls._root / "ldlq_driver"
        nv = subprocess.run(
            ["nvcc", "-O2", "-std=c++17", *nvcc_arch_flags("sm_89"), str(drv)]
            + [str(cls._root / f"{m}_lib.cu") for m in _MODES]
            + ["-o", str(cls._exe)],
            capture_output=True, text=True, check=False,
        )
        if nv.returncode != 0:
            raise AssertionError(f"nvcc compile failed:\n{nv.stderr}")

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls._root, ignore_errors=True)

    def _run_prep(
        self, h: list[list[float]], dx: list[list[float]], damp: float
    ) -> tuple[list[list[float]], list[list[float]], list[int], float]:
        k = len(h)
        p = self._root
        _write_f64(p / "h_in.bin", h)
        _write_f64(p / "dx_in.bin", dx)
        subprocess.run(
            [str(self._exe), "prep", str(k), repr(damp),
             str(p / "h_in.bin"), str(p / "dx_in.bin"),
             str(p / "h_out.bin"), str(p / "dx_out.bin"),
             str(p / "dead_out.bin"), str(p / "mean_out.bin")],
            check=True,
        )
        return (
            _read_f64(p / "h_out.bin", k, k),
            _read_f64(p / "dx_out.bin", k, k),
            _read_i32(p / "dead_out.bin"),
            _read_f64(p / "mean_out.bin", 1, 1)[0][0],
        )

    def _run_chol(
        self, h_n: list[list[float]], dx_n: list[list[float]], damp: float, alpha: float, flags: int = 0
    ) -> tuple[list[list[float]], list[list[float]], int, float]:
        k = len(h_n)
        p = self._root
        _write_f64(p / "ch_h.bin", h_n)
        _write_f64(p / "ch_dx.bin", dx_n)
        subprocess.run(
            [str(self._exe), "chol", str(k), repr(damp), repr(alpha), str(flags),
             str(p / "ch_h.bin"), str(p / "ch_dx.bin"),
             str(p / "ch_u.bin"), str(p / "ch_p.bin"),
             str(p / "ch_st.bin"), str(p / "ch_damp.bin")],
            check=True,
        )
        return (
            _read_f64(p / "ch_u.bin", k, k),
            _read_f64(p / "ch_p.bin", k, k),
            _read_i32(p / "ch_st.bin")[0],
            _read_f64(p / "ch_damp.bin", 1, 1)[0][0],
        )

    def _run_step(
        self, mode: str, w_raw: list[list[float]], u: list[list[float]],
        p_mat: list[list[float]] | None, sc: list[float], beta: float,
        flags: int = 0, h_out: list[list[float]] | None = None,
    ) -> list[list[float]]:
        n, k = len(w_raw), len(w_raw[0])
        p = self._root
        _write_f32(p / "st_wr.bin", w_raw)
        _write_f64(p / "st_u.bin", u)
        _write_f64(p / "st_p.bin", p_mat if p_mat is not None else _zeros(k, k))
        _write_f32(p / "st_sc.bin", sc)
        args = [
            str(self._exe), "step_t" if mode == "tile16" else "step_s",
            str(n), str(k), repr(beta), str(flags), "1" if p_mat is not None else "0",
        ]
        if mode == "tile16":
            _write_f64(p / "st_ho.bin", h_out if h_out is not None else _zeros(n, n))
            args += ["1" if h_out is not None else "0"]
        args += [str(p / "st_wr.bin"), str(p / "st_u.bin"), str(p / "st_p.bin")]
        if mode == "tile16":
            args += [str(p / "st_ho.bin")]
        args += [str(p / "st_sc.bin"), str(p / "st_q.bin")]
        subprocess.run(args, check=True)
        return _read_f32(p / "st_q.bin", n, k)

    def test_01_chol_inv_dead_channels_and_auto_damp_escalation(self) -> None:
        rng = random.Random(101)
        k = 36  # non-multiple-of-8 tail
        a = _randn_mat(rng, k, k)
        h = _mm(a, _tr(a))
        for i in range(k):
            for j in range(k):
                h[i][j] += rng.gauss(0.0, 0.3)
        dx = _randn_mat(rng, k, k, 0.25)
        dead_idx = [3, 11, 24, 35]
        for di in dead_idx:
            h[di][di] = -1e-4
            for j in range(k):
                dx[di][j] = 99.0
                dx[j][di] = -77.0
        h_n, dx_n, dead_mask, mean_d = self._run_prep(h, dx, 0.05)
        live_diags = [0.5 * (h[i][i] + h[i][i]) for i in range(k) if i not in dead_idx]
        self.assertEqual([i for i, v in enumerate(dead_mask) if v != 0], dead_idx)
        self.assertAlmostEqual(mean_d, sum(live_diags) / len(live_diags), places=11)
        for di in dead_idx:
            self.assertEqual(h_n[di][di], 1.0)
            self.assertEqual(max(abs(h_n[di][j]) for j in range(k) if j != di), 0.0)
            self.assertEqual(max(abs(dx_n[di][j]) for j in range(k)), 0.0)
            self.assertEqual(max(abs(dx_n[j][di]) for j in range(k)), 0.0)

        u, p_mat, st, used_d = self._run_chol(h_n, dx_n, 0.05, 0.25, flags=0)
        self.assertEqual(st, 0)
        self.assertAlmostEqual(used_d, 0.05, places=12)
        self.assertEqual(max(abs(u[i][j]) for i in range(k) for j in range(i)), 0.0)
        self.assertLess(_max_abs_diff(_mm(_tr(u), u), _inv_spd(h_n)), 1e-10)
        p_ref = _mm(_triu1(_mm(dx_n, _tr(u))), u)
        p_ref = [[0.25 * v for v in row] for row in p_ref]
        self.assertLess(_max_abs_diff(p_mat, p_ref), 1e-10)

        # Auto-damp escalation: live eigenmode at -0.04 fails at 0.01, succeeds at 0.05 (5x)
        q_orth = _orth_mat(rng, k)
        eigs = [0.5 + (1.5 * i) / (k - 1) for i in range(k)]
        eigs[0] = -0.04
        qd = [[q_orth[i][j] * eigs[j] for j in range(k)] for i in range(k)]
        h_indef = _mm(qd, _tr(q_orth))
        u_e, _pe, st_e, used_e = self._run_chol(h_indef, _zeros(k, k), 0.01, 0.0, flags=0)
        self.assertEqual(st_e, 0)
        self.assertGreaterEqual(used_e, 0.05 - 1e-12)
        h_eff = [[h_indef[i][j] + ((used_e - 0.01) if i == j else 0.0) for j in range(k)] for i in range(k)]
        self.assertLess(_max_abs_diff(_mm(_tr(u_e), u_e), _inv_spd(h_eff)), 1e-10)

    def test_02_gptaq_foem_beats_rtn_and_mutants_and_rank_def(self) -> None:
        rng = random.Random(42)
        n, k, m_cal, m_val = 24, 48, 256, 384
        u_s = _orth_mat(rng, k)
        v_s = _orth_mat(rng, k)
        spec = [4.0 * ((0.2 / 4.0) ** (i / (k - 1))) for i in range(k)]
        us = [[u_s[i][j] * spec[j] for j in range(k)] for i in range(k)]
        sqrt_cov = _mm(us, v_s)

        x_fp_cal = _mm(sqrt_cov, _randn_mat(rng, k, m_cal))
        x_fp_val = _mm(sqrt_cov, _randn_mat(rng, k, m_val))
        noise_cal = _mm(sqrt_cov, _randn_mat(rng, k, m_cal))
        noise_val = _mm(sqrt_cov, _randn_mat(rng, k, m_val))
        x_q_cal = [[0.96 * x_fp_cal[i][t] + 0.15 * noise_cal[i][t] for t in range(m_cal)] for i in range(k)]
        x_q_val = [[0.96 * x_fp_val[i][t] + 0.15 * noise_val[i][t] for t in range(m_val)] for i in range(k)]
        w_fp = _randn_mat(rng, n, k, 0.5)
        s = [_f32(max(abs(v) for v in row) / 7.0) for row in w_fp]
        w_raw = [[_f32(w_fp[r][c] + rng.gauss(0.0, 0.02)) for c in range(k)] for r in range(n)]

        h = _mm(x_q_cal, _tr(x_q_cal))
        d_x = [[x_fp_cal[i][t] - x_q_cal[i][t] for t in range(m_cal)] for i in range(k)]
        dx = _mm(d_x, _tr(x_q_cal))
        h_n, dx_n, _dm, _md = self._run_prep(h, dx, 0.05)
        u, p_mat, st, _ud = self._run_chol(h_n, dx_n, 0.05, 0.25, flags=0)
        self.assertEqual(st, 0)

        q_s = self._run_step("scalar", w_raw, u, p_mat, s, beta=0.20)
        q_t = self._run_step("tile16", w_raw, u, p_mat, s, beta=0.20)
        self.assertLess(_max_abs_diff(q_s, _cpu_ldlq_ref(w_raw, u, p_mat, s, b=1, beta=0.20)), 1e-5)
        self.assertLess(_max_abs_diff(q_t, _cpu_ldlq_ref(w_raw, u, p_mat, s, b=16, beta=0.20)), 1e-5)

        q_rtn = [[_q_int4_val(w_raw[r][c], s[r]) for c in range(k)] for r in range(n)]
        mse_rtn, p999_rtn = _eval_e2e(w_fp, q_rtn, x_fp_val, x_q_val)
        mse_s, p999_s = _eval_e2e(w_fp, q_s, x_fp_val, x_q_val)
        mse_t, p999_t = _eval_e2e(w_fp, q_t, x_fp_val, x_q_val)
        self.assertLess(mse_s, mse_rtn)
        self.assertLess(p999_s, p999_rtn)
        self.assertLess(mse_t, mse_rtn)
        self.assertLess(p999_t, p999_rtn)

        # Explicit M1 mutants: disabling boundary pullback & taking W1_pre post-mutation
        q_npb = _cpu_ldlq_ref(w_raw, u, p_mat, s, b=16, beta=0.20, pullback=False)
        q_pm = _cpu_ldlq_ref(w_raw, u, p_mat, s, b=16, beta=0.20, post_mut_w1=True)
        mse_npb, _p999_npb = _eval_e2e(w_fp, q_npb, x_fp_val, x_q_val)
        mse_pm, p999_pm = _eval_e2e(w_fp, q_pm, x_fp_val, x_q_val)
        self.assertGreater(_max_abs_diff(q_t, q_npb), 0.0)
        self.assertGreater(mse_npb, mse_t)
        self.assertGreater(mse_pm, mse_t)
        self.assertGreater(p999_pm, p999_t)

        # Rank-deficient N < K holdout guard (d=0.05 vs d=0.01/alpha=1.0)
        m_small = 16
        x_fp_sm = _mm(sqrt_cov, _randn_mat(rng, k, m_small))
        noise_sm = _mm(sqrt_cov, _randn_mat(rng, k, m_small))
        x_q_sm = [[0.96 * x_fp_sm[i][t] + 0.15 * noise_sm[i][t] for t in range(m_small)] for i in range(k)]
        d_sm = [[x_fp_sm[i][t] - x_q_sm[i][t] for t in range(m_small)] for i in range(k)]
        h_rd = _mm(x_q_sm, _tr(x_q_sm))
        dx_rd = _mm(d_sm, _tr(x_q_sm))
        hn_safe, dxn_safe, _, _ = self._run_prep(h_rd, dx_rd, 0.05)
        u_safe, p_safe, st1, _ = self._run_chol(hn_safe, dxn_safe, 0.05, 0.25, flags=0)
        hn_over, dxn_over, _, _ = self._run_prep(h_rd, dx_rd, 0.01)
        u_over, p_over, st2, _ = self._run_chol(hn_over, dxn_over, 0.01, 1.0, flags=0)
        self.assertEqual((st1, st2), (0, 0))
        q_safe = self._run_step("tile16", w_raw, u_safe, p_safe, s, beta=0.20)
        q_over = self._run_step("tile16", w_raw, u_over, p_over, s, beta=0.0)
        mse_safe, _ = _eval_e2e(w_fp, q_safe, x_fp_val, x_q_val)
        mse_over, _ = _eval_e2e(w_fp, q_over, x_fp_val, x_q_val)
        self.assertLess(mse_safe, mse_over)

    def test_03_routed_expert_forces_p_zero_and_yaqa_two_sided(self) -> None:
        rng = random.Random(23)
        n, k = 32, 32
        a = _randn_mat(rng, k, k)
        h = _mm(a, _tr(a))
        dx = _randn_mat(rng, k, k, 0.5)
        h_n, dx_n, _, _ = self._run_prep(h, dx, 0.05)
        u, p_routed, st, _ = self._run_chol(h_n, dx_n, 0.05, 0.25, flags=1)
        self.assertEqual(st, 0)
        self.assertEqual(max(abs(v) for row in p_routed for v in row), 0.0)

        w_raw = [[_f32(rng.gauss(0.0, 0.4)) for _ in range(k)] for _ in range(n)]
        s = [_f32(max(abs(v) for v in row) / 7.0) for row in w_raw]
        p_adv = _triu1(_randn_mat(rng, k, k, 2.0))
        for m in ("scalar", "tile16"):
            q_flag = self._run_step(m, w_raw, u, p_adv, s, beta=0.20, flags=1)
            q_nop = self._run_step(m, w_raw, u, None, s, beta=0.20, flags=0)
            q_nob = self._run_step(m, w_raw, u, None, s, beta=0.0, flags=0)
            self.assertEqual(q_flag, q_nop)
            self.assertGreater(_max_abs_diff(q_flag, q_nob), 0.0)

        # H_out == I invariant: 2-sided YAQA MUST preserve H_in/beta identically (q_2s(I) == q_1s).
        h_eye = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
        q_1s = self._run_step("tile16", w_raw, u, None, s, beta=0.20, flags=1, h_out=None)
        q_eye = self._run_step("tile16", w_raw, u, None, s, beta=0.20, flags=1, h_out=h_eye)
        self.assertLess(_max_abs_diff(q_eye, q_1s), 1e-6)

        ao = _randn_mat(rng, n, n, 0.45)
        for i in range(n):
            ao[i][i] += 1.0
        h_out = _mm(ao, _tr(ao))
        q_2s = self._run_step("tile16", w_raw, u, None, s, beta=0.20, flags=1, h_out=h_out)
        q_2s_ref = _zeros(n, k)
        q_hout_only = _zeros(n, k)
        for r in range(n):
            sr = _f32(s[r])
            w_comp = [
                _f32(w_raw[r][c] + sum((h_out[r][sv] / h_out[r][r]) * (w_raw[sv][c] - q_2s_ref[sv][c]) for sv in range(r)))
                for c in range(k)
            ]
            q_2s_ref[r] = _cpu_ldlq_ref([w_raw[r]], u, None, [sr], b=16, beta=0.20, w_init=[w_comp])[0]
            for c in range(k):
                acc_o = sum((h_out[r][sv] / h_out[r][r]) * (w_raw[sv][c] - q_hout_only[sv][c]) for sv in range(r))
                q_hout_only[r][c] = _f32(_q_int4_val(_f32(w_raw[r][c] + acc_o), sr))
        self.assertLess(_max_abs_diff(q_2s, q_2s_ref), 1e-5)

        def yaqa_loss(q: list[list[float]]) -> float:
            d = [[w_raw[i][j] - q[i][j] for j in range(k)] for i in range(n)]
            hd = _mm(h_out, d)
            dh = _mm(d, h_n)
            return sum(hd[i][j] * dh[i][j] for i in range(n) for j in range(k))

        self.assertLess(yaqa_loss(q_2s), yaqa_loss(q_1s))
        self.assertLess(yaqa_loss(q_2s), yaqa_loss(q_hout_only))

    def test_04_static_gates_and_4x_sanitize(self) -> None:
        dom = tomllib.loads((_REPO / "config" / "domains_and_naming.toml").read_text(encoding="utf-8"))
        cat = tomllib.loads((_REPO / "config" / "cuda" / "quant_catalog.toml").read_text(encoding="utf-8"))
        self.assertEqual(dom["op_domains"]["block_ldlq"], "ldlq")
        self.assertEqual(tuple(cat["modes"]["block_ldlq"]), _MODES)

        rng = random.Random(99)
        n, k = 16, 20
        a = _randn_mat(rng, k, k)
        h = _mm(a, _tr(a))
        h[3][3] = 0.0
        dx = _randn_mat(rng, k, k, 0.1)
        ao = _randn_mat(rng, n, n, 0.3)
        for i in range(n):
            ao[i][i] += 1.0
        ho = _mm(ao, _tr(ao))
        wr = [[_f32(rng.gauss(0.0, 0.3)) for _ in range(k)] for _ in range(n)]
        sc = [_f32(max(abs(v) for v in row) / 7.0) for row in wr]
        p = self._root
        _write_f64(p / "s_h.bin", h)
        _write_f64(p / "s_dx.bin", dx)
        _write_f64(p / "s_ho.bin", ho)
        _write_f32(p / "s_wr.bin", wr)
        _write_f32(p / "s_sc.bin", sc)

        for args in (
            ["prep", str(k), "0.05", str(p / "s_h.bin"), str(p / "s_dx.bin"),
             str(p / "s_ho2.bin"), str(p / "s_dx2.bin"), str(p / "s_dm.bin"), str(p / "s_md.bin")],
            ["chol", str(k), "0.05", "0.25", "0", str(p / "s_ho2.bin"), str(p / "s_dx2.bin"),
             str(p / "s_u.bin"), str(p / "s_p.bin"), str(p / "s_st.bin"), str(p / "s_ud.bin")],
            ["step_s", str(n), str(k), "0.20", "0", "1", str(p / "s_wr.bin"),
             str(p / "s_u.bin"), str(p / "s_p.bin"), str(p / "s_sc.bin"), str(p / "s_qs.bin")],
            ["step_t", str(n), str(k), "0.20", "0", "1", "1", str(p / "s_wr.bin"),
             str(p / "s_u.bin"), str(p / "s_p.bin"), str(p / "s_ho.bin"), str(p / "s_sc.bin"), str(p / "s_qt.bin")],
        ):
            san = subprocess.run(
                ["python3", str(_DIAG), "sanitize", "--", str(self._exe), *args],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(san.returncode, 0, f"4x sanitize failed on {args[0]}:\n{san.stdout}\n{san.stderr}")


if __name__ == "__main__":
    unittest.main()
