"""Live RTX 4060 Ti parity, involution, kurtosis, multi-slab, and sanitizer tests for `skel_basis_transform.cuh`."""
from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from gpu_diag_lib.codegen_basis_xform import (  # noqa: E402
    excess_kurtosis_fp64,
    flatquant_kron_fp64,
    fwht128_fp64,
    invert_matrix_fp64,
    kron_fwht_fp64,
    render_basis_xform_cu,
    rhad256_fp64,
)
from gpu_diag_lib.cuda_caps import probe_live_cuda_device  # noqa: E402
from gpu_diag_lib.ptxas_tool import nvcc_arch_flags  # noqa: E402

_DRIVER_SRC = r"""
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

__CODE_BODY__

#define CK(x) do { cudaError_t _e = (x); if (_e != cudaSuccess) { fprintf(stderr, "CUDA %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); return 2; } } while (0)

static std::vector<float> read_floats(int count) {
    std::vector<float> v(count);
    for (int i = 0; i < count; ++i) {
        if (scanf("%f", &v[i]) != 1) { v[i] = 0.0f; }
    }
    return v;
}

static void print_json_array(const std::vector<float>& v) {
    putchar('[');
    for (size_t i = 0; i < v.size(); ++i) {
        if (i) putchar(',');
        printf("%.9g", v[i]);
    }
    putchar(']');
}

static int run_one(const char* mode, int n_rows, int k_cols, int n_slabs, int aux_a, int aux_b, int is_inv, uint64_t seed, int dump_json) {
    size_t total = static_cast<size_t>(n_rows) * static_cast<size_t>(k_cols);
    std::vector<float> h_in(total), h_out(total), h_aux0, h_aux1;
    if (dump_json) {
        h_in = read_floats(static_cast<int>(total));
        if (strcmp(mode, "fwht128") == 0) h_aux0 = read_floats(k_cols);
        else if (strcmp(mode, "kron_fwht") == 0) h_aux0 = read_floats(aux_a * aux_a);
        else if (strcmp(mode, "flatquant_kron") == 0) { h_aux0 = read_floats(aux_a * aux_a); h_aux1 = read_floats(aux_b * aux_b); }
    } else {
        for (size_t i = 0; i < total; ++i) h_in[i] = static_cast<float>((static_cast<int>(i % 29) - 14)) * 0.1f;
        if (strcmp(mode, "fwht128") == 0) h_aux0.assign(k_cols, 1.0f);
        else if (strcmp(mode, "kron_fwht") == 0) {
            h_aux0.assign(aux_a * aux_a, 0.0f);
            for (int i = 0; i < aux_a; ++i) h_aux0[i * aux_a + i] = 1.0f;
        } else if (strcmp(mode, "flatquant_kron") == 0) {
            h_aux0.assign(aux_a * aux_a, 0.0f);
            h_aux1.assign(aux_b * aux_b, 0.0f);
            for (int i = 0; i < aux_a; ++i) h_aux0[i * aux_a + i] = 1.0f;
            for (int i = 0; i < aux_b; ++i) h_aux1[i * aux_b + i] = 1.0f;
        }
    }

    float *d_in = nullptr, *d_out = nullptr, *d_a0 = nullptr, *d_a1 = nullptr;
    CK(cudaMalloc(&d_in, total * sizeof(float)));
    CK(cudaMalloc(&d_out, total * sizeof(float)));
    if (!h_aux0.empty()) { CK(cudaMalloc(&d_a0, h_aux0.size() * sizeof(float))); CK(cudaMemcpy(d_a0, h_aux0.data(), h_aux0.size() * sizeof(float), cudaMemcpyHostToDevice)); }
    if (!h_aux1.empty()) { CK(cudaMalloc(&d_a1, h_aux1.size() * sizeof(float))); CK(cudaMemcpy(d_a1, h_aux1.data(), h_aux1.size() * sizeof(float), cudaMemcpyHostToDevice)); }

    int base_s = n_rows / n_slabs;
    int rem_s = n_rows % n_slabs;
    int roff = 0;
    for (int s = 0; s < n_slabs; ++s) {
        int sr = base_s + (s < rem_s ? 1 : 0);
        if (sr <= 0) continue;
        size_t off_e = static_cast<size_t>(roff) * static_cast<size_t>(k_cols);
        size_t cnt_e = static_cast<size_t>(sr) * static_cast<size_t>(k_cols);
        CK(cudaMemcpy(d_in, h_in.data() + off_e, cnt_e * sizeof(float), cudaMemcpyHostToDevice));
        if (strcmp(mode, "fwht128") == 0) {
            gpu_triage_cg::k_quant_basis_fwht128<128><<<sr, 128>>>(d_in, d_a0, d_out, roff, sr, k_cols, is_inv);
        } else if (strcmp(mode, "kron_fwht") == 0) {
            gpu_triage_cg::k_quant_basis_kron_fwht<128><<<sr, 128>>>(d_in, d_a0, d_out, roff, sr, k_cols, aux_a, is_inv);
        } else if (strcmp(mode, "rhad256") == 0) {
            gpu_triage_cg::k_quant_basis_rhad256<128><<<sr, 128>>>(d_in, d_out, seed, roff, sr, k_cols, is_inv);
        } else {
            gpu_triage_cg::k_quant_basis_flatquant_kron<128><<<sr, 128>>>(d_in, d_a0, d_a1, d_out, roff, sr, k_cols, aux_a, aux_b);
        }
        CK(cudaGetLastError());
        CK(cudaMemcpy(h_out.data() + off_e, d_out, cnt_e * sizeof(float), cudaMemcpyDeviceToHost));
        roff += sr;
    }
    CK(cudaDeviceSynchronize());
    if (dump_json) {
        print_json_array(h_out);
        putchar('\n');
    }
    CK(cudaFree(d_in)); CK(cudaFree(d_out));
    if (d_a0) CK(cudaFree(d_a0));
    if (d_a1) CK(cudaFree(d_a1));
    return 0;
}

int main(int argc, char** argv) {
    if (argc >= 2 && strcmp(argv[1], "sanitize") == 0) {
        int rc = 0;
        rc |= run_one("fwht128", 1, 128, 1, 0, 0, 0, 0ULL, 0);
        rc |= run_one("fwht128", 17, 256, 3, 0, 0, 1, 0ULL, 0);
        rc |= run_one("kron_fwht", 16, 768, 2, 6, 0, 0, 0ULL, 0);
        rc |= run_one("rhad256", 16, 512, 2, 0, 0, 1, 0x51A7F00DULL, 0);
        rc |= run_one("flatquant_kron", 16, 256, 2, 16, 16, 0, 0ULL, 0);
        return rc;
    }
    const char* mode = argv[1];
    int n_rows = atoi(argv[2]);
    int k_cols = atoi(argv[3]);
    int n_slabs = atoi(argv[4]);
    int aux_a = atoi(argv[5]);
    int aux_b = atoi(argv[6]);
    int is_inv = atoi(argv[7]);
    uint64_t seed = strtoull(argv[8], nullptr, 10);
    return run_one(mode, n_rows, k_cols, n_slabs, aux_a, aux_b, is_inv, seed, 1);
}
"""


def _ortho_matrix(n: int, seed: int) -> list[list[float]]:
    # Build deterministic orthonormal matrix via Householder reflection chain.
    mat = [[1.0 if r == c else 0.0 for c in range(n)] for r in range(n)]
    for k in range(n):
        v = [math.sin(0.73 * (k + 1) * (i + 2) + 0.31 * seed) for i in range(n)]
        norm = math.sqrt(sum(x * x for x in v))
        u = [x / norm for x in v]
        # H = I - 2 u u^T; apply H @ mat
        new_m = [[0.0] * n for _ in range(n)]
        for c in range(n):
            dot = sum(u[r] * mat[r][c] for r in range(n))
            for r in range(n):
                new_m[r][c] = mat[r][c] - 2.0 * u[r] * dot
        mat = new_m
    return mat


def _invertible_matrix(n: int, seed: int) -> list[list[float]]:
    # Diagonally dominant non-orthogonal invertible matrix to catch transpose bugs (M2).
    return [
        [(2.5 if r == c else 0.18 * math.sin(0.91 * (r * n + c + 1) + seed) + 0.07 * (1.0 if r < c else -1.0)) for c in range(n)]
        for r in range(n)
    ]


def _make_rows(n_rows: int, k_cols: int, seed: int) -> list[list[float]]:
    return [
        [math.sin(0.17 * (r * 31 + c * 7 + seed)) + 0.35 * math.cos(0.11 * (r * 13 + c * 5)) for c in range(k_cols)]
        for r in range(n_rows)
    ]


def _max_abs_diff(a: list[list[float]], b: list[list[float]]) -> float:
    return max(abs(x - y) for ra, rb in zip(a, b, strict=True) for x, y in zip(ra, rb, strict=True))


class TestBasisTransformFourBases(unittest.TestCase):
    _tmp: tempfile.TemporaryDirectory[str] | None = None
    _exe: Path | None = None

    @classmethod
    def tearDownClass(cls) -> None:
        if cls._tmp is not None:
            cls._tmp.cleanup()
            cls._tmp = None
        cls._exe = None

    @classmethod
    def _ensure_driver(cls) -> Path:
        if cls._exe is not None:
            return cls._exe
        dev = probe_live_cuda_device()
        nvcc = shutil.which("nvcc")
        if dev is None or int(dev.get("sm_num") or 0) < 89 or not nvcc:
            raise unittest.SkipTest("requires live sm_89+ GPU and nvcc")
        cls._tmp = tempfile.TemporaryDirectory(prefix="cg_r82b_drv_")
        src_p = Path(cls._tmp.name) / "drv.cu"
        exe_p = Path(cls._tmp.name) / "drv"
        body = render_basis_xform_cu(mode="all", block_threads=128)
        src_p.write_text(_DRIVER_SRC.replace("__CODE_BODY__", body), encoding="utf-8")
        r = subprocess.run(
            [nvcc, "-O3", "-std=c++20", *nvcc_arch_flags("sm_89"), str(src_p), "-o", str(exe_p)],
            text=True, capture_output=True, check=False, timeout=120,
        )
        if r.returncode != 0:
            raise AssertionError(f"nvcc driver build failed:\n{r.stderr}")
        cls._exe = exe_p
        return exe_p

    def _run_gpu(
        self, mode: str, rows: list[list[float]], *,
        n_slabs: int = 1, aux0: list[float] | None = None, aux1: list[float] | None = None,
        aux_a: int = 0, aux_b: int = 0, is_inv: int = 0, seed: int = 0,
    ) -> list[list[float]]:
        exe = self._ensure_driver()
        n_rows = len(rows)
        k_cols = len(rows[0])
        tokens = [f"{v:.9g}" for row in rows for v in row]
        if aux0:
            tokens.extend(f"{v:.9g}" for v in aux0)
        if aux1:
            tokens.extend(f"{v:.9g}" for v in aux1)
        r = subprocess.run(
            [str(exe), mode, str(n_rows), str(k_cols), str(n_slabs), str(aux_a), str(aux_b), str(is_inv), str(seed)],
            input="\n".join(tokens) + "\n",
            text=True, capture_output=True, check=False, timeout=60,
        )
        self.assertEqual(r.returncode, 0, f"driver failed ({mode}):\n{r.stderr}")
        flat = json.loads(r.stdout.strip())
        return [flat[i * k_cols : (i + 1) * k_cols] for i in range(n_rows)]

    def test_rhad256_and_fwht128_parity_involution_and_kurtosis(self) -> None:
        n_rows, k_cols, rad_seed = 16, 256, 0x51A7F00D
        rows = _make_rows(n_rows, k_cols, seed=3)
        signs = [-1.0 if ((i * 13 + 5) & 3) in (1, 2) else 1.0 for i in range(k_cols)]

        # FWHT-128 with explicit sign vector S: fwd = H(S*x), inv = S*H(y)
        fwd_f = self._run_gpu("fwht128", rows, aux0=signs, is_inv=0)
        fwd_f_multi = self._run_gpu("fwht128", rows, n_slabs=4, aux0=signs, is_inv=0)
        cpu_f = fwht128_fp64(rows, signs=signs, is_inverse=False)
        self.assertLess(_max_abs_diff(fwd_f, cpu_f), 1.0e-5)
        self.assertEqual(fwd_f, fwd_f_multi, "fwht128 1-slab != 4-slab")
        inv_f = self._run_gpu("fwht128", fwd_f, aux0=signs, is_inv=1)
        self.assertLess(_max_abs_diff(inv_f, rows), 1.0e-5)

        # RHAD-256 with deterministic rad_seed: fwd = H_256(S*x), inv = S*H_256(y)
        fwd_r = self._run_gpu("rhad256", rows, is_inv=0, seed=rad_seed)
        fwd_r_multi = self._run_gpu("rhad256", rows, n_slabs=4, is_inv=0, seed=rad_seed)
        cpu_r = rhad256_fp64(rows, rad_seed=rad_seed, is_inverse=False)
        self.assertLess(_max_abs_diff(fwd_r, cpu_r), 1.0e-5)
        self.assertEqual(fwd_r, fwd_r_multi, "rhad256 1-slab != 4-slab")
        inv_r = self._run_gpu("rhad256", fwd_r, is_inv=1, seed=rad_seed)
        self.assertLess(_max_abs_diff(inv_r, rows), 1.0e-5)
        # Wrong sign order (running forward again with non-trivial S) must NOT recover rows.
        bad_inv = self._run_gpu("rhad256", fwd_r, is_inv=0, seed=rad_seed)
        self.assertGreater(_max_abs_diff(bad_inv, rows), 0.1)

        # Kurtosis reduction on spiky outlier matrix.
        spiky = [[0.01 * math.sin(0.3 * (r * 17 + c)) for c in range(k_cols)] for r in range(8)]
        for r in range(8):
            spiky[r][r * 7] = 12.0
        k_before = excess_kurtosis_fp64(spiky)
        k_after = excess_kurtosis_fp64(self._run_gpu("rhad256", spiky, is_inv=0, seed=rad_seed))
        self.assertGreater(k_before, 20.0)
        self.assertLess(k_after, k_before * 0.2, f"RHAD-256 failed to suppress outlier kurtosis: {k_before} -> {k_after}")

    def test_flatquant_kronecker_parity_and_inverse_roundtrip(self) -> None:
        for pl_d, pr_d in ((16, 16), (8, 32)):
            k_cols = pl_d * pr_d
            rows = _make_rows(12, k_cols, seed=pl_d + pr_d)
            p_l = _invertible_matrix(pl_d, seed=11)
            p_r = _invertible_matrix(pr_d, seed=29)
            p_l_inv = invert_matrix_fp64(p_l)
            p_r_inv = invert_matrix_fp64(p_r)
            flat_pl = [v for r in p_l for v in r]
            flat_pr = [v for r in p_r for v in r]
            flat_pli = [v for r in p_l_inv for v in r]
            flat_pri = [v for r in p_r_inv for v in r]

            gpu_fwd = self._run_gpu("flatquant_kron", rows, aux0=flat_pl, aux1=flat_pr, aux_a=pl_d, aux_b=pr_d)
            gpu_fwd_multi = self._run_gpu("flatquant_kron", rows, n_slabs=3, aux0=flat_pl, aux1=flat_pr, aux_a=pl_d, aux_b=pr_d)
            cpu_fwd = flatquant_kron_fp64(rows, p_l, p_r)
            self.assertLess(_max_abs_diff(gpu_fwd, cpu_fwd), 1.0e-5, f"FlatQuant ({pl_d},{pr_d}) fwd mismatch")
            self.assertEqual(gpu_fwd, gpu_fwd_multi, f"FlatQuant ({pl_d},{pr_d}) 1-slab != 3-slab")

            gpu_inv = self._run_gpu("flatquant_kron", gpu_fwd, aux0=flat_pli, aux1=flat_pri, aux_a=pl_d, aux_b=pr_d)
            self.assertLess(_max_abs_diff(gpu_inv, rows), 1.0e-5, f"FlatQuant ({pl_d},{pr_d}) round-trip failed")

    def test_kron_fwht_non_pow2_k768_parity_and_involution(self) -> None:
        kron_m = 6
        k_cols = kron_m * 128  # 768 (non-power-of-2)
        rows = _make_rows(12, k_cols, seed=41)
        q_mat = _ortho_matrix(kron_m, seed=7)
        flat_q = [v for r in q_mat for v in r]

        gpu_fwd = self._run_gpu("kron_fwht", rows, aux0=flat_q, aux_a=kron_m, is_inv=0)
        gpu_fwd_multi = self._run_gpu("kron_fwht", rows, n_slabs=3, aux0=flat_q, aux_a=kron_m, is_inv=0)
        cpu_fwd = kron_fwht_fp64(rows, kron_m, q_mat=q_mat, is_inverse=False)
        self.assertLess(_max_abs_diff(gpu_fwd, cpu_fwd), 1.0e-5)
        self.assertEqual(gpu_fwd, gpu_fwd_multi, "kron_fwht 1-slab != 3-slab")

        gpu_inv = self._run_gpu("kron_fwht", gpu_fwd, aux0=flat_q, aux_a=kron_m, is_inv=1)
        self.assertLess(_max_abs_diff(gpu_inv, rows), 1.0e-5)

    def test_static_gates_ptxas_faial_hygiene_and_four_tool_sanitize(self) -> None:
        exe = self._ensure_driver()
        with tempfile.TemporaryDirectory(prefix="cg_r82b_stat_") as td:
            for mode in ("fwht128", "kron_fwht", "rhad256", "flatquant_kron"):
                cu = Path(td) / f"basis_{mode}.cu"
                cu.write_text(render_basis_xform_cu(mode=mode, block_threads=128), encoding="utf-8")
                hyg = subprocess.run([sys.executable, str(SCRIPTS / "gpu_diag.py"), "hygiene", str(cu), "--strict"], text=True, capture_output=True, check=False)
                self.assertEqual(hyg.returncode, 0, f"hygiene failed ({mode}):\n{hyg.stdout}\n{hyg.stderr}")
                ptx = subprocess.run([sys.executable, str(SCRIPTS / "gpu_diag.py"), "ptxas-matrix", str(cu), "--archs", "sm_89", "--max-regs", "64"], text=True, capture_output=True, check=False)
                self.assertEqual(ptx.returncode, 0, f"ptxas failed ({mode}):\n{ptx.stdout}\n{ptx.stderr}")
                fai = subprocess.run([sys.executable, str(SCRIPTS / "gpu_diag.py"), "faial", str(cu), "--mode", "all", "--strict-cost"], text=True, capture_output=True, check=False)
                self.assertEqual(fai.returncode, 0, f"faial failed ({mode}):\n{fai.stdout}\n{fai.stderr}")
        san = subprocess.run([sys.executable, str(SCRIPTS / "gpu_diag.py"), "sanitize", "--", str(exe), "sanitize"], text=True, capture_output=True, check=False, timeout=120)
        self.assertEqual(san.returncode, 0, f"4x compute-sanitizer failed:\n{san.stdout}\n{san.stderr}")


if __name__ == "__main__":
    unittest.main()
