"""Live RTX 4060 Ti parity, affine invariance, fail-closed, codegen --verify, and bundle tests for `flatquant_kron_quant`."""
from __future__ import annotations

import json
import math
import pathlib
import random
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.gpu_diag_lib.codegen_basis_xform import (  # noqa: E402
    flatquant_kron_fp64,
    invert_matrix_fp64,
)
from scripts.gpu_diag_lib.codegen_bundle import (  # noqa: E402
    parse_model_traits,
    plan_fusion_bundle,
)
from scripts.gpu_diag_lib.ptxas_tool import nvcc_arch_flags  # noqa: E402

_DRIVER_TMPL = r"""
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <string>
#include <vector>
#include <cuda_runtime.h>

#define CK(expr) do { \
    cudaError_t _e = (expr); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s at line %d: %s\n", #expr, __LINE__, cudaGetErrorString(_e)); \
        return 2; \
    } \
} while (0)

template <typename T>
static bool read_vec(const char* path, std::vector<T>& out, size_t count) {
    out.resize(count);
    FILE* f = fopen(path, "rb");
    if (!f) return false;
    const size_t got = fread(out.data(), sizeof(T), count, f);
    fclose(f);
    return got == count;
}

template <typename T>
static bool write_vec(const char* path, const std::vector<T>& data) {
    FILE* f = fopen(path, "wb");
    if (!f) return false;
    const size_t put = fwrite(data.data(), sizeof(T), data.size(), f);
    fclose(f);
    return put == data.size();
}

int main(int argc, char** argv) {
    if (argc < 8) {
        fprintf(stderr, "usage: %s n_rows d_dim p_l p_r x.bin basis.bin out_prefix [null_basis]\n", argv[0]);
        return 1;
    }
    const int n_rows = atoi(argv[1]);
    const int d_dim = atoi(argv[2]);
    const int p_l = atoi(argv[3]);
    const int p_r = atoi(argv[4]);
    const bool use_null_basis = (argc >= 9 && atoi(argv[8]) != 0);

    std::vector<float> h_x, h_basis;
    if (!read_vec(argv[5], h_x, static_cast<size_t>(n_rows) * static_cast<size_t>(d_dim))) return 3;
    const size_t basis_cnt = static_cast<size_t>(p_l) * static_cast<size_t>(p_l) + static_cast<size_t>(p_r) * static_cast<size_t>(p_r);
    if (!use_null_basis && !read_vec(argv[6], h_basis, basis_cnt)) return 3;

    const size_t y_words = static_cast<size_t>(n_rows) * static_cast<size_t>(d_dim >> 2);
    float *d_x = nullptr, *d_basis = nullptr, *d_sc = nullptr;
    uint32_t* d_yq = nullptr;
    CK(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
    CK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));
    if (!use_null_basis) {
        CK(cudaMalloc(&d_basis, h_basis.size() * sizeof(float)));
        CK(cudaMemcpy(d_basis, h_basis.data(), h_basis.size() * sizeof(float), cudaMemcpyHostToDevice));
    }
    CK(cudaMalloc(&d_yq, y_words * sizeof(uint32_t)));
    CK(cudaMalloc(&d_sc, static_cast<size_t>(n_rows) * sizeof(float)));
    CK(cudaMemset(d_yq, 0, y_words * sizeof(uint32_t)));
    CK(cudaMemset(d_sc, 0x7F, static_cast<size_t>(n_rows) * sizeof(float)));

    @@LAUNCH_CALL@@
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());

    std::vector<uint32_t> h_yq(y_words);
    std::vector<float> h_sc(static_cast<size_t>(n_rows));
    CK(cudaMemcpy(h_yq.data(), d_yq, y_words * sizeof(uint32_t), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_sc.data(), d_sc, static_cast<size_t>(n_rows) * sizeof(float), cudaMemcpyDeviceToHost));

    std::string pfx(argv[7]);
    if (!write_vec((pfx + "_yq.bin").c_str(), h_yq)) return 5;
    if (!write_vec((pfx + "_sc.bin").c_str(), h_sc)) return 5;

    CK(cudaFree(d_x));
    if (d_basis) CK(cudaFree(d_basis));
    CK(cudaFree(d_yq));
    CK(cudaFree(d_sc));
    return 0;
}
"""


def _has_live_gpu() -> bool:
    return shutil.which("nvidia-smi") is not None and shutil.which("nvcc") is not None


def _pack_f32(vals: list[float]) -> bytes:
    return struct.pack(f"<{len(vals)}f", *vals)


def _cosine_sim(ref: list[float], est: list[float]) -> float:
    dot = sum(a * b for a, b in zip(ref, est, strict=True))
    nr = math.sqrt(sum(a * a for a in ref))
    ne = math.sqrt(sum(b * b for b in est))
    if nr == 0.0 and ne == 0.0:
        return 1.0
    if nr == 0.0 or ne == 0.0:
        return 0.0
    return dot / (nr * ne)


def _tail_p999(ref: list[float], est: list[float]) -> float:
    rms = math.sqrt(sum(v * v for v in ref) / max(len(ref), 1))
    if rms <= 1e-18:
        return 0.0
    errs = sorted(abs(a - b) / rms for a, b in zip(ref, est, strict=True))
    return errs[min(len(errs) - 1, int(0.999 * (len(errs) - 1)))]


def _make_invertible_matrix(rng: random.Random, dim: int) -> list[list[float]]:
    """Build a random well-conditioned orthogonal matrix via Gram-Schmidt (non-commuting under swap)."""
    cols: list[list[float]] = []
    for _ in range(dim):
        v = [rng.gauss(0.0, 1.0) for _ in range(dim)]
        for q in cols:
            dot = sum(a * b for a, b in zip(v, q, strict=True))
            v = [a - dot * b for a, b in zip(v, q, strict=True)]
        norm = math.sqrt(sum(a * a for a in v))
        cols.append([a / norm for a in v])
    return [[cols[c][r] for c in range(dim)] for r in range(dim)]


def _transpose(mat: list[list[float]]) -> list[list[float]]:
    rows = len(mat)
    cols = len(mat[0])
    return [[mat[r][c] for r in range(rows)] for c in range(cols)]


def _unpack_i8x4_scaled(raw_yq: bytes, raw_sc: bytes, n_rows: int, d_dim: int) -> list[list[float]]:
    q_bytes = list(struct.unpack(f"<{n_rows * d_dim}b", raw_yq))
    scales = list(struct.unpack(f"<{n_rows}f", raw_sc))
    return [
        [float(q_bytes[r * d_dim + c]) * scales[r] for c in range(d_dim)]
        for r in range(n_rows)
    ]


def _extract_first_kernel_name(cu_src: str) -> str:
    m = re.search(r'extern\s+"C"\s+__global__.*?void\s+(\w+)\s*\(', cu_src, re.DOTALL)
    if m is None:
        raise RuntimeError("Could not locate extern C __global__ kernel in generated .cu")
    return m.group(1)


class TestFlatquantKronNormAndBundle(unittest.TestCase):
    def test_bundle_plan_emits_flatquant_kron_quant(self) -> None:
        traits = parse_model_traits("rot=flatquant_kron")
        self.assertEqual(traits["rot"], "flatquant_kron")
        plan = plan_fusion_bundle(
            sm="sm_89",
            profile="llm_dense",
            fusion_level="L1",
            model_traits="rot=flatquant_kron",
        )
        norm_specs = [s for s in plan["kernels"] if s["role"] == "norm_rot_quant"]
        self.assertEqual(len(norm_specs), 1, f"Expected norm_rot_quant role in plan: {plan['kernels']}")
        self.assertEqual(norm_specs[0]["op"], "norm_quant")
        self.assertEqual(norm_specs[0]["epilogue"], "flatquant_kron_quant")
        self.assertEqual(norm_specs[0]["k_dim"], 256)

        src = (REPO_ROOT / "templates" / "backends" / "cuda" / "skel_norm_quant_epi.cuh").read_text(encoding="utf-8")
        self.assertNotRegex(src, r"#\s*if.*__CUDA_ARCH__")

    def test_codegen_verify_and_reg_cap_sm89(self) -> None:
        with tempfile.TemporaryDirectory(prefix="fqkron_cg_") as td:
            out_cu = pathlib.Path(td) / "fqkron.cu"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "gpu_diag.py"),
                    "codegen",
                    "--op",
                    "norm_quant",
                    "--epilogue",
                    "flatquant_kron_quant",
                    "--sm",
                    "sm_89",
                    "-K",
                    "256",
                    "-o",
                    str(out_cu),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"codegen --verify failed:\n{proc.stdout}\n{proc.stderr}")
            ptx_proc = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "gpu_diag.py"),
                    "ptxas-matrix",
                    str(out_cu),
                    "--archs",
                    "sm_89",
                    "--max-regs",
                    "48",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(ptx_proc.returncode, 0, f"ptxas-matrix --max-regs 48 failed:\n{ptx_proc.stdout}\n{ptx_proc.stderr}")

    def test_live_rtx_4060ti_parity_invariance_and_negatives(self) -> None:
        if not _has_live_gpu():
            self.skipTest("Live CUDA GPU required")
        rng = random.Random(20261231)
        with tempfile.TemporaryDirectory(prefix="fqkron_live_") as td:
            tdir = pathlib.Path(td)
            gen_cu = tdir / "fqkron_gen.cu"
            subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "gpu_diag.py"),
                    "codegen",
                    "--op",
                    "norm_quant",
                    "--epilogue",
                    "flatquant_kron_quant",
                    "--sm",
                    "sm_89",
                    "-K",
                    "256",
                    "-o",
                    str(gen_cu),
                    "--no-verify",
                ],
                check=True,
                capture_output=True,
            )
            cu_src = gen_cu.read_text(encoding="utf-8")
            kname = _extract_first_kernel_name(cu_src)
            m_th = re.search(r"block\s*=\s*\((\d+),", cu_src)
            threads = int(m_th.group(1)) if m_th else 128
            launch = f"{kname}<<<n_rows, {threads}>>>(d_x, d_basis, d_yq, d_sc, n_rows, d_dim, p_l, p_r);"
            driver_cu = tdir / "fqkron_driver.cu"
            driver_exe = tdir / "fqkron_driver"
            driver_cu.write_text(cu_src + "\n" + _DRIVER_TMPL.replace("@@LAUNCH_CALL@@", launch), encoding="utf-8")
            proc_bld = subprocess.run(
                ["nvcc", "-std=c++17", "-O3", *nvcc_arch_flags("sm_89"), str(driver_cu), "-o", str(driver_exe)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_bld.returncode, 0, f"driver build failed:\n{proc_bld.stderr}")

            # 1) Parity vs CPU FP64 on (16, 16, D=256) and rectangular (16, 32, D=512).
            for p_l_dim, p_r_dim, n_rows in [(16, 16, 8), (16, 32, 8)]:
                d_dim = p_l_dim * p_r_dim
                p_l = _make_invertible_matrix(rng, p_l_dim)
                p_r = _make_invertible_matrix(rng, p_r_dim)
                x_rows = [[rng.gauss(0.0, 1.0) for _ in range(d_dim)] for _ in range(n_rows)]
                ref_rows = flatquant_kron_fp64(x_rows, p_l, p_r)

                basis_flat = [v for r in p_l for v in r] + [v for r in p_r for v in r]
                x_path = tdir / f"x_{p_l_dim}x{p_r_dim}.bin"
                b_path = tdir / f"b_{p_l_dim}x{p_r_dim}.bin"
                pfx = tdir / f"out_{p_l_dim}x{p_r_dim}"
                x_path.write_bytes(_pack_f32([v for r in x_rows for v in r]))
                b_path.write_bytes(_pack_f32(basis_flat))

                proc = subprocess.run(
                    [str(driver_exe), str(n_rows), str(d_dim), str(p_l_dim), str(p_r_dim), str(x_path), str(b_path), str(pfx)],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(proc.returncode, 0, f"run {p_l_dim}x{p_r_dim} failed:\n{proc.stderr}")
                gpu_rows = _unpack_i8x4_scaled(
                    pathlib.Path(f"{pfx}_yq.bin").read_bytes(),
                    pathlib.Path(f"{pfx}_sc.bin").read_bytes(),
                    n_rows,
                    d_dim,
                )
                flat_ref = [v for r in ref_rows for v in r]
                flat_gpu = [v for r in gpu_rows for v in r]
                cos = _cosine_sim(flat_ref, flat_gpu)
                tp999 = max(_tail_p999(ref_rows[r], gpu_rows[r]) for r in range(n_rows))
                self.assertGreaterEqual(cos, 0.9999, f"{p_l_dim}x{p_r_dim} cos={cos:.6f}")
                self.assertLess(tp999, 0.02, f"{p_l_dim}x{p_r_dim} tail_p999={tp999:.6f}")

                # 2) Affine invariance check against R8.2b flatquant_kron_fp64:
                #    < (P_L x P_R) x , (P_L^{-T} x P_R^{-T}) w > == < x, w >.
                w_rows = [[rng.gauss(0.0, 1.0) for _ in range(d_dim)] for _ in range(16)]
                pl_inv_t = _transpose(invert_matrix_fp64(p_l))
                pr_inv_t = _transpose(invert_matrix_fp64(p_r))
                w_rot = flatquant_kron_fp64(w_rows, pl_inv_t, pr_inv_t)
                dots_orig = [sum(x_rows[r][c] * w_rows[o][c] for c in range(d_dim)) for r in range(n_rows) for o in range(16)]
                dots_rot = [sum(gpu_rows[r][c] * w_rot[o][c] for c in range(d_dim)) for r in range(n_rows) for o in range(16)]
                cos_inv = _cosine_sim(dots_orig, dots_rot)
                self.assertGreaterEqual(cos_inv, 0.999, f"{p_l_dim}x{p_r_dim} affine invariance cos={cos_inv:.6f}")

                # 3) Negative: swapping P_L and P_R must break parity.
                if p_l_dim == p_r_dim:
                    ref_swapped = flatquant_kron_fp64(x_rows, p_r, p_l)
                    self.assertLess(_cosine_sim([v for r in ref_swapped for v in r], flat_gpu), 0.5)

            # 4) Fail-closed negative: mismatched p_l_dim * p_r_dim != d_dim zeros y_scale cleanly (no fault).
            x_bad = tdir / "x_bad.bin"
            b_bad = tdir / "b_bad.bin"
            pfx_bad = tdir / "out_bad"
            x_bad.write_bytes(_pack_f32([1.0] * (4 * 256)))
            b_bad.write_bytes(_pack_f32([1.0] * (16 * 16 + 8 * 8)))
            proc_bad = subprocess.run(
                [str(driver_exe), "4", "256", "16", "8", str(x_bad), str(b_bad), str(pfx_bad)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_bad.returncode, 0, proc_bad.stderr)
            bad_scales = list(struct.unpack("<4f", pathlib.Path(f"{pfx_bad}_sc.bin").read_bytes()))
            self.assertEqual(bad_scales, [0.0, 0.0, 0.0, 0.0], f"Expected zeroed scales on dim mismatch, got {bad_scales}")

            # 5) Fail-closed negative: NULL basis_ptr zeros y_scale cleanly (no fault).
            pfx_null = tdir / "out_null"
            proc_null = subprocess.run(
                [str(driver_exe), "4", "256", "16", "16", str(x_bad), str(b_bad), str(pfx_null), "1"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_null.returncode, 0, proc_null.stderr)
            null_scales = list(struct.unpack("<4f", pathlib.Path(f"{pfx_null}_sc.bin").read_bytes()))
            self.assertEqual(null_scales, [0.0, 0.0, 0.0, 0.0], f"Expected zeroed scales on NULL basis_ptr, got {null_scales}")

    def test_four_tool_compute_sanitizer_flatquant_kron(self) -> None:
        if not _has_live_gpu():
            self.skipTest("Live CUDA GPU required")
        rng = random.Random(7)
        with tempfile.TemporaryDirectory(prefix="fqkron_san_") as td:
            tdir = pathlib.Path(td)
            gen_cu = tdir / "fqkron_gen.cu"
            subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "gpu_diag.py"),
                    "codegen",
                    "--op",
                    "norm_quant",
                    "--epilogue",
                    "flatquant_kron_quant",
                    "--sm",
                    "sm_89",
                    "-K",
                    "256",
                    "-o",
                    str(gen_cu),
                    "--no-verify",
                ],
                check=True,
                capture_output=True,
            )
            cu_src = gen_cu.read_text(encoding="utf-8")
            kname = _extract_first_kernel_name(cu_src)
            m_th = re.search(r"block\s*=\s*\((\d+),", cu_src)
            threads = int(m_th.group(1)) if m_th else 128
            launch = f"{kname}<<<n_rows, {threads}>>>(d_x, d_basis, d_yq, d_sc, n_rows, d_dim, p_l, p_r);"
            driver_cu = tdir / "fqkron_san.cu"
            driver_exe = tdir / "fqkron_san"
            driver_cu.write_text(cu_src + "\n" + _DRIVER_TMPL.replace("@@LAUNCH_CALL@@", launch), encoding="utf-8")
            subprocess.run(
                ["nvcc", "-std=c++17", "-O3", *nvcc_arch_flags("sm_89"), str(driver_cu), "-o", str(driver_exe)],
                check=True,
                capture_output=True,
            )
            x_path = tdir / "x.bin"
            b_path = tdir / "b.bin"
            x_path.write_bytes(_pack_f32([rng.gauss(0.0, 1.0) for _ in range(4 * 512)]))
            b_path.write_bytes(_pack_f32([v for r in _make_invertible_matrix(rng, 16) for v in r] + [v for r in _make_invertible_matrix(rng, 32) for v in r]))
            san_json = tdir / "san.json"
            proc_san = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "gpu_diag.py"),
                    "sanitize",
                    "--out",
                    str(san_json),
                    "--",
                    str(driver_exe),
                    "4",
                    "512",
                    "16",
                    "32",
                    str(x_path),
                    str(b_path),
                    str(tdir / "out"),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_san.returncode, 0, f"4x sanitize failed:\n{proc_san.stdout}\n{proc_san.stderr}")
            san_info = json.loads(san_json.read_text(encoding="utf-8"))
            self.assertEqual(len(san_info.get("tools", {})), 4)
            for tname, tdata in san_info["tools"].items():
                self.assertTrue(tdata.get("passed", False), f"sanitizer {tname} failed: {tdata}")


if __name__ == "__main__":
    unittest.main()
