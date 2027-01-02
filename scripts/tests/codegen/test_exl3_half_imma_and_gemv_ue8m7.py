"""Live RTX 4060 Ti tests for all 8 fractional EXL3 Pure-INT GEMV & IMMA.16832.S8 SwapAB kernels."""
from __future__ import annotations

import json
import math
import pathlib
import random
import re
import struct
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.gpu_diag_lib.codegen_exl3_half import (  # noqa: E402
    VALID_CBS,
    VALID_TWO_KS,
    dequant_i8_ue8m7_rows,
    exl3_half_matmul_fp64,
    render_exl3_half_cu,
)
from scripts.gpu_diag_lib.ptxas_tool import nvcc_arch_flags  # noqa: E402

_HARNESS_CU = r"""
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <vector>
#include <cuda_runtime.h>

#define CHECK_CUDA(expr) do { \
    cudaError_t _e = (expr); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s at line %d: %s\n", #expr, __LINE__, cudaGetErrorString(_e)); \
        return 2; \
    } \
} while (0)

template <int kCb, int kTwoK>
static int launch_case(
    const char* op,
    const std::vector<uint8_t>& h_w,
    const std::vector<float>& h_rs,
    const std::vector<int8_t>& h_x,
    const std::vector<float>& h_xs,
    int m_dim, int n_dim, int k_dim, int row_bytes,
    const char* out_q_path, const char* out_sc_path
) {
    const int n_groups = (n_dim + 127) >> 7;
    const size_t out_q_sz = static_cast<size_t>(m_dim) * static_cast<size_t>(n_dim);
    const size_t out_sc_sz = static_cast<size_t>(m_dim) * static_cast<size_t>(n_groups);
    uint8_t* d_w = nullptr; float* d_rs = nullptr; int8_t* d_x = nullptr; float* d_xs = nullptr;
    int8_t* d_q = nullptr; uint16_t* d_sc = nullptr;
    CHECK_CUDA(cudaMalloc(&d_w, h_w.size()));
    CHECK_CUDA(cudaMalloc(&d_rs, h_rs.size() * 4));
    CHECK_CUDA(cudaMalloc(&d_x, h_x.size()));
    CHECK_CUDA(cudaMalloc(&d_xs, h_xs.size() * 4));
    CHECK_CUDA(cudaMalloc(&d_q, out_q_sz));
    CHECK_CUDA(cudaMalloc(&d_sc, out_sc_sz * 2));
    CHECK_CUDA(cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_rs, h_rs.data(), h_rs.size() * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), h_x.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_xs, h_xs.data(), h_xs.size() * 4, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemset(d_q, 0, out_q_sz));
    CHECK_CUDA(cudaMemset(d_sc, 0, out_sc_sz * 2));
    if (strcmp(op, "gemv") == 0) {
        dim3 grid(static_cast<unsigned>(n_groups));
        gpu_triage_cg::k_exl3_half_gemv_ue8m7<kCb, kTwoK><<<grid, 128>>>(
            d_w, d_rs, d_x, d_q, d_sc, h_xs[0], n_dim, k_dim, row_bytes);
    } else {
        dim3 grid(static_cast<unsigned>(n_groups), static_cast<unsigned>((m_dim + 7) >> 3));
        gpu_triage_cg::k_exl3_half_imma_ue8m7<kCb, kTwoK><<<grid, 128>>>(
            d_w, d_rs, d_x, d_xs, d_q, d_sc, m_dim, n_dim, k_dim, row_bytes);
    }
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());
    std::vector<int8_t> h_q(out_q_sz);
    std::vector<uint16_t> h_sc(out_sc_sz);
    CHECK_CUDA(cudaMemcpy(h_q.data(), d_q, out_q_sz, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_sc.data(), d_sc, out_sc_sz * 2, cudaMemcpyDeviceToHost));
    FILE* f = fopen(out_q_path, "wb"); if (!f) return 4; fwrite(h_q.data(), 1, out_q_sz, f); fclose(f);
    f = fopen(out_sc_path, "wb"); if (!f) return 4; fwrite(h_sc.data(), 2, out_sc_sz, f); fclose(f);
    CHECK_CUDA(cudaFree(d_w)); CHECK_CUDA(cudaFree(d_rs)); CHECK_CUDA(cudaFree(d_x));
    CHECK_CUDA(cudaFree(d_xs)); CHECK_CUDA(cudaFree(d_q)); CHECK_CUDA(cudaFree(d_sc));
    return 0;
}

int main(int argc, char** argv) {
    if (argc < 14) { fprintf(stderr, "args missing\n"); return 1; }
    const char* op = argv[1];
    const int cb = atoi(argv[2]);
    const int two_k = atoi(argv[3]);
    const int m_dim = atoi(argv[4]);
    const int n_dim = atoi(argv[5]);
    const int k_dim = atoi(argv[6]);
    const int row_bytes = atoi(argv[7]);
    const char* w_path = argv[8];
    const char* rs_path = argv[9];
    const char* x_path = argv[10];
    const char* xs_path = argv[11];
    const char* oq_path = argv[12];
    const char* osc_path = argv[13];
    const size_t w_sz = static_cast<size_t>(n_dim) * static_cast<size_t>(row_bytes) + 4u;
    std::vector<uint8_t> h_w(w_sz, 0u);
    std::vector<float> h_rs(n_dim), h_xs(m_dim);
    std::vector<int8_t> h_x(static_cast<size_t>(m_dim) * static_cast<size_t>(k_dim));
    FILE* f = fopen(w_path, "rb"); if (!f || fread(h_w.data(), 1, w_sz - 4u, f) != w_sz - 4u) return 3; fclose(f);
    f = fopen(rs_path, "rb"); if (!f || fread(h_rs.data(), 4, h_rs.size(), f) != h_rs.size()) return 3; fclose(f);
    f = fopen(x_path, "rb"); if (!f || fread(h_x.data(), 1, h_x.size(), f) != h_x.size()) return 3; fclose(f);
    f = fopen(xs_path, "rb"); if (!f || fread(h_xs.data(), 4, h_xs.size(), f) != h_xs.size()) return 3; fclose(f);
    #define DISP(C, K) if (cb == (C) && two_k == (K)) return launch_case<(C),(K)>(op, h_w, h_rs, h_x, h_xs, m_dim, n_dim, k_dim, row_bytes, oq_path, osc_path)
    DISP(1, 3); DISP(1, 5); DISP(1, 7); DISP(1, 9);
    DISP(2, 3); DISP(2, 5); DISP(2, 7); DISP(2, 9);
    #undef DISP
    fprintf(stderr, "unsupported cb=%d two_k=%d\n", cb, two_k);
    return 1;
}
"""


def _cos_sim(a: list[float], b: list[float]) -> float:
    num = sum(a[i] * b[i] for i in range(len(a)))
    da = math.sqrt(sum(v * v for v in a))
    db = math.sqrt(sum(v * v for v in b))
    if da <= 0.0 or db <= 0.0:
        return 0.0
    return num / (da * db)


def _tail_p999(ref: list[float], est: list[float]) -> float:
    rms = math.sqrt(sum(v * v for v in ref) / max(1, len(ref)))
    denom = max(rms, 1e-12)
    errs = sorted(abs(ref[i] - est[i]) / denom for i in range(len(ref)))
    idx = min(len(errs) - 1, int(0.999 * len(errs)))
    return errs[idx]


def _extract_kernel_sass(sass_text: str, substr: str) -> str:
    blocks = re.split(r"(?=\n\tFunction )", sass_text)
    for blk in blocks:
        first = blk.splitlines()[0] if blk.splitlines() else ""
        if substr in first or (blk.startswith("\n\tFunction ") and substr in blk.splitlines()[0]):
            return blk
    lines = sass_text.splitlines()
    for i, ln in enumerate(lines):
        if "Function " in ln and substr in ln:
            end = len(lines)
            for j in range(i + 1, len(lines)):
                if "Function " in lines[j] and j > i + 1:
                    end = j
                    break
            return "\n".join(lines[i:end])
    return ""


class TestExl3HalfImmaAndGemvUe8m7(unittest.TestCase):
    _tmpdir: tempfile.TemporaryDirectory[str] | None = None
    _cu_path: pathlib.Path | None = None
    _cu_noinst: pathlib.Path | None = None
    _bin_path: pathlib.Path | None = None

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmpdir = tempfile.TemporaryDirectory()
        d = pathlib.Path(cls._tmpdir.name)
        cls._cu_path = d / "exl3_half_all.cu"
        cls._cu_noinst = d / "exl3_half_noinst.cu"
        cls._bin_path = d / "exl3_half_bin"
        src = render_exl3_half_cu(mode="all", emit_inst=True)
        assert '#include "/' not in src
        cls._cu_path.write_text(src + "\n" + _HARNESS_CU, encoding="utf-8")
        cls._cu_noinst.write_text(render_exl3_half_cu(mode="all", emit_inst=False), encoding="utf-8")
        proc = subprocess.run(
            ["nvcc", "-O2", "-std=c++17", *nvcc_arch_flags("sm_89"), "-Xcompiler=-Wall,-Wextra,-Werror", str(cls._cu_path), "-o", str(cls._bin_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise AssertionError(f"nvcc build failed:\n{proc.stdout}\n{proc.stderr}")

    @classmethod
    def tearDownClass(cls) -> None:
        if cls._tmpdir is not None:
            cls._tmpdir.cleanup()

    def _run_gpu(
        self,
        op: str,
        cb: int,
        two_k: int,
        m_dim: int,
        n_dim: int,
        k_dim: int,
        row_stride: int,
        w_bytes: bytes,
        row_scales: list[float],
        x_i8: list[list[int]],
        x_scales: list[float],
        tag: str,
    ) -> list[list[float]]:
        assert self._tmpdir is not None and self._bin_path is not None
        d = pathlib.Path(self._tmpdir.name)
        wp = d / f"{tag}_w.bin"
        rsp = d / f"{tag}_rs.bin"
        xp = d / f"{tag}_x.bin"
        xsp = d / f"{tag}_xs.bin"
        oqp = d / f"{tag}_oq.bin"
        oscp = d / f"{tag}_osc.bin"
        wp.write_bytes(w_bytes)
        rsp.write_bytes(struct.pack(f"<{len(row_scales)}f", *row_scales))
        xp.write_bytes(struct.pack(f"<{m_dim * k_dim}b", *[v for r in x_i8 for v in r]))
        xsp.write_bytes(struct.pack(f"<{len(x_scales)}f", *x_scales))
        proc = subprocess.run(
            [
                str(self._bin_path),
                op,
                str(cb),
                str(two_k),
                str(m_dim),
                str(n_dim),
                str(k_dim),
                str(row_stride),
                str(wp),
                str(rsp),
                str(xp),
                str(xsp),
                str(oqp),
                str(oscp),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        n_groups = (n_dim + 127) >> 7
        q_vals = list(struct.unpack(f"<{m_dim * n_dim}b", oqp.read_bytes()))
        sc_vals = list(struct.unpack(f"<{m_dim * n_groups}H", oscp.read_bytes()))
        return dequant_i8_ue8m7_rows(q_vals, sc_vals, m_dim, n_dim)

    def test_all_eight_codecs_gemv_imma_fp64_parity_and_negatives(self) -> None:
        rng = random.Random(2027)
        n_dim, k_dim, m_batch = 128, 256, 64
        n_tiles = k_dim >> 4
        row_scales = [rng.uniform(0.02, 0.08) for _ in range(n_dim)]
        x_m64 = [[rng.randint(-64, 64) for _ in range(k_dim)] for _ in range(m_batch)]
        xs_m64 = [rng.uniform(0.01, 0.04) for _ in range(m_batch)]

        for cb in VALID_CBS:
            for two_k in VALID_TWO_KS:
                row_stride = n_tiles * two_k
                w_bytes = bytes(rng.getrandbits(8) for _ in range(n_dim * row_stride))

                # GEMV (M=1) vs CPU FP64.
                ref_m1 = exl3_half_matmul_fp64(w_bytes, row_scales, x_m64[:1], xs_m64[:1], n_dim, k_dim, row_stride, cb, two_k)
                gemv_m1 = self._run_gpu("gemv", cb, two_k, 1, n_dim, k_dim, row_stride, w_bytes, row_scales, x_m64[:1], xs_m64[:1], f"g_{cb}_{two_k}")
                cos_g = _cos_sim(ref_m1[0], gemv_m1[0])
                tp_g = _tail_p999(ref_m1[0], gemv_m1[0])
                self.assertGreaterEqual(cos_g, 0.999, f"GEMV cb={cb} two_k={two_k} cos={cos_g:.6f}")
                self.assertLess(tp_g, 0.05, f"GEMV cb={cb} two_k={two_k} tail_p999={tp_g:.6f}")

                # IMMA (M=1) agrees with GEMV (M=1) >= 0.9999.
                imma_m1 = self._run_gpu("imma", cb, two_k, 1, n_dim, k_dim, row_stride, w_bytes, row_scales, x_m64[:1], xs_m64[:1], f"im1_{cb}_{two_k}")
                cos_gi = _cos_sim(gemv_m1[0], imma_m1[0])
                self.assertGreaterEqual(cos_gi, 0.9999, f"GEMV vs IMMA M=1 cb={cb} two_k={two_k} cos={cos_gi:.6f}")

                # IMMA (M=64) vs CPU FP64.
                ref_m64 = exl3_half_matmul_fp64(w_bytes, row_scales, x_m64, xs_m64, n_dim, k_dim, row_stride, cb, two_k)
                imma_m64 = self._run_gpu("imma", cb, two_k, m_batch, n_dim, k_dim, row_stride, w_bytes, row_scales, x_m64, xs_m64, f"im64_{cb}_{two_k}")
                flat_ref = [v for r in ref_m64 for v in r]
                flat_est = [v for r in imma_m64 for v in r]
                cos_i = _cos_sim(flat_ref, flat_est)
                tp_i = _tail_p999(flat_ref, flat_est)
                self.assertGreaterEqual(cos_i, 0.999, f"IMMA M=64 cb={cb} two_k={two_k} cos={cos_i:.6f}")
                self.assertLess(tp_i, 0.05, f"IMMA M=64 cb={cb} two_k={two_k} tail_p999={tp_i:.6f}")

        # Negative checks: wrong cb (MCG vs MUL1) and wrong two_k (2.5b vs 3.5b) break parity (cos < 0.5).
        rs_neg = n_tiles * 5
        w_neg = bytes(rng.getrandbits(8) for _ in range(n_dim * rs_neg))
        ref_c1 = exl3_half_matmul_fp64(w_neg, row_scales, x_m64[:1], xs_m64[:1], n_dim, k_dim, rs_neg, 1, 5)
        gpu_c2 = self._run_gpu("gemv", 2, 5, 1, n_dim, k_dim, rs_neg, w_neg, row_scales, x_m64[:1], xs_m64[:1], "neg_cb")
        self.assertLess(abs(_cos_sim(ref_c1[0], gpu_c2[0])), 0.5, "Wrong cb must break parity")

        rs_neg2 = n_tiles * 7
        w_neg2 = bytes(rng.getrandbits(8) for _ in range(n_dim * rs_neg2))
        ref_k7 = exl3_half_matmul_fp64(w_neg2, row_scales, x_m64[:1], xs_m64[:1], n_dim, k_dim, rs_neg2, 1, 7)
        gpu_k5 = self._run_gpu("gemv", 1, 5, 1, n_dim, k_dim, rs_neg2, w_neg2, row_scales, x_m64[:1], xs_m64[:1], "neg_twok")
        self.assertLess(abs(_cos_sim(ref_k7[0], gpu_k5[0])), 0.5, "Wrong two_k must break parity")

    def test_static_gates_sass_imma_faial_and_four_tool_sanitize(self) -> None:
        assert self._tmpdir is not None and self._cu_noinst is not None and self._bin_path is not None
        d = pathlib.Path(self._tmpdir.name)
        diag = REPO_ROOT / "scripts" / "gpu_diag.py"

        # hygiene --strict on standalone rendered .cu (all 8 codecs, both kernels).
        standalone = d / "exl3_standalone.cu"
        standalone.write_text(render_exl3_half_cu(mode="all", emit_inst=True), encoding="utf-8")
        hyg = subprocess.run(["python3", str(diag), "hygiene", str(standalone), "--strict"], capture_output=True, text=True, check=False)
        self.assertEqual(hyg.returncode, 0, f"hygiene failed:\n{hyg.stdout}\n{hyg.stderr}")

        # ptxas-matrix sm_89 --max-regs 64 (0 spills, 0 B stack across all 16 kernels).
        ptx = subprocess.run(
            ["python3", str(diag), "ptxas-matrix", str(standalone), "--archs", "sm_89", "--max-regs", "64"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(ptx.returncode, 0, f"ptxas-matrix failed:\n{ptx.stdout}\n{ptx.stderr}")

        # cuobjdump -sass: verify native IMMA.16832.S8 & zero FFMA inside the IMMA K-loop (between IMMA and exit/epilogue).
        sass = subprocess.run(["cuobjdump", "-sass", str(self._bin_path)], capture_output=True, text=True, check=False)
        self.assertEqual(sass.returncode, 0, sass.stderr)
        imma_blk = _extract_kernel_sass(sass.stdout, "k_exl3_half_imma_ue8m7ILi1ELi5")
        self.assertIn("IMMA.16832.S8.S8", imma_blk, "Expected native IMMA.16832.S8.S8 instruction in SASS")
        gemv_blk = _extract_kernel_sass(sass.stdout, "k_exl3_half_gemv_ue8m7ILi1ELi5")
        self.assertIn("IDP.4A", gemv_blk, "Expected native IDP.4A instruction in GEMV SASS")
        # Check no FFMA between first IMMA and last IMMA instruction (strictly inside K-loop).
        imma_lines = imma_blk.splitlines()
        imma_idxs = [i for i, ln in enumerate(imma_lines) if "IMMA.16832" in ln]
        self.assertGreaterEqual(len(imma_idxs), 2)
        inner_slice = "\n".join(imma_lines[imma_idxs[0] : imma_idxs[-1] + 1])
        self.assertNotIn("FFMA", inner_slice, "Inner IMMA K-loop must have zero FFMA instructions")

        # faial --mode all --strict-cost on both GEMV and IMMA (cb=1, two_k=5 and cb=2, two_k=9).
        for cb, tk in ((1, 5), (2, 9)):
            for inst in (
                f"gpu_triage_cg::k_exl3_half_gemv_ue8m7<{cb}, {tk}>(const uint8_t*, const float*, const int8_t*, int8_t*, uint16_t*, float, int, int, int)",
                f"gpu_triage_cg::k_exl3_half_imma_ue8m7<{cb}, {tk}>(const uint8_t*, const float*, const int8_t*, const float*, int8_t*, uint16_t*, int, int, int, int)",
            ):
                fai = subprocess.run(
                    [
                        "python3",
                        str(diag),
                        "faial",
                        str(self._cu_noinst),
                        "--mode",
                        "all",
                        "-b",
                        "128",
                        "--strict-cost",
                        "--instantiate",
                        inst,
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(fai.returncode, 0, f"faial failed for {inst}:\n{fai.stdout}\n{fai.stderr}")

        # 4x compute-sanitizer on both GEMV and IMMA.
        rng = random.Random(99)
        n_dim, k_dim, m_dim = 128, 64, 16
        row_stride = (k_dim >> 4) * 5
        wp = d / "san_w.bin"
        rsp = d / "san_rs.bin"
        xp = d / "san_x.bin"
        xsp = d / "san_xs.bin"
        wp.write_bytes(bytes(rng.getrandbits(8) for _ in range(n_dim * row_stride)))
        rsp.write_bytes(struct.pack(f"<{n_dim}f", *[0.05] * n_dim))
        xp.write_bytes(struct.pack(f"<{m_dim * k_dim}b", *[rng.randint(-32, 32) for _ in range(m_dim * k_dim)]))
        xsp.write_bytes(struct.pack(f"<{m_dim}f", *[0.02] * m_dim))
        for op, md in (("gemv", 1), ("imma", m_dim)):
            jo = d / f"san_{op}.json"
            san = subprocess.run(
                [
                    "python3",
                    str(diag),
                    "sanitize",
                    "--json-out",
                    str(jo),
                    "--",
                    str(self._bin_path),
                    op,
                    "1",
                    "5",
                    str(md),
                    str(n_dim),
                    str(k_dim),
                    str(row_stride),
                    str(wp),
                    str(rsp),
                    str(xp),
                    str(xsp),
                    str(d / f"san_{op}_q.bin"),
                    str(d / f"san_{op}_sc.bin"),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(san.returncode, 0, f"sanitize {op} failed:\n{san.stdout}\n{san.stderr}")
            self.assertEqual(json.loads(jo.read_text())["total_errors"], 0)


if __name__ == "__main__":
    unittest.main()
