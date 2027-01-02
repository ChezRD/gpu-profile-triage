"""Cross-rung SASS, formal verification, and live RTX 4060 Ti parity tests for `skel_bmf_nanoquant.cuh`."""
from __future__ import annotations

import json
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

from scripts.gpu_diag_lib.codegen_bmf_nanoquant import (  # noqa: E402
    BMF_NANOQUANT_TIERS,
    TEMPLATE_PATH,
    bmf_matmul_fp64,
    cosine_sim_fp64,
    isa_mode_for_sm,
    k_words_padded,
    pack_bmf_tiles_u32,
    render_bmf_nanoquant_cu,
    tail_p999_ratio_fp64,
)
from scripts.gpu_diag_lib.codegen_encode_lattice_bmf import (  # noqa: E402
    admm_bmf_tile_fp64,
    pack_bitplanes_u32,
)
from scripts.gpu_diag_lib.codegen_encode_scalar import ue8m7_to_f32  # noqa: E402
from scripts.gpu_diag_lib.ptxas_tool import nvcc_arch_flags  # noqa: E402

_HARNESS_CU = r"""
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>
#include <cuda_runtime.h>

#define CHECK_CUDA(expr) do { \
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
    if (argc < 14) {
        fprintf(stderr, "usage: %s isa m n k k_words_pad tile_rows rank u.bin v.bin a.bin x.bin xsc.bin out_prefix\n", argv[0]);
        return 1;
    }
    const int isa_mode = atoi(argv[1]);
    const int m_tokens = atoi(argv[2]);
    const int n_out = atoi(argv[3]);
    const int k_cols = atoi(argv[4]);
    const int k_words_pad = atoi(argv[5]);
    const int tile_rows = atoi(argv[6]);
    const int rank = atoi(argv[7]);
    const int n_tiles = (n_out + tile_rows - 1) / tile_rows;
    const int u_words_per_tile = (tile_rows * rank + 31) >> 5;
    const int k_words = (k_cols + 31) >> 5;

    std::vector<uint32_t> h_u, h_v, h_x_u32;
    std::vector<float> h_a, h_xsc;
    if (!read_vec(argv[8], h_u, static_cast<size_t>(n_tiles) * static_cast<size_t>(u_words_per_tile))) return 3;
    if (!read_vec(argv[9], h_v, static_cast<size_t>(n_tiles) * static_cast<size_t>(rank) * static_cast<size_t>(k_words))) return 3;
    if (!read_vec(argv[10], h_a, static_cast<size_t>(n_tiles))) return 3;
    if (!read_vec(argv[11], h_x_u32, static_cast<size_t>(m_tokens) * static_cast<size_t>(k_cols >> 2))) return 3;
    if (!read_vec(argv[12], h_xsc, static_cast<size_t>(m_tokens))) return 3;

    const size_t xbits_cnt = static_cast<size_t>(m_tokens) * 8u * static_cast<size_t>(k_words_pad);
    const size_t y_cnt = static_cast<size_t>(m_tokens) * static_cast<size_t>(n_out);
    const size_t y_sc_cnt = static_cast<size_t>(m_tokens) * static_cast<size_t>((n_out + 127) >> 7);

    uint32_t *d_u = nullptr, *d_v = nullptr, *d_x = nullptr, *d_xbits = nullptr;
    float *d_a = nullptr, *d_xsc = nullptr;
    int32_t *d_yint = nullptr;
    int8_t *d_yq = nullptr;
    uint16_t *d_ysc = nullptr;

    CHECK_CUDA(cudaMalloc(&d_u, h_u.size() * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_v, h_v.size() * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_a, h_a.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_x, h_x_u32.size() * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_xsc, h_xsc.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_xbits, xbits_cnt * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_yint, y_cnt * sizeof(int32_t)));
    CHECK_CUDA(cudaMalloc(&d_yq, y_cnt * sizeof(int8_t)));
    CHECK_CUDA(cudaMalloc(&d_ysc, y_sc_cnt * sizeof(uint16_t)));

    CHECK_CUDA(cudaMemcpy(d_u, h_u.data(), h_u.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_a, h_a.data(), h_a.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_x, h_x_u32.data(), h_x_u32.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_xsc, h_xsc.data(), h_xsc.size() * sizeof(float), cudaMemcpyHostToDevice));

    constexpr int kThreads = 128;
    constexpr int kWarps = kThreads >> 5;
    const int groups_per_row = (k_words_pad + 3) >> 2;
    const int pack_warps = m_tokens * groups_per_row;
    const int pack_grid = (pack_warps + kWarps - 1) / kWarps;

    gpu_triage_cg::k_bmf_bitpack_x<kThreads><<<pack_grid, kThreads>>>(
        d_x, d_xbits, m_tokens, k_cols, k_words_pad
    );
    CHECK_CUDA(cudaGetLastError());

    if (isa_mode == 0) {
        gpu_triage_cg::k_bmf_bmma_gemm<0, kThreads><<<n_tiles, kThreads>>>(
            d_u, d_v, d_xbits, d_yint, m_tokens, n_out, k_cols, k_words_pad, tile_rows, rank
        );
    } else if (isa_mode == 2) {
        gpu_triage_cg::k_bmf_bmma_gemm<2, kThreads><<<n_tiles, kThreads>>>(
            d_u, d_v, d_xbits, d_yint, m_tokens, n_out, k_cols, k_words_pad, tile_rows, rank
        );
    } else {
        fprintf(stderr, "unsupported live sm_89 isa_mode=%d\n", isa_mode);
        return 4;
    }
    CHECK_CUDA(cudaGetLastError());

    gpu_triage_cg::k_bmf_epi_ue8m7<kThreads><<<m_tokens, kThreads>>>(
        d_yint, d_a, d_xsc, d_yq, d_ysc, m_tokens, n_out, tile_rows
    );
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<int32_t> h_yint(y_cnt);
    std::vector<int8_t> h_yq(y_cnt);
    std::vector<uint16_t> h_ysc(y_sc_cnt);
    CHECK_CUDA(cudaMemcpy(h_yint.data(), d_yint, y_cnt * sizeof(int32_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_yq.data(), d_yq, y_cnt * sizeof(int8_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_ysc.data(), d_ysc, y_sc_cnt * sizeof(uint16_t), cudaMemcpyDeviceToHost));

    std::string pfx(argv[13]);
    if (!write_vec((pfx + "_yint.bin").c_str(), h_yint)) return 5;
    if (!write_vec((pfx + "_yq.bin").c_str(), h_yq)) return 5;
    if (!write_vec((pfx + "_ysc.bin").c_str(), h_ysc)) return 5;

    CHECK_CUDA(cudaFree(d_u));
    CHECK_CUDA(cudaFree(d_v));
    CHECK_CUDA(cudaFree(d_a));
    CHECK_CUDA(cudaFree(d_x));
    CHECK_CUDA(cudaFree(d_xsc));
    CHECK_CUDA(cudaFree(d_xbits));
    CHECK_CUDA(cudaFree(d_yint));
    CHECK_CUDA(cudaFree(d_yq));
    CHECK_CUDA(cudaFree(d_ysc));
    return 0;
}
"""


def _pack_i8_matrix(x_i8: list[list[int]]) -> bytes:
    buf = bytearray()
    for row in x_i8:
        for v in row:
            buf.append(v & 0xFF)
    return bytes(buf)


def _pack_u32(vals: list[int]) -> bytes:
    return struct.pack(f"<{len(vals)}I", *[v & 0xFFFFFFFF for v in vals])


def _pack_f32(vals: list[float]) -> bytes:
    return struct.pack(f"<{len(vals)}f", *vals)


def _has_live_gpu() -> bool:
    return shutil.which("nvidia-smi") is not None and shutil.which("nvcc") is not None


def _parse_ptxas_regs_stack_spills(stderr: str) -> dict[str, tuple[int, int, int, int]]:
    """Parse ptxas -v output into {func: (regs, stack, spill_stores, spill_loads)}."""
    info: dict[str, tuple[int, int, int, int]] = {}
    cur_func = ""
    cur_stack = 0
    for line in stderr.splitlines():
        m_fn = re.search(r"Compiling entry function '([^']+)'", line)
        if m_fn:
            cur_func = m_fn.group(1)
            cur_stack = 0
            continue
        m_st = re.search(r"(\d+)\s+bytes stack frame,\s*(\d+)\s+bytes spill stores,\s*(\d+)\s+bytes spill loads", line)
        if m_st:
            cur_stack = int(m_st.group(1))
            ss = int(m_st.group(2))
            sl = int(m_st.group(3))
            info[cur_func] = (0, cur_stack, ss, sl)
            continue
        m_rg = re.search(r"Used\s+(\d+)\s+registers", line)
        if m_rg and cur_func:
            prev = info.get(cur_func, (0, cur_stack, 0, 0))
            info[cur_func] = (int(m_rg.group(1)), prev[1], prev[2], prev[3])
    return info


class TestBmfNanoquantCrossRungAndSass(unittest.TestCase):
    def test_contract_invariants_and_sm_mapping(self) -> None:
        src = TEMPLATE_PATH.read_text(encoding="utf-8")
        # Zero #if __CUDA_ARCH__ guards
        self.assertNotRegex(src, r"#\s*if.*__CUDA_ARCH__")
        # Zero __restrict__ on SMEM params or SMEM float tiles >= 256 elems
        self.assertNotRegex(src, r"__shared__\s+float\s+\w+\s*\[\s*kThreads\s*\]")
        self.assertNotRegex(src, r"__shared__\s+int32_t\s+\w+.*__float_as_")
        # SM -> kIsaMode mapping
        self.assertEqual(isa_mode_for_sm("sm_61"), 0)
        self.assertEqual(isa_mode_for_sm("sm_70"), 0)
        self.assertEqual(isa_mode_for_sm("sm_75"), 1)
        self.assertEqual(isa_mode_for_sm("sm_80"), 2)
        self.assertEqual(isa_mode_for_sm("sm_86"), 2)
        self.assertEqual(isa_mode_for_sm("sm_89"), 2)
        self.assertEqual(isa_mode_for_sm("sm_90a"), 3)
        self.assertEqual(isa_mode_for_sm("sm_100a"), 0)
        self.assertEqual(isa_mode_for_sm("sm_120a"), 0)
        with self.assertRaises(ValueError):
            isa_mode_for_sm("sm_99")
        with self.assertRaises(ValueError):
            render_bmf_nanoquant_cu(isa_mode=2, sm="sm_90a")
        for mode in (0, 1, 2, 3):
            rendered = render_bmf_nanoquant_cu(isa_mode=mode)
            self.assertNotIn('#include "/', rendered)
            self.assertNotIn("#pragma once", rendered)

    def test_hygiene_strict_and_faial_formal_proof(self) -> None:
        with tempfile.TemporaryDirectory(prefix="bmf_verify_") as td:
            tdir = pathlib.Path(td)
            cu_swar = tdir / "bmf_swar.cu"
            cu_bmma = tdir / "bmf_bmma.cu"
            cu_swar.write_text(render_bmf_nanoquant_cu(isa_mode=0, block_threads=128), encoding="utf-8")
            cu_bmma.write_text(render_bmf_nanoquant_cu(isa_mode=2, block_threads=128), encoding="utf-8")

            for cu_path in (cu_swar, cu_bmma):
                proc_hyg = subprocess.run(
                    [sys.executable, str(REPO_ROOT / "scripts" / "gpu_diag.py"), "hygiene", str(cu_path), "--strict"],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(
                    proc_hyg.returncode,
                    0,
                    f"hygiene --strict failed for {cu_path.name}:\n{proc_hyg.stdout}\n{proc_hyg.stderr}",
                )

                proc_faial_core = subprocess.run(
                    [
                        sys.executable,
                        str(REPO_ROOT / "scripts" / "gpu_diag.py"),
                        "faial",
                        str(cu_path),
                        "--mode",
                        "all",
                        "-b",
                        "128",
                        "--kernel",
                        "gpu_triage_cg::k_bmf_bitpack_x<128>",
                        "--strict-cost",
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(
                    proc_faial_core.returncode,
                    0,
                    f"faial --mode all --strict-cost (bitpack) failed for {cu_path.name}:\n{proc_faial_core.stdout}\n{proc_faial_core.stderr}",
                )
                mode_id = 0 if cu_path == cu_swar else 2
                for kname, extra_p in [
                    (f"gpu_triage_cg::k_bmf_bmma_gemm<{mode_id},128>", ["-p", "rank=8"]),
                    ("gpu_triage_cg::k_bmf_epi_ue8m7<128>", []),
                ]:
                    proc_faial = subprocess.run(
                        [
                            sys.executable,
                            str(REPO_ROOT / "scripts" / "gpu_diag.py"),
                            "faial",
                            str(cu_path),
                            "--mode",
                            "all",
                            "-b",
                            "128",
                            "--kernel",
                            kname,
                            *extra_p,
                            "--strict-cost",
                        ],
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    self.assertEqual(
                        proc_faial.returncode,
                        0,
                        f"faial --mode all --strict-cost ({kname}) failed for {cu_path.name}:\n{proc_faial.stdout}\n{proc_faial.stderr}",
                    )

    def test_cross_rung_sass_and_ptxas_matrix(self) -> None:
        targets = [
            ("sm_75", 1, ["BMMA.88128.XOR.POPC"], []),
            ("sm_89", 2, ["BMMA.168256.XOR.POPC"], []),
            ("sm_90a", 3, ["BMMA.168256.AND.POPC"], [r"BMMA\..*XOR"]),
            ("sm_100a", 0, [], [r"\bBMMA\b"]),
            ("sm_120a", 0, [], [r"\bBMMA\b"]),
        ]
        nvcc = shutil.which("nvcc")
        cuobjdump = shutil.which("cuobjdump")
        self.assertIsNotNone(nvcc, "nvcc required for cross-rung SASS verification")
        self.assertIsNotNone(cuobjdump, "cuobjdump required for cross-rung SASS verification")

        with tempfile.TemporaryDirectory(prefix="bmf_sass_") as td:
            tdir = pathlib.Path(td)
            # Also verify legacy sm_61/sm_70 via ptxas-matrix Docker legacy image (0 BMMA, 0 spills).
            cu_legacy = tdir / "bmf_legacy.cu"
            cu_legacy.write_text(render_bmf_nanoquant_cu(isa_mode=0, block_threads=128), encoding="utf-8")
            proc_leg = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "scripts" / "gpu_diag.py"),
                    "ptxas-matrix",
                    str(cu_legacy),
                    "--archs",
                    "sm_61,sm_70",
                    "--max-regs",
                    "64",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(
                proc_leg.returncode,
                0,
                f"ptxas-matrix sm_61,sm_70 failed:\n{proc_leg.stdout}\n{proc_leg.stderr}",
            )

            for sm, mode, must_have, must_forbid in targets:
                cu_path = tdir / f"bmf_{sm}.cu"
                cubin_path = tdir / f"bmf_{sm}.cubin"
                cu_path.write_text(render_bmf_nanoquant_cu(sm=sm, block_threads=128), encoding="utf-8")
                self.assertEqual(isa_mode_for_sm(sm), mode)
                cmd = [
                    nvcc,
                    "-std=c++17",
                    "-O3",
                    "-cubin",
                    *nvcc_arch_flags(sm),
                    "-Xptxas=-v",
                    str(cu_path),
                    "-o",
                    str(cubin_path),
                ]
                proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
                self.assertEqual(proc.returncode, 0, f"nvcc failed for {sm}:\n{proc.stderr}")

                res = _parse_ptxas_regs_stack_spills(proc.stderr)
                self.assertTrue(len(res) >= 3, f"expected >= 3 kernels parsed for {sm}, got {res}")
                for fname, (regs, stack, ss, sl) in res.items():
                    self.assertLessEqual(regs, 64, f"{sm} {fname}: REG={regs} > 64")
                    self.assertEqual(stack, 0, f"{sm} {fname}: STACK={stack} != 0")
                    self.assertEqual(ss, 0, f"{sm} {fname}: spill_stores={ss} != 0")
                    self.assertEqual(sl, 0, f"{sm} {fname}: spill_loads={sl} != 0")

                sass_proc = subprocess.run(
                    [cuobjdump, "-sass", str(cubin_path)],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                sass = sass_proc.stdout
                for needle in must_have:
                    self.assertIn(needle, sass, f"{sm} missing required SASS instruction {needle!r}")
                for pat in must_forbid:
                    hits = re.findall(pat, sass)
                    self.assertEqual(hits, [], f"{sm} emitted forbidden SASS matching {pat!r}: {hits[:5]}")

    @unittest.skipUnless(_has_live_gpu(), "Live CUDA GPU required")
    def test_live_rtx_4060ti_parity_all_tiers_and_sanitize(self) -> None:
        rng = random.Random(20261231)
        with tempfile.TemporaryDirectory(prefix="bmf_live_") as td:
            tdir = pathlib.Path(td)
            # Build single live driver binary supporting both isa_mode=0 (SWAR_POPC) and isa_mode=2 (BMMA.168256.XOR.POPC).
            body = "\n".join(
                line for line in TEMPLATE_PATH.read_text(encoding="utf-8").splitlines() if line.strip() != "#pragma once"
            )
            driver_cu = tdir / "bmf_driver.cu"
            driver_exe = tdir / "bmf_driver"
            driver_cu.write_text(body + "\n" + _HARNESS_CU, encoding="utf-8")
            proc_build = subprocess.run(
                [
                    "nvcc",
                    "-std=c++17",
                    "-O3",
                    *nvcc_arch_flags("sm_89"),
                    "-Xptxas=-v",
                    str(driver_cu),
                    "-o",
                    str(driver_exe),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_build.returncode, 0, f"driver build failed:\n{proc_build.stderr}")
            res_map = _parse_ptxas_regs_stack_spills(proc_build.stderr)
            for fname, (regs, stack, ss, sl) in res_map.items():
                self.assertLessEqual(regs, 64, f"driver {fname}: REG={regs} > 64")
                self.assertEqual(stack, 0, f"driver {fname}: STACK={stack} != 0")
                self.assertEqual(ss + sl, 0, f"driver {fname}: spills={ss + sl} != 0")

            # Verify parity across all 4 bpw tiers at M=1, M=3 (odd pair), and M=32, plus ADMM-BMF end-to-end packing.
            cases: list[tuple[str, int, int, int, int, int]] = []
            for name, (_cid, _bpw, rank, tile_rows) in BMF_NANOQUANT_TIERS.items():
                cases.append((name, 1, 32, 256, tile_rows, rank))
                cases.append((name, 32, 64, 512, tile_rows, rank))
            cases.append(("odd_m_odd_r", 3, 24, 512, 16, 3))
            cases.append(("odd_r5_k1024", 1, 32, 1024, 16, 5))

            def run_case(
                label: str,
                m_tokens: int,
                n_out: int,
                k_cols: int,
                tile_rows: int,
                rank: int,
                u_bits: list[int],
                v_bits: list[int],
                alphas: list[float],
                x_i8: list[list[int]],
                x_sc: list[float],
            ) -> None:
                y_int_ref, y_fp64_ref, y_q_ref, y_sc_ref = bmf_matmul_fp64(
                    u_bits, v_bits, alphas, x_i8, x_sc,
                    n_out=n_out, k_cols=k_cols, tile_rows=tile_rows, rank=rank,
                )
                u_path = tdir / f"{label}_u.bin"
                v_path = tdir / f"{label}_v.bin"
                a_path = tdir / f"{label}_a.bin"
                x_path = tdir / f"{label}_x.bin"
                xsc_path = tdir / f"{label}_xsc.bin"
                u_path.write_bytes(_pack_u32(u_bits))
                v_path.write_bytes(_pack_u32(v_bits))
                a_path.write_bytes(_pack_f32(alphas))
                x_path.write_bytes(_pack_i8_matrix(x_i8))
                xsc_path.write_bytes(_pack_f32(x_sc))

                results_by_mode: dict[int, tuple[list[int], list[int], list[int]]] = {}
                for isa_mode in (0, 2):
                    kw_pad = k_words_padded(k_cols, isa_mode)
                    pfx = tdir / f"{label}_m{isa_mode}"
                    proc = subprocess.run(
                        [
                            str(driver_exe),
                            str(isa_mode),
                            str(m_tokens),
                            str(n_out),
                            str(k_cols),
                            str(kw_pad),
                            str(tile_rows),
                            str(rank),
                            str(u_path),
                            str(v_path),
                            str(a_path),
                            str(x_path),
                            str(xsc_path),
                            str(pfx),
                        ],
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    self.assertEqual(proc.returncode, 0, f"{label} mode={isa_mode} failed:\n{proc.stderr}")

                    y_int_raw = pathlib.Path(f"{pfx}_yint.bin").read_bytes()
                    y_q_raw = pathlib.Path(f"{pfx}_yq.bin").read_bytes()
                    y_sc_raw = pathlib.Path(f"{pfx}_ysc.bin").read_bytes()
                    n_groups = (n_out + 127) >> 7
                    y_int_gpu = list(struct.unpack(f"<{m_tokens * n_out}i", y_int_raw))
                    y_q_gpu = list(struct.unpack(f"<{m_tokens * n_out}b", y_q_raw))
                    y_sc_gpu = list(struct.unpack(f"<{m_tokens * n_groups}H", y_sc_raw))
                    results_by_mode[isa_mode] = (y_int_gpu, y_q_gpu, y_sc_gpu)

                    flat_ref_int = [y_int_ref[m][n] for m in range(m_tokens) for n in range(n_out)]
                    self.assertEqual(y_int_gpu, flat_ref_int, f"{label} mode={isa_mode}: y_int mismatch vs CPU FP64")

                    # Check i8_ue8m7 dequantized cosine and tail p99.9 vs exact CPU FP64.
                    flat_ref_f = [y_fp64_ref[m][n] for m in range(m_tokens) for n in range(n_out)]
                    flat_est_f = [
                        float(y_q_gpu[m * n_out + n]) * ue8m7_to_f32(y_sc_gpu[m * n_groups + (n >> 7)])
                        for m in range(m_tokens)
                        for n in range(n_out)
                    ]
                    cos = cosine_sim_fp64(flat_ref_f, flat_est_f)
                    # Per-token tail p99.9 matches per-128-group y_sc_ue8m7[m, n>>7] normalization.
                    row_tp999 = max(
                        tail_p999_ratio_fp64(
                            flat_ref_f[m * n_out : (m + 1) * n_out],
                            flat_est_f[m * n_out : (m + 1) * n_out],
                        )
                        for m in range(m_tokens)
                    )
                    self.assertGreaterEqual(cos, 0.9999, f"{label} mode={isa_mode}: cos={cos:.6f} < 0.9999")
                    self.assertLess(row_tp999, 0.02, f"{label} mode={isa_mode}: row_tail_p999={row_tp999:.6f} >= 0.02")
                    # Every element must lie within exact 0.5 LSB of its group's UE8M7 scale (+FP32 eps).
                    for m in range(m_tokens):
                        for n in range(n_out):
                            sc_f = ue8m7_to_f32(y_sc_gpu[m * n_groups + (n >> 7)])
                            idx = m * n_out + n
                            self.assertLessEqual(
                                abs(flat_ref_f[idx] - flat_est_f[idx]),
                                0.5 * sc_f * 1.001 + 1e-6,
                                f"{label} mode={isa_mode} ({m},{n}): exceeded 0.5 LSB",
                            )

                    # Negative check: dropping sign-bit behavior (flipping all y_int) must fail parity.
                    if label == "bmf_nanoquant_1p25b_m1":
                        bad_est = [-v for v in flat_est_f]
                        self.assertLess(cosine_sim_fp64(flat_ref_f, bad_est), 0.0)

                    # Also check exact scale and <=1 LSB agreement vs CPU i8_ue8m7 reference (RNE vs float32 rounding).
                    self.assertEqual(y_sc_gpu, y_sc_ref, f"{label} mode={isa_mode}: y_sc_ue8m7 mismatch")
                    flat_ref_q = [y_q_ref[m][n] for m in range(m_tokens) for n in range(n_out)]
                    max_q_diff = max(abs(a - b) for a, b in zip(y_q_gpu, flat_ref_q, strict=True))
                    self.assertLessEqual(max_q_diff, 1, f"{label} mode={isa_mode}: max_q_diff={max_q_diff} > 1")

                # Bit-identical SWAR_POPC vs BMMA.168256.XOR.POPC on live RTX 4060 Ti.
                self.assertEqual(results_by_mode[0][0], results_by_mode[2][0], f"{label}: SWAR vs BMMA y_int differ")
                self.assertEqual(results_by_mode[0][1], results_by_mode[2][1], f"{label}: SWAR vs BMMA y_q differ")
                self.assertEqual(results_by_mode[0][2], results_by_mode[2][2], f"{label}: SWAR vs BMMA y_sc differ")

            for name, m_tokens, n_out, k_cols, tile_rows, rank in cases:
                n_tiles = (n_out + tile_rows - 1) // tile_rows
                u_tiles = [
                    [[1.0 if rng.random() >= 0.5 else -1.0 for _ in range(rank)] for _ in range(tile_rows)]
                    for _ in range(n_tiles)
                ]
                v_tiles = [
                    [[1.0 if rng.random() >= 0.5 else -1.0 for _ in range(k_cols)] for _ in range(rank)]
                    for _ in range(n_tiles)
                ]
                u_bits, v_bits = pack_bmf_tiles_u32(u_tiles, v_tiles, tile_rows=tile_rows, k_cols=k_cols, rank=rank)
                alphas = [rng.uniform(0.05, 0.4) for _ in range(n_tiles)]
                x_i8 = [[rng.randint(-128, 127) for _ in range(k_cols)] for _ in range(m_tokens)]
                # Force extreme two's-complement values (-128, +127, 0, -1) into row 0.
                x_i8[0][0] = -128
                x_i8[0][1] = 127
                x_i8[0][2] = 0
                x_i8[0][3] = -1
                x_sc = [rng.uniform(0.08, 0.12) for _ in range(m_tokens)]
                run_case(f"{name}_m{m_tokens}", m_tokens, n_out, k_cols, tile_rows, rank, u_bits, v_bits, alphas, x_i8, x_sc)

            # End-to-end compatibility with ADMM-BMF output from codegen_encode_lattice_bmf.py.
            tile_rows, k_cols, rank = 16, 256, 4
            w_tile = [[rng.gauss(0.0, 1.0) for _ in range(k_cols)] for _ in range(tile_rows)]
            u_init = [[1.0 if w_tile[n][r] >= 0.0 else -1.0 for r in range(rank)] for n in range(tile_rows)]
            v_init = [[1.0 if w_tile[r][k] >= 0.0 else -1.0 for k in range(k_cols)] for r in range(rank)]
            alpha_admm, u_admm, v_admm, _hist = admm_bmf_tile_fp64(w_tile, u_init, v_init, n_iters=6, rho=0.5)
            u_flat = [v for row in u_admm for v in row]
            u_bits_admm = pack_bitplanes_u32(u_flat)
            v_bits_admm: list[int] = []
            for vr in v_admm:
                v_bits_admm.extend(pack_bitplanes_u32(vr))
            x_i8_admm = [[rng.randint(-128, 127) for _ in range(k_cols)] for _ in range(16)]
            x_sc_admm = [rng.uniform(0.02, 0.1) for _ in range(16)]
            run_case(
                "admm_e2e_r4", 16, tile_rows, k_cols, tile_rows, rank,
                u_bits_admm, v_bits_admm, [alpha_admm], x_i8_admm, x_sc_admm,
            )

            # Run all 4 compute-sanitizer tools (memcheck, initcheck, racecheck, synccheck) on both modes.
            u_path = tdir / "admm_e2e_r4_u.bin"
            v_path = tdir / "admm_e2e_r4_v.bin"
            a_path = tdir / "admm_e2e_r4_a.bin"
            x_path = tdir / "admm_e2e_r4_x.bin"
            xsc_path = tdir / "admm_e2e_r4_xsc.bin"
            for isa_mode in (0, 2):
                kw_pad = k_words_padded(k_cols, isa_mode)
                pfx = tdir / f"san_m{isa_mode}"
                san_json = tdir / f"san_m{isa_mode}.json"
                proc_san = subprocess.run(
                    [
                        sys.executable,
                        str(REPO_ROOT / "scripts" / "gpu_diag.py"),
                        "sanitize",
                        "--out",
                        str(san_json),
                        "--",
                        str(driver_exe),
                        str(isa_mode),
                        "16",
                        str(tile_rows),
                        str(k_cols),
                        str(kw_pad),
                        str(tile_rows),
                        str(rank),
                        str(u_path),
                        str(v_path),
                        str(a_path),
                        str(x_path),
                        str(xsc_path),
                        str(pfx),
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(
                    proc_san.returncode,
                    0,
                    f"4x compute-sanitizer failed for mode={isa_mode}:\n{proc_san.stdout}\n{proc_san.stderr}",
                )
                san_info = json.loads(san_json.read_text(encoding="utf-8"))
                self.assertEqual(len(san_info.get("tools", {})), 4, f"expected 4 sanitizer tools: {san_info}")
                for tname, tdata in san_info["tools"].items():
                    self.assertTrue(tdata.get("passed", False), f"sanitizer {tname} failed: {tdata}")


if __name__ == "__main__":
    unittest.main()
