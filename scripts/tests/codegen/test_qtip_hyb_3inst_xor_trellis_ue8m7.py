"""Live RTX 4060 Ti parity, CG_BASIS_NONE, SASS, faial, hygiene, and sanitizer tests for `skel_qtip_trellis.cuh`."""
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
import tomllib
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.gpu_diag_lib.codegen_qtip_trellis import (  # noqa: E402
    QTIP_TRELLIS_CODECS,
    TEMPLATE_PATH,
    cosine_sim_fp64,
    dequant_i8_ue8m7_rows,
    pack_u32_bytes,
    qtip_matmul_fp64,
    render_qtip_trellis_cu,
    tail_p999_ratio_fp64,
)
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

template <int kFamily, int kBpw>
static int dispatch_run(
    const char* mode,
    const uint32_t* d_w,
    const float* d_rs,
    const int8_t* d_x,
    const float* d_xs,
    int8_t* d_yq,
    uint16_t* d_ysc,
    float x0_sc,
    int m_dim,
    int n_dim,
    int k_dim
) {
    const int n_groups = (n_dim + 127) >> 7;
    if (strcmp(mode, "gemv") == 0) {
        gpu_triage_cg::k_qtip_trellis_gemv_ue8m7<kFamily, kBpw><<<n_groups, 256>>>(
            d_w, d_rs, d_x, d_yq, d_ysc, x0_sc, n_dim, k_dim
        );
    } else if (strcmp(mode, "imma") == 0) {
        dim3 grid(n_groups, (m_dim + 7) >> 3);
        gpu_triage_cg::k_qtip_trellis_imma_ue8m7<kFamily, kBpw><<<grid, 256>>>(
            d_w, d_rs, d_x, d_xs, d_yq, d_ysc, m_dim, n_dim, k_dim
        );
    } else {
        return 4;
    }
    CHECK_CUDA(cudaGetLastError());
    return 0;
}

int main(int argc, char** argv) {
    if (argc < 11) {
        fprintf(stderr, "usage: %s mode family bpw m n k w.bin rs.bin x.bin xs.bin out_prefix\n", argv[0]);
        return 1;
    }
    const char* mode = argv[1];
    const int family = atoi(argv[2]);
    const int bpw = atoi(argv[3]);
    const int m_dim = atoi(argv[4]);
    const int n_dim = atoi(argv[5]);
    const int k_dim = atoi(argv[6]);
    const int n_tile_rows = (n_dim + 15) >> 4;
    const int k_tiles = k_dim >> 4;
    const int k_tile_words = bpw * 8;
    const int n_groups = (n_dim + 127) >> 7;

    std::vector<uint32_t> h_w;
    std::vector<float> h_rs, h_xs;
    std::vector<int8_t> h_x;
    if (!read_vec(argv[7], h_w, static_cast<size_t>(n_tile_rows) * static_cast<size_t>(k_tiles) * static_cast<size_t>(k_tile_words))) return 3;
    if (!read_vec(argv[8], h_rs, static_cast<size_t>(n_dim))) return 3;
    if (!read_vec(argv[9], h_x, static_cast<size_t>(m_dim) * static_cast<size_t>(k_dim))) return 3;
    if (!read_vec(argv[10], h_xs, static_cast<size_t>(m_dim))) return 3;

    const int out_m = (strcmp(mode, "gemv") == 0) ? 1 : m_dim;
    const size_t yq_cnt = static_cast<size_t>(out_m) * static_cast<size_t>(n_dim);
    const size_t ysc_cnt = static_cast<size_t>(out_m) * static_cast<size_t>(n_groups);

    uint32_t* d_w = nullptr;
    float *d_rs = nullptr, *d_xs = nullptr;
    int8_t *d_x = nullptr, *d_yq = nullptr;
    uint16_t* d_ysc = nullptr;
    CHECK_CUDA(cudaMalloc(&d_w, h_w.size() * sizeof(uint32_t)));
    CHECK_CUDA(cudaMalloc(&d_rs, h_rs.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_x, h_x.size() * sizeof(int8_t)));
    CHECK_CUDA(cudaMalloc(&d_xs, h_xs.size() * sizeof(float)));
    CHECK_CUDA(cudaMalloc(&d_yq, yq_cnt * sizeof(int8_t)));
    CHECK_CUDA(cudaMalloc(&d_ysc, ysc_cnt * sizeof(uint16_t)));

    CHECK_CUDA(cudaMemcpy(d_w, h_w.data(), h_w.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_rs, h_rs.data(), h_rs.size() * sizeof(float), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(int8_t), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMemcpy(d_xs, h_xs.data(), h_xs.size() * sizeof(float), cudaMemcpyHostToDevice));

    int rc = 4;
    const int key = family * 10 + bpw;
    switch (key) {
        case 2: rc = dispatch_run<0, 2>(mode, d_w, d_rs, d_x, d_xs, d_yq, d_ysc, h_xs[0], m_dim, n_dim, k_dim); break;
        case 3: rc = dispatch_run<0, 3>(mode, d_w, d_rs, d_x, d_xs, d_yq, d_ysc, h_xs[0], m_dim, n_dim, k_dim); break;
        case 4: rc = dispatch_run<0, 4>(mode, d_w, d_rs, d_x, d_xs, d_yq, d_ysc, h_xs[0], m_dim, n_dim, k_dim); break;
        case 12: rc = dispatch_run<1, 2>(mode, d_w, d_rs, d_x, d_xs, d_yq, d_ysc, h_xs[0], m_dim, n_dim, k_dim); break;
        case 13: rc = dispatch_run<1, 3>(mode, d_w, d_rs, d_x, d_xs, d_yq, d_ysc, h_xs[0], m_dim, n_dim, k_dim); break;
        case 14: rc = dispatch_run<1, 4>(mode, d_w, d_rs, d_x, d_xs, d_yq, d_ysc, h_xs[0], m_dim, n_dim, k_dim); break;
        case 22: rc = dispatch_run<2, 2>(mode, d_w, d_rs, d_x, d_xs, d_yq, d_ysc, h_xs[0], m_dim, n_dim, k_dim); break;
        case 23: rc = dispatch_run<2, 3>(mode, d_w, d_rs, d_x, d_xs, d_yq, d_ysc, h_xs[0], m_dim, n_dim, k_dim); break;
        case 24: rc = dispatch_run<2, 4>(mode, d_w, d_rs, d_x, d_xs, d_yq, d_ysc, h_xs[0], m_dim, n_dim, k_dim); break;
        default: rc = 4; break;
    }
    if (rc != 0) return rc;
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<int8_t> h_yq(yq_cnt);
    std::vector<uint16_t> h_ysc(ysc_cnt);
    CHECK_CUDA(cudaMemcpy(h_yq.data(), d_yq, yq_cnt * sizeof(int8_t), cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(h_ysc.data(), d_ysc, ysc_cnt * sizeof(uint16_t), cudaMemcpyDeviceToHost));

    std::string pfx(argv[11]);
    if (!write_vec((pfx + "_yq.bin").c_str(), h_yq)) return 5;
    if (!write_vec((pfx + "_ysc.bin").c_str(), h_ysc)) return 5;

    CHECK_CUDA(cudaFree(d_w));
    CHECK_CUDA(cudaFree(d_rs));
    CHECK_CUDA(cudaFree(d_x));
    CHECK_CUDA(cudaFree(d_xs));
    CHECK_CUDA(cudaFree(d_yq));
    CHECK_CUDA(cudaFree(d_ysc));
    return 0;
}
"""


def _has_live_gpu() -> bool:
    return shutil.which("nvidia-smi") is not None and shutil.which("nvcc") is not None


def _pack_f32(vals: list[float]) -> bytes:
    return struct.pack(f"<{len(vals)}f", *vals)


def _pack_i8_mat(mat: list[list[int]]) -> bytes:
    buf = bytearray()
    for row in mat:
        for v in row:
            buf.append(v & 0xFF)
    return bytes(buf)


def _check_no_ffma_in_imma_kloop(sass_text: str) -> int:
    """Count FFMA instructions strictly between the first and last IMMA.16832.S8 inside the IMMA kernel."""
    blocks = re.split(r"Function\s*:\s*", sass_text)
    imma_hits = 0
    for blk in blocks:
        if "k_qtip_trellis_imma_ue8m7" not in blk.splitlines()[0]:
            continue
        lines = blk.splitlines()
        idxs = [i for i, ln in enumerate(lines) if "IMMA.16832.S8" in ln]
        if not idxs:
            continue
        imma_hits += len(idxs)
        inner = lines[idxs[0] : idxs[-1] + 1]
        ffmas = [ln for ln in inner if re.search(r"\bFFMA\b", ln)]
        if ffmas:
            raise AssertionError(f"Found FFMA inside IMMA K-loop: {ffmas[:5]}")
    return imma_hits


class TestQtipHyb3instXorTrellisUe8m7(unittest.TestCase):
    def test_contract_config_and_zero_arch_ifdefs(self) -> None:
        src = TEMPLATE_PATH.read_text(encoding="utf-8")
        self.assertNotRegex(src, r"#\s*if.*__CUDA_ARCH__")
        self.assertNotRegex(src, r"__shared__\s+float\s+\w+\s*\[\s*kThreads\s*\]")
        self.assertNotRegex(src, r"__shared__\s+int32_t\s+\w+.*__float_as_")

        codecs_toml = tomllib.loads((REPO_ROOT / "config" / "codecs.toml").read_text(encoding="utf-8"))
        wcodecs = codecs_toml["weight_codecs"]
        for name, (cid, bpw_x1000, _fam, _bpw, req_basis) in QTIP_TRELLIS_CODECS.items():
            self.assertIn(name, wcodecs, f"Missing codec {name} in config/codecs.toml")
            entry = wcodecs[name]
            self.assertEqual(entry["codec_id"], cid)
            self.assertEqual(entry["bpw_x1000"], bpw_x1000)
            self.assertEqual(entry["required_basis"], req_basis)
            if name.startswith("xor_trellis_"):
                self.assertEqual(entry["required_basis"], "NONE")

        rendered = render_qtip_trellis_cu(family=2, bpw=3, mode="all")
        self.assertNotIn('#include "/', rendered)
        self.assertNotIn("#pragma once", rendered)

    def test_sass_imma_dp4a_zero_ffma_and_hygiene(self) -> None:
        if not _has_live_gpu():
            self.skipTest("Live CUDA GPU required")
        with tempfile.TemporaryDirectory(prefix="qtip_sass_") as td:
            tdir = pathlib.Path(td)
            for fam, bpw, label in [(0, 2, "hyb2"), (1, 3, "3inst3"), (2, 4, "xor4")]:
                cu_path = tdir / f"qtip_{label}.cu"
                cubin_path = tdir / f"qtip_{label}.cubin"
                cu_path.write_text(render_qtip_trellis_cu(family=fam, bpw=bpw, mode="all"), encoding="utf-8")

                proc_hyg = subprocess.run(
                    [sys.executable, str(REPO_ROOT / "scripts" / "gpu_diag.py"), "hygiene", str(cu_path), "--strict"],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(
                    proc_hyg.returncode,
                    0,
                    f"hygiene --strict failed for {label}:\n{proc_hyg.stdout}\n{proc_hyg.stderr}",
                )
                subprocess.run(
                    ["nvcc", "-std=c++17", "-O3", "-cubin", *nvcc_arch_flags("sm_89"), str(cu_path), "-o", str(cubin_path)],
                    check=True,
                    capture_output=True,
                )
                sass = subprocess.run(
                    ["cuobjdump", "-sass", str(cubin_path)],
                    capture_output=True,
                    text=True,
                    check=True,
                ).stdout
                self.assertIn("IMMA.16832.S8", sass, f"{label}: missing native IMMA.16832.S8")
                self.assertIn("IDP.4A", sass, f"{label}: missing native IDP.4A")
                self.assertGreater(_check_no_ffma_in_imma_kloop(sass), 0)

    def test_ptxas_faial_strict_and_four_tool_sanitizer(self) -> None:
        if not _has_live_gpu():
            self.skipTest("Live CUDA GPU required")
        rng = random.Random(20261231)
        with tempfile.TemporaryDirectory(prefix="qtip_formal_") as td:
            tdir = pathlib.Path(td)
            for fam, bpw, label in [(0, 2, "hyb2"), (1, 3, "3inst3"), (2, 4, "xor4")]:
                cu_path = tdir / f"qtip_{label}.cu"
                cu_path.write_text(render_qtip_trellis_cu(family=fam, bpw=bpw, mode="all"), encoding="utf-8")
                proc_ptx = subprocess.run(
                    [
                        sys.executable,
                        str(REPO_ROOT / "scripts" / "gpu_diag.py"),
                        "ptxas-matrix",
                        str(cu_path),
                        "--archs",
                        "sm_89",
                        "--max-regs",
                        "64",
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(
                    proc_ptx.returncode,
                    0,
                    f"ptxas-matrix sm_89 --max-regs 64 failed for {label}:\n{proc_ptx.stdout}\n{proc_ptx.stderr}",
                )
                for kname in (
                    f"gpu_triage_cg::k_qtip_trellis_gemv_ue8m7<{fam},{bpw}>",
                    f"gpu_triage_cg::k_qtip_trellis_imma_ue8m7<{fam},{bpw}>",
                ):
                    proc_faial = subprocess.run(
                        [
                            sys.executable,
                            str(REPO_ROOT / "scripts" / "gpu_diag.py"),
                            "faial",
                            str(cu_path),
                            "--mode",
                            "all",
                            "-b",
                            "256",
                            "--kernel",
                            kname,
                            "--strict-cost",
                        ],
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    self.assertEqual(
                        proc_faial.returncode,
                        0,
                        f"faial --mode all --strict-cost failed for {kname}:\n{proc_faial.stdout}\n{proc_faial.stderr}",
                    )

            driver_cu = tdir / "qtip_san_driver.cu"
            driver_exe = tdir / "qtip_san_driver"
            driver_cu.write_text(render_qtip_trellis_cu(mode="all", emit_inst=False) + "\n" + _HARNESS_CU, encoding="utf-8")
            subprocess.run(
                ["nvcc", "-std=c++17", "-O3", *nvcc_arch_flags("sm_89"), str(driver_cu), "-o", str(driver_exe)],
                check=True,
                capture_output=True,
            )
            n_dim, k_dim = 128, 256
            w_san = tdir / "w_san.bin"
            rs_path = tdir / "rs.bin"
            x_path = tdir / "x.bin"
            xs_path = tdir / "xs.bin"
            w_san.write_bytes(pack_u32_bytes([rng.getrandbits(32) for _ in range(((n_dim + 15) >> 4) * (k_dim >> 4) * 3 * 8)]))
            rs_path.write_bytes(_pack_f32([rng.uniform(0.01, 0.05) for _ in range(n_dim)]))
            x_path.write_bytes(_pack_i8_mat([[rng.randint(-127, 127) for _ in range(k_dim)] for _ in range(16)]))
            xs_path.write_bytes(_pack_f32([rng.uniform(0.08, 0.12) for _ in range(16)]))
            for mode in ("gemv", "imma"):
                san_json = tdir / f"san_{mode}.json"
                m_san = 1 if mode == "gemv" else 16
                proc_san = subprocess.run(
                    [
                        sys.executable,
                        str(REPO_ROOT / "scripts" / "gpu_diag.py"),
                        "sanitize",
                        "--out",
                        str(san_json),
                        "--",
                        str(driver_exe),
                        mode,
                        "2",
                        "3",
                        str(m_san),
                        str(n_dim),
                        str(k_dim),
                        str(w_san),
                        str(rs_path),
                        str(x_path),
                        str(xs_path),
                        str(tdir / f"san_out_{mode}"),
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(
                    proc_san.returncode,
                    0,
                    f"4x compute-sanitizer failed for {mode}:\n{proc_san.stdout}\n{proc_san.stderr}",
                )
                san_info = json.loads(san_json.read_text(encoding="utf-8"))
                self.assertEqual(len(san_info.get("tools", {})), 4)
                for tname, tdata in san_info["tools"].items():
                    self.assertTrue(tdata.get("passed", False), f"sanitizer {tname} failed: {tdata}")

    def test_live_rtx_4060ti_nine_codec_parity_and_negatives(self) -> None:
        if not _has_live_gpu():
            self.skipTest("Live CUDA GPU required")
        rng = random.Random(20261231)
        with tempfile.TemporaryDirectory(prefix="qtip_parity_") as td:
            tdir = pathlib.Path(td)
            driver_cu = tdir / "qtip_driver.cu"
            driver_exe = tdir / "qtip_driver"
            driver_cu.write_text(render_qtip_trellis_cu(mode="all", emit_inst=False) + "\n" + _HARNESS_CU, encoding="utf-8")
            proc_bld = subprocess.run(
                ["nvcc", "-std=c++17", "-O3", *nvcc_arch_flags("sm_89"), str(driver_cu), "-o", str(driver_exe)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_bld.returncode, 0, f"driver build failed:\n{proc_bld.stderr}")

            n_dim, k_dim = 128, 256
            n_tile_rows = (n_dim + 15) >> 4
            k_tiles = k_dim >> 4
            row_scales = [rng.uniform(0.01, 0.05) for _ in range(n_dim)]
            # Unrotated activations (CG_BASIS_NONE) covering full int8 range.
            x_i8_64 = [[rng.randint(-127, 127) for _ in range(k_dim)] for _ in range(64)]
            x_sc_64 = [rng.uniform(0.08, 0.12) for _ in range(64)]
            rs_path = tdir / "rs.bin"
            x64_path = tdir / "x64.bin"
            xs64_path = tdir / "xs64.bin"
            rs_path.write_bytes(_pack_f32(row_scales))
            x64_path.write_bytes(_pack_i8_mat(x_i8_64))
            xs64_path.write_bytes(_pack_f32(x_sc_64))

            def run_gpu(mode: str, fam: int, bpw: int, m_dim: int, w_path: pathlib.Path, tag: str) -> list[list[float]]:
                pfx = tdir / tag
                proc = subprocess.run(
                    [
                        str(driver_exe), mode, str(fam), str(bpw),
                        str(m_dim), str(n_dim), str(k_dim),
                        str(w_path), str(rs_path), str(x64_path), str(xs64_path), str(pfx),
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(proc.returncode, 0, f"{tag} failed:\n{proc.stderr}")
                n_groups = (n_dim + 127) >> 7
                q_vals = list(struct.unpack(f"<{m_dim * n_dim}b", pathlib.Path(f"{pfx}_yq.bin").read_bytes()))
                sc_vals = list(struct.unpack(f"<{m_dim * n_groups}H", pathlib.Path(f"{pfx}_ysc.bin").read_bytes()))
                return dequant_i8_ue8m7_rows(q_vals, sc_vals, m_dim, n_dim)

            for name, (_cid, _bpwx, fam, bpw, _req_basis) in QTIP_TRELLIS_CODECS.items():
                n_words = n_tile_rows * k_tiles * (bpw * 8)
                w_words = [rng.getrandbits(32) for _ in range(n_words)]
                w_path = tdir / f"w_{name}.bin"
                w_path.write_bytes(pack_u32_bytes(w_words))

                ref_64 = qtip_matmul_fp64(
                    w_words, row_scales, x_i8_64, x_sc_64,
                    n_dim=n_dim, k_dim=k_dim, family=fam, bpw=bpw,
                )
                ref_1 = ref_64[0]
                y_gemv_1 = run_gpu("gemv", fam, bpw, 1, w_path, f"gemv1_{name}")[0]
                y_imma_1 = run_gpu("imma", fam, bpw, 1, w_path, f"imma1_{name}")[0]
                y_imma_64 = run_gpu("imma", fam, bpw, 64, w_path, f"imma64_{name}")

                cos_g1 = cosine_sim_fp64(ref_1, y_gemv_1)
                tp_g1 = tail_p999_ratio_fp64(ref_1, y_gemv_1)
                cos_gi = cosine_sim_fp64(y_gemv_1, y_imma_1)
                flat_ref64 = [v for r in ref_64 for v in r]
                flat_est64 = [v for r in y_imma_64 for v in r]
                cos_i64 = cosine_sim_fp64(flat_ref64, flat_est64)
                tp_i64 = max(tail_p999_ratio_fp64(ref_64[m], y_imma_64[m]) for m in range(64))

                self.assertGreaterEqual(cos_g1, 0.999, f"{name} GEMV M=1 cos={cos_g1:.6f}")
                self.assertLess(tp_g1, 0.05, f"{name} GEMV M=1 tail_p999={tp_g1:.6f}")
                self.assertGreaterEqual(cos_gi, 0.9999, f"{name} GEMV vs IMMA M=1 cos={cos_gi:.6f}")
                self.assertGreaterEqual(cos_i64, 0.999, f"{name} IMMA M=64 cos={cos_i64:.6f}")
                self.assertLess(tp_i64, 0.05, f"{name} IMMA M=64 tail_p999={tp_i64:.6f}")

                wrong_fam = (fam + 1) % 3
                ref_bad_fam = qtip_matmul_fp64(
                    w_words, row_scales, x_i8_64[:1], x_sc_64[:1],
                    n_dim=n_dim, k_dim=k_dim, family=wrong_fam, bpw=bpw,
                )[0]
                self.assertLess(abs(cosine_sim_fp64(ref_bad_fam, y_gemv_1)), 0.5, f"{name}: wrong family did not fail parity")
                if bpw == 2:
                    w_wrong_bpw = w_words + [rng.getrandbits(32) for _ in range(n_tile_rows * k_tiles * 8)]
                    ref_bad_bpw = qtip_matmul_fp64(
                        w_wrong_bpw, row_scales, x_i8_64[:1], x_sc_64[:1],
                        n_dim=n_dim, k_dim=k_dim, family=fam, bpw=3,
                    )[0]
                    self.assertLess(abs(cosine_sim_fp64(ref_bad_bpw, y_gemv_1)), 0.5, f"{name}: 2b vs 3b did not fail parity")


if __name__ == "__main__":
    unittest.main()
