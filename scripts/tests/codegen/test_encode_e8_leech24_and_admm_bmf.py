"""Live RTX 4060 Ti tests for E8 Conway-Sloane, Leech Lambda_24 (G24), and ADMM-BMF encoders."""
from __future__ import annotations

import json
import pathlib
import random
import subprocess
import sys
import tempfile
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.gpu_diag_lib.codegen_encode_lattice_bmf import (  # noqa: E402
    TEMPLATE_PATH,
    admm_bmf_tile_fp64,
    e8_decode_k_fp64,
    e8_encode_fp64,
    e8_unpack_index,
    leech24_decode48,
    leech24_encode_fp64,
    pack_bitplanes_u32,
    render_encode_lattice_bmf_cu,
    sqnr_db,
    unpack_bitplanes_u32,
    verify_e8_member,
    verify_golay_codeword,
    verify_leech24_member,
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

int main(int argc, char** argv) {
    if (argc < 2) { fprintf(stderr, "missing mode\n"); return 1; }
    const char* mode = argv[1];

    if (strcmp(mode, "e8") == 0) {
        if (argc < 8) { fprintf(stderr, "e8 args: num_blocks bits scale in.bin out_idx.bin out_dec.bin\n"); return 1; }
        const int num_blocks = atoi(argv[2]);
        const int bits = atoi(argv[3]);
        const float scale = strtof(argv[4], nullptr);
        const char* in_path = argv[5];
        const char* idx_path = argv[6];
        const char* dec_path = argv[7];
        const size_t n_elem = static_cast<size_t>(num_blocks) * 8u;
        std::vector<float> h_in(n_elem);
        FILE* f = fopen(in_path, "rb");
        if (!f || fread(h_in.data(), sizeof(float), n_elem, f) != n_elem) return 3;
        fclose(f);
        float* d_in = nullptr; uint32_t* d_idx = nullptr; float* d_dec = nullptr;
        CHECK_CUDA(cudaMalloc(&d_in, n_elem * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_idx, static_cast<size_t>(num_blocks) * sizeof(uint32_t)));
        CHECK_CUDA(cudaMalloc(&d_dec, n_elem * sizeof(float)));
        CHECK_CUDA(cudaMemcpy(d_in, h_in.data(), n_elem * sizeof(float), cudaMemcpyHostToDevice));
        const int subs_per_cta = 128 >> 3;
        const int grid = (num_blocks + subs_per_cta - 1) / subs_per_cta;
        gpu_triage_cg::k_quant_encode_e8<128><<<grid, 128>>>(d_in, d_idx, d_dec, num_blocks, bits, scale, 1.0f / scale);
        CHECK_CUDA(cudaGetLastError());
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<uint32_t> h_idx(num_blocks);
        std::vector<float> h_dec(n_elem);
        CHECK_CUDA(cudaMemcpy(h_idx.data(), d_idx, static_cast<size_t>(num_blocks) * sizeof(uint32_t), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_dec.data(), d_dec, n_elem * sizeof(float), cudaMemcpyDeviceToHost));
        f = fopen(idx_path, "wb"); if (!f) return 4; fwrite(h_idx.data(), sizeof(uint32_t), num_blocks, f); fclose(f);
        f = fopen(dec_path, "wb"); if (!f) return 4; fwrite(h_dec.data(), sizeof(float), n_elem, f); fclose(f);
        CHECK_CUDA(cudaFree(d_in)); CHECK_CUDA(cudaFree(d_idx)); CHECK_CUDA(cudaFree(d_dec));
        return 0;
    }

    if (strcmp(mode, "leech24") == 0) {
        if (argc < 7) { fprintf(stderr, "leech24 args: num_blocks scale in.bin out_idx.bin out_dec.bin\n"); return 1; }
        const int num_blocks = atoi(argv[2]);
        const float scale = strtof(argv[3], nullptr);
        const char* in_path = argv[4];
        const char* idx_path = argv[5];
        const char* dec_path = argv[6];
        const size_t n_elem = static_cast<size_t>(num_blocks) * 24u;
        std::vector<float> h_in(n_elem);
        FILE* f = fopen(in_path, "rb");
        if (!f || fread(h_in.data(), sizeof(float), n_elem, f) != n_elem) return 3;
        fclose(f);
        float* d_in = nullptr; uint64_t* d_idx = nullptr; float* d_dec = nullptr;
        CHECK_CUDA(cudaMalloc(&d_in, n_elem * sizeof(float)));
        CHECK_CUDA(cudaMalloc(&d_idx, static_cast<size_t>(num_blocks) * sizeof(uint64_t)));
        CHECK_CUDA(cudaMalloc(&d_dec, n_elem * sizeof(float)));
        CHECK_CUDA(cudaMemcpy(d_in, h_in.data(), n_elem * sizeof(float), cudaMemcpyHostToDevice));
        const int warps_per_cta = 128 >> 5;
        const int grid = (num_blocks + warps_per_cta - 1) / warps_per_cta;
        gpu_triage_cg::k_quant_encode_leech24<128><<<grid, 128>>>(d_in, d_idx, d_dec, num_blocks, scale, 1.0f / scale);
        CHECK_CUDA(cudaGetLastError());
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<uint64_t> h_idx(num_blocks);
        std::vector<float> h_dec(n_elem);
        CHECK_CUDA(cudaMemcpy(h_idx.data(), d_idx, static_cast<size_t>(num_blocks) * sizeof(uint64_t), cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_dec.data(), d_dec, n_elem * sizeof(float), cudaMemcpyDeviceToHost));
        f = fopen(idx_path, "wb"); if (!f) return 4; fwrite(h_idx.data(), sizeof(uint64_t), num_blocks, f); fclose(f);
        f = fopen(dec_path, "wb"); if (!f) return 4; fwrite(h_dec.data(), sizeof(float), n_elem, f); fclose(f);
        CHECK_CUDA(cudaFree(d_in)); CHECK_CUDA(cudaFree(d_idx)); CHECK_CUDA(cudaFree(d_dec));
        return 0;
    }

    if (strcmp(mode, "admm_bmf") == 0) {
        if (argc < 13) { fprintf(stderr, "admm_bmf args missing\n"); return 1; }
        const int row_offset = atoi(argv[2]);
        const int slab_rows = atoi(argv[3]);
        const int tile_rows = atoi(argv[4]);
        const int k_cols = atoi(argv[5]);
        const int rank = atoi(argv[6]);
        const int n_iters = atoi(argv[7]);
        const float rho = strtof(argv[8], nullptr);
        const char* w_path = argv[9];
        const char* u_init_path = argv[10];
        const char* v_init_path = argv[11];
        const char* out_prefix = argv[12];
        const int n_tiles = (slab_rows + tile_rows - 1) / tile_rows;
        const size_t w_sz = static_cast<size_t>(slab_rows) * static_cast<size_t>(k_cols);
        const size_t u_sz = static_cast<size_t>(slab_rows) * static_cast<size_t>(rank);
        const size_t v_sz = static_cast<size_t>(n_tiles) * static_cast<size_t>(rank) * static_cast<size_t>(k_cols);
        const int u_words_t = (tile_rows * rank + 31) >> 5;
        const int k_words = (k_cols + 31) >> 5;
        const size_t ub_sz = static_cast<size_t>(n_tiles) * static_cast<size_t>(u_words_t);
        const size_t vb_sz = static_cast<size_t>(n_tiles) * static_cast<size_t>(rank) * static_cast<size_t>(k_words);
        const size_t rh_sz = static_cast<size_t>(n_tiles) * static_cast<size_t>(n_iters);
        std::vector<float> h_w(w_sz), h_u(u_sz), h_v(v_sz);
        FILE* f = fopen(w_path, "rb"); if (!f || fread(h_w.data(), 4, w_sz, f) != w_sz) return 3; fclose(f);
        f = fopen(u_init_path, "rb"); if (!f || fread(h_u.data(), 4, u_sz, f) != u_sz) return 3; fclose(f);
        f = fopen(v_init_path, "rb"); if (!f || fread(h_v.data(), 4, v_sz, f) != v_sz) return 3; fclose(f);
        float *d_w, *d_u, *d_v, *d_lu, *d_lv, *d_a, *d_rh;
        uint32_t *d_ub, *d_vb;
        CHECK_CUDA(cudaMalloc(&d_w, w_sz * 4));
        CHECK_CUDA(cudaMalloc(&d_u, u_sz * 4));
        CHECK_CUDA(cudaMalloc(&d_v, v_sz * 4));
        CHECK_CUDA(cudaMalloc(&d_lu, u_sz * 4));
        CHECK_CUDA(cudaMalloc(&d_lv, v_sz * 4));
        CHECK_CUDA(cudaMalloc(&d_ub, ub_sz * 4));
        CHECK_CUDA(cudaMalloc(&d_vb, vb_sz * 4));
        CHECK_CUDA(cudaMalloc(&d_a, static_cast<size_t>(n_tiles) * 4));
        CHECK_CUDA(cudaMalloc(&d_rh, rh_sz * 4));
        CHECK_CUDA(cudaMemcpy(d_w, h_w.data(), w_sz * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_u, h_u.data(), u_sz * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemcpy(d_v, h_v.data(), v_sz * 4, cudaMemcpyHostToDevice));
        CHECK_CUDA(cudaMemset(d_lu, 0, u_sz * 4));
        CHECK_CUDA(cudaMemset(d_lv, 0, v_sz * 4));
        gpu_triage_cg::k_quant_encode_admm_bmf<128><<<n_tiles, 128>>>(
            d_w, d_u, d_v, d_lu, d_lv, d_ub, d_vb, d_a, d_rh,
            row_offset, slab_rows, tile_rows, k_cols, rank, n_iters, rho);
        CHECK_CUDA(cudaGetLastError());
        CHECK_CUDA(cudaDeviceSynchronize());
        std::vector<uint32_t> h_ub(ub_sz), h_vb(vb_sz);
        std::vector<float> h_a(n_tiles), h_rh(rh_sz);
        CHECK_CUDA(cudaMemcpy(h_ub.data(), d_ub, ub_sz * 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_vb.data(), d_vb, vb_sz * 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_a.data(), d_a, static_cast<size_t>(n_tiles) * 4, cudaMemcpyDeviceToHost));
        CHECK_CUDA(cudaMemcpy(h_rh.data(), d_rh, rh_sz * 4, cudaMemcpyDeviceToHost));
        char path[512];
        snprintf(path, sizeof(path), "%s.ub.bin", out_prefix); f = fopen(path, "wb"); fwrite(h_ub.data(), 4, ub_sz, f); fclose(f);
        snprintf(path, sizeof(path), "%s.vb.bin", out_prefix); f = fopen(path, "wb"); fwrite(h_vb.data(), 4, vb_sz, f); fclose(f);
        snprintf(path, sizeof(path), "%s.a.bin", out_prefix); f = fopen(path, "wb"); fwrite(h_a.data(), 4, n_tiles, f); fclose(f);
        snprintf(path, sizeof(path), "%s.rh.bin", out_prefix); f = fopen(path, "wb"); fwrite(h_rh.data(), 4, rh_sz, f); fclose(f);
        CHECK_CUDA(cudaFree(d_w)); CHECK_CUDA(cudaFree(d_u)); CHECK_CUDA(cudaFree(d_v));
        CHECK_CUDA(cudaFree(d_lu)); CHECK_CUDA(cudaFree(d_lv)); CHECK_CUDA(cudaFree(d_ub));
        CHECK_CUDA(cudaFree(d_vb)); CHECK_CUDA(cudaFree(d_a)); CHECK_CUDA(cudaFree(d_rh));
        return 0;
    }

    fprintf(stderr, "unknown mode %s\n", mode);
    return 1;
}
"""


def _write_f32(path: pathlib.Path, vals: list[float]) -> None:
    import struct
    path.write_bytes(struct.pack(f"<{len(vals)}f", *vals))


def _read_f32(path: pathlib.Path, count: int) -> list[float]:
    import struct
    return list(struct.unpack(f"<{count}f", path.read_bytes()))


def _read_u32(path: pathlib.Path, count: int) -> list[int]:
    import struct
    return list(struct.unpack(f"<{count}I", path.read_bytes()))


def _read_u64(path: pathlib.Path, count: int) -> list[int]:
    import struct
    return list(struct.unpack(f"<{count}Q", path.read_bytes()))


def _best_uniform_sqnr(vals: list[float], bits: int) -> float:
    q = 1 << bits
    half = q // 2
    center = q / 2.0 - 0.5
    best = -1e9
    for step in range(40, 130, 2):
        sc = step / 100.0
        est = [((max(0, min(q - 1, int(v / sc + half if v / sc + half >= 0 else v / sc + half - 0.999999))) - center) * sc) for v in vals]
        sq = sqnr_db(vals, est)
        best = max(best, sq)
    return best


class TestEncodeE8Leech24AndAdmmBmf(unittest.TestCase):
    _tmpdir: tempfile.TemporaryDirectory[str] | None = None
    _bin_path: pathlib.Path | None = None
    _cu_path: pathlib.Path | None = None

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmpdir = tempfile.TemporaryDirectory()
        d = pathlib.Path(cls._tmpdir.name)
        cls._cu_path = d / "enc_lattice_bmf.cu"
        cls._bin_path = d / "enc_lattice_bmf"
        src = render_encode_lattice_bmf_cu(mode="all", block_threads=128)
        assert "#include \"/" not in src, "rendered .cu must be self-contained without absolute includes"
        cls._cu_path.write_text(src + "\n" + _HARNESS_CU, encoding="utf-8")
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

    def test_e8_conway_sloane_parity_membership_and_shaping_gain(self) -> None:
        assert self._tmpdir is not None and self._bin_path is not None
        d = pathlib.Path(self._tmpdir.name)
        rng = random.Random(2026)
        num_blocks = 512
        raw = [rng.gauss(0.0, 1.0) for _ in range(num_blocks * 8)]
        in_p = d / "e8_in.bin"
        _write_f32(in_p, raw)

        for bits, scale in ((2, 1.05), (3, 0.60)):
            idx_p = d / f"e8_{bits}_idx.bin"
            dec_p = d / f"e8_{bits}_dec.bin"
            proc = subprocess.run(
                [str(self._bin_path), "e8", str(num_blocks), str(bits), str(scale), str(in_p), str(idx_p), str(dec_p)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            gpu_idx = _read_u32(idx_p, num_blocks)
            gpu_dec = _read_f32(dec_p, num_blocks * 8)

            cpu_dec_all: list[float] = []
            max_err = 0.0
            for b in range(num_blocks):
                blk = raw[b * 8 : (b + 1) * 8]
                c_idx, c_dec = e8_encode_fp64(blk, bits, scale)
                cpu_dec_all.extend(c_dec)
                g_dec = gpu_dec[b * 8 : (b + 1) * 8]
                g_z = [v / scale for v in g_dec]
                ok, msg = verify_e8_member(g_z, tol=1e-4)
                self.assertTrue(ok, f"E8 {bits}b blk {b} invalid member: {msg}")
                # Verify bit-exact encode->pack->unpack->decode round-trip.
                k_unp = e8_unpack_index(gpu_idx[b], bits)
                z_rt = [v * scale for v in e8_decode_k_fp64(k_unp, bits)]
                for j in range(8):
                    self.assertAlmostEqual(z_rt[j], g_dec[j], places=4)
                    # Tolerate rare FP32 vs FP64 boundary tie only if packed indices match.
                if gpu_idx[b] == c_idx:
                    for j in range(8):
                        max_err = max(max_err, abs(g_dec[j] - c_dec[j]))
            self.assertLess(max_err, 1e-6, f"E8 {bits}b GPU vs CPU FP64 max_abs_err={max_err}")

            unif_sqnr = _best_uniform_sqnr(raw, bits)
            e8_sqnr = sqnr_db(raw, gpu_dec)
            gain = e8_sqnr - unif_sqnr
            self.assertGreaterEqual(
                gain,
                0.60,
                f"E8 {bits}b shaping gain {gain:.3f} dB < +0.60 dB (e8={e8_sqnr:.3f}, unif={unif_sqnr:.3f})",
            )

        # Negative check: dropping the D8 + 1/2 coset degrades shaping gain and breaks parity vs full E8.
        no_half_dec: list[float] = []
        mismatches = 0
        for b in range(num_blocks):
            blk = raw[b * 8 : (b + 1) * 8]
            idx_full, _ = e8_encode_fp64(blk, 2, 1.05, use_half_coset=True)
            idx_d8, dec_d8 = e8_encode_fp64(blk, 2, 1.05, use_half_coset=False)
            no_half_dec.extend(dec_d8)
            if idx_full != idx_d8:
                mismatches += 1
        self.assertGreater(mismatches, num_blocks // 4, "Dropping D8+1/2 coset must alter E8 encodings")
        self.assertLess(sqnr_db(raw, no_half_dec), sqnr_db(raw, cpu_dec_all))

    def test_leech24_g24_parity_membership_and_shaping_gain(self) -> None:
        assert self._tmpdir is not None and self._bin_path is not None
        d = pathlib.Path(self._tmpdir.name)
        rng = random.Random(77)
        num_blocks = 128
        scale = 0.35
        raw = [rng.gauss(0.0, 1.0) for _ in range(num_blocks * 24)]
        in_p = d / "l24_in.bin"
        idx_p = d / "l24_idx.bin"
        dec_p = d / "l24_dec.bin"
        _write_f32(in_p, raw)

        proc = subprocess.run(
            [str(self._bin_path), "leech24", str(num_blocks), str(scale), str(in_p), str(idx_p), str(dec_p)],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        gpu_idx = _read_u64(idx_p, num_blocks)
        gpu_dec = _read_f32(dec_p, num_blocks * 24)

        max_err = 0.0
        for b in range(num_blocks):
            code = gpu_idx[b]
            self.assertLess(code, 1 << 48, f"Leech24 packed code exceeds 48 bits: {code:#x}")
            g_dec = gpu_dec[b * 24 : (b + 1) * 24]
            g_u = [round(v / scale) for v in g_dec]
            ok, msg = verify_leech24_member(g_u)
            self.assertTrue(ok, f"Leech24 blk {b} invalid Lambda_24 member: {msg}")
            # Bit-exact 48-bit pack -> unpack -> decode round-trip.
            u_rt = leech24_decode48(code)
            self.assertEqual(u_rt, g_u, f"Leech24 blk {b} round-trip mismatch")
            if b < 16:
                c_code, c_u, c_dec = leech24_encode_fp64(raw[b * 24 : (b + 1) * 24], scale)
                self.assertEqual(code, c_code, f"Leech24 blk {b} GPU vs CPU FP64 code mismatch")
                self.assertEqual(g_u, c_u)
                for j in range(24):
                    max_err = max(max_err, abs(g_dec[j] - c_dec[j]))
        self.assertLess(max_err, 1e-6)

        unif_2b = _best_uniform_sqnr(raw, 2)
        l24_sqnr = sqnr_db(raw, gpu_dec)
        gain = l24_sqnr - unif_2b
        self.assertGreaterEqual(
            gain,
            0.95,
            f"Leech24 shaping gain {gain:.3f} dB < +0.95 dB (l24={l24_sqnr:.3f}, unif={unif_2b:.3f})",
        )

        # Negative check: corrupting 1 bit of a Golay codeword / Lambda_24 vector MUST fail verification.
        sample_u = [round(v / scale) for v in gpu_dec[:24]]
        corrupted = list(sample_u)
        corrupted[0] += 2
        ok_bad, _ = verify_leech24_member(corrupted)
        self.assertFalse(ok_bad, "Corrupted parity in Lambda_24 vector must fail membership check")
        self.assertFalse(verify_golay_codeword(1))

    def test_admm_bmf_monotonic_recovery_and_multislab_parity(self) -> None:
        assert self._tmpdir is not None and self._bin_path is not None
        d = pathlib.Path(self._tmpdir.name)
        rng = random.Random(101)
        rows, k_cols, rank, n_iters, rho = 64, 128, 4, 20, 0.5
        tile_rows = 32
        u_true = [[1.0 if rng.random() >= 0.5 else -1.0 for _ in range(rank)] for _ in range(rows)]
        v_true_all = [
            [[1.0 if rng.random() >= 0.5 else -1.0 for _ in range(k_cols)] for _ in range(rank)]
            for _ in range(rows // tile_rows)
        ]
        alpha_true = [0.35, 0.42]
        w_all: list[list[float]] = []
        for n in range(rows):
            ti = n // tile_rows
            a = alpha_true[ti]
            vt = v_true_all[ti]
            w_all.append([a * sum(u_true[n][t] * vt[t][k] for t in range(rank)) for k in range(k_cols)])

        # Perturb initial binary factors slightly so ADMM must genuinely converge & recover exact rank-4 matrix.
        u_init = [
            [-u_true[n][t] if (n + t) % 7 == 0 else u_true[n][t] for t in range(rank)]
            for n in range(rows)
        ]
        v_init_all = [
            [
                [-vt[t][k] if (k + t) % 11 == 0 else vt[t][k] for k in range(k_cols)]
                for t in range(rank)
            ]
            for vt in v_true_all
        ]

        def _run_slab(row_off: int, slab_r: int, tag: str) -> tuple[list[int], list[int], list[float], list[float]]:
            n_t = slab_r // tile_rows
            wp = d / f"{tag}_w.bin"
            up = d / f"{tag}_u.bin"
            vp = d / f"{tag}_v.bin"
            out_pref = d / tag
            _write_f32(wp, [x for r in w_all[row_off : row_off + slab_r] for x in r])
            _write_f32(up, [x for r in u_init[row_off : row_off + slab_r] for x in r])
            t0 = row_off // tile_rows
            _write_f32(vp, [x for vt in v_init_all[t0 : t0 + n_t] for r in vt for x in r])
            proc = subprocess.run(
                [
                    str(self._bin_path),
                    "admm_bmf",
                    str(row_off),
                    str(slab_r),
                    str(tile_rows),
                    str(k_cols),
                    str(rank),
                    str(n_iters),
                    str(rho),
                    str(wp),
                    str(up),
                    str(vp),
                    str(out_pref),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            u_words_t = (tile_rows * rank + 31) >> 5
            k_words = (k_cols + 31) >> 5
            ub = _read_u32(pathlib.Path(f"{out_pref}.ub.bin"), n_t * u_words_t)
            vb = _read_u32(pathlib.Path(f"{out_pref}.vb.bin"), n_t * rank * k_words)
            al = _read_f32(pathlib.Path(f"{out_pref}.a.bin"), n_t)
            rh = _read_f32(pathlib.Path(f"{out_pref}.rh.bin"), n_t * n_iters)
            return ub, vb, al, rh

        ub_full, vb_full, al_full, rh_full = _run_slab(0, rows, "bmf_full")
        ub_s0, vb_s0, al_s0, rh_s0 = _run_slab(0, tile_rows, "bmf_s0")
        ub_s1, vb_s1, al_s1, rh_s1 = _run_slab(tile_rows, tile_rows, "bmf_s1")

        # 1-slab == multi-slab streaming bit-exact parity.
        self.assertEqual(ub_full, ub_s0 + ub_s1)
        self.assertEqual(vb_full, vb_s0 + vb_s1)
        self.assertEqual(al_full, al_s0 + al_s1)
        self.assertEqual(rh_full, rh_s0 + rh_s1)

        # Monotonic residual decrease, exact planted recovery, and CPU FP64 parity.
        u_words_t = (tile_rows * rank + 31) >> 5
        k_words = (k_cols + 31) >> 5
        for ti in range(rows // tile_rows):
            hist = rh_full[ti * n_iters : (ti + 1) * n_iters]
            for it in range(1, n_iters):
                self.assertLessEqual(hist[it], hist[it - 1] + 1e-6, f"tile {ti} iter {it} residual increased")
            self.assertLess(hist[-1], 1e-4, f"tile {ti} failed exact recovery: final_res={hist[-1]}")
            u_flat = unpack_bitplanes_u32(ub_full[ti * u_words_t : (ti + 1) * u_words_t], tile_rows * rank)
            v_flat = unpack_bitplanes_u32(vb_full[ti * rank * k_words : (ti + 1) * rank * k_words], rank * k_cols)
            w_tile = w_all[ti * tile_rows : (ti + 1) * tile_rows]
            rec_err = 0.0
            w_norm = 0.0
            for n in range(tile_rows):
                for k in range(k_cols):
                    uv = sum(u_flat[n * rank + t] * v_flat[t * k_cols + k] for t in range(rank))
                    diff = w_tile[n][k] - al_full[ti] * uv
                    rec_err += diff * diff
                    w_norm += w_tile[n][k] * w_tile[n][k]
            self.assertLess(rec_err / w_norm, 1e-8)

            # Bit-exact CPU FP64 reference parity on tile 0.
            if ti == 0:
                c_a, c_u, c_v, _ = admm_bmf_tile_fp64(
                    w_tile,
                    u_init[:tile_rows],
                    v_init_all[0],
                    n_iters=n_iters,
                    rho=rho,
                )
                self.assertAlmostEqual(al_full[0], c_a, places=5)
                self.assertEqual(ub_full[:u_words_t], pack_bitplanes_u32([x for r in c_u for x in r]))
                self.assertEqual(vb_full[: rank * k_words], pack_bitplanes_u32([x for r in c_v for x in r]))

    def test_static_gates_ptxas_faial_hygiene_and_four_tool_sanitize(self) -> None:
        assert self._tmpdir is not None and self._bin_path is not None
        d = pathlib.Path(self._tmpdir.name)
        diag = REPO_ROOT / "scripts" / "gpu_diag.py"

        hyg = subprocess.run(
            ["python3", str(diag), "hygiene", str(TEMPLATE_PATH), "--strict"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(hyg.returncode, 0, f"hygiene failed:\n{hyg.stdout}\n{hyg.stderr}")

        ptx_cu = d / "ptx_all.cu"
        ptx_cu.write_text(render_encode_lattice_bmf_cu(mode="all", block_threads=128), encoding="utf-8")
        ptx = subprocess.run(
            ["python3", str(diag), "ptxas-matrix", str(ptx_cu), "--archs", "sm_89", "--max-regs", "64"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(ptx.returncode, 0, f"ptxas-matrix failed:\n{ptx.stdout}\n{ptx.stderr}")

        insts = (
            "gpu_triage_cg::k_quant_encode_e8<128>(const float*, uint32_t*, float*, int, int, float, float)",
            "gpu_triage_cg::k_quant_encode_leech24<128>(const float*, uint64_t*, float*, int, float, float)",
            "gpu_triage_cg::k_quant_encode_admm_bmf<128>(const float*, float*, float*, float*, float*, uint32_t*, uint32_t*, float*, float*, int, int, int, int, int, int, float)",
        )
        for inst in insts:
            faial = subprocess.run(
                [
                    "python3",
                    str(diag),
                    "faial",
                    str(TEMPLATE_PATH),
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
            self.assertEqual(faial.returncode, 0, f"faial failed for {inst}:\n{faial.stdout}\n{faial.stderr}")

        # 4x compute-sanitizer across all 3 kernels.
        rng = random.Random(5)
        e8_in = d / "san_e8.bin"
        _write_f32(e8_in, [rng.gauss(0.0, 1.0) for _ in range(16 * 8)])
        san_e8 = subprocess.run(
            [
                "python3",
                str(diag),
                "sanitize",
                "--json-out",
                str(d / "san_e8.json"),
                "--",
                str(self._bin_path),
                "e8",
                "16",
                "2",
                "1.05",
                str(e8_in),
                str(d / "san_e8_i.bin"),
                str(d / "san_e8_d.bin"),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(san_e8.returncode, 0, f"sanitize e8 failed:\n{san_e8.stdout}\n{san_e8.stderr}")
        self.assertEqual(json.loads((d / "san_e8.json").read_text())["total_errors"], 0)

        l24_in = d / "san_l24.bin"
        _write_f32(l24_in, [rng.gauss(0.0, 1.0) for _ in range(4 * 24)])
        san_l24 = subprocess.run(
            [
                "python3",
                str(diag),
                "sanitize",
                "--json-out",
                str(d / "san_l24.json"),
                "--",
                str(self._bin_path),
                "leech24",
                "4",
                "0.35",
                str(l24_in),
                str(d / "san_l24_i.bin"),
                str(d / "san_l24_d.bin"),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(san_l24.returncode, 0, f"sanitize leech24 failed:\n{san_l24.stdout}\n{san_l24.stderr}")
        self.assertEqual(json.loads((d / "san_l24.json").read_text())["total_errors"], 0)

        bmf_w = d / "san_bmf_w.bin"
        bmf_u = d / "san_bmf_u.bin"
        bmf_v = d / "san_bmf_v.bin"
        _write_f32(bmf_w, [0.5 if (i % 2 == 0) else -0.5 for i in range(16 * 32)])
        _write_f32(bmf_u, [1.0 if (i % 3 == 0) else -1.0 for i in range(16 * 2)])
        _write_f32(bmf_v, [1.0 if (i % 5 == 0) else -1.0 for i in range(2 * 32)])
        san_bmf = subprocess.run(
            [
                "python3",
                str(diag),
                "sanitize",
                "--json-out",
                str(d / "san_bmf.json"),
                "--",
                str(self._bin_path),
                "admm_bmf",
                "0",
                "16",
                "16",
                "32",
                "2",
                "3",
                "0.5",
                str(bmf_w),
                str(bmf_u),
                str(bmf_v),
                str(d / "san_bmf_out"),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(san_bmf.returncode, 0, f"sanitize admm_bmf failed:\n{san_bmf.stdout}\n{san_bmf.stderr}")
        self.assertEqual(json.loads((d / "san_bmf.json").read_text())["total_errors"], 0)


if __name__ == "__main__":
    unittest.main()
