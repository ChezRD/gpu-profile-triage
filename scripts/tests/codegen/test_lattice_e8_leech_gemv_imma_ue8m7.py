"""Live RTX 4060 Ti E2E tests for algebraic E8 & Leech24 GEMV/IMMA decoders emitting i8_ue8m7."""
from __future__ import annotations

import json
import random
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SKILL_DIR = Path(__file__).resolve().parents[3]
SCRIPTS_DIR = SKILL_DIR / "scripts"
DIAG_PY = SCRIPTS_DIR / "gpu_diag.py"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from gpu_diag_lib.codegen_encode_lattice_bmf import (  # noqa: E402
    e8_encode_fp64,
    leech24_encode_fp64,
    sqnr_db,
)
from gpu_diag_lib.codegen_lattice_e8_leech import (  # noqa: E402
    e8_matmul_fp64,
    lattice_cos_and_tail_p999,
    leech24_matmul_fp64,
    render_lattice_e8_leech_cu,
    ue8m7_to_f32_host,
)
from gpu_diag_lib.cuda_caps import probe_live_cuda_device  # noqa: E402
from gpu_diag_lib.ptxas_tool import nvcc_arch_flags  # noqa: E402

_DRIVER_CU = r"""
#include <cuda_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define CK(c) do { cudaError_t e_ = (c); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "CUDA ERR %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); \
    std::exit(2); } } while (0)

namespace gpu_triage_cg {
template <int kBits> __global__ void k_lattice_e8_gemv_ue8m7(const uint32_t*, const float*, const int8_t*, int8_t*, uint16_t*, float, int32_t, int32_t);
template <int kBits> __global__ void k_lattice_e8_imma_ue8m7(const uint32_t*, const float*, const int8_t*, const float*, int8_t*, uint16_t*, int32_t, int32_t, int32_t);
__global__ void k_lattice_leech24_gemv_ue8m7(const uint64_t*, const float*, const int8_t*, int8_t*, uint16_t*, float, int32_t, int32_t);
__global__ void k_lattice_leech24_imma_ue8m7(const uint64_t*, const float*, const int8_t*, const float*, int8_t*, uint16_t*, int32_t, int32_t, int32_t);
}  // namespace gpu_triage_cg

static void rd_bin(const std::string& p, void* dst, size_t nb) {
    FILE* f = std::fopen(p.c_str(), "rb");
    if (!f || std::fread(dst, 1, nb, f) != nb) { std::fprintf(stderr, "read fail: %s\n", p.c_str()); std::exit(3); }
    std::fclose(f);
}
static void wr_bin(const std::string& p, const void* src, size_t nb) {
    FILE* f = std::fopen(p.c_str(), "wb");
    if (!f || std::fwrite(src, 1, nb, f) != nb) { std::fprintf(stderr, "write fail: %s\n", p.c_str()); std::exit(3); }
    std::fclose(f);
}
template <typename T> static T* dalloc(size_t n) { T* p = nullptr; CK(cudaMalloc(&p, n * sizeof(T))); return p; }
template <typename T> static T* dload(const std::vector<T>& v) {
    T* p = dalloc<T>(v.size()); CK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); return p;
}

extern "C" void launch_e8(int bits, int is_imma, const uint32_t* wp, const float* rs, const int8_t* x, const float* xs, float x0, int8_t* yq, uint16_t* ys, int m, int n, int k);
extern "C" void launch_l24(int is_imma, const uint64_t* wp, const float* rs, const int8_t* x, const float* xs, float x0, int8_t* yq, uint16_t* ys, int m, int n, int k);

int main(int argc, char** argv) {
    if (argc < 9) return 5;
    std::string kind(argv[1]), dir(argv[2]), oq(argv[7]), os(argv[8]);
    const int m = std::atoi(argv[3]), n = std::atoi(argv[4]), k = std::atoi(argv[5]), is_imma = std::atoi(argv[6]);
    const int ng = (n + 127) / 128;
    std::vector<float> hrs(n), hxs(m);
    std::vector<int8_t> hx(static_cast<size_t>(m) * k), hy(static_cast<size_t>(m) * n);
    std::vector<uint16_t> hys(static_cast<size_t>(m) * ng);
    rd_bin(dir + "/rs.bin", hrs.data(), hrs.size() * 4u);
    rd_bin(dir + "/x.bin", hx.data(), hx.size());
    rd_bin(dir + "/xsc.bin", hxs.data(), hxs.size() * 4u);
    auto* drs = dload(hrs); auto* dx = dload(hx); auto* dxs = dload(hxs);
    auto* dy = dalloc<int8_t>(hy.size()); auto* dys = dalloc<uint16_t>(hys.size());

    if (kind == "e8_2" || kind == "e8_3") {
        std::vector<uint32_t> hw(static_cast<size_t>(n) * (k / 8));
        rd_bin(dir + "/w.bin", hw.data(), hw.size() * 4u);
        auto* dw = dload(hw);
        launch_e8((kind == "e8_3") ? 3 : 2, is_imma, dw, drs, dx, dxs, hxs[0], dy, dys, m, n, k);
        CK(cudaDeviceSynchronize()); cudaFree(dw);
    } else if (kind == "l24") {
        std::vector<uint64_t> hw(static_cast<size_t>(n) * (k / 24));
        rd_bin(dir + "/w.bin", hw.data(), hw.size() * 8u);
        auto* dw = dload(hw);
        launch_l24(is_imma, dw, drs, dx, dxs, hxs[0], dy, dys, m, n, k);
        CK(cudaDeviceSynchronize()); cudaFree(dw);
    } else { return 6; }
    CK(cudaGetLastError());
    CK(cudaMemcpy(hy.data(), dy, hy.size(), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hys.data(), dys, hys.size() * 2u, cudaMemcpyDeviceToHost));
    wr_bin(oq, hy.data(), hy.size()); wr_bin(os, hys.data(), hys.size() * 2u);
    cudaFree(drs); cudaFree(dx); cudaFree(dxs); cudaFree(dy); cudaFree(dys);
    return 0;
}
"""

_LAUNCHERS_CU = r"""
extern "C" void launch_e8(int bits, int is_imma, const uint32_t* wp, const float* rs, const int8_t* x, const float* xs, float x0, int8_t* yq, uint16_t* ys, int m, int n, int k) {
    const int ng = (n + 127) / 128;
    if (is_imma) {
        dim3 g(ng, (m + 7) / 8);
        if (bits == 3) gpu_triage_cg::k_lattice_e8_imma_ue8m7<3><<<g, 128>>>(wp, rs, x, xs, yq, ys, m, n, k);
        else gpu_triage_cg::k_lattice_e8_imma_ue8m7<2><<<g, 128>>>(wp, rs, x, xs, yq, ys, m, n, k);
    } else {
        if (bits == 3) gpu_triage_cg::k_lattice_e8_gemv_ue8m7<3><<<ng, 128>>>(wp, rs, x, yq, ys, x0, n, k);
        else gpu_triage_cg::k_lattice_e8_gemv_ue8m7<2><<<ng, 128>>>(wp, rs, x, yq, ys, x0, n, k);
    }
}
extern "C" void launch_l24(int is_imma, const uint64_t* wp, const float* rs, const int8_t* x, const float* xs, float x0, int8_t* yq, uint16_t* ys, int m, int n, int k) {
    const int ng = (n + 127) / 128;
    if (is_imma) gpu_triage_cg::k_lattice_leech24_imma_ue8m7<<<dim3(ng, (m + 7) / 8), 128>>>(wp, rs, x, xs, yq, ys, m, n, k);
    else gpu_triage_cg::k_lattice_leech24_gemv_ue8m7<<<ng, 128>>>(wp, rs, x, yq, ys, x0, n, k);
}
"""


def _decode_y(qp: Path, sp: Path, m: int, n: int) -> list[float]:
    ng = (n + 127) // 128
    q = struct.unpack(f"<{m * n}b", qp.read_bytes())
    sc = struct.unpack(f"<{m * ng}H", sp.read_bytes())
    return [q[i * n + j] * ue8m7_to_f32_host(sc[i * ng + (j // 128)]) for i in range(m) for j in range(n)]


def _scalar_lloyd_mse_sqnr(vals: list[float], bits: int) -> float:
    # Optimal symmetric uniform scalar quantizer step on N(0, 1) (2b: 4 levels, 3b: 8 levels).
    delta = 0.9957 if bits == 2 else 0.5860
    levels = (1 << bits)
    half = (levels - 1) * 0.5
    q = [max(-half, min(half, round(v / delta - 0.5) + 0.5)) * delta for v in vals]
    return sqnr_db(vals, q)


class LatticeE8LeechGemvImmaTests(unittest.TestCase):
    _tmp: tempfile.TemporaryDirectory[str] | None = None
    _work: Path | None = None
    _kern_cu: Path | None = None
    _exe: Path | None = None

    @classmethod
    def setUpClass(cls) -> None:
        dev = probe_live_cuda_device()
        if dev is None or int(dev.get("sm_num") or 0) < 89:
            raise AssertionError(f"Expected live sm_89+ RTX 4060 Ti, got {dev!r}")
        if not shutil.which("nvcc") or not shutil.which("cuobjdump"):
            raise AssertionError("Expected nvcc and cuobjdump in PATH")
        cls._tmp = tempfile.TemporaryDirectory(prefix="cg_r92a_")
        work = Path(cls._tmp.name)
        cls._work = work
        kern_cu = work / "lat_kern.cu"
        full_cu = work / "lat_full.cu"
        drv_cu = work / "lat_drv.cu"
        kern_src = render_lattice_e8_leech_cu(mode="all", emit_inst=True)
        kern_cu.write_text(kern_src, encoding="utf-8")
        full_cu.write_text(kern_src + "\n" + _LAUNCHERS_CU, encoding="utf-8")
        drv_cu.write_text(_DRIVER_CU, encoding="utf-8")
        arch = nvcc_arch_flags("sm_89")
        fo, do, exe = work / "k.o", work / "d.o", work / "lat_drv"
        for src, obj in ((full_cu, fo), (drv_cu, do)):
            c = subprocess.run(["nvcc", "-O2", "-std=c++17", *arch, "-c", str(src), "-o", str(obj)], capture_output=True, text=True, check=False)
            if c.returncode != 0:
                raise AssertionError(f"nvcc compile failed for {src.name}:\n{c.stderr}")
        lnk = subprocess.run(["nvcc", "-O2", *arch, str(fo), str(do), "-o", str(exe)], capture_output=True, text=True, check=False)
        if lnk.returncode != 0:
            raise AssertionError(f"nvcc link failed:\n{lnk.stderr}")
        cls._kern_cu, cls._exe = kern_cu, exe

    @classmethod
    def tearDownClass(cls) -> None:
        if cls._tmp is not None:
            cls._tmp.cleanup()
            cls._tmp = None

    def _run_e8_case(self, sub: Path, bits: int, m_dim: int, n_dim: int, k_dim: int, seed: int) -> tuple[float, float, float]:
        assert self._exe is not None
        rng = random.Random(seed)
        rs = [0.65 + 0.05 * (r & 7) for r in range(n_dim)]
        w_rows: list[list[int]] = []
        for r in range(n_dim):
            row_pk: list[int] = []
            for _ in range(k_dim // 8):
                blk = [rng.gauss(0.0, 1.0) for _ in range(8)]
                pk, _ = e8_encode_fp64(blk, bits, rs[r])
                row_pk.append(pk)
            w_rows.append(row_pk)
        x_rows = [[rng.randint(-12, 12) for _ in range(k_dim)] for _ in range(m_dim)]
        x_sc = [0.05 + 0.01 * (m & 3) for m in range(m_dim)]
        flat_w = [v for row in w_rows for v in row]
        (sub / "w.bin").write_bytes(struct.pack(f"<{len(flat_w)}I", *flat_w))
        (sub / "rs.bin").write_bytes(struct.pack(f"<{n_dim}f", *rs))
        (sub / "x.bin").write_bytes(struct.pack(f"<{m_dim * k_dim}b", *(v for row in x_rows for v in row)))
        (sub / "xsc.bin").write_bytes(struct.pack(f"<{m_dim}f", *x_sc))
        ref_2d = e8_matmul_fp64(w_rows, rs, x_rows, x_sc, bits)
        ref = [v for row in ref_2d for v in row]

        tag = f"e8_{bits}"
        if m_dim == 1:
            gq, gs, iq, isc = sub / "gq.bin", sub / "gs.bin", sub / "iq.bin", sub / "is.bin"
            subprocess.run([str(self._exe), tag, str(sub), "1", str(n_dim), str(k_dim), "0", str(gq), str(gs)], check=True)
            subprocess.run([str(self._exe), tag, str(sub), "1", str(n_dim), str(k_dim), "1", str(iq), str(isc)], check=True)
            g_f, i_f = _decode_y(gq, gs, 1, n_dim), _decode_y(iq, isc, 1, n_dim)
            cg, tg = lattice_cos_and_tail_p999(g_f, ref)
            ci, _ = lattice_cos_and_tail_p999(i_f, ref)
            cgi, _ = lattice_cos_and_tail_p999(g_f, i_f)
            self.assertGreaterEqual(cg, 0.999)
            self.assertGreaterEqual(ci, 0.999)
            self.assertGreaterEqual(cgi, 0.9999)
            self.assertLess(tg, 0.05)
            return cg, tg, cgi

        iq, isc = sub / "iq64.bin", sub / "is64.bin"
        subprocess.run([str(self._exe), tag, str(sub), str(m_dim), str(n_dim), str(k_dim), "1", str(iq), str(isc)], check=True)
        ci, ti = lattice_cos_and_tail_p999(_decode_y(iq, isc, m_dim, n_dim), ref)
        self.assertGreaterEqual(ci, 0.999)
        self.assertLess(ti, 0.05)
        return ci, ti, 1.0

    def test_01_live_e8_and_leech24_gemv_imma_parity_and_negatives(self) -> None:
        assert self._exe is not None and self._work is not None
        sub = self._work / "t1"
        sub.mkdir(exist_ok=True)
        for bits in (2, 3):
            cg, tg, cgi = self._run_e8_case(sub, bits, 1, 128, 128, 100 + bits)
            ci, ti, _ = self._run_e8_case(sub, bits, 64, 128, 128, 200 + bits)
            print(f"[E8 {bits}b] M1 gemv cos={cg:.6f}(t={tg:.4f}) g_vs_i={cgi:.6f} | M64 imma cos={ci:.6f}(t={ti:.4f})")

        # Negative: running E8 3b bitstream through 2b decoder breaks parity (M2/M3).
        bad_q, bad_s = sub / "badq.bin", sub / "bads.bin"
        subprocess.run([str(self._exe), "e8_2", str(sub), "64", "128", "128", "1", str(bad_q), str(bad_s)], check=True)
        # Re-read last case (bits=3, M=64) reference comparison
        good_f = _decode_y(sub / "iq64.bin", sub / "is64.bin", 64, 128)
        bad_f = _decode_y(bad_q, bad_s, 64, 128)
        c_bad, _ = lattice_cos_and_tail_p999(bad_f, good_f)
        self.assertLess(abs(c_bad), 0.70, f"expected E8 2b vs 3b mismatch, got cos={c_bad}")

        # Leech Lambda_24 (n=128, k=96 = LCM(24,32), M=1 & M=64); encode 16 unique rows & tile across 128
        # with distinct row_scales[0..127] so pure-Python fixture generation stays fast.
        rng = random.Random(555)
        n_dim, k_dim = 128, 96
        rs = [0.28 + 0.02 * (r & 7) for r in range(n_dim)]
        uniq_rows: list[list[int]] = []
        for _r in range(16):
            row_cw: list[int] = []
            for _ in range(k_dim // 24):
                blk = [rng.gauss(0.0, 1.0) for _ in range(24)]
                cw, _, _ = leech24_encode_fp64(blk, 0.36)
                row_cw.append(cw)
            uniq_rows.append(row_cw)
        w_rows = [uniq_rows[r % 16] for r in range(n_dim)]
        flat_cw = [cw for row in w_rows for cw in row]
        (sub / "w.bin").write_bytes(struct.pack(f"<{len(flat_cw)}Q", *flat_cw))
        (sub / "rs.bin").write_bytes(struct.pack(f"<{n_dim}f", *rs))

        for m_dim in (1, 64):
            xr = [[rng.randint(-10, 10) for _ in range(k_dim)] for _ in range(m_dim)]
            xs = [0.05 + 0.01 * (m & 3) for m in range(m_dim)]
            (sub / "x.bin").write_bytes(struct.pack(f"<{m_dim * k_dim}b", *(v for row in xr for v in row)))
            (sub / "xsc.bin").write_bytes(struct.pack(f"<{m_dim}f", *xs))
            ref = [v for row in leech24_matmul_fp64(w_rows, rs, xr, xs) for v in row]
            iq, isc = sub / f"l24_i_{m_dim}.bin", sub / f"l24_is_{m_dim}.bin"
            subprocess.run([str(self._exe), "l24", str(sub), str(m_dim), str(n_dim), str(k_dim), "1", str(iq), str(isc)], check=True)
            i_f = _decode_y(iq, isc, m_dim, n_dim)
            ci, ti = lattice_cos_and_tail_p999(i_f, ref)
            self.assertGreaterEqual(ci, 0.999)
            self.assertLess(ti, 0.05)
            if m_dim == 1:
                gq, gs = sub / "l24_g.bin", sub / "l24_gs.bin"
                subprocess.run([str(self._exe), "l24", str(sub), "1", str(n_dim), str(k_dim), "0", str(gq), str(gs)], check=True)
                g_f = _decode_y(gq, gs, 1, n_dim)
                cg, tg = lattice_cos_and_tail_p999(g_f, ref)
                cgi, _ = lattice_cos_and_tail_p999(g_f, i_f)
                self.assertGreaterEqual(cg, 0.999)
                self.assertGreaterEqual(cgi, 0.9999)
                self.assertLess(tg, 0.05)
                print(f"[Leech24 2b] M1 gemv cos={cg:.6f}(t={tg:.4f}) g_vs_i={cgi:.6f}", end=" | ")
            else:
                print(f"M64 imma cos={ci:.6f}(t={ti:.4f})")

        # Negative: flip 1 bit in packed 48b Leech codeword -> breaks parity (M2).
        corrupt = list(flat_cw)
        for i in range(len(corrupt)):
            corrupt[i] ^= (1 << 5)
        (sub / "w.bin").write_bytes(struct.pack(f"<{len(corrupt)}Q", *corrupt))
        (sub / "x.bin").write_bytes(struct.pack(f"<{k_dim}b", *(rng.randint(-10, 10) for _ in range(k_dim))))
        (sub / "xsc.bin").write_bytes(struct.pack("<f", 0.05))
        xr1 = [list(struct.unpack(f"<{k_dim}b", (sub / "x.bin").read_bytes()))]
        ref1 = [v for row in leech24_matmul_fp64(w_rows, rs, xr1, [0.05]) for v in row]
        subprocess.run([str(self._exe), "l24", str(sub), "1", str(n_dim), str(k_dim), "0", str(bad_q), str(bad_s)], check=True)
        c_lbad, _ = lattice_cos_and_tail_p999(_decode_y(bad_q, bad_s, 1, n_dim), ref1)
        self.assertLess(abs(c_lbad), 0.70, f"expected corrupted Leech24 mismatch, got cos={c_lbad}")

    def test_02_shaping_gain_e8_and_leech24_on_gaussian(self) -> None:
        # Verify lattice shaping gain over matched-rate symmetric uniform scalar quantizer on N(0, 1).
        rng = random.Random(2026)
        samples_e8 = [[rng.gauss(0.0, 1.0) for _ in range(8)] for _ in range(256)]
        flat_e8 = [v for b in samples_e8 for v in b]
        for bits, sc_opt in ((2, 1.05), (3, 0.60)):
            dec = [v for b in samples_e8 for v in e8_encode_fp64(b, bits, sc_opt)[1]]
            gain = sqnr_db(flat_e8, dec) - _scalar_lloyd_mse_sqnr(flat_e8, bits)
            # Note: E8 Voronoi shaping gain ~0.65 dB; assert >= 0.60 dB at optimal scale.
            self.assertGreaterEqual(gain, 0.60, f"E8 {bits}b shaping gain={gain:.3f} dB < 0.60 dB")
            print(f"[Shaping E8 {bits}b] gain={gain:+.3f} dB (sc={sc_opt})")

        samples_l24 = [[rng.gauss(0.0, 1.0) for _ in range(24)] for _ in range(24)]
        flat_l24 = [v for b in samples_l24 for v in b]
        sc_best, best_sqnr = 0.36, -99.0
        for sc in (0.32, 0.36, 0.40):
            dec = [v for b in samples_l24 for v in leech24_encode_fp64(b, sc)[2]]
            s = sqnr_db(flat_l24, dec)
            if s > best_sqnr:
                best_sqnr, sc_best = s, sc
        gain_l24 = best_sqnr - _scalar_lloyd_mse_sqnr(flat_l24, 2)
        self.assertGreaterEqual(gain_l24, 0.95, f"Leech24 shaping gain={gain_l24:.3f} dB < 0.95 dB (sc={sc_best})")
        print(f"[Shaping Leech24 2b] gain={gain_l24:+.3f} dB (sc={sc_best})")

    def test_03_hygiene_ptxas_sass_faial_and_4x_sanitize(self) -> None:
        assert self._kern_cu is not None and self._exe is not None and self._work is not None
        hyg = subprocess.run(["python3", str(DIAG_PY), "hygiene", str(self._kern_cu), "--strict"], capture_output=True, text=True, check=False)
        self.assertEqual(hyg.returncode, 0, f"hygiene failed:\n{hyg.stdout}\n{hyg.stderr}")
        ptx = subprocess.run(["python3", str(DIAG_PY), "ptxas-matrix", str(self._kern_cu), "--archs", "sm_89", "--max-regs", "64"], capture_output=True, text=True, check=False)
        self.assertEqual(ptx.returncode, 0, f"ptxas failed:\n{ptx.stdout}\n{ptx.stderr}")

        # Real cuobjdump -sass check: IMMA.16832.S8, IDP.4A, and 0 FFMA inside K-loops (M1).
        sass = subprocess.run(["cuobjdump", "-sass", str(self._work / "k.o")], capture_output=True, text=True, check=True).stdout
        self.assertIn("IMMA.16832.S8.S8", sass)
        self.assertIn("IDP.4A", sass)
        # Ensure pure-INT K-loop: check IMMA kernels contain no FFMA between IMMA instructions.
        for fn_hdr in ("k_lattice_e8_imma_ue8m7", "k_lattice_leech24_imma_ue8m7"):
            idx = sass.find(fn_hdr)
            self.assertGreaterEqual(idx, 0, f"missing {fn_hdr} in SASS")
            nxt = sass.find("Function :", idx + 10)
            body = sass[idx:] if nxt < 0 else sass[idx:nxt]
            imma_pos = [i for i, ln in enumerate(body.splitlines()) if "IMMA.16832.S8.S8" in ln]
            self.assertGreater(len(imma_pos), 0, f"no IMMA in {fn_hdr}")
            if len(imma_pos) >= 2:
                mid = body.splitlines()[imma_pos[0] : imma_pos[-1]]
                self.assertFalse(any("FFMA" in ln for ln in mid), f"FFMA inside K-loop of {fn_hdr}")

        # faial --mode all --strict-cost across E8 and Leech24 GEMV & IMMA (0 DRF races, 0 BC).
        for mode, params in (
            ("e8_2b_gemv", ["-p", "n_dim=128", "-p", "k_dim=128"]),
            ("e8_2b_imma", ["-p", "m_dim=64", "-p", "n_dim=128", "-p", "k_dim=128"]),
            ("leech24_gemv", ["-p", "n_dim=128", "-p", "k_dim=96"]),
            ("leech24_imma", ["-p", "m_dim=64", "-p", "n_dim=128", "-p", "k_dim=96"]),
        ):
            mcu = self._work / f"{mode}.cu"
            mcu.write_text(render_lattice_e8_leech_cu(mode=mode, emit_inst=True), encoding="utf-8")
            fl = subprocess.run(["python3", str(DIAG_PY), "faial", str(mcu), "--mode", "all", "--strict-cost", "-b", "128", *params], capture_output=True, text=True, check=False)
            self.assertEqual(fl.returncode, 0, f"faial {mode} failed:\n{fl.stdout}\n{fl.stderr}")

        # 4x compute-sanitizer across E8 2b/3b and Leech24 GEMV & IMMA (M4).
        san_dir = self._work / "san"
        san_dir.mkdir(exist_ok=True)
        for kind, k_dim, is_imma in (("e8_2", 128, 0), ("e8_2", 128, 1), ("e8_3", 128, 1), ("l24", 96, 0), ("l24", 96, 1)):
            m_dim = 8 if is_imma else 1
            n_dim = 128
            if kind.startswith("e8"):
                (san_dir / "w.bin").write_bytes(b"\x00" * (n_dim * (k_dim // 8) * 4))
            else:
                (san_dir / "w.bin").write_bytes(b"\x00" * (n_dim * (k_dim // 24) * 8))
            (san_dir / "rs.bin").write_bytes(struct.pack(f"<{n_dim}f", *([0.5] * n_dim)))
            (san_dir / "x.bin").write_bytes(b"\x01" * (m_dim * k_dim))
            (san_dir / "xsc.bin").write_bytes(struct.pack(f"<{m_dim}f", *([0.05] * m_dim)))
            so = san_dir / f"s_{kind}_{is_imma}.json"
            san = subprocess.run(
                ["python3", str(DIAG_PY), "sanitize", "--out", str(so), "--", str(self._exe), kind, str(san_dir),
                 str(m_dim), str(n_dim), str(k_dim), str(is_imma), str(san_dir / "sq.bin"), str(san_dir / "ss.bin")],
                capture_output=True, text=True, check=False, timeout=180,
            )
            self.assertEqual(san.returncode, 0, f"sanitize failed {kind} imma={is_imma}:\n{san.stdout}\n{san.stderr}")
            data = json.loads(so.read_text(encoding="utf-8"))
            self.assertTrue(data.get("passed", False) or data.get("all_passed", False) or data.get("total_errors", 1) == 0, f"sanitize fail: {data}")


if __name__ == "__main__":
    unittest.main()
