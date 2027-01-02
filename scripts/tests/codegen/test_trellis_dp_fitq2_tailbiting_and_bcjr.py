"""Live RTX 4060 Ti tests for upgraded skel_trellis_dp.cuh (18/18 FITQ2, top-16 pre-filter, OLS, BCJR)."""
from __future__ import annotations

import array
import math
import pathlib
import random
import shutil
import struct
import subprocess
import tempfile
import unittest

from scripts.gpu_diag_lib.codegen_trellis_encode import (
    compute_bcjr_posteriors_fp64,
    compute_ols_row_scale_fp64,
    load_fitq2_descriptors,
    render_trellis_encode_cu,
)
from scripts.gpu_diag_lib.ptxas_tool import nvcc_arch_flags

_REPO = pathlib.Path(__file__).resolve().parents[3]
_DIAG = _REPO / "scripts" / "gpu_diag.py"

_REAL_DEC_WRAPPER = r"""
#include <cstdint>
#include <cuda_runtime.h>

namespace gpu_triage_cg {
@@REAL_FITQ2_DECODER@@

template <typename Fam>
__device__ __forceinline__ void decode_real_tile(
    const uint32_t* tile, int vec, int bits_l, int ksc, int wc, int fb, int sc, int dl, int c256, float unit,
    int r, int tg, float* dst_tile
) {
    uint32_t p = 0u;
    if (vec == 16 && bits_l == 32 && ksc == 8 && wc == 4 && fb == 0) {
        p = fitq2_tile_u8x4<Fam, 16, 32, 8, 4, 0, 1, 0, false>(tile, r, tg);
    } else if (vec == 16 && bits_l == 32 && ksc == 12 && wc == 6 && fb == 0) {
        p = fitq2_tile_u8x4<Fam, 16, 32, 12, 6, 0, 1, 0, false>(tile, r, tg);
    } else if (vec == 8 && bits_l == 32 && ksc == 8 && wc == 8 && fb == 0) {
        p = fitq2_tile_u8x4<Fam, 8, 32, 8, 8, 0, 1, 0, false>(tile, r, tg);
    } else if (vec == 8 && bits_l == 32 && ksc == 10 && wc == 10 && fb == 0) {
        p = fitq2_tile_u8x4<Fam, 8, 32, 10, 10, 0, 1, 0, false>(tile, r, tg);
    } else if (vec == 8 && bits_l == 32 && ksc == 12 && wc == 12 && fb == 0) {
        p = fitq2_tile_u8x4<Fam, 8, 32, 12, 12, 0, 1, 0, false>(tile, r, tg);
    } else if (vec == 4 && bits_l == 32 && ksc == 7 && wc == 14 && fb == 0) {
        p = fitq2_tile_u8x4<Fam, 4, 32, 7, 14, 0, 1, 0, false>(tile, r, tg);
    } else if (vec == 4 && bits_l == 32 && ksc == 8 && wc == 16 && fb == 0) {
        p = fitq2_tile_u8x4<Fam, 4, 32, 8, 16, 0, 1, 0, false>(tile, r, tg);
    } else if (vec == 4 && bits_l == 32 && ksc == 10 && wc == 20 && fb == 0) {
        p = fitq2_tile_u8x4<Fam, 4, 32, 10, 20, 0, 1, 0, false>(tile, r, tg);
    } else if (vec == 4 && bits_l == 32 && ksc == 12 && wc == 24 && fb == 0) {
        p = fitq2_tile_u8x4<Fam, 4, 32, 12, 24, 0, 1, 0, false>(tile, r, tg);
    } else if (vec == 4 && bits_l == 32 && ksc == 8 && wc == 16 && fb == 1) {
        p = fitq2_tile_u8x4<Fam, 4, 32, 8, 16, 1, 1, 8, false>(tile, r, tg);
    } else if (vec == 4 && bits_l == 24 && ksc == 6 && wc == 12 && fb == 2) {
        p = fitq2_tile_u8x4<Fam, 4, 24, 6, 12, 2, 1, 4, false>(tile, r, tg);
    } else if (vec == 4 && bits_l == 32 && ksc == 8 && wc == 16 && fb == 2) {
        p = fitq2_tile_u8x4<Fam, 4, 32, 8, 16, 2, 1, 4, false>(tile, r, tg);
    } else if (vec == 4 && bits_l == 32 && ksc == 10 && wc == 20 && fb == 2) {
        p = fitq2_tile_u8x4<Fam, 4, 32, 10, 20, 2, 1, 4, false>(tile, r, tg);
    } else if (vec == 4 && bits_l == 32 && ksc == 8 && wc == 16 && fb == 3) {
        p = fitq2_tile_u8x4<Fam, 4, 32, 8, 16, 3, 4, 7, false>(tile, r, tg);
    } else if (vec == 4 && bits_l == 24 && ksc == 6 && wc == 12 && fb == 4) {
        p = fitq2_tile_u8x4<Fam, 4, 24, 6, 12, 4, 3, 4, false>(tile, r, tg);
    } else if (vec == 4 && bits_l == 32 && ksc == 8 && wc == 16 && fb == 4) {
        p = fitq2_tile_u8x4<Fam, 4, 32, 8, 16, 4, 3, 4, false>(tile, r, tg);
    }
    const float centre = static_cast<float>(c256) * 0.00390625f;
    const int idx = r * 16 + tg * 4;
    dst_tile[idx + 0] = (static_cast<float>(p & 0xFFu) - centre) * unit;
    dst_tile[idx + 1] = (static_cast<float>((p >> 8u) & 0xFFu) - centre) * unit;
    dst_tile[idx + 2] = (static_cast<float>((p >> 16u) & 0xFFu) - centre) * unit;
    dst_tile[idx + 3] = (static_cast<float>((p >> 24u) & 0xFFu) - centre) * unit;
}
}

extern "C" __global__ void k_real_fitq2_decode(
    const uint32_t* __restrict__ in_tiles, int n_tiles,
    int fam, int vec, int bits_l, int ksc, int wc, int wf, int fb, int sc, int dl, int c256, float unit,
    float* __restrict__ out_q
) {
    const int b = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (b >= n_tiles || tid >= 64) return;
    const uint32_t* tile = in_tiles + static_cast<size_t>(b) * static_cast<size_t>(wc + wf);
    float* dst = out_q + static_cast<size_t>(b) * 256u;
    const int r = tid >> 2;
    const int tg = tid & 3;
    if (fam == 0) gpu_triage_cg::decode_real_tile<gpu_triage_cg::Fitq2FamV16Lin>(tile, vec, bits_l, ksc, wc, fb, sc, dl, c256, unit, r, tg, dst);
    else if (fam == 1) gpu_triage_cg::decode_real_tile<gpu_triage_cg::Fitq2FamV16Tern>(tile, vec, bits_l, ksc, wc, fb, sc, dl, c256, unit, r, tg, dst);
    else if (fam == 2) gpu_triage_cg::decode_real_tile<gpu_triage_cg::Fitq2FamU4V8>(tile, vec, bits_l, ksc, wc, fb, sc, dl, c256, unit, r, tg, dst);
    else if (fam == 3) gpu_triage_cg::decode_real_tile<gpu_triage_cg::Fitq2FamQ2>(tile, vec, bits_l, ksc, wc, fb, sc, dl, c256, unit, r, tg, dst);
    else if (fam == 4) gpu_triage_cg::decode_real_tile<gpu_triage_cg::Fitq2FamQ3>(tile, vec, bits_l, ksc, wc, fb, sc, dl, c256, unit, r, tg, dst);
    else if (fam == 5) gpu_triage_cg::decode_real_tile<gpu_triage_cg::Fitq2FamQ4>(tile, vec, bits_l, ksc, wc, fb, sc, dl, c256, unit, r, tg, dst);
    else gpu_triage_cg::decode_real_tile<gpu_triage_cg::Fitq2FamSyav>(tile, vec, bits_l, ksc, wc, fb, sc, dl, c256, unit, r, tg, dst);
}
"""

_DRIVER_CPP = r"""
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

struct Fitq2EncCfg {
    int fam, vec, bits_l, ksc, wc, wf, fb, sc, dl, c256;
    float unit;
    int max_c;
};

extern "C" {
__global__ void k_quant_trellis_fitq2_encode(
    const float*, const float*, int, int, Fitq2EncCfg,
    float*, uint32_t*, uint32_t*, uint16_t*, int, uint32_t*, float*, int*
);
__global__ void k_real_fitq2_decode(
    const uint32_t*, int, int, int, int, int, int, int, int, int, int, int, float, float*
);
__global__ void k_quant_trellis_ols_row_scale(
    const float*, const float*, const float*, float*, int, int, float
);
__global__ void k_quant_trellis_bcjr_small_l(
    const float*, float*, float*, float*, int*, int, int, int, float
);
}

static void ck(cudaError_t e, const char* w) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA ERR %s: %s\n", w, cudaGetErrorString(e));
        std::exit(2);
    }
}

static void rd_bin(const char* p, void* dst, size_t n) {
    FILE* f = std::fopen(p, "rb");
    if (!f || std::fread(dst, 1, n, f) != n) { std::fprintf(stderr, "read failed: %s\n", p); std::exit(3); }
    std::fclose(f);
}

static void wr_bin(const char* p, const void* src, size_t n) {
    FILE* f = std::fopen(p, "wb");
    if (!f || std::fwrite(src, 1, n, f) != n) { std::fprintf(stderr, "write failed: %s\n", p); std::exit(4); }
    std::fclose(f);
}

int main(int argc, char** argv) {
    if (argc < 2) return 5;
    const char* cmd = argv[1];
    if (std::strcmp(cmd, "fitq2") == 0) {
        const int n_tiles = std::atoi(argv[2]);
        const int k_beam = std::atoi(argv[3]);
        Fitq2EncCfg cfg{};
        cfg.fam = std::atoi(argv[4]); cfg.vec = std::atoi(argv[5]);
        cfg.bits_l = std::atoi(argv[6]); cfg.ksc = std::atoi(argv[7]);
        cfg.wc = std::atoi(argv[8]); cfg.wf = std::atoi(argv[9]);
        cfg.fb = std::atoi(argv[10]); cfg.sc = std::atoi(argv[11]);
        cfg.dl = std::atoi(argv[12]); cfg.c256 = std::atoi(argv[13]);
        cfg.unit = static_cast<float>(std::atof(argv[14]));
        cfg.max_c = std::atoi(argv[15]);
        const int nsteps = 256 / cfg.vec;
        const int cand_stride = (cfg.ksc >= 10) ? (k_beam * 16) : (k_beam << cfg.ksc);
        const size_t x_cnt = static_cast<size_t>(n_tiles) * 256u;
        const size_t t_cnt = static_cast<size_t>(n_tiles) * static_cast<size_t>(cfg.wc + cfg.wf);
        std::vector<float> hx(x_cnt), hqe(x_cnt), hqd(x_cnt);
        rd_bin(argv[16], hx.data(), x_cnt * sizeof(float));

        float *dx = nullptr, *dgc = nullptr, *dqe = nullptr, *dqd = nullptr;
        uint32_t *dgt = nullptr, *dgl = nullptr, *dt = nullptr;
        uint16_t *dgp = nullptr;
        int* dmc = nullptr;
        ck(cudaMalloc(&dx, x_cnt * sizeof(float)), "dx");
        ck(cudaMalloc(&dgc, static_cast<size_t>(n_tiles) * cand_stride * sizeof(float)), "dgc");
        ck(cudaMalloc(&dgt, static_cast<size_t>(n_tiles) * cand_stride * sizeof(uint32_t)), "dgt");
        ck(cudaMalloc(&dgl, static_cast<size_t>(n_tiles) * nsteps * k_beam * sizeof(uint32_t)), "dgl");
        ck(cudaMalloc(&dgp, static_cast<size_t>(n_tiles) * nsteps * k_beam * sizeof(uint16_t)), "dgp");
        ck(cudaMalloc(&dt, t_cnt * sizeof(uint32_t)), "dt");
        ck(cudaMalloc(&dqe, x_cnt * sizeof(float)), "dqe");
        ck(cudaMalloc(&dqd, x_cnt * sizeof(float)), "dqd");
        ck(cudaMalloc(&dmc, sizeof(int)), "dmc");
        ck(cudaMemcpy(dx, hx.data(), x_cnt * sizeof(float), cudaMemcpyHostToDevice), "cp x");
        ck(cudaMemset(dmc, 0, sizeof(int)), "clr mc");

        // Warmup + timed launch
        k_quant_trellis_fitq2_encode<<<n_tiles, 256>>>(dx, nullptr, n_tiles, k_beam, cfg, dgc, dgt, dgl, dgp, cand_stride, dt, dqe, dmc);
        ck(cudaDeviceSynchronize(), "warm");
        ck(cudaMemset(dmc, 0, sizeof(int)), "clr mc2");
        cudaEvent_t e0, e1;
        cudaEventCreate(&e0); cudaEventCreate(&e1);
        cudaEventRecord(e0);
        k_quant_trellis_fitq2_encode<<<n_tiles, 256>>>(dx, nullptr, n_tiles, k_beam, cfg, dgc, dgt, dgl, dgp, cand_stride, dt, dqe, dmc);
        cudaEventRecord(e1);
        ck(cudaEventSynchronize(e1), "enc");
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, e0, e1);
        cudaEventDestroy(e0); cudaEventDestroy(e1);

        k_real_fitq2_decode<<<n_tiles, 64>>>(dt, n_tiles, cfg.fam, cfg.vec, cfg.bits_l, cfg.ksc, cfg.wc, cfg.wf, cfg.fb, cfg.sc, cfg.dl, cfg.c256, cfg.unit, dqd);
        ck(cudaDeviceSynchronize(), "dec");
        int max_cand = 0;
        ck(cudaMemcpy(&max_cand, dmc, sizeof(int), cudaMemcpyDeviceToHost), "rd mc");
        ck(cudaMemcpy(hqe.data(), dqe, x_cnt * sizeof(float), cudaMemcpyDeviceToHost), "rd qe");
        ck(cudaMemcpy(hqd.data(), dqd, x_cnt * sizeof(float), cudaMemcpyDeviceToHost), "rd qd");
        wr_bin(argv[17], hqe.data(), x_cnt * sizeof(float));
        wr_bin(argv[18], hqd.data(), x_cnt * sizeof(float));
        std::printf("MS=%.4f MAX_CAND=%d\n", ms, max_cand);
        cudaFree(dx); cudaFree(dgc); cudaFree(dgt); cudaFree(dgl); cudaFree(dgp);
        cudaFree(dt); cudaFree(dqe); cudaFree(dqd); cudaFree(dmc);
        return 0;
    }
    if (std::strcmp(cmd, "ols") == 0) {
        const int n_rows = std::atoi(argv[2]);
        const int k_cols = std::atoi(argv[3]);
        const size_t wc = static_cast<size_t>(n_rows) * k_cols;
        std::vector<float> hw(wc), hq(wc), hh(k_cols), hs(n_rows);
        rd_bin(argv[4], hw.data(), wc * sizeof(float));
        rd_bin(argv[5], hq.data(), wc * sizeof(float));
        rd_bin(argv[6], hh.data(), k_cols * sizeof(float));
        float *dw = nullptr, *dq = nullptr, *dh = nullptr, *ds = nullptr;
        ck(cudaMalloc(&dw, wc * sizeof(float)), "dw");
        ck(cudaMalloc(&dq, wc * sizeof(float)), "dq");
        ck(cudaMalloc(&dh, k_cols * sizeof(float)), "dh");
        ck(cudaMalloc(&ds, n_rows * sizeof(float)), "ds");
        ck(cudaMemcpy(dw, hw.data(), wc * sizeof(float), cudaMemcpyHostToDevice), "cp w");
        ck(cudaMemcpy(dq, hq.data(), wc * sizeof(float), cudaMemcpyHostToDevice), "cp q");
        ck(cudaMemcpy(dh, hh.data(), k_cols * sizeof(float), cudaMemcpyHostToDevice), "cp h");
        const int wpc = 128 / 32;
        k_quant_trellis_ols_row_scale<<<(n_rows + wpc - 1) / wpc, 128>>>(dw, dq, dh, ds, n_rows, k_cols, 1.0f);
        ck(cudaDeviceSynchronize(), "ols sync");
        ck(cudaMemcpy(hs.data(), ds, n_rows * sizeof(float), cudaMemcpyDeviceToHost), "rd s");
        wr_bin(argv[7], hs.data(), n_rows * sizeof(float));
        cudaFree(dw); cudaFree(dq); cudaFree(dh); cudaFree(ds);
        return 0;
    }
    if (std::strcmp(cmd, "bcjr") == 0) {
        const int n_steps = std::atoi(argv[2]);
        const int bits_l = std::atoi(argv[3]);
        const int ksc = std::atoi(argv[4]);
        const float inv_t = static_cast<float>(std::atof(argv[5]));
        const int n_states = (bits_l <= 12) ? (1 << bits_l) : 16;
        const size_t ec = static_cast<size_t>(n_steps) * n_states;
        const size_t ac = static_cast<size_t>(n_steps + 1) * n_states;
        std::vector<float> he(ec), hp(ec);
        rd_bin(argv[6], he.data(), ec * sizeof(float));
        float *de = nullptr, *da = nullptr, *db = nullptr, *dp = nullptr;
        int* dst = nullptr;
        ck(cudaMalloc(&de, ec * sizeof(float)), "de");
        ck(cudaMalloc(&da, ac * sizeof(float)), "da");
        ck(cudaMalloc(&db, ac * sizeof(float)), "db");
        ck(cudaMalloc(&dp, ec * sizeof(float)), "dp");
        ck(cudaMalloc(&dst, sizeof(int)), "dst");
        ck(cudaMemcpy(de, he.data(), ec * sizeof(float), cudaMemcpyHostToDevice), "cp e");
        k_quant_trellis_bcjr_small_l<<<1, 256>>>(de, da, db, dp, dst, n_steps, bits_l, ksc, inv_t);
        ck(cudaDeviceSynchronize(), "bcjr sync");
        int st = -99;
        ck(cudaMemcpy(&st, dst, sizeof(int), cudaMemcpyDeviceToHost), "rd st");
        ck(cudaMemcpy(hp.data(), dp, ec * sizeof(float), cudaMemcpyDeviceToHost), "rd p");
        wr_bin(argv[7], hp.data(), ec * sizeof(float));
        std::printf("STATUS=%d\n", st);
        cudaFree(de); cudaFree(da); cudaFree(db); cudaFree(dp); cudaFree(dst);
        return 0;
    }
    return 6;
}
"""


def _write_f32(path: pathlib.Path, vals: list[float]) -> None:
    path.write_bytes(array.array("f", vals).tobytes())


def _read_f32(path: pathlib.Path) -> list[float]:
    arr = array.array("f")
    arr.frombytes(path.read_bytes())
    return list(arr)


def _sqnr_db(ref: list[float], got: list[float]) -> float:
    sig = sum(x * x for x in ref)
    err = sum((a - b) ** 2 for a, b in zip(ref, got, strict=True))
    return 10.0 * math.log10(sig / max(err, 1e-30))


def _kv_line(out: str, key: str) -> str:
    for tok in out.replace("\n", " ").split():
        if tok.startswith(f"{key}="):
            return tok.split("=", 1)[1]
    raise AssertionError(f"Missing `{key}=` in output:\n{out}")


class TrellisDpFitq2TailbitingAndBcjrTests(unittest.TestCase):
    _root: pathlib.Path
    _exe: pathlib.Path
    _descs: dict[str, dict]
    _cu_all: pathlib.Path

    @classmethod
    def setUpClass(cls) -> None:
        cls._root = pathlib.Path(tempfile.mkdtemp(prefix="trellis_r83a_"))
        cls._descs = load_fitq2_descriptors()
        cls._cu_all = cls._root / "trellis_all.cu"
        cls._cu_all.write_text(render_trellis_encode_cu("all"), encoding="utf-8")
        dec_src = (_REPO / "templates" / "backends" / "cuda" / "skel_exl3_fitq2.cuh").read_text(encoding="utf-8")
        prims_src = (_REPO / "templates" / "backends" / "cuda" / "arch_primitives.cuh").read_text(encoding="utf-8")
        from scripts.gpu_diag_lib.codegen_trellis_encode import _extract_prim_or_block, _extract_section
        seen_p: set[str] = set()
        p_parts: list[str] = []
        for pn in ("trellis_k0", "trellis_k1", "trellis_q3_u8x4", "trellis_q4_u8x4"):
            blk = _extract_prim_or_block(prims_src, pn)
            if blk not in seen_p:
                seen_p.add(blk)
                p_parts.append(blk)
        dec_sections = (
            "fitq2_fam_v16_lin", "fitq2_fam_v16_tern", "fitq2_fam_u4_v8",
            "fitq2_fam_q2", "fitq2_fam_q3", "fitq2_fam_q4", "fitq2_fam_syav",
            "fitq2_decode",
        )
        real_dec_code = "\n".join(p_parts) + "\n" + "\n".join(_extract_section(dec_src, s) for s in dec_sections)
        dec_cu = cls._root / "real_dec.cu"
        dec_cu.write_text(_REAL_DEC_WRAPPER.replace("@@REAL_FITQ2_DECODER@@", real_dec_code), encoding="utf-8")
        drv_cu = cls._root / "driver.cu"
        drv_cu.write_text(_DRIVER_CPP, encoding="utf-8")
        cls._exe = cls._root / "trellis_driver"
        inc_dir = str(_REPO / "templates" / "backends" / "cuda")
        nv = subprocess.run(
            ["nvcc", "-O2", "-std=c++17", *nvcc_arch_flags("sm_89"), "-I", inc_dir,
             str(drv_cu), str(cls._cu_all), str(dec_cu), "-o", str(cls._exe)],
            capture_output=True, text=True, check=False,
        )
        if nv.returncode != 0:
            raise AssertionError(f"nvcc compile failed:\n{nv.stderr}")

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls._root, ignore_errors=True)

    def _run_fitq2(self, name: str, n_tiles: int, k_beam: int, x_vals: list[float]) -> tuple[list[float], list[float], float, int]:
        d = self._descs[name]
        p = self._root
        _write_f32(p / "fq_x.bin", x_vals)
        r = subprocess.run(
            [
                str(self._exe), "fitq2", str(n_tiles), str(k_beam),
                str(d["fam"]), str(d["vec"]), str(d["bits_l"]), str(d["ksc"]),
                str(d["wc"]), str(d["wf"]), str(d["fb"]), str(d["sc"]),
                str(d["dl"]), str(d["c256"]), repr(d["unit"]), str(d["max_c"]),
                str(p / "fq_x.bin"), str(p / "fq_qe.bin"), str(p / "fq_qd.bin"),
            ],
            capture_output=True, text=True, check=True,
        )
        return (
            _read_f32(p / "fq_qe.bin"),
            _read_f32(p / "fq_qd.bin"),
            float(_kv_line(r.stdout, "MS")),
            int(_kv_line(r.stdout, "MAX_CAND")),
        )

    def test_01_all_18_fitq2_bit_exact_roundtrip_and_fq2_sqnr(self) -> None:
        self.assertEqual(len(self._descs), 18)
        rng = random.Random(1234)
        n_tiles = 8
        x_gauss = [struct.unpack("<f", struct.pack("<f", rng.gauss(0.0, 1.0)))[0] for _ in range(n_tiles * 256)]
        for name in self._descs:
            k_beam = 256 if name == "fq2" else (16 if self._descs[name]["ksc"] >= 10 else 32)
            qe, qd, _ms, _mc = self._run_fitq2(name, n_tiles, k_beam, x_gauss)
            max_diff = max(abs(a - b) for a, b in zip(qe, qd, strict=True))
            self.assertEqual(max_diff, 0.0, f"{name} round-trip mismatch vs real skel_exl3_fitq2.cuh: {max_diff}")
            if name == "fq2":
                sqnr = _sqnr_db(x_gauss, qd)
                self.assertGreaterEqual(sqnr, 8.8, f"fq2 SQNR {sqnr:.3f} dB < 8.8 dB")

    def test_02_ksc12_prefilter_throughput_and_cand_cap(self) -> None:
        rng = random.Random(77)
        # 340 tiles = 2 full GPU waves on RTX 4060 Ti (34 SMs x 5 CTA/SM = 170 concurrent CTAs).
        n_tiles = 340
        x_vals = [rng.gauss(0.0, 1.0) for _ in range(n_tiles * 256)]
        k_beam = 16
        tiles_4k = (4096 * 2560) // 256  # 40,960 tiles
        for name in ("fq0p75", "fq1p5"):
            self.assertEqual(self._descs[name]["ksc"], 12)
            _qe, _qd, ms, max_cand = self._run_fitq2(name, n_tiles, k_beam, x_vals)
            self.assertLessEqual(max_cand, k_beam * 16, f"{name} pre-filter exceeded cap: {max_cand}")
            est_sec = (ms / 1000.0) * (tiles_4k / n_tiles)
            self.assertLessEqual(est_sec, 4.0, f"{name} extrapolated 4096x2560 time {est_sec:.3f}s > 4.0s")

    def test_03_ols_row_scale_and_bcjr_small_l_and_fail_closed(self) -> None:
        rng = random.Random(55)
        n_rows, k_cols = 32, 256
        h_diag = [0.1 + 19.9 * (j / (k_cols - 1)) for j in range(k_cols)]
        w_rows = [[rng.gauss(0.0, 1.0) for _ in range(k_cols)] for _ in range(n_rows)]
        q_rows = [[w_rows[r][j] * 0.72 + rng.gauss(0.0, 0.15) for j in range(k_cols)] for r in range(n_rows)]
        p = self._root
        _write_f32(p / "ols_w.bin", [v for row in w_rows for v in row])
        _write_f32(p / "ols_q.bin", [v for row in q_rows for v in row])
        _write_f32(p / "ols_h.bin", h_diag)
        subprocess.run(
            [str(self._exe), "ols", str(n_rows), str(k_cols),
             str(p / "ols_w.bin"), str(p / "ols_q.bin"), str(p / "ols_h.bin"), str(p / "ols_s.bin")],
            check=True,
        )
        got_s = _read_f32(p / "ols_s.bin")
        for r in range(n_rows):
            ref_s = compute_ols_row_scale_fp64(w_rows[r], q_rows[r], h_diag, fallback=1.0)
            self.assertAlmostEqual(got_s[r], ref_s, places=6)
            mse_raw = sum(h_diag[j] * (w_rows[r][j] - q_rows[r][j]) ** 2 for j in range(k_cols))
            mse_opt = sum(h_diag[j] * (w_rows[r][j] - got_s[r] * q_rows[r][j]) ** 2 for j in range(k_cols))
            self.assertLess(mse_opt, mse_raw)

        # BCJR L=4 and L=8 match CPU FP64 posteriors (< 1e-5)
        for bits_l, ksc, n_steps in ((4, 2, 6), (8, 2, 4)):
            n_states = 1 << bits_l
            emit = [[rng.uniform(0.0, 3.0) for _ in range(n_states)] for _ in range(n_steps)]
            _write_f32(p / "bc_e.bin", [v for row in emit for v in row])
            res = subprocess.run(
                [str(self._exe), "bcjr", str(n_steps), str(bits_l), str(ksc), "0.75",
                 str(p / "bc_e.bin"), str(p / "bc_p.bin")],
                capture_output=True, text=True, check=True,
            )
            self.assertEqual(int(_kv_line(res.stdout, "STATUS")), 0)
            got_p = _read_f32(p / "bc_p.bin")
            ref_p = compute_bcjr_posteriors_fp64(emit, bits_l, ksc, 0.75)
            max_err = 0.0
            for t in range(n_steps):
                row_p = got_p[t * n_states : (t + 1) * n_states]
                self.assertAlmostEqual(sum(row_p), 1.0, places=5)
                for s in range(n_states):
                    max_err = max(max_err, abs(row_p[s] - ref_p[t][s]))
            self.assertLess(max_err, 1e-5)

        # BCJR L=16 fail-closed (both GPU & CPU)
        _write_f32(p / "bc_e16.bin", [0.0] * (2 * 16))
        res16 = subprocess.run(
            [str(self._exe), "bcjr", "2", "16", "2", "0.75", str(p / "bc_e16.bin"), str(p / "bc_p16.bin")],
            capture_output=True, text=True, check=True,
        )
        self.assertEqual(int(_kv_line(res16.stdout, "STATUS")), -1)
        with self.assertRaises(ValueError):
            compute_bcjr_posteriors_fp64([[0.0]], 16, 2, 0.75)

    def test_04_static_gates_sanitize_and_legacy_trellis_dp(self) -> None:
        # 1. hygiene + ptxas + faial drf/sync on all 3 new sections
        for sec, blk, params in (
            ("trellis_fitq2_beam", 256, ["-p", "n_tiles=4", "-p", "k_beam=32", "-p", "cand_stride=512"]),
            ("trellis_ols_row_scale", 128, ["-p", "n_rows=16", "-p", "k_cols=256"]),
            ("trellis_bcjr_small_l", 256, ["-p", "n_steps=4", "-p", "bits_l=4", "-p", "ksc=2"]),
        ):
            cu = self._root / f"{sec}.cu"
            cu.write_text(render_trellis_encode_cu(sec), encoding="utf-8")
            hyg = subprocess.run(["python3", str(_DIAG), "hygiene", str(cu), "--strict"], capture_output=True, text=True, check=False)
            self.assertEqual(hyg.returncode, 0, f"hygiene failed on {sec}:\n{hyg.stdout}")
            ptx = subprocess.run(["python3", str(_DIAG), "ptxas-matrix", str(cu), "--archs", "sm_89", "--max-regs", "64"], capture_output=True, text=True, check=False)
            self.assertEqual(ptx.returncode, 0, f"ptxas failed on {sec}:\n{ptx.stdout}")
            for mode in ("drf", "sync"):
                fl = subprocess.run(["python3", str(_DIAG), "faial", str(cu), "--mode", mode, "-b", str(blk), *params], capture_output=True, text=True, check=False)
                self.assertEqual(fl.returncode, 0, f"faial {mode} failed on {sec}:\n{fl.stdout}")

        # 2. 4x compute-sanitizer on fq2, fq5 (fb=3), fq0p75 (ksc=12 prefilter), ols, bcjr
        rng = random.Random(31)
        p = self._root
        _write_f32(p / "san_x.bin", [rng.gauss(0.0, 1.0) for _ in range(2 * 256)])
        _write_f32(p / "san_w.bin", [rng.gauss(0.0, 1.0) for _ in range(8 * 64)])
        _write_f32(p / "san_h.bin", [1.0 + j * 0.1 for j in range(64)])
        _write_f32(p / "san_e.bin", [rng.uniform(0.0, 2.0) for _ in range(2 * 16)])
        san_cmds: list[list[str]] = []
        for nm in ("fq2", "fq5", "fq0p75"):
            d = self._descs[nm]
            san_cmds.append([
                "fitq2", "2", "16",
                str(d["fam"]), str(d["vec"]), str(d["bits_l"]), str(d["ksc"]),
                str(d["wc"]), str(d["wf"]), str(d["fb"]), str(d["sc"]),
                str(d["dl"]), str(d["c256"]), repr(d["unit"]), str(d["max_c"]),
                str(p / "san_x.bin"), str(p / "san_qe.bin"), str(p / "san_qd.bin"),
            ])
        san_cmds.append(["ols", "8", "64", str(p / "san_w.bin"), str(p / "san_w.bin"), str(p / "san_h.bin"), str(p / "san_s.bin")])
        san_cmds.append(["bcjr", "2", "4", "2", "0.5", str(p / "san_e.bin"), str(p / "san_p.bin")])
        for args in san_cmds:
            san = subprocess.run(["python3", str(_DIAG), "sanitize", "--", str(self._exe), *args], capture_output=True, text=True, check=False)
            self.assertEqual(san.returncode, 0, f"4x sanitize failed on {args[0]}:\n{san.stdout}\n{san.stderr}")

        # 3. Existing trellis_dp codegen paths remain green
        for legacy_q in ("prmt_fp32", "vabsdiff4_int"):
            out_cu = self._root / f"legacy_{legacy_q}.cu"
            r = subprocess.run(
                ["python3", str(_DIAG), "codegen", "--op", "trellis_dp", "--quant", legacy_q, "--sm", "sm_89", "--variants", "1", "-o", str(out_cu)],
                capture_output=True, text=True, check=False,
            )
            self.assertEqual(r.returncode, 0, f"legacy trellis_dp/{legacy_q} failed:\n{r.stdout}\n{r.stderr}")


if __name__ == "__main__":
    unittest.main()
