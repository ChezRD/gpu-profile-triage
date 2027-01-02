"""Live RTX 4060 Ti parity, codecs.toml, discrimination, SASS, faial, and 4x sanitizer tests for skel_ik_trellis.cuh."""
from __future__ import annotations

import pathlib
import random
import re
import struct
import subprocess
import sys
import tempfile
import tomllib
import unittest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.gpu_diag_lib.codegen_ik_trellis import (  # noqa: E402
    IK_TRELLIS_CODECS,
    VALID_VARIANTS,
    block_words_for_variant,
    cosine_sim_fp64,
    dequant_i8_ue8m7_rows,
    encode_hamming16_11_4,
    hamming16_11_4_syndrome,
    ik_trellis_matmul_fp64,
    render_ik_trellis_cu,
    tail_p999_ratio_fp64,
)
from scripts.gpu_diag_lib.ptxas_tool import nvcc_arch_flags  # noqa: E402

TEMPLATE_CUH = REPO_ROOT / "templates" / "backends" / "cuda" / "skel_ik_trellis.cuh"
CODECS_TOML = REPO_ROOT / "config" / "codecs.toml"
GPU_DIAG = REPO_ROOT / "scripts" / "gpu_diag.py"

_HARNESS_CU = r"""
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <vector>
#include <cuda_runtime.h>

#include "ik_all.cuh"

#define CHECK_CUDA(expr) do { \
    cudaError_t _e = (expr); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s at line %d: %s\n", #expr, __LINE__, cudaGetErrorString(_e)); \
        return 2; \
    } \
} while (0)

static std::vector<uint8_t> read_bin(const char* path) {
    FILE* f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "fopen failed: %s\n", path); exit(3); }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    if (sz > 0 && fread(buf.data(), 1, static_cast<size_t>(sz), f) != static_cast<size_t>(sz)) {
        fprintf(stderr, "fread failed: %s\n", path); exit(3);
    }
    fclose(f);
    return buf;
}

static void write_bin(const char* path, const void* data, size_t nbytes) {
    FILE* f = fopen(path, "wb");
    if (!f) { fprintf(stderr, "fopen failed: %s\n", path); exit(3); }
    if (nbytes > 0 && fwrite(data, 1, nbytes, f) != nbytes) { fprintf(stderr, "fwrite failed: %s\n", path); exit(3); }
    fclose(f);
}

template <int kVariant>
static void launch_case(
    const char* op,
    const uint32_t* d_w, const float* d_rs, const int8_t* d_x, const float* d_xs,
    int8_t* d_oq, uint16_t* d_osc, float x_sc0, int m_dim, int n_dim, int k_dim
) {
    const int gx = (n_dim + 127) >> 7;
    if (strcmp(op, "gemv") == 0) {
        gpu_triage_cg::k_ik_trellis_gemv_ue8m7<kVariant><<<gx, 256>>>(d_w, d_rs, d_x, d_oq, d_osc, x_sc0, n_dim, k_dim);
    } else {
        const dim3 grid(gx, (m_dim + 7) >> 3);
        gpu_triage_cg::k_ik_trellis_imma_ue8m7<kVariant><<<grid, 256>>>(d_w, d_rs, d_x, d_xs, d_oq, d_osc, m_dim, n_dim, k_dim);
    }
}

static int dispatch_variant(
    int v, const char* op,
    const uint32_t* d_w, const float* d_rs, const int8_t* d_x, const float* d_xs,
    int8_t* d_oq, uint16_t* d_osc, float x_sc0, int m_dim, int n_dim, int k_dim
) {
    switch (v) {
        case 0: launch_case<0>(op, d_w, d_rs, d_x, d_xs, d_oq, d_osc, x_sc0, m_dim, n_dim, k_dim); return 0;
        case 1: launch_case<1>(op, d_w, d_rs, d_x, d_xs, d_oq, d_osc, x_sc0, m_dim, n_dim, k_dim); return 0;
        case 2: launch_case<2>(op, d_w, d_rs, d_x, d_xs, d_oq, d_osc, x_sc0, m_dim, n_dim, k_dim); return 0;
        case 3: launch_case<3>(op, d_w, d_rs, d_x, d_xs, d_oq, d_osc, x_sc0, m_dim, n_dim, k_dim); return 0;
        case 4: launch_case<4>(op, d_w, d_rs, d_x, d_xs, d_oq, d_osc, x_sc0, m_dim, n_dim, k_dim); return 0;
        case 5: launch_case<5>(op, d_w, d_rs, d_x, d_xs, d_oq, d_osc, x_sc0, m_dim, n_dim, k_dim); return 0;
        case 6: launch_case<6>(op, d_w, d_rs, d_x, d_xs, d_oq, d_osc, x_sc0, m_dim, n_dim, k_dim); return 0;
        default: fprintf(stderr, "invalid variant=%d\n", v); return 4;
    }
}

static int cmd_run(
    int v, const char* op, int m_dim, int n_dim, int k_dim,
    const char* wp, const char* rsp, const char* xp, const char* xsp, const char* oqp, const char* oscp
) {
    auto hw = read_bin(wp), hrs = read_bin(rsp), hx = read_bin(xp), hxs = read_bin(xsp);
    const int n_groups = (n_dim + 127) >> 7;
    const size_t oq_b = static_cast<size_t>(m_dim) * static_cast<size_t>(n_dim);
    const size_t osc_b = static_cast<size_t>(m_dim) * static_cast<size_t>(n_groups) * 2u;
    float x_sc0 = 0.0f;
    memcpy(&x_sc0, hxs.data(), sizeof(float));

    uint32_t* d_w = nullptr; float* d_rs = nullptr; int8_t* d_x = nullptr; float* d_xs = nullptr;
    int8_t* d_oq = nullptr; uint16_t* d_osc = nullptr;
    CHECK_CUDA(cudaMalloc(&d_w, hw.size())); CHECK_CUDA(cudaMemcpy(d_w, hw.data(), hw.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&d_rs, hrs.size())); CHECK_CUDA(cudaMemcpy(d_rs, hrs.data(), hrs.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&d_x, hx.size())); CHECK_CUDA(cudaMemcpy(d_x, hx.data(), hx.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&d_xs, hxs.size())); CHECK_CUDA(cudaMemcpy(d_xs, hxs.data(), hxs.size(), cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&d_oq, oq_b)); CHECK_CUDA(cudaMalloc(&d_osc, osc_b));

    int rc = dispatch_variant(v, op, d_w, d_rs, d_x, d_xs, d_oq, d_osc, x_sc0, m_dim, n_dim, k_dim);
    if (rc != 0) return rc;
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());

    std::vector<uint8_t> ooq(oq_b), oosc(osc_b);
    CHECK_CUDA(cudaMemcpy(ooq.data(), d_oq, oq_b, cudaMemcpyDeviceToHost));
    CHECK_CUDA(cudaMemcpy(oosc.data(), d_osc, osc_b, cudaMemcpyDeviceToHost));
    write_bin(oqp, ooq.data(), oq_b);
    write_bin(oscp, oosc.data(), osc_b);
    cudaFree(d_w); cudaFree(d_rs); cudaFree(d_x); cudaFree(d_xs); cudaFree(d_oq); cudaFree(d_osc);
    return 0;
}

static int cmd_sanitize() {
    // Exercise all 7 variants on partial (M=11, N=130, K=512) shapes for both GEMV and IMMA.
    constexpr int M = 11, N = 130, K = 512, NBLK = K / 256, MAXW = 34;
    const int n_groups = (N + 127) >> 7;
    uint32_t* d_w = nullptr; float* d_rs = nullptr; int8_t* d_x = nullptr; float* d_xs = nullptr;
    int8_t* d_oq = nullptr; uint16_t* d_osc = nullptr;
    CHECK_CUDA(cudaMalloc(&d_w, static_cast<size_t>(N) * NBLK * MAXW * 4u));
    CHECK_CUDA(cudaMemset(d_w, 0x35, static_cast<size_t>(N) * NBLK * MAXW * 4u));
    std::vector<float> hrs(N, 0.02f), hxs(M, 0.05f);
    CHECK_CUDA(cudaMalloc(&d_rs, N * 4u)); CHECK_CUDA(cudaMemcpy(d_rs, hrs.data(), N * 4u, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&d_x, static_cast<size_t>(M) * K)); CHECK_CUDA(cudaMemset(d_x, 0x11, static_cast<size_t>(M) * K));
    CHECK_CUDA(cudaMalloc(&d_xs, M * 4u)); CHECK_CUDA(cudaMemcpy(d_xs, hxs.data(), M * 4u, cudaMemcpyHostToDevice));
    CHECK_CUDA(cudaMalloc(&d_oq, static_cast<size_t>(M) * N)); CHECK_CUDA(cudaMemset(d_oq, 0, static_cast<size_t>(M) * N));
    CHECK_CUDA(cudaMalloc(&d_osc, static_cast<size_t>(M) * n_groups * 2u)); CHECK_CUDA(cudaMemset(d_osc, 0, static_cast<size_t>(M) * n_groups * 2u));
    for (int v = 0; v < 7; ++v) {
        dispatch_variant(v, "gemv", d_w, d_rs, d_x, d_xs, d_oq, d_osc, 0.05f, 1, N, K);
        dispatch_variant(v, "imma", d_w, d_rs, d_x, d_xs, d_oq, d_osc, 0.05f, M, N, K);
    }
    CHECK_CUDA(cudaGetLastError());
    CHECK_CUDA(cudaDeviceSynchronize());
    cudaFree(d_w); cudaFree(d_rs); cudaFree(d_x); cudaFree(d_xs); cudaFree(d_oq); cudaFree(d_osc);
    return 0;
}

int main(int argc, char** argv) {
    if (argc < 2) return 1;
    if (strcmp(argv[1], "sanitize") == 0) return cmd_sanitize();
    if (strcmp(argv[1], "run") == 0 && argc == 13) {
        return cmd_run(atoi(argv[2]), argv[3], atoi(argv[4]), atoi(argv[5]), atoi(argv[6]),
                       argv[7], argv[8], argv[9], argv[10], argv[11], argv[12]);
    }
    return 1;
}
"""


def _make_weights(rng: random.Random, n_dim: int, k_dim: int, variant: int) -> list[int]:
    k_words = block_words_for_variant(variant)
    n_blocks = k_dim >> 8
    words: list[int] = []
    for _ in range(n_dim * n_blocks):
        if variant == 6:
            hdr = sum(rng.randint(0, 15) << (sb * 4) for sb in range(8))
            blk = [hdr]
            for _grp in range(16):
                cw16 = encode_hamming16_11_4(rng.randint(0, 2047))
                hi16 = rng.randint(0, 0xFFFF)
                lo32 = rng.randint(0, 0xFFFFFFFF)
                blk.append(cw16 | (hi16 << 16))
                blk.append(lo32)
            assert len(blk) == k_words
            words.extend(blk)
        else:
            hdr0 = sum(rng.randint(0, 15) << (sb * 8) for sb in range(4))
            hdr1 = sum(rng.randint(0, 15) << (sb * 8) for sb in range(4))
            blk = [hdr0, hdr1] + [rng.randint(0, 0xFFFFFFFF) for _ in range(k_words - 2)]
            words.extend(blk)
    return words


def _flat(mat: list[list[float]]) -> list[float]:
    return [v for r in mat for v in r]


def _run_cmd(args: list[str], *, check: bool = True, timeout: int = 240) -> subprocess.CompletedProcess[str]:
    return subprocess.run(args, cwd=str(REPO_ROOT), text=True, capture_output=True, check=check, timeout=timeout)


def _sass_kloop_ffma_count(sass_text: str, kernel_substr: str) -> tuple[int, int]:
    """Return (ffma_count, ldg_u8_count) inside the hottest loop of the matched kernel."""
    pat = re.compile(rf"(Function : .*{re.escape(kernel_substr)}.*?)(?=\n\t\tFunction :|\Z)", re.DOTALL)
    m = pat.search(sass_text)
    if m is None:
        return (-1, -1)
    body = m.group(1)
    ldg_u8 = len(re.findall(r"\bLDG\.E\.U8\b", body))
    # Count FFMA strictly inside backward-branch loop labels (between .L_ and BRA targeting it).
    lines = body.splitlines()
    labels: dict[str, int] = {}
    for idx, ln in enumerate(lines):
        lm = re.match(r"\s*(\.L[_\w]+):", ln)
        if lm:
            labels[lm.group(1)] = idx
    kloop_ffma = 0
    for idx, ln in enumerate(lines):
        bm = re.search(r"BRA(?:\.\w+)?\s+(\.L[_\w]+)", ln)
        if bm and bm.group(1) in labels and labels[bm.group(1)] < idx:
            loop_slice = "\n".join(lines[labels[bm.group(1)] : idx + 1])
            if "IMMA." in loop_slice or "IDP.4A" in loop_slice:
                kloop_ffma = max(kloop_ffma, len(re.findall(r"\bFFMA\b", loop_slice)))
    return (kloop_ffma, ldg_u8)


class TestIkTrellisGemvImmaUe8m7(unittest.TestCase):
    _tmpdir: tempfile.TemporaryDirectory[str]
    _work: pathlib.Path
    _bin: pathlib.Path

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmpdir = tempfile.TemporaryDirectory(prefix="ik_r93b_")
        cls._work = pathlib.Path(cls._tmpdir.name)
        cls._bin = cls._work / "harness"
        (cls._work / "ik_all.cuh").write_text(render_ik_trellis_cu(), encoding="utf-8")
        (cls._work / "harness.cu").write_text(_HARNESS_CU, encoding="utf-8")
        res = _run_cmd(
            ["nvcc", "-O3", *nvcc_arch_flags("sm_89"), "-I", str(cls._work), str(cls._work / "harness.cu"), "-o", str(cls._bin)],
            check=False,
        )
        if res.returncode != 0:
            raise RuntimeError(f"nvcc build failed:\n{res.stdout}\n{res.stderr}")

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmpdir.cleanup()

    def _run_gpu(
        self, variant: int, op: str, w_words: list[int], row_scales: list[float],
        x_rows: list[list[int]], x_scales: list[float], n_dim: int, k_dim: int,
    ) -> list[list[float]]:
        m_dim = len(x_rows)
        wp = self._work / "w.bin"
        rsp = self._work / "rs.bin"
        xp = self._work / "x.bin"
        xsp = self._work / "xs.bin"
        oqp = self._work / "oq.bin"
        oscp = self._work / "osc.bin"
        wp.write_bytes(struct.pack(f"<{len(w_words)}I", *w_words))
        rsp.write_bytes(struct.pack(f"<{len(row_scales)}f", *row_scales))
        flat_x = [v for r in x_rows for v in r]
        xp.write_bytes(struct.pack(f"<{len(flat_x)}b", *flat_x))
        xsp.write_bytes(struct.pack(f"<{len(x_scales)}f", *x_scales))
        res = _run_cmd(
            [str(self._bin), "run", str(variant), op, str(m_dim), str(n_dim), str(k_dim),
             str(wp), str(rsp), str(xp), str(xsp), str(oqp), str(oscp)],
            check=False,
        )
        self.assertEqual(res.returncode, 0, f"harness failed:\n{res.stdout}\n{res.stderr}")
        n_groups = (n_dim + 127) >> 7
        scs = list(struct.unpack(f"<{m_dim * n_groups}H", oscp.read_bytes()))
        return dequant_i8_ue8m7_rows(oqp.read_bytes(), scs, m_dim, n_dim)

    def test_codecs_toml_contract_parity(self) -> None:
        cfg = tomllib.loads(CODECS_TOML.read_text(encoding="utf-8"))
        wc = cfg["weight_codecs"]
        for name, (cid, bpw_x1000, var, blk_elems, blk_bytes, req_basis) in IK_TRELLIS_CODECS.items():
            self.assertIn(name, wc, f"Missing {name} in config/codecs.toml")
            entry = wc[name]
            self.assertEqual(entry["codec_id"], cid, name)
            self.assertEqual(entry["bpw_x1000"], bpw_x1000, name)
            self.assertEqual(entry["block_elems"], blk_elems, name)
            self.assertEqual(entry["block_bytes"], blk_bytes, name)
            self.assertEqual(entry["block_bytes"], block_words_for_variant(var) * 4, name)
            self.assertEqual(entry["k_align"], 256, name)
            self.assertEqual(entry["required_basis"], req_basis, name)

    def test_live_all_seven_codecs_fp64_parity_and_gemv_imma_match(self) -> None:
        rng = random.Random(9302026)
        m_dim, n_dim, k_dim = 64, 144, 512
        x_rows = [[rng.randint(-127, 127) for _ in range(k_dim)] for _ in range(m_dim)]
        x_scales = [0.008 + 0.02 * rng.random() for _ in range(m_dim)]
        row_scales = [0.005 + 0.03 * rng.random() for _ in range(n_dim)]

        for name, (_cid, _bpw, var, _be, _bb, _rb) in IK_TRELLIS_CODECS.items():
            w_words = _make_weights(rng, n_dim, k_dim, var)
            ref_64 = ik_trellis_matmul_fp64(w_words, row_scales, x_rows, x_scales, m_dim, n_dim, k_dim, var)
            est_imma = self._run_gpu(var, "imma", w_words, row_scales, x_rows, x_scales, n_dim, k_dim)
            self.assertGreaterEqual(cosine_sim_fp64(_flat(ref_64), _flat(est_imma)), 0.999, f"{name} imma cos")
            self.assertLess(tail_p999_ratio_fp64(_flat(ref_64), _flat(est_imma)), 0.05, f"{name} imma tail")

            est_gemv = self._run_gpu(var, "gemv", w_words, row_scales, x_rows[:1], x_scales[:1], n_dim, k_dim)
            self.assertGreaterEqual(cosine_sim_fp64(ref_64[0], est_gemv[0]), 0.999, f"{name} gemv cos")
            self.assertLess(tail_p999_ratio_fp64(ref_64[0], est_gemv[0]), 0.05, f"{name} gemv tail")
            self.assertGreaterEqual(cosine_sim_fp64(est_gemv[0], est_imma[0]), 0.9999, f"{name} GEMV != IMMA at M=1")

    def test_negative_discrimination_kt_vs_nt_and_formau1_syndrome(self) -> None:
        rng = random.Random(7711)
        n_dim, k_dim = 128, 512
        x_rows = [[rng.randint(-120, 120) for _ in range(k_dim)] for _ in range(8)]
        x_scales = [0.015 for _ in range(8)]
        row_scales = [0.01 for _ in range(n_dim)]

        # iq3_kt (2) vs iq3_nt (4) share identical 104B block layout but distinct codebooks.
        w3 = _make_weights(rng, n_dim, k_dim, 2)
        out_kt3 = self._run_gpu(2, "imma", w3, row_scales, x_rows, x_scales, n_dim, k_dim)
        out_nt3 = self._run_gpu(4, "imma", w3, row_scales, x_rows, x_scales, n_dim, k_dim)
        self.assertLess(cosine_sim_fp64(_flat(out_kt3), _flat(out_nt3)), 0.995, "iq3_kt must differ from iq3_nt")

        # iq4_kt (3) vs iq4_nt (5) share identical 136B block layout but distinct codebooks.
        w4 = _make_weights(rng, n_dim, k_dim, 3)
        out_kt4 = self._run_gpu(3, "imma", w4, row_scales, x_rows, x_scales, n_dim, k_dim)
        out_nt4 = self._run_gpu(5, "imma", w4, row_scales, x_rows, x_scales, n_dim, k_dim)
        self.assertLess(cosine_sim_fp64(_flat(out_kt4), _flat(out_nt4)), 0.995, "iq4_kt must differ from iq4_nt")

        # formau1 (6): flipping 1 bit in every [16,11,4] codeword triggers non-zero syndrome and breaks parity.
        wf = _make_weights(rng, n_dim, k_dim, 6)
        self.assertEqual(hamming16_11_4_syndrome(wf[1] & 0xFFFF), 0)
        self.assertNotEqual(hamming16_11_4_syndrome((wf[1] & 0xFFFF) ^ 0x1), 0)
        out_clean = self._run_gpu(6, "imma", wf, row_scales, x_rows, x_scales, n_dim, k_dim)
        wf_bad = list(wf)
        k_words = block_words_for_variant(6)
        for blk_base in range(0, len(wf_bad), k_words):
            for grp16 in range(16):
                wf_bad[blk_base + 1 + grp16 * 2] ^= (1 << (grp16 & 15))
        out_bad = self._run_gpu(6, "imma", wf_bad, row_scales, x_rows, x_scales, n_dim, k_dim)
        self.assertLess(cosine_sim_fp64(_flat(out_clean), _flat(out_bad)), 0.90, "formau1 1-bit flip must break parity")

    def test_static_hygiene_ptxas_64reg_and_sass_pure_int(self) -> None:
        src = TEMPLATE_CUH.read_text(encoding="utf-8")
        code_lines = "\n".join(ln for ln in src.splitlines() if not ln.lstrip().startswith("//"))
        self.assertIsNone(re.search(r"^\s*#\s*(?:if|ifdef|elif)\b.*__CUDA_ARCH__", code_lines, re.MULTILINE))
        self.assertIsNone(re.search(r"__shared__[^;]*__restrict__", code_lines))
        self.assertNotIn("__constant__", code_lines)

        hyg = _run_cmd([sys.executable, str(GPU_DIAG), "hygiene", str(TEMPLATE_CUH), "--strict"], check=False)
        self.assertEqual(hyg.returncode, 0, f"hygiene failed:\n{hyg.stdout}\n{hyg.stderr}")

        cu = self._work / "ik_all_check.cu"
        cu.write_text(render_ik_trellis_cu(), encoding="utf-8")
        ptx = _run_cmd(
            [sys.executable, str(GPU_DIAG), "ptxas-matrix", str(cu), "--archs", "sm_89", "--max-regs", "64", "--full"],
            check=False,
        )
        self.assertEqual(ptx.returncode, 0, f"ptxas-matrix failed:\n{ptx.stdout}\n{ptx.stderr}")
        rows = re.findall(r"sm_89\s+\|\s+reg=\s*(\d+)\s+stk=\s*(\d+)B\s+spl=(\d+)/(\d+)\s+stl/ldl=(\d+)/(\d+).*?\|\s+(\S+)", ptx.stdout)
        self.assertEqual(len(rows), len(VALID_VARIANTS) * 2, f"Expected 14 kernels:\n{ptx.stdout}")
        for reg_s, stk_s, s0, s1, stl, ldl, name in rows:
            self.assertLessEqual(int(reg_s), 64, f"reg > 64 on {name}: {reg_s}")
            self.assertEqual(int(stk_s), 0, f"stack > 0 on {name}")
            self.assertEqual((int(s0), int(s1), int(stl), int(ldl)), (0, 0, 0, 0), f"spills on {name}")

        sass = _run_cmd(["cuobjdump", "-sass", str(self._bin)], check=False)
        self.assertEqual(sass.returncode, 0, sass.stderr)
        self.assertGreater(len(re.findall(r"\bIMMA\.16832\.S8\b", sass.stdout)), 0, "Expected IMMA.16832.S8")
        self.assertGreater(len(re.findall(r"\bIDP\.4A\b", sass.stdout)), 0, "Expected IDP.4A")
        for v in VALID_VARIANTS:
            for kname in (f"gemv_ue8m7ILi{v}", f"imma_ue8m7ILi{v}"):
                ffma, ldg_u8 = _sass_kloop_ffma_count(sass.stdout, kname)
                self.assertGreaterEqual(ffma, 0, f"kernel {kname} missing in SASS")
                self.assertEqual(ffma, 0, f"FFMA inside K-loop of {kname}: {ffma}")
                self.assertEqual(ldg_u8, 0, f"LDG.E.U8 in {kname}: {ldg_u8}")

    def test_faial_formal_drf_sync_bc_ua(self) -> None:
        cases = [
            ("vf_ik_gemv0.cu", render_ik_trellis_cu(variant=0, mode="gemv"), ["-b", "256", "-p", "n_dim=128", "-p", "k_dim=512"]),
            ("vf_ik_imma4.cu", render_ik_trellis_cu(variant=4, mode="imma"), ["-b", "256", "-p", "m_dim=16", "-p", "n_dim=128", "-p", "k_dim=512"]),
            ("vf_ik_imma6.cu", render_ik_trellis_cu(variant=6, mode="imma"), ["-b", "256", "-p", "m_dim=16", "-p", "n_dim=128", "-p", "k_dim=512"]),
        ]
        for fname, content, extra in cases:
            cu = self._work / fname
            cu.write_text(content, encoding="utf-8")
            res = _run_cmd([sys.executable, str(GPU_DIAG), "faial", str(cu), "--mode", "all", *extra, "--strict-cost"], check=False)
            self.assertEqual(res.returncode, 0, f"faial failed on {fname}:\n{res.stdout}\n{res.stderr}")
            self.assertIn("DRF: PASS", res.stdout, fname)
            self.assertIn("SYNC: PASS", res.stdout, fname)
            self.assertIn("COST[bc]: PASS", res.stdout, fname)
            self.assertIn("COST[ua]: PASS", res.stdout, fname)

    def test_four_compute_sanitizer_tools(self) -> None:
        res = _run_cmd([sys.executable, str(GPU_DIAG), "sanitize", "--", str(self._bin), "sanitize"], check=False, timeout=240)
        self.assertEqual(res.returncode, 0, f"4x compute-sanitizer failed:\n{res.stdout}\n{res.stderr}")


if __name__ == "__main__":
    unittest.main()
