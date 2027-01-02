
#include "cg_codec_abi.h"
#include "cg_pipeline_api.h"
#include "cg_runtime_loader.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static uint64_t sm64(uint64_t& x) {
    x += 0x9e3779b97f4a7c15ULL;
    uint64_t z = x;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static float f16_to_f32(uint16_t h) {
    uint32_t s = static_cast<uint32_t>(h >> 15) << 31;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    uint32_t bits = 0u;
    if (e == 0u) {
        if (m == 0u) bits = s;
        else {
            e = 127u - 14u;
            while ((m & 0x400u) == 0u) { m <<= 1; --e; }
            bits = s | (e << 23) | ((m & 0x3FFu) << 13);
        }
    } else if (e == 31u) {
        bits = s | 0x7F800000u | (m << 13);
    } else {
        bits = s | ((e + 112u) << 23) | (m << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, 4);
    return f;
}

static uint16_t f32_to_f16(float f) {
    uint32_t b = 0u;
    std::memcpy(&b, &f, 4);
    uint16_t s = static_cast<uint16_t>((b >> 16) & 0x8000u);
    int e = static_cast<int>((b >> 23) & 0xFFu) - 127 + 15;
    uint32_t m = b & 0x7FFFFFu;
    if (e <= 0) return s;
    if (e >= 31) return static_cast<uint16_t>(s | 0x7C00u);
    return static_cast<uint16_t>(s | (static_cast<uint32_t>(e) << 10) | (m >> 13));
}

static float ue8m7_to_f32(uint16_t v) {
    uint32_t bits = static_cast<uint32_t>(v) << 16;
    float f = 0.0f;
    std::memcpy(&f, &bits, 4);
    return f;
}

static uint32_t h_k0(uint32_t ph) {
    uint32_t i = ph & 3u;
    return i == 0u ? 0xA4B0A0D3u : (i == 1u ? 0x56A38BFBu : (i == 2u ? 0x67BC822Du : 0xED744423u));
}

static uint32_t h_k1(uint32_t ph) {
    uint32_t i = ph & 3u;
    return i == 0u ? 0xCA260199u : (i == 1u ? 0xE0A3BAE7u : (i == 2u ? 0x30541CA5u : 0x6764AA37u));
}

static uint32_t h_q3(uint32_t st, uint32_t k0, uint32_t k1) {
    uint32_t a = st * k0;
    uint32_t b = st * k1;
    return (a - 15u * ((a >> 4u) & 0x0F0F0F0Fu)) + (b & 0x0F0F0F0Fu);
}

static uint32_t h_fitq2_u8x4(int fb, int dl, const uint32_t* tile, int r, int tg) {
    int idx = r * 16 + tg * 4;
    int step = idx / 4;
    constexpr uint32_t wc = 16u, ksc = 8u, l = 32u;
    uint32_t b_tot = wc * 32u;
    uint32_t first = static_cast<uint32_t>(step + 1) * ksc + (b_tot - l);
    if (first >= b_tot) first -= b_tot;
    uint32_t wi = first >> 5u, off = first & 31u;
    uint64_t comb = (static_cast<uint64_t>(tile[wi]) << 32u) | static_cast<uint64_t>(tile[(wi + 1u == wc) ? 0u : (wi + 1u)]);
    uint32_t state = static_cast<uint32_t>((comb >> (64u - off - l)) & 0xFFFFFFFFULL);
    uint32_t ph = static_cast<uint32_t>(step) & 3u;
    uint32_t cw = h_q3(state, h_k0(ph), h_k1(ph));
    if (fb > 0) {
        const uint32_t* fw = tile + wc;
        uint32_t pw = 8u / static_cast<uint32_t>(fb);
        uint32_t msk = ((1u << fb) - 1u) * 0x01010101u;
        uint32_t fl = (fw[static_cast<uint32_t>(step) / pw] >> (static_cast<uint32_t>(fb) * (static_cast<uint32_t>(step) % pw))) & msk;
        return cw + static_cast<uint32_t>(dl) * fl;
    }
    return cw;
}

static double cosine_sim(const std::vector<double>& a, const std::vector<double>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    if (na <= 0.0 || nb <= 0.0) return 0.0;
    return dot / std::sqrt(na * nb);
}

static int check_err(const CgRuntimeCtx* ctx, int32_t got, int32_t exp, const char* label) {
    if (got != exp) {
        std::fprintf(stderr, "ERR_CODE_FAIL %s: got=%d expected=%d msg='%s'\n", label, got, exp, cg_last_error_str(ctx));
        return 1;
    }
    const char* msg = cg_last_error_str(ctx);
    if (exp < 0 && (msg == nullptr || msg[0] == '\0')) {
        std::fprintf(stderr, "ERR_MSG_EMPTY %s: rc=%d\n", label, got);
        return 1;
    }
    if (exp == 0 && (msg == nullptr || msg[0] != '\0')) {
        std::fprintf(stderr, "ERR_MSG_STALE %s: got='%s'\n", label, msg);
        return 1;
    }
    return 0;
}

static CgActDesc make_act(uint32_t dtype, uint32_t basis, int32_t m, int32_t d, uint64_t data, uint64_t sc, uint64_t rsum) {
    CgActDesc a;
    std::memset(&a, 0, sizeof(a));
    a.struct_size = static_cast<uint32_t>(sizeof(CgActDesc));
    a.abi_version = CG_CODEC_ABI_VERSION;
    a.dtype_id = dtype;
    a.basis_id = basis;
    a.m_tokens = m;
    a.dim = d;
    a.data_ptr = data;
    a.scales_ptr = sc;
    a.row_sum_ptr = rsum;
    return a;
}

static CgWeightDesc make_weight(uint32_t cid, uint32_t basis, uint32_t layout, int32_t n, int32_t k, uint64_t data, uint64_t sc) {
    CgWeightDesc w;
    std::memset(&w, 0, sizeof(w));
    w.struct_size = static_cast<uint32_t>(sizeof(CgWeightDesc));
    w.abi_version = CG_CODEC_ABI_VERSION;
    w.codec_id = cid;
    w.basis_id = basis;
    w.layout_id = layout;
    w.n_rows = n;
    w.k_cols = k;
    w.data_ptr = data;
    w.scales_ptr = sc;
    return w;
}

static int run_codec_case(
    CgRuntimeCtx* ctx, void* stream, const char* name,
    uint32_t cid, uint32_t basis, uint32_t layout, int is_fq, int fb, int dl, float c_bias, float unit_f,
    int M, int N, int K
) {
    uint64_t rng = 0x123456789ABCDEF0ULL ^ (static_cast<uint64_t>(cid) << 8) ^ static_cast<uint64_t>(M);
    std::vector<int8_t> hX(static_cast<size_t>(M) * K);
    std::vector<float> hSa(static_cast<size_t>(M));
    std::vector<int32_t> hXs(static_cast<size_t>(M), 0);
    for (int m = 0; m < M; ++m) {
        hSa[m] = 0.05f + 0.01f * static_cast<float>(m & 3);
        int32_t s = 0;
        for (int k = 0; k < K; ++k) {
            int8_t v = static_cast<int8_t>(static_cast<int>(sm64(rng) % 21u) - 10);
            hX[static_cast<size_t>(m) * K + k] = v;
            s += v;
        }
        hXs[m] = s;
    }

    std::vector<uint8_t> hW;
    std::vector<uint16_t> hWsF16;
    std::vector<uint16_t> hRowScF16;
    std::vector<float> hWsF32;
    std::vector<double> hWref(static_cast<size_t>(N) * K, 0.0);
    std::vector<double> hRowSc(static_cast<size_t>(N), 1.0);
    uint64_t w_bytes = 0, ws_bytes = 0, rsc_bytes = 0;

    if (!is_fq) {
        int k_b32 = K / 32;
        int n_g = K / 128;
        hW.assign(static_cast<size_t>(N) * k_b32 * 16u, 0u);
        hWsF16.assign(static_cast<size_t>(N) * n_g, 0u);
        hRowScF16.assign(static_cast<size_t>(N), f32_to_f16(1.0f));
        for (int n = 0; n < N; ++n) {
            for (int g = 0; g < n_g; ++g) {
                uint16_t sb = f32_to_f16(0.05f + 0.01f * static_cast<float>((n + g) & 7));
                hWsF16[static_cast<size_t>(n) * n_g + g] = sb;
            }
            for (int b = 0; b < k_b32; ++b) {
                float sc = f16_to_f32(hWsF16[static_cast<size_t>(n) * n_g + (b / 4)]);
                uint8_t* dst = hW.data() + (static_cast<size_t>(n) * k_b32 + b) * 16u;
                for (int i = 0; i < 16; ++i) {
                    uint8_t lo = static_cast<uint8_t>(sm64(rng) & 15u);
                    uint8_t hi = static_cast<uint8_t>(sm64(rng) & 15u);
                    dst[i] = static_cast<uint8_t>(lo | (hi << 4));
                    hWref[static_cast<size_t>(n) * K + b * 32 + i] = static_cast<double>(static_cast<int>(lo) - 8) * sc;
                    hWref[static_cast<size_t>(n) * K + b * 32 + 16 + i] = static_cast<double>(static_cast<int>(hi) - 8) * sc;
                }
            }
        }
        w_bytes = hW.size();
        ws_bytes = hWsF16.size() * 2u;
        rsc_bytes = hRowScF16.size() * 2u;
    } else {
        int wf = (fb > 0) ? 16 : 0;
        int tw = 16 + wf;
        int n_tn = N / 16, n_tk = K / 16;
        std::vector<uint32_t> wt(static_cast<size_t>(n_tn) * n_tk * tw);
        for (auto& u : wt) u = static_cast<uint32_t>(sm64(rng));
        hWsF32.resize(static_cast<size_t>(N));
        for (int n = 0; n < N; ++n) {
            hWsF32[n] = 0.05f + 0.01f * static_cast<float>(n & 7);
            hRowSc[n] = hWsF32[n];
        }
        for (int tn = 0; tn < n_tn; ++tn) {
            for (int tk = 0; tk < n_tk; ++tk) {
                const uint32_t* tile = wt.data() + (static_cast<size_t>(tn) * n_tk + tk) * tw;
                for (int r = 0; r < 16; ++r) {
                    int n = tn * 16 + r;
                    for (int tg = 0; tg < 4; ++tg) {
                        uint32_t p = h_fitq2_u8x4(fb, dl, tile, r, tg);
                        for (int j = 0; j < 4; ++j) {
                            int k = tk * 16 + tg * 4 + j;
                            double wq = static_cast<double>((p >> (j * 8)) & 0xFFu) - static_cast<double>(c_bias);
                            hWref[static_cast<size_t>(n) * K + k] = wq * static_cast<double>(unit_f) * hRowSc[n];
                        }
                    }
                }
            }
        }
        hW.resize(wt.size() * 4u);
        std::memcpy(hW.data(), wt.data(), hW.size());
        w_bytes = hW.size();
        ws_bytes = hWsF32.size() * 4u;
    }

    size_t y_q_bytes = static_cast<size_t>(M) * N;
    size_t y_sc_bytes = static_cast<size_t>(M) * (N / 128) * 2u;
    uint64_t dX = 0, dSa = 0, dXs = 0, dW = 0, dWs = 0, dRsc = 0, dYe = 0, dYse = 0, dYg = 0, dYsg = 0;
    if (cg_runtime_alloc(ctx, hX.size(), &dX) != 0 ||
        cg_runtime_alloc(ctx, hSa.size() * 4u, &dSa) != 0 ||
        cg_runtime_alloc(ctx, hXs.size() * 4u, &dXs) != 0 ||
        cg_runtime_alloc(ctx, w_bytes, &dW) != 0 ||
        cg_runtime_alloc(ctx, ws_bytes, &dWs) != 0 ||
        (rsc_bytes > 0u && cg_runtime_alloc(ctx, rsc_bytes, &dRsc) != 0) ||
        cg_runtime_alloc(ctx, y_q_bytes, &dYe) != 0 ||
        cg_runtime_alloc(ctx, y_sc_bytes, &dYse) != 0 ||
        cg_runtime_alloc(ctx, y_q_bytes, &dYg) != 0 ||
        cg_runtime_alloc(ctx, y_sc_bytes, &dYsg) != 0) {
        std::fprintf(stderr, "CUDA alloc failed for %s M=%d\n", name, M);
        return 1;
    }
    cg_runtime_memcpy_h2d(ctx, dX, hX.data(), hX.size());
    cg_runtime_memcpy_h2d(ctx, dSa, hSa.data(), hSa.size() * 4u);
    cg_runtime_memcpy_h2d(ctx, dXs, hXs.data(), hXs.size() * 4u);
    cg_runtime_memcpy_h2d(ctx, dW, hW.data(), w_bytes);
    if (!is_fq) {
        cg_runtime_memcpy_h2d(ctx, dWs, hWsF16.data(), ws_bytes);
        cg_runtime_memcpy_h2d(ctx, dRsc, hRowScF16.data(), rsc_bytes);
    } else {
        cg_runtime_memcpy_h2d(ctx, dWs, hWsF32.data(), ws_bytes);
    }
    cg_runtime_memset_zero(ctx, dYe, y_q_bytes);
    cg_runtime_memset_zero(ctx, dYse, y_sc_bytes);
    cg_runtime_memset_zero(ctx, dYg, y_q_bytes);
    cg_runtime_memset_zero(ctx, dYsg, y_sc_bytes);

    CgActDesc x = make_act(CG_DTYPE_I8_ROW_F32, basis, M, K, dX, dSa, dXs);
    CgWeightDesc w = make_weight(
        cid, basis, layout, N, K, dW,
        (!is_fq && M > 1) ? dRsc : dWs
    );
    if (!is_fq && M > 1) w.aux_ptr = dWs;
    CgActDesc ye = make_act(CG_DTYPE_I8_UE8M7, CG_BASIS_NONE, M, N, dYe, dYse, 0u);
    CgActDesc yg = make_act(CG_DTYPE_I8_UE8M7, CG_BASIS_NONE, M, N, dYg, dYsg, 0u);
    CgLinearOpts opts;
    std::memset(&opts, 0, sizeof(opts));
    opts.struct_size = static_cast<uint32_t>(sizeof(CgLinearOpts));
    opts.abi_version = CG_CODEC_ABI_VERSION;
    opts.mix_scale = 1.0f;

    int rc = 0;
    rc |= check_err(ctx, cg_linear_exec(ctx, &x, &w, nullptr, &ye, 0u, 0u, &opts, stream), CG_ERR_OK, name);
    int32_t sync_rc = cg_runtime_stream_sync(ctx, stream);
    if (sync_rc != 0) {
        std::fprintf(stderr, "eager stream sync failed %s M=%d rc=%d\n", name, M, sync_rc);
        return 1;
    }

    CgGraphExec* gexec = nullptr;
    if (cg_runtime_graph_begin_capture(ctx, stream) != 0) {
        std::fprintf(stderr, "graph begin capture failed for %s M=%d\n", name, M);
        return 1;
    }
    int32_t grc = cg_linear_exec(ctx, &x, &w, nullptr, &yg, 0u, 0u, &opts, stream);
    if (grc != 0) {
        std::fprintf(stderr, "graph cg_linear_exec failed %s M=%d rc=%d msg='%s'\n", name, M, grc, cg_last_error_str(ctx));
        return 1;
    }
    if (cg_runtime_graph_end_capture(ctx, stream, &gexec) != 0 || gexec == nullptr) {
        std::fprintf(stderr, "graph end capture failed for %s M=%d\n", name, M);
        return 1;
    }
    if (cg_runtime_graph_launch(ctx, gexec, stream) != 0) {
        std::fprintf(stderr, "graph launch failed for %s M=%d\n", name, M);
        return 1;
    }
    cg_runtime_stream_sync(ctx, stream);
    cg_runtime_graph_destroy(ctx, gexec);

    std::vector<int8_t> hYe(y_q_bytes), hYg(y_q_bytes);
    std::vector<uint16_t> hYse(y_sc_bytes / 2u), hYsg(y_sc_bytes / 2u);
    cg_runtime_memcpy_d2h(ctx, hYe.data(), dYe, y_q_bytes);
    cg_runtime_memcpy_d2h(ctx, hYse.data(), dYse, y_sc_bytes);
    cg_runtime_memcpy_d2h(ctx, hYg.data(), dYg, y_q_bytes);
    cg_runtime_memcpy_d2h(ctx, hYsg.data(), dYsg, y_sc_bytes);

    if (std::memcmp(hYe.data(), hYg.data(), y_q_bytes) != 0 ||
        std::memcmp(hYse.data(), hYsg.data(), y_sc_bytes) != 0) {
        std::fprintf(stderr, "GRAPH_DIFF_FAIL %s M=%d: eager != graph bytes\n", name, M);
        rc = 1;
    }

    int n_g_out = N / 128;
    std::vector<double> got_f(static_cast<size_t>(M) * N), ref_f(static_cast<size_t>(M) * N);
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            double sc = static_cast<double>(ue8m7_to_f32(hYse[static_cast<size_t>(m) * n_g_out + (n / 128)]));
            got_f[static_cast<size_t>(m) * N + n] = static_cast<double>(hYe[static_cast<size_t>(m) * N + n]) * sc;
            double acc = 0.0;
            for (int k = 0; k < K; ++k) {
                acc += static_cast<double>(hX[static_cast<size_t>(m) * K + k]) * hWref[static_cast<size_t>(n) * K + k];
            }
            ref_f[static_cast<size_t>(m) * N + n] = acc * static_cast<double>(hSa[m]);
        }
    }
    double cos_v = cosine_sim(got_f, ref_f);
    std::printf("CASE %s M=%d cos=%.6f graph=BIT_EXACT\n", name, M, cos_v);
    if (!std::isfinite(cos_v) || cos_v < 0.999) {
        std::fprintf(stderr, "COS_FAIL %s M=%d cos=%.6f (< 0.999)\n", name, M, cos_v);
        rc = 1;
    }

    cg_runtime_free(ctx, dX);
    cg_runtime_free(ctx, dSa);
    cg_runtime_free(ctx, dXs);
    cg_runtime_free(ctx, dW);
    cg_runtime_free(ctx, dWs);
    if (dRsc) cg_runtime_free(ctx, dRsc);
    cg_runtime_free(ctx, dYe);
    cg_runtime_free(ctx, dYse);
    cg_runtime_free(ctx, dYg);
    cg_runtime_free(ctx, dYsg);
    return rc;
}

int main(int argc, char** argv) {
    if (argc < 2) return 2;
    CgRuntimeCtx* ctx = nullptr;
    if (cg_runtime_open(0, argv[1], nullptr, &ctx) != 0 || ctx == nullptr) {
        std::fprintf(stderr, "open failed: %s\n", cg_last_error_str(nullptr));
        return 3;
    }
    void* stream = nullptr;
    if (cg_runtime_stream_create(ctx, &stream) != 0) {
        cg_runtime_close(ctx);
        return 4;
    }

    int rc = 0;
    CgActDesc x_ok = make_act(CG_DTYPE_I8_ROW_F32, CG_BASIS_NONE, 1, 256, 0x1000u, 0x2000u, 0x3000u);
    CgWeightDesc w_ok = make_weight(20u, CG_BASIS_NONE, CG_LAYOUT_FLAT_K16B, 128, 256, 0x4000u, 0x5000u);
    CgActDesc y_ok = make_act(CG_DTYPE_I8_UE8M7, CG_BASIS_NONE, 1, 128, 0x6000u, 0x7000u, 0u);
    CgLinearOpts opts_ok;
    std::memset(&opts_ok, 0, sizeof(opts_ok));
    opts_ok.struct_size = static_cast<uint32_t>(sizeof(CgLinearOpts));
    opts_ok.abi_version = CG_CODEC_ABI_VERSION;
    opts_ok.mix_scale = 1.0f;

    /* Mode dispatch: "abi", "basis", "dtype", "live", or "all" */
    const char* mode = (argc >= 3) ? argv[2] : "all";
    auto want = [&](const char* m) -> bool {
        return std::strcmp(mode, "all") == 0 || std::strcmp(mode, m) == 0;
    };

    if (want("abi")) {
        rc |= check_err(ctx, cg_linear_exec(nullptr, &x_ok, &w_ok, nullptr, &y_ok, 0u, 0u, &opts_ok, stream), CG_ERR_INVALID_ARG, "null_ctx");
        rc |= check_err(ctx, cg_linear_exec(ctx, nullptr, &w_ok, nullptr, &y_ok, 0u, 0u, &opts_ok, stream), CG_ERR_INVALID_ARG, "null_x");
        CgActDesc bad_sz_x = x_ok; bad_sz_x.struct_size -= 4u;
        rc |= check_err(ctx, cg_linear_exec(ctx, &bad_sz_x, &w_ok, nullptr, &y_ok, 0u, 0u, &opts_ok, stream), CG_ERR_ABI_MISMATCH, "bad_x_size");
        CgWeightDesc bad_ver_w = w_ok; bad_ver_w.abi_version = 99u;
        rc |= check_err(ctx, cg_linear_exec(ctx, &x_ok, &bad_ver_w, nullptr, &y_ok, 0u, 0u, &opts_ok, stream), CG_ERR_ABI_MISMATCH, "bad_w_ver");
        CgLinearOpts bad_opts = opts_ok; bad_opts.struct_size = 8u;
        rc |= check_err(ctx, cg_linear_exec(ctx, &x_ok, &w_ok, nullptr, &y_ok, 0u, 0u, &bad_opts, stream), CG_ERR_ABI_MISMATCH, "bad_opts_size");
        CgWeightDesc inv_cid = w_ok; inv_cid.codec_id = 0u;
        rc |= check_err(ctx, cg_linear_exec(ctx, &x_ok, &inv_cid, nullptr, &y_ok, 0u, 0u, &opts_ok, stream), CG_ERR_INVALID_CODEC, "zero_codec");
        CgWeightDesc unsup_cid = w_ok; unsup_cid.codec_id = 6u; /* fp8_e4m3_b128 not emitted in test bundle */
        rc |= check_err(ctx, cg_linear_exec(ctx, &x_ok, &unsup_cid, nullptr, &y_ok, 0u, 0u, &opts_ok, stream), CG_ERR_UNSUPPORTED_SM, "unemitted_codec");
        CgActDesc bad_dim = x_ok; bad_dim.dim = 128;
        rc |= check_err(ctx, cg_linear_exec(ctx, &bad_dim, &w_ok, nullptr, &y_ok, 0u, 0u, &opts_ok, stream), CG_ERR_INVALID_ARG, "dim_mismatch");
        CgActDesc no_sc = x_ok; no_sc.scales_ptr = 0u;
        rc |= check_err(ctx, cg_linear_exec(ctx, &no_sc, &w_ok, nullptr, &y_ok, 0u, 0u, &opts_ok, stream), CG_ERR_INVALID_ARG, "missing_x_scale");
    }

    if (want("basis")) {
        CgWeightDesc fq2_bad_basis = make_weight(36u, CG_BASIS_NONE, CG_LAYOUT_TILE_16X16, 128, 256, 0x4000u, 0x5000u);
        rc |= check_err(ctx, cg_linear_exec(ctx, &x_ok, &fq2_bad_basis, nullptr, &y_ok, 0u, 0u, &opts_ok, stream), CG_ERR_BASIS_MISMATCH, "fq2_w_basis_none");
        CgWeightDesc fq2_ok_w = make_weight(36u, CG_BASIS_FWHT_128, CG_LAYOUT_TILE_16X16, 128, 256, 0x4000u, 0x5000u);
        rc |= check_err(ctx, cg_linear_exec(ctx, &x_ok, &fq2_ok_w, nullptr, &y_ok, 0u, 0u, &opts_ok, stream), CG_ERR_BASIS_MISMATCH, "fq2_x_basis_none");
        CgWeightDesc int4_bad_basis = make_weight(20u, CG_BASIS_FWHT_128, CG_LAYOUT_FLAT_K16B, 128, 256, 0x4000u, 0x5000u);
        rc |= check_err(ctx, cg_linear_exec(ctx, &x_ok, &int4_bad_basis, nullptr, &y_ok, 0u, 0u, &opts_ok, stream), CG_ERR_BASIS_MISMATCH, "int4_w_basis_fwht");
    }

    if (want("dtype")) {
        CgActDesc bad_dx = x_ok; bad_dx.dtype_id = CG_DTYPE_FP32;
        rc |= check_err(ctx, cg_linear_exec(ctx, &bad_dx, &w_ok, nullptr, &y_ok, 0u, 0u, &opts_ok, stream), CG_ERR_DTYPE_MISMATCH, "bad_x_dtype");
        CgActDesc bad_dy = y_ok; bad_dy.dtype_id = CG_DTYPE_FP32;
        rc |= check_err(ctx, cg_linear_exec(ctx, &x_ok, &w_ok, nullptr, &bad_dy, 0u, 0u, &opts_ok, stream), CG_ERR_DTYPE_MISMATCH, "bad_y_dtype");
        CgActDesc bad_res = y_ok; bad_res.dtype_id = CG_DTYPE_FP32;
        rc |= check_err(ctx, cg_linear_exec(ctx, &x_ok, &w_ok, &bad_res, &y_ok, 0u, 0u, &opts_ok, stream), CG_ERR_DTYPE_MISMATCH, "bad_res_dtype");
    }

    if (want("live")) {
        /* Live GPU execution + FP64 parity + CUDA Graph capture/replay */
        rc |= run_codec_case(ctx, stream, "int4_g128", 20u, CG_BASIS_NONE, CG_LAYOUT_FLAT_K16B, 0, 0, 0, 0.0f, 1.0f, 1, 128, 256);
        rc |= run_codec_case(ctx, stream, "int4_g128", 20u, CG_BASIS_NONE, CG_LAYOUT_FLAT_K16B, 0, 0, 0, 0.0f, 1.0f, 16, 128, 256);
        rc |= run_codec_case(ctx, stream, "fq2", 36u, CG_BASIS_FWHT_128, CG_LAYOUT_TILE_16X16, 1, 0, 0, 22.5f, 0.12524486f, 1, 128, 256);
        rc |= run_codec_case(ctx, stream, "fq2", 36u, CG_BASIS_FWHT_128, CG_LAYOUT_TILE_16X16, 1, 0, 0, 22.5f, 0.12524486f, 16, 128, 256);
        rc |= run_codec_case(ctx, stream, "fq4", 40u, CG_BASIS_FWHT_128, CG_LAYOUT_TILE_16X16, 1, 2, 4, 28.5f, 0.12019884f, 1, 128, 256);
        rc |= run_codec_case(ctx, stream, "fq4", 40u, CG_BASIS_FWHT_128, CG_LAYOUT_TILE_16X16, 1, 2, 4, 28.5f, 0.12019884f, 16, 128, 256);
    }

    cg_runtime_stream_destroy(ctx, stream);
    cg_runtime_close(ctx);
    if (rc == 0) std::printf("LINEAR_EXEC_%s: PASS\n", mode);
    return rc;
}
