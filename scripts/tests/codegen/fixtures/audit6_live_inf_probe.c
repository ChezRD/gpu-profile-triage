
#include "cg_codec_abi.h"
#include "cg_pipeline_api.h"
#include "cg_runtime_loader.h"

#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t splitmix64(uint64_t* s) {
    uint64_t z = (*s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static uint16_t f32_to_f16(float f) {
    uint32_t x = 0u;
    memcpy(&x, &f, 4u);
    uint32_t sign = (x >> 16u) & 0x8000u;
    int32_t exp = (int32_t)((x >> 23u) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7BFFu);
    return (uint16_t)(sign | ((uint32_t)exp << 10u) | (mant >> 13u));
}

static float f16_to_f32(uint16_t h) {
    uint32_t s = (uint32_t)(h & 0x8000u) << 16u;
    uint32_t e = (uint32_t)(h >> 10u) & 0x1Fu;
    uint32_t m = (uint32_t)(h & 0x03FFu);
    uint32_t f = 0u;
    if (e == 0u) {
        if (m == 0u) f = s;
        else {
            float v = (float)m * (1.0f / 16777216.0f);
            return (s != 0u) ? -v : v;
        }
    } else if (e == 31u) {
        f = s | 0x7F800000u | (m << 13u);
    } else {
        f = s | ((e + 112u) << 23u) | (m << 13u);
    }
    float out = 0.0f;
    memcpy(&out, &f, 4u);
    return out;
}

static float ue8m7_to_f32(uint16_t u) {
    uint32_t bits = ((uint32_t)(u & 0x7FFFu)) << 16u;
    float out = 0.0f;
    memcpy(&out, &bits, 4u);
    return out;
}

static void read_bin(const char* path, void* buf, size_t n) {
    FILE* f = fopen(path, "rb");
    assert(f != NULL);
    assert(fread(buf, 1u, n, f) == n);
    fclose(f);
}

static double cosine_f64(const float* a, const float* b, int n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (int i = 0; i < n; ++i) {
        dot += (double)a[i] * (double)b[i];
        na += (double)a[i] * (double)a[i];
        nb += (double)b[i] * (double)b[i];
    }
    return (na > 0.0 && nb > 0.0) ? (dot / sqrt(na * nb)) : 0.0;
}

int main(int argc, char** argv) {
    assert(argc >= 3);
    const char* bundle_dir = argv[1];
    const char* dump_dir = argv[2];

    CgRuntimeCtx* ctx = NULL;
    assert(cg_runtime_open(0, bundle_dir, NULL, &ctx) == 0);
    void* stream = NULL;
    assert(cg_runtime_stream_create(ctx, &stream) == 0);

    /* 1. BUG-6.9: autotune cache rejects truncated JSON and accepts whitespace before ':' */
    {
        char bad_json[512], good_json[512];
        snprintf(bad_json, sizeof(bad_json), "%s/bad_cache.json", dump_dir);
        snprintf(good_json, sizeof(good_json), "%s/good_cache.json", dump_dir);
        FILE* f1 = fopen(bad_json, "w"); assert(f1);
        fputs("{\"kind\":\"cg_autotune_cache_v1\",\"entries\":{\"k\":{\"rung\":\"r2b_ada\"", f1);
        fclose(f1);
        assert(cg_runtime_load_autotune_cache(ctx, bad_json) < 0);

        const char* rsha = cg_runtime_role_table_sha256(ctx, "proj");
        const char* rsym = NULL;
        assert(rsha != NULL && cg_runtime_select_variant(ctx, "proj", 4, 128, 512, &rsym) == 0 && rsym != NULL);
        FILE* f2 = fopen(good_json, "w"); assert(f2);
        fprintf(
            f2,
            "{\"kind\" : \"cg_autotune_cache_v1\", \"entries\" : {\"e0\" : "
            "{\"rung\" : \"r2b_ada\", \"role\" : \"proj\", \"table_sha256\" : \"%s\", "
            "\"shape_key\" : \"m4_n128_k512\", \"winner_symbol\" : \"%s\"}}}",
            rsha, rsym
        );
        fclose(f2);
        assert(cg_runtime_load_autotune_cache(ctx, good_json) == 1);
    }

    /* 2. BUG-6.4: End-to-end SVD int4_g128 produced by probe_req -> cg_linear_exec (GPU) + cg_linear_exec_host (CPU) */
    {
        const int32_t M = 4, N = 128, K = 512, R = 16;
        float* h_wref = (float*)malloc((size_t)N * (size_t)K * 4u);
        uint8_t* h_i4 = (uint8_t*)malloc((size_t)N * (size_t)(K / 2));
        uint16_t* h_sc = (uint16_t*)malloc((size_t)N * (size_t)(K / 128) * 2u);
        int8_t* h_u = (int8_t*)malloc((size_t)N * (size_t)R);
        float* h_usc = (float*)malloc((size_t)N * 4u);
        int8_t* h_v = (int8_t*)malloc((size_t)R * (size_t)K);
        float* h_vsc = (float*)malloc((size_t)R * 4u);
        char pbuf[512];
        snprintf(pbuf, sizeof(pbuf), "%s/w_ref.bin", dump_dir); read_bin(pbuf, h_wref, (size_t)N * (size_t)K * 4u);
        snprintf(pbuf, sizeof(pbuf), "%s/w_i4.bin", dump_dir);  read_bin(pbuf, h_i4, (size_t)N * (size_t)(K / 2));
        snprintf(pbuf, sizeof(pbuf), "%s/w_sc.bin", dump_dir);  read_bin(pbuf, h_sc, (size_t)N * (size_t)(K / 128) * 2u);
        snprintf(pbuf, sizeof(pbuf), "%s/svd_u.bin", dump_dir); read_bin(pbuf, h_u, (size_t)N * (size_t)R);
        snprintf(pbuf, sizeof(pbuf), "%s/svd_usc.bin", dump_dir); read_bin(pbuf, h_usc, (size_t)N * 4u);
        snprintf(pbuf, sizeof(pbuf), "%s/svd_v.bin", dump_dir); read_bin(pbuf, h_v, (size_t)R * (size_t)K);
        snprintf(pbuf, sizeof(pbuf), "%s/svd_vsc.bin", dump_dir); read_bin(pbuf, h_vsc, (size_t)R * 4u);

        int8_t* h_x = (int8_t*)malloc((size_t)M * (size_t)K);
        float* h_xsc = (float*)malloc((size_t)M * 4u);
        int32_t* h_xsum = (int32_t*)malloc((size_t)M * 4u);
        uint64_t rng = 0xCAFEBABE1234ULL;
        for (int m = 0; m < M; ++m) {
            h_xsc[m] = 0.02f + 0.005f * (float)m;
            int32_t rs = 0;
            for (int c = 0; c < K; ++c) {
                int8_t v = (int8_t)((int)(splitmix64(&rng) % 201u) - 100);
                h_x[m * K + c] = v;
                rs += (int32_t)v;
            }
            h_xsum[m] = rs;
        }
        float* h_ref = (float*)calloc((size_t)M * (size_t)N, sizeof(float));
        for (int m = 0; m < M; ++m) {
            for (int n = 0; n < N; ++n) {
                double acc = 0.0;
                for (int c = 0; c < K; ++c) acc += ((double)h_x[m * K + c] * (double)h_xsc[m]) * (double)h_wref[n * K + c];
                h_ref[m * N + n] = (float)acc;
            }
        }

        uint64_t d_x = 0u, d_xsc = 0u, d_xsum = 0u, d_w = 0u, d_wsc = 0u, d_u = 0u, d_usc = 0u, d_v = 0u, d_vsc = 0u;
        uint64_t d_yq = 0u, d_ysc = 0u, d_scr = 0u;
        assert(cg_runtime_alloc(ctx, (uint64_t)M * (uint64_t)K, &d_x) == 0);
        assert(cg_runtime_alloc(ctx, (uint64_t)M * 4u, &d_xsc) == 0);
        assert(cg_runtime_alloc(ctx, (uint64_t)M * 4u, &d_xsum) == 0);
        assert(cg_runtime_alloc(ctx, (uint64_t)N * (uint64_t)(K / 2), &d_w) == 0);
        assert(cg_runtime_alloc(ctx, (uint64_t)N * (uint64_t)(K / 128) * 2u, &d_wsc) == 0);
        assert(cg_runtime_alloc(ctx, (uint64_t)N * (uint64_t)R, &d_u) == 0);
        assert(cg_runtime_alloc(ctx, (uint64_t)N * 4u, &d_usc) == 0);
        assert(cg_runtime_alloc(ctx, (uint64_t)R * (uint64_t)K, &d_v) == 0);
        assert(cg_runtime_alloc(ctx, (uint64_t)R * 4u, &d_vsc) == 0);
        assert(cg_runtime_alloc(ctx, (uint64_t)M * (uint64_t)N, &d_yq) == 0);
        assert(cg_runtime_alloc(ctx, (uint64_t)M * (uint64_t)(N / 128) * 2u, &d_ysc) == 0);
        assert(cg_runtime_alloc(ctx, 1u << 20, &d_scr) == 0);

        assert(cg_runtime_memcpy_h2d(ctx, d_x, h_x, (uint64_t)M * (uint64_t)K) == 0);
        assert(cg_runtime_memcpy_h2d(ctx, d_xsc, h_xsc, (uint64_t)M * 4u) == 0);
        assert(cg_runtime_memcpy_h2d(ctx, d_xsum, h_xsum, (uint64_t)M * 4u) == 0);
        assert(cg_runtime_memcpy_h2d(ctx, d_w, h_i4, (uint64_t)N * (uint64_t)(K / 2)) == 0);
        assert(cg_runtime_memcpy_h2d(ctx, d_wsc, h_sc, (uint64_t)N * (uint64_t)(K / 128) * 2u) == 0);
        assert(cg_runtime_memcpy_h2d(ctx, d_u, h_u, (uint64_t)N * (uint64_t)R) == 0);
        assert(cg_runtime_memcpy_h2d(ctx, d_usc, h_usc, (uint64_t)N * 4u) == 0);
        assert(cg_runtime_memcpy_h2d(ctx, d_v, h_v, (uint64_t)R * (uint64_t)K) == 0);
        assert(cg_runtime_memcpy_h2d(ctx, d_vsc, h_vsc, (uint64_t)R * 4u) == 0);

        uint32_t c_i4 = cg_codec_from_name("int4_g128");
        CgActDesc ax; memset(&ax, 0, sizeof(ax));
        ax.struct_size = (uint32_t)sizeof(ax); ax.abi_version = CG_CODEC_ABI_VERSION;
        ax.dtype_id = CG_DTYPE_I8_ROW_F32; ax.m_tokens = M; ax.dim = K;
        ax.data_ptr = d_x; ax.scales_ptr = d_xsc; ax.row_sum_ptr = d_xsum;

        CgWeightDesc wd; memset(&wd, 0, sizeof(wd));
        wd.struct_size = (uint32_t)sizeof(wd); wd.abi_version = CG_CODEC_ABI_VERSION;
        wd.codec_id = c_i4; wd.scale_fmt = CG_SCALE_FMT_F16;
        wd.n_rows = N; wd.k_cols = K; wd.group_size = 128; wd.svd_rank = R;
        wd.data_ptr = d_w; wd.scales_ptr = d_wsc;
        wd.svd_u_ptr = d_u; wd.svd_u_scales_ptr = d_usc;
        wd.svd_v_ptr = d_v; wd.svd_v_scales_ptr = d_vsc;

        CgActDesc ay; memset(&ay, 0, sizeof(ay));
        ay.struct_size = (uint32_t)sizeof(ay); ay.abi_version = CG_CODEC_ABI_VERSION;
        ay.dtype_id = CG_DTYPE_I8_UE8M7; ay.m_tokens = M; ay.dim = N;
        ay.data_ptr = d_yq; ay.scales_ptr = d_ysc;

        int32_t rc = cg_linear_exec(ctx, &ax, &wd, NULL, &ay, d_scr, 1u << 20, NULL, stream);
        if (rc != CG_ERR_OK) {
            fprintf(stderr, "FAIL SVD cg_linear_exec rc=%d err=%s\n", rc, cg_last_error_str(ctx));
            return 10;
        }
        assert(cg_runtime_stream_sync(ctx, stream) == 0);

        /* BUG-6.9: NaN mix_scale must fail closed in cg_linear_exec before any kernel launch */
        CgLinearOpts nan_opts;
        memset(&nan_opts, 0, sizeof(nan_opts));
        nan_opts.struct_size = (uint32_t)sizeof(nan_opts);
        nan_opts.abi_version = CG_CODEC_ABI_VERSION;
        nan_opts.mix_scale = NAN;
        assert(cg_linear_exec(ctx, &ax, &wd, NULL, &ay, d_scr, 1u << 20, &nan_opts, stream) == CG_ERR_INVALID_ARG);

        int8_t* h_yq = (int8_t*)malloc((size_t)M * (size_t)N);
        uint16_t* h_ysc = (uint16_t*)malloc((size_t)M * (size_t)(N / 128) * 2u);
        assert(cg_runtime_memcpy_d2h(ctx, h_yq, d_yq, (uint64_t)M * (uint64_t)N) == 0);
        assert(cg_runtime_memcpy_d2h(ctx, h_ysc, d_ysc, (uint64_t)M * (size_t)(N / 128) * 2u) == 0);
        float* h_ygpu = (float*)malloc((size_t)M * (size_t)N * 4u);
        for (int m = 0; m < M; ++m) {
            for (int n = 0; n < N; ++n) {
                h_ygpu[m * N + n] = (float)h_yq[m * N + n] * ue8m7_to_f32(h_ysc[m * (N / 128) + (n >> 7)]);
            }
        }
        double cos_gpu = cosine_f64(h_ygpu, h_ref, M * N);
        if (cos_gpu < 0.990) {
            fprintf(stderr, "FAIL SVD GPU cos=%.6f\n", cos_gpu);
            return 11;
        }

        /* CPU host fallback on the exact same requant-produced buffers */
        float* h_ycpu = (float*)calloc((size_t)M * (size_t)N, sizeof(float));
        CgActDesc hx = ax, hy = ay;
        hx.data_ptr = (uint64_t)(uintptr_t)h_x; hx.scales_ptr = (uint64_t)(uintptr_t)h_xsc; hx.row_sum_ptr = (uint64_t)(uintptr_t)h_xsum;
        hy.dtype_id = CG_DTYPE_FP32; hy.data_ptr = (uint64_t)(uintptr_t)h_ycpu; hy.scales_ptr = 0u;
        CgWeightDesc hw = wd;
        hw.data_ptr = (uint64_t)(uintptr_t)h_i4; hw.scales_ptr = (uint64_t)(uintptr_t)h_sc;
        hw.svd_u_ptr = (uint64_t)(uintptr_t)h_u; hw.svd_u_scales_ptr = (uint64_t)(uintptr_t)h_usc;
        hw.svd_v_ptr = (uint64_t)(uintptr_t)h_v; hw.svd_v_scales_ptr = (uint64_t)(uintptr_t)h_vsc;
        assert(cg_linear_exec_host(&hx, &hw, NULL, &hy, NULL) == CG_ERR_OK);
        double cos_cpu_gpu = cosine_f64(h_ycpu, h_ygpu, M * N);
        if (cos_cpu_gpu < 0.995) {
            fprintf(stderr, "FAIL SVD CPU vs GPU cos=%.6f\n", cos_cpu_gpu);
            return 12;
        }
        /* Audit #8 (BUG-8.2): CPU vs GPU parity with svd_rank > 0 AND mix_scale = 0.5f
         * (must compute W_q*X + 0.5f * U(V^T X), NOT 0.5f * (W_q*X + U(V^T X))). */
        CgLinearOpts mix_opts;
        memset(&mix_opts, 0, sizeof(mix_opts));
        mix_opts.struct_size = (uint32_t)sizeof(mix_opts);
        mix_opts.abi_version = CG_CODEC_ABI_VERSION;
        mix_opts.mix_scale = 0.5f;
        assert(cg_linear_exec(ctx, &ax, &wd, NULL, &ay, d_scr, 1u << 20, &mix_opts, stream) == CG_ERR_OK);
        assert(cg_runtime_stream_sync(ctx, stream) == 0);
        assert(cg_runtime_memcpy_d2h(ctx, h_yq, d_yq, (uint64_t)M * (uint64_t)N) == 0);
        assert(cg_runtime_memcpy_d2h(ctx, h_ysc, d_ysc, (uint64_t)M * (size_t)(N / 128) * 2u) == 0);
        for (int m = 0; m < M; ++m) {
            for (int n = 0; n < N; ++n) {
                h_ygpu[m * N + n] = (float)h_yq[m * N + n] * ue8m7_to_f32(h_ysc[m * (N / 128) + (n >> 7)]);
            }
        }
        assert(cg_linear_exec_host(&hx, &hw, NULL, &hy, &mix_opts) == CG_ERR_OK);
        double cos_mix = cosine_f64(h_ycpu, h_ygpu, M * N);
        double n_cpu = 0.0, n_gpu = 0.0;
        for (int i = 0; i < M * N; ++i) {
            n_cpu += (double)h_ycpu[i] * (double)h_ycpu[i];
            n_gpu += (double)h_ygpu[i] * (double)h_ygpu[i];
        }
        double ratio = (n_gpu > 0.0) ? sqrt(n_cpu / n_gpu) : 0.0;
        if (cos_mix < 0.995 || fabs(ratio - 1.0) > 0.05) {
            fprintf(stderr, "FAIL SVD mix=0.5 CPU vs GPU cos=%.6f norm_ratio=%.6f\n", cos_mix, ratio);
            return 13;
        }

        free(h_ycpu); free(h_ygpu); free(h_ysc); free(h_yq); free(h_ref);
        free(h_xsum); free(h_xsc); free(h_x);
        free(h_vsc); free(h_v); free(h_usc); free(h_u); free(h_sc); free(h_i4); free(h_wref);
        cg_runtime_free(ctx, d_scr); cg_runtime_free(ctx, d_ysc); cg_runtime_free(ctx, d_yq);
        cg_runtime_free(ctx, d_vsc); cg_runtime_free(ctx, d_v); cg_runtime_free(ctx, d_usc); cg_runtime_free(ctx, d_u);
        cg_runtime_free(ctx, d_wsc); cg_runtime_free(ctx, d_w); cg_runtime_free(ctx, d_xsum); cg_runtime_free(ctx, d_xsc); cg_runtime_free(ctx, d_x);
    }

    /* 3. BUG-6.1 & BUG-6.8: q4_1 (M=1, M=7), q2_0 (M=1, M=7) with exact M*4 row_sum_ptr AND 0u + AoS q8_0 (M=1, scales_ptr=0) */
    {
        const int32_t N = 256, K = 768;
        const int32_t Ms[2] = {1, 7};
        uint64_t rng = 0x55AA33CC77EEULL;

        /* Build valid K-major planar q4_1 weights: w_planar[K/32, N, 16B] + dm_planar[K/32, N] u32(f16 d | f16 m << 16) */
        uint8_t* h_q41 = (uint8_t*)malloc((size_t)(K / 32) * (size_t)N * 16u);
        uint32_t* h_q41_dm = (uint32_t*)malloc((size_t)(K / 32) * (size_t)N * 4u);
        for (int i = 0; i < (K / 32) * N * 16; ++i) h_q41[i] = (uint8_t)(splitmix64(&rng) & 0xFFu);
        for (int b = 0; b < (K / 32) * N; ++b) {
            uint16_t d16 = f32_to_f16(0.05f + 0.01f * (float)(b & 7));
            uint16_t m16 = f32_to_f16(-0.35f + 0.05f * (float)(b & 3));
            h_q41_dm[b] = (uint32_t)d16 | ((uint32_t)m16 << 16u);
        }

        /* Build valid K-major planar q2_0 weights: w_planar[K/64, N, 16B] + d_planar[K/64, N] u16(f16 d), (q - 1) * d */
        uint8_t* h_q20 = (uint8_t*)malloc((size_t)(K / 64) * (size_t)N * 16u);
        uint16_t* h_q20_d = (uint16_t*)malloc((size_t)(K / 64) * (size_t)N * 2u);
        for (int i = 0; i < (K / 64) * N * 16; ++i) h_q20[i] = (uint8_t)(splitmix64(&rng) & 0xFFu);
        for (int b = 0; b < (K / 64) * N; ++b) {
            h_q20_d[b] = f32_to_f16(0.12f + 0.02f * (float)(b & 7));
        }

        /* Build valid AoS q8_0 weights: N * (K/32) * 34B (half d + 32 int8 qs) */
        uint8_t* h_q80 = (uint8_t*)malloc((size_t)N * (size_t)(K / 32) * 34u);
        for (int r = 0; r < N; ++r) {
            for (int b = 0; b < K / 32; ++b) {
                uint8_t* blk = h_q80 + ((size_t)r * (size_t)(K / 32) + (size_t)b) * 34u;
                uint16_t d16 = f32_to_f16(0.015f + 0.002f * (float)((r + b) & 7));
                memcpy(blk, &d16, 2u);
                for (int j = 0; j < 32; ++j) blk[2 + j] = (uint8_t)(int8_t)((int)(splitmix64(&rng) % 201u) - 100);
            }
        }

        uint64_t d_q41 = 0u, d_q41_dm = 0u, d_q20 = 0u, d_q20_dm = 0u, d_q80 = 0u, d_scr = 0u;
        assert(cg_runtime_alloc(ctx, (uint64_t)N * (uint64_t)(K / 2), &d_q41) == 0);
        assert(cg_runtime_alloc(ctx, (uint64_t)N * (uint64_t)(K / 32) * 4u, &d_q41_dm) == 0);
        assert(cg_runtime_alloc(ctx, (uint64_t)N * (uint64_t)(K / 4), &d_q20) == 0);
        assert(cg_runtime_alloc(ctx, (uint64_t)(K / 64) * (uint64_t)N * 2u, &d_q20_dm) == 0);
        assert(cg_runtime_alloc(ctx, (uint64_t)N * (uint64_t)(K / 32) * 34u, &d_q80) == 0);
        assert(cg_runtime_alloc(ctx, 1u << 20, &d_scr) == 0);
        assert(cg_runtime_memcpy_h2d(ctx, d_q41, h_q41, (uint64_t)N * (uint64_t)(K / 2)) == 0);
        assert(cg_runtime_memcpy_h2d(ctx, d_q41_dm, h_q41_dm, (uint64_t)N * (uint64_t)(K / 32) * 4u) == 0);
        assert(cg_runtime_memcpy_h2d(ctx, d_q20, h_q20, (uint64_t)N * (uint64_t)(K / 4)) == 0);
        assert(cg_runtime_memcpy_h2d(ctx, d_q20_dm, h_q20_d, (uint64_t)(K / 64) * (uint64_t)N * 2u) == 0);
        assert(cg_runtime_memcpy_h2d(ctx, d_q80, h_q80, (uint64_t)N * (uint64_t)(K / 32) * 34u) == 0);

        for (int mi = 0; mi < 2; ++mi) {
            const int32_t M = Ms[mi];
            int8_t* h_x = (int8_t*)malloc((size_t)M * (size_t)K);
            float* h_xsc = (float*)malloc((size_t)M * 4u);
            int32_t* h_xsum = (int32_t*)malloc((size_t)M * 4u);
            for (int m = 0; m < M; ++m) {
                h_xsc[m] = 0.03f;
                int32_t rs = 0;
                for (int c = 0; c < K; ++c) {
                    int8_t v = (int8_t)((int)(splitmix64(&rng) % 201u) - 100);
                    h_x[m * K + c] = v;
                    rs += (int32_t)v;
                }
                h_xsum[m] = rs;
            }
            uint64_t d_x = 0u, d_xsc = 0u, d_xsum = 0u, d_y = 0u;
            assert(cg_runtime_alloc(ctx, (uint64_t)M * (uint64_t)K, &d_x) == 0);
            assert(cg_runtime_alloc(ctx, (uint64_t)M * 4u, &d_xsc) == 0);
            assert(cg_runtime_alloc(ctx, (uint64_t)M * 4u, &d_xsum) == 0); /* exact M*4 bytes! */
            assert(cg_runtime_alloc(ctx, (uint64_t)M * (uint64_t)N * 4u, &d_y) == 0);
            assert(cg_runtime_memcpy_h2d(ctx, d_x, h_x, (uint64_t)M * (uint64_t)K) == 0);
            assert(cg_runtime_memcpy_h2d(ctx, d_xsc, h_xsc, (uint64_t)M * 4u) == 0);
            assert(cg_runtime_memcpy_h2d(ctx, d_xsum, h_xsum, (uint64_t)M * 4u) == 0);

            CgActDesc ax, ay;
            memset(&ax, 0, sizeof(ax)); memset(&ay, 0, sizeof(ay));
            ax.struct_size = (uint32_t)sizeof(ax); ax.abi_version = CG_CODEC_ABI_VERSION;
            ax.dtype_id = CG_DTYPE_I8_ROW_F32; ax.m_tokens = M; ax.dim = K;
            ax.data_ptr = d_x; ax.scales_ptr = d_xsc; ax.row_sum_ptr = d_xsum;
            ay.struct_size = (uint32_t)sizeof(ay); ay.abi_version = CG_CODEC_ABI_VERSION;
            ay.dtype_id = CG_DTYPE_FP32; ay.m_tokens = M; ay.dim = N; ay.data_ptr = d_y;

            /* q4_1 with exact M*4 row_sum_ptr AND row_sum_ptr=0 */
            CgWeightDesc w41; memset(&w41, 0, sizeof(w41));
            w41.struct_size = (uint32_t)sizeof(w41); w41.abi_version = CG_CODEC_ABI_VERSION;
            w41.codec_id = cg_codec_from_name("q4_1"); w41.n_rows = N; w41.k_cols = K;
            w41.data_ptr = d_q41; w41.scales_ptr = d_q41_dm;
            assert(cg_linear_exec(ctx, &ax, &w41, NULL, &ay, d_scr, 1u << 20, NULL, stream) == CG_ERR_OK);
            assert(cg_runtime_stream_sync(ctx, stream) == 0);
            float* h_y = (float*)malloc((size_t)M * (size_t)N * 4u);
            float* h_ref = (float*)calloc((size_t)M * (size_t)N, sizeof(float));
            assert(cg_runtime_memcpy_d2h(ctx, h_y, d_y, (uint64_t)M * (uint64_t)N * 4u) == 0);
            for (int m = 0; m < M; ++m) {
                for (int n = 0; n < N; ++n) {
                    double acc = 0.0;
                    for (int b = 0; b < K / 32; ++b) {
                        uint32_t dm = h_q41_dm[b * N + n];
                        double sc = (double)f16_to_f32((uint16_t)(dm & 0xFFFFu));
                        double mn = (double)f16_to_f32((uint16_t)(dm >> 16u));
                        const uint8_t* blk = h_q41 + ((size_t)b * (size_t)N + (size_t)n) * 16u;
                        for (int j = 0; j < 16; ++j) {
                            uint8_t byte = blk[j];
                            double w0 = sc * (double)(byte & 0x0Fu) + mn;
                            double w1 = sc * (double)(byte >> 4u) + mn;
                            acc += w0 * ((double)h_x[m * K + b * 32 + j] * (double)h_xsc[m]);
                            acc += w1 * ((double)h_x[m * K + b * 32 + 16 + j] * (double)h_xsc[m]);
                        }
                    }
                    h_ref[m * N + n] = (float)acc;
                }
            }
            if (M > 1) {
                double c41 = cosine_f64(h_y, h_ref, M * N);
                if (c41 < 0.999) { fprintf(stderr, "FAIL q4_1 M=%d cos=%.6f\n", M, c41); return 20; }
            }
            ax.row_sum_ptr = 0u;
            assert(cg_linear_exec(ctx, &ax, &w41, NULL, &ay, d_scr, 1u << 20, NULL, stream) == CG_ERR_OK);
            assert(cg_runtime_stream_sync(ctx, stream) == 0);
            ax.row_sum_ptr = d_xsum;

            /* q2_0 with exact M*4 row_sum_ptr AND row_sum_ptr=0 */
            CgWeightDesc w20; memset(&w20, 0, sizeof(w20));
            w20.struct_size = (uint32_t)sizeof(w20); w20.abi_version = CG_CODEC_ABI_VERSION;
            w20.codec_id = cg_codec_from_name("q2_0"); w20.n_rows = N; w20.k_cols = K;
            w20.data_ptr = d_q20; w20.scales_ptr = d_q20_dm;
            assert(cg_linear_exec(ctx, &ax, &w20, NULL, &ay, d_scr, 1u << 20, NULL, stream) == CG_ERR_OK);
            assert(cg_runtime_stream_sync(ctx, stream) == 0);
            assert(cg_runtime_memcpy_d2h(ctx, h_y, d_y, (uint64_t)M * (uint64_t)N * 4u) == 0);
            for (int m = 0; m < M; ++m) {
                for (int n = 0; n < N; ++n) {
                    double acc = 0.0;
                    for (int b = 0; b < K / 64; ++b) {
                        double sc = (double)f16_to_f32(h_q20_d[b * N + n]);
                        const uint8_t* blk = h_q20 + ((size_t)b * (size_t)N + (size_t)n) * 16u;
                        for (int j = 0; j < 16; ++j) {
                            uint8_t byte = blk[j];
                            for (int q = 0; q < 4; ++q) {
                                double wv = sc * ((double)((byte >> (q * 2)) & 3u) - 1.0);
                                acc += wv * ((double)h_x[m * K + b * 64 + j * 4 + q] * (double)h_xsc[m]);
                            }
                        }
                    }
                    h_ref[m * N + n] = (float)acc;
                }
            }
            if (M > 1) {
                double c20 = cosine_f64(h_y, h_ref, M * N);
                if (c20 < 0.999) { fprintf(stderr, "FAIL q2_0 M=%d cos=%.6f\n", M, c20); return 21; }
            }
            ax.row_sum_ptr = 0u;
            assert(cg_linear_exec(ctx, &ax, &w20, NULL, &ay, d_scr, 1u << 20, NULL, stream) == CG_ERR_OK);
            assert(cg_runtime_stream_sync(ctx, stream) == 0);

            /* AoS q8_0 at M=1 with scales_ptr == 0u (BUG-6.8) */
            if (M == 1) {
                CgWeightDesc w80; memset(&w80, 0, sizeof(w80));
                w80.struct_size = (uint32_t)sizeof(w80); w80.abi_version = CG_CODEC_ABI_VERSION;
                w80.codec_id = cg_codec_from_name("q8_0"); w80.n_rows = N; w80.k_cols = K;
                w80.data_ptr = d_q80; w80.scales_ptr = 0u;
                assert(cg_linear_exec(ctx, &ax, &w80, NULL, &ay, d_scr, 1u << 20, NULL, stream) == CG_ERR_OK);
                assert(cg_runtime_stream_sync(ctx, stream) == 0);
                assert(cg_runtime_memcpy_d2h(ctx, h_y, d_y, (uint64_t)N * 4u) == 0);
                for (int n = 0; n < N; ++n) {
                    double acc = 0.0;
                    for (int b = 0; b < K / 32; ++b) {
                        const uint8_t* blk = h_q80 + ((size_t)n * (size_t)(K / 32) + (size_t)b) * 34u;
                        uint16_t d16 = 0u; memcpy(&d16, blk, 2u);
                        double sc = (double)f16_to_f32(d16);
                        for (int j = 0; j < 32; ++j) {
                            acc += (sc * (double)(int8_t)blk[2 + j]) * ((double)h_x[b * 32 + j] * (double)h_xsc[0]);
                        }
                    }
                    h_ref[n] = (float)acc;
                }
                double c80 = cosine_f64(h_y, h_ref, N);
                if (c80 < 0.999) { fprintf(stderr, "FAIL AoS q8_0 M=1 cos=%.6f\n", c80); return 22; }
            }

            free(h_ref); free(h_y); free(h_xsum); free(h_xsc); free(h_x);
            cg_runtime_free(ctx, d_y); cg_runtime_free(ctx, d_xsum); cg_runtime_free(ctx, d_xsc); cg_runtime_free(ctx, d_x);
        }

        cg_runtime_free(ctx, d_scr); cg_runtime_free(ctx, d_q80);
        cg_runtime_free(ctx, d_q20_dm); cg_runtime_free(ctx, d_q20);
        cg_runtime_free(ctx, d_q41_dm); cg_runtime_free(ctx, d_q41);
        free(h_q80); free(h_q20_d); free(h_q20); free(h_q41_dm); free(h_q41);
    }

    /* 4. Audit #7 (BUG-7.2): lm_head_screen with EXACT 4-byte x_scales (norm_quant.y_scale contract) under memcheck */
    {
        const int32_t V = 128, K = 256, NB = K / 32;
        const char* sym = NULL;
        assert(cg_runtime_select_variant(ctx, "lm_head_screen", 1, V, K, &sym) == 0 && sym != NULL);
        uint64_t rng = 0x7777AAAA12345678ULL;
        int8_t* h_w = (int8_t*)malloc((size_t)V * (size_t)K);
        uint16_t* h_ws = (uint16_t*)malloc((size_t)V * (size_t)NB * 2u);
        float* h_wb = (float*)malloc((size_t)V * 4u);
        int8_t* h_x = (int8_t*)malloc((size_t)K);
        float h_xs = 0.03f, h_seed = -1e20f;
        for (int i = 0; i < K; ++i) h_x[i] = (int8_t)((int)(splitmix64(&rng) % 19u) - 9);
        for (int v = 0; v < V; ++v) {
            h_wb[v] = 1e6f;
            for (int b = 0; b < NB; ++b) {
                h_ws[v * NB + b] = f32_to_f16(0.02f + 0.004f * (float)((v + b) & 7));
                for (int j = 0; j < 32; ++j) h_w[v * K + b * 32 + j] = (int8_t)((int)(splitmix64(&rng) % 19u) - 9);
            }
        }
        uint64_t d_w = 0u, d_ws = 0u, d_wb = 0u, d_x = 0u, d_xs = 0u, d_seed = 0u, d_val = 0u, d_idx = 0u;
        assert(cg_runtime_alloc(ctx, (uint64_t)V * (uint64_t)K, &d_w) == 0);
        assert(cg_runtime_alloc(ctx, (uint64_t)V * (uint64_t)NB * 2u, &d_ws) == 0);
        assert(cg_runtime_alloc(ctx, (uint64_t)V * 4u, &d_wb) == 0);
        assert(cg_runtime_alloc(ctx, (uint64_t)K, &d_x) == 0);
        assert(cg_runtime_alloc(ctx, 4u, &d_xs) == 0); /* EXACT 4 bytes! */
        assert(cg_runtime_alloc(ctx, 4u, &d_seed) == 0);
        assert(cg_runtime_alloc(ctx, 16u * 4u, &d_val) == 0);
        assert(cg_runtime_alloc(ctx, 16u * 4u, &d_idx) == 0);
        assert(cg_runtime_memcpy_h2d(ctx, d_w, h_w, (uint64_t)V * (uint64_t)K) == 0);
        assert(cg_runtime_memcpy_h2d(ctx, d_ws, h_ws, (uint64_t)V * (uint64_t)NB * 2u) == 0);
        assert(cg_runtime_memcpy_h2d(ctx, d_wb, h_wb, (uint64_t)V * 4u) == 0);
        assert(cg_runtime_memcpy_h2d(ctx, d_x, h_x, (uint64_t)K) == 0);
        assert(cg_runtime_memcpy_h2d(ctx, d_xs, &h_xs, 4u) == 0);
        assert(cg_runtime_memcpy_h2d(ctx, d_seed, &h_seed, 4u) == 0);
        CgArgs_lm_head_screen la; memset(&la, 0, sizeof(la));
        la.w_q_u4 = d_w; la.w_scales_f16 = d_ws; la.w_row_bound = d_wb;
        la.x_q_u4 = d_x; la.x_scales = d_xs; la.seed_best_ptr = d_seed;
        la.out_cta_val = d_val; la.out_cta_idx = d_idx;
        la.vocab_size = V; la.k_dim = K; la.x_norm = 1.0f;
        assert(cg_launch_lm_head_screen(ctx, sym, 4u, 1u, 1u, 0u, stream, &la) == 0);
        assert(cg_runtime_stream_sync(ctx, stream) == 0);
        float h_ov[4]; int32_t h_oi[4];
        assert(cg_runtime_memcpy_d2h(ctx, h_ov, d_val, 16u) == 0);
        assert(cg_runtime_memcpy_d2h(ctx, h_oi, d_idx, 16u) == 0);
        double ref_best = -1e30; int32_t ref_idx = V;
        for (int v = 0; v < V; ++v) {
            double sc = 0.0;
            for (int b = 0; b < NB; ++b) {
                double dot = 0.0;
                for (int j = 0; j < 32; ++j) dot += (double)h_w[v * K + b * 32 + j] * (double)h_x[b * 32 + j];
                sc += dot * (double)f16_to_f32(h_ws[v * NB + b]);
            }
            sc *= (double)h_xs;
            if (sc > ref_best) { ref_best = sc; ref_idx = v; }
        }
        float gpu_best = -1e30f; int32_t gpu_idx = V;
        for (int g = 0; g < 4; ++g) {
            if (h_ov[g] > gpu_best || (h_ov[g] == gpu_best && h_oi[g] < gpu_idx)) {
                gpu_best = h_ov[g]; gpu_idx = h_oi[g];
            }
        }
        if (gpu_idx != ref_idx || fabs((double)gpu_best - ref_best) > 1e-4) {
            fprintf(stderr, "FAIL lm_head_screen exact4B: gpu=(%d,%.6f) ref=(%d,%.6f)\n", gpu_idx, gpu_best, ref_idx, ref_best);
            return 38;
        }
        cg_runtime_free(ctx, d_idx); cg_runtime_free(ctx, d_val); cg_runtime_free(ctx, d_seed); cg_runtime_free(ctx, d_xs);
        cg_runtime_free(ctx, d_x); cg_runtime_free(ctx, d_wb); cg_runtime_free(ctx, d_ws); cg_runtime_free(ctx, d_w);
        free(h_x); free(h_wb); free(h_ws); free(h_w);
    }

    cg_runtime_stream_destroy(ctx, stream);
    cg_runtime_close(ctx);
    printf("LIVE_INF_Q41_Q20_Q80_SVD_OK\n");
    return 0;
}
