
#include "cg_requant_abi.h"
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

static float rand_unit(uint64_t* s) {
    return ((float)(splitmix64(s) & 0xFFFFFFu) / (float)0x800000u) - 1.0f;
}

static void write_bin(const char* path, const void* buf, size_t n) {
    FILE* f = fopen(path, "wb");
    assert(f != NULL);
    assert(fwrite(buf, 1u, n, f) == n);
    fclose(f);
}

int main(int argc, char** argv) {
    assert(argc >= 3);
    const char* bundle_dir = argv[1];
    const char* dump_dir = argv[2];

    CgRuntimeCtx* ctx = NULL;
    assert(cg_runtime_open(0, bundle_dir, NULL, &ctx) == 0);
    void* stream = NULL;
    assert(cg_runtime_stream_create(ctx, &stream) == 0);

    const int32_t N = 64, K = 512;
    float* h_src = (float*)malloc((size_t)N * (size_t)K * sizeof(float));
    assert(h_src != NULL);
    uint64_t rng = 0x123456789ABCDEF0ULL;
    for (int i = 0; i < N * K; ++i) {
        h_src[i] = rand_unit(&rng) * 0.75f;
    }
    uint64_t d_src = 0u;
    assert(cg_runtime_alloc(ctx, (uint64_t)N * (uint64_t)K * 4u, &d_src) == 0);
    assert(cg_runtime_memcpy_h2d(ctx, d_src, h_src, (uint64_t)N * (uint64_t)K * 4u) == 0);

    /* Part A: ALL 23 supported_dst_codecs under exact buffer sizes + memcheck */
    typedef struct {
        const char* name;
        uint32_t basis;
        uint64_t scale_bytes;
        uint64_t aux_bytes;
        float min_cos;
        float min_sqnr;
    } CodecCase;
    const uint64_t g128 = (uint64_t)N * (uint64_t)(K / 128);
    const uint64_t g64  = (uint64_t)N * (uint64_t)(K / 64);
    const uint64_t g32  = (uint64_t)N * (uint64_t)(K / 32);
    const uint64_t g16  = (uint64_t)N * (uint64_t)(K / 16);
    const uint64_t g512 = (uint64_t)N * (uint64_t)(K / 512);
    const CodecCase cases[] = {
        {"fp32",             CG_BASIS_NONE,     0u,         0u,         0.99999f, 100.0f},
        {"fp16",             CG_BASIS_NONE,     0u,         0u,         0.99999f,  60.0f},
        {"bf16",             CG_BASIS_NONE,     0u,         0u,         0.99990f,  42.0f},
        {"fp8_e4m3_b128",    CG_BASIS_NONE,     g128 * 4u,  0u,         0.997f,    25.0f},
        {"fp8_e4m3_row",     CG_BASIS_NONE,     (uint64_t)N * 4u, 0u,   0.997f,    25.0f},
        {"mxfp8",            CG_BASIS_NONE,     g32,        0u,         0.997f,    24.0f},
        {"nvfp4",            CG_BASIS_NONE,     g16,        0u,         0.950f,    10.0f},
        {"mxfp4",            CG_BASIS_NONE,     g32,        0u,         0.940f,     9.0f},
        {"mxint8",           CG_BASIS_NONE,     g32,        0u,         0.9995f,   35.0f},
        {"int8",             CG_BASIS_NONE,     (uint64_t)N * 4u, 0u,   0.9998f,   40.0f},
        {"int8_row",         CG_BASIS_NONE,     (uint64_t)N * 2u, 0u,   0.9998f,   40.0f},
        {"int8_g64",         CG_BASIS_NONE,     g64 * 2u,   0u,         0.9998f,   40.0f},
        {"int4_g128",        CG_BASIS_NONE,     g128 * 2u,  0u,         0.985f,    16.0f},
        {"bf16_tca_tbe",     CG_BASIS_NONE,     0u,         0u,         0.99990f,  42.0f},
        {"fp8_e4m3_tca_tbe", CG_BASIS_NONE,     g128 * 4u,  0u,         0.997f,    25.0f},
        {"fq2",              CG_BASIS_FWHT_128, (uint64_t)N * 4u, 0u,   0.900f,     7.0f},
        {"q4_0",             CG_BASIS_NONE,     0u,         0u,         0.985f,    16.0f},
        {"q8_0",             CG_BASIS_NONE,     0u,         0u,         0.9998f,   40.0f},
        {"q8_0p",            CG_BASIS_NONE,     g32 * 2u,   0u,         0.9998f,   40.0f},
        {"plain8_g32",       CG_BASIS_NONE,     g32 * 2u,   0u,         0.9998f,   40.0f},
        {"plain8_g512",      CG_BASIS_NONE,     g512 * 2u,  0u,         0.9998f,   40.0f},
        {"int6_g128_peel",   CG_BASIS_NONE,     g128 * 4u,  (uint64_t)N * (uint64_t)(K / 4), 0.999f, 28.0f},
        {"int7_g128_peel",   CG_BASIS_NONE,     g128 * 4u,  (uint64_t)N * (uint64_t)(K / 2), 0.9995f, 34.0f},
    };
    const size_t n_cases = sizeof(cases) / sizeof(cases[0]);
    assert(n_cases == 23u);

    uint32_t cid_fp32 = cg_codec_from_name("fp32");
    for (size_t i = 0u; i < n_cases; ++i) {
        uint32_t dcid = cg_codec_from_name(cases[i].name);
        assert(dcid > 0u);
        CgCodecInfo ci;
        memset(&ci, 0, sizeof(ci));
        ci.struct_size = (uint32_t)sizeof(ci);
        ci.abi_version = CG_CODEC_ABI_VERSION;
        assert(cg_codec_query(dcid, &ci) == CG_ERR_OK);

        CgWeightDesc dst_probe;
        memset(&dst_probe, 0, sizeof(dst_probe));
        dst_probe.struct_size = (uint32_t)sizeof(dst_probe);
        dst_probe.abi_version = CG_CODEC_ABI_VERSION;
        dst_probe.codec_id = dcid;
        dst_probe.basis_id = cases[i].basis;
        dst_probe.n_rows = N;
        dst_probe.k_cols = K;
        CgWeightLayoutBytes lb_case;
        memset(&lb_case, 0, sizeof(lb_case));
        lb_case.struct_size = (uint32_t)sizeof(lb_case);
        lb_case.abi_version = CG_CODEC_ABI_VERSION;
        assert(cg_weight_layout_bytes(&dst_probe, &lb_case) == CG_ERR_OK);
        uint64_t data_b = (lb_case.data_bytes >= 256u) ? lb_case.data_bytes : 256u;
        uint64_t d_dst = 0u, d_sc = 0u, d_aux = 0u;
        assert(cg_runtime_alloc(ctx, data_b, &d_dst) == 0);
        if (cases[i].scale_bytes > 0u) assert(cg_runtime_alloc(ctx, cases[i].scale_bytes, &d_sc) == 0);
        if (cases[i].aux_bytes > 0u) assert(cg_runtime_alloc(ctx, cases[i].aux_bytes, &d_aux) == 0);

        CgRequantDesc rd;
        memset(&rd, 0, sizeof(rd));
        rd.struct_size = (uint32_t)sizeof(rd);
        rd.abi_version = CG_CODEC_ABI_VERSION;
        rd.src_codec_id = cid_fp32;
        rd.dst_codec_id = dcid;
        rd.dst_basis_id = cases[i].basis;
        rd.n_rows = N;
        rd.k_cols = K;
        rd.slab_rows = (strcmp(cases[i].name, "fq2") == 0) ? 16 : N;
        rd.flags = CG_REQUANT_INLINE_STATS | CG_REQUANT_DATA_FREE_NO_HESSIAN | CG_REQUANT_ALLOW_LOSSY;

        CgRequantWorkspaceReq ws;
        memset(&ws, 0, sizeof(ws));
        ws.struct_size = (uint32_t)sizeof(ws);
        ws.abi_version = CG_CODEC_ABI_VERSION;
        assert(cg_requant_workspace_bytes(ctx, &rd, &ws) == CG_ERR_OK);
        uint64_t d_scr = 0u;
        assert(cg_runtime_alloc(ctx, ws.scratch_bytes, &d_scr) == 0);

        CgWeightDesc src, dst;
        memset(&src, 0, sizeof(src));
        memset(&dst, 0, sizeof(dst));
        src.struct_size = (uint32_t)sizeof(src); src.abi_version = CG_CODEC_ABI_VERSION;
        src.codec_id = cid_fp32; src.n_rows = N; src.k_cols = K; src.data_ptr = d_src;
        dst.struct_size = (uint32_t)sizeof(dst); dst.abi_version = CG_CODEC_ABI_VERSION;
        dst.codec_id = dcid; dst.basis_id = cases[i].basis; dst.n_rows = N; dst.k_cols = K;
        dst.data_ptr = d_dst; dst.scales_ptr = d_sc; dst.aux_ptr = d_aux;

        int32_t roff = (strcmp(cases[i].name, "fq2") == 0) ? 16 : 0;
        int32_t srows = (strcmp(cases[i].name, "fq2") == 0) ? 16 : N;
        CgRequantStats st;
        memset(&st, 0, sizeof(st));
        st.struct_size = (uint32_t)sizeof(st); st.abi_version = CG_CODEC_ABI_VERSION;
        int32_t rc = cg_requant_slab(ctx, &rd, &src, &dst, NULL, roff, srows, d_scr, ws.scratch_bytes, &st, stream);
        if (rc != CG_ERR_OK) {
            fprintf(stderr, "FAIL codec=%s rc=%d err=%s\n", cases[i].name, rc, cg_last_error_str(ctx));
            return 1;
        }
        assert(cg_runtime_stream_sync(ctx, stream) == 0);
        if (!(st.cos_sim >= cases[i].min_cos && st.sqnr_db >= cases[i].min_sqnr)) {
            fprintf(stderr, "FAIL quality codec=%s cos=%.6f sqnr=%.2f (need >=%.4f, >=%.1f)\n",
                    cases[i].name, st.cos_sim, st.sqnr_db, cases[i].min_cos, cases[i].min_sqnr);
            return 2;
        }

        cg_runtime_free(ctx, d_scr);
        cg_runtime_free(ctx, d_dst);
        if (d_sc) cg_runtime_free(ctx, d_sc);
        if (d_aux) cg_runtime_free(ctx, d_aux);
    }

    /* Part B1 (BUG-6.5): nvfp4 CG_REQUANT_USE_4OVER6 (64) beats 6/6 (0) */
    {
        uint32_t c_nv = cg_codec_from_name("nvfp4");
        uint64_t d_w = 0u, d_s = 0u, d_scr = 0u;
        assert(cg_runtime_alloc(ctx, (uint64_t)N * (uint64_t)(K / 2), &d_w) == 0);
        assert(cg_runtime_alloc(ctx, g16, &d_s) == 0);
        CgRequantDesc rd;
        memset(&rd, 0, sizeof(rd));
        rd.struct_size = (uint32_t)sizeof(rd); rd.abi_version = CG_CODEC_ABI_VERSION;
        rd.src_codec_id = cid_fp32; rd.dst_codec_id = c_nv; rd.n_rows = N; rd.k_cols = K; rd.slab_rows = N;
        rd.flags = CG_REQUANT_INLINE_STATS | CG_REQUANT_DATA_FREE_NO_HESSIAN | CG_REQUANT_ALLOW_LOSSY;
        CgRequantWorkspaceReq ws;
        memset(&ws, 0, sizeof(ws)); ws.struct_size = (uint32_t)sizeof(ws); ws.abi_version = CG_CODEC_ABI_VERSION;
        assert(cg_requant_workspace_bytes(ctx, &rd, &ws) == CG_ERR_OK);
        assert(cg_runtime_alloc(ctx, ws.scratch_bytes, &d_scr) == 0);
        CgWeightDesc src, dst;
        memset(&src, 0, sizeof(src)); memset(&dst, 0, sizeof(dst));
        src.struct_size = (uint32_t)sizeof(src); src.abi_version = CG_CODEC_ABI_VERSION;
        src.codec_id = cid_fp32; src.n_rows = N; src.k_cols = K; src.data_ptr = d_src;
        dst.struct_size = (uint32_t)sizeof(dst); dst.abi_version = CG_CODEC_ABI_VERSION;
        dst.codec_id = c_nv; dst.n_rows = N; dst.k_cols = K; dst.data_ptr = d_w; dst.scales_ptr = d_s;
        CgRequantStats st66, st46;
        memset(&st66, 0, sizeof(st66)); st66.struct_size = (uint32_t)sizeof(st66); st66.abi_version = CG_CODEC_ABI_VERSION;
        memset(&st46, 0, sizeof(st46)); st46.struct_size = (uint32_t)sizeof(st46); st46.abi_version = CG_CODEC_ABI_VERSION;
        assert(cg_requant_slab(ctx, &rd, &src, &dst, NULL, 0, N, d_scr, ws.scratch_bytes, &st66, stream) == CG_ERR_OK);
        rd.flags |= CG_REQUANT_USE_4OVER6;
        assert(cg_requant_slab(ctx, &rd, &src, &dst, NULL, 0, N, d_scr, ws.scratch_bytes, &st46, stream) == CG_ERR_OK);
        assert(st46.sqnr_db > st66.sqnr_db + 0.5f);
        cg_runtime_free(ctx, d_scr); cg_runtime_free(ctx, d_s); cg_runtime_free(ctx, d_w);
    }

    /* Part B2 (BUG-6.5 & BUG-6.3): int4_g128 ROUTED_EXPERT + exact FP16 scales, int7->int4 peel FP16 scales, fp8->int8_row FP16 scales */
    {
        uint32_t c_i4 = cg_codec_from_name("int4_g128");
        uint32_t c_i7 = cg_codec_from_name("int7_g128_peel");
        uint32_t c_f8 = cg_codec_from_name("fp8_e4m3_b128");
        uint32_t c_i8r = cg_codec_from_name("int8_row");
        uint64_t d_i4 = 0u, d_i4sc = 0u, d_aux = 0u, d_i7 = 0u, d_i7sc = 0u, d_i7aux = 0u;
        uint64_t d_f8 = 0u, d_f8sc = 0u, d_i8 = 0u, d_i8sc = 0u, d_scr = 0u;
        assert(cg_runtime_alloc(ctx, (uint64_t)N * (uint64_t)(K / 2), &d_i4) == 0);
        assert(cg_runtime_alloc(ctx, g128 * 2u, &d_i4sc) == 0); /* exact FP16 scales */
        assert(cg_runtime_alloc(ctx, g128 * 4u, &d_aux) == 0);
        assert(cg_runtime_alloc(ctx, (uint64_t)N * (uint64_t)(K / 2), &d_i7) == 0);
        assert(cg_runtime_alloc(ctx, g128 * 4u, &d_i7sc) == 0);
        assert(cg_runtime_alloc(ctx, (uint64_t)N * (uint64_t)(K / 2), &d_i7aux) == 0);
        assert(cg_runtime_alloc(ctx, (uint64_t)N * (uint64_t)K, &d_f8) == 0);
        assert(cg_runtime_alloc(ctx, g128 * 4u, &d_f8sc) == 0);
        assert(cg_runtime_alloc(ctx, (uint64_t)N * (uint64_t)K, &d_i8) == 0);
        assert(cg_runtime_alloc(ctx, (uint64_t)N * 2u, &d_i8sc) == 0); /* exact FP16 scales */

        CgRequantDesc rd;
        memset(&rd, 0, sizeof(rd));
        rd.struct_size = (uint32_t)sizeof(rd); rd.abi_version = CG_CODEC_ABI_VERSION;
        rd.src_codec_id = cid_fp32; rd.dst_codec_id = c_i4; rd.n_rows = N; rd.k_cols = K; rd.slab_rows = N;
        rd.flags = CG_REQUANT_ROUTED_EXPERT | CG_REQUANT_INLINE_STATS | CG_REQUANT_DATA_FREE_NO_HESSIAN;
        CgRequantWorkspaceReq ws;
        memset(&ws, 0, sizeof(ws)); ws.struct_size = (uint32_t)sizeof(ws); ws.abi_version = CG_CODEC_ABI_VERSION;
        assert(cg_requant_workspace_bytes(ctx, &rd, &ws) == CG_ERR_OK);
        assert(cg_runtime_alloc(ctx, ws.scratch_bytes * 2u, &d_scr) == 0);

        CgWeightDesc src, dst, w_i7, w_f8, w_i8;
        memset(&src, 0, sizeof(src)); memset(&dst, 0, sizeof(dst));
        memset(&w_i7, 0, sizeof(w_i7)); memset(&w_f8, 0, sizeof(w_f8)); memset(&w_i8, 0, sizeof(w_i8));
        src.struct_size = (uint32_t)sizeof(src); src.abi_version = CG_CODEC_ABI_VERSION;
        src.codec_id = cid_fp32; src.n_rows = N; src.k_cols = K; src.data_ptr = d_src;
        dst.struct_size = (uint32_t)sizeof(dst); dst.abi_version = CG_CODEC_ABI_VERSION;
        dst.codec_id = c_i4; dst.n_rows = N; dst.k_cols = K; dst.data_ptr = d_i4; dst.scales_ptr = d_i4sc; dst.aux_ptr = d_aux;
        CgRequantStats st;
        memset(&st, 0, sizeof(st)); st.struct_size = (uint32_t)sizeof(st); st.abi_version = CG_CODEC_ABI_VERSION;
        assert(cg_requant_slab(ctx, &rd, &src, &dst, NULL, 0, N, d_scr, ws.scratch_bytes * 2u, &st, stream) == CG_ERR_OK);
        assert(st.cos_sim > 0.985f);

        /* Encode int7_g128_peel then peel -> int4_g128 into exact FP16 scale buffer (aux_ptr = 0) */
        w_i7.struct_size = (uint32_t)sizeof(w_i7); w_i7.abi_version = CG_CODEC_ABI_VERSION;
        w_i7.codec_id = c_i7; w_i7.n_rows = N; w_i7.k_cols = K;
        w_i7.data_ptr = d_i7; w_i7.scales_ptr = d_i7sc; w_i7.aux_ptr = d_i7aux;
        rd.dst_codec_id = c_i7; rd.flags = CG_REQUANT_INLINE_STATS | CG_REQUANT_DATA_FREE_NO_HESSIAN;
        assert(cg_requant_slab(ctx, &rd, &src, &w_i7, NULL, 0, N, d_scr, ws.scratch_bytes * 2u, &st, stream) == CG_ERR_OK);
        dst.aux_ptr = 0u;
        rd.src_codec_id = c_i7; rd.dst_codec_id = c_i4; rd.flags = CG_REQUANT_INLINE_STATS;
        assert(cg_requant_slab(ctx, &rd, &w_i7, &dst, NULL, 0, N, d_scr, ws.scratch_bytes * 2u, &st, stream) == CG_ERR_OK);
        assert(st.cos_sim > 0.985f);

        /* Encode fp8_e4m3_b128 then repack -> int8_row into exact FP16 scale buffer */
        w_f8.struct_size = (uint32_t)sizeof(w_f8); w_f8.abi_version = CG_CODEC_ABI_VERSION;
        w_f8.codec_id = c_f8; w_f8.n_rows = N; w_f8.k_cols = K; w_f8.data_ptr = d_f8; w_f8.scales_ptr = d_f8sc;
        w_i8.struct_size = (uint32_t)sizeof(w_i8); w_i8.abi_version = CG_CODEC_ABI_VERSION;
        w_i8.codec_id = c_i8r; w_i8.n_rows = N; w_i8.k_cols = K; w_i8.data_ptr = d_i8; w_i8.scales_ptr = d_i8sc;
        rd.src_codec_id = cid_fp32; rd.dst_codec_id = c_f8; rd.flags = CG_REQUANT_INLINE_STATS | CG_REQUANT_ALLOW_LOSSY;
        assert(cg_requant_slab(ctx, &rd, &src, &w_f8, NULL, 0, N, d_scr, ws.scratch_bytes * 2u, &st, stream) == CG_ERR_OK);
        rd.src_codec_id = c_f8; rd.dst_codec_id = c_i8r; rd.flags = CG_REQUANT_INLINE_STATS | CG_REQUANT_ALLOW_LOSSY;
        assert(cg_requant_slab(ctx, &rd, &w_f8, &w_i8, NULL, 0, N, d_scr, ws.scratch_bytes * 2u, &st, stream) == CG_ERR_OK);
        assert(st.cos_sim > 0.999f);

        cg_runtime_free(ctx, d_scr); cg_runtime_free(ctx, d_i8sc); cg_runtime_free(ctx, d_i8);
        cg_runtime_free(ctx, d_f8sc); cg_runtime_free(ctx, d_f8); cg_runtime_free(ctx, d_i7aux);
        cg_runtime_free(ctx, d_i7sc); cg_runtime_free(ctx, d_i7); cg_runtime_free(ctx, d_aux);
        cg_runtime_free(ctx, d_i4sc); cg_runtime_free(ctx, d_i4);
    }

    /* Part C (BUG-6.4): End-to-end SVD Requant using exact cg_weight_layout_bytes -> dump for probe_inf */
    {
        const int32_t SN = 128, SK = 512, SR = 16;
        float* h_w = (float*)malloc((size_t)SN * (size_t)SK * sizeof(float));
        assert(h_w != NULL);
        /* Low-rank + noise matrix so SVD captures strong orthonormal components */
        float* a_lr = (float*)malloc((size_t)SN * (size_t)SR * sizeof(float));
        float* b_lr = (float*)malloc((size_t)SR * (size_t)SK * sizeof(float));
        for (int i = 0; i < SN * SR; ++i) a_lr[i] = rand_unit(&rng) * 1.5f;
        for (int i = 0; i < SR * SK; ++i) b_lr[i] = rand_unit(&rng) * 0.4f;
        for (int r = 0; r < SN; ++r) {
            for (int c = 0; c < SK; ++c) {
                float s = rand_unit(&rng) * 0.15f;
                for (int j = 0; j < SR; ++j) s += a_lr[r * SR + j] * b_lr[j * SK + c];
                h_w[r * SK + c] = s;
            }
        }
        free(a_lr); free(b_lr);

        uint32_t c_i4 = cg_codec_from_name("int4_g128");
        CgWeightDesc sw_src, sw_dst;
        memset(&sw_src, 0, sizeof(sw_src)); memset(&sw_dst, 0, sizeof(sw_dst));
        sw_src.struct_size = (uint32_t)sizeof(sw_src); sw_src.abi_version = CG_CODEC_ABI_VERSION;
        sw_src.codec_id = cid_fp32; sw_src.n_rows = SN; sw_src.k_cols = SK;
        sw_dst.struct_size = (uint32_t)sizeof(sw_dst); sw_dst.abi_version = CG_CODEC_ABI_VERSION;
        sw_dst.codec_id = c_i4; sw_dst.n_rows = SN; sw_dst.k_cols = SK;
        sw_dst.group_size = 128; sw_dst.svd_rank = SR;

        CgWeightLayoutBytes lb;
        memset(&lb, 0, sizeof(lb)); lb.struct_size = (uint32_t)sizeof(lb); lb.abi_version = CG_CODEC_ABI_VERSION;
        assert(cg_weight_layout_bytes(&sw_dst, &lb) == CG_ERR_OK);
        assert(lb.svd_u_bytes == (uint64_t)SN * (uint64_t)SR);
        assert(lb.svd_v_bytes == (uint64_t)SK * (uint64_t)SR);

        uint64_t d_wsrc = 0u, d_wdst = 0u, d_wsc = 0u, d_u = 0u, d_v = 0u, d_usc = 0u, d_vsc = 0u;
        assert(cg_runtime_alloc(ctx, (uint64_t)SN * (uint64_t)SK * 4u, &d_wsrc) == 0);
        assert(cg_runtime_memcpy_h2d(ctx, d_wsrc, h_w, (uint64_t)SN * (uint64_t)SK * 4u) == 0);
        assert(cg_runtime_alloc(ctx, lb.data_bytes, &d_wdst) == 0);
        assert(cg_runtime_alloc(ctx, (uint64_t)SN * (uint64_t)(SK / 128) * 2u, &d_wsc) == 0);
        assert(cg_runtime_alloc(ctx, lb.svd_u_bytes, &d_u) == 0);
        assert(cg_runtime_alloc(ctx, lb.svd_v_bytes, &d_v) == 0);
        assert(cg_runtime_alloc(ctx, lb.svd_u_scales_bytes, &d_usc) == 0);
        assert(cg_runtime_alloc(ctx, lb.svd_v_scales_bytes, &d_vsc) == 0);
        sw_src.data_ptr = d_wsrc;
        sw_dst.data_ptr = d_wdst; sw_dst.scales_ptr = d_wsc;
        sw_dst.svd_u_ptr = d_u; sw_dst.svd_v_ptr = d_v;
        sw_dst.svd_u_scales_ptr = d_usc; sw_dst.svd_v_scales_ptr = d_vsc;

        CgRequantDesc rd;
        memset(&rd, 0, sizeof(rd));
        rd.struct_size = (uint32_t)sizeof(rd); rd.abi_version = CG_CODEC_ABI_VERSION;
        rd.src_codec_id = cid_fp32; rd.dst_codec_id = c_i4;
        rd.n_rows = SN; rd.k_cols = SK; rd.slab_rows = SN; rd.svd_rank = SR;
        rd.flags = CG_REQUANT_INLINE_STATS | CG_REQUANT_DATA_FREE_NO_HESSIAN | CG_REQUANT_ALLOW_LOSSY;
        CgRequantWorkspaceReq ws;
        memset(&ws, 0, sizeof(ws)); ws.struct_size = (uint32_t)sizeof(ws); ws.abi_version = CG_CODEC_ABI_VERSION;
        assert(cg_requant_workspace_bytes(ctx, &rd, &ws) == CG_ERR_OK);
        uint64_t d_scr = 0u, d_st = 0u;
        assert(cg_runtime_alloc(ctx, ws.scratch_bytes, &d_scr) == 0);
        assert(cg_runtime_alloc(ctx, ws.stats_scratch_bytes, &d_st) == 0);
        assert(cg_runtime_memset_zero(ctx, d_st, ws.stats_scratch_bytes) == 0);

        assert(cg_requant_stats_slab(ctx, &rd, &sw_src, 0, SN, d_st, ws.stats_scratch_bytes, stream) == CG_ERR_OK);
        assert(cg_requant_finalize_stats(ctx, &rd, d_st, ws.stats_scratch_bytes, &sw_dst, stream) == CG_ERR_OK);
        CgRequantStats st;
        memset(&st, 0, sizeof(st)); st.struct_size = (uint32_t)sizeof(st); st.abi_version = CG_CODEC_ABI_VERSION;
        assert(cg_requant_slab(ctx, &rd, &sw_src, &sw_dst, NULL, 0, SN, d_scr, ws.scratch_bytes, &st, stream) == CG_ERR_OK);
        assert(cg_runtime_stream_sync(ctx, stream) == 0);

        /* Verify V is orthonormal! */
        int8_t* h_v = (int8_t*)malloc(lb.svd_v_bytes);
        float* h_vsc = (float*)malloc(lb.svd_v_scales_bytes);
        int8_t* h_u = (int8_t*)malloc(lb.svd_u_bytes);
        float* h_usc = (float*)malloc(lb.svd_u_scales_bytes);
        uint8_t* h_i4 = (uint8_t*)malloc((size_t)SN * (size_t)(SK / 2));
        uint16_t* h_i4sc = (uint16_t*)malloc((size_t)SN * (size_t)(SK / 128) * 2u);
        assert(cg_runtime_memcpy_d2h(ctx, h_v, d_v, lb.svd_v_bytes) == 0);
        assert(cg_runtime_memcpy_d2h(ctx, h_vsc, d_vsc, lb.svd_v_scales_bytes) == 0);
        assert(cg_runtime_memcpy_d2h(ctx, h_u, d_u, lb.svd_u_bytes) == 0);
        assert(cg_runtime_memcpy_d2h(ctx, h_usc, d_usc, lb.svd_u_scales_bytes) == 0);
        assert(cg_runtime_memcpy_d2h(ctx, h_i4, d_wdst, (size_t)SN * (size_t)(SK / 2)) == 0);
        assert(cg_runtime_memcpy_d2h(ctx, h_i4sc, d_wsc, (size_t)SN * (size_t)(SK / 128) * 2u) == 0);

        double max_offdiag = 0.0;
        for (int i = 0; i < SR; ++i) {
            double n2 = 0.0;
            for (int c = 0; c < SK; ++c) {
                double vi = (double)h_v[i * SK + c] * (double)h_vsc[i];
                n2 += vi * vi;
            }
            assert(n2 > 0.90 && n2 < 1.10);
            for (int j = i + 1; j < SR; ++j) {
                double dot = 0.0;
                for (int c = 0; c < SK; ++c) {
                    dot += ((double)h_v[i * SK + c] * (double)h_vsc[i]) * ((double)h_v[j * SK + c] * (double)h_vsc[j]);
                }
                if (fabs(dot) > max_offdiag) max_offdiag = fabs(dot);
            }
        }
        if (max_offdiag >= 0.05) {
            fprintf(stderr, "FAIL SVD V not orthonormal: max_offdiag=%.6f\n", max_offdiag);
            return 3;
        }

        char pbuf[512];
        snprintf(pbuf, sizeof(pbuf), "%s/w_ref.bin", dump_dir); write_bin(pbuf, h_w, (size_t)SN * (size_t)SK * 4u);
        snprintf(pbuf, sizeof(pbuf), "%s/w_i4.bin", dump_dir);  write_bin(pbuf, h_i4, (size_t)SN * (size_t)(SK / 2));
        snprintf(pbuf, sizeof(pbuf), "%s/w_sc.bin", dump_dir);  write_bin(pbuf, h_i4sc, (size_t)SN * (size_t)(SK / 128) * 2u);
        snprintf(pbuf, sizeof(pbuf), "%s/svd_u.bin", dump_dir); write_bin(pbuf, h_u, (size_t)SN * (size_t)SR);
        snprintf(pbuf, sizeof(pbuf), "%s/svd_usc.bin", dump_dir); write_bin(pbuf, h_usc, (size_t)SN * 4u);
        snprintf(pbuf, sizeof(pbuf), "%s/svd_v.bin", dump_dir); write_bin(pbuf, h_v, (size_t)SR * (size_t)SK);
        snprintf(pbuf, sizeof(pbuf), "%s/svd_vsc.bin", dump_dir); write_bin(pbuf, h_vsc, (size_t)SR * 4u);

        free(h_w); free(h_v); free(h_vsc); free(h_u); free(h_usc); free(h_i4); free(h_i4sc);
        cg_runtime_free(ctx, d_st); cg_runtime_free(ctx, d_scr);
        cg_runtime_free(ctx, d_vsc); cg_runtime_free(ctx, d_usc);
        cg_runtime_free(ctx, d_v); cg_runtime_free(ctx, d_u);
        cg_runtime_free(ctx, d_wsc); cg_runtime_free(ctx, d_wdst); cg_runtime_free(ctx, d_wsrc);
    }

    /* Part D (Audit #7): lossless repack 150->149, 2-slab idemp 23->23, idemp 20/100(planar)/211, peel 211->20 w/ aux */
    {
        uint64_t d_scr = 0u;
        assert(cg_runtime_alloc(ctx, 4u * 1024u * 1024u, &d_scr) == 0);
        uint64_t d_a = 0u, d_asc = 0u, d_aaux = 0u, d_b = 0u, d_bsc = 0u, d_baux = 0u;
        assert(cg_runtime_alloc(ctx, (uint64_t)N * (uint64_t)K * 2u, &d_a) == 0);
        assert(cg_runtime_alloc(ctx, g32 * 4u, &d_asc) == 0);
        assert(cg_runtime_alloc(ctx, (uint64_t)N * (uint64_t)(K / 2), &d_aaux) == 0);
        assert(cg_runtime_alloc(ctx, (uint64_t)N * (uint64_t)K * 2u, &d_b) == 0);
        assert(cg_runtime_alloc(ctx, g32 * 4u, &d_bsc) == 0);
        assert(cg_runtime_alloc(ctx, (uint64_t)N * (uint64_t)(K / 2), &d_baux) == 0);

        CgWeightDesc w_f32; memset(&w_f32, 0, sizeof(w_f32));
        w_f32.struct_size = (uint32_t)sizeof(w_f32); w_f32.abi_version = CG_CODEC_ABI_VERSION;
        w_f32.codec_id = cid_fp32; w_f32.n_rows = N; w_f32.k_cols = K; w_f32.data_ptr = d_src;

        /* D1: plain8_g512 (150) -> plain8_g32 (149) exact lossless repack */
        uint32_t c150 = cg_codec_from_name("plain8_g512"), c149 = cg_codec_from_name("plain8_g32");
        CgWeightDesc w150 = w_f32, w149 = w_f32;
        w150.codec_id = c150; w150.data_ptr = d_a; w150.scales_ptr = d_asc;
        w149.codec_id = c149; w149.data_ptr = d_b; w149.scales_ptr = d_bsc;
        CgRequantDesc rd; memset(&rd, 0, sizeof(rd));
        rd.struct_size = (uint32_t)sizeof(rd); rd.abi_version = CG_CODEC_ABI_VERSION;
        rd.src_codec_id = cid_fp32; rd.dst_codec_id = c150; rd.n_rows = N; rd.k_cols = K; rd.slab_rows = N;
        rd.flags = CG_REQUANT_DATA_FREE_NO_HESSIAN | CG_REQUANT_ALLOW_LOSSY;
        assert(cg_requant_slab(ctx, &rd, &w_f32, &w150, NULL, 0, N, d_scr, 4u << 20, NULL, stream) == CG_ERR_OK);
        assert(cg_runtime_memset_zero(ctx, d_bsc, g32 * 4u) == 0);
        rd.src_codec_id = c150; rd.dst_codec_id = c149; rd.flags = CG_REQUANT_DATA_FREE_NO_HESSIAN | CG_REQUANT_INLINE_STATS;
        CgRequantStats st; memset(&st, 0, sizeof(st)); st.struct_size = (uint32_t)sizeof(st); st.abi_version = CG_CODEC_ABI_VERSION;
        assert(cg_requant_slab(ctx, &rd, &w150, &w149, NULL, 0, N, d_scr, 4u << 20, &st, stream) == CG_ERR_OK);
        if (!(st.cos_sim >= 0.99999f && st.sqnr_db >= 100.0f)) { fprintf(stderr, "FAIL D1 150->149 cos=%.6f sqnr=%.2f\n", st.cos_sim, st.sqnr_db); return 31; }

        /* D2: 4-slab streaming idempotent bf16_tca_tbe (23) -> 23 */
        uint32_t c23 = cg_codec_from_name("bf16_tca_tbe");
        CgWeightDesc w23a = w_f32, w23b = w_f32;
        w23a.codec_id = c23; w23a.data_ptr = d_a;
        w23b.codec_id = c23; w23b.data_ptr = d_b;
        rd.src_codec_id = cid_fp32; rd.dst_codec_id = c23; rd.slab_rows = 16; rd.flags = CG_REQUANT_DATA_FREE_NO_HESSIAN | CG_REQUANT_ALLOW_LOSSY;
        for (int off = 0; off < N; off += 16) {
            int32_t prc = cg_requant_slab(ctx, &rd, &w_f32, &w23a, NULL, off, 16, d_scr, 4u << 20, NULL, stream);
            if (prc != CG_ERR_OK) { fprintf(stderr, "FAIL D2 prep off=%d rc=%d err=%s\n", off, prc, cg_last_error_str(ctx)); return 32; }
        }
        assert(cg_runtime_stream_sync(ctx, stream) == 0);
        assert(cg_runtime_memset_zero(ctx, d_b, (uint64_t)N * (uint64_t)K * 2u) == 0);
        rd.src_codec_id = c23; rd.dst_codec_id = c23; rd.flags = CG_REQUANT_DATA_FREE_NO_HESSIAN | CG_REQUANT_INLINE_STATS;
        for (int off = 0; off < N; off += 16) {
            int32_t drc = cg_requant_slab(ctx, &rd, &w23a, &w23b, NULL, off, 16, d_scr, 4u << 20, &st, stream);
            if (drc != CG_ERR_OK) { fprintf(stderr, "FAIL D2 23->23 off=%d rc=%d err=%s\n", off, drc, cg_last_error_str(ctx)); return 32; }
            if (!(st.cos_sim >= 0.99999f && st.sqnr_db >= 100.0f)) { fprintf(stderr, "FAIL D2 23->23 off=%d cos=%.6f sqnr=%.2f\n", off, st.cos_sim, st.sqnr_db); return 32; }
        }

        /* D3: idempotent asymmetric int4_g128 (20) -> 20 with PRESERVE_SCALE_ZP */
        uint32_t c20 = cg_codec_from_name("int4_g128");
        CgWeightDesc w20a = w_f32, w20b = w_f32;
        w20a.codec_id = c20; w20a.data_ptr = d_a; w20a.scales_ptr = d_asc; w20a.aux_ptr = d_aaux;
        w20b.codec_id = c20; w20b.data_ptr = d_b; w20b.scales_ptr = d_bsc; w20b.aux_ptr = d_baux;
        rd.src_codec_id = cid_fp32; rd.dst_codec_id = c20; rd.slab_rows = N;
        rd.flags = CG_REQUANT_DATA_FREE_NO_HESSIAN | CG_REQUANT_ALLOW_LOSSY | CG_REQUANT_PRESERVE_SCALE_ZP;
        assert(cg_requant_slab(ctx, &rd, &w_f32, &w20a, NULL, 0, N, d_scr, 4u << 20, NULL, stream) == CG_ERR_OK);
        assert(cg_runtime_memset_zero(ctx, d_bsc, g32 * 4u) == 0);
        assert(cg_runtime_memset_zero(ctx, d_baux, (uint64_t)N * (uint64_t)(K / 2)) == 0);
        rd.src_codec_id = c20; rd.dst_codec_id = c20;
        rd.flags = CG_REQUANT_DATA_FREE_NO_HESSIAN | CG_REQUANT_PRESERVE_SCALE_ZP | CG_REQUANT_INLINE_STATS;
        assert(cg_requant_slab(ctx, &rd, &w20a, &w20b, NULL, 0, N, d_scr, 4u << 20, &st, stream) == CG_ERR_OK);
        if (!(st.cos_sim >= 0.99999f && st.sqnr_db >= 100.0f)) { fprintf(stderr, "FAIL D3 20->20 cos=%.6f sqnr=%.2f\n", st.cos_sim, st.sqnr_db); return 33; }

        /* D4: exact-size planar q4_0 (100) -> 100 (proves 16B/blk, NOT 18B/blk OOB!) */
        uint32_t c100 = cg_codec_from_name("q4_0");
        uint64_t d_q4a = 0u, d_q4b = 0u, d_q4sa = 0u, d_q4sb = 0u;
        assert(cg_runtime_alloc(ctx, g32 * 16u, &d_q4a) == 0);
        assert(cg_runtime_alloc(ctx, g32 * 16u, &d_q4b) == 0);
        assert(cg_runtime_alloc(ctx, g32 * 2u, &d_q4sa) == 0);
        assert(cg_runtime_alloc(ctx, g32 * 2u, &d_q4sb) == 0);
        CgWeightDesc wq4a = w_f32, wq4b = w_f32;
        wq4a.codec_id = c100; wq4a.data_ptr = d_q4a; wq4a.scales_ptr = d_q4sa;
        wq4b.codec_id = c100; wq4b.data_ptr = d_q4b; wq4b.scales_ptr = d_q4sb;
        rd.src_codec_id = cid_fp32; rd.dst_codec_id = c100; rd.flags = CG_REQUANT_DATA_FREE_NO_HESSIAN | CG_REQUANT_ALLOW_LOSSY;
        assert(cg_requant_slab(ctx, &rd, &w_f32, &wq4a, NULL, 0, N, d_scr, 4u << 20, NULL, stream) == CG_ERR_OK);
        rd.src_codec_id = c100; rd.dst_codec_id = c100; rd.flags = CG_REQUANT_DATA_FREE_NO_HESSIAN | CG_REQUANT_INLINE_STATS;
        assert(cg_requant_slab(ctx, &rd, &wq4a, &wq4b, NULL, 0, N, d_scr, 4u << 20, &st, stream) == CG_ERR_OK);
        if (!(st.cos_sim >= 0.99999f && st.sqnr_db >= 100.0f)) { fprintf(stderr, "FAIL D4 planar q4_0->q4_0 cos=%.6f sqnr=%.2f\n", st.cos_sim, st.sqnr_db); return 34; }
        cg_runtime_free(ctx, d_q4sb); cg_runtime_free(ctx, d_q4sa); cg_runtime_free(ctx, d_q4b); cg_runtime_free(ctx, d_q4a);

        /* D5: idempotent int7_g128_peel (211) -> 211 (both lo2+lo1 planes) AND peel 211->20 with non-null aux (both flags) */
        uint32_t c211 = cg_codec_from_name("int7_g128_peel");
        CgWeightDesc w211a = w_f32, w211b = w_f32;
        w211a.codec_id = c211; w211a.data_ptr = d_a; w211a.scales_ptr = d_asc; w211a.aux_ptr = d_aaux;
        w211b.codec_id = c211; w211b.data_ptr = d_b; w211b.scales_ptr = d_bsc; w211b.aux_ptr = d_baux;
        rd.src_codec_id = cid_fp32; rd.dst_codec_id = c211; rd.flags = CG_REQUANT_DATA_FREE_NO_HESSIAN | CG_REQUANT_ALLOW_LOSSY;
        assert(cg_requant_slab(ctx, &rd, &w_f32, &w211a, NULL, 0, N, d_scr, 4u << 20, NULL, stream) == CG_ERR_OK);
        assert(cg_runtime_memset_zero(ctx, d_baux, (uint64_t)N * (uint64_t)(K / 2)) == 0);
        rd.src_codec_id = c211; rd.dst_codec_id = c211; rd.flags = CG_REQUANT_DATA_FREE_NO_HESSIAN | CG_REQUANT_INLINE_STATS;
        assert(cg_requant_slab(ctx, &rd, &w211a, &w211b, NULL, 0, N, d_scr, 4u << 20, &st, stream) == CG_ERR_OK);
        if (!(st.cos_sim >= 0.99999f && st.sqnr_db >= 100.0f)) { fprintf(stderr, "FAIL D5a 211->211 cos=%.6f sqnr=%.2f\n", st.cos_sim, st.sqnr_db); return 35; }
        /* Peel 211 -> 20 with non-null dst_aux_ptr WITHOUT PRESERVE_SCALE_ZP and WITH PRESERVE_SCALE_ZP */
        rd.src_codec_id = c211; rd.dst_codec_id = c20;
        rd.flags = CG_REQUANT_DATA_FREE_NO_HESSIAN | CG_REQUANT_INLINE_STATS;
        assert(cg_requant_slab(ctx, &rd, &w211a, &w20b, NULL, 0, N, d_scr, 4u << 20, &st, stream) == CG_ERR_OK);
        if (!(st.cos_sim >= 0.985f && st.sqnr_db >= 16.0f)) { fprintf(stderr, "FAIL D5b 211->20 (no preserve) cos=%.6f sqnr=%.2f\n", st.cos_sim, st.sqnr_db); return 36; }
        rd.flags = CG_REQUANT_DATA_FREE_NO_HESSIAN | CG_REQUANT_PRESERVE_SCALE_ZP | CG_REQUANT_INLINE_STATS;
        assert(cg_requant_slab(ctx, &rd, &w211a, &w20b, NULL, 0, N, d_scr, 4u << 20, &st, stream) == CG_ERR_OK);
        if (!(st.cos_sim >= 0.985f && st.sqnr_db >= 16.0f)) { fprintf(stderr, "FAIL D5c 211->20 (preserve) cos=%.6f sqnr=%.2f\n", st.cos_sim, st.sqnr_db); return 37; }

        cg_runtime_free(ctx, d_baux); cg_runtime_free(ctx, d_bsc); cg_runtime_free(ctx, d_b);
        cg_runtime_free(ctx, d_aaux); cg_runtime_free(ctx, d_asc); cg_runtime_free(ctx, d_a);
        cg_runtime_free(ctx, d_scr);
    }

    cg_runtime_free(ctx, d_src);
    free(h_src);
    cg_runtime_stream_destroy(ctx, stream);
    cg_runtime_close(ctx);
    printf("LIVE_REQUANT_23CODEC_SVD_OK\n");
    return 0;
}
