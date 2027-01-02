#include <assert.h>
#include <cuda_runtime.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cg_pipeline_api.h"

#define CK(call) do { \
    cudaError_t err__ = (call); \
    if (err__ != cudaSuccess) { \
        fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err__)); \
        return 2; \
    } \
} while (0)

static uint64_t splitmix64(uint64_t* st) {
    uint64_t z = (*st += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static void check_buffer_planner(void) {
    CgModelGeom m;
    CgBatchGeom b;
    CgBufferPlan p;
    memset(&m, 0, sizeof(m));
    memset(&b, 0, sizeof(b));
    m.hidden_size = 4096;
    m.intermediate_size = 11008;
    m.vocab_size = 32000;
    m.n_q_heads = 32;
    m.n_kv_heads = 8;
    m.head_dim = 128;
    m.n_layers = 32;
    m.page_tokens = 32;
    m.max_pages_per_layer = 16;
    m.kv_page_bytes = 8192;
    m.resid_elem_bytes = 2;
    b.max_prefill_tokens = 512;
    b.max_decode_batch = 8;
    b.max_verify_tokens = 8;
    b.max_seq_len = 512;
    b.max_split_k = 4;
    b.max_split_kv = 8;
    assert(cg_plan_layer_buffers(&m, &b, &p) == 0);
    assert(p.valid == 1);
    assert(p.alignment_bytes >= 256u);
    assert((p.kv_pages_bytes_per_layer % p.alignment_bytes) == 0u);
    assert((p.scratch_ping_bytes % p.alignment_bytes) == 0u);
    assert((p.scratch_pong_bytes % p.alignment_bytes) == 0u);
    assert(p.scratch_ping_bytes == p.scratch_pong_bytes);
    uint64_t sum = p.scratch_ping_bytes + p.scratch_pong_bytes + p.act_q_bytes +
                   p.act_scale_bytes + p.splitk_part_bytes + p.splitkv_part_bytes + p.ring_bytes;
    assert(p.total_scratch_bytes == sum);

    /* Fail-closed checks: zero, negative, and u64 overflow geometry. */
    CgModelGeom bad = m;
    bad.hidden_size = 0;
    assert(cg_plan_layer_buffers(&bad, &b, &p) < 0 && p.valid == 0);
    bad = m;
    bad.kv_page_bytes = -4096;
    assert(cg_plan_layer_buffers(&bad, &b, &p) < 0 && p.valid == 0);
    bad = m;
    bad.n_kv_heads = INT_MAX;
    bad.max_pages_per_layer = INT_MAX;
    bad.kv_page_bytes = INT_MAX;
    assert(cg_plan_layer_buffers(&bad, &b, &p) < 0 && p.valid == 0);
    CgBatchGeom badb = b;
    badb.max_split_kv = -1;
    assert(cg_plan_layer_buffers(&m, &badb, &p) < 0 && p.valid == 0);
    badb = b;
    badb.max_seq_len = 0;
    assert(cg_plan_layer_buffers(&m, &badb, &p) < 0 && p.valid == 0);
}

int main(int argc, char** argv) {
    assert(argc >= 2);
    const char* bundle_dir = argv[1];
    check_buffer_planner();

    CgRuntimeCtx* ctx = NULL;
    assert(cg_runtime_open(0, bundle_dir, NULL, &ctx) == 0 && ctx != NULL);

    /* 1. Verify typed cg_launch_proj_s8 (M=32, N=64, K=32, all 1s -> 32.0f). */
    {
        const int32_t m = 32, n = 64, k = 32;
        int8_t hx[32 * 32], hw[64 * 32];
        float hsa[32], hsb[64], hc[32 * 64];
        memset(hx, 1, sizeof(hx));
        memset(hw, 1, sizeof(hw));
        for (int i = 0; i < m; ++i) hsa[i] = 1.0f;
        for (int i = 0; i < n; ++i) hsb[i] = 1.0f;
        int8_t *dx = NULL, *dw = NULL;
        float *dsa = NULL, *dsb = NULL, *dc = NULL;
        CK(cudaMalloc(&dx, sizeof(hx)));
        CK(cudaMalloc(&dw, sizeof(hw)));
        CK(cudaMalloc(&dsa, sizeof(hsa)));
        CK(cudaMalloc(&dsb, sizeof(hsb)));
        CK(cudaMalloc(&dc, sizeof(hc)));
        CK(cudaMemcpy(dx, hx, sizeof(hx), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dw, hw, sizeof(hw), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dsa, hsa, sizeof(hsa), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(dsb, hsb, sizeof(hsb), cudaMemcpyHostToDevice));
        CK(cudaMemset(dc, 0, sizeof(hc)));
        CgArgs_proj_s8 pa;
        memset(&pa, 0, sizeof(pa));
        pa.x_i8 = (uint64_t)dx;
        pa.w_i8 = (uint64_t)dw;
        pa.scale_a = (uint64_t)dsa;
        pa.row_scales = (uint64_t)dsb;
        pa.d_c = (uint64_t)dc;
        pa.m_dim = m;
        pa.n_dim = n;
        pa.k_dim = k;
        assert(cg_launch_proj_s8(ctx, NULL, 1u, 1u, 1u, 0u, NULL, &pa) == 0);
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(hc, dc, sizeof(hc), cudaMemcpyDeviceToHost));
        for (int i = 0; i < m * n; ++i) {
            if (hc[i] != 32.0f) {
                fprintf(stderr, "BAD proj_s8 hc[%d]=%f\n", i, hc[i]);
                return 3;
            }
        }
        CK(cudaFree(dc)); CK(cudaFree(dsb)); CK(cudaFree(dsa)); CK(cudaFree(dw)); CK(cudaFree(dx));
    }

    /* 2. Populate paged_4k KV with non-identity reversed block_tables and test CUDA Graph capture of cg_exec_layer_decode. */
    const int n_q = 8, n_kv = 2, hd = 128, ptok = 32, seq_len = 512, max_pages = 16, n_splits = 4;
    const int page_bytes = 8192;
    const size_t kv_words = (size_t)n_kv * (size_t)max_pages * (size_t)(page_bytes / 4);
    const size_t vec_w = (size_t)(hd / 4);
    const size_t in_w = (size_t)seq_len * (size_t)n_kv * vec_w;
    const size_t in_sc = (size_t)seq_len * (size_t)n_kv;
    const size_t q_w = (size_t)n_q * vec_w;
    const size_t q_sc_n = (size_t)n_q;

    uint32_t* h_k = (uint32_t*)malloc(in_w * 4);
    uint32_t* h_v = (uint32_t*)malloc(in_w * 4);
    uint16_t* h_ksc = (uint16_t*)malloc(in_sc * 2);
    uint16_t* h_vsc = (uint16_t*)malloc(in_sc * 2);
    uint32_t* h_q = (uint32_t*)malloc(q_w * 4);
    uint16_t* h_qsc = (uint16_t*)malloc(q_sc_n * 2);
    float* h_gam = (float*)malloc((size_t)hd * 4);
    float* h_kmean = (float*)calloc((size_t)n_kv * (size_t)hd, 4);
    int32_t* h_pos = (int32_t*)malloc((size_t)seq_len * 4);
    int32_t* h_slot = (int32_t*)malloc((size_t)seq_len * 4);
    int32_t* h_bt = (int32_t*)malloc((size_t)n_kv * (size_t)max_pages * 4);
    assert(h_k && h_v && h_ksc && h_vsc && h_q && h_qsc && h_gam && h_kmean && h_pos && h_slot && h_bt);

    uint64_t rng = 0x123456789ABCDEFULL;
    for (size_t i = 0; i < in_w; ++i) {
        h_k[i] = (uint32_t)(splitmix64(&rng) & 0x3F3F3F3Fu);
        h_v[i] = (uint32_t)(splitmix64(&rng) & 0x3F3F3F3Fu);
    }
    for (size_t i = 0; i < in_sc; ++i) { h_ksc[i] = 0x3F80u; h_vsc[i] = 0x3F80u; }
    for (size_t i = 0; i < q_w; ++i) h_q[i] = (uint32_t)(splitmix64(&rng) & 0x3F3F3F3Fu);
    for (size_t i = 0; i < q_sc_n; ++i) h_qsc[i] = 0x3F80u;
    for (int i = 0; i < hd; ++i) h_gam[i] = 1.0f;
    for (int t = 0; t < seq_len; ++t) { h_pos[t] = t; h_slot[t] = t; }
    for (int kh = 0; kh < n_kv; ++kh) {
        for (int lp = 0; lp < max_pages; ++lp) {
            h_bt[kh * max_pages + lp] = max_pages - 1 - lp;
        }
    }

    uint32_t *dk = NULL, *dv = NULL, *dkv = NULL, *dkb1 = NULL, *dq = NULL, *dping_q = NULL, *dpong_q = NULL;
    uint16_t *dksc = NULL, *dvsc = NULL, *dqsc = NULL, *dping_sc = NULL, *dpong_sc = NULL;
    float *dgam = NULL, *dkmean = NULL, *dpart_o = NULL, *dpart_m = NULL, *dpart_l = NULL;
    int32_t *dpos = NULL, *dslot = NULL, *dbt = NULL;

    CK(cudaMalloc(&dk, in_w * 4));
    CK(cudaMalloc(&dv, in_w * 4));
    CK(cudaMalloc(&dksc, in_sc * 2));
    CK(cudaMalloc(&dvsc, in_sc * 2));
    CK(cudaMalloc(&dgam, (size_t)hd * 4));
    CK(cudaMalloc(&dkmean, (size_t)n_kv * (size_t)hd * 4));
    CK(cudaMalloc(&dpos, (size_t)seq_len * 4));
    CK(cudaMalloc(&dslot, (size_t)seq_len * 4));
    CK(cudaMalloc(&dbt, (size_t)n_kv * (size_t)max_pages * 4));
    CK(cudaMalloc(&dkv, kv_words * 4));
    CK(cudaMalloc(&dkb1, (size_t)n_kv * (size_t)seq_len * (size_t)(hd / 32) * 4));
    CK(cudaMalloc(&dq, q_w * 4));
    CK(cudaMalloc(&dqsc, q_sc_n * 2));
    size_t part_rows = (size_t)n_splits * (size_t)n_q;
    CK(cudaMalloc(&dpart_o, part_rows * (size_t)hd * 4));
    CK(cudaMalloc(&dpart_m, part_rows * 4));
    CK(cudaMalloc(&dpart_l, part_rows * 4));
    CK(cudaMalloc(&dping_q, q_w * 4));
    CK(cudaMalloc(&dping_sc, 256));
    CK(cudaMalloc(&dpong_q, q_w * 4));
    CK(cudaMalloc(&dpong_sc, 256));

    CK(cudaMemcpy(dk, h_k, in_w * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dv, h_v, in_w * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dksc, h_ksc, in_sc * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dvsc, h_vsc, in_sc * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dgam, h_gam, (size_t)hd * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dkmean, h_kmean, (size_t)n_kv * (size_t)hd * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dpos, h_pos, (size_t)seq_len * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dslot, h_slot, (size_t)seq_len * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dbt, h_bt, (size_t)n_kv * (size_t)max_pages * 4, cudaMemcpyHostToDevice));
    CK(cudaMemset(dkv, 0, kv_words * 4));
    CK(cudaMemset(dkb1, 0, (size_t)n_kv * (size_t)seq_len * (size_t)(hd / 32) * 4));
    CK(cudaMemcpy(dq, h_q, q_w * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dqsc, h_qsc, q_sc_n * 2, cudaMemcpyHostToDevice));
    CK(cudaMemset(dpong_q, 0, q_w * 4));
    CK(cudaMemset(dpong_sc, 0, 256));

    CgLayerWeights lw;
    memset(&lw, 0, sizeof(lw));
    lw.qk_gamma_k = (uint64_t)dgam;
    lw.qk_gamma_v = (uint64_t)dgam;
    lw.k_mean = (uint64_t)dkmean;

    CgKvView kv;
    memset(&kv, 0, sizeof(kv));
    kv.kv_pages = (uint64_t)dkv;
    kv.k_b1 = (uint64_t)dkb1;
    kv.block_tables = (uint64_t)dbt;
    kv.slot_mapping = (uint64_t)dslot;
    kv.pos = (uint64_t)dpos;
    kv.max_pages = max_pages;
    kv.page_tokens = ptok;
    kv.rotary_dim = hd;

    CgLayerScratch sc;
    memset(&sc, 0, sizeof(sc));
    sc.ping_q = (uint64_t)dping_q;
    sc.ping_scales = (uint64_t)dping_sc;
    sc.pong_q = (uint64_t)dpong_q;
    sc.pong_scales = (uint64_t)dpong_sc;
    sc.k_in = (uint64_t)dk;
    sc.v_in = (uint64_t)dv;
    sc.k_scales_in = (uint64_t)dksc;
    sc.v_scales_in = (uint64_t)dvsc;
    sc.q_q = (uint64_t)dq;
    sc.q_scales_ue8m7 = (uint64_t)dqsc;
    sc.part_o = (uint64_t)dpart_o;
    sc.part_m = (uint64_t)dpart_m;
    sc.part_l = (uint64_t)dpart_l;

    CgStepDesc stp;
    memset(&stp, 0, sizeof(stp));
    stp.n_tokens = 1;
    stp.seq_len = seq_len;
    stp.hidden_size = n_q * hd;
    stp.intermediate_size = n_q * hd;
    stp.n_q_heads = n_q;
    stp.n_kv_heads = n_kv;
    stp.head_dim = hd;
    stp.batch_size = 1;
    stp.split_kv = n_splits;
    stp.eps = 1e-6f;
    stp.inv_sqrt_d = 1.0f / sqrtf((float)hd);
    stp.neg_two_log2_theta_over_d = -2.0 * log2(10000.0) / (double)hd;

    /* Fail-closed ping == pong check. */
    CgLayerScratch bad_sc = sc;
    bad_sc.pong_q = bad_sc.ping_q;
    assert(cg_exec_layer_decode(ctx, &lw, &kv, &bad_sc, &stp, NULL) < 0);

    /* Populate all 512 KV tokens first outside the graph. */
    {
        CgArgs_norm_qk_rope_kv qa;
        memset(&qa, 0, sizeof(qa));
        qa.k_q_in = (uint64_t)dk;
        qa.k_scales_in = (uint64_t)dksc;
        qa.v_q_in = (uint64_t)dv;
        qa.v_scales_in = (uint64_t)dvsc;
        qa.gamma_k = (uint64_t)dgam;
        qa.gamma_v = (uint64_t)dgam;
        qa.k_mean = (uint64_t)dkmean;
        qa.pos = (uint64_t)dpos;
        qa.slot_mapping = (uint64_t)dslot;
        qa.block_tables = (uint64_t)dbt;
        qa.k_b1 = (uint64_t)dkb1;
        qa.kv_pages = (uint64_t)dkv;
        qa.n_rows = seq_len;
        qa.n_kv_heads = n_kv;
        qa.seq_len = seq_len;
        qa.max_pages = max_pages;
        qa.rotary_dim = hd;
        qa.eps = 1e-6f;
        qa.neg_two_log2_theta_over_d = stp.neg_two_log2_theta_over_d;
        assert(cg_launch_norm_qk_rope_kv(ctx, NULL, (uint32_t)seq_len, (uint32_t)n_kv, 1u, 0u, NULL, &qa) == 0);
        CK(cudaDeviceSynchronize());
    }

    cudaStream_t stream = NULL;
    CK(cudaStreamCreate(&stream));

    uint32_t* h_direct = (uint32_t*)malloc(q_w * 4);
    uint16_t* h_direct_sc = (uint16_t*)malloc(q_sc_n * 2);
    uint32_t* h_g1 = (uint32_t*)malloc(q_w * 4);
    uint16_t* h_g1_sc = (uint16_t*)malloc(q_sc_n * 2);
    uint32_t* h_g2 = (uint32_t*)malloc(q_w * 4);
    uint16_t* h_g2_sc = (uint16_t*)malloc(q_sc_n * 2);
    assert(h_direct && h_direct_sc && h_g1 && h_g1_sc && h_g2 && h_g2_sc);

    /* Direct launch baseline. */
    assert(cg_exec_layer_decode(ctx, &lw, &kv, &sc, &stp, (void*)stream) == 0);
    CK(cudaStreamSynchronize(stream));
    CK(cudaMemcpy(h_direct, dpong_q, q_w * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_direct_sc, dpong_sc, q_sc_n * 2, cudaMemcpyDeviceToHost));

    int nonzero_q = 0, nonzero_sc = 0;
    for (size_t i = 0; i < q_w; ++i) nonzero_q += (h_direct[i] != 0u);
    for (size_t i = 0; i < q_sc_n; ++i) nonzero_sc += (h_direct_sc[i] != 0u);
    assert(nonzero_q > 0 && nonzero_sc > 0);

    /* Capture cg_exec_layer_decode into CUDA Graph and launch twice. */
    cudaGraph_t graph = NULL;
    cudaGraphExec_t exec = NULL;
    CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    assert(cg_exec_layer_decode(ctx, &lw, &kv, &sc, &stp, (void*)stream) == 0);
    CK(cudaStreamEndCapture(stream, &graph));
    CK(cudaGraphInstantiate(&exec, graph, NULL, NULL, 0));

    CK(cudaMemsetAsync(dpong_q, 0, q_w * 4, stream));
    CK(cudaMemsetAsync(dpong_sc, 0, 256, stream));
    CK(cudaGraphLaunch(exec, stream));
    CK(cudaStreamSynchronize(stream));
    CK(cudaMemcpy(h_g1, dpong_q, q_w * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_g1_sc, dpong_sc, q_sc_n * 2, cudaMemcpyDeviceToHost));

    CK(cudaMemsetAsync(dpong_q, 0, q_w * 4, stream));
    CK(cudaMemsetAsync(dpong_sc, 0, 256, stream));
    CK(cudaGraphLaunch(exec, stream));
    CK(cudaStreamSynchronize(stream));
    CK(cudaMemcpy(h_g2, dpong_q, q_w * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_g2_sc, dpong_sc, q_sc_n * 2, cudaMemcpyDeviceToHost));

    assert(memcmp(h_direct, h_g1, q_w * 4) == 0);
    assert(memcmp(h_direct_sc, h_g1_sc, q_sc_n * 2) == 0);
    assert(memcmp(h_g1, h_g2, q_w * 4) == 0);
    assert(memcmp(h_g1_sc, h_g2_sc, q_sc_n * 2) == 0);

    uint32_t out0 = h_direct[0];
    uint16_t sc0 = h_direct_sc[0];
    CK(cudaGraphExecDestroy(exec));
    CK(cudaGraphDestroy(graph));
    CK(cudaStreamDestroy(stream));
    free(h_direct); free(h_direct_sc); free(h_g1); free(h_g1_sc); free(h_g2); free(h_g2_sc);
    free(h_k); free(h_v); free(h_ksc); free(h_vsc); free(h_q); free(h_qsc);
    free(h_gam); free(h_kmean); free(h_pos); free(h_slot); free(h_bt);
    CK(cudaFree(dk)); CK(cudaFree(dv)); CK(cudaFree(dksc)); CK(cudaFree(dvsc));
    CK(cudaFree(dgam)); CK(cudaFree(dkmean)); CK(cudaFree(dpos)); CK(cudaFree(dslot)); CK(cudaFree(dbt));
    CK(cudaFree(dkv)); CK(cudaFree(dkb1)); CK(cudaFree(dq)); CK(cudaFree(dqsc));
    CK(cudaFree(dpart_o)); CK(cudaFree(dpart_m)); CK(cudaFree(dpart_l));
    CK(cudaFree(dping_q)); CK(cudaFree(dping_sc)); CK(cudaFree(dpong_q)); CK(cudaFree(dpong_sc));
    cg_runtime_close(ctx);
    printf("PIPELINE_GRAPH_C11: PASS nonzero_q=%d nonzero_sc=%d out0=0x%08x sc0=0x%04x\n",
           nonzero_q, nonzero_sc, out0, (unsigned int)sc0);
    return 0;
}
