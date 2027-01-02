#include <cuda_runtime.h>
#include <cstdint>
#include <cstring>
#include "cg_bundle_api.h"
#include "cg_ring_abi.h"

extern "C" int cg_test_launch_moe_ring_v1(const char* role, const char* sym) {
    CgMoeVramRingDesc h_desc;
    std::memset(&h_desc, 0, sizeof(h_desc));
    h_desc.abi_version = CG_RING_ABI_VERSION;
    h_desc.depth = 2u;
    h_desc.flags = 4u;

    CgMoeVramRingDesc* d_desc = nullptr;
    uint64_t* d_mbox = nullptr;
    int8_t* d_x = nullptr;
    int8_t* d_w = nullptr;
    int32_t* d_sexp = nullptr;
    int32_t* d_s2r = nullptr;
    int32_t* d_tres = nullptr;
    uint32_t* d_cstate = nullptr;
    uint64_t* d_clast = nullptr;
    float* d_sa = nullptr;
    float* d_ws = nullptr;
    float* d_rw = nullptr;
    float* d_out = nullptr;
    uint8_t* d_gt = nullptr;
    int32_t* d_t2p = nullptr;
    int32_t* d_ng = nullptr;
    int32_t* d_vic = nullptr;
    int32_t* d_pf = nullptr;
    uint32_t* d_flt = nullptr;

    const int n_slots = 1, top_k = 1, n_dim = 16, k_dim = 32;
    const int n_cache_slots = 2, num_anchor_slots = 0;
    const uint64_t expected_seq = 1ULL;
    const uint32_t poll_iters = 4u;

    if (cudaMalloc(&d_desc, sizeof(h_desc)) != cudaSuccess) return 10;
    if (cudaMalloc(&d_mbox, 2 * sizeof(uint64_t)) != cudaSuccess) return 11;
    if (cudaMalloc(&d_x, k_dim * sizeof(int8_t)) != cudaSuccess) return 12;
    if (cudaMalloc(&d_w, 2 * n_dim * k_dim * sizeof(int8_t)) != cudaSuccess) return 13;
    if (cudaMalloc(&d_sexp, 4 * sizeof(int32_t)) != cudaSuccess) return 14;
    if (cudaMalloc(&d_s2r, 4 * sizeof(int32_t)) != cudaSuccess) return 15;
    if (cudaMalloc(&d_tres, 4 * sizeof(int32_t)) != cudaSuccess) return 16;
    if (cudaMalloc(&d_cstate, 4 * sizeof(uint32_t)) != cudaSuccess) return 17;
    if (cudaMalloc(&d_clast, 4 * sizeof(uint64_t)) != cudaSuccess) return 18;
    if (cudaMalloc(&d_sa, 4 * sizeof(float)) != cudaSuccess) return 19;
    if (cudaMalloc(&d_ws, 2 * 16 * sizeof(float)) != cudaSuccess) return 20;
    if (cudaMalloc(&d_rw, 4 * sizeof(float)) != cudaSuccess) return 21;
    if (cudaMalloc(&d_out, 16 * sizeof(float)) != cudaSuccess) return 22;
    if (cudaMalloc(&d_gt, 1024) != cudaSuccess) return 23;
    if (cudaMalloc(&d_t2p, 4 * sizeof(int32_t)) != cudaSuccess) return 24;
    if (cudaMalloc(&d_ng, sizeof(int32_t)) != cudaSuccess) return 25;
    if (cudaMalloc(&d_vic, sizeof(int32_t)) != cudaSuccess) return 26;
    if (cudaMalloc(&d_pf, sizeof(int32_t)) != cudaSuccess) return 27;
    if (cudaMalloc(&d_flt, sizeof(uint32_t)) != cudaSuccess) return 28;

    cudaMemset(d_mbox, 0, 2 * sizeof(uint64_t));
    cudaMemset(d_x, 1, k_dim * sizeof(int8_t));
    cudaMemset(d_w, 1, 2 * n_dim * k_dim * sizeof(int8_t));
    cudaMemset(d_sexp, 0, 4 * sizeof(int32_t));
    cudaMemset(d_s2r, 0, 4 * sizeof(int32_t));
    cudaMemset(d_tres, 0, 4 * sizeof(int32_t));
    cudaMemset(d_cstate, 0, 4 * sizeof(uint32_t));
    cudaMemset(d_clast, 0, 4 * sizeof(uint64_t));
    cudaMemset(d_out, 0, 16 * sizeof(float));
    cudaMemset(d_gt, 0, 1024);
    cudaMemset(d_t2p, 0, 4 * sizeof(int32_t));
    cudaMemset(d_ng, 0, sizeof(int32_t));
    cudaMemset(d_vic, 0, sizeof(int32_t));
    cudaMemset(d_pf, 0, sizeof(int32_t));
    cudaMemset(d_flt, 0, sizeof(uint32_t));

    const uint64_t h_mbox[2] = {1ULL, 1ULL};
    const int32_t h_one = 1;
    const float h_sa = 1.0f;
    float h_ws[32];
    for (int i = 0; i < 32; ++i) h_ws[i] = 1.0f;
    const float h_rw = 1.0f;
    h_desc.vram_mailbox_dev_ptr = reinterpret_cast<uint64_t>(d_mbox);
    cudaMemcpy(d_desc, &h_desc, sizeof(h_desc), cudaMemcpyHostToDevice);
    cudaMemcpy(d_mbox, h_mbox, sizeof(h_mbox), cudaMemcpyHostToDevice);
    cudaMemcpy(d_tres, &h_one, sizeof(h_one), cudaMemcpyHostToDevice);
    cudaMemcpy(d_sa, &h_sa, sizeof(h_sa), cudaMemcpyHostToDevice);
    cudaMemcpy(d_ws, h_ws, sizeof(h_ws), cudaMemcpyHostToDevice);
    cudaMemcpy(d_rw, &h_rw, sizeof(h_rw), cudaMemcpyHostToDevice);

    void* kparams[] = {
        &d_desc, &d_mbox, &d_x, &d_w, &d_sexp, &d_s2r, &d_tres,
        &d_cstate, &d_clast, &d_sa, &d_ws, &d_rw, &d_out,
        &d_gt, &d_t2p, &d_ng, &d_vic, &d_pf, &d_flt,
        const_cast<int*>(&n_slots), const_cast<int*>(&top_k),
        const_cast<int*>(&n_dim), const_cast<int*>(&k_dim),
        const_cast<int*>(&n_cache_slots), const_cast<int*>(&num_anchor_slots),
        const_cast<uint64_t*>(&expected_seq), const_cast<uint32_t*>(&poll_iters)
    };
    const int32_t rc = cg_launch_role_checked(role, sym, 2u, 1u, 1u, 0u, nullptr, kparams);
    cudaError_t sync_err = cudaDeviceSynchronize();
    uint32_t h_flt = 99u;
    float h_out[16] = {0.0f};
    cudaMemcpy(&h_flt, d_flt, sizeof(h_flt), cudaMemcpyDeviceToHost);
    cudaMemcpy(&h_desc, d_desc, sizeof(h_desc), cudaMemcpyDeviceToHost);
    cudaMemcpy(h_out, d_out, sizeof(h_out), cudaMemcpyDeviceToHost);

    cudaFree(d_desc); cudaFree(d_mbox); cudaFree(d_x); cudaFree(d_w);
    cudaFree(d_sexp); cudaFree(d_s2r); cudaFree(d_tres); cudaFree(d_cstate);
    cudaFree(d_clast); cudaFree(d_sa); cudaFree(d_ws); cudaFree(d_rw);
    cudaFree(d_out); cudaFree(d_gt); cudaFree(d_t2p); cudaFree(d_ng);
    cudaFree(d_vic); cudaFree(d_pf); cudaFree(d_flt);

    if (rc != 0 || sync_err != cudaSuccess) return 30;
    if (h_flt != 0u) return 31;
    if (h_desc.slots[0].consumed_seq != expected_seq) return 32;
    if (h_out[0] != 32.0f) return 33;
    return 0;
}
