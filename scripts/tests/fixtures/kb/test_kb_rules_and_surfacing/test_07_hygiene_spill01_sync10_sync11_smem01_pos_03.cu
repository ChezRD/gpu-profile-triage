#include <stdint.h>
// OUTPARAM_ACC_OK(reason=cold_diagnostic_helper_verified_0_spills)
__device__ __noinline__ void helper_opt(const int* w, float acc[4][4]) {
    acc[0][0] += (float)w[threadIdx.x];
}
__global__ void k_opt_all(const int* w, float* out) {
    // SMEM_SHIFT_OK(reason=static_smem_is_exact_32b_multiple)
    __shared__ float static_red[8];
    extern __shared__ __align__(16) unsigned char raw[];
    int lane = threadIdx.x & 31;
    uint32_t sg = 0xFu << (lane & ~3u);
    float v = (float)w[threadIdx.x];
    // SUBGROUP_MASK_OK(reason=tail_only_partial_warp_kernel)
    v = fmaxf(v, __shfl_xor_sync(sg, v, 1));
    // BAR_SYNC_ALIGNED_OK(reason=converged_warps_proved_by_synccheck)
    asm volatile("bar.sync 1, 64;" ::: "memory");
    float acc[4][4] = {};
    helper_opt(w, acc);
    static_red[threadIdx.x & 7] = v;
    raw[threadIdx.x] = (unsigned char)acc[0][0];
    out[threadIdx.x] = static_red[0] + (float)raw[0];
}
