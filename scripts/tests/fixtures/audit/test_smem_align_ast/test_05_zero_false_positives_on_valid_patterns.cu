#include <cstdint>
#include <cuda_runtime.h>
__device__ __forceinline__ uint32_t smem_u32_addr(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x1.shared.b16 {%0}, [%1];" : "=r"(r0) : "r"(addr) : "memory");
}
template <int kAlign>
__global__ void k_all_clean(uint32_t* out, uint32_t r0) {
    static_assert(kAlign >= 64, "kAlign proven >= 64B");
    __shared__ alignas(64) uint4 s_ok64[2][64][4];
    __shared__ __align__(128) uint4 s_ok128[2][64][4];
    __shared__ alignas(kAlign) uint4 s_sym[2][64][4];
    __shared__ uint4 s_idx_xor[2][64][4];
    __shared__ uint4 s_small_mask[2][64][4];
    __shared__ uint4 s_hash[2][64][4];
    __shared__ uint4 s_comment[2][64][4];
    __shared__ uint4 s_optout[2][64][4]; // SMEM_ALIGN_OK(reason=verified_single_buffer)
    int row = (int)threadIdx.x & 63;
    int col = (int)threadIdx.x & 3;
    uint32_t a64 = smem_u32_addr(&s_ok64[0][row][col]);
    uint32_t a128 = smem_u32_addr(&s_ok128[0][row][col]);
    uint32_t asym = smem_u32_addr(&s_sym[0][row][col]);
    // Index-side XOR inside argument (NOT on byte address!)
    uint32_t aidx = smem_u32_addr(&s_idx_xor[0][row][col ^ ((row >> 1) & 3)]);
    // Mask < natural alignment (pow2_above(8) == 16 <= 16)
    uint32_t asmall = smem_u32_addr(&s_small_mask[0][row][col]);
    // Hash/checksum XOR with non-constant var or 0xFFFFFFFFu
    uint32_t ahash = smem_u32_addr(&s_hash[0][row][col]);
    uint32_t acc = r0;
    acc ^= ahash;
    acc ^= (ahash ^ 0xFFFFFFFFu);
    // Commented-out bitop must never fire: smem_u32_addr(&s_comment[0][0][0]) ^ 32u;
    uint32_t aopt = smem_u32_addr(&s_optout[0][row][col]);
    uint32_t v0, v1, v2, v3, v4, v5;
    ldmatrix_x4(v0, a64 ^ 32u);
    ldmatrix_x4(v1, a128 ^ 64u);
    ldmatrix_x4(v2, asym ^ 32u);
    ldmatrix_x4(v3, aidx);
    ldmatrix_x4(v4, asmall ^ 8u);
    ldmatrix_x4(v5, aopt ^ 32u);
    out[threadIdx.x] = v0 ^ v1 ^ v2 ^ v3 ^ v4 ^ v5 ^ acc ^ s_comment[0][0][0].x;
}
__global__ void k_extern_ok(uint32_t* out) {
    extern __shared__ uint4 s_dyn[];
    uint32_t sd = smem_u32_addr(&s_dyn[threadIdx.x & 63]);
    uint32_t v0;
    ldmatrix_x4(v0, sd ^ 32u);
    out[threadIdx.x] = v0;
}
__device__ __forceinline__ uint32_t non_wrapper_helper(const uint4* ptr, int a, int b) {
    uint32_t addr = smem_u32_addr(ptr);
    uint32_t v0;
    ldmatrix_x4(v0, addr);
    return v0 + (uint32_t)(a + b);
}
__global__ void k_non_wrapper_xor_ok(uint32_t* out) {
    __shared__ uint4 s_val[2][64][4];
    uint32_t val = non_wrapper_helper(&s_val[0][0][0], 1, 2);
    out[threadIdx.x] = val ^ 32u;
}
