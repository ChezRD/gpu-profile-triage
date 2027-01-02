#include <cstdint>

template <int kAlign>
__global__ void k_smem_sym_and_uintptr(float* out) {
    __shared__ alignas(kAlign) uint8_t s_sym[256];
    extern __shared__ uint8_t raw[];
    uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(s_sym)) ^ 32u;
    float* sm = reinterpret_cast<float*>(
        (reinterpret_cast<uintptr_t>(raw) + 1023u) & ~static_cast<uintptr_t>(1023u)
    );
    out[threadIdx.x] = sm[0] + static_cast<float>(sa);
}
