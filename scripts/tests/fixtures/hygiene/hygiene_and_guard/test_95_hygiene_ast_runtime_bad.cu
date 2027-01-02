#include <cstdint>

template <bool A, int kAlign>
__global__ void k_bad(float* mut_p, const float* __restrict__ ro_p, uint32_t* out, int n) {
    __shared__ alignas(kAlign) uint8_t s_sym[256];
    extern __shared__ uint8_t raw[];
    float* sm_bad = reinterpret_cast<float*>(
        ((reinterpret_cast<uintptr_t>(raw) + 1023u) & ~static_cast<uintptr_t>(1023u))
    );
    uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(s_sym));
    uint32_t sw = sa ^ 32u;
    uint32_t r0 = 0u;
    asm volatile("ldmatrix.sync.aligned.m8n8.x1.shared.b16 {%0}, [%1];" : "=r"(r0) : "r"(sw));
    if constexpr (A)
        for (int i = 0; i < 4; ++i) { out[i] = r0; }
#pragma unroll
    for (int i = 0; i < 4; ++i) out[i + 4] = __ldg(&mut_p[i]) + __ldg(&ro_p[i]);
    uint32_t h1 = 0x3c00u, h2 = 0x4000u;
    if (((h1 | h2) & 0x7c00u) == 0x7c00u) sm_bad[0] = 1.0f;
}

void host_bad(cudaStream_t st, cudaGraphExec_t ge, cudaGraph_t g, cudaGraphExecUpdateResultInfo* info) {
    void* p = nullptr;
    cudaMallocAsync(&p, 1024, st);
    cudaFree(p);
    cudaFuncSetAttribute(k_bad<false, 16>, cudaFuncAttributeMaxDynamicSharedMemorySize, 49152);
    cudaGraphExecUpdate(ge, g, info);
}
