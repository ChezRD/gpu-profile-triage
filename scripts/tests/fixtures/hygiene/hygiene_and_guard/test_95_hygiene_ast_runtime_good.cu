#include <cstdint>

template <bool A, int kAlign>
__global__ void k_good(const float* __restrict__ ro_p, uint32_t* out) {
    static_assert(kAlign >= 64, "need 64B");
    __shared__ alignas(kAlign) uint8_t s_sym[256];
    extern __shared__ uint8_t raw[];
    uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(raw));
    uint32_t off = (1024u - (saddr & 1023u)) & 1023u;
    float* sm_ok = reinterpret_cast<float*>(raw + off);
    uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(s_sym));
    uint32_t sw = sa ^ 32u;
    uint32_t r0 = 0u;
    asm volatile("ldmatrix.sync.aligned.m8n8.x1.shared.b16 {%0}, [%1];" : "=r"(r0) : "r"(sw) : "memory");
    if constexpr (A) {
        for (int i = 0; i < 4; ++i) { out[i] = r0; }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) out[i + 4] = static_cast<uint32_t>(__ldg(&ro_p[i]));
    uint32_t packed = (0x4000u << 16) | 0x3c00u;
    if ((((packed & 0x7c007c00u) + 0x04000400u) & 0x80008000u) != 0u) sm_ok[0] = 1.0f;
}

void host_good(cudaStream_t st, cudaGraphExec_t& ge, int& geKind, int kind, cudaGraph_t g) {
    void* p = nullptr;
    cudaError_t e1 = cudaMallocAsync(&p, 1024, st);
    cudaError_t e2 = cudaFreeAsync(p, st);
    (void)e1; (void)e2;
    cudaFuncAttributes now{};
    if (cudaFuncGetAttributes(&now, (const void*)k_good<false, 64>) == cudaSuccess && now.maxDynamicSharedSizeBytes < 65536) {
        cudaError_t e3 = cudaFuncSetAttribute(k_good<false, 64>, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
        (void)e3;
    }
    cudaGraphExecUpdateResultInfo info{};
    if (ge && geKind != kind) { cudaGraphExecDestroy(ge); ge = nullptr; }
    geKind = kind;
    if (ge && cudaGraphExecUpdate(ge, g, &info) != cudaSuccess) { cudaGraphExecDestroy(ge); ge = nullptr; }
}
