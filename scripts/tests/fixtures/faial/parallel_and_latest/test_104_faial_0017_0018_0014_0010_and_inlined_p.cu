#include <cstdint>
#include <cuda_runtime.h>
struct RowCtx { int row; int off; };
__device__ __forceinline__ RowCtx make_ctx_var(int stride) {
    RowCtx r; r.row = blockIdx.x; r.off = blockIdx.x * stride + threadIdx.x; return r;
}
__device__ __forceinline__ RowCtx make_ctx_agg(int stride) {
    return RowCtx{static_cast<int>(blockIdx.x), static_cast<int>(blockIdx.x) * stride + static_cast<int>(threadIdx.x)};
}
__device__ __forceinline__ void helper_align(const float* __restrict__ a, float* __restrict__ b, unsigned int total) {
    unsigned int tid = blockIdx.x * blockDim.x + threadIdx.x;
    bool aligned_vec = ((total & 3u) == 0u) && (((reinterpret_cast<uintptr_t>(a) | reinterpret_cast<uintptr_t>(b)) & 15u) == 0u);
    if (aligned_vec) {
        if ((tid << 2) < total) { b[(tid << 2)] = a[(tid << 2)]; b[(tid << 2) + 1] = a[(tid << 2) + 1]; }
    } else {
        if (tid < total) { b[tid] = a[tid]; }
    }
}
__device__ __forceinline__ void helper_dm(const int* __restrict__ d_m_ptr, float* __restrict__ out, int m_dim) {
    __shared__ float s[64];
    const int eff_m = d_m_ptr ? min(m_dim, *d_m_ptr) : m_dim;
    const int m_base = static_cast<int>(blockIdx.y) * 64;
    if (d_m_ptr && m_base >= eff_m) { return; }
    s[threadIdx.x] = 1.0f;
    __syncthreads();
    out[threadIdx.x] = s[threadIdx.x ^ 1];
}
__global__ void k_0017_inlined(const float* __restrict__ a, float* __restrict__ b, unsigned int total) { helper_align(a, b, total); }
__global__ void k_0018_null(float* __restrict__ out, int m_dim) { helper_dm(nullptr, out, m_dim); }
__global__ void k_0018_real(const int* __restrict__ d_m_ptr, float* __restrict__ out, int m_dim) { helper_dm(d_m_ptr, out, m_dim); }
__global__ void k_0014_struct(float* __restrict__ out, int stride) {
    RowCtx a = make_ctx_var(stride); RowCtx b = make_ctx_agg(stride);
    out[a.off] = static_cast<float>(a.row); out[b.off] = static_cast<float>(b.row);
}
