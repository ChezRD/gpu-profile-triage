// Dynamic hardware ceiling calibration microbench (zero SKU hardcodes, zero #if __CUDA_ARCH__).
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define CK(call) do { \
    cudaError_t e__ = (call); \
    if (e__ != cudaSuccess) { \
        std::fprintf(stderr, "CAL_CUDA_ERR %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e__)); \
        return 2; \
    } \
} while (0)

__global__ void k_fill_nonzero(uint4* out, size_t n) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint64_t z = static_cast<uint64_t>(i) * 0x9E3779B97F4A7C15ULL + 0x123456789ABCDEFULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    uint32_t v = static_cast<uint32_t>(z ^ (z >> 31)) | 1u;
    out[i] = make_uint4(v, v ^ 0xA5A5A5A5u, v + 0x3C3C3C3Cu, v ^ 0x5A5A5A5Au);
}

__global__ void k_stream_copy(const uint4* __restrict__ src, uint4* __restrict__ dst, size_t n) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    for (; i < n; i += stride) {
        dst[i] = src[i];
    }
}

__global__ void k_stream_read(const uint4* __restrict__ src, uint4* __restrict__ sink, size_t n) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
    uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
    size_t stride4 = stride * 4u;
    for (; idx + stride * 3u < n; idx += stride4) {
        uint4 v0 = __ldg(src + idx);
        uint4 v1 = __ldg(src + idx + stride);
        uint4 v2 = __ldg(src + idx + stride * 2u);
        uint4 v3 = __ldg(src + idx + stride * 3u);
        a0 ^= (v0.x ^ v1.x) ^ (v2.x ^ v3.x);
        a1 ^= (v0.y ^ v1.y) ^ (v2.y ^ v3.y);
        a2 ^= (v0.z ^ v1.z) ^ (v2.z ^ v3.z);
        a3 ^= (v0.w ^ v1.w) ^ (v2.w ^ v3.w);
    }
    for (; idx < n; idx += stride) {
        uint4 v = __ldg(src + idx);
        a0 ^= v.x;
        a1 ^= v.y;
        a2 ^= v.z;
        a3 ^= v.w;
    }
    a0 ^= __shfl_xor_sync(0xffffffffu, a0, 16);
    a1 ^= __shfl_xor_sync(0xffffffffu, a1, 16);
    a2 ^= __shfl_xor_sync(0xffffffffu, a2, 16);
    a3 ^= __shfl_xor_sync(0xffffffffu, a3, 16);
    if ((threadIdx.x & 31) == 0 && (threadIdx.x >> 5) == 0) {
        sink[blockIdx.x] = make_uint4(a0, a1, a2, a3);
    }
}

__global__ void k_peak_fp32(float* out, int iters) {
    float x = static_cast<float>((threadIdx.x & 31) + 1) * 0.001f;
    float y = 1.0001f;
    float a0 = x, a1 = x + 0.1f, a2 = x + 0.2f, a3 = x + 0.3f;
    for (int i = 0; i < iters; ++i) {
        #pragma unroll 8
        for (int j = 0; j < 8; ++j) {
            a0 = fmaf(a0, y, x);
            a1 = fmaf(a1, y, x);
            a2 = fmaf(a2, y, x);
            a3 = fmaf(a3, y, x);
        }
    }
    if ((threadIdx.x & 31) == 0) out[blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)] = a0 + a1 + a2 + a3;
}

#if CG_CAL_HAS_IMMA_S8
template <bool IsS4>
__device__ __forceinline__ void cal_imma_loop(int32_t* out, int iters, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    int32_t d0[4] = {0, 0, 0, 0}, d1[4] = {0, 0, 0, 0}, d2[4] = {0, 0, 0, 0}, d3[4] = {0, 0, 0, 0};
    auto step = [&](int32_t d[4], uint32_t x0, uint32_t x1, uint32_t x2, uint32_t x3, uint32_t y0, uint32_t y1) {
        if constexpr (IsS4) {
            asm volatile("mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                         : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]) : "r"(x0), "r"(x1), "r"(x2), "r"(x3), "r"(y0), "r"(y1));
        } else {
            asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                         : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]) : "r"(x0), "r"(x1), "r"(x2), "r"(x3), "r"(y0), "r"(y1));
        }
    };
    for (int i = 0; i < iters; ++i) {
        step(d0, a0, a1, a2, a3, b0, b1);
        step(d1, a1, a2, a3, a0, b0, b1);
        step(d2, a2, a3, a0, a1, b1, b0);
        step(d3, a3, a0, a1, a2, b1, b0);
    }
    if ((threadIdx.x & 31) == 0) out[blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)] = d0[0] + d1[0] + d2[0] + d3[0];
}

__global__ void k_peak_imma_s8(int32_t* out, int iters) {
    uint32_t a0 = 0x01020304u + (threadIdx.x & 7u), a1 = 0x02010403u, a2 = 0x03040102u, a3 = 0x04030201u;
    uint32_t b0 = 0x01010101u + (threadIdx.x & 3u), b1 = 0x02020202u;
    cal_imma_loop<false>(out, iters, a0, a1, a2, a3, b0, b1);
}
#endif

#if CG_CAL_HAS_IMMA_S4
__global__ void k_peak_imma_s4(int32_t* out, int iters) {
    uint32_t a0 = 0x12341234u + (threadIdx.x & 7u), a1 = 0x23412341u, a2 = 0x34123412u, a3 = 0x41234123u;
    uint32_t b0 = 0x11111111u + (threadIdx.x & 3u), b1 = 0x22222222u;
    cal_imma_loop<true>(out, iters, a0, a1, a2, a3, b0, b1);
}
#endif

#if CG_CAL_HAS_QMMA_FP8
__global__ void k_peak_fp8(uint32_t* out, int iters) {
    uint32_t a0 = 0x38383838u, a1 = 0x38383838u, a2 = 0x38383838u, a3 = 0x38383838u;
    uint32_t b0 = 0x38383838u, b1 = 0x38383838u;
    uint32_t d0[2] = {0u, 0u}, d1[2] = {0u, 0u}, d2[2] = {0u, 0u}, d3[2] = {0u, 0u};
    for (int i = 0; i < iters; ++i) {
        asm volatile("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
                     : "+r"(d0[0]), "+r"(d0[1]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        asm volatile("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
                     : "+r"(d1[0]), "+r"(d1[1]) : "r"(a1), "r"(a2), "r"(a3), "r"(a0), "r"(b0), "r"(b1));
        asm volatile("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
                     : "+r"(d2[0]), "+r"(d2[1]) : "r"(a2), "r"(a3), "r"(a0), "r"(a1), "r"(b1), "r"(b0));
        asm volatile("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
                     : "+r"(d3[0]), "+r"(d3[1]) : "r"(a3), "r"(a0), "r"(a1), "r"(a2), "r"(b1), "r"(b0));
    }
    if ((threadIdx.x & 31) == 0) out[blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)] = d0[0] + d1[0] + d2[0] + d3[0];
}
#endif

static float measure_median_ms(cudaEvent_t e0, cudaEvent_t e1, int reps, void (*launch)(void*), void* ctx) {
    launch(ctx);
    launch(ctx);
    cudaDeviceSynchronize();
    std::vector<float> ts;
    ts.reserve(reps);
    for (int r = 0; r < reps; ++r) {
        cudaEventRecord(e0);
        launch(ctx);
        cudaEventRecord(e1);
        cudaEventSynchronize(e1);
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, e0, e1);
        ts.push_back(ms);
    }
    std::sort(ts.begin(), ts.end());
    return ts[ts.size() / 2u];
}

struct CopyCtx { const uint4* src; uint4* dst; size_t n; int grid; int blk; };
struct CompCtx { void* out; int grid; int blk; int iters; };

static void run_copy(void* p) { auto* c = static_cast<CopyCtx*>(p); k_stream_copy<<<c->grid, c->blk>>>(c->src, c->dst, c->n); }
static void run_read(void* p) { auto* c = static_cast<CopyCtx*>(p); k_stream_read<<<c->grid, c->blk>>>(c->src, c->dst, c->n); }
static void run_fp32(void* p) { auto* c = static_cast<CompCtx*>(p); k_peak_fp32<<<c->grid, c->blk>>>(static_cast<float*>(c->out), c->iters); }
#if CG_CAL_HAS_IMMA_S8
static void run_s8(void* p) { auto* c = static_cast<CompCtx*>(p); k_peak_imma_s8<<<c->grid, c->blk>>>(static_cast<int32_t*>(c->out), c->iters); }
#endif
#if CG_CAL_HAS_IMMA_S4
static void run_s4(void* p) { auto* c = static_cast<CompCtx*>(p); k_peak_imma_s4<<<c->grid, c->blk>>>(static_cast<int32_t*>(c->out), c->iters); }
#endif
#if CG_CAL_HAS_QMMA_FP8
static void run_fp8(void* p) { auto* c = static_cast<CompCtx*>(p); k_peak_fp8<<<c->grid, c->blk>>>(static_cast<uint32_t*>(c->out), c->iters); }
#endif

int main(int argc, char** argv) {
    int dev = (argc >= 2) ? std::atoi(argv[1]) : 0;
    CK(cudaSetDevice(dev));
    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, dev));
    int sm_num = prop.major * 10 + prop.minor;
    int l2_bytes = prop.l2CacheSize > 0 ? prop.l2CacheSize : (4 * 1024 * 1024);
    size_t copy_bytes = static_cast<size_t>(l2_bytes) * 6u;
    if (copy_bytes < 128u * 1024u * 1024u) copy_bytes = 128u * 1024u * 1024u;
    size_t free_b = 0u, tot_b = 0u;
    CK(cudaMemGetInfo(&free_b, &tot_b));
    if (copy_bytes * 2u > free_b / 4u) copy_bytes = (free_b / 8u) & ~static_cast<size_t>(4095u);
    size_t n_vec = copy_bytes / sizeof(uint4);

    uint4 *d_src = nullptr, *d_dst = nullptr;
    CK(cudaMalloc(&d_src, n_vec * sizeof(uint4)));
    CK(cudaMalloc(&d_dst, n_vec * sizeof(uint4)));
    int fill_g = static_cast<int>((n_vec + 255u) / 256u);
    k_fill_nonzero<<<fill_g, 256>>>(d_src, n_vec);
    CK(cudaDeviceSynchronize());

    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));

    int c_grid = prop.multiProcessorCount * 16;
    CopyCtx cc{d_src, d_dst, n_vec, c_grid, 256};
    float ms_copy = measure_median_ms(e0, e1, 7, run_copy, &cc);
    double peak_dram_copy_gbs = (2.0 * static_cast<double>(n_vec * sizeof(uint4))) / (ms_copy * 1e6);
    float ms_read = measure_median_ms(e0, e1, 7, run_read, &cc);
    double peak_dram_read_gbs = static_cast<double>(n_vec * sizeof(uint4)) / (ms_read * 1e6);
    double peak_dram_gbs = (peak_dram_read_gbs > peak_dram_copy_gbs) ? peak_dram_read_gbs : peak_dram_copy_gbs;

    int t_grid = prop.multiProcessorCount * 4;
    int t_blk = 256;
    int n_warps = t_grid * (t_blk / 32);
    void* d_out = nullptr;
    CK(cudaMalloc(&d_out, static_cast<size_t>(n_warps) * 4u));

    int fp_iters = 2048;
    CompCtx fc{d_out, t_grid, t_blk, fp_iters};
    float ms_fp32 = measure_median_ms(e0, e1, 5, run_fp32, &fc);
    double fp32_ops = static_cast<double>(t_grid) * t_blk * fp_iters * 8.0 * 4.0 * 2.0;
    double peak_fp32_tflops = fp32_ops / (ms_fp32 * 1e9);

    double peak_s8 = 0.0, peak_s4 = 0.0, peak_fp8 = 0.0;
#if CG_CAL_HAS_IMMA_S8
    int s8_iters = 2048;
    CompCtx s8c{d_out, t_grid, t_blk, s8_iters};
    float ms_s8 = measure_median_ms(e0, e1, 5, run_s8, &s8c);
    peak_s8 = (static_cast<double>(n_warps) * s8_iters * 4.0 * 2.0 * 16.0 * 8.0 * 32.0) / (ms_s8 * 1e9);
#endif
#if CG_CAL_HAS_IMMA_S4
    int s4_iters = 2048;
    CompCtx s4c{d_out, t_grid, t_blk, s4_iters};
    float ms_s4 = measure_median_ms(e0, e1, 5, run_s4, &s4c);
    peak_s4 = (static_cast<double>(n_warps) * s4_iters * 4.0 * 2.0 * 16.0 * 8.0 * 64.0) / (ms_s4 * 1e9);
#endif
#if CG_CAL_HAS_QMMA_FP8
    int f8_iters = 2048;
    CompCtx f8c{d_out, t_grid, t_blk, f8_iters};
    float ms_f8 = measure_median_ms(e0, e1, 5, run_fp8, &f8c);
    peak_fp8 = (static_cast<double>(n_warps) * f8_iters * 4.0 * 2.0 * 16.0 * 8.0 * 32.0) / (ms_f8 * 1e9);
#endif

    CK(cudaFree(d_out));
    CK(cudaFree(d_dst));
    CK(cudaFree(d_src));
    CK(cudaEventDestroy(e0));
    CK(cudaEventDestroy(e1));

    std::printf(
        "HW_CALIBRATE_JSON: {\"device_name\":\"%s\",\"sm_num\":%d,\"sm_count\":%d,\"l2_bytes\":%d,"
        "\"copy_bytes\":%zu,\"peak_dram_gbs\":%.2f,\"peak_dram_read_gbs\":%.2f,\"peak_dram_copy_gbs\":%.2f,"
        "\"peak_fp32_tflops\":%.2f,\"peak_imma_s8_tops\":%.2f,\"peak_imma_s4_tops\":%.2f,\"peak_fp8_tops\":%.2f}\n",
        prop.name, sm_num, prop.multiProcessorCount, l2_bytes,
        n_vec * sizeof(uint4), peak_dram_gbs, peak_dram_read_gbs, peak_dram_copy_gbs,
        peak_fp32_tflops, peak_s8, peak_s4, peak_fp8
    );
    return 0;
}
