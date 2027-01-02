#include <cstdint>
#include <cuda_runtime.h>
__device__ __forceinline__ uint32_t smem_u32_addr(const void* p) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void cp_async_16(uint32_t dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src));
}
__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ int swz(int row, int col) { return col ^ ((row >> 1) & 3); }
__global__ void ok_3d_smem_xor32(const uint4* __restrict__ x, uint32_t* __restrict__ out, int n_steps) {
    __shared__ uint4 s_x[2][64][4];
    int tid = (int)threadIdx.x; int xr = tid >> 2, xc = tid & 3;
    cp_async_16(smem_u32_addr(&s_x[0][xr][swz(xr, xc)]), x + tid);
    __syncthreads();
    uint32_t acc = 0;
    for (int st = 0; st < n_steps; ++st) {
        int cur = st & 1, nxt = cur ^ 1;
        if (st + 1 < n_steps) cp_async_16(smem_u32_addr(&s_x[nxt][xr][swz(xr, xc)]), x + tid);
        int wid = tid >> 5, lane = tid & 31, mat = lane >> 3, lr = lane & 7;
        int row = (wid >> 2) * 32 + ((mat >> 1) << 3) + lr;
        uint32_t sx1 = smem_u32_addr(&s_x[cur][row + 16][swz(row + 16, mat & 1)]);
        uint32_t r0, r1, r2, r3;
        ldmatrix_x4(r0, r1, r2, r3, sx1 ^ 32u);
        acc ^= r0; __syncthreads();
    }
    out[tid] = acc;
}
__global__ void ok_2d_flat_smem_xor32(const uint4* __restrict__ x, uint32_t* __restrict__ out, int n_steps) {
    __shared__ uint4 s_x[2][512];
    int tid = (int)threadIdx.x; int xr = tid >> 2, xc = tid & 3;
    cp_async_16(smem_u32_addr(s_x[0] + xr * 4 + swz(xr, xc)), x + tid);
    __syncthreads();
    uint32_t acc = 0;
    for (int st = 0; st < n_steps; ++st) {
        int cur = st & 1, nxt = cur ^ 1;
        if (st + 1 < n_steps) cp_async_16(smem_u32_addr(s_x[nxt] + xr * 4 + swz(xr, xc)), x + tid);
        int wid = tid >> 5, lane = tid & 31, mat = lane >> 3, lr = lane & 7;
        int xr_base = (wid >> 2) * 64 + ((mat >> 1) << 3) + lr;
        for (int mp = 0; mp < 4; ++mp) {
            int row = xr_base + mp * 16;
            uint32_t sx = smem_u32_addr(s_x[cur] + row * 4 + swz(row, mat & 1));
            uint32_t r0, r1, r2, r3;
            ldmatrix_x4(r0, r1, r2, r3, sx ^ 32u);
            acc ^= r0;
        }
        __syncthreads();
    }
    out[tid] = acc;
}
__global__ void bad_unaligned_stride48_xor32(const uint4* __restrict__ x, uint32_t* __restrict__ out) {
    __shared__ uint4 s_x[2][4][3];
    int tid = (int)threadIdx.x;
    if (tid == 0) cp_async_16(smem_u32_addr(&s_x[0][0][1]), x);
    if (tid == 1) {
        uint32_t sx = smem_u32_addr(&s_x[0][1][0]);
        uint32_t r0, r1, r2, r3; ldmatrix_x4(r0, r1, r2, r3, sx ^ 32u); out[tid] = r0;
    }
}
__global__ void bad_unaligned_slot144_xor16(const uint4* __restrict__ x, uint32_t* __restrict__ out) {
    __shared__ uint4 s_x[2][3][3];
    int tid = (int)threadIdx.x;
    if (tid == 0) cp_async_16(smem_u32_addr(&s_x[0][2][2]), x);
    if (tid == 1) {
        uint32_t sx = smem_u32_addr(&s_x[1][0][0]);
        uint32_t r0, r1, r2, r3; ldmatrix_x4(r0, r1, r2, r3, sx ^ 16u); out[tid] = r0;
    }
}
__global__ void bad_cond_ptr_alias_stride48_xor32(const uint4* __restrict__ x, uint32_t* __restrict__ out) {
    __shared__ uint4 s_x[2][4][3];
    int tid = (int)threadIdx.x;
    if (tid == 0) cp_async_16(smem_u32_addr(&s_x[0][0][1]), x);
    if (tid == 1) {
        uint4* p = (tid == 1) ? s_x[0][1] : s_x[0][0];
        uint32_t sx = smem_u32_addr(p);
        uint32_t r0, r1, r2, r3; ldmatrix_x4(r0, r1, r2, r3, sx ^ 32u); out[tid] = r0;
    }
}
__global__ void bad_xor4096_cross_slot(const uint4* __restrict__ x, uint32_t* __restrict__ out) {
    __shared__ uint4 s_x[2][64][4];
    int tid = (int)threadIdx.x;
    if (tid == 0) cp_async_16(smem_u32_addr(&s_x[1][0][0]), x);
    if (tid == 1) {
        uint32_t sx = smem_u32_addr(&s_x[0][0][0]);
        uint32_t r0, r1, r2, r3; ldmatrix_x4(r0, r1, r2, r3, sx ^ 4096u); out[tid] = r0;
    }
}
struct TilePair { int tm; int tn; };
template <int kGroupM>
__device__ __forceinline__ TilePair uniform_swizzle(int grid_m, int grid_n) {
    if constexpr (kGroupM <= 1) {
        return TilePair{(int)blockIdx.y, (int)blockIdx.x};
    } else {
        int bx = (int)blockIdx.x, by = (int)blockIdx.y, first_m = by & ~(kGroupM - 1);
        if (first_m + kGroupM > grid_m) return TilePair{by, bx};
        int in_grp = bx + (by - first_m) * grid_n;
        return TilePair{first_m + (in_grp & (kGroupM - 1)), in_grp / kGroupM};
    }
}
__device__ __forceinline__ TilePair divergent_swizzle(int tid) {
    if (tid == 0) return TilePair{0, 1};
    return TilePair{0, 0};
}
__global__ void ok_multi_return_pod_struct(float* __restrict__ out, int grid_m, int grid_n) {
    int tid = (int)threadIdx.x;
    TilePair tc = uniform_swizzle<8>(grid_m, grid_n);
    out[tc.tm * 128 + tc.tn * 64 + tid] = 1.0f;
}
__global__ void bad_multi_return_pod_struct_race(float* __restrict__ out) {
    int tid = (int)threadIdx.x;
    TilePair tc = divergent_swizzle(tid);
    if (tid < 2) out[tc.tn + (tid == 0 ? 0 : 1)] = 1.0f;
}
