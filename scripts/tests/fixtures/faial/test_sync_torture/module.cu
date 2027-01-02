#include <cstdint>

extern "C" __global__ void ok_bid_bar(int* out) {
    __shared__ int sm[128];
    if (blockIdx.x == 0) {
        sm[threadIdx.x] = threadIdx.x;
        __syncthreads();
        out[threadIdx.x] = sm[threadIdx.x ^ 1];
    }
}

extern "C" __global__ void ok_wid_shfl(int* out) {
    int wid = threadIdx.x >> 5;
    int v = threadIdx.x;
    if (wid == 0) {
        v = __shfl_sync(0xFFFFFFFFu, v, 0);
    }
    out[threadIdx.x] = v;
}

extern "C" __global__ void ok_redux_shfl(int* out, const int* in) {
    int x = in[threadIdx.x];
    int mx = __reduce_max_sync(0xFFFFFFFFu, x);
    int v = x;
    if (mx > 0) {
        v = __shfl_sync(0xFFFFFFFFu, x, 0);
    }
    out[threadIdx.x] = v;
}

extern "C" __global__ void bad_redux_cta_bar(int* out, const int* in) {
    __shared__ int sm[128];
    int x = in[threadIdx.x];
    int mx = __reduce_max_sync(0xFFFFFFFFu, x);
    if (mx > 0) {
        sm[threadIdx.x] = x;
        __syncthreads();
        out[threadIdx.x] = sm[threadIdx.x ^ 1];
    }
}

extern "C" __global__ void bad_early_ret_bar(int* out, int n) {
    __shared__ int sm[128];
    if (threadIdx.x >= n) return;
    sm[threadIdx.x] = threadIdx.x;
    __syncthreads();
    out[threadIdx.x] = sm[threadIdx.x ^ 1];
}

extern "C" __global__ void bad_named_bar_cnt(int* out) {
    if (threadIdx.x < 64) {
        asm volatile("bar.sync 1, 64;" ::: "memory");
    } else if (threadIdx.x < 96) {
        asm volatile("bar.sync 1, 32;" ::: "memory");
    }
    out[threadIdx.x] = threadIdx.x;
}

extern "C" __global__ void bad_lane_fullmask_shfl(int* out) {
    int v = threadIdx.x;
    if ((threadIdx.x & 31) < 16) {
        v = __shfl_sync(0xFFFFFFFFu, v, 0);
    }
    out[threadIdx.x] = v;
}

extern "C" __global__ void bad_partial_mask_src(int* out) {
    int v = threadIdx.x;
    if ((threadIdx.x & 31) < 16) {
        v = __shfl_sync(0x0000FFFFu, v, 20);
    }
    out[threadIdx.x] = v;
}

extern "C" __global__ void bad_dyn_mask_shfl(int* out, const int* pred) {
    unsigned m = __ballot_sync(0xFFFFFFFFu, pred[threadIdx.x] != 0);
    int v = threadIdx.x;
    if ((threadIdx.x & 31) < 16) {
        v = __shfl_sync(m, v, 0);
    }
    out[threadIdx.x] = v;
}

extern "C" __global__ void bad_no_syncwarp(int* out) {
    __shared__ int sm[128];
    sm[threadIdx.x] = threadIdx.x;
    int v = __shfl_sync(0xFFFFFFFFu, threadIdx.x, 0);
    out[threadIdx.x] = sm[threadIdx.x ^ 1] + v;
}

extern "C" __global__ void __launch_bounds__(128) ok_wid_and_mask_shfl(int* out) {
    int w = static_cast<int>(threadIdx.x & 0xFFFFFFE0u);
    int v = threadIdx.x;
    if (w == 0) {
        v = __shfl_sync(0xFFFFFFFFu, v, 0);
    }
    out[threadIdx.x] = v;
}

extern "C" __global__ void ok_wid_sdiv_shfl(int* out) {
    int w = static_cast<int>(threadIdx.x) / 32;
    int v = threadIdx.x;
    if (w == 1) {
        v = __shfl_sync(0xFFFFFFFFu, v, 0);
    }
    out[threadIdx.x] = v;
}

extern "C" __global__ void __launch_bounds__(128) ok_wid_mul4_shfl(int* out, int n) {
    int row = static_cast<int>(threadIdx.x >> 5) * 4;
    int v = threadIdx.x;
    if (row < n) {
        v = __shfl_sync(0xFFFFFFFFu, v, 0);
    }
    out[threadIdx.x] = v;
}

extern "C" __global__ void __launch_bounds__(128) ok_wid_mul64_shfl(int* out, int n) {
    int row = static_cast<int>(threadIdx.x >> 5) * 64;
    int v = threadIdx.x;
    if (row < n) {
        v = __shfl_sync(0xFFFFFFFFu, v, 0);
    }
    out[threadIdx.x] = v;
}

extern "C" __global__ void __launch_bounds__(128) ok_wid_shr1_shfl(int* out) {
    int wg = static_cast<int>(threadIdx.x >> 5) >> 1;
    int v = threadIdx.x;
    if (wg == 0) {
        v = __shfl_sync(0xFFFFFFFFu, v, 0);
    }
    out[threadIdx.x] = v;
}

extern "C" __global__ void __launch_bounds__(128) bad_tid_and63_partial_mask(int* out) {
    int v = threadIdx.x;
    if ((threadIdx.x & 63) >= 16) {
        v = __shfl_sync(0xFFFF0000u, v, 16);
    }
    out[threadIdx.x] = v;
}
