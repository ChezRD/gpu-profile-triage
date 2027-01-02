
#include <cuda_runtime.h>
#include <cuda_profiler_api.h>
#include <nvToolsExt.h>
#include <nvtx3/nvToolsExt.h>
#include <stdint.h>

__global__ void k_prof_shim_ok(const int32_t* a, int32_t* b, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) b[i] = a[i] + 1;
}

static inline void host_prof_wrap() {
    cudaProfilerStart();
    nvtxRangePushA("step");
    nvtxRangePop();
    cudaProfilerStop();
}
