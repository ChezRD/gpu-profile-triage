#include <cstdint>
#include <cstdio>
#include <cuda_runtime.h>
#include "dispatch.hpp"
int main() {
    int32_t hSt[5] = {0, 4, 0, 7, static_cast<int32_t>(0xCAFEBABEu)};
    int32_t hM = 7;
    uint32_t hRing[4] = {0, 0, 0, 0};
    void* dSt = nullptr; uint32_t* dRing = nullptr; int32_t* dM = nullptr;
    if (cudaMalloc(&dSt, sizeof(hSt)) != cudaSuccess) return 1;
    if (cudaMalloc(&dRing, sizeof(hRing)) != cudaSuccess) return 1;
    if (cudaMalloc(&dM, sizeof(hM)) != cudaSuccess) return 1;
    cudaMemcpy(dSt, hSt, sizeof(hSt), cudaMemcpyHostToDevice);
    cudaMemset(dRing, 0, sizeof(hRing));
    cudaMemcpy(dM, &hM, sizeof(hM), cudaMemcpyHostToDevice);
    CG_KERNEL_L2_GRAPH_WHILE<<<1, 32>>>(reinterpret_cast<gpu_triage_cg::L2CondLoopState*>(dSt), dRing, dM, 4);
    if (cudaGetLastError() != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) return 2;
    cudaMemcpy(hSt, dSt, sizeof(hSt), cudaMemcpyDeviceToHost);
    cudaMemcpy(hRing, dRing, sizeof(hRing), cudaMemcpyDeviceToHost);
    cudaFree(dSt); cudaFree(dRing); cudaFree(dM);
    uint32_t exp0 = 0xCAFEBABEu ^ 7u;
    std::printf("step=%d ring0=0x%x exp=0x%x\n", hSt[0], hRing[0], exp0);
    return (hSt[0] == 1 && hRing[0] == exp0) ? 0 : 3;
}
