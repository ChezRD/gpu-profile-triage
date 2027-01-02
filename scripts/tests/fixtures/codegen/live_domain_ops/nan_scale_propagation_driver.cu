#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>
#include <cuda_runtime.h>

#include "ozaki2_soa.cu"

int main() {
    const int n_rows = 2;
    const int k_dim = 256;
    std::vector<float> h_src(n_rows * k_dim, 0.25f);
    h_src[17] = std::nanf("");
    h_src[k_dim + 3] = -2.0f;

    float4* d_src = nullptr;
    uint32_t* d_wh = nullptr;
    uint32_t* d_wl = nullptr;
    float* d_sw = nullptr;
    cudaMalloc(&d_src, sizeof(float) * h_src.size());
    cudaMalloc(&d_wh, sizeof(uint32_t) * n_rows * (k_dim / 4));
    cudaMalloc(&d_wl, sizeof(uint32_t) * n_rows * (k_dim / 4));
    cudaMalloc(&d_sw, sizeof(float) * n_rows);
    cudaMemcpy(d_src, h_src.data(), sizeof(float) * h_src.size(), cudaMemcpyHostToDevice);

    const int threads = gpu_triage_cg::Policy_k_r2b_repack_ozaki2_soa::kThreads;
    k_r2b_repack_ozaki2_soa<<<(n_rows + (threads / 32) - 1) / (threads / 32), threads>>>(
        d_src, d_wh, d_wl, d_sw, n_rows, k_dim
    );
    cudaError_t err = cudaDeviceSynchronize();
    if (err != cudaSuccess) {
        std::printf("CUDA_ERR=%s\n", cudaGetErrorString(err));
        return 3;
    }

    float h_sw[2] = {0.0f, 0.0f};
    cudaMemcpy(h_sw, d_sw, sizeof(h_sw), cudaMemcpyDeviceToHost);

    // Also verify negative quiet NaN payload on row 0 lane 31.
    h_src[17] = 0.25f;
    h_src[k_dim - 1] = -std::nanf("");
    cudaMemcpy(d_src, h_src.data(), sizeof(float) * h_src.size(), cudaMemcpyHostToDevice);
    k_r2b_repack_ozaki2_soa<<<(n_rows + (threads / 32) - 1) / (threads / 32), threads>>>(
        d_src, d_wh, d_wl, d_sw, n_rows, k_dim
    );
    cudaDeviceSynchronize();
    float h_sw2[2] = {0.0f, 0.0f};
    cudaMemcpy(h_sw2, d_sw, sizeof(h_sw2), cudaMemcpyDeviceToHost);

    cudaFree(d_src);
    cudaFree(d_wh);
    cudaFree(d_wl);
    cudaFree(d_sw);

    const bool ok = std::isnan(h_sw[0]) && std::isfinite(h_sw[1]) && (h_sw[1] > 0.0f)
        && std::isnan(h_sw2[0]) && std::isfinite(h_sw2[1]) && (h_sw2[1] > 0.0f);
    std::printf("NAN_PROPAGATION: %s pos=(%g,%g) neg=(%g,%g)\n", ok ? "PASS" : "FAIL", h_sw[0], h_sw[1], h_sw2[0], h_sw2[1]);
    return ok ? 0 : 1;
}
