#include <cuda.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <fstream>
#include <vector>
#include "dispatch.hpp"
int main(int argc, char** argv) {
    if (argc < 2) return 10;
    std::ifstream ifs(argv[1], std::ios::binary);
    std::vector<char> buf((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    if (buf.empty()) return 11;
    CgDeviceGeom g = cg_query_device_geom(0);
    if (g.sm_count <= 0 || g.l2_bytes <= 0 || g.max_smem_per_sm <= 0) return 12;
    if (cuInit(0) != CUDA_SUCCESS) return 13;
    cudaFree(0);
    CUmodule mod = nullptr;
    if (cuModuleLoadData(&mod, buf.data()) != CUDA_SUCCESS) return 14;
    const char* syms[] = {@@SYM_INIT@@};
    CUfunction fn0 = nullptr;
    for (int i = 0; i < @@N_SYMS@@; ++i) {
        CUfunction fn = nullptr;
        if (cuModuleGetFunction(&fn, mod, syms[i]) != CUDA_SUCCESS) { std::fprintf(stderr, "missing %s\n", syms[i]); return 15; }
        if (i == 0) fn0 = fn;
    }
    int M = 64, N = 128, K = 128;
    void *d_x = nullptr, *d_w = nullptr, *d_lut = nullptr, *d_aux = nullptr;
    void *d_sa = nullptr, *d_xs = nullptr, *d_sb = nullptr, *d_res = nullptr, *d_c = nullptr;
    cudaMalloc(&d_x, (size_t)M * K); cudaMemset(d_x, 0, (size_t)M * K);
    cudaMalloc(&d_w, (size_t)N * K / 2); cudaMemset(d_w, 0, (size_t)N * K / 2);
    cudaMalloc(&d_lut, 256 * 4); cudaMemset(d_lut, 0, 256 * 4);
    cudaMalloc(&d_aux, (size_t)N * (K / 128) * 2); cudaMemset(d_aux, 0, (size_t)N * (K / 128) * 2);
    cudaMalloc(&d_sa, (size_t)M * 4); cudaMemset(d_sa, 0, (size_t)M * 4);
    cudaMalloc(&d_xs, (size_t)M * 4); cudaMemset(d_xs, 0, (size_t)M * 4);
    cudaMalloc(&d_sb, (size_t)N * 2); cudaMemset(d_sb, 0, (size_t)N * 2);
    cudaMalloc(&d_c, (size_t)M * N * 4); cudaMemset(d_c, 0, (size_t)M * N * 4);
    float mix_scale = 0.0f;
    void* args[] = {&d_x, &d_w, &d_lut, &d_aux, &d_sa, &d_xs, &d_sb, &d_res, &d_c, &mix_scale, &M, &N, &K};
    const int th = CG_VARIANTS_IMMA[0].threads_per_cta;
    const int bm = CG_VARIANTS_IMMA[0].bm;
    const int bn = CG_VARIANTS_IMMA[0].bn;
    CUresult lr = cuLaunchKernel(fn0, (N + bn - 1) / bn, (M + bm - 1) / bm, 1, th, 1, 1, 0, nullptr, args, nullptr);
    if (lr != CUDA_SUCCESS) return 16;
    if (cudaDeviceSynchronize() != cudaSuccess) return 17;
    cudaFree(d_x); cudaFree(d_w); cudaFree(d_lut); cudaFree(d_aux);
    cudaFree(d_sa); cudaFree(d_xs); cudaFree(d_sb); cudaFree(d_c);
    cuModuleUnload(mod);
    std::printf("DRV_OK sm=%d l2=%d syms=%d\n", g.sm_count, g.l2_bytes, @@N_SYMS@@);
    return 0;
}
