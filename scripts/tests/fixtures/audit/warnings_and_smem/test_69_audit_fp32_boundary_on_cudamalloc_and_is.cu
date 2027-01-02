void setup_bench(int n) {
    float* d_out_a = nullptr;
    float* d_out_b = nullptr;
    // FP32_BOUNDARY(reason=host_boundary, proof=Benchmark reference FP32 output buffer 4B/elem 16384 elems for FP64 cos parity)
    cudaMalloc(&d_out_a, n * sizeof(float));
    cudaMalloc(&d_out_b, n * sizeof(float)); // FP32_BOUNDARY(reason=split_partial, proof=Split-K FP32 accum workspace 34x4096x4B=557KB < 0.2% DRAM)
}
