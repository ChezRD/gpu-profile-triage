static constexpr int b = 16;
__global__ void k_lambda_clean(int* out, int n) {
    const int kPad = 4;
    const int tile = blockIdx.x;
    auto calc = [&](int idx) -> int {
        return tile * 32 + idx + kPad + b;
    };
    int t = threadIdx.x;
    if (t < n) out[tile * 32 + t] = calc(t);
}
