__global__ void k_tanh_f2i(const float* __restrict__ x, int* __restrict__ out) {
    int i = threadIdx.x;
    float v = x[i];
    float t0, t1, t2, t3;
    asm("tanh.approx.f32 %0, %1;" : "=f"(t0) : "f"(v));
    asm("tanh.approx.f32 %0, %1;" : "=f"(t1) : "f"(v + 1.0f));
    asm("tanh.approx.f32 %0, %1;" : "=f"(t2) : "f"(v + 2.0f));
    asm("tanh.approx.f32 %0, %1;" : "=f"(t3) : "f"(v + 3.0f));
    out[i] = __float2int_rn(t0 * 127.0f) + __float2int_rn(t1 * 127.0f) + __float2int_rn(t2 * 127.0f) + __float2int_rn(t3 * 127.0f);
}
int main() { return 0; }
