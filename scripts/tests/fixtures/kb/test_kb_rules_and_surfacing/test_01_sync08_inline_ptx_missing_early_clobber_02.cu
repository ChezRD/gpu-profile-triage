__device__ __forceinline__ int vmad_ok(int a, int b, int c) {
    int r;
    asm("vmad.s32.s32.s32 %0, %1.b0, %2.b0, %3;\n\t"
        "vmad.s32.s32.s32 %0, %1.b1, %2.b1, %0;"
        : "=&r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}
__device__ __forceinline__ int dp4a_single(int a, int b, int c) {
    int r;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}
__global__ void k_test(const int* a, const int* b, int* out) {
    int i = threadIdx.x;
    out[i] = vmad_ok(a[i], b[i], a[i]) + dp4a_single(a[i], b[i], 0);
}
