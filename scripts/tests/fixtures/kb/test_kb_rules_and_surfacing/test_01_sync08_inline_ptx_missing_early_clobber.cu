__device__ __forceinline__ int vmad_bad(int a, int b, int c) {
    asm("vmad.s32.s32.s32 %0, %1.b0, %2.b0, %0;\n\t"
        "vmad.s32.s32.s32 %0, %1.b1, %2.b1, %0;"
        : "+r"(c) : "r"(a), "r"(b));
    return c;
}
__global__ void k_test(const int* a, const int* b, int* out) {
    int i = threadIdx.x;
    out[i] = vmad_bad(a[i], b[i], a[i]);
}
