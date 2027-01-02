#include <cstdint>
#include <cuda_fp16.h>
#define IMMA_K(NAME, OP) \
__global__ void NAME(int32_t* o, const uint32_t* a, const uint32_t* b) { \
    int32_t c[4] = {0, 0, 0, 0}; \
    asm volatile(OP " {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n" \
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3]) \
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1])); \
    o[threadIdx.x] = c[0] ^ c[1] ^ c[2] ^ c[3]; \
}
IMMA_K(k_imma_s8s8, "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32")
IMMA_K(k_imma_u8s8, "mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32")
IMMA_K(k_imma_s8u8, "mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32")
IMMA_K(k_imma_u8u8, "mma.sync.aligned.m16n8k32.row.col.s32.u8.u8.s32")
IMMA_K(k_imma_u8u8_sat, "mma.sync.aligned.m16n8k32.row.col.satfinite.s32.u8.u8.s32")
__global__ void k_hmma_bad(float* o, const uint32_t* a, const uint32_t* b) {
    float c[4] = {0.f, 0.f, 0.f, 0.f};
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
    o[threadIdx.x] = c[0] + c[1] + c[2] + c[3];
}
