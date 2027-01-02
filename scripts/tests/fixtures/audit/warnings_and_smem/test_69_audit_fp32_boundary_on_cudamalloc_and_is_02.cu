#include "quant_gemm_u8.cuh"
void run_all(const uint8_t* w, int32_t* o) {
    k_quant_v0<<<1, 32>>>(w, o);
    k_quant_v1<<<1, 32>>>(w, o);
    k_quant_v2<<<1, 32>>>(w, o);
    k_quant_v3<<<1, 32>>>(w, o);
}
