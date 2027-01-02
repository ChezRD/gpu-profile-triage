#include <cuda_fp16.h>
using Fp16 = __half;
typedef float ActF32;
struct BigCfg { static constexpr int N = 32; };
__global__ void k_ast_violations(
    float
    *
    d_ml_act,
    float* const d_mut_constptr,
    Fp16* d_alias_ffn,
    int32_t* d_smuggle) {
    __shared__ uint8_t sm_raw[512];
    alignas(16)
    __shared__
    float
    sMlTile[
        32
    ][
        32
    ];
    __shared__ Fp16 sm_alias_h[16];
    __shared__ ActF32 sAliasTile[16][32];
    __shared__ float sBigCfg[BigCfg::N * 16];
    auto* hp = reinterpret_cast<
        Fp16*
    >(sm_raw);
    d_smuggle[threadIdx.x] =
        __float_as_int(
            sMlTile[0][0]
        );
    d_ml_act[0] = sAliasTile[0][0] + sBigCfg[0];
    d_mut_constptr[0] = 1.0f;
    d_alias_ffn[0] = sm_alias_h[0] + hp[0];
}
void run_ast_bad(float* a, float* b, Fp16* c, int32_t* s) {
    Fp16* buf_ml = nullptr;
    cudaMalloc(
        &buf_ml,
        128 * sizeof(
            Fp16
        )
    );
    k_ast_violations<<<1, 32>>>(a, b, c, s);
}
