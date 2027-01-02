template <int MODE>
__global__ void k_first_small(const int8_t* x, int32_t* out) {
    static constexpr int D_SL = (MODE == 5) ? 3 : 1;
    static constexpr int LOCAL_K = 2;
    __shared__ float sOk[D_SL * 4];
    out[0] = (int32_t)sOk[0] + LOCAL_K + x[0];
}
template <int D_SL>
__global__ void k_second_unbounded_shadow(const int8_t* x, int32_t* out) {
    __shared__ float sLeak[D_SL * 4];
    __shared__ float sScopeLeak[LOCAL_K * 4];
    out[0] = (int32_t)(sLeak[0] + sScopeLeak[0]) + x[0];
}
template <int MODE>
__global__ void k_exact_overflows(const int8_t* x, int32_t* out) {
    static constexpr int K_BIG = (MODE == 1) ? 64 : 2;
    static constexpr int R = 5, C = 13;
    __shared__ float sTile1d[K_BIG * 4];
    __shared__ float sTile2d[R][C];
    __shared__ float sUnk[UNKNOWN_N * 4];
    out[0] = (int32_t)(sTile1d[0] + sTile2d[0][0] + sUnk[0]) + x[0];
}
void run_bad(const int8_t* x, int32_t* o) {
    k_first_small<5><<<1, 32>>>(x, o);
    k_second_unbounded_shadow<128><<<1, 32>>>(x, o);
    k_exact_overflows<1><<<1, 32>>>(x, o);
}
