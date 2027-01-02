#define K_SL 3
enum { N_STAGES = 4, K_PAD = 1 };
static constexpr int kMax1d = 255;
template <int MODE>
__global__ void k_small_scratch(const int8_t* x, int32_t* out) {
    static constexpr int D_SL = (MODE == 5) ? 3 : ((MODE == 4) ? 2 : 1);
    static constexpr int K_W = 4;
    __shared__ float sDsc[D_SL * 4];
    __shared__ float sStg[N_STAGES * 8];
    __shared__ float sEdge1d[kMax1d];
    __shared__ float sSmall2d[K_SL][K_W];
    __shared__ float sEdge2d[8][8];
    out[threadIdx.x] = (int32_t)(sDsc[0] + sStg[0] + sEdge1d[0] + sSmall2d[0][0] + sEdge2d[0][0]) + x[0];
}
void run_ok(const int8_t* x, int32_t* o) { k_small_scratch<5><<<1, 32>>>(x, o); }
