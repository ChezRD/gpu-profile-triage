struct Cfg { static constexpr int D_SL = 3; };
__global__ void k_ro_and_small(
    float const*
    __restrict__
    d_ro_act,
    int32_t* out) {
    __shared__
    float
    sDsc[
        Cfg::D_SL * 4
    ];
    const char* doc = "float* d_fake; __shared__ half sm_fake[16]; cudaMalloc(&d_x, sizeof(float));";
    out[threadIdx.x] = (int32_t)(d_ro_act[threadIdx.x] + sDsc[0]) + (doc[0] != 0);
}
void run_ast_clean(const float* a, int32_t* o) { k_ro_and_small<<<1, 32>>>(a, o); }
