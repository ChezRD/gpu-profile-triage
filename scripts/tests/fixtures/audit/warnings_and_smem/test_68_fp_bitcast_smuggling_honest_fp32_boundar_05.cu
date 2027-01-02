struct Pair { int a; };
struct Pair make_pair(float* d_out_val) { d_out_val[0] = 1.0f; return {1}; }
__global__ void k_edges(uint32_t* p, float x, int* out_bits) {
    constexpr float* d_cexpr = nullptr;
    __shared__ float s_sz[sizeof(char[64])];
    const char* s = u8R"(a " float* d_fake b)";
    uint32_t tmp = __float_as_uint(x);
    p[threadIdx.x] = tmp;
    *p = __float_as_uint(x);
    p[1] = __float_as_uint(x) & 0xFFFFFFFFu;
    out_bits[0] = (int)s_sz[0] + (s[0] != 0) + (d_cexpr != nullptr);
}
void l_e(uint32_t* p, int* b) { k_edges<<<1, 32>>>(p, 1.0f, b); }
