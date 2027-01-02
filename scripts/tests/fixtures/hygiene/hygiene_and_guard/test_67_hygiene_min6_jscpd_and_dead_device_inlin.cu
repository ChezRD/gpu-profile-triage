static __device__ float dead_direct(float x);
static constexpr int kConstLut[4] = {1, 2, 3, 4};
struct PolicyStub {
    static __device__ __forceinline__ int trait_op(int v) { return v + kConstLut[v & 3]; }
};
static __device__ float dead_direct(float x) {
    return x * 2.0f + 1.0f;
}
__device__ __forceinline__ int dead_chain_b(int x) {
    return (x ^ 0x55) + 3;
}
__device__ __forceinline__ int dead_chain_a(int x) {
    return dead_chain_b(x + 1);
}
static inline int dead_self_rec(int n) {
    return n <= 1 ? 1 : dead_self_rec(n - 1) + n;
}
__device__ __forceinline__ int live_chain_leaf(int x) {
    return x * 3 + 7;
}
__device__ __forceinline__ int live_helper(int x) {
    return live_chain_leaf(x) + 1;
}
template <int SHIFT>
__device__ __forceinline__ int live_tpl(int x) {
    return x << SHIFT;
}
static inline int live_cb(int x) {
    return x - 9;
}
