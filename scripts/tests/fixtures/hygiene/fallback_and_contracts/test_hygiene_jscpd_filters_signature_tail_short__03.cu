__device__ float helper_a(float x, int n, float tag_a) {
    float seed = x + tag_a;
    if (n > 0) {
        float r = __fmaf_rn(seed, 1.5f, 2.0f);
        float s = __fmaf_rn(r, 0.5f, seed);
        seed = s + static_cast<float>(n);
    }
    seed = __fmaf_rn(seed, 0.25f, 1.0f);
    return seed;
}

__device__ float helper_b(float x, int n, float tag_b) {
    float seed = x - tag_b;
    if (n > 0) {
        float r = __fmaf_rn(seed, 1.5f, 2.0f);
        float s = __fmaf_rn(r, 0.5f, seed);
        seed = s + static_cast<float>(n);
    }
    seed = __fmaf_rn(seed, 0.25f, 1.0f);
    return seed;
}
