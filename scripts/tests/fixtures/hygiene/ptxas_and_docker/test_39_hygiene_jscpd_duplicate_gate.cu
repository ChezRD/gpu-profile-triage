__device__ __forceinline__ float dup_helper(float x, float y) {
    float a = __fmaf_rn(x, 1.5f, y);
    float b = __fmaf_rn(a, 0.5f, 1.0f);
    float c = __fmaf_rn(b, a, -y);
    float d = __fmaf_rn(c, 2.0f, x);
    float e = __fmaf_rn(d, b, c);
    float f = __fmaf_rn(e, 0.25f, d);
    return __fmaf_rn(f, a, e);
}
