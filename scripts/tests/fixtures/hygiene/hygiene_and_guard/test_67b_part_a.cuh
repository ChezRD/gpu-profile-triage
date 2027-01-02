__device__ __forceinline__ float helper_copy_a(float x, float y) {
    float a = __fmaf_rn(x, 1.25f, y) + __fmaf_rn(y, 0.75f, x);
    float b = __fmaf_rn(a, 0.50f, x) - __fmaf_rn(x, 0.25f, y);
    float c = __fmaf_rn(b, a, -y) + __fmaf_rn(a, b, x);
    float d = __fmaf_rn(c, 2.00f, b) - __fmaf_rn(c, 0.125f, a);
    float e = __fmaf_rn(d, c, a) + __fmaf_rn(b, d, -c);
    return __fmaf_rn(e, 0.5f, d) + __fmaf_rn(a, b, e);
}
