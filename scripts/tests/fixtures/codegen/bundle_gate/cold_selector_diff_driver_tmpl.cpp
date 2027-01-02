#define CG_TARGET_RUNG_R2B_ADA 1
#include "@@DISPATCH_HPP@@"
#include <cstdio>

struct Case { int m, n, k, sm, smem, w; uint32_t mask; };

int main() {
    static constexpr CgVariantDesc kVars[] = {
        @@V_INITS@@
    };
    static constexpr Case kCases[] = {
        @@C_INITS@@
    };
    for (int i = 0; i < @@N_CASES@@; ++i) {
        const Case& c = kCases[i];
        int got = cg_select_variant(kVars, @@N_VARS@@, c.m, c.n, c.k, c.sm, c.smem, c.w, c.mask);
        std::printf("%d\n", got);
    }
    return 0;
}
