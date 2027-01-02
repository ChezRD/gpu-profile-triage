#include <cstdio>
#include "dispatch.hpp"
int main() {
    const uint32_t mask = @@ISA_MASK@@u;
    const int v_small = cg_select_variant(CG_VARIANTS_IMMA, CG_VARIANTS_IMMA_COUNT, 32, 4096, 4096, 34, 102400, 48, mask);
    const int v_large = cg_select_variant(CG_VARIANTS_IMMA, CG_VARIANTS_IMMA_COUNT, 512, 4096, 4096, 128, 102400, 48, mask);
    const int skv_34 = cg_plan_split_kv(1, 8, 16384, 34, 2);
    const int skv_128 = cg_plan_split_kv(1, 8, 16384, 128, 2);
    const int sk_34 = cg_plan_split_k(16, 1024, 4096, 64, 64, 34, 2);
    const int sk_128 = cg_plan_split_k(16, 1024, 4096, 64, 64, 128, 2);
    const int gm_32m = cg_plan_l2_group_m(2048, 4096, 4096, 64, 128, 32.0 * 1024 * 1024, 1.0, 1.0);
    const int gm_72m = cg_plan_l2_group_m(2048, 4096, 4096, 64, 128, 72.0 * 1024 * 1024, 1.0, 1.0);
    const CgStreamkPlan st_34 = cg_plan_streamk_merge(512, 576, 64, 64, 34, 2, 10);
    const CgStreamkPlan st_128 = cg_plan_streamk_merge(512, 576, 64, 64, 128, 2, 10);
    if (v_small < 0 || v_large < 0) return 1;
    if (skv_128 <= skv_34 || skv_128 <= sk_34 || gm_72m < gm_32m) return 2;
    if (!st_34.enabled || st_128.enabled) return 3;
    std::printf("WAVE_OK v=%d/%d skv=%d/%d sk=%d/%d gm=%d/%d st=%d/%d\n",
        v_small, v_large, skv_34, skv_128, sk_34, sk_128, gm_32m, gm_72m, st_34.rem_tiles, st_128.rem_tiles);
    return 0;
}
