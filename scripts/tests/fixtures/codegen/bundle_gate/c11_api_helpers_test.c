#include <assert.h>
#include <stdalign.h>
#include <stddef.h>
#include <string.h>
#include "cg_bundle_api.h"
int main(void) {
    assert(sizeof(CgLiveGpuProfile) == 64u);
    assert(alignof(CgLiveGpuProfile) == 64u);
    assert(sizeof(CgVariantFeasibility) == 32u);
    assert(cg_eff_min_blocks_per_sm(256, 6, 32, 16) == 4);
    assert(cg_eff_min_blocks_per_sm(256, 4, 48, 24) == 4);
    assert(cg_eff_min_blocks_per_sm(128, 30, 48, 16) == 12);
    assert(cg_eff_min_blocks_per_sm(32, 30, 48, 16) == 16);
    CgLiveGpuProfile ada;
    memset(&ada, 0, sizeof(ada));
    ada.sm_major = 8; ada.sm_minor = 9; ada.sm_count = 34;
    ada.l2_bytes = 32 * 1024 * 1024;
    ada.max_smem_per_sm = 102400; ada.max_smem_optin = 101376;
    ada.reserved_smem_per_cta = 1024; ada.max_warps_per_sm = 48; ada.max_ctas_per_sm = 24;
    ada.isa_op_mask = CG_ISA_OP_IMMA_S8 | CG_ISA_OP_IMMA_S4 | CG_ISA_OP_CP_ASYNC;
    CgLiveGpuProfile hopper = ada;
    hopper.sm_major = 9; hopper.sm_minor = 0;
    hopper.isa_op_mask = CG_ISA_OP_IMMA_S8 | CG_ISA_OP_CP_ASYNC | CG_ISA_OP_WGMMA;
    CgVariantFeasibility ok_v = {256, 2, 32768, 0, CG_ISA_OP_IMMA_S8 | CG_ISA_OP_CP_ASYNC, 64, 64, 1};
    CgVariantFeasibility s4_v = {256, 2, 32768, 0, CG_ISA_OP_IMMA_S4, 64, 64, 1};
    CgVariantFeasibility omma_v = {256, 2, 32768, 0, CG_ISA_OP_OMMA_SF, 64, 64, 1};
    CgVariantFeasibility smem_v = {256, 1, 101376, 0, CG_ISA_OP_IMMA_S8, 64, 64, 1};
    CgVariantFeasibility smem2_v = {256, 2, 50200, 0, CG_ISA_OP_IMMA_S8, 64, 64, 1};
    CgVariantFeasibility warp_v = {256, 7, 16384, 0, CG_ISA_OP_IMMA_S8, 64, 64, 1};
    assert(cg_is_variant_feasible(NULL, &ok_v) == 0);
    assert(cg_is_variant_feasible(&ada, &ok_v) == 1);
    assert(cg_is_variant_feasible(&hopper, &s4_v) == 0);
    assert(cg_is_variant_feasible(&ada, &omma_v) == 0);
    assert(cg_is_variant_feasible(&ada, &smem_v) == 0);
    assert(cg_is_variant_feasible(&ada, &smem2_v) == 0);
    assert(cg_is_variant_feasible(&ada, &warp_v) == 0);
    assert(cg_dynamic_l2_group_m(&ada, 2048, 4096, 4096, 64, 128, 1, 1) == 1);
    int32_t gm_big = cg_dynamic_l2_group_m(&ada, 4096, 8192, 4096, 64, 128, 1, 2);
    assert(gm_big >= 1 && gm_big <= 32);
    assert(gm_big <= (int32_t)((0.5 * (double)ada.l2_bytes) / (64.0 * 4096.0 * 1.0 * 2.0)));
    return 0;
}
