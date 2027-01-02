#include <assert.h>
#include <stddef.h>
#include <string.h>
#include "cg_bundle_api.h"
int main(void) {
    assert(cg_bundle_rung_count() == 2);
    assert(strcmp(cg_bundle_active_rung(), "r2b_ada") == 0);
    assert(cg_bundle_role_count() == 1);
    assert(cg_workspace_bytes_splitk_c(16, 1024, 4, 4) == 262144u);
    assert(cg_workspace_bytes_splitk_c(16, 1024, 1, 4) == 0u);
    assert(cg_workspace_bytes_splitkv_c(1, 8, 128, 4) > 0u);
    assert(cg_workspace_bytes_ring_c(64, 16, 4) > 0u);
    assert(strcmp(cg_bundle_role_table_sha256("imma"), "@@EXP_TSHA@@") == 0);
    assert(cg_bundle_role_table_sha256("no_such_role") == NULL);
    int32_t th = 0, mc = 0, mr = 0, sm = -1;
    assert(cg_bundle_role_launch_info("imma", &th, &mc, &mr, &sm) == 0);
    assert(th > 0 && mc >= 1 && mr >= 1 && sm >= 0);
    assert(cg_bundle_role_launch_info("no_such_role", &th, &mc, &mr, &sm) == -1);
    assert(cg_bundle_launch_raw("missing_symbol", 1, 1, 1, 32, 1, 1, 0, NULL, NULL) == -1);
    assert(cg_bundle_probe_live_gpu(0, NULL) == -1);
    CgLiveGpuProfile prof;
    assert(cg_bundle_probe_live_gpu(0, &prof) == 0);
    assert(prof.sm_major == 8 && prof.sm_minor == 9);
    assert(prof.sm_count > 0 && prof.l2_bytes > 0);
    assert(prof.reserved_smem_per_cta == 1024);
    assert((prof.isa_op_mask & CG_ISA_OP_QMMA_FP8) != 0u);
    assert((prof.isa_op_mask & CG_ISA_OP_L2_EVICT_FIRST) != 0u);
    assert((prof.isa_op_mask & CG_ISA_OP_OZAKI2_WORTHY) != 0u);
    assert((prof.isa_op_mask & CG_ISA_OP_TCGEN05) == 0u);
    return 0;
}
