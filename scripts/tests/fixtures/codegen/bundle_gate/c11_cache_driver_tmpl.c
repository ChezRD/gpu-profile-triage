#include <assert.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>
#include "cg_bundle_api.h"

extern int cg_test_launch_moe_ring_v1(const char* role, const char* sym);

int main(void) {
    CgLiveGpuProfile prof;
    assert(cg_bundle_probe_live_gpu(0, &prof) == 0);
    int32_t th0 = 0, th1 = 0, th2 = 0, mc = 0, mr = 0, sm = -1;
    assert(cg_bundle_symbol_launch_info("@@SYM0@@", &th0, &mc, &mr, &sm) == 0);
    assert(cg_bundle_symbol_launch_info("@@SYM1@@", &th1, &mc, &mr, &sm) == 0);
    assert(cg_bundle_symbol_launch_info("@@SYM2@@", &th2, &mc, &mr, &sm) == 0);
    assert(th0 == @@TH0@@);
    assert(th1 == @@TH1@@);
    assert(th2 == @@TH2@@);
    assert(th0 != th1);
    assert(cg_bundle_symbol_launch_info("no_such_symbol", &th0, &mc, &mr, &sm) == -1);

    assert(cg_bundle_role_owns_symbol("@@ROLE@@", "@@SYM0@@") == 1);
    assert(cg_bundle_role_owns_symbol("@@ROLE@@", "@@SYM1@@") == 1);
    assert(cg_bundle_role_owns_symbol("@@FOREIGN_ROLE@@", "@@SYM1@@") == 0);
    assert(cg_bundle_role_owns_symbol("@@ROLE@@", "no_such_symbol") == 0);

    const char* picked = NULL;
    int32_t default_m777_vi = cg_bundle_select_variant_c("@@ROLE@@", 777, 4096, 4096, &prof, &picked);
    assert(default_m777_vi >= 0 && picked != NULL);
    const char* default_m777_sym = picked;
    assert(strcmp(default_m777_sym, "@@SYM1@@") != 0);
    picked = NULL;
    int32_t default_m512_vi = cg_bundle_select_variant_c("@@ROLE@@", 512, 4096, 4096, &prof, &picked);
    assert(default_m512_vi >= 0 && picked != NULL);
    const char* default_m512_sym = picked;
    assert(strcmp(default_m512_sym, "@@SYM0@@") != 0);
    assert(cg_bundle_select_variant_c("missing_role", 128, 4096, 4096, &prof, &picked) == -1);
    assert(cg_bundle_select_variant_c("@@ROLE@@", 128, 4096, 4096, NULL, &picked) == -1);

    assert(cg_bundle_set_cached_winner("@@ROLE@@", "0000bad", "@@SYM1@@") == -1);
    assert(cg_bundle_set_cached_winner("@@ROLE@@", "@@TSHA@@", "no_such_sym") == -1);
    assert(cg_bundle_load_autotune_cache("@@BAD_CACHE@@") == -1);
    assert(cg_bundle_load_autotune_cache("@@CACHE_PATH@@") == 3);

    picked = NULL;
    assert(cg_bundle_select_variant_c("@@ROLE@@", 1, 4096, 4096, &prof, &picked) == 0);
    assert(picked != NULL && strcmp(picked, "@@SYM0@@") == 0);

    picked = NULL;
    assert(cg_bundle_select_variant_c("@@ROLE@@", 512, 4096, 4096, &prof, &picked) == 1);
    assert(picked != NULL && strcmp(picked, "@@SYM1@@") == 0);

    picked = NULL;
    assert(cg_bundle_select_variant_c("@@ROLE@@", 777, 4096, 4096, &prof, &picked) == default_m777_vi);
    assert(picked != NULL && strcmp(picked, default_m777_sym) == 0);
    assert(strcmp(picked, "@@SYM1@@") != 0);

    assert(cg_bundle_clear_autotune_cache() == 0);
    char sk_buf[96];
    snprintf(sk_buf, sizeof(sk_buf), "M256_N4096_K4096_SM%d", prof.sm_count);
    assert(cg_bundle_set_cached_winner_for_shape("@@ROLE@@", "@@TSHA@@", sk_buf, "@@SYM0@@") == 0);
    picked = NULL;
    assert(cg_bundle_select_variant_c("@@ROLE@@", 256, 4096, 4096, &prof, &picked) == 0);
    assert(picked != NULL && strcmp(picked, "@@SYM0@@") == 0);
    picked = NULL;
    assert(cg_bundle_select_variant_c("@@ROLE@@", 512, 4096, 4096, &prof, &picked) == default_m512_vi);
    assert(picked != NULL && strcmp(picked, default_m512_sym) == 0);
    assert(strcmp(picked, "@@SYM0@@") != 0);

    assert(cg_launch_role_checked(NULL, "@@SYM1@@", 1, 1, 1, 0, NULL, NULL) == -1);
    assert(cg_launch_role_checked("@@ROLE@@", "missing_sym", 1, 1, 1, 0, NULL, NULL) == -1);
    assert(cg_launch_role_checked("@@FOREIGN_ROLE@@", "@@SYM1@@", 1, 1, 1, 0, NULL, NULL) == -1);
    assert(cg_test_launch_moe_ring_v1("@@ROLE@@", "@@SYM1@@") == 0);
    return 0;
}
