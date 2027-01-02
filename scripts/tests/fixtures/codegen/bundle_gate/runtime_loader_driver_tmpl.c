#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "cg_runtime_loader.h"

int main(int argc, char** argv) {
    assert(argc >= 6);
    const char* bundle_dir = argv[1];
    const char* cache_path = argv[2];
    const char* role = argv[3];
    const char* foreign_role = argv[4];
    const char* expected_rung = argv[5];
    const char* m1_sym = (argc >= 7) ? argv[6] : NULL;
    const char* m512_sym = (argc >= 8) ? argv[7] : NULL;

    assert(cg_runtime_rung_count() == 9);

    CgRuntimeCtx* ctx1 = NULL;
    CgRuntimeCtx* ctx2 = NULL;
    assert(cg_runtime_open(0, bundle_dir, NULL, &ctx1) == 0);
    assert(ctx1 != NULL);
    assert(cg_runtime_open(0, bundle_dir, cache_path, &ctx2) == 0);
    assert(ctx2 != NULL);

    CgLiveGpuProfile p1;
    CgLiveGpuProfile p2;
    assert(cg_runtime_get_profile(ctx1, &p1) == 0);
    assert(cg_runtime_get_profile(ctx2, &p2) == 0);
    assert(p1.sm_major == 8 && p1.sm_minor == 9);
    assert(p1.sm_count == p2.sm_count);
    assert(strcmp(cg_runtime_active_rung(ctx1), expected_rung) == 0);
    assert(strcmp(cg_runtime_active_rung(ctx2), expected_rung) == 0);
    assert(cg_runtime_module_count(ctx1) > 0);
    assert(cg_runtime_device_id(ctx1) == 0);

    const char* def_m1 = NULL;
    const char* def_m512 = NULL;
    const char* cache_m1 = NULL;
    const char* cache_m512 = NULL;
    assert(cg_runtime_select_variant(ctx1, role, 1, 1024, 1024, &def_m1) >= 0);
    assert(cg_runtime_select_variant(ctx1, role, 512, 1024, 1024, &def_m512) >= 0);
    assert(cg_runtime_select_variant(ctx2, role, 1, 1024, 1024, &cache_m1) >= 0);
    assert(cg_runtime_select_variant(ctx2, role, 512, 1024, 1024, &cache_m512) >= 0);
    assert(def_m1 != NULL && def_m512 != NULL && cache_m1 != NULL && cache_m512 != NULL);
    if (m1_sym != NULL && m1_sym[0] != '\0') {
        assert(strcmp(cache_m1, m1_sym) == 0);
    }
    if (m512_sym != NULL && m512_sym[0] != '\0') {
        assert(strcmp(cache_m512, m512_sym) == 0);
    }
    assert(strcmp(cache_m1, cache_m512) != 0);

    /* Ownership checks: reject foreign role and zero grid. */
    assert(cg_runtime_role_owns_symbol(ctx1, role, def_m1) == 1);
    assert(cg_runtime_role_owns_symbol(ctx1, foreign_role, def_m1) == 0);
    assert(cg_runtime_launch_role(ctx1, foreign_role, def_m1, 1u, 1u, 1u, 0u, NULL, NULL) < 0);
    assert(cg_runtime_launch_role(ctx1, role, def_m1, 0u, 1u, 1u, 0u, NULL, NULL) < 0);

    /* Wrong table_sha256 must fail closed. */
    assert(cg_runtime_set_cached_winner_for_shape(ctx2, role, "deadbeef", "M1_N1024_K1024_SM34", def_m1) < 0);

    /* Live GPU launch via Driver API loader (`proj_s8`: M=32, N=64, K=32, all 1s -> 32.0f). */
    const char* s8_sym = NULL;
    assert(cg_runtime_select_variant(ctx1, "proj_s8", 32, 64, 32, &s8_sym) >= 0);
    assert(s8_sym != NULL);
    int32_t th = 0, mc = 0, mr = 0, smem_b = 0;
    assert(cg_runtime_symbol_launch_info(ctx1, s8_sym, &th, &mc, &mr, &smem_b) == 0 && th > 0);

    uint64_t dx = 0u, dw = 0u, dsa = 0u, dsb = 0u, dc = 0u;
    int8_t hx[32 * 32];
    int8_t hw[64 * 32];
    float hsa[32];
    float hsb[64];
    float hc[32 * 64];
    memset(hx, 1, sizeof(hx));
    memset(hw, 1, sizeof(hw));
    for (int i = 0; i < 32; ++i) hsa[i] = 1.0f;
    for (int i = 0; i < 64; ++i) hsb[i] = 1.0f;
    memset(hc, 0, sizeof(hc));
    assert(cg_runtime_alloc(ctx1, sizeof(hx), &dx) == 0);
    assert(cg_runtime_alloc(ctx1, sizeof(hw), &dw) == 0);
    assert(cg_runtime_alloc(ctx1, sizeof(hsa), &dsa) == 0);
    assert(cg_runtime_alloc(ctx1, sizeof(hsb), &dsb) == 0);
    assert(cg_runtime_alloc(ctx1, sizeof(hc), &dc) == 0);
    assert(cg_runtime_memcpy_h2d(ctx1, dx, hx, sizeof(hx)) == 0);
    assert(cg_runtime_memcpy_h2d(ctx1, dw, hw, sizeof(hw)) == 0);
    assert(cg_runtime_memcpy_h2d(ctx1, dsa, hsa, sizeof(hsa)) == 0);
    assert(cg_runtime_memcpy_h2d(ctx1, dsb, hsb, sizeof(hsb)) == 0);
    assert(cg_runtime_memset_zero(ctx1, dc, sizeof(hc)) == 0);

    int32_t m = 32, n = 64, k = 32;
    void* kparams[] = { &dx, &dw, &dsa, &dsb, &dc, &m, &n, &k };
    uint32_t gx = (uint32_t)((n + 63) / 64);
    uint32_t gy = (uint32_t)((m + 31) / 32);
    assert(cg_runtime_launch_role(ctx1, "proj_s8", s8_sym, gx, gy, 1u, 0u, NULL, kparams) == 0);
    assert(cg_runtime_stream_sync(ctx1, NULL) == 0);
    assert(cg_runtime_memcpy_d2h(ctx1, hc, dc, sizeof(hc)) == 0);
    for (int i = 0; i < 32 * 64; ++i) {
        if (hc[i] != 32.0f) {
            fprintf(stderr, "BAD hc[%d]=%.6f (expected 32.0f)\n", i, hc[i]);
            return 2;
        }
    }

    int32_t mod_cnt = cg_runtime_module_count(ctx1);
    assert(cg_runtime_free(ctx1, dc) == 0);
    assert(cg_runtime_free(ctx1, dsb) == 0);
    assert(cg_runtime_free(ctx1, dsa) == 0);
    assert(cg_runtime_free(ctx1, dw) == 0);
    assert(cg_runtime_free(ctx1, dx) == 0);
    cg_runtime_close(ctx2);
    cg_runtime_close(ctx1);
    printf("RUNTIME_LOADER_C11: PASS rung=%s mods=%d m1=%s m512=%s out0=%.1f\n",
           expected_rung, mod_cnt, cache_m1, cache_m512, hc[0]);
    return 0;
}
