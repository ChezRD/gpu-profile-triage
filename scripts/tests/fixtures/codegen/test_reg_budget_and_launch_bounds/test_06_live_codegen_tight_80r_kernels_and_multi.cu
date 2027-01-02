#include <cstring>
#include "dispatch.hpp"
int main() {
    constexpr auto s = cg_role_spec_attn_decode();
    return (std::strcmp(cg_rung_for_sm(89), "r2b_ada") == 0
         && std::strcmp(cg_rung_for_sm(86), "r2_ampere") == 0
         && std::strcmp(cg_rung_for_sm(80), "r2_ampere_dc") == 0
         && std::strcmp(cg_rung_for_sm(70), "r0b_volta") == 0
         && std::strcmp(cg_rung_for_sm(120), "r5_bw_rtx") == 0
         && std::strcmp(cg_rung_for_sm(61), "r0_dp4a") == 0
         && s.threads > 0 && s.min_ctas >= 1) ? 0 : 1;
}
