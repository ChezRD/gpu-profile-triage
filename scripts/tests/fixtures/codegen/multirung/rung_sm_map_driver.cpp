#include <cstring>
#include "dispatch.hpp"
int main() {
    struct C { int sm; const char* r; } cs[] = {
        {61, "r0_dp4a"}, {70, "r0b_volta"}, {75, "r1_turing"}, {80, "r2_ampere_dc"},
        {86, "r2_ampere"}, {89, "r2b_ada"}, {90, "r3_hopper"}, {100, "r4_bw_dc"},
        {120, "r5_bw_rtx"}, {121, "r5_bw_rtx"},
    };
    for (const auto& c : cs) if (std::strcmp(cg_rung_for_sm(c.sm), c.r) != 0) return c.sm;
    return 0;
}
