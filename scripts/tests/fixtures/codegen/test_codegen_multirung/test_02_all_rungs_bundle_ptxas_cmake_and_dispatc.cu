#include <cstdio>
#include "dispatch.hpp"
int main() {
    constexpr CgRungInfo info = cg_active_rung();
    auto fn = (const void*)CG_KERNEL_PROJ;
    std::printf("%s %d %d\n", info.rung, info.sm_num, fn != nullptr ? 1 : 0);
    return (info.sm_num == 89 && fn != nullptr) ? 0 : 1;
}
