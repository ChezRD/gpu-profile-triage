#pragma once
#include <cstdint>

__device__ __forceinline__ uint32_t my_custom_to_shared(const void* ptr) {
    return static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
}
