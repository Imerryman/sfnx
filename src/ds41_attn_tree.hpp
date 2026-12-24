// Keep the split attention dot's original 128-way addition tree.
#pragma once
#include "env.hpp"

namespace fnx::ds41_attn {

inline bool attn_tree_option() {
    const auto flag = env_int("FNX_DS41_ATTN_TREE", 0);
    if (flag != 0 && flag != 1) throw std::runtime_error("FNX_DS41_ATTN_TREE: expected 0 or 1");
    return flag != 0;
}

// Original strides 64 and 32, evaluated independently in each warp.
#ifdef __CUDACC__
__host__ __device__
#endif
inline float attn_tree_lane(const float* shared, int lane) {
    return (shared[lane] + shared[lane + 64]) + (shared[lane + 32] + shared[lane + 96]);
}

} // namespace fnx::ds41_attn
