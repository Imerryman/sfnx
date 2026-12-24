// The first two levels of a 128-column tree combine columns 64 apart,
// then 32 apart. A single lane can compute both levels in registers.
#pragma once

#include "env.hpp"

namespace fnx::ds41_attn {

inline bool index_warp_option() {
    const auto flag = env_int("FNX_DS41_INDEX_WARP", 0);
    if (flag != 0 && flag != 1) throw std::runtime_error("FNX_DS41_INDEX_WARP: expected 0 or 1");
    return flag != 0;
}

#ifdef __CUDACC__
__host__ __device__
#endif
inline float score_lane(const float* q, float k0, float k32, float k64, float k96) {
    return (q[0] * k0 + q[64] * k64) + (q[32] * k32 + q[96] * k96);
}

}  // namespace fnx::ds41_attn
