// Bound score CTA count without changing the physical pitch of the index arrays.
#pragma once
#include "env.hpp"

namespace fnx::ds41_attn {
inline bool score_grid_option(bool warp) {
    const auto value = env_int("FNX_DS41_SCORE_GRID", 0);
    if (value != 0 && value != 1) throw std::runtime_error("FNX_DS41_SCORE_GRID: expected 0 or 1");
    if (value && warp) throw std::runtime_error("FNX_DS41_SCORE_GRID: requires FNX_DS41_INDEX_WARP=0");
    return value != 0;
}

constexpr int score_blocks = 512;

// A mapped column can refer to an arbitrarily early key even beyond the visible
// length. Only an explicit per-row limit restricts the mapped column index.
#ifdef __CUDACC__
__host__ __device__
#endif
inline int score_end(int stride, int visible, bool mapped, int count) {
    int n = count < 0 ? 0 : count < stride ? count : stride;
    if (!mapped && visible <= 0) return 0;
    return !mapped && visible < n ? visible : n;
}
} // namespace fnx::ds41_attn
