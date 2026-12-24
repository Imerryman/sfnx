// DS41 target MXFP4 only. The job retains all its picks. A tile only limits
// the number of simultaneous accumulators in gate/up and down.
#pragma once

#include "env.hpp"
#include <stdexcept>
#include <string>

namespace fnx::ds41 {

inline int routed_tile_setting(long long requested, bool full_pool) {
    if (requested != 0 && requested != 2 && requested != 4)
        throw std::runtime_error("FNX_DS41_ROUTED_TILE: expected 0, 2 or 4");
    if (requested && !full_pool)
        throw std::runtime_error("FNX_DS41_ROUTED_TILE: requires a full DS41 CPU pool Model");
    return int(requested);
}

inline int routed_tile_from_env(bool full_pool) {
    return routed_tile_setting(env_int("FNX_DS41_ROUTED_TILE", 0), full_pool);
}

// Validate inside the first member's initializer, before shard discovery or GGUF mapping.
inline const std::string& routed_model_path(const std::string& path, bool full_pool) {
    routed_tile_from_env(full_pool);
    return path;
}

#ifdef __CUDACC__
#define FNX_TILE_HD __host__ __device__
#else
#define FNX_TILE_HD
#endif

// All lanes take the same number of passes. Without tiling the original
// specialization covers the whole job in one pass.
template <int Width, bool Tiled>
struct JobPass {
    int first = 0;
    FNX_TILE_HD constexpr bool valid(int n) const { return Tiled ? first < n : first == 0; }
    FNX_TILE_HD constexpr void advance() { first += Width; }
    FNX_TILE_HD constexpr int row(int j) const { return Tiled ? first + j : j; }
};

#undef FNX_TILE_HD
}  // namespace fnx::ds41
