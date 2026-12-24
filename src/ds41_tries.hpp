// Settings of a lab's: kernels in another shape, one by one, each with the bits of the one it stands in for (tools/ds41_tries_attn_test.cu). Off, and a launch takes the kernel that it always took,
// whose code is what it was. Process-wide like ds41_attn::set_fast, read where an Engine is made (ds41_prefill.cu); a graph keeps the kernels that it was recorded with.
//   FNX_DS41_TILE_BY_KEY    a bulk read's attention alone: the lanes that fill its tile of keys dealt out key by key, so neighbours store to eight groups of banks, not to one (ds41_attn_mma.cuh).
//                           A window's tiles got no shorter by it, and short reads got longer (48 rows 10 ms, 96 rows 6; up to 1,100 nothing gained; chunks of 4,096 rows -1.2%,
//                           2026-12-24). So =1 has it in every chunk, and =ROWS, 64 to 8192, in those of so many rows and more
//   FNX_DS41_GRID_CARRY     a power-of-two scale from the largest value's own bits by one addition, where a division and ilogbf stand (ds41_attn_fast.cuh)
//   FNX_DS41_QUERY_ONCE     an index query turned, rounded and packed by one launch for all the blocks that score keys with it, not by each of them again (ds41_attn_fast.cuh)
//   FNX_DS41_SHORT_JOBS     a bulk read's expert jobs of up to 8 and up to 16 rows in launches of their own, with a quarter and half of the tensor cores' work (ds41_moe_short.cuh)
//   FNX_DS41_THREE_BLOCKS   a bulk read's gate and up: three blocks an SM, not four, by the shared memory asked for (ds41_bulk_kernels.cu). Not from the review
#pragma once
#include "env.hpp"
#include <algorithm>
#include <atomic>
#include <stdexcept>
#include <string>

namespace fnx::ds41 {
enum Try : unsigned { TRY_TILE_BY_KEY = 1, TRY_GRID_CARRY = 2, TRY_QUERY_ONCE = 32, TRY_SHORT_JOBS = 64, TRY_THREE_BLOCKS = 256 };
struct TryName { unsigned bit; const char* name; };
constexpr TryName TRIES[] = {{TRY_TILE_BY_KEY, "FNX_DS41_TILE_BY_KEY"}, {TRY_GRID_CARRY, "FNX_DS41_GRID_CARRY"}, {TRY_QUERY_ONCE, "FNX_DS41_QUERY_ONCE"},
                             {TRY_SHORT_JOBS, "FNX_DS41_SHORT_JOBS"}, {TRY_THREE_BLOCKS, "FNX_DS41_THREE_BLOCKS"}};
inline std::atomic<unsigned> tries_on{0};
inline std::atomic<int> tile_from{1};   // rows of a chunk from which on TRY_TILE_BY_KEY counts
inline void set_tries(unsigned bits, int tile_rows = 1) { tile_from.store(tile_rows, std::memory_order_relaxed), tries_on.store(bits, std::memory_order_release); }
inline bool tried(Try t) { return (tries_on.load(std::memory_order_acquire) & t) != 0; }
inline bool tile_by_key(int rows) { return tried(TRY_TILE_BY_KEY) && rows >= tile_from.load(std::memory_order_relaxed); }
inline int tile_rows_option() {   // from how many rows on; 1 where it is off, too
    const long long v = env_int("FNX_DS41_TILE_BY_KEY", 0);
    if (v != 0 && v != 1 && (v < 64 || v > 8192)) throw std::runtime_error("FNX_DS41_TILE_BY_KEY: 0, 1, or a chunk's rows from which on, 64 to 8192");
    return std::max(1, int(v));
}
inline unsigned tries_option() {
    tile_rows_option();
    unsigned on = 0;
    for (const auto& t : TRIES) {
        const long long v = env_int(t.name, 0);
        if (v != 0 && v != 1 && t.bit != TRY_TILE_BY_KEY) throw std::runtime_error(std::string(t.name) + ": 0 or 1");
        if (v) on |= t.bit;
    }
    return on;
}
}  // namespace fnx::ds41
